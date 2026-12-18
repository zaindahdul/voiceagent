"""Manual test runs: the lookup delay, the timeline maths, and what gets saved."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from receptionist import testbench
from receptionist.server import create_app
from receptionist.testbench import analyse, states_a_result
from receptionist.tools import CallContext

ROOT = Path(__file__).resolve().parent.parent


def timeline(caller=(), agent=(), tools=(), agent_text=(), ready_at=0.0, ended_at=None) -> dict:
    return {
        "ready_at": ready_at,
        "ended_at": ended_at,
        "caller": [list(span) for span in caller],
        "agent": [list(span) for span in agent],
        "tools": [
            {"name": name, "start": start, "end": end, "ok": True, "cancelled": False, "lookup": name != "end_call", "ms": None, "announced_seq": seq}
            for name, start, end, seq in tools
        ],
        "agent_text": [{"seq": seq, "t": t, "text": text} for seq, t, text in agent_text],
    }


# ---------------------------------------------------------------------------
# Reading a timeline
# ---------------------------------------------------------------------------


def test_response_time_runs_from_the_callers_last_sound_to_her_first():
    result = analyse(timeline(caller=[(3.0, 4.2), (4.6, 6.0)], agent=[(0.5, 2.5), (7.25, 9.0)], ended_at=10.0))
    (turn,) = result["turns"]
    assert (turn["caller_start"], turn["eos"], turn["first_audio"], turn["response_ms"]) == (3.0, 6.0, 7.25, 1250)
    assert result["summary"]["greeting_ms"] == 500, "the greeting is nobody's turn"
    assert result["summary"]["response_p50_ms"] == 1250 and result["summary"]["turns"] == 1


def test_audio_that_starts_while_the_caller_is_still_talking_is_not_an_answer():
    # She says "mm-hm" at 4.0 while the caller is mid-sentence; the answer comes at 7.0.
    result = analyse(timeline(caller=[(3.0, 6.0)], agent=[(4.0, 4.3), (7.0, 8.0)], ended_at=9.0))
    (turn,) = result["turns"]
    assert turn["response_ms"] == 1000 and turn["overlaps"] == 1


def test_a_lookup_turn_reports_acknowledgment_result_and_the_silence_between():
    result = analyse(
        timeline(
            caller=[(10.0, 12.0)],
            agent=[(13.0, 14.5), (20.4, 23.0)],  # "let me check" ... the result
            tools=[("find_patient", 13.5, 19.5, 7)],
            ended_at=25.0,
        )
    )
    (turn,) = result["turns"]
    lookup = turn["lookup"]
    assert turn["response_ms"] == 1000
    assert lookup["ack_ms"] == 1000 and lookup["result_ms"] == 8400 and lookup["result_after_tool_ms"] == 900
    assert lookup["result_approximate"] is False
    assert lookup["longest_silence_ms"] == 5000, "from the end of the acknowledgment to the lookup returning"
    assert lookup["longest_silence_to_result_ms"] == 5900, "...and on until she spoke the result"
    assert lookup["tools"] == [{"name": "find_patient", "ms": 6000, "ok": True, "cancelled": False}]
    (silence,) = [s for s in result["silences"] if s["flagged"]]
    assert (silence["start"], silence["end"], silence["waiting_on"]) == (14.5, 20.4, "lookup")
    assert result["summary"]["longest_dead_air_ms"] == 5900 and result["summary"]["dead_air_over_flag"] == 1


def test_no_acknowledgment_when_she_says_nothing_until_the_lookup_is_back():
    result = analyse(timeline(caller=[(10.0, 12.0)], agent=[(19.0, 21.0)], tools=[("find_open_slots", 12.6, 18.6, 3)], ended_at=22.0))
    lookup = result["turns"][0]["lookup"]
    assert lookup["ack_ms"] is None and lookup["result_ms"] == 7000 and lookup["longest_silence_ms"] == 6000
    assert result["turns"][0]["response_ms"] == 7000


def test_a_result_is_marked_approximate_when_she_was_mid_sentence_as_the_lookup_returned():
    # A fast lookup: it comes back while she is still saying "one second", and she carries straight on.
    result = analyse(timeline(caller=[(10.0, 12.0)], agent=[(13.0, 17.0)], tools=[("find_patient", 13.2, 13.4, 3)], ended_at=18.0))
    lookup = result["turns"][0]["lookup"]
    assert lookup["result_approximate"] is True and lookup["result_ms"] == 1400


def test_two_lookups_in_one_turn_are_one_wait():
    result = analyse(
        timeline(
            caller=[(10.0, 12.0)],
            agent=[(13.0, 14.0), (26.0, 28.0)],
            tools=[("find_patient", 13.0, 19.0, 3), ("find_open_slots", 19.1, 25.1, 4)],
            ended_at=30.0,
        )
    )
    lookup = result["turns"][0]["lookup"]
    assert (lookup["start"], lookup["end"]) == (13.0, 25.1) and lookup["result_ms"] == 14000
    assert lookup["longest_silence_ms"] == 11100


def test_a_lookup_still_running_shows_the_silence_so_far():
    result = analyse(timeline(caller=[(10.0, 12.0)], agent=[(13.0, 14.0)], tools=[("find_patient", 13.5, None, None)]), now=20.0)
    lookup = result["turns"][0]["lookup"]
    assert lookup["running"] is True and lookup["result_ms"] is None and lookup["longest_silence_ms"] == 6000
    silence = result["silences"][-1]
    assert silence["ongoing"] is True and silence["waiting_on"] == "lookup" and silence["ms"] == 6000


def test_a_cancelled_lookup_is_shown_but_gives_no_result():
    tl = timeline(caller=[(10.0, 12.0)], agent=[(13.0, 14.0)], tools=[("cancel_appointment", 13.5, 15.0, None)], ended_at=20.0)
    tl["tools"][0].update(cancelled=True, ok=None)
    lookup = analyse(tl)["turns"][0]["lookup"]
    assert lookup["tools"][0]["cancelled"] is True and lookup["end"] is None and lookup["result_ms"] is None


def test_hanging_up_is_not_a_lookup():
    result = analyse(timeline(caller=[(10.0, 11.0)], agent=[(12.0, 13.0)], tools=[("end_call", 12.5, 12.5, 2)], ended_at=14.0))
    assert result["turns"][0]["lookup"] is None


def test_silences_are_sorted_by_whose_turn_it_was():
    result = analyse(
        timeline(
            # She asks a question (ends 7.0); the caller says nothing; she checks in at 15.0;
            # the caller answers 16.5 to 18.0; she takes until 21.5 to reply.
            caller=[(16.5, 18.0)],
            agent=[(5.0, 7.0), (15.0, 16.0), (21.5, 23.0)],
            ended_at=24.0,
        )
    )
    flagged = [s for s in result["silences"] if s["flagged"]]
    assert [(s["ms"], s["waiting_on"], s["ended_by"]) for s in flagged] == [(8000, "caller", "agent"), (3500, "agent", "agent")]
    assert result["summary"]["longest_dead_air_ms"] == 3500 and result["summary"]["dead_air_over_flag"] == 1
    assert result["summary"]["longest_caller_pause_ms"] == 8000
    assert [t["response_ms"] for t in result["turns"]] == [3500], "a check-in answers nobody, so it is not a turn"


def test_a_caller_who_gets_no_answer_before_the_call_ends():
    result = analyse(timeline(caller=[(10.0, 11.0)], agent=[(1.0, 3.0)], ended_at=20.0))
    (turn,) = result["turns"]
    assert turn["no_reply"] is True and turn["response_ms"] is None
    assert result["silences"][-1]["waiting_on"] == "agent" and result["silences"][-1]["ms"] == 9000
    assert result["summary"]["no_reply"] == 1
    # The same moment while the call is still up: she is merely taking a while.
    waiting = analyse(timeline(caller=[(10.0, 11.0)], agent=[(1.0, 3.0)]), now=13.0)["turns"][0]
    assert waiting["no_reply"] is False and waiting["waiting_ms"] == 2000


def test_silence_after_her_last_words_at_the_end_of_a_call_is_not_counted():
    result = analyse(timeline(caller=[(10.0, 11.0)], agent=[(12.0, 13.0)], ended_at=30.0))
    assert not [s for s in result["silences"] if s["flagged"]]


def test_talking_over_her_reports_how_long_she_took_to_stop():
    result = analyse(timeline(caller=[(2.0, 3.0), (9.0, 10.5)], agent=[(4.0, 9.4), (11.5, 13.0)], ended_at=14.0))
    first, second = result["turns"]
    assert first["barge_in_ms"] is None and second["barge_in_ms"] == 400 and second["response_ms"] == 1000


def test_a_caller_still_speaking_is_not_yet_a_turn():
    result = analyse(timeline(caller=[(2.0, None)], agent=[(0.2, 1.0)]), now=5.0)
    assert result["turns"] == []


def test_a_result_stated_before_the_lookup_returned_is_flagged():
    base = dict(caller=[(10.0, 12.0)], agent=[(13.0, 15.0), (20.0, 22.0)], tools=[("book_appointment", 13.5, 19.5, 5)], ended_at=23.0)
    early = analyse(timeline(**base, agent_text=[(3, 12.8, "Great, "), (4, 12.9, "you're booked for Thursday at two thirty."), (6, 19.9, "All done.")]))
    assert early["turns"][0]["early_result"] == {"text": "Great, you're booked for Thursday at two thirty.", "before": "book_appointment"}
    assert early["summary"]["early_results"] == 1
    fine = analyse(timeline(**base, agent_text=[(3, 12.8, "Sure, let me book Thursday at two thirty for you."), (6, 19.9, "You're booked for Thursday at two thirty.")]))
    assert fine["turns"][0]["early_result"] is None, "a promise to look is not a result, and the real one came after"


def test_what_counts_as_stating_a_result():
    for text in (
        "You're all set for Thursday.",
        "I've booked that for you.",
        "I found your record.",
        "Your appointment is on Monday.",
        "We have an opening tomorrow.",
        "The earliest opening is Friday.",
        "That's at 2:30 PM.",
        "I'm not finding a record under that name.",
        "It\u2019s at two thirty with Dr. Shah.",
    ):
        assert states_a_result(text), text
    for text in (
        "Sure, let me check that for you.",
        "One moment while I pull up your chart.",
        "I'll see what we have on Thursday at two thirty.",
        "Is that the appointment at two thirty?",
        "Thanks, James.",
        "",
    ):
        assert not states_a_result(text), text


# ---------------------------------------------------------------------------
# The lookup delay
# ---------------------------------------------------------------------------


class Watcher:
    def __init__(self) -> None:
        self.seen: list = []

    def tool_started(self, name: str) -> dict:
        self.seen.append(("start", name))
        return {"name": name}

    def tool_finished(self, entry: dict, outcome) -> None:
        self.seen.append(("end", entry["name"], None if outcome is None else outcome.ok))


async def test_the_delay_is_added_to_every_lookup_but_not_to_hanging_up(app):
    ctx = CallContext(call_id="t", lookup_delay_s=0.15, tool_watcher=Watcher())
    started = time.perf_counter()
    outcome = await app.registry.call("find_open_slots", {"appointment_type": "cleaning"}, ctx)
    assert outcome.ok and outcome.ms >= 150 and time.perf_counter() - started >= 0.15
    started = time.perf_counter()
    assert (await app.registry.call("end_call", {"reason": "done"}, ctx)).ok
    assert time.perf_counter() - started < 0.1
    assert ctx.tool_watcher.seen == [("start", "find_open_slots"), ("end", "find_open_slots", True), ("start", "end_call"), ("end", "end_call", True)]


async def test_a_call_without_a_test_run_is_not_delayed(app):
    outcome = await app.registry.call("find_open_slots", {"appointment_type": "cleaning"}, CallContext(call_id="t"))
    assert outcome.ok and outcome.ms < 100


async def test_a_lookup_abandoned_part_way_is_reported_as_cancelled(app, ehr):
    ctx = CallContext(call_id="t", lookup_delay_s=5.0, tool_watcher=Watcher(), verified={"P-1001"})
    task = asyncio.ensure_future(app.registry.call("cancel_appointment", {"appointment_id": "A-5001"}, ctx))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ctx.tool_watcher.seen == [("start", "cancel_appointment"), ("end", "cancel_appointment", None)]
    booked = {a["appointment_id"]: a["status"] for a in ehr.snapshot()["appointments"]}
    assert booked["A-5001"] == "scheduled", "the slow EHR never got the request, so nothing changed"


# ---------------------------------------------------------------------------
# A test call over the socket
# ---------------------------------------------------------------------------


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings), base_url="http://localhost") as c:
        yield c


def read_until(ws, wanted) -> list[dict]:
    """Collect the server's text messages until one satisfies `wanted`."""
    seen = []
    while True:
        message = ws.receive()
        if message.get("text") is None:
            continue
        seen.append(json.loads(message["text"]))
        if wanted(seen[-1]):
            return seen


def test_the_page_is_offered_the_delays_and_scenarios(client):
    offered = client.get("/api/config").json()["test"]
    assert [d["seconds"] for d in offered["delays"]] == [0, 2, 6, 12, 30]
    ids = [s["id"] for s in offered["scenarios"]]
    assert ids[0] == "booking-fast" and ids[-1] == "free-form" and "lookup-timeout" in ids
    assert all(s.get("say") and s.get("pass") for s in offered["scenarios"][:-1])
    # The longest delay is past the lookup time limit, and the page says so.
    assert "time limit" in offered["delays"][-1]["label"] and "time limit" not in offered["delays"][-2]["label"]


def test_a_delay_is_only_called_past_the_limit_when_there_is_one_and_it_is_shorter():
    assert testbench.delay_label(0) == "None"
    assert testbench.delay_label(12) == "12 s"
    assert testbench.delay_label(30).startswith("30 s (past the 13 s time limit")
    assert testbench.delay_label(30, limit_s=0) == "30 s"  # LOOKUP_TIMEOUT_S=0: lookups are waited on for ever
    assert testbench.delay_label(30, limit_s=45) == "30 s"


def test_a_test_call_is_delayed_timed_and_saved(client, settings, tmp_path):
    ehr = client.app.state.voice.ehr
    ehr.fail_next_booking = True  # left over from an earlier call: a test run starts from a clean schedule
    with client.websocket_connect("/ws/call") as ws:
        ws.send_text(json.dumps({"type": "start", "engine": "cascade", "test": {"scenario": "booking-6s", "delay_s": 0.3}}))
        call_id = read_until(ws, lambda m: m["type"] == "ready")[-1]["call_id"]
        assert ehr.fail_next_booking is False
        # The page reports its sound edges on its own clock (milliseconds); 5,000 here is "now".
        ws.send_text(json.dumps({"type": "bench", "sent": 5000, "info": {"recording_started_at": 5000, "user_agent": "test"}}))
        ws.send_text(json.dumps({"type": "bench", "sent": 5400, "edges": [{"who": "caller", "event": "start", "at": 5100}, {"who": "caller", "event": "end", "at": 5300}]}))
        ws.send_text(json.dumps({"type": "debug_say", "text": "I'd like to book a cleaning."}))
        tool = read_until(ws, lambda m: m["type"] == "tool")[-1]
        assert tool["name"] == "find_open_slots" and tool["ms"] >= 300
        ws.send_text(json.dumps({"type": "bench", "sent": 9000, "edges": [{"who": "agent", "event": "start", "at": 6500}, {"who": "agent", "event": "end", "at": 8000}]}))
        shown = read_until(ws, lambda m: m["type"] == "bench" and m["turns"])[-1]
        assert shown["turns"][0]["response_ms"] == 1200 and shown["clock_synced"] is True
        assert shown["recording_starts_at_s"] is not None
        ws.send_text(json.dumps({"type": "hangup"}))
        read_until(ws, lambda m: m["type"] == "ended")

    (folder,) = (tmp_path / "tests").iterdir()
    assert folder.name == f"{call_id}_cascade_delay-0.3s_booking-6s"
    session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    assert (session["engine"], session["scenario"]["id"], session["lookup_delay_s"]) == ("cascade", "booking-6s", 0.3)
    (lookup,) = [t for t in session["timeline"]["tools"] if t["name"] == "find_open_slots"]
    assert lookup["end"] - lookup["start"] >= 0.3 and lookup["announced_seq"] is not None
    assert session["timeline"]["caller"] and session["timeline"]["agent"] and session["analysis"]["turns"]
    assert session["recording"]["starts_at_s"] is not None and session["measurement"]["browser"]["user_agent"] == "test"
    # (This fake browser never reports playback, so the engine logs none of her lines as heard.)
    assert {"caller", "tool"} <= {line["role"] for line in session["transcript"]}
    assert {"caption", "tool", "ready", "ended"} <= {m["type"] for m in session["messages"]}
    assert (folder / "call-log.jsonl").exists()

    saved = client.put(f"/api/test/recording/{call_id}", content=b"RIFF not really audio", headers={"content-type": "audio/wav"})
    assert saved.status_code == 200 and saved.json()["saved"].endswith("recording.wav")
    assert (folder / "recording.wav").read_bytes().startswith(b"RIFF") and not list(folder.glob("*.part"))
    assert client.put(f"/api/test/recording/{call_id}", content=b"", headers={"content-type": "audio/wav"}).status_code == 400


def test_an_ordinary_call_is_not_recorded_or_slowed(client, tmp_path):
    with client.websocket_connect("/ws/call") as ws:
        ws.send_text(json.dumps({"type": "start", "engine": "cascade"}))
        read_until(ws, lambda m: m["type"] == "ready")
        ws.send_text(json.dumps({"type": "bench", "sent": 1, "edges": [{"who": "caller", "event": "start", "at": 1}]}))  # ignored
        ws.send_text(json.dumps({"type": "debug_say", "text": "I'd like to book a cleaning."}))
        seen = read_until(ws, lambda m: m["type"] == "tool")
        assert seen[-1]["ms"] < 100 and not [m for m in seen if m["type"] == "bench"]
        ws.send_text(json.dumps({"type": "hangup"}))
        read_until(ws, lambda m: m["type"] == "ended")
    assert not (tmp_path / "tests").exists()


def test_recordings_are_only_accepted_for_a_real_test_run(client):
    assert client.put("/api/test/recording/20261217-120000-abcdef", content=b"x").status_code == 404
    assert client.put("/api/test/recording/..%2F..%2Fetc", content=b"x").status_code == 404


def test_a_shared_deployment_offers_no_test_runs(settings, tmp_path):
    settings.hosted, settings.access_code = True, "a-long-enough-access-code"
    with TestClient(create_app(settings), base_url="https://demo.example") as hosted:
        hosted.get("/", params={"code": settings.access_code}, follow_redirects=False)
        assert hosted.get("/api/config").json()["test"] is None
        assert hosted.put("/api/test/recording/20261217-120000-abcdef", content=b"x").status_code == 404
        with hosted.websocket_connect("/ws/call", headers={"cookie": "; ".join(f"{k}={v}" for k, v in hosted.cookies.items())}) as ws:
            ws.send_text(json.dumps({"type": "start", "engine": "cascade", "test": {"scenario": "booking-12s", "delay_s": 12}}))
            read_until(ws, lambda m: m["type"] == "ready")
            ws.send_text(json.dumps({"type": "debug_say", "text": "I'd like to book a cleaning."}))
            assert read_until(ws, lambda m: m["type"] == "tool")[-1]["ms"] < 1000, "the delay is not applied"
            ws.send_text(json.dumps({"type": "hangup"}))
            read_until(ws, lambda m: m["type"] == "ended")
    assert not (tmp_path / "tests").exists()


# ---------------------------------------------------------------------------
# The summary command and the checklist
# ---------------------------------------------------------------------------


def _summary_module():
    spec = importlib.util.spec_from_file_location("manual_summary", ROOT / "evals" / "manual_summary.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_summary_groups_runs_by_engine_scenario_and_delay(tmp_path):
    summary = _summary_module()

    def save(name: str, engine: str, scenario: str, delay: float, tl: dict) -> None:
        folder = tmp_path / name
        folder.mkdir()
        session = {"engine": engine, "scenario": {"id": scenario, "title": scenario}, "lookup_delay_s": delay, "recording": {"starts_at_s": 0.5}, "timeline": tl}
        (folder / "session.json").write_text(json.dumps(session), encoding="utf-8")

    slow = timeline(
        caller=[(10.0, 12.0), (30.0, 31.0)],
        agent=[(13.0, 14.5), (20.4, 23.0), (32.5, 33.0)],
        tools=[("find_patient", 13.5, 19.5, 5)],
        agent_text=[(3, 12.8, "I found your record.")],
        ended_at=35.0,
    )
    save("20261217-100000-aaaaaa_live_delay-6s_booking-6s", "live", "booking-6s", 6, slow)
    save("20261217-100500-bbbbbb_cascade_delay-0s_booking-fast", "cascade", "booking-fast", 0, timeline(caller=[(3.0, 4.0)], agent=[(5.8, 7.0)], ended_at=8.0))
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "session.json").write_text("{", encoding="utf-8")

    runs = summary.load_runs(tmp_path)
    assert len(runs) == 2
    text = summary.summarise(runs)
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in text.splitlines() if line.startswith("| ") and "Engine" not in line]
    assert rows == [
        ["live", "booking-6s", "6 s", "1", "2", "1,250 ms", "1,475 ms", "5.9 s", "1", "1"],
        ["cascade", "booking-fast", "0 s", "1", "1", "1,800 ms", "1,800 ms", "1.8 s", "0", "0"],
    ]
    assert 'Possible result before find_patient returned: "I found your record."' in text
    assert "5.9 s of dead air during a lookup, 0:14 into the recording" in text


def test_the_checklist_file_matches_the_scenarios():
    printed = _summary_module().checklist()
    on_disk = (ROOT / "MANUAL_TESTS.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert on_disk == printed, "re-run: python evals/manual_summary.py --checklist > MANUAL_TESTS.md"
    for scenario in testbench.load_scenarios()[:-1]:
        assert scenario["title"] in printed and scenario["delay_s"] in testbench.DELAY_CHOICES_S
