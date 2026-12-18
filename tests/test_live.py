"""The GPT-Live engine, driven through a fake OpenAI client.

No audio is involved on the server side of this engine, so these tests cover what
it actually does: configure the session, answer delegated tool calls over the
control connection, relay captions, nudge, and hang up.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from websockets.exceptions import ConnectionClosedOK

from receptionist.engines.live import LiveCall
from receptionist.engines.mock import MockBrain


class FakeConn:
    def __init__(self) -> None:
        self.sent: list[dict] = []
        self._inbox: asyncio.Queue = asyncio.Queue()

    def push(self, event: dict) -> None:
        self._inbox.put_nowait(event)

    async def recv_bytes(self) -> bytes:
        item = await self._inbox.get()
        if item is None:
            raise ConnectionClosedOK(None, None)
        return json.dumps(item).encode()

    async def send(self, event: dict) -> None:
        self.sent.append(event)
        if event["type"] == "session.close":
            self.push({"type": "session.closed", "event_id": "ev_closed", "reason": "close_requested", "usage": {"seconds": 12}})

    async def close(self) -> None:
        self._inbox.put_nowait(None)

    def of(self, kind: str) -> list[dict]:
        return [e for e in self.sent if e["type"] == kind]


class FakeOpenAI:
    def __init__(self, fail: Exception | None = None) -> None:
        self.conn = FakeConn()
        self.created: dict | None = None
        self.attached_to: str | None = None
        outer = self

        class Manager:
            async def __aenter__(self_inner):
                return outer.conn

            async def __aexit__(self_inner, *exc):
                return False

        class Sideband:
            def connect(self_inner, *, session_id: str):
                outer.attached_to = session_id
                return Manager()

        class Live:
            sideband = Sideband()

            async def create(self_inner, *, session, transport):
                if fail is not None:
                    raise fail
                outer.created = {"session": session, "transport": transport}
                return SimpleNamespace(session=SimpleNamespace(id="live_test_1"), transport=SimpleNamespace(type="webrtc", sdp="ANSWER"))

        self.live = Live()


class Harness:
    def __init__(self, app, channel, browser, *, backend="responses", brain=None, fail=None):
        self.browser = browser
        self.openai = FakeOpenAI(fail)
        app.openai = self.openai
        self.conn = self.openai.conn
        self.call = LiveCall(app, channel, "(415) 555-0134", backend=backend, brain=brain)
        browser.call = None  # this engine sends no audio through the app socket
        self.task: asyncio.Task | None = None

    async def __aenter__(self):
        self.task = asyncio.ensure_future(self.call.run({"sdp": "OFFER"}))
        await self.browser.wait_type("ready")
        await asyncio.sleep(0.02)
        return self

    async def __aexit__(self, *exc):
        if not self.call.ended.is_set():
            await self.call.on_client_json({"type": "hangup"})
        await asyncio.wait_for(self.task, 3)

    async def until(self, predicate, timeout=2.0):
        deadline = asyncio.get_running_loop().time() + timeout
        while not predicate():
            if asyncio.get_running_loop().time() > deadline:
                raise AssertionError("condition not reached")
            await asyncio.sleep(0.005)

    def backend_event(self, delegation_id: str, inner: dict, event_id: str) -> None:
        self.conn.push({"type": "response.event", "event_id": event_id, "delegation_id": delegation_id, "event": inner})

    def function_call(self, call_id: str, name: str, **args) -> dict:
        return {"type": "response.output_item.done", "item": {"type": "function_call", "call_id": call_id, "name": name, "arguments": json.dumps(args)}}


def _heard(text: str, at_ms: int, n: int) -> dict:
    """The caller's words as the session transcribes them, placed on its clock."""
    return {"type": "session.input_transcript.delta", "event_id": f"heard_{n}", "start_ms": at_ms, "end_ms": at_ms + 600, "delta": text}


async def test_session_is_configured_for_voice_plus_delegated_backend(app, channel, browser, settings):
    async with Harness(app, channel, browser) as h:
        session = h.openai.created["session"]
        assert h.openai.created["transport"] == {"type": "webrtc", "sdp": "OFFER"}
        assert session["model"] == settings.live_model
        # The browser's data channel may send nothing, and receives only what the page reads.
        assert session["client"]["data_channel"] == {
            "allowed_client_events": [],
            "allowed_server_events": [{"type": "session.started"}, {"type": "error"}],
        }
        assert "Delegation policy:" in session["instructions"] and "Interruption policy:" in session["instructions"]
        assert session["input"][0]["role"] == "developer" and "Greet the caller" in session["input"][0]["content"][0]["text"]
        backend = session["delegation"]["responses"]
        assert session["delegation"]["type"] == "responses" and backend["model"] == settings.live_backend_model
        names = {tool["name"] for tool in backend["tools"]}
        assert {"find_patient", "find_open_slots", "book_appointment", "end_call"} <= names
        assert all(tool["type"] == "function" and tool["parameters"]["type"] == "object" for tool in backend["tools"])
        # Caller ID reaches the backend prompt, and the browser gets the SDP answer.
        assert "(415) 555-0134" in backend["instructions"]
        assert browser.of("ready")[0]["sdp_answer"] == "ANSWER"
        assert h.openai.attached_to == "live_test_1"


async def test_delegated_tool_calls_are_run_and_returned_in_order(app, channel, browser, ehr):
    slot = ehr.find_open_slots(appointment_type="cleaning")["slots"][0]["slot_id"]
    before = len(ehr.appointments)
    async with Harness(app, channel, browser) as h:
        h.conn.push({"type": "session.delegation.created", "event_id": "ev1", "offset_ms": 4000, "delegation": {"id": "d1", "type": "delegation", "target": "responses", "response_id": "resp_1"}})
        h.backend_event("d1", {"type": "response.created", "response": {"id": "resp_1"}}, "ev2")
        h.backend_event("d1", h.function_call("call_a", "find_patient", last_name="Chen", date_of_birth="1988-03-14"), "ev3")
        h.backend_event("d1", h.function_call("call_b", "book_appointment", patient_id="P-1001", slot_id=slot, appointment_type="cleaning"), "ev4")
        h.backend_event("d1", {"type": "response.completed", "response": {"id": "resp_1", "output": []}}, "ev5")
        await h.until(lambda: h.conn.of("response.create"))
        outputs = h.conn.of("response.item.create")
        assert [o["item"]["call_id"] for o in outputs] == ["call_a", "call_b"]
        assert all(o["item"]["type"] == "function_call_output" for o in outputs)
        assert json.loads(outputs[0]["item"]["output"])["status"] == "verified"
        assert json.loads(outputs[1]["item"]["output"])["status"] == "booked"
        assert len(ehr.appointments) == before + 1
        # Results first, then exactly one request to continue.
        kinds = [e["type"] for e in h.conn.sent]
        assert kinds.index("response.create") > max(i for i, k in enumerate(kinds) if k == "response.item.create")
        assert len(h.conn.of("response.create")) == 1
        assert [m["name"] for m in browser.of("tool")] == ["find_patient", "book_appointment"]
        assert browser.of("ehr"), "the schedule panel is refreshed after a booking"

        # The backend finishes with its note for the voice model; the task is then done.
        h.backend_event("d1", {"type": "response.created", "response": {"id": "resp_2"}}, "ev6")
        h.backend_event("d1", {"type": "response.output_text.done", "text": "Booked for Thursday at one thirty."}, "ev7")
        h.backend_event("d1", {"type": "response.completed", "response": {"id": "resp_2", "output": []}}, "ev8")
        await h.until(lambda: any(m.get("phase") == "done" for m in browser.of("delegation")))
        assert browser.of("delegation")[-1]["result"] == "Booked for Thursday at one thirty."
        assert len(h.conn.of("response.create")) == 1


async def test_replayed_events_never_run_a_tool_twice(app, channel, browser):
    async with Harness(app, channel, browser) as h:
        call = h.function_call("call_x", "find_open_slots", appointment_type="cleaning")
        for _ in range(2):  # attaching replays the last few seconds of events
            h.backend_event("d1", call, "ev_same")
            h.backend_event("d1", {"type": "response.completed", "response": {"id": "r"}}, "ev_done")
        h.backend_event("d1", call, "ev_other_id_same_call")
        await h.until(lambda: h.conn.of("response.create"))
        await asyncio.sleep(0.05)
        assert len(browser.of("tool")) == 1 and len(h.conn.of("response.item.create")) == 1


async def test_unverified_caller_cannot_reach_a_record_even_if_the_model_tries(app, channel, browser):
    async with Harness(app, channel, browser) as h:
        h.backend_event("d1", h.function_call("call_1", "list_appointments", patient_id="P-1003"), "e1")
        h.backend_event("d1", {"type": "response.completed", "response": {"id": "r"}}, "e2")
        await h.until(lambda: h.conn.of("response.item.create"))
        result = json.loads(h.conn.of("response.item.create")[0]["item"]["output"])
        assert result["error"] == "identity_not_verified"


async def test_captions_are_grouped_per_speaker(app, channel, browser):
    async with Harness(app, channel, browser) as h:
        def delta(kind, text, start, end, eid):
            h.conn.push({"type": f"session.{kind}_transcript.delta", "event_id": eid, "delta": text, "start_ms": start, "end_ms": end})

        delta("output", "Thanks for calling", 100, 900, "a")
        delta("output", " Willow Creek Dental.", 900, 1800, "b")
        delta("input", "Hi, I need", 2500, 3000, "c")
        delta("input", " to reschedule.", 3000, 3800, "d")
        delta("output", "Sure.", 4300, 4600, "e")
        await h.until(lambda: len(browser.of("caption")) == 5)
        captions = browser.of("caption")
        assert captions[0]["id"] == captions[1]["id"] and captions[0]["role"] == "agent"
        assert captions[2]["id"] == captions[3]["id"] and captions[2]["role"] == "user"
        assert captions[4]["id"] not in (captions[0]["id"], captions[2]["id"])
        assert all(c["mode"] == "append" for c in captions)


async def test_silence_is_nudged_through_the_control_connection(app, channel, browser):
    async with Harness(app, channel, browser) as h:
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_start"})
        await asyncio.sleep(0.3)
        assert not h.conn.of("session.instructions.append"), "no nudge while the receptionist is speaking"
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_end"})
        await h.until(lambda: len(h.conn.of("session.instructions.append")) >= 1)
        first = h.conn.of("session.instructions.append")[0]
        assert first["delegation_id"] is None and "silent" in first["content"]
        # The caller answers: the count starts again from the gentle check-in.
        await h.call.on_client_json({"type": "activity", "who": "user", "event": "speech_start"})
        h.conn.push({"type": "session.input_transcript.delta", "event_id": "t1", "delta": "Sorry, I'm here.", "start_ms": 9000, "end_ms": 9900})
        await asyncio.sleep(0.05)
        assert h.call.nudges.level == 0
        await h.call.on_client_json({"type": "activity", "who": "user", "event": "speech_end"})


async def test_no_nudge_while_backend_work_is_in_flight(app, channel, browser):
    async with Harness(app, channel, browser) as h:
        h.conn.push({"type": "session.delegation.created", "event_id": "ev1", "offset_ms": 1, "delegation": {"id": "d1", "type": "delegation", "target": "responses"}})
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_end"})
        await asyncio.sleep(0.4)
        assert not h.conn.of("session.instructions.append")


async def test_end_call_lets_the_goodbye_finish_then_closes(app, channel, browser):
    async with Harness(app, channel, browser) as h:
        h.backend_event("d1", h.function_call("call_end", "end_call", reason="caller finished"), "e1")
        h.backend_event("d1", {"type": "response.completed", "response": {"id": "r"}}, "e2")
        await h.until(lambda: h.conn.of("response.create"))
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_start"})
        await asyncio.sleep(0.1)
        assert not h.conn.of("session.close"), "still saying goodbye"
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_end"})
        ended = await browser.wait_type("ended", timeout=3)
        assert ended["reason"] == "agent ended the call"
        assert len(h.conn.of("session.close")) == 1


async def test_claude_can_be_the_delegate_behind_the_same_voice(app, channel, browser):
    def script(messages):
        last = messages[-1]
        if not isinstance(last["content"], str) and any(b.get("type") == "tool_result" for b in last["content"]):
            return "Sarah is verified. Her cleaning is Tuesday at ten with Jenna. Ask what she'd like to change.", []
        return "", [{"type": "tool_use", "id": "tu1", "name": "find_patient", "input": {"last_name": "Chen", "date_of_birth": "1988-03-14"}}]

    brain = MockBrain(script)
    async with Harness(app, channel, browser, backend="claude", brain=brain) as h:
        assert h.openai.created["session"]["delegation"] == {"type": "client"}
        h.conn.push({"type": "session.input_transcript.delta", "event_id": "t1", "delta": "It's Sarah Chen, March fourteenth nineteen eighty-eight.", "start_ms": 5000, "end_ms": 8000})
        h.conn.push({"type": "session.delegation.created", "event_id": "ev1", "offset_ms": 8100, "delegation": {"id": "item_abc", "type": "delegation", "target": "client"}})
        await h.until(lambda: h.conn.of("session.commentary.append"))
        note = h.conn.of("session.commentary.append")[0]
        assert note["delegation_id"] == "item_abc" and note["content"].startswith("Sarah is verified")
        assert "Caller: It's Sarah Chen" in brain.calls[0][-1]["content"]
        assert [m["name"] for m in browser.of("tool")] == ["find_patient"]
        assert "P-1001" in h.call.ctx.verified


async def test_failure_to_create_the_session_is_reported_clearly(app, channel, browser):
    class Denied(Exception):
        status_code = 404
        message = "model not found"

    h = Harness(app, channel, browser, fail=Denied())
    await asyncio.wait_for(h.call.run({"sdp": "OFFER"}), 2)
    error = browser.of("error")[0]["message"]
    assert "gpt-live" in error and "model access" in error
    assert browser.of("ended")


# -- slow lookups ------------------------------------------------------------------------


async def test_lookups_the_backend_asks_for_together_run_side_by_side(app, channel, browser):
    import time

    app.registry.latency_ms = 200
    async with Harness(app, channel, browser) as h:
        h.conn.push({"type": "session.delegation.created", "event_id": "ev1", "delegation": {"id": "d1", "target": "responses"}, "offset_ms": 0})
        h.backend_event("d1", {"type": "response.created"}, "ev2")
        h.backend_event("d1", h.function_call("c1", "find_patient", last_name="Chen", date_of_birth="1988-03-14"), "ev3")
        h.backend_event("d1", h.function_call("c2", "find_open_slots", appointment_type="cleaning"), "ev4")
        began = time.perf_counter()
        h.backend_event("d1", {"type": "response.completed"}, "ev5")
        await h.until(lambda: h.conn.of("response.create"))
        assert time.perf_counter() - began < 0.36, "two lookups, the time of one"
        outputs = [e["item"]["call_id"] for e in h.conn.of("response.item.create")]
        assert outputs == ["c1", "c2"], "results go back in the order they were asked for"


async def test_what_the_caller_adds_during_a_lookup_goes_to_the_backend_with_the_results(app, channel, browser):
    """On a real call "could you make it an afternoon?", said mid-lookup, got the morning times already on their way."""
    app.registry.latency_ms = 150
    async with Harness(app, channel, browser) as h:
        h.conn.push(_heard(" I'd like to book a cleaning", 7_000, 1))
        h.conn.push({"type": "session.delegation.created", "event_id": "ev1", "delegation": {"id": "d1", "target": "responses"}, "offset_ms": 8_000})
        h.backend_event("d1", {"type": "response.created"}, "ev2")
        h.backend_event("d1", h.function_call("c1", "find_open_slots", appointment_type="cleaning"), "ev3")
        h.backend_event("d1", {"type": "response.completed"}, "ev4")
        # While the lookup runs the caller speaks, and their words arrive a moment behind their voice.
        await h.call.on_client_json({"type": "activity", "who": "user", "event": "speech_start"})
        h.conn.push(_heard(" Oh, and also, could you make it", 12_000, 2))
        await asyncio.sleep(0.3)
        assert not h.conn.of("response.create"), "the results wait for the rest of what they are saying"
        h.conn.push(_heard(" an afternoon", 13_000, 3))
        await h.call.on_client_json({"type": "activity", "who": "user", "event": "speech_end"})
        await h.until(lambda: h.conn.of("response.create"), timeout=4)
        sent = [e for e in h.conn.sent if e["type"] in ("response.item.create", "response.create")]
        assert [e["type"] for e in sent] == ["response.item.create", "response.item.create", "response.create"]
        assert sent[0]["item"]["type"] == "function_call_output"
        note = sent[1]["item"]
        assert note["type"] == "message" and note["role"] == "user"
        assert "could you make it an afternoon" in note["content"][0]["text"] and "I'd like to book" not in note["content"][0]["text"]


async def test_an_addition_from_the_caller_starts_a_new_wait_with_its_own_check_ins(app, channel, browser, settings, monkeypatch):
    """On a real call the first wait had used up the check-ins, and the extra lookup ran for eleven seconds in silence."""
    from receptionist.engines import live
    from receptionist.lookups import CHECK_INS_FIRST

    monkeypatch.setattr(live, "_ADDED_QUIET_S", 0.05)
    settings.lookup_checkin_after_s, settings.lookup_max_silence_s, settings.lookup_timeout_s = 0.1, 0.8, 30
    app.registry.latency_ms = 100
    async with Harness(app, channel, browser) as h:
        h.conn.push({"type": "session.delegation.created", "event_id": "ev1", "delegation": {"id": "d1", "target": "responses"}, "offset_ms": 8_000})
        await h.until(lambda: len(h.conn.of("session.instructions.append")) >= 1)
        assert CHECK_INS_FIRST[0] in h.conn.of("session.instructions.append")[0]["content"]
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_start"})  # she says it, and the caller answers
        h.conn.push(_heard(" Actually, could you make it the following week instead", 12_000, 1))
        h.backend_event("d1", {"type": "response.created"}, "ev2")
        h.backend_event("d1", h.function_call("c1", "find_open_slots", appointment_type="cleaning"), "ev3")
        h.backend_event("d1", {"type": "response.completed"}, "ev4")
        await h.until(lambda: h.conn.of("response.create"))
        assert "the following week" in h.conn.of("response.item.create")[-1]["item"]["content"][0]["text"]
        # The backend goes back to work on what they added, and it is slow. (A change, because a
        # second search would be answered at once from the schedule the first one read.)
        app.registry.latency_ms = 1500
        h.backend_event("d1", {"type": "response.created"}, "ev5")
        h.backend_event("d1", h.function_call("c2", "take_message", caller_name="Sarah Chen", callback_number="4155550134", message="Move the cleaning."), "ev6")
        h.backend_event("d1", {"type": "response.completed"}, "ev7")
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_end"})
        await h.until(lambda: len(h.conn.of("session.instructions.append")) >= 2)
        again = h.conn.of("session.instructions.append")[1]["content"]
        assert CHECK_INS_FIRST[1] in again, "a first check-in again, not the second half of the old wait"


async def test_a_thank_you_said_while_waiting_is_not_passed_to_the_backend(app, channel, browser, monkeypatch):
    from receptionist.engines import live

    monkeypatch.setattr(live, "_ADDED_QUIET_S", 0.05)
    async with Harness(app, channel, browser) as h:
        h.conn.push({"type": "session.delegation.created", "event_id": "ev1", "delegation": {"id": "d1", "target": "responses"}, "offset_ms": 8_000})
        h.conn.push(_heard(". Thanks, Maya", 9_000, 1))
        h.backend_event("d1", {"type": "response.created"}, "ev2")
        h.backend_event("d1", h.function_call("c1", "find_open_slots", appointment_type="cleaning"), "ev3")
        h.backend_event("d1", {"type": "response.completed"}, "ev4")
        await h.until(lambda: h.conn.of("response.create"))
        assert [e["item"]["type"] for e in h.conn.of("response.item.create")] == ["function_call_output"]


async def test_a_lookup_nobody_spoke_during_goes_back_at_once_and_alone(app, channel, browser):
    import time

    async with Harness(app, channel, browser) as h:
        # The caller's request ends just before the hand-off, and its last words arrive just after.
        await h.call.on_client_json({"type": "activity", "who": "user", "event": "speech_start"})
        await h.call.on_client_json({"type": "activity", "who": "user", "event": "speech_end"})
        h.conn.push({"type": "session.delegation.created", "event_id": "ev1", "delegation": {"id": "d1", "target": "responses"}, "offset_ms": 8_000})
        h.conn.push(_heard(" a cleaning, please", 7_900, 1))
        h.backend_event("d1", {"type": "response.created"}, "ev2")
        h.backend_event("d1", h.function_call("c1", "find_open_slots", appointment_type="cleaning"), "ev3")
        began = time.perf_counter()
        h.backend_event("d1", {"type": "response.completed"}, "ev4")
        await h.until(lambda: h.conn.of("response.create"))
        assert time.perf_counter() - began < 0.3, "an ordinary lookup is not held back"
        assert [e["item"]["type"] for e in h.conn.of("response.item.create")] == ["function_call_output"]


async def test_a_long_delegation_is_checked_in_on_twice_and_then_called_off(app, channel, browser, settings):
    from receptionist.lookups import CHECK_INS_FIRST, CHECK_INS_SECOND

    settings.lookup_checkin_after_s, settings.lookup_max_silence_s, settings.lookup_timeout_s = 0.1, 0.8, 1.2
    async with Harness(app, channel, browser) as h:
        h.conn.push({"type": "session.delegation.created", "event_id": "ev1", "delegation": {"id": "d1", "target": "responses"}, "offset_ms": 0})
        # The voice acknowledges, then goes quiet while the backend works.
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_start"})
        await asyncio.sleep(0.05)
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_end"})
        await h.until(lambda: len(h.conn.of("session.instructions.append")) >= 1)
        first = h.conn.of("session.instructions.append")[0]
        assert CHECK_INS_FIRST[0] in first["content"] and first["delegation_id"] is None
        assert "Do not state or guess any result" in first["content"]
        # It says the check-in, and falls quiet again.
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_start"})
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_end"})
        await h.until(lambda: len(h.conn.of("session.instructions.append")) >= 2)
        assert CHECK_INS_SECOND[0][0] in h.conn.of("session.instructions.append")[1]["content"]
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_start"})
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_end"})
        # The second check-in has a closing half for a wait that runs on.
        await h.until(lambda: len(h.conn.of("session.instructions.append")) >= 3)
        assert CHECK_INS_SECOND[0][1] in h.conn.of("session.instructions.append")[2]["content"]
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_start"})
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_end"})
        # Still nothing: at the limit the voice is told to stop waiting and offer a way out.
        await h.until(lambda: len(h.conn.of("session.instructions.append")) >= 4, timeout=3)
        sent = [e["content"] for e in h.conn.of("session.instructions.append")]
        assert len(sent) == 4, "two check-ins (the second in two parts), then the offer, and nothing after"
        assert "Stop waiting" in sent[3] and "text or a call back" in sent[3]
        await asyncio.sleep(0.5)
        assert len(h.conn.of("session.instructions.append")) == 4


async def test_a_delegation_that_finishes_promptly_gets_no_check_in(app, channel, browser, settings):
    settings.lookup_checkin_after_s, settings.lookup_max_silence_s = 0.2, 0.9
    async with Harness(app, channel, browser) as h:
        h.conn.push({"type": "session.delegation.created", "event_id": "ev1", "delegation": {"id": "d1", "target": "responses"}, "offset_ms": 0})
        h.backend_event("d1", {"type": "response.created"}, "ev2")
        h.backend_event("d1", {"type": "response.completed"}, "ev3")
        await asyncio.sleep(0.6)
        assert not [e for e in h.conn.of("session.instructions.append") if "lookup" in e["content"]]


async def test_no_check_in_while_the_caller_is_talking(app, channel, browser, settings):
    settings.lookup_checkin_after_s, settings.lookup_max_silence_s = 0.1, 0.8
    async with Harness(app, channel, browser) as h:
        await h.call.on_client_json({"type": "activity", "who": "user", "event": "speech_start"})
        h.conn.push({"type": "session.delegation.created", "event_id": "ev1", "delegation": {"id": "d1", "target": "responses"}, "offset_ms": 0})
        await asyncio.sleep(0.6)
        assert not h.conn.of("session.instructions.append")


# ---------------------------------------------------------------------------
# Goodbyes: on real calls the voice model sometimes signs off and never asks to hang up
# ---------------------------------------------------------------------------


def _said(role: str, text: str, at_ms: int, n: int) -> dict:
    kind = "session.input_transcript.delta" if role == "user" else "session.output_transcript.delta"
    return {"type": kind, "event_id": f"bye_{n}", "start_ms": at_ms, "end_ms": at_ms + 600, "delta": text}


def test_what_counts_as_a_goodbye():
    from receptionist.engines.live import is_sign_off

    for text in ("Thanks, Maya. Goodbye.", "Okay, thanks. Bye.", "Bye, Maya.", "No problem at all, Elena. Take care.",
                 "Thanks, see you tomorrow.", "You too, have a great day!", "Take care, Elena."):
        assert is_sign_off(text), text
    for text in ("Perfect. I'll take care of that now.", "Anything else before we say goodbye?", "Could you see if you have Friday?",
                 "I have a good day free on Thursday.", "Bye. Oh wait, what time do you open on Friday", ""):
        assert not is_sign_off(text), text


async def test_the_server_hangs_up_when_both_sides_said_goodbye_and_the_model_never_asks(app, channel, browser, monkeypatch):
    from receptionist.engines import live

    monkeypatch.setattr(live, "_GOODBYE_GRACE_S", 0.15)
    async with Harness(app, channel, browser) as h:
        h.conn.push(_said("user", " I'll call back when I have my records. Thanks, Maya. Goodbye.", 60_000, 1))
        h.conn.push(_said("agent", " No problem at all, Elena. Take care.", 63_000, 2))
        await h.until(lambda: h.call.ended.is_set())
        assert h.conn.of("session.close") and h.call.end_reason == "call ended after goodbyes"
        assert any("did not ask to hang up" in m.get("message", "") for m in browser.of("event"))


async def test_a_caller_who_says_bye_to_a_receptionist_who_already_signed_off_is_not_left_hanging(app, channel, browser, monkeypatch):
    from receptionist.engines import live

    monkeypatch.setattr(live, "_GOODBYE_GRACE_S", 0.15)
    async with Harness(app, channel, browser) as h:
        h.conn.push(_said("agent", " We'll be here when you're ready. Take care.", 60_000, 1))
        h.conn.push(_said("user", " Thanks, Maya. Goodbye.", 63_000, 2))  # ...and she says nothing more
        await h.until(lambda: h.call.ended.is_set())
        assert h.call.end_reason == "call ended after goodbyes"


async def test_no_hang_up_while_the_caller_still_has_something_to_say(app, channel, browser, monkeypatch):
    from receptionist.engines import live

    monkeypatch.setattr(live, "_GOODBYE_GRACE_S", 0.15)
    async with Harness(app, channel, browser) as h:
        h.conn.push(_said("user", " Okay, bye.", 60_000, 1))
        h.conn.push(_said("agent", " Bye now, take care.", 62_000, 2))
        h.conn.push(_said("user", " Oh wait, what time do you open on Friday", 62_700, 3))  # same breath: one caller line
        await asyncio.sleep(0.5)
        assert not h.call.ended.is_set() and not h.conn.of("session.close")
        # A thank-you is not a goodbye, and "take care of" is not a sign-off.
        h.conn.push(_said("user", " Great, thanks so much.", 70_000, 4))
        h.conn.push(_said("agent", " Perfect. I'll take care of that now.", 72_000, 5))
        await asyncio.sleep(0.5)
        assert not h.call.ended.is_set()


async def test_when_the_model_does_ask_to_hang_up_the_fallback_stays_out_of_the_way(app, channel, browser, monkeypatch):
    from receptionist.engines import live

    monkeypatch.setattr(live, "_GOODBYE_GRACE_S", 0.15)
    async with Harness(app, channel, browser) as h:
        h.conn.push(_said("user", " That's everything, thanks. Bye!", 60_000, 1))
        h.conn.push(_said("agent", " You're welcome. Take care!", 62_000, 2))
        h.conn.push({"type": "session.delegation.created", "event_id": "d1", "offset_ms": 62_500, "delegation": {"id": "item_bye", "type": "delegation", "target": "responses"}})
        h.backend_event("item_bye", {"type": "response.created"}, "r1")
        h.backend_event("item_bye", h.function_call("call_end", "end_call", reason="caller finished"), "r2")
        h.backend_event("item_bye", {"type": "response.completed"}, "r3")
        await h.until(lambda: h.call.ended.is_set(), timeout=8)
        assert h.call.end_reason == "agent ended the call"
        assert not any("did not ask to hang up" in m.get("message", "") for m in browser.of("event"))


async def test_no_check_in_once_both_sides_have_said_goodbye(app, channel, browser, settings, monkeypatch):
    """Hanging up is a delegated task too, and a slow one must not be covered with "still looking"."""
    from receptionist.engines import live

    monkeypatch.setattr(live, "_GOODBYE_GRACE_S", 5.0)  # keep the fallback hang-up out of this
    settings.lookup_checkin_after_s, settings.lookup_max_silence_s, settings.lookup_timeout_s = 0.1, 0.8, 1.0
    async with Harness(app, channel, browser) as h:
        h.conn.push(_said("user", " No, that's everything. Thanks, bye.", 60_000, 1))
        h.conn.push(_said("agent", " You're welcome. Take care.", 62_000, 2))
        h.conn.push({"type": "session.delegation.created", "event_id": "d1", "offset_ms": 62_500, "delegation": {"id": "item_bye", "type": "delegation", "target": "responses"}})
        await asyncio.sleep(1.5)  # long enough for a check-in, and for the time limit
        assert not h.conn.of("session.instructions.append"), "neither a check-in nor an offer to call back"


async def test_the_backend_service_tier_is_opt_in(app, channel, browser, monkeypatch):
    monkeypatch.delenv("LIVE_BACKEND_TIER", raising=False)
    async with Harness(app, channel, browser) as h:
        assert "service_tier" not in h.openai.created["session"]["delegation"]["responses"]
    monkeypatch.setenv("LIVE_BACKEND_TIER", "priority")
    async with Harness(app, channel, browser) as h:
        assert h.openai.created["session"]["delegation"]["responses"]["service_tier"] == "priority"


async def test_nothing_is_handed_to_the_voice_while_the_backend_is_writing_its_answer(app, channel, browser, settings):
    settings.lookup_checkin_after_s, settings.lookup_max_silence_s, settings.lookup_timeout_s = 0.1, 0.8, 0.6
    async with Harness(app, channel, browser) as h:
        h.conn.push({"type": "session.delegation.created", "event_id": "ev1", "delegation": {"id": "d1", "target": "responses"}, "offset_ms": 0})
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_start"})  # the voice is acknowledging
        h.backend_event("d1", {"type": "response.created"}, "ev2")
        h.backend_event("d1", h.function_call("c1", "find_patient", last_name="Chen", date_of_birth="1988-03-14"), "ev3")
        h.backend_event("d1", {"type": "response.completed"}, "ev4")
        await h.until(lambda: h.conn.of("response.create"))
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_end"})
        # The results are back with the backend. A check-in now, or the time limit, would land on its answer.
        await asyncio.sleep(1.0)
        assert not h.conn.of("session.instructions.append")


async def test_a_result_that_collided_with_a_check_in_is_handed_over_again_if_it_was_not_said(app, channel, browser, settings):
    settings.lookup_checkin_after_s, settings.lookup_max_silence_s = 0.1, 0.8
    async with Harness(app, channel, browser) as h:
        h.conn.push({"type": "session.delegation.created", "event_id": "ev1", "delegation": {"id": "d1", "target": "responses"}, "offset_ms": 0})
        await h.until(lambda: len(h.conn.of("session.instructions.append")) >= 1)
        # The result lands at that very moment, and the voice says only the check-in.
        h.backend_event("d1", {"type": "response.created"}, "ev2")
        h.backend_event("d1", {"type": "response.output_text.done", "text": "Sarah is verified; her cleaning is Tuesday at ten."}, "ev3")
        h.backend_event("d1", {"type": "response.completed"}, "ev4")
        h.conn.push({"type": "session.output_transcript.delta", "event_id": "t1", "delta": " Still pulling that up for you.", "start_ms": 100, "end_ms": 900})
        await h.until(lambda: h.conn.of("session.commentary.append"), timeout=5)
        again = h.conn.of("session.commentary.append")[0]
        assert again["delegation_id"] is None and "her cleaning is Tuesday at ten" in again["content"]


async def test_a_result_that_was_said_is_not_repeated(app, channel, browser, settings):
    settings.lookup_checkin_after_s, settings.lookup_max_silence_s = 0.1, 0.8
    async with Harness(app, channel, browser) as h:
        h.conn.push({"type": "session.delegation.created", "event_id": "ev1", "delegation": {"id": "d1", "target": "responses"}, "offset_ms": 0})
        await h.until(lambda: len(h.conn.of("session.instructions.append")) >= 1)
        h.backend_event("d1", {"type": "response.created"}, "ev2")
        h.backend_event("d1", {"type": "response.output_text.done", "text": "Sarah is verified; her cleaning is Tuesday at ten."}, "ev3")
        h.backend_event("d1", {"type": "response.completed"}, "ev4")
        h.conn.push({"type": "session.output_transcript.delta", "event_id": "t1", "delta": " Still pulling that up for you.", "start_ms": 100, "end_ms": 900})
        h.conn.push({"type": "session.output_transcript.delta", "event_id": "t2", "delta": " Okay Sarah, you're verified, and your cleaning is on Tuesday at ten with Jenna.", "start_ms": 1000, "end_ms": 4000})
        await asyncio.sleep(3.0)
        assert not h.conn.of("session.commentary.append")


async def test_a_lookup_that_times_out_is_called_off_at_once_and_only_once(app, channel, browser, settings):
    app.registry.latency_ms, app.registry.timeout_s = 5000, 0.3
    settings.lookup_timeout_s = 0.3
    async with Harness(app, channel, browser) as h:
        h.conn.push({"type": "session.delegation.created", "event_id": "ev1", "delegation": {"id": "d1", "target": "responses"}, "offset_ms": 0})
        await h.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_start"})
        h.backend_event("d1", {"type": "response.created"}, "ev2")
        h.backend_event("d1", h.function_call("c1", "find_patient", last_name="Chen", date_of_birth="1988-03-14"), "ev3")
        h.backend_event("d1", {"type": "response.completed"}, "ev4")
        await h.until(lambda: h.conn.of("response.create"), timeout=3)
        offers = [e for e in h.conn.of("session.instructions.append") if "Stop waiting" in e["content"]]
        assert len(offers) == 1, "said once, when the practice system gave up, not again at the delegation's own limit"
        output = json.loads(h.conn.of("response.item.create")[0]["item"]["output"])
        assert output["error"] == "lookup_timed_out"
        await asyncio.sleep(0.5)
        assert len([e for e in h.conn.of("session.instructions.append") if "Stop waiting" in e["content"]]) == 1
