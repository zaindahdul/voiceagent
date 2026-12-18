"""What a caller hears while the practice system is slow (cascade engine, fake providers).

The lookups here take a few hundred milliseconds and the settings are scaled to match,
so the same rules that govern a six-second wait on a real call are exercised in well
under a second each.
"""

from __future__ import annotations

import asyncio
import time

import pytest
from test_cascade import Harness, tool_use

from receptionist.lookups import BRIDGES, CHECK_INS_FIRST, CHECK_INS_SECOND, TIMEOUT_LINE

ACK = "Let me pull up your record."
FIND_SARAH = dict(last_name="Chen", date_of_birth="1988-03-14")
FILLERS = set(CHECK_INS_FIRST) | {line for pair in CHECK_INS_SECOND for line in pair} | set(BRIDGES)


@pytest.fixture
def slow(app, settings):
    """A practice system that takes 0.6 s to answer, and a receptionist who checks in quickly."""
    app.registry.latency_ms = 600
    settings.lookup_checkin_after_s, settings.lookup_max_silence_s = 0.15, 0.8  # check in after 0.15 s, or 0.3 s of quiet
    return app


def answers(*, ack: str = ACK, found: str = "You're verified, and your cleaning is on Tuesday."):
    """A receptionist who looks the caller up when asked about an appointment."""

    def script(messages):
        last = messages[-1]
        if last["role"] == "system" and "has come back" in last["content"]:
            return found, []
        if last["role"] == "user" and not isinstance(last["content"], str) and any(b.get("type") == "tool_result" for b in last["content"]) and not any(
            b.get("type") == "text" for b in last["content"]
        ):
            return found, []
        heard = last["content"] if isinstance(last["content"], str) else " ".join(b.get("text", "") for b in last["content"] if b.get("type") == "text")
        if last["role"] == "system":
            heard = messages[-2]["content"] if isinstance(messages[-2]["content"], str) else heard
        if "delta" in heard.lower() and "appointment" not in heard.lower():
            return "Yes, we take Delta Dental.", []
        if "appointment" in heard.lower() or "1988" in heard:
            return ack, [tool_use("find_patient", **FIND_SARAH)]
        return "Okay.", []

    return script


def spoken(browser, start: int = 0) -> list[str]:
    return [m["text"].strip() for m in browser.messages[start:] if m.get("type") == "caption" and m.get("role") == "agent" and m.get("mode") == "append"]


def count_trips(app) -> list[float]:
    """Record every round trip to the practice system (the time each one started)."""
    trips: list[float] = []
    plain = app.registry.trip

    async def trip(ctx=None) -> None:
        trips.append(time.perf_counter())
        await plain(ctx)

    app.registry.trip = trip
    return trips


# -- filling the wait ---------------------------------------------------------------------


async def test_slow_lookup_is_acknowledged_then_checked_in_on_then_answered(slow, channel, browser):
    async with Harness(slow, channel, browser, answers()) as h:
        start = await h.caller_says("When is my next appointment?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        said = spoken(browser, start)
        assert said[0] == ACK and said[-1].startswith("You're verified")
        check_ins = said[1:-1]
        assert check_ins and check_ins[0] in CHECK_INS_FIRST and set(check_ins) <= FILLERS
        # The model's history holds its own words and the lookup, not the filler.
        history = h.call.history.messages
        assert history[-3]["content"][0] == {"type": "text", "text": ACK} and history[-3]["content"][1]["name"] == "find_patient"
        assert history[-1]["content"] == [{"type": "text", "text": "You're verified, and your cleaning is on Tuesday."}]
        assert not any(line in str(history) for line in FILLERS)


async def test_no_more_than_two_check_ins_however_long_it_takes(slow, channel, browser):
    slow.registry.latency_ms = 2400
    async with Harness(slow, channel, browser, answers()) as h:
        start = await h.caller_says("When is my next appointment?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end", timeout=5)
        check_ins = spoken(browser, start)[1:-1]
        first, (second, more) = CHECK_INS_FIRST[0], CHECK_INS_SECOND[0]
        assert check_ins[:3] == [first, second, more], "one short check-in, then a second in two parts, and no more"
        assert check_ins[3:] == [BRIDGES[0]], "and a word of thanks as the result lands on a quiet line"


async def test_a_fast_lookup_gets_no_check_in(app, channel, browser, settings):
    settings.lookup_checkin_after_s = 0.15
    async with Harness(app, channel, browser, answers()) as h:
        start = await h.caller_says("When is my next appointment?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert spoken(browser, start) == [ACK, "You're verified, and your cleaning is on Tuesday."]


async def test_no_check_in_while_the_caller_has_been_asked_something(slow, channel, browser):
    question = "Let me pull that up. And what's the best number to reach you?"
    async with Harness(slow, channel, browser, answers(ack=question)) as h:
        start = await h.caller_says("When is my next appointment?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert not set(spoken(browser, start)) & FILLERS, "the silence after a question belongs to the caller"


async def test_the_acknowledgement_is_voiced_before_the_tool_call_has_finished_being_written(app, channel, browser):
    async with Harness(app, channel, browser, answers(), tool_delay=0.4) as h:
        await h.voice("speech_start")
        await h.stt.emit("committed", "When is my next appointment?")
        await h.voice("speech_end")
        await h.settle(0.15)
        assert ACK + " " in h.tts.streams[-1].texts, "the words before a tool call do not wait for its arguments"
        assert not browser.of("tool"), "and the tool itself has not been called yet"


async def test_a_model_that_says_nothing_before_a_slow_lookup_has_it_said_for_it(slow, channel, browser):
    def script(messages):
        if isinstance(messages[-1]["content"], str):
            return "", [tool_use("find_open_slots", appointment_type="cleaning")]
        return "I have Thursday at nine.", []

    async with Harness(slow, channel, browser, script) as h:
        start = await h.caller_says("Do you have anything this week?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert spoken(browser, start)[0] == "Let me check our cleaning and checkup openings."
        assert h.call.history.messages[-3]["content"][0] == {"type": "text", "text": "Let me check our cleaning and checkup openings."}


async def test_a_silent_model_and_an_instant_lookup_need_no_acknowledgement(app, channel, browser):
    def script(messages):
        if isinstance(messages[-1]["content"], str):
            return "", [tool_use("find_open_slots", appointment_type="cleaning")]
        return "I have Thursday at nine.", []

    async with Harness(app, channel, browser, script) as h:
        start = await h.caller_says("Do you have anything this week?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert spoken(browser, start) == ["I have Thursday at nine."]


# -- the caller speaks during the lookup ------------------------------------------------------


async def test_caller_speaking_during_a_lookup_is_answered_at_once_and_the_lookup_is_not_lost(slow, channel, browser):
    slow.registry.latency_ms = 900
    trips = count_trips(slow)
    async with Harness(slow, channel, browser, answers()) as h:
        browser.autoplay = False
        start = await h.caller_says("When is my next appointment?")
        await browser.wait_new(start, lambda m: m.get("type") == "caption" and m.get("text", "").strip() == ACK)
        first = h.call.active
        await h.settle(0.1)
        browser.played[first.id] = 10_000.0  # the acknowledgement was heard in full
        asked = time.perf_counter()
        mark = await h.caller_says("Do you take Delta Dental?")
        reply = await browser.wait_new(mark, lambda m: m.get("type") == "caption" and "Delta" in m.get("text", "") and m.get("role") == "agent")
        assert time.perf_counter() - asked < 0.4, "answered while the lookup was still running, not after it"
        assert reply and first.cancelled and h.call.lookups_in_flight() == 1
        # The reply was told the lookup was still on its way...
        pending_note = next(m for m in h.brain.calls[-1] if m["role"] == "system" and "still running" in m["content"])
        assert "find_patient" in pending_note["content"]
        browser.autoplay = True
        second = h.call.active
        await browser.finish_playback(second.id) if second.generated else None
        # ...and when it lands, its result is said without anyone asking again.
        await browser.wait_new(mark, lambda m: m.get("type") == "caption" and "your cleaning is on Tuesday" in m.get("text", ""), timeout=3)
        assert len(trips) == 1, "the lookup ran once"
        assert [m["name"] for m in browser.messages[mark:] if m.get("type") == "tool"] == ["find_patient"]
        handed_over = h.brain.calls[-1][-1]
        assert handed_over["role"] == "system" and "has come back" in handed_over["content"] and "P-1001" in handed_over["content"]
        await browser.wait_new(mark, lambda m: m.get("type") == "audio_end" and m.get("response_id") == second.id)
        await h.settle(0.05)
        assert h.call.lookups_in_flight() == 0 and "P-1001" in h.call.ctx.verified


async def test_caller_adding_to_the_question_before_hearing_anything_reuses_the_lookup_in_flight(slow, channel, browser):
    trips = count_trips(slow)
    async with Harness(slow, channel, browser, answers(), first_token_delay=0.0) as h:
        browser.autoplay = False
        await h.stt.emit("committed", "When is my next appointment?")
        await h.settle(0.1)
        first = h.call.active
        assert first is not None and len(trips) == 1
        # Nothing has been reported as played, so to the caller the reply never started.
        start = browser.mark()
        await h.stt.emit("partial", "and can I move it")
        await h.settle()
        assert first.cancelled and h.call.lookups_in_flight() == 0
        browser.autoplay = True
        await h.stt.emit("committed", "and can I move it?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert h.last_request()[0]["role"] == "user"
        assert len(trips) == 1, "the second reply's lookup joined the one already under way"
        assert "You're verified" in browser.agent_text()


async def test_a_discarded_draft_does_not_hold_the_call_up_while_its_lookup_runs(slow, channel, browser):
    slow.registry.latency_ms = 800
    async with Harness(slow, channel, browser, answers()) as h:
        await h.stt.emit("eager_eot", "When is my next appointment", 0.7)
        await h.settle(0.1)
        assert h.call.spec is not None
        began = time.perf_counter()
        mark = browser.mark()
        await h.stt.emit("turn_resumed", "When is my next appointment and what time")
        await h.stt.emit("partial", "When is my next appointment and what time is it at")
        await browser.wait_new(mark, lambda m: m.get("type") == "caption" and m.get("role") == "user" and m.get("text", "").endswith("is it at"))
        assert time.perf_counter() - began < 0.3, "throwing a draft away must not wait for its lookup"
        assert h.call.spec is None


# -- failing gracefully ----------------------------------------------------------------------


async def test_a_lookup_that_never_answers_ends_with_an_offer_not_more_waiting(slow, channel, browser):
    slow.registry.latency_ms = 5000
    slow.registry.timeout_s = 0.5
    async with Harness(slow, channel, browser, answers()) as h:
        start = await h.caller_says("When is my next appointment?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end", timeout=3)
        said = spoken(browser, start)
        assert said[0] == ACK and said[-1] == TIMEOUT_LINE
        assert "text or call you back" in TIMEOUT_LINE and "try once more" in TIMEOUT_LINE
        tool = next(m for m in browser.messages[start:] if m.get("type") == "tool")
        assert tool["ok"] is False and tool["source"] == "timeout"
        assert len(h.brain.calls) == 1, "the offer is said at once, without another model pass"
        assert h.call.history.messages[-1]["content"] == [{"type": "text", "text": TIMEOUT_LINE}]
        assert "P-1001" not in h.call.ctx.verified


async def test_silence_is_not_nudged_while_the_caller_is_owed_a_lookup(slow, channel, browser, settings):
    slow.registry.latency_ms = 900
    settings.nudge_first_s = 0.2
    async with Harness(slow, channel, browser, answers()) as h:
        browser.autoplay = False
        start = await h.caller_says("When is my next appointment?")
        await browser.wait_new(start, lambda m: m.get("type") == "caption" and m.get("text", "").strip() == ACK)
        run = h.call.active
        browser.played[run.id] = 10_000.0
        browser.autoplay = True
        # A stray word: it stops the acknowledgement but never becomes a turn.
        mark = browser.mark()
        await h.stt.emit("partial", "sorry")
        await h.stt.emit("committed", "")
        await browser.wait_new(mark, lambda m: m.get("type") == "caption" and "your cleaning is on Tuesday" in m.get("text", ""), timeout=3)
        assert not [m for m in browser.messages[start:] if m.get("type") == "event" and "nudge" in m.get("message", "")]


# -- making it faster ---------------------------------------------------------------------------


async def test_a_search_for_openings_can_be_read_out_with_no_second_model_pass(app, channel, browser):
    def script(messages):
        return "Let me check Thursday for you.", [tool_use("find_open_slots", appointment_type="cleaning", offer_directly=True)]

    async with Harness(app, channel, browser, script) as h:
        start = await h.caller_says("Do you have a cleaning this week?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        said = spoken(browser, start)
        assert said[0] == "Let me check Thursday for you." and said[1].startswith("I have ") and said[1].endswith("Does either of those work?")
        assert len(h.brain.calls) == 1
        assert h.call.history.messages[-1] == {"role": "assistant", "content": [{"type": "text", "text": said[1]}]}


async def test_the_model_keeps_the_second_pass_when_it_does_not_ask_for_a_direct_offer(app, channel, browser):
    def script(messages):
        if isinstance(messages[-1]["content"], str):
            return "Let me check.", [tool_use("find_open_slots", appointment_type="cleaning")]
        return "Thursday at nine is open, shall I book it?", []

    async with Harness(app, channel, browser, script) as h:
        start = await h.caller_says("Book me the first cleaning you have.")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert len(h.brain.calls) == 2 and spoken(browser, start)[-1] == "Thursday at nine is open, shall I book it?"


async def test_two_lookups_in_one_turn_cost_the_time_of_one(slow, channel, browser):
    slow.registry.latency_ms = 300

    def script(messages):
        if isinstance(messages[-1]["content"], str):
            return "Let me look.", [tool_use("find_patient", **FIND_SARAH), tool_use("find_open_slots", appointment_type="cleaning")]
        return "Found you, and Thursday is open.", []

    async with Harness(slow, channel, browser, script) as h:
        began = time.perf_counter()
        start = await h.caller_says("It's Sarah Chen, March 14th 1988, and I need a cleaning.", eager=False)
        await browser.wait_new(start, lambda m: m.get("type") == "caption" and "Found you" in m.get("text", ""))
        assert time.perf_counter() - began < 0.55
        assert [m["name"] for m in browser.messages[start:] if m.get("type") == "tool"] == ["find_patient", "find_open_slots"]


async def test_a_lookup_starts_while_the_caller_is_still_speaking(slow, channel, browser, settings):
    settings.lookup_early = True
    trips = count_trips(slow)
    async with Harness(slow, channel, browser, answers()) as h:
        start = browser.mark()
        await h.voice("speech_start")
        await h.stt.emit("partial", "This is Sarah Chen, date of birth March 14th, 1988")
        await h.settle(0.1)
        assert len(trips) == 1, "the date of birth was enough to start looking"
        assert not spoken(browser, start) and not browser.of("tool"), "nothing is said on the strength of half a sentence"
        assert "P-1001" not in h.call.ctx.verified, "and nobody is verified by it"
        await h.stt.emit("partial", "This is Sarah Chen, date of birth March 14th, 1988. When is my next appointment")
        await h.stt.emit("committed", "This is Sarah Chen, date of birth March 14th, 1988. When is my next appointment?")
        await h.voice("speech_end")
        await browser.wait_new(start, lambda m: m.get("type") == "caption" and "You're verified" in m.get("text", ""))
        assert len(trips) == 1, "the finished turn used the lookup already in flight"
        assert "P-1001" in h.call.ctx.verified
        first_result = next(m for m in browser.messages[start:] if m.get("type") == "tool")
        assert first_result["ms"] < 550, "it waited only for what was left of the trip"


async def test_an_early_lookup_that_is_already_back_replaces_the_first_model_pass(slow, channel, browser, settings):
    settings.lookup_early = True
    slow.registry.latency_ms = 100
    trips = count_trips(slow)
    async with Harness(slow, channel, browser, answers()) as h:
        start = browser.mark()
        await h.voice("speech_start")
        await h.stt.emit("partial", "This is Sarah Chen, date of birth March 14th, 1988")
        await h.settle(0.2)  # the caller is still talking; the record arrives meanwhile
        asked_so_far = len(h.brain.calls)
        await h.stt.emit("committed", "This is Sarah Chen, date of birth March 14th, 1988. When is my next appointment?")
        await h.voice("speech_end")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert spoken(browser, start) == ["You're verified, and your cleaning is on Tuesday."]
        assert len(h.brain.calls) == asked_so_far + 1, "one model pass for the turn, not two"
        assert len(trips) == 1 and "P-1001" in h.call.ctx.verified
        turn = h.call.history.messages[-4:]
        assert turn[0]["content"].endswith("When is my next appointment?")
        assert turn[1]["content"][0]["name"] == "find_patient" and turn[2]["content"][0]["type"] == "tool_result"


async def test_an_early_lookup_is_not_trusted_once_the_caller_corrects_themselves(slow, channel, browser, settings):
    settings.lookup_early = True
    slow.registry.latency_ms = 100
    async with Harness(slow, channel, browser, answers()) as h:
        start = browser.mark()
        await h.stt.emit("partial", "This is Sarah Chen, date of birth March 14th, 1988")
        await h.settle(0.2)
        asked_so_far = len(h.brain.calls)
        await h.stt.emit("committed", "This is Sarah Chen, date of birth March 14th, 1988. Sorry, I mean 1989.")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert len(h.brain.calls) == asked_so_far + 2, "the model decides again, from the finished turn"


async def test_an_early_lookup_is_simply_unused_when_the_caller_meant_something_else(slow, channel, browser, settings):
    settings.lookup_early = True
    trips = count_trips(slow)

    def script(messages):
        heard = messages[-1]["content"] if isinstance(messages[-1]["content"], str) else ""
        if heard.endswith("afternoon"):
            return "", [tool_use("find_open_slots", appointment_type="cleaning")]
        return "We're open eight to five tomorrow.", []

    async with Harness(slow, channel, browser, script) as h:
        start = browser.mark()
        await h.stt.emit("partial", "Do you have any openings tomorrow afternoon")
        await h.settle(0.05)
        assert len(trips) == 1
        await h.stt.emit("committed", "Do you have any openings tomorrow afternoon, I mean, are you open then?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert spoken(browser, start) == ["We're open eight to five tomorrow."] and not browser.of("tool")


async def test_a_known_caller_is_answered_with_no_wait_and_no_acknowledgement(slow, browser, channel, settings):
    from receptionist.engines.cascade import CascadeCall
    from receptionist.engines.mock import MockBrain, MockSTT, MockTTS

    settings.lookup_prefetch = True
    slow.registry.latency_ms = 150
    trips = count_trips(slow)
    brain = MockBrain(answers())
    call = CascadeCall(slow, channel, "(415) 555-0134", brain=brain, tts=MockTTS(ms_per_char=2.0))
    stt = MockSTT(call._stt_event)
    call.stt = stt
    browser.call = call
    task = asyncio.ensure_future(call.run({}))
    try:
        await browser.wait_type("audio_end")
        await asyncio.sleep(0.25)  # the greeting plays; the caller's record and the schedule arrive meanwhile
        assert len(trips) == 2
        start = browser.mark()
        await stt.say("When is my next appointment?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert spoken(browser, start) == ["You're verified, and your cleaning is on Tuesday."], "no 'let me pull that up' for a record already in hand"
        tool = next(m for m in browser.messages[start:] if m.get("type") == "tool")
        assert tool["source"] == "cache" and tool["ms"] < 50 and len(trips) == 2
        assert "P-1001" in call.ctx.verified
        assert not any(ACK in str(m) for m in call.history.messages), "words that were never spoken are not remembered as said"
    finally:
        await call.on_client_json({"type": "hangup"})
        await asyncio.wait_for(task, 2)
