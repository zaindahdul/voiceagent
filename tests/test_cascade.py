"""Turn-taking in the cascade engine, driven with fake providers.

Each test plays the caller (through the fake transcriber) and the browser
(through FakeBrowser) and checks what the caller would have heard, what the model
was told, and what changed in the schedule.
"""

from __future__ import annotations

import asyncio

import pytest

from receptionist.engines.cascade import CascadeCall
from receptionist.engines.mock import MockBrain, MockSTT, MockTTS
from receptionist.prompts import GREETING_TEXT


def tool_use(name: str, **args) -> dict:
    return {"type": "tool_use", "id": f"t_{name}_{len(args)}", "name": name, "input": args}


class Harness:
    def __init__(self, app, channel, browser, script, **brain_kwargs):
        self.browser = browser
        self.brain = MockBrain(script, **brain_kwargs)
        self.tts = MockTTS(ms_per_char=2.0)
        self.call = CascadeCall(app, channel, brain=self.brain, tts=self.tts)
        self.stt = MockSTT(self.call._stt_event)
        self.stt._next = len(self.stt._lines)  # these tests say the caller's lines themselves; no demo script
        self.call.stt = self.stt
        browser.call = self.call
        self.task: asyncio.Task | None = None

    async def __aenter__(self):
        self.task = asyncio.ensure_future(self.call.run({}))
        await self.browser.wait_type("audio_end")  # greeting generated
        await self.settle()
        return self

    async def __aexit__(self, *exc):
        if not self.call.ended.is_set():
            await self.call.on_client_json({"type": "hangup"})
        await asyncio.wait_for(self.task, 2)

    async def settle(self, seconds: float = 0.03):
        await asyncio.sleep(seconds)

    async def voice(self, event: str, **fields):
        """What the browser's microphone activity detector reports."""
        await self.call.on_client_json({"type": "activity", "who": "user", "event": event, **fields})

    async def caller_says(self, text: str, **kwargs):
        start = self.browser.mark()
        await self.voice("speech_start")
        await self.stt.say(text, **kwargs)
        await self.voice("speech_end")
        return start

    def last_request(self) -> list[dict]:
        return self.brain.calls[-1]


def echo_script(messages):
    last = messages[-1]
    if last["role"] == "system":
        return "Are you still there?", []
    return "Okay, got it.", []


async def test_greets_then_answers(app, channel, browser):
    async with Harness(app, channel, browser, echo_script) as h:
        assert GREETING_TEXT in browser.agent_text()
        start = await h.caller_says("What are your hours?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        await h.settle()
        assert "Okay, got it." in browser.agent_text()
        request = h.last_request()
        # The model sees the greeting it gave, then the caller's words.
        assert request[1] == {"role": "assistant", "content": [{"type": "text", "text": GREETING_TEXT}]}
        assert request[-1] == {"role": "user", "content": "What are your hours?"}
        assert h.call.history.messages[-1]["role"] == "assistant"
        assert h.call.state == "listening"


async def test_reply_is_drafted_before_the_turn_ends_and_released_on_commit(app, channel, browser):
    async with Harness(app, channel, browser, echo_script) as h:
        start = browser.mark()
        await h.stt.emit("partial", "I need to reschedule")
        await h.stt.emit("eager_eot", "I need to reschedule", 0.7)
        await h.settle(0.08)
        # A reply exists but nothing has been sent to the caller yet.
        assert h.call.spec is not None and h.call.spec.generated
        assert not any(m.get("type") in ("audio_begin", "caption") and m.get("role", "agent") == "agent" for m in browser.messages[start:] if m.get("type") != "caption" or m.get("role") == "agent")
        calls_before = len(h.brain.calls)
        await h.stt.emit("committed", "I need to reschedule.")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        # Released without asking the model again.
        assert len(h.brain.calls) == calls_before
        metric = await browser.wait_new(start, lambda m: m.get("type") == "metric")
        assert metric["head_start_ms"] is not None and metric["head_start_ms"] > 0


async def test_draft_is_discarded_when_caller_keeps_talking(app, channel, browser):
    async with Harness(app, channel, browser, echo_script) as h:
        await h.stt.emit("eager_eot", "Can you move it to Wednesday", 0.65)
        await h.settle()
        first = h.call.spec
        assert first is not None
        await h.stt.emit("turn_resumed", "Can you move it to Wednesday at three instead")
        await h.settle()
        assert first.cancelled and h.call.spec is None
        start = browser.mark()
        await h.stt.emit("committed", "Can you move it to Wednesday at three instead?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert h.last_request()[-1]["content"] == "Can you move it to Wednesday at three instead?"


async def test_draft_never_runs_a_state_changing_tool_until_confirmed(app, channel, browser, ehr):
    slot = ehr.find_open_slots(appointment_type="cleaning")["slots"][0]["slot_id"]

    def script(messages):
        last = messages[-1]
        if last["role"] == "user" and not isinstance(last["content"], str):
            return "You're all set.", []
        return "Booking that now.", [
            tool_use("find_patient", last_name="Chen", date_of_birth="1988-03-14"),
            tool_use("book_appointment", patient_id="P-1001", slot_id=slot, appointment_type="cleaning"),
        ]

    async with Harness(app, channel, browser, script) as h:
        before = len(ehr.appointments)
        await h.stt.emit("eager_eot", "Yes book it", 0.7)
        await h.settle(0.1)
        assert len(ehr.appointments) == before, "a drafted reply must not book anything"
        await h.stt.emit("turn_resumed", "Yes book it, actually wait")
        await h.settle()
        assert len(ehr.appointments) == before
        start = browser.mark()
        await h.stt.emit("eager_eot", "Yes book it actually wait no go ahead", 0.7)
        await h.stt.emit("committed", "Yes book it, actually wait, no, go ahead.")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        await h.settle()
        assert len(ehr.appointments) == before + 1
        tools = [m["name"] for m in browser.messages[start:] if m.get("type") == "tool"]
        assert tools == ["find_patient", "book_appointment"]
        assert any(m.get("type") == "ehr" for m in browser.messages[start:])


async def test_barge_in_stops_playback_and_history_keeps_only_what_was_heard(app, channel, browser):
    long_reply = "I have Thursday at two thirty with Doctor Shah. I also have Friday at ten with Doctor Okafor. Which works better for you?"

    def script(messages):
        if isinstance(messages[-1]["content"], str) and "openings" in messages[-1]["content"]:
            return long_reply, []
        return "Sure, Friday it is.", []

    async with Harness(app, channel, browser, script) as h:
        browser.autoplay = False  # the reply is still "playing" when the caller cuts in
        start = await h.caller_says("What openings do you have?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        run = h.call.active
        assert run is not None
        # The caller heard roughly the first sentence, then spoke.
        first_sentence_ms = (len("I have Thursday at two thirty with Doctor Shah. ") + 2) * 2.0
        browser.played[run.id] = first_sentence_ms
        await h.call.on_client_json({"type": "activity", "who": "user", "event": "speech_start", "paused": True})
        mark = browser.mark()
        browser.autoplay = True
        await h.stt.emit("partial", "Friday")
        await browser.wait_new(mark, lambda m: m.get("type") == "audio_flush" and m["response_id"] == run.id)
        await h.settle()
        assert run.cancelled and h.call.active is None
        heard = h.call.history.messages[-1]["content"][0]["text"]
        assert heard.startswith("I have Thursday at 2:30") or heard.startswith("I have Thursday at two thirty")
        assert "Friday at ten" not in heard and "Which works" not in heard
        cut = [m for m in browser.messages[mark:] if m.get("type") == "caption" and m.get("interrupted")]
        assert cut and cut[0]["text"] == heard
        # The next request tells the model what the caller actually heard.
        await h.stt.emit("committed", "Friday please.")
        await h.voice("speech_end")
        await browser.wait_new(mark, lambda m: m.get("type") == "audio_end")
        request = h.last_request()
        assert request[-2] == {"role": "user", "content": "Friday please."}
        assert request[-1]["role"] == "system" and "interrupted" in request[-1]["content"]
        assert heard in request[-1]["content"]


async def test_caller_repeating_the_agents_word_still_interrupts(app, channel, browser):
    async with Harness(app, channel, browser, lambda m: ("I have Thursday at two or Friday at ten.", [])) as h:
        browser.autoplay = False
        start = await h.caller_says("What do you have?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        run = h.call.active
        browser.played[run.id] = 60.0
        await h.voice("speech_start", paused=True)
        await h.stt.emit("partial", "Friday")  # a word the agent itself just said
        await h.settle()
        assert run.cancelled and h.call.active is None


async def test_cough_pauses_then_resumes_without_losing_the_reply(app, channel, browser):
    async with Harness(app, channel, browser, lambda m: ("Your appointment is on Tuesday at ten.", [])) as h:
        browser.autoplay = False
        start = await h.caller_says("When is my appointment?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        run = h.call.active
        await h.call.on_client_json({"type": "activity", "who": "user", "event": "speech_start", "paused": True})
        await h.call.on_client_json({"type": "activity", "who": "user", "event": "speech_end"})
        resume = await browser.wait_new(start, lambda m: m.get("type") == "audio_resume")
        assert resume["response_id"] == run.id
        assert not run.cancelled and h.call.active is run
        await browser.finish_playback(run.id)
        await h.settle()
        assert h.call.history.messages[-1]["content"][0]["text"] == "Your appointment is on Tuesday at ten."


async def test_mm_hmm_does_not_interrupt(app, channel, browser):
    async with Harness(app, channel, browser, lambda m: ("Let me read that back to you slowly.", [])) as h:
        browser.autoplay = False
        start = await h.caller_says("Go ahead.")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        run = h.call.active
        await h.stt.emit("partial", "Mm-hmm")
        await h.stt.emit("committed", "Mm-hmm.")
        await h.settle()
        assert h.call.active is run and not run.cancelled
        calls = len(h.brain.calls)
        await browser.finish_playback(run.id)
        await h.settle()
        assert len(h.brain.calls) == calls, "a listening noise is not a turn"


async def test_own_voice_leaking_into_the_mic_is_not_an_interruption(app, channel, browser, settings):
    settings.echo_voice_window_ms = 40
    async with Harness(app, channel, browser, lambda m: ("We are open Monday to Thursday eight to five.", [])) as h:
        browser.autoplay = False
        start = await h.caller_says("What are your hours?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        run = h.call.active
        await h.settle(0.08)  # the microphone has been quiet since the caller's question
        await h.stt.emit("partial", "open Monday to Thursday")
        await h.settle()
        assert h.call.active is run and not run.cancelled
        await browser.finish_playback(run.id)
        calls = len(h.brain.calls)
        await h.stt.emit("committed", "open Monday to Thursday")
        await h.settle()
        assert len(h.brain.calls) == calls, "the agent must not answer its own echo"


async def test_caller_continuing_before_any_audio_becomes_one_turn(app, channel, browser):
    async with Harness(app, channel, browser, echo_script, first_token_delay=0.15) as h:
        await h.stt.emit("committed", "I'd like to book")
        await h.settle(0.03)
        first = h.call.active
        assert first is not None and not first.audio_sent
        await h.stt.emit("partial", "a cleaning for next week")
        await h.settle()
        assert first.cancelled
        start = browser.mark()
        await h.stt.emit("committed", "a cleaning for next week.")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert h.last_request()[-1] == {"role": "user", "content": "I'd like to book a cleaning for next week."}
        users = [m for m in h.call.history.messages if m["role"] == "user"]
        assert users[-1]["content"] == "I'd like to book a cleaning for next week."


async def test_silence_is_nudged_three_times_then_the_call_ends(app, channel, browser):
    def script(messages):
        note = messages[-1]["content"] if messages[-1]["role"] == "system" else ""
        if "still no response" in note.lower():
            return "I'll let you go for now. Call back anytime.", [tool_use("end_call", reason="no response")]
        if "still silent" in note.lower():
            return "Are you still there?", []
        return "Take your time, I'm here.", []

    async with Harness(app, channel, browser, script) as h:
        ended = await browser.wait_type("ended", timeout=4)
        assert "ended the call" in ended["reason"]
        text = browser.agent_text()
        assert text.index("Take your time") < text.index("Are you still there?") < text.index("I'll let you go")
        notes = [m for m in h.call.history.messages if m["role"] == "system"]
        assert len(notes) == 3 and "silent" in notes[0]["content"]


async def test_hold_on_buys_the_caller_more_time(app, channel, browser, settings):
    settings.nudge_first_s, settings.nudge_patient_s = 0.15, 5.0
    async with Harness(app, channel, browser, echo_script) as h:
        start = await h.caller_says("Hold on, let me grab my calendar.")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        await h.settle(0.5)
        assert not [m for m in browser.messages[start:] if m.get("type") == "event" and "nudge" in m["message"]]


async def test_agent_hangs_up_after_goodbye(app, channel, browser):
    def script(messages):
        return "Thanks for calling. Take care!", [tool_use("end_call", reason="caller finished")]

    async with Harness(app, channel, browser, script) as h:
        await h.caller_says("That's all, bye.")
        ended = await browser.wait_type("ended")
        assert ended["reason"] == "agent ended the call"
        assert len(h.brain.calls) == 1, "no extra model call after end_call"
        assert "Take care!" in browser.agent_text()


async def test_model_failure_is_spoken_not_silent(app, channel, browser):
    from receptionist.engines.brain import BrainError
    from receptionist.prompts import FALLBACK_TROUBLE

    class FailingBrain(MockBrain):
        async def stream(self, **kwargs):
            raise BrainError("Anthropic API error (529).")
            yield  # pragma: no cover

    async with Harness(app, channel, browser, echo_script) as h:
        h.call.brain = FailingBrain()
        start = await h.caller_says("Hello?")
        await browser.wait_new(start, lambda m: m.get("type") == "caption" and m.get("text", "").strip() == FALLBACK_TROUBLE)
        errors = [m for m in browser.messages[start:] if m.get("type") == "event" and m.get("level") == "error"]
        assert errors and "529" in errors[0]["message"]


async def test_the_transcriber_repeating_the_end_of_a_turn_does_not_cancel_the_reply(app, channel, browser):
    # Seen on real calls: "...tomorrow then. Thanks." is committed, then "Thanks." arrives again.
    async with Harness(app, channel, browser, echo_script, first_token_delay=0.15) as h:
        start = browser.mark()
        await h.stt.emit("committed", "Okay. I'll take the 3:30 tomorrow then. Thanks.")
        await h.settle(0.03)
        reply = h.call.active
        assert reply is not None and not reply.audio_sent
        await h.stt.emit("partial", "Thanks.")
        await h.settle()
        assert h.call.active is reply and not reply.cancelled and h.call.partial == ""
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert len(h.brain.calls) == 1, "one turn, answered once"
        assert h.last_request()[-1] == {"role": "user", "content": "Okay. I'll take the 3:30 tomorrow then. Thanks."}


async def test_words_that_cut_in_and_come_to_nothing_still_get_an_answer(app, channel, browser):
    # Seen on real calls: a phantom word interrupts the reply before it starts, then commits as nothing.
    async with Harness(app, channel, browser, echo_script, first_token_delay=0.15) as h:
        start = browser.mark()
        await h.stt.emit("committed", "I've only got July twelfth.")
        await h.settle(0.03)
        await h.stt.emit("partial", "I")
        await h.settle()
        assert h.call.active is None and h.call.pending == ["I've only got July twelfth."]
        await h.stt.emit("committed", "")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert h.last_request()[-1] == {"role": "user", "content": "I've only got July twelfth."}


async def test_a_queued_turn_is_answered_even_if_no_transcript_ever_follows(app, channel, browser, monkeypatch):
    from receptionist.engines import cascade

    monkeypatch.setattr(cascade, "PENDING_GRACE_S", 0.1)
    async with Harness(app, channel, browser, echo_script, first_token_delay=0.15) as h:
        start = browser.mark()
        await h.stt.emit("committed", "I'll take the afternoon one.")
        await h.settle(0.03)
        await h.stt.emit("partial", "Bye.")  # cuts in, and then the transcriber says nothing more
        await h.settle()
        assert h.call.active is None and h.call.pending
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end", timeout=3)
        assert h.last_request()[-1] == {"role": "user", "content": "I'll take the afternoon one."}
        assert h.call.partial == "" and not h.call.pending

    # A caller who really is still talking is not answered early.
    async with Harness(app, channel, browser, echo_script, first_token_delay=0.15) as h:
        await h.voice("speech_start")
        await h.stt.emit("committed", "I'd like to book")
        await h.settle(0.03)
        await h.stt.emit("partial", "a cleaning")
        calls = len(h.brain.calls)
        await h.settle(0.4)  # several grace periods pass while they are still speaking
        assert h.call.pending and h.call.active is None
        start = browser.mark()
        await h.stt.emit("committed", "a cleaning for next week.")
        await h.voice("speech_end")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert h.last_request()[-1] == {"role": "user", "content": "I'd like to book a cleaning for next week."}
        assert len(h.brain.calls) >= calls


# ---------------------------------------------------------------------------
# Turn detection: the caller's words decide how long a silence has to last
# ---------------------------------------------------------------------------

DOB_QUESTION = "Could you give me your date of birth?"


def fast_turns(settings, *, complete=60, unsure=150, incomplete=450, settle=20, draft_lead=100):
    """The real proportions (short, medium, long), small enough for a test."""
    settings.turn_complete_wait_ms, settings.turn_unsure_wait_ms = complete, unsure
    settings.turn_incomplete_wait_ms, settings.turn_settle_ms = incomplete, settle
    settings.turn_draft_lead_ms = draft_lead


async def pause(h, text: str, *, quiet_ms: int = 0):
    """The caller says `text` and stops talking. The transcriber has not closed the segment."""
    await h.voice("speech_start")
    await h.stt.emit("partial", text)
    await h.voice("speech_end", quiet_ms=quiet_ms)


async def test_a_finished_thought_is_answered_without_waiting_for_the_transcriber(app, channel, browser, settings):
    fast_turns(settings)
    async with Harness(app, channel, browser, echo_script) as h:
        start = browser.mark()
        await pause(h, "What time do you close on Saturdays?")
        # No "committed" ever arrives from the transcriber: the words and the silence end the turn.
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert h.last_request()[-1] == {"role": "user", "content": "What time do you close on Saturdays?"}
        metric = await browser.wait_new(start, lambda m: m.get("type") == "metric")
        assert metric["turn_ended_by"] == "words" and metric["turn_verdict"] == "complete"
        assert metric["turn_why"] == "asked a question"


async def test_a_pause_in_the_middle_of_a_thought_does_not_end_the_turn(app, channel, browser, settings):
    fast_turns(settings)
    async with Harness(app, channel, browser, echo_script) as h:
        calls = len(h.brain.calls)
        await pause(h, "I'd like to book a")
        await h.settle(0.25)  # far longer than a finished thought would need
        assert h.call.active is None and h.call.spec is None and len(h.brain.calls) == calls
        # Even the transcriber giving up on the segment does not end it: the words say there is more.
        await h.stt.emit("committed", "I'd like to book a")
        await h.settle(0.05)
        assert h.call.active is None and len(h.brain.calls) == calls
        start = browser.mark()
        await pause(h, "cleaning for next week.")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert h.last_request()[-1] == {"role": "user", "content": "I'd like to book a cleaning for next week."}
        assert len(h.brain.calls) == calls + 1, "one turn, answered once"


async def test_a_caller_who_trails_off_is_still_answered_after_a_long_silence(app, channel, browser, settings):
    fast_turns(settings, incomplete=300)
    async with Harness(app, channel, browser, echo_script) as h:
        start = browser.mark()
        await pause(h, "I need to, um")
        await h.settle(0.12)
        assert h.call.active is None
        metric = await browser.wait_new(start, lambda m: m.get("type") == "metric", timeout=3)
        assert metric["turn_verdict"] == "incomplete" and metric["turn_silence_ms"] >= 300
        assert h.last_request()[-1] == {"role": "user", "content": "I need to, um"}
        notes = [m["message"] for m in browser.messages[start:] if m.get("type") == "event"]
        assert any("mid-thought" in note for note in notes)


async def test_an_answer_that_is_missing_a_piece_is_waited_for(app, channel, browser, settings):
    fast_turns(settings)
    async with Harness(app, channel, browser, lambda m: (DOB_QUESTION, [])) as h:
        start = await h.caller_says("Hi, I need to move my appointment.")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        await h.settle()
        calls = len(h.brain.calls)
        await pause(h, "Sure.")  # agreed to answer, has not answered
        await h.settle(0.2)
        assert h.call.active is None and len(h.brain.calls) == calls
        await pause(h, "Sure. It's November 2nd.")  # a date of birth with no year yet
        await h.settle(0.2)
        assert h.call.active is None and len(h.brain.calls) == calls
        start = browser.mark()
        await pause(h, "Sure. It's November 2nd, 1975.")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert h.last_request()[-1] == {"role": "user", "content": "Sure. It's November 2nd, 1975."}


async def test_a_sentence_with_nothing_to_act_on_gets_the_middle_wait(app, channel, browser, settings):
    fast_turns(settings, complete=40, unsure=300, draft_lead=250)
    async with Harness(app, channel, browser, echo_script) as h:
        start = browser.mark()
        await pause(h, "Hi, Maya. I'm calling about my husband.")
        await h.settle(0.15)  # a finished request would have been answered by now
        assert h.call.active is None
        assert h.call.spec is not None, "a reply is drafted while she waits"
        metric = await browser.wait_new(start, lambda m: m.get("type") == "metric")
        assert metric["turn_verdict"] == "unsure" and metric["head_start_ms"] > 100


async def test_the_silence_is_counted_from_when_the_voice_really_stopped(app, channel, browser, settings):
    fast_turns(settings, complete=250)
    async with Harness(app, channel, browser, echo_script) as h:
        start = browser.mark()
        # The browser reports the end of speech only after hearing 250 ms of quiet; that quiet counts.
        await pause(h, "Do you take MetLife?", quiet_ms=250)
        metric = await browser.wait_new(start, lambda m: m.get("type") == "metric", timeout=1)
        assert 250 <= metric["turn_silence_ms"] < 400


async def test_words_that_are_already_being_answered_are_not_heard_twice(app, channel, browser, settings):
    fast_turns(settings)
    async with Harness(app, channel, browser, echo_script, first_token_delay=0.4) as h:
        start = browser.mark()
        await pause(h, "Do you take MetLife")
        await h.settle(0.25)
        reply = h.call.active
        assert reply is not None, "ended on the words, ahead of the transcriber"
        # The transcriber is still on the same segment: it repeats it, tidies it, then closes it.
        await h.stt.emit("partial", "Do you take MetLife?")
        await h.stt.emit("eager_eot", "Do you take MetLife?", 0.7)
        await h.stt.emit("committed", "Do you take MetLife?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        await h.settle()
        assert not reply.cancelled and len(h.brain.calls) == 1
        assert [m["content"] for m in h.call.history.messages if m["role"] == "user"][-1] == "Do you take MetLife"
        assert h.call.pending == [] and h.call.partial == ""


async def test_a_caller_who_carries_on_after_an_early_end_is_one_turn(app, channel, browser, settings):
    fast_turns(settings)
    async with Harness(app, channel, browser, echo_script, first_token_delay=0.3) as h:
        await pause(h, "Do you take MetLife?")
        await h.settle(0.2)
        first = h.call.active
        assert first is not None and not first.audio_sent
        start = browser.mark()
        # Same segment at the transcriber, now with more words on the end.
        await h.voice("speech_start")
        await h.stt.emit("partial", "Do you take MetLife? And are you open")
        await h.settle()
        assert first.cancelled and h.call.partial == "And are you open"
        await h.stt.emit("partial", "Do you take MetLife? And are you open on Saturdays?")
        await h.voice("speech_end")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert h.last_request()[-1] == {"role": "user", "content": "Do you take MetLife? And are you open on Saturdays?"}
        await h.stt.emit("committed", "Do you take MetLife? And are you open on Saturdays?")
        await h.settle()
        assert len([m for m in h.call.history.messages if m["role"] == "user" and "MetLife" in str(m["content"])]) == 1


async def test_a_transcript_corrected_after_the_turn_ended_is_answered_as_corrected(app, channel, browser, settings):
    fast_turns(settings)
    async with Harness(app, channel, browser, lambda m: (DOB_QUESTION, []), first_token_delay=0.25) as h:
        start = await h.caller_says("Hi, I need to move my appointment.")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        await h.settle()
        h.brain.first_token_delay = 0.25
        await pause(h, "June 2nd, 1990.")  # the transcriber's first guess at "nineteen ninety-five"
        await h.settle(0.15)
        wrong = h.call.active
        assert wrong is not None and wrong.user_text == "June 2nd, 1990."
        start = browser.mark()
        await h.stt.emit("partial", "June 2nd, 1995.")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert wrong.cancelled
        assert h.last_request()[-1] == {"role": "user", "content": "June 2nd, 1995."}
        users = [m["content"] for m in h.call.history.messages if m["role"] == "user"]
        assert "June 2nd, 1990." not in users


async def test_a_stray_word_with_no_voice_behind_it_does_not_cut_the_reply_off(app, channel, browser, settings):
    fast_turns(settings)
    async with Harness(app, channel, browser, lambda m: ("We take MetLife and most other plans.", [])) as h:
        browser.autoplay = False
        start = browser.mark()
        await pause(h, "Do you take MetLife?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        run = h.call.active
        assert run is not None and run.audio_sent
        # The transcriber closes the segment, then imagines a word. Nobody has made a sound.
        await h.stt.emit("committed", "Do you take MetLife?")
        await h.stt.emit("partial", "I")
        await h.settle()
        assert h.call.active is run and not run.cancelled
        await h.stt.emit("committed", "")
        await browser.finish_playback(run.id)
        await h.settle()
        assert len(h.brain.calls) == 1 and h.call.state == "listening"
        # The same word with a voice behind it is the caller cutting in.
    async with Harness(app, channel, browser, lambda m: ("We take MetLife and most other plans.", [])) as h:
        browser.autoplay = False
        start = browser.mark()
        await pause(h, "Do you take MetLife?")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        run = h.call.active
        await h.voice("speech_start", paused=True)
        await h.stt.emit("partial", "Wait")
        await h.settle()
        assert run.cancelled and h.call.active is None


async def test_booking_waits_for_a_longer_silence_than_speaking_does(app, channel, browser, settings, ehr):
    fast_turns(settings)
    settings.turn_action_wait_ms = 400
    slot = ehr.find_open_slots(appointment_type="cleaning")["slots"][0]["slot_id"]

    def script(messages):
        last = messages[-1]
        if last["role"] == "system":
            return "Are you still there?", []
        if last["role"] == "user" and not isinstance(last["content"], str):
            return "You're all set.", []
        said = [m["content"] for m in messages if m["role"] == "user" and isinstance(m["content"], str)]
        if "wait" in said[-1].lower():
            return "No problem, what would you like instead?", []
        return "Booking that now.", [
            tool_use("find_patient", last_name="Chen", date_of_birth="1988-03-14"),
            tool_use("book_appointment", patient_id="P-1001", slot_id=slot, appointment_type="cleaning"),
        ]

    async with Harness(app, channel, browser, script) as h:
        before = len(ehr.appointments)
        await pause(h, "Yes, book it.")
        await h.settle(0.2)
        assert h.call.active is not None, "she has started on the reply"
        assert len(ehr.appointments) == before, "but has not booked anything yet"
        start = browser.mark()
        await h.voice("speech_start")
        await h.stt.emit("partial", "Yes, book it. Actually, wait.")
        await h.voice("speech_end")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end", timeout=3)
        await h.settle(0.5)
        assert len(ehr.appointments) == before, "the change of mind arrived in time"

    async with Harness(app, channel, browser, script) as h:
        before = len(ehr.appointments)
        start = browser.mark()
        await pause(h, "Yes, book it.")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end", timeout=3)
        await h.settle()
        assert len(ehr.appointments) == before + 1


async def test_the_transcribers_own_end_of_turn_can_still_be_used_alone(app, channel, browser, settings):
    fast_turns(settings)
    settings.turn_detection = "transcriber"
    async with Harness(app, channel, browser, echo_script) as h:
        calls = len(h.brain.calls)
        await pause(h, "What time do you close on Saturdays?")
        await h.settle(0.3)
        assert h.call.active is None and len(h.brain.calls) == calls, "words alone do not end the turn in this mode"
        start = browser.mark()
        await h.stt.emit("committed", "I'd like to book a")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert h.last_request()[-1] == {"role": "user", "content": "I'd like to book a"}


async def test_the_transcriber_closing_a_segment_late_does_not_end_a_turn_the_caller_has_resumed(app, channel, browser, settings):
    # Seen on recorded calls: the transcriber closes on a long pause, and the news arrives just
    # after the caller has started speaking again, with a reply already drafted and ready to play.
    fast_turns(settings, complete=200)
    async with Harness(app, channel, browser, echo_script) as h:
        await pause(h, "I'm not ready to book anything today.")
        await h.settle(0.1)  # a pause, shorter than a finished thought needs
        await h.voice("speech_start")
        await h.stt.emit("committed", "I'm not ready to book anything today.")
        await h.settle(0.3)
        assert h.call.active is None, "she does not start talking over them"
        start = browser.mark()
        await h.stt.emit("partial", "Do you take MetLife?")
        await h.voice("speech_end")
        await browser.wait_new(start, lambda m: m.get("type") == "audio_end")
        assert h.last_request()[-1] == {"role": "user", "content": "I'm not ready to book anything today. Do you take MetLife?"}


async def test_a_voice_detector_stuck_on_noise_does_not_hold_the_turn_open(app, channel, browser, settings, monkeypatch):
    from receptionist.engines import cascade

    monkeypatch.setattr(cascade, "NOISE_S", 0.15)
    fast_turns(settings)
    async with Harness(app, channel, browser, echo_script) as h:
        start = browser.mark()
        await h.voice("speech_start")  # ...and it never reports the end
        await h.stt.emit("partial", "What time do you close?")
        await h.stt.emit("committed", "What time do you close?")  # the transcriber heard them stop
        await h.settle(0.05)
        assert h.call.active is None, "sound that has only just started could be the caller"
        metric = await browser.wait_new(start, lambda m: m.get("type") == "metric")
        assert metric["turn_ended_by"] == "transcriber"
