"""Engine 2: speech-to-text -> Claude -> text-to-speech, with its own turn-taking.

A cascade gives you any voice and any brain, but nothing manages the conversation
for you. This module is that manager. Three ideas carry it:

1. **Draft early, release late.** When the transcriber thinks the caller is
   *probably* done, a reply is generated all the way to audio but held back
   (a "speculative run"). If the caller keeps talking it is discarded; if the
   turn is confirmed it is released at once. Tools that change anything wait for
   confirmation, so a discarded draft never books an appointment.

2. **Stop instantly, decide a moment later.** The browser pauses playback the
   instant the caller makes a sound. Real words confirm the interruption and the
   rest of the reply is thrown away; a cough or "mm-hmm" lets it resume.

3. **Remember only what was heard.** After an interruption the history keeps just
   the words that were actually played, so the model never believes it said
   something the caller did not hear.

All state changes happen on one task that drains an inbox, so the logic below can
be read top to bottom without worrying about interleaving.
"""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import json
import struct
import time
from typing import Any

from ..calls import AppState, CallSession, ClientChannel, NudgePolicy
from ..ehr import PROVIDERS
from ..history import CONNECTED_PLACEHOLDER, SILENCE_PLACEHOLDER, WAITING_PLACEHOLDER, History, truncate_to_heard
from ..lookups import TIMEOUT_LINE, TIMEOUT_LINE_CHANGE, CheckIns, acknowledgement, direct_reply, lookup_signal, still_means_it
from ..prompts import (
    FALLBACK_CANNOT_HELP,
    FALLBACK_TROUBLE,
    GREETING_TEXT,
    cascade_system,
    interruption_note,
    lookup_back_note,
    lookup_pending_note,
    silence_note,
)
from ..normalize import normalize
from ..text import SentenceChunker, SpokenTracker, asks_for_time, is_backchannel, looks_like_echo, norm_key, repeats_tail, words
from ..tools import ToolOutcome
from .brain import BrainError, TextDelta, ToolStart
from .stt import SAMPLE_RATE as INPUT_SAMPLE_RATE
from .stt import STTError, STTEvent
from .tts import TTSError

MAX_TOOL_ROUNDS = 6
# After a turn is committed, the transcriber can re-emit its last words for about this long.
REPEAT_WINDOW_S = 2.0
# A turn put back in the queue (something cut in before the reply began) is answered anyway
# once this long has passed with no new words and the caller not speaking.
PENDING_GRACE_S = 1.2
# Words that fill a wait carry this key instead of a round number: the caller hears
# them, but they are not the model's own words and never enter its history.
FILLER = "filler"
# A tool that answers inside this needs no acknowledgement written for it.
ACK_GRACE_S = 0.25
# Text handed to the voice is audible about this much later.
VOICE_LAG_S = 0.5
# Once a result is in, the model's first sentence about it is this far from being heard.
PHRASING_S = 1.2
_run_ids = itertools.count(1)


def _now() -> float:
    return time.perf_counter()


@dataclasses.dataclass(eq=False)
class Wait:
    """One batch of tool calls in flight, and what the caller has been told about it so far."""

    task: asyncio.Future  # resolves to the batch's outcomes, in order
    uses: list[dict]
    started: float
    lines: tuple  # (first check-in, (second check-in, its continuation))
    fillers: int = 0  # check-in lines spoken
    not_before: float = 0.0  # no further check-in before this moment
    quiet: bool = False  # we asked the caller something as it started: the silence is theirs

    def keys(self) -> set[str]:
        return {_use_key(use) for use in self.uses}


def _audible_seconds(pcm: bytes, rate: int, floor: int = 500) -> float:
    """How far into this PCM16 audio its last audible sample is (0 if it is all silence)."""
    for at in range(len(pcm) - 2, -1, -96):  # look back 2 ms at a time
        if abs(int.from_bytes(pcm[at : at + 2], "little", signed=True)) > floor:
            return (at // 2 + 1) / rate
    return 0.0


def _use_key(use: dict) -> str:
    return str(use.get("name")) + json.dumps(use.get("input"), sort_keys=True, default=str)


class Run:
    """One spoken response: a reply to the caller, a nudge, the greeting, or the result of a lookup that outlived its reply."""

    def __init__(self, kind: str, *, user_text: str = "", note: str | None = None, fixed_text: str | None = None) -> None:
        self.id = next(_run_ids)
        self.kind = kind  # "reply" | "nudge" | "greeting" | "result"
        self.user_text = user_text
        self.key = norm_key(user_text)
        self.note = note  # phone-system note that goes to the model with this turn
        self.interruption: str | None = None  # the part of `note` about being cut off, if any
        self.fixed_text = fixed_text  # speak exactly this, no model call
        self.is_fallback = False
        self.task: asyncio.Task | None = None
        self.tool_task: asyncio.Future | None = None
        # Output gate. Nothing reaches the caller until the run is released; side
        # effects additionally wait for `confirmed`.
        self.lock = asyncio.Lock()
        self.confirmed = asyncio.Event()
        self.released = False
        self.held = False
        self.hold_deadline: float | None = None  # a response is held at most once, for a bounded time
        self.hold_spent = False
        self.outbox: list[tuple[str, Any]] = []
        # What was produced, and how much of it was heard.
        self.tracker = SpokenTracker()
        self.produced: list[dict] = []
        self.spoken_text = ""
        self.side_effects = False
        self.end_call = False
        self.audio_sent = False
        self.audio_started = False
        self.played_ms = 0.0
        self.generated = False
        self.finished = False
        self.cancelled = False
        self.play_head = 0.0  # when the audio sent so far will have finished playing (our estimate)
        self.busy_until = 0.0  # ...and when the last audible sound in it will have been heard
        self.waiting_on: Wait | None = None  # the tool calls this response is waiting for right now
        self.changing = False  # ...and whether they change anything (if so they are allowed to finish)
        self.asked: set[str] = set()  # every tool call this response has made
        self.marks: dict[str, float] = {"created": _now()}
        self.tool_rounds: list[tuple[int, list[str]]] = []  # (round, tool names) for each tool batch that ran

    @property
    def live(self) -> bool:
        return not self.finished and not self.cancelled


class CascadeCall(CallSession):
    engine = "cascade"

    def __init__(
        self,
        app: AppState,
        channel: ClientChannel,
        caller_phone: str | None = None,
        *,
        stt: Any = None,
        tts: Any = None,
        brain: Any = None,
    ) -> None:
        super().__init__(app, channel, caller_phone)
        self.history = History()
        self.system = cascade_system(app.ehr, self.ctx)
        self.tools = app.registry.anthropic_tools(direct_offers=self.settings.lookup_direct_offers)
        self.stt = stt
        self.tts = tts
        self.brain = brain
        self.nudges = NudgePolicy(self.settings, self._nudge_due)
        self._inbox: asyncio.Queue[tuple] = asyncio.Queue()
        self._background: set[asyncio.Task] = set()
        # Turn state
        self.pending: list[str] = []  # committed caller text not yet answered
        self.partial = ""  # caller text still being spoken
        self.spec: Run | None = None  # drafted, not yet released
        self.active: Run | None = None  # confirmed: generating or playing
        self.pending_note: str | None = None
        # Lookups an interrupted reply left running. The caller was told we were looking,
        # so each stays here until its result has been said.
        self.owed: list[Wait] = []
        self.check_ins = CheckIns()
        self._lookups: set[asyncio.Future] = set()  # read-only tool batches in flight, whoever wanted them
        self._probed: set[str] = set()  # early lookups already started for the words now being spoken
        self._early: list[tuple[str, list[dict]]] = []  # (the words so far, the lookups the model chose for them)
        self.user_speaking = False
        self._vad_seen = False  # has the browser ever reported voice activity?
        self._last_voice_at = 0.0
        self.state = "idle"
        self.last_agent_text = ""
        self._segment_dismissed = False
        self._hold_timer: asyncio.Task | None = None
        self._drain_timer: asyncio.Task | None = None
        self._pending_timer: asyncio.Task | None = None
        self._last_stt_at = 0.0  # when the transcriber last reported any words
        self._flush_waiters: dict[int, asyncio.Future] = {}
        self._bubble = 1
        self._last_caption: tuple | None = None
        self._fatal_error: str | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def _build_providers(self) -> None:
        if self.settings.mock:
            from .mock import MockBrain, MockSTT, MockTTS

            self.stt = self.stt or MockSTT(self._stt_event)
            self.tts = self.tts or MockTTS()
            self.brain = self.brain or MockBrain()
            return
        if self.stt is None:
            from .stt import ScribeSTT

            self.stt = ScribeSTT(self.settings, self._stt_event)
        if self.tts is None:
            from .tts import ElevenTTS

            self.tts = ElevenTTS(self.settings)
        if self.brain is None:
            if self.app.brain is None:
                from .brain import ClaudeBrain

                self.app.brain = ClaudeBrain(self.settings)
            self.brain = self.app.brain

    async def run(self, start: dict) -> None:
        self._build_providers()
        await self.emit(
            "ready",
            call_id=self.call_id,
            engine=self.engine,
            input_sample_rate=INPUT_SAMPLE_RATE,
            output_sample_rate=self.tts.sample_rate,
            models={
                "stt": "mock" if self.settings.mock else self.settings.eleven_stt_model,
                "llm": "mock" if self.settings.mock else self.settings.claude_model,
                "tts": "mock" if self.settings.mock else self.settings.eleven_tts_model,
            },
        )
        await self.emit("ehr", **self.app.ehr.snapshot())
        self.start_prefetch()
        try:
            self.tts.prewarm()
            self._spawn(self._start_stt())
            self._spawn(self.brain.prewarm(system=self.system, tools=self.tools))
            self._start_run(Run("greeting", fixed_text=GREETING_TEXT))
            while not self.ended.is_set():
                item = await self._inbox.get()
                try:
                    await self._dispatch(item)
                except Exception as err:  # one bad event must not end the call
                    await self.note(f"Internal error handling {item[0]}: {type(err).__name__}: {err}", "error")
        finally:
            await self._shutdown()

    async def _start_stt(self) -> None:
        try:
            await self.stt.start()
            names = [p.last for p in PROVIDERS.values()] + [p.first for p in PROVIDERS.values() if p.role == "hygienist"]
            if self.ctx.caller_phone:
                for patient in self.app.ehr.patient_by_phone(self.ctx.caller_phone):
                    names += [patient.first_name, patient.last_name]
            await self.stt.set_keyterms(["Willow Creek", *names])
        except STTError as err:
            self._post("fatal", str(err))

    def _spawn(self, coro: Any) -> asyncio.Task:
        task = asyncio.ensure_future(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    def _post(self, *item: Any) -> None:
        self._inbox.put_nowait(item)

    async def _stt_event(self, event: STTEvent) -> None:
        self._post("stt", event)

    async def _nudge_due(self, level: int, seconds: float) -> None:
        self._post("nudge", level, seconds)

    async def _shutdown(self) -> None:
        self.nudges.disarm()
        for timer in (self._hold_timer, self._drain_timer, self._pending_timer):
            if timer is not None:
                timer.cancel()
        for run in (self.spec, self.active):
            if run is not None:
                await self._cancel_run(run)
        leftover = [*self._background, *self._lookups]
        for task in leftover:
            task.cancel()
        await asyncio.gather(*leftover, return_exceptions=True)
        for provider in (self.stt, self.tts):
            if provider is not None:
                try:
                    await provider.close()
                except Exception:
                    pass
        if not self.ended.is_set():
            await self.finish(self._fatal_error or "call ended")

    async def _end(self, reason: str) -> None:
        if not self.ended.is_set():
            self.nudges.disarm()
            await self.finish(reason)

    # ------------------------------------------------------------------
    # Input from the browser
    # ------------------------------------------------------------------
    async def on_client_audio(self, data: bytes) -> None:
        if self.stt is not None and not self.ended.is_set():
            await self.stt.send_audio(data)

    async def on_client_json(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "playback":
            # Position reports are applied immediately (an interruption in progress
            # is waiting on them); lifecycle events go through the inbox.
            run = self.active
            played = float(msg.get("played_ms") or 0)
            if run is not None and run.id == msg.get("response_id"):
                run.played_ms = max(run.played_ms, played)
            if msg.get("event") == "flushed":
                waiter = self._flush_waiters.pop(int(msg.get("response_id") or 0), None)
                if waiter is not None and not waiter.done():
                    waiter.set_result(played)
            elif msg.get("event") in ("started", "drained"):
                self._post("client", msg)
        elif kind in ("activity", "hangup", "latency", "debug_say"):
            self._post("client", msg)

    async def _dispatch(self, item: tuple) -> None:
        kind = item[0]
        if kind == "stt":
            await self._on_stt(item[1])
        elif kind == "client":
            await self._on_client(item[1])
        elif kind == "generated":
            await self._on_generated(item[1])
        elif kind == "failed":
            await self._on_failed(item[1], item[2])
        elif kind == "nudge":
            await self._on_nudge(item[1], item[2])
        elif kind == "hold_expired":
            await self._on_hold_expired(item[1])
        elif kind == "pending_expired":
            await self._on_pending_expired()
        elif kind == "lookup_back":
            self._arm_nudge_if_idle()  # an owed lookup has landed: say it now if the floor is free
        elif kind == "drain_timeout":
            await self._on_drain_timeout(item[1])
        elif kind == "fatal":
            self._fatal_error = item[1]
            await self.emit("error", message=item[1])
            await self._end(f"error: {item[1]}")

    async def _on_client(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "hangup":
            await self._end(str(msg.get("reason") or "caller hung up"))
        elif kind == "latency":
            self.record_latency(float(msg.get("ms") or 0))
        elif kind == "debug_say" and self.settings.mock and hasattr(self.stt, "say"):
            self._spawn(self.stt.say(str(msg.get("text") or "")))
        elif kind == "activity" and msg.get("who") == "user":
            await self._on_caller_activity(msg)
        elif kind == "playback":
            run = self.active
            if run is None or run.id != msg.get("response_id") or not run.live:
                return
            if msg.get("event") == "started" and not run.audio_started:
                run.audio_started = True
                run.marks["heard"] = _now()
                await self._set_state("speaking")
                await self._send_metrics(run)
            elif msg.get("event") == "drained" and run.generated:
                await self._complete(run)

    # ------------------------------------------------------------------
    # The caller: transcripts
    # ------------------------------------------------------------------
    def _turn_text(self) -> str:
        return " ".join([*self.pending, self.partial]).strip()

    async def _caption_caller(self, *, final: bool, dismissed: bool = False) -> None:
        caption = (self._bubble, self._turn_text(), final, dismissed)
        if caption != self._last_caption:
            self._last_caption = caption
            await self.emit("caption", role="user", id=f"u{self._bubble}", text=caption[1], mode="replace", final=final, dismissed=dismissed)
        if final or dismissed:
            self._bubble += 1

    async def _on_stt(self, event: STTEvent) -> None:
        if event.kind == "ready":
            await self.note(f"Speech-to-text ready ({event.message}).")
            return
        if event.kind == "error":
            if event.fatal:
                self._post("fatal", event.message)
            else:
                await self.note(event.message, "error")
            return
        text = event.text.strip()
        self.log.write("stt", event=event.kind, text=text, prob=event.prob)
        if text:
            self._last_stt_at = _now()
            if self._repeats_turn_being_answered(text):
                # The transcriber re-emitted the end of the turn that was just committed. It is
                # not new speech, so it must neither cut the reply off nor linger as a half-heard turn.
                if event.kind == "committed":
                    self.partial = ""
                self.log.write("dismissed", text=text, why="repeat of the turn being answered")
                return

        if event.kind == "partial":
            if text == self.partial:
                return
            self.partial = text
            if not text:
                return
            self.nudges.caller_spoke()
            await self._caption_caller(final=False)
            if self.spec is not None and self.spec.key != norm_key(self._turn_text()):
                await self._discard_spec("caller kept talking")
            await self._caller_has_floor(text)
            self._maybe_probe()

        elif event.kind == "eager_eot":
            if text:
                self.partial = text
            if not self.partial:
                return
            self.nudges.caller_spoke()
            await self._caption_caller(final=False)
            if await self._caller_has_floor(self.partial) and self.settings.speculative:
                await self._draft_reply()

        elif event.kind == "turn_resumed":
            if text:
                self.partial = text
            await self._discard_spec("turn resumed")
            await self._caption_caller(final=False)

        elif event.kind == "committed":
            self.partial = ""
            self._probed.clear()
            dismissed_earlier, self._segment_dismissed = self._segment_dismissed, False
            if not text:
                # Whatever cut in came to nothing. If it had stopped a reply before it began,
                # the caller's earlier words are still waiting for an answer.
                await self._answer_pending()
                self._arm_nudge_if_idle()
                return
            agent_text = self.active.spoken_text if self.active is not None else self.last_agent_text
            if dismissed_earlier and (is_backchannel(text) or self._is_echo(text, agent_text)):
                await self._drop_segment(text)
                return
            if not await self._caller_has_floor(text):
                self._segment_dismissed = False
                await self._drop_segment(text)
                return
            self.nudges.caller_spoke()
            self.pending.append(text)
            await self._caption_caller(final=True)
            self.log.say("caller", text)
            await self._commit_turn()

    async def _drop_segment(self, text: str) -> None:
        """Committed speech that was only a listening noise or the agent's own echo."""
        await self._discard_spec("not a real turn")
        self.pending.append(text)
        await self._caption_caller(final=True, dismissed=True)
        self.pending.pop()
        self.log.write("dismissed", text=text)
        self._arm_nudge_if_idle()

    def _repeats_turn_being_answered(self, text: str) -> bool:
        run = self.active
        if run is None or not run.live or run.kind != "reply":
            return False
        just_committed = _now() - run.marks.get("confirmed", 0.0) < REPEAT_WINDOW_S
        return just_committed and repeats_tail(text, run.user_text)

    async def _answer_pending(self) -> None:
        """Answer words that were put back in the queue when something cut in ahead of the reply."""
        if self.pending and not (self.active is not None and self.active.live):
            self._cancel_pending_timer()
            await self._commit_turn()

    def _arm_pending_timer(self) -> None:
        self._cancel_pending_timer()

        async def wait() -> None:
            await asyncio.sleep(PENDING_GRACE_S)
            self._post("pending_expired")

        self._pending_timer = asyncio.ensure_future(wait())

    def _cancel_pending_timer(self) -> None:
        if self._pending_timer is not None:
            self._pending_timer.cancel()
            self._pending_timer = None

    async def _on_pending_expired(self) -> None:
        """Words cut in before a reply started, and no finished turn followed them.

        Without this the caller's earlier words would wait in the queue for a transcript
        that never comes, and the call would sit in silence (the silence nudges hold off
        while a turn is queued). A phantom word after the end of a turn is the usual cause.
        """
        self._pending_timer = None
        if not self.pending or (self.active is not None and self.active.live):
            return
        if self.user_speaking or _now() - self._last_stt_at < PENDING_GRACE_S:
            self._arm_pending_timer()  # still talking, or still being transcribed: look again shortly
            return
        self.partial = ""  # the words that cut in never became a turn
        await self._commit_turn()

    async def _caller_has_floor(self, text: str) -> bool:
        """Make sure the agent is not talking over `text`. False if the text is not a real interruption."""
        run = self.active
        if run is None or not run.live:
            return True
        if is_backchannel(text):
            self._segment_dismissed = True
            return False
        if self._is_echo(text, run.spoken_text) and run.audio_sent:
            self._segment_dismissed = True
            return False
        await self._interrupt(run)
        return True

    def _is_echo(self, text: str, agent_text: str) -> bool:
        """Is this transcript the agent's own voice leaking from the speakers into the microphone?

        Two signals have to agree: the words are a run of what the agent just said,
        and the browser (whose microphone signal is echo-cancelled) heard no voice.
        A caller who answers "Friday" while the agent is still listing Friday as an
        option trips the first signal but not the second, and is not ignored.
        """
        if not self.settings.echo_guard or not looks_like_echo(text, agent_text):
            return False
        return not self._caller_voice_recent()

    def _caller_voice_recent(self) -> bool:
        if not self._vad_seen:
            return True  # no activity reports from the browser: trust the transcript
        window = self.settings.echo_voice_window_ms / 1000
        return self.user_speaking or (_now() - self._last_voice_at) < window

    # ------------------------------------------------------------------
    # The caller: voice activity reported by the browser
    # ------------------------------------------------------------------
    async def _on_caller_activity(self, msg: dict) -> None:
        event = msg.get("event")
        run = self.active
        self._vad_seen = True
        self._last_voice_at = _now()
        if event == "speech_start":
            self.user_speaking = True
            self.nudges.disarm()
            if run is not None and run.live and not run.hold_spent:
                if run.audio_sent and msg.get("paused"):
                    # The browser already paused playback. Wait briefly for real words.
                    run.held = True
                    self._arm_hold(run, self.settings.hold_max_ms)
                elif not run.audio_sent:
                    # Nothing has played yet: don't start talking over the caller.
                    async with run.lock:
                        run.released = False
                    run.held = True
                    self._arm_hold(run, self.settings.hold_max_ms)
        elif event == "speech_end":
            self.user_speaking = False
            if run is not None and run.live and run.held:
                self._arm_hold(run, self.settings.hold_after_speech_end_ms)
            elif self.settings.mock and hasattr(self.stt, "demo_utterance") and (run is None or not run.live):
                self._spawn(self.stt.demo_utterance())
            self._arm_nudge_if_idle()

    def _arm_hold(self, run: Run, ms: int) -> None:
        if self._hold_timer is not None:
            self._hold_timer.cancel()
        now = _now()
        if run.hold_deadline is None:
            run.hold_deadline = now + self.settings.hold_max_ms / 1000
        delay = max(0.0, min(run.hold_deadline, now + ms / 1000) - now)

        async def wait() -> None:
            await asyncio.sleep(delay)
            self._post("hold_expired", run.id)

        self._hold_timer = asyncio.ensure_future(wait())

    def _cancel_hold(self) -> None:
        if self._hold_timer is not None:
            self._hold_timer.cancel()
            self._hold_timer = None

    async def _on_hold_expired(self, run_id: int) -> None:
        run = self.active
        if run is None or run.id != run_id or not run.held or not run.live:
            return
        # No real words followed the sound: it was a cough, a noise, or "mm-hmm". Carry on.
        run.held = False
        run.hold_spent = True  # background noise must not stall the same response twice
        self.log.write("hold_released", response_id=run.id)
        if run.audio_sent:
            await self.emit("audio_resume", response_id=run.id)
        await self._release(run)

    # ------------------------------------------------------------------
    # Turn decisions
    # ------------------------------------------------------------------
    async def _draft_reply(self) -> None:
        """Start generating a reply before the turn is confirmed."""
        text = self._turn_text()
        if not text or (self.active is not None and self.active.live):
            return
        if self.spec is not None:
            if self.spec.key == norm_key(text):
                return
            await self._discard_spec("transcript changed")
        self.spec = self._reply_run(text)
        self.log.write("draft_started", response_id=self.spec.id, text=text)
        self._launch(self.spec)

    async def _discard_spec(self, why: str) -> None:
        spec, self.spec = self.spec, None
        if spec is not None:
            self.log.write("draft_discarded", response_id=spec.id, why=why)
            await self._cancel_run(spec)

    async def _commit_turn(self) -> None:
        """The caller's turn is over: release the drafted reply, or start one now."""
        if self.active is not None and self.active.live:
            return
        text = " ".join(self.pending).strip()
        if not text:
            return
        self.pending = []
        spec, self.spec = self.spec, None
        if spec is not None and spec.key == norm_key(text) and not spec.cancelled:
            run = spec
        else:
            if spec is not None:
                self.log.write("draft_discarded", response_id=spec.id, why="final transcript differed")
                await self._cancel_run(spec)
            run = self._reply_run(text)
            self._launch(run)
        if asks_for_time(text):
            self.nudges.caller_asked_for_time()
        self.active = run
        run.marks["confirmed"] = _now()
        run.confirmed.set()
        await self._set_state("thinking")
        await self._release(run)
        if run.generated and run.tracker.audio_ms <= 0:
            await self._complete(run)
        elif run.generated:
            self._arm_drain_timer(run)

    def _reply_run(self, text: str) -> Run:
        """A reply to the caller's words, told about anything the phone system knows that the model does not."""
        notes = [self.pending_note]
        if self.owed:
            notes.append(lookup_pending_note(sorted({use["name"] for wait in self.owed for use in wait.uses})))
        run = Run("reply", user_text=text, note="\n\n".join(note for note in notes if note) or None)
        run.interruption = self.pending_note
        return run

    def lookups_in_flight(self) -> int:
        """Lookups the caller has been told about and not yet given the result of."""
        return len(self.owed)

    def _start_run(self, run: Run) -> None:
        """Start a run that needs no confirmation (greeting, nudge, fallback line)."""
        self.active = run
        run.marks["confirmed"] = _now()
        run.confirmed.set()
        run.released = True
        self._launch(run)

    async def _on_nudge(self, level: int, seconds: float) -> None:
        busy = (self.active is not None and self.active.live) or self.spec is not None
        if busy or self.user_speaking or self.pending or self.partial or self.owed:
            self.nudges.retract()
            return
        await self.note(f"Caller silent for {seconds:.0f}s: nudge {level} of 3.")
        self._start_run(Run("nudge", note=silence_note(level, seconds)))
        await self._set_state("thinking")

    def _arm_nudge_if_idle(self) -> None:
        busy = (self.active is not None and self.active.live) or self.spec is not None
        if busy or self.user_speaking or self.pending or self.partial or self.ended.is_set():
            return
        if self.owed:
            # The floor is free and the caller is still owed a lookup: stay with them
            # until it is back, rather than starting the silence clock.
            self._start_run(Run("result"))
        else:
            self.nudges.arm()

    # ------------------------------------------------------------------
    # Interruption
    # ------------------------------------------------------------------
    async def _interrupt(self, run: Run) -> None:
        """The caller is talking: stop this response and record what they actually heard."""
        self._cancel_hold()
        wait = run.waiting_on
        await self._cancel_run(run)
        played = run.played_ms
        if run.audio_sent:
            played = await self._flush_client(run)
        heard = run.tracker.heard(played)
        heard_text = " ".join(text for _, text in heard).strip()
        self.active = None
        self.log.write("interrupted", response_id=run.id, played_ms=round(played), heard=heard_text)
        if not heard_text and not run.side_effects:
            # Nothing reached the caller and nothing changed: as if it never happened.
            if run.kind == "reply":
                self.pending.insert(0, run.user_text)  # they were still talking; keep it as one turn
                self._arm_pending_timer()  # ...but answer it anyway if nothing more comes
            elif run.kind == "nudge":
                self.nudges.retract()
            await self.emit("caption", role="agent", id=f"a{run.id}", text="", mode="replace", dismissed=True)
        else:
            by_round: dict[int, str] = {}
            for round_index, text in heard:
                if isinstance(round_index, int):  # check-ins were heard, but are not the model's words
                    by_round[round_index] = (by_round.get(round_index, "") + " " + text).strip()
            self._commit_history(run, by_round)
            if wait is not None and not wait.task.done() and not run.changing and wait not in self.owed:
                # They were told we were looking, and the lookup is still running. It is
                # not cancelled: its result is owed, and is said as soon as it is back.
                self.owed.append(wait)
                wait.task.add_done_callback(lambda _: self._post("lookup_back"))
                self.log.write("lookup_kept", response_id=run.id, tools=[use["name"] for use in wait.uses])
            self.pending_note = interruption_note(heard_text)
            self.last_agent_text = heard_text
            self.log.say("agent", heard_text + " [interrupted]")
            await self.emit("caption", role="agent", id=f"a{run.id}", text=heard_text, mode="replace", interrupted=True)
        await self._set_state("listening")

    async def _flush_client(self, run: Run) -> float:
        """Tell the browser to drop queued audio; it answers with the exact playback position."""
        waiter: asyncio.Future = asyncio.get_running_loop().create_future()
        self._flush_waiters[run.id] = waiter
        await self.emit("audio_flush", response_id=run.id)
        try:
            return max(run.played_ms, float(await asyncio.wait_for(waiter, timeout=0.25)))
        except asyncio.TimeoutError:
            self._flush_waiters.pop(run.id, None)
            return run.played_ms

    async def _cancel_run(self, run: Run) -> None:
        run.cancelled = True
        if run.task is not None and not run.task.done():
            run.task.cancel()
        if run.task is not None:
            await asyncio.gather(run.task, return_exceptions=True)
        if run.tool_task is not None and run.changing:
            # A change that had started is allowed to finish, so the record of what it
            # did is complete. Lookups are simply left running: nothing waits on them
            # here, and whoever asks for the same thing next finds it under way or done.
            await asyncio.gather(run.tool_task, return_exceptions=True)

    # ------------------------------------------------------------------
    # Completion and history
    # ------------------------------------------------------------------
    def _commit_history(self, run: Run, heard_by_round: dict[int, str] | None) -> None:
        produced = run.produced if heard_by_round is None else truncate_to_heard(run.produced, heard_by_round)
        if run.kind == "greeting":
            user_text, note = CONNECTED_PLACEHOLDER, None
        elif run.kind == "nudge":
            user_text, note = SILENCE_PLACEHOLDER, run.note
        elif run.kind == "result":
            user_text, note = "", None  # what it produced begins with its own "caller is waiting" turn
        else:
            user_text, note = run.user_text, run.note
        # A note must be followed by an assistant turn; without one, leave it out.
        self.history.commit(user_text=user_text, note=note if produced else None, produced=produced)
        if run.interruption is not None and run.interruption == self.pending_note:
            self.pending_note = None

    async def _on_generated(self, run: Run) -> None:
        if run is not self.active or not run.live:
            return
        if run.tracker.audio_ms <= 0:
            await self._complete(run)  # nothing to play (for example a bare end_call)
        else:
            self._arm_drain_timer(run)

    def _arm_drain_timer(self, run: Run) -> None:
        """Safety net in case the browser never reports that playback finished."""
        if self._drain_timer is not None:
            self._drain_timer.cancel()
        remaining = max(0.0, run.tracker.audio_ms - run.played_ms) / 1000 + 4.0

        async def wait() -> None:
            await asyncio.sleep(remaining)
            self._post("drain_timeout", run.id)

        self._drain_timer = asyncio.ensure_future(wait())

    async def _on_drain_timeout(self, run_id: int) -> None:
        run = self.active
        if run is None or run.id != run_id or not run.live:
            return
        if run.held or not run.released:
            self._arm_drain_timer(run)
            return
        await self._complete(run)

    async def _complete(self, run: Run) -> None:
        """The response was heard in full."""
        if not run.live:
            return
        run.finished = True
        self._cancel_hold()
        if self._drain_timer is not None:
            self._drain_timer.cancel()
            self._drain_timer = None
        self._commit_history(run, None)
        self.last_agent_text = run.spoken_text
        self.log.say("agent", run.spoken_text)
        self.active = None
        await self._set_state("listening")
        if run.end_call or self.ctx.end_call_requested:
            await self._end("agent ended the call")
        elif run.kind == "nudge" and self.nudges.level >= 3:
            await self._end("no response from caller")
        elif self.pending:
            await self._commit_turn()
        else:
            self._arm_nudge_if_idle()

    async def _on_failed(self, run: Run, message: str) -> None:
        self.log.write("run_failed", response_id=run.id, error=message)
        if run.cancelled:
            return
        if run is self.spec:
            self.spec = None  # a fresh attempt is made when the turn is confirmed
            return
        if run is not self.active:
            return
        await self.note(message, "error")
        if run.is_fallback or run.kind == "greeting":
            # We cannot even speak: surface it and stop.
            self._post("fatal", message)
            return
        run.cancelled = True
        self.active = None
        if run.tracker.total_chars:
            self._commit_history(run, {0: run.spoken_text})
            self._arm_nudge_if_idle()
            await self._set_state("listening")
            return
        fallback = Run("reply", user_text=run.user_text, note=run.note, fixed_text=FALLBACK_TROUBLE)
        fallback.interruption = run.interruption
        fallback.is_fallback = True
        self._start_run(fallback)

    # ------------------------------------------------------------------
    # Generating a response
    # ------------------------------------------------------------------
    def _launch(self, run: Run) -> None:
        run.task = asyncio.ensure_future(self._run(run))

    async def _run(self, run: Run) -> None:
        try:
            await self._generate(run)
            run.generated = True
            await self._emit(run, "audio_end", None)
            self._post("generated", run)
        except asyncio.CancelledError:
            raise
        except (BrainError, TTSError) as err:
            self._post("failed", run, str(err))
        except Exception as err:
            self._post("failed", run, f"{type(err).__name__}: {err}")

    async def _generate(self, run: Run) -> None:
        stream = await self.tts.open()
        pump = asyncio.ensure_future(self._pump(run, stream))
        try:
            if run.fixed_text is not None:
                await self._say(run, stream, 0, run.fixed_text, flush=True)
                run.produced = [{"role": "assistant", "content": [{"type": "text", "text": run.fixed_text}]}]
            else:
                await self._converse(run, stream)
            await stream.finish()
            await pump
        except BaseException:
            pump.cancel()
            await stream.abort()
            await asyncio.gather(pump, return_exceptions=True)
            raise

    async def _converse(self, run: Run, stream: Any) -> None:
        """Model -> sentences -> voice, looping through tool calls."""
        if run.kind == "nudge":
            base = self.history.preview(user_text=SILENCE_PLACEHOLDER, note=run.note)
        elif run.kind == "result":
            base = self.history.preview()
            if not await self._report_owed(run, stream, 0):
                return
        else:
            base = self.history.preview(user_text=run.user_text, note=run.note)
        first_round = 0
        early = self._early_lookups_for(run.user_text) if run.kind == "reply" else None
        if early:
            # The model already chose these lookups for the first part of this very turn,
            # and their results are in. That was its first pass: go straight to the second.
            run.produced.append({"role": "assistant", "content": early})
            run.marks["tools0_start"] = _now()
            await self._await_tools(run, stream, 0, early, "", False, False)
            run.marks["tools0_done"] = _now()
            run.tool_rounds.append((0, [use["name"] for use in early]))
            self.log.write("early_lookup_used", response_id=run.id, tools=[use["name"] for use in early])
            first_round = 1
        for round_index in range(first_round, MAX_TOOL_ROUNDS):
            chunker = SentenceChunker()
            done = None
            said: list[str] = []  # what this round has handed to the voice
            held = ""  # an acknowledgement kept back until we know the lookup will not be instant
            run.marks[f"llm{round_index}_start"] = _now()
            async for event in self.brain.stream(system=self.system, messages=base + run.produced, tools=self.tools):
                if isinstance(event, TextDelta):
                    run.marks.setdefault("llm_first_text", _now())
                    run.marks.setdefault(f"llm{round_index}_first_text", _now())
                    for sentence in chunker.feed(event.text):
                        said.append(sentence)
                        await self._say(run, stream, round_index, sentence)
                elif isinstance(event, ToolStart):
                    # A tool call has begun, so the words before it are complete, a few
                    # hundred milliseconds before the call itself is. Voice them now...
                    tail = chunker.flush()
                    if not tail:
                        continue
                    if held or self._may_be_instant(event.name):
                        held = f"{held} {tail}".strip()  # ...unless the answer may already be here
                    else:
                        said.append(tail)
                        await self._say(run, stream, round_index, tail, flush=True)
                else:
                    done = event
            tail = chunker.flush()
            if tail:
                said.append(tail)
                await self._say(run, stream, round_index, tail, flush=True)
            if done is None:
                break
            run.marks[f"llm{round_index}_done"] = _now()
            self.log.write(
                "llm",
                response_id=run.id,
                round=round_index,
                stop_reason=done.stop_reason,
                ttft_ms=done.ttft_ms,
                total_ms=done.total_ms,
                usage=done.usage,
                drafted=not run.confirmed.is_set(),
            )
            if done.stop_reason == "refusal":
                if not run.tracker.total_chars:
                    await self._say(run, stream, round_index, FALLBACK_CANNOT_HELP, flush=True)
                    run.produced.append({"role": "assistant", "content": [{"type": "text", "text": FALLBACK_CANNOT_HELP}]})
                break
            # A tool call cut off by max_tokens has incomplete arguments and must not run.
            tool_uses = [] if done.stop_reason == "max_tokens" else done.tool_uses
            blocks = done.blocks if tool_uses else [b for b in done.blocks if b.get("type") == "text"]
            instant = bool(tool_uses) and self._all_instant(tool_uses)
            if held and instant:
                # "Let me pull that up" for something already in hand would only delay the
                # answer. It was never spoken, so it does not go into the history either.
                blocks = [b for b in blocks if b.get("type") != "text"]
                if said:
                    blocks.insert(0, {"type": "text", "text": " ".join(said)})
                self.log.write("ack_skipped", response_id=run.id, text=held)
            elif held:
                said.append(held)
                await self._say(run, stream, round_index, held, flush=True)
            if blocks:
                run.produced.append({"role": "assistant", "content": blocks})
            if not tool_uses:
                if run.kind in ("reply", "result") and await self._report_owed(run, stream, round_index + 1):
                    continue  # a lookup from before the caller spoke is back: one more round to say it
                break
            changing = any(self._changes_state(use["name"]) for use in tool_uses)
            if changing:
                await run.confirmed.wait()  # never act on a turn the caller has not finished
            # The model said nothing before calling the tool: say it for it, unless the answer is here at once.
            ack = "" if said or instant else acknowledgement(tool_uses[0]["name"], tool_uses[0].get("input"))
            asked = bool(said) and said[-1].rstrip().endswith("?")
            run.marks[f"tools{round_index}_start"] = _now()
            outcomes = await self._await_tools(run, stream, round_index, tool_uses, ack, changing, asked)
            run.marks[f"tools{round_index}_done"] = _now()
            run.tool_rounds.append((round_index, [use["name"] for use in tool_uses]))
            if run.end_call and all(use["name"] == "end_call" for use in tool_uses):
                break
            closing = self._closing_line(tool_uses, outcomes)
            if closing:
                # Said straight from the result (or the lack of one): no second model pass.
                await self._say(run, stream, round_index + 1, closing, flush=True)
                run.produced.append({"role": "assistant", "content": [{"type": "text", "text": closing}]})
                break
            await self._bridge(run, stream, asked)
        self._log_lookup(run)

    # ------------------------------------------------------------------
    # Waiting on the practice system
    # ------------------------------------------------------------------
    def _may_be_instant(self, tool_name: str) -> bool:
        return self.ctx.cache is not None and not self._changes_state(tool_name) and self.ctx.cache.may_be_instant(tool_name)

    def _all_instant(self, tool_uses: list[dict]) -> bool:
        """Will every one of these calls be answered from what this call has already read?"""
        cache = self.ctx.cache
        return cache is not None and all(
            not self._changes_state(use["name"]) and cache.is_instant(use["name"], use.get("input")) for use in tool_uses
        )

    async def _await_tools(
        self, run: Run, stream: Any, round_index: int, tool_uses: list[dict], ack: str, changing: bool, asked: bool
    ) -> list[ToolOutcome]:
        """Run one batch of tool calls, and keep the caller company if it is slow."""
        wait = Wait(asyncio.ensure_future(self._use_tools(run, tool_uses)), tool_uses, _now(), self.check_ins.start(), quiet=asked)
        run.tool_task, run.changing, run.waiting_on = wait.task, changing, wait
        run.asked |= wait.keys()
        if not changing:
            self._lookups.add(wait.task)
            wait.task.add_done_callback(self._lookups.discard)
        if ack:
            try:
                await asyncio.wait_for(asyncio.shield(wait.task), ACK_GRACE_S)
            except asyncio.TimeoutError:
                await self._say(run, stream, round_index, ack, flush=True)
                run.produced[-1]["content"].insert(0, {"type": "text", "text": ack})  # it is now something she said
        outcomes = await self._keep_company(run, stream, wait)
        run.waiting_on = None
        return outcomes

    async def _keep_company(self, run: Run, stream: Any, wait: Wait) -> list[ToolOutcome]:
        """Wait for a batch of tool calls without letting the line sit silent."""
        while True:
            try:
                return await asyncio.wait_for(asyncio.shield(wait.task), 0.1)
            except asyncio.TimeoutError:
                line = self._check_in(run, wait)
                if line:
                    self.log.write("check_in", response_id=run.id, waited_ms=round((_now() - wait.started) * 1000), text=line)
                    await self._say(run, stream, FILLER, line, flush=True)

    def _check_in(self, run: Run, wait: Wait) -> str | None:
        """The check-in line that is due now, if one is.

        The first comes once the lookup has run `lookup_checkin_after_s`, the second if it
        is still not back. Either is brought forward so that the line is never quiet for
        longer than `lookup_max_silence_s`. The second has a continuation that is only
        added if the answer still has not arrived as its first half ends, so a result
        never queues behind more than one sentence of filler.
        """
        s = self.settings
        if wait.quiet or not (run.confirmed.is_set() and run.released) or run.held or self.user_speaking or self.partial:
            return None  # nobody is listening to us yet, or the floor is the caller's
        now = _now()
        if now < wait.not_before:
            return None
        quiet_from = max(run.busy_until, run.marks.get("confirmed", wait.started))
        gap = max(0.3, s.lookup_max_silence_s - VOICE_LAG_S)
        first, (second, more) = wait.lines
        if wait.fillers == 0 and s.lookup_max_checkins >= 1:
            due = min(max(wait.started + s.lookup_checkin_after_s, quiet_from + min(1.0, gap)), quiet_from + gap)
            line = first
        elif wait.fillers == 1 and s.lookup_max_checkins >= 2:
            due, line = quiet_from + gap, second
        elif wait.fillers == 2 and s.lookup_max_checkins >= 2:
            # The second check-in's closing half. It is held back until it is needed to
            # carry the caller to the time limit, so that a result arriving in the
            # meantime does not have to queue behind it.
            limit = self.app.registry.timeout_s
            needed = wait.started + limit - VOICE_LAG_S - len(more) * 0.045 - 0.9 if limit > 0 else 0.0
            due, line = min(quiet_from + gap, max(quiet_from - VOICE_LAG_S, needed)), more
        else:
            return None
        if now < due:
            return None
        wait.fillers += 1
        # Its audio is not here yet. Until it is, go by an estimate of when it will end,
        # so that another line is never stacked on top of it.
        wait.not_before = now + 0.6
        run.busy_until = max(run.busy_until, now + VOICE_LAG_S + len(line) * 0.05)
        return line

    async def _bridge(self, run: Run, stream: Any, asked: bool) -> None:
        """A result is in, but phrasing it takes the model another second: cover that if the line is already quiet."""
        if asked or not (run.confirmed.is_set() and run.released) or run.held or self.user_speaking or self.partial:
            return  # the quiet is the caller's to fill (we asked them something), or nobody is hearing us
        quiet = _now() - max(run.busy_until, run.marks.get("confirmed", 0.0))
        if quiet >= max(0.3, self.settings.lookup_max_silence_s - PHRASING_S):
            await self._say(run, stream, FILLER, self.check_ins.bridge(), flush=True)

    def _closing_line(self, tool_uses: list[dict], outcomes: list[ToolOutcome]) -> str | None:
        """What to say straight away, with no further model pass, after this batch of tool calls."""
        gave_up = [outcome for outcome in outcomes if outcome.source == "timeout"]
        if gave_up:
            return TIMEOUT_LINE_CHANGE if any(self._changes_state(outcome.name) for outcome in gave_up) else TIMEOUT_LINE
        if self.settings.lookup_direct_offers and len(tool_uses) == 1 and len(outcomes) == 1 and outcomes[0].ok:
            given = tool_uses[0].get("input")
            wanted = given.get("offer_directly") if isinstance(given, dict) else None
            if wanted is True or str(wanted).lower() == "true":
                return direct_reply(outcomes[0].name, outcomes[0].data)
        return None

    async def _report_owed(self, run: Run, stream: Any, round_index: int) -> bool:
        """Deliver lookups that an interrupted reply left running. True if the model should now speak.

        The caller was told we were looking, then said something, and has been answered.
        The lookup ran on throughout. This waits out whatever is left of it, with the same
        check-ins and the same time limit, then hands the result to the model as a note.
        """
        self.owed = [wait for wait in self.owed if not wait.keys() <= run.asked]  # asked again here: already answered
        if not self.owed:
            return False
        await run.confirmed.wait()
        results: list[dict] = []
        gave_up = False
        while self.owed:
            wait = self.owed[0]
            run.waiting_on = wait
            outcomes = await self._keep_company(run, stream, wait)
            run.waiting_on = None
            if wait in self.owed:
                self.owed.remove(wait)
            for outcome in outcomes:
                await self._emit(run, "tool", outcome)
                gave_up = gave_up or outcome.source == "timeout"
                results.append({"name": outcome.name, "args": outcome.args, "result": outcome.data})
        run.marks["owed_back"] = _now()
        self.log.write("lookup_delivered", response_id=run.id, tools=[r["name"] for r in results], gave_up=gave_up)
        run.produced.append({"role": "user", "content": WAITING_PLACEHOLDER})
        run.produced.append({"role": "system", "content": lookup_back_note(results)})
        if gave_up:
            await self._say(run, stream, round_index, TIMEOUT_LINE, flush=True)
            run.produced.append({"role": "assistant", "content": [{"type": "text", "text": TIMEOUT_LINE}]})
            return False
        await self._bridge(run, stream, False)
        return True

    def _maybe_probe(self) -> None:
        """Start a lookup while the caller is still speaking, once their words make it inevitable."""
        if not (self.settings.speculative and self.settings.lookup_early) or self.ctx.cache is None:
            return
        text = self._turn_text()
        signal = lookup_signal(text)
        if signal is None or signal in self._probed:
            return
        self._probed.add(signal)
        self._spawn(self._probe(text, signal))

    def _early_lookups_for(self, text: str) -> list[dict] | None:
        """Lookups already chosen and answered for the opening words of this turn, if they still stand.

        They stand when the finished turn begins with exactly the words they were chosen
        for, nothing the caller said afterwards touches what was looked up, and every
        result is on hand now. Otherwise the turn is handled the ordinary way, and any
        lookup still in flight is simply joined.
        """
        heard = words(text)
        for so_far, lookups in reversed(self._early):
            opening = words(so_far)
            if heard[: len(opening)] == opening and still_means_it(" ".join(heard[len(opening) :])) and self._all_instant(lookups):
                return [dict(use) for use in lookups]
        return None

    async def _probe(self, text: str, signal: str) -> None:
        """Ask the model what it would look up for the words so far, and start only those lookups.

        Nothing is said and nothing is changed. If the finished turn asks for the same
        lookup, it is already under way or back; if the caller's intent turns out to be
        something else, this one is never used.
        """
        started = _now()
        done = None
        try:
            messages = self.history.preview(user_text=text, note=self.pending_note)
            async for event in self.brain.stream(system=self.system, messages=messages, tools=self.tools):
                if not isinstance(event, (TextDelta, ToolStart)):
                    done = event
        except BrainError:
            return
        if done is None or done.stop_reason in ("max_tokens", "refusal"):
            return
        lookups = [use for use in done.tool_uses if not self._changes_state(use["name"])]
        if lookups and len(lookups) == len(done.tool_uses):
            self._early = [*self._early[-3:], (text, lookups)]
        self.log.write(
            "early_lookup", heard=text, signal=signal, tools=[use["name"] for use in lookups], model_ms=round((_now() - started) * 1000)
        )
        # Words still being spoken must not open the identity gate: these calls answer to a
        # copy of the call's context, and share only its memory of what was read.
        shadow = dataclasses.replace(self.ctx, verified=set(self.ctx.verified))
        for use in lookups:
            self._spawn(self.app.registry.call(use["name"], use.get("input"), shadow))

    def _changes_state(self, tool_name: str) -> bool:
        spec = self.app.registry.get(tool_name)
        return spec is None or spec.side_effect

    def _log_lookup(self, run: Run) -> None:
        """Where the time went in a turn that used tools, stage by stage (milliseconds)."""
        if not run.tool_rounds:
            return
        marks = run.marks

        def span(start: str, end: str) -> int | None:
            if start in marks and end in marks:
                return round((marks[end] - marks[start]) * 1000)
            return None

        stages = []
        for round_index, names in run.tool_rounds:
            after = round_index + 1
            stages.append(
                {
                    "tools": names,
                    # Model: request sent -> the tool call fully written.
                    "decide_ms": span(f"llm{round_index}_start", f"llm{round_index}_done"),
                    # The tools themselves.
                    "tool_ms": span(f"tools{round_index}_start", f"tools{round_index}_done"),
                    # Model again, with the result: request -> first words, -> first whole sentence, -> finished.
                    "phrase_first_text_ms": span(f"llm{after}_start", f"llm{after}_first_text"),
                    "phrase_first_sentence_ms": span(f"llm{after}_start", f"say{after}_first"),
                    "phrase_done_ms": span(f"llm{after}_start", f"llm{after}_done"),
                    # Voice: first sentence of the result sent -> first audio back.
                    "voice_first_audio_ms": span(f"say{after}_first", f"audio{after}_first"),
                    # The whole wait: tool call issued -> first audio of what it found.
                    "call_to_result_audio_ms": span(f"tools{round_index}_start", f"audio{after}_first"),
                }
            )
        self.log.write("lookup_metrics", response_id=run.id, drafted=not run.confirmed.is_set(), stages=stages)

    async def _use_tools(self, run: Run, tool_uses: list[dict]) -> list[ToolOutcome]:
        async def done(outcome: ToolOutcome) -> None:
            if outcome.ok and self._changes_state(outcome.name):
                run.side_effects = True
            if outcome.name == "end_call" and outcome.ok:
                run.end_call = True
            self.log.write(
                "tool", response_id=run.id, name=outcome.name, args=outcome.args, ok=outcome.ok, result=outcome.data,
                ms=outcome.ms, source=outcome.source, drafted=not run.confirmed.is_set(),
            )  # fmt: skip
            await self._emit(run, "tool", outcome)

        # Lookups in the same batch run side by side; anything that changes state runs alone, in order.
        outcomes = await self.app.registry.call_batch([(use["name"], use.get("input")) for use in tool_uses], self.ctx, done)
        results = []
        for use, outcome in zip(tool_uses, outcomes):
            result = {"type": "tool_result", "tool_use_id": use["id"], "content": outcome.to_json()}
            if not outcome.ok:
                result["is_error"] = True
            results.append(result)
        run.produced.append({"role": "user", "content": results})
        return outcomes

    async def _say(self, run: Run, stream: Any, round_index: int, sentence: str, flush: bool = False) -> None:
        voiced = normalize(sentence)  # written forms -> spoken words, before the voice sees them
        if not voiced:
            return
        sent = voiced + " "
        run.tracker.add_segment(round_index, sentence, sent)
        run.spoken_text = f"{run.spoken_text} {sentence}".strip()
        run.marks.setdefault("first_text_to_voice", _now())
        run.marks.setdefault(f"say{round_index}_first", _now())
        await stream.send_text(sent, flush=flush)
        await self._emit(run, "caption", sentence + " ")

    async def _pump(self, run: Run, stream: Any) -> None:
        async for chunk in stream.chunks():
            run.marks.setdefault("voice_first_audio", _now())
            key = run.tracker.key_at(len(run.tracker.char_starts_ms))  # which round's words this audio begins with
            if isinstance(key, int):
                run.marks.setdefault(f"audio{key}_first", _now())
            run.tracker.add_audio(chunk.duration_ms, chunk.char_starts_ms)
            await self._emit(run, "audio", chunk.audio)

    # ------------------------------------------------------------------
    # The output gate
    # ------------------------------------------------------------------
    async def _emit(self, run: Run, kind: str, payload: Any) -> None:
        async with run.lock:
            if run.cancelled:
                return
            if not run.released:
                run.outbox.append((kind, payload))
                return
            await self._deliver(run, kind, payload)

    async def _release(self, run: Run) -> None:
        async with run.lock:
            if run.cancelled:
                return
            run.released = True
            queued, run.outbox = run.outbox, []
            for kind, payload in queued:
                await self._deliver(run, kind, payload)

    async def _deliver(self, run: Run, kind: str, payload: Any) -> None:
        if kind == "audio":
            if not run.audio_sent:
                run.audio_sent = True
                run.marks["first_audio_sent"] = _now()
                await self.emit("audio_begin", response_id=run.id, kind=run.kind)
            # The voice may pad its audio with silence; the caller's wait is timed from the last sound.
            begins = max(run.play_head, _now())
            run.play_head = begins + len(payload) / (self.tts.sample_rate * 2)
            sounding = _audible_seconds(payload, self.tts.sample_rate)
            if sounding > 0:
                run.busy_until = begins + sounding
            await self.channel.send_bytes(struct.pack("<I", run.id) + payload)
        elif kind == "caption":
            await self.emit("caption", role="agent", id=f"a{run.id}", text=payload, mode="append")
        elif kind == "tool":
            await self.announce_tool(payload)
        elif kind == "audio_end":
            await self.emit("audio_end", response_id=run.id)

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    async def _set_state(self, value: str) -> None:
        if value != self.state:
            self.state = value
            await self.emit("state", value=value)

    async def _send_metrics(self, run: Run) -> None:
        marks = run.marks

        def span(start: str, end: str) -> int | None:
            if start in marks and end in marks:
                return round((marks[end] - marks[start]) * 1000)
            return None

        metrics = {
            "response_id": run.id,
            "kind": run.kind,
            # Model: request sent -> first words written.
            "llm_first_text_ms": span("created", "llm_first_text"),
            # Voice: first sentence sent -> first audio back.
            "voice_first_audio_ms": span("first_text_to_voice", "voice_first_audio"),
            # How long before the end of the caller's turn the reply was already being drafted.
            "head_start_ms": span("created", "confirmed") if run.kind == "reply" else None,
            # End-of-turn decision -> first audio on its way to the caller.
            "commit_to_audio_ms": span("confirmed", "first_audio_sent"),
        }
        self.log.write("turn_metrics", **metrics)
        await self.emit("metric", **metrics)
