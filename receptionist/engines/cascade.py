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
import itertools
import struct
import time
from typing import Any

from ..calls import AppState, CallSession, ClientChannel, NudgePolicy
from ..ehr import PROVIDERS
from ..history import CONNECTED_PLACEHOLDER, SILENCE_PLACEHOLDER, History, truncate_to_heard
from ..prompts import (
    FALLBACK_CANNOT_HELP,
    FALLBACK_TROUBLE,
    GREETING_TEXT,
    cascade_system,
    interruption_note,
    silence_note,
)
from ..normalize import normalize
from ..text import SentenceChunker, SpokenTracker, asks_for_time, is_backchannel, looks_like_echo, norm_key, repeats_tail
from .brain import BrainError, TextDelta
from .stt import SAMPLE_RATE as INPUT_SAMPLE_RATE
from .stt import STTError, STTEvent
from .tts import TTSError

MAX_TOOL_ROUNDS = 6
# After a turn is committed, the transcriber can re-emit its last words for about this long.
REPEAT_WINDOW_S = 2.0
# A turn put back in the queue (something cut in before the reply began) is answered anyway
# once this long has passed with no new words and the caller not speaking.
PENDING_GRACE_S = 1.2
_run_ids = itertools.count(1)


def _now() -> float:
    return time.perf_counter()


class Run:
    """One spoken response: a reply to the caller, a nudge, or the greeting."""

    def __init__(self, kind: str, *, user_text: str = "", note: str | None = None, fixed_text: str | None = None) -> None:
        self.id = next(_run_ids)
        self.kind = kind  # "reply" | "nudge" | "greeting"
        self.user_text = user_text
        self.key = norm_key(user_text)
        self.note = note  # phone-system note that goes to the model with this turn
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
        self.marks: dict[str, float] = {"created": _now()}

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
        self.tools = app.registry.anthropic_tools()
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
        for task in list(self._background):
            task.cancel()
        await asyncio.gather(*self._background, return_exceptions=True)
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
            dismissed_earlier, self._segment_dismissed = self._segment_dismissed, False
            if not text:
                # Whatever cut in came to nothing. If it had stopped a reply before it began,
                # the caller's earlier words are still waiting for an answer.
                await self._answer_pending()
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
        self.spec = Run("reply", user_text=text, note=self.pending_note)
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
            run = Run("reply", user_text=text, note=self.pending_note)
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

    def _start_run(self, run: Run) -> None:
        """Start a run that needs no confirmation (greeting, nudge, fallback line)."""
        self.active = run
        run.marks["confirmed"] = _now()
        run.confirmed.set()
        run.released = True
        self._launch(run)

    async def _on_nudge(self, level: int, seconds: float) -> None:
        busy = (self.active is not None and self.active.live) or self.spec is not None
        if busy or self.user_speaking or self.pending or self.partial:
            self.nudges.retract()
            return
        await self.note(f"Caller silent for {seconds:.0f}s: nudge {level} of 3.")
        self._start_run(Run("nudge", note=silence_note(level, seconds)))
        await self._set_state("thinking")

    def _arm_nudge_if_idle(self) -> None:
        busy = (self.active is not None and self.active.live) or self.spec is not None
        if not (busy or self.user_speaking or self.pending or self.partial or self.ended.is_set()):
            self.nudges.arm()

    # ------------------------------------------------------------------
    # Interruption
    # ------------------------------------------------------------------
    async def _interrupt(self, run: Run) -> None:
        """The caller is talking: stop this response and record what they actually heard."""
        self._cancel_hold()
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
                by_round[round_index] = (by_round.get(round_index, "") + " " + text).strip()
            self._commit_history(run, by_round)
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
        if run.tool_task is not None:
            # A tool batch that had started is allowed to finish, so the record of
            # what it did is complete.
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
        else:
            user_text, note = run.user_text, run.note
        # A note must be followed by an assistant turn; without one, leave it out.
        self.history.commit(user_text=user_text, note=note if produced else None, produced=produced)
        if run.note is not None and run.note == self.pending_note:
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
        else:
            base = self.history.preview(user_text=run.user_text, note=run.note)
        for round_index in range(MAX_TOOL_ROUNDS):
            chunker = SentenceChunker()
            done = None
            async for event in self.brain.stream(system=self.system, messages=base + run.produced, tools=self.tools):
                if isinstance(event, TextDelta):
                    run.marks.setdefault("llm_first_text", _now())
                    for sentence in chunker.feed(event.text):
                        await self._say(run, stream, round_index, sentence)
                else:
                    done = event
            tail = chunker.flush()
            if tail:
                await self._say(run, stream, round_index, tail, flush=True)
            if done is None:
                break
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
            if blocks:
                run.produced.append({"role": "assistant", "content": blocks})
            if not tool_uses:
                break
            if any(self._changes_state(use["name"]) for use in tool_uses):
                await run.confirmed.wait()  # never act on a turn the caller has not finished
            run.tool_task = asyncio.ensure_future(self._use_tools(run, tool_uses))
            await asyncio.shield(run.tool_task)
            if run.end_call and all(use["name"] == "end_call" for use in tool_uses):
                break

    def _changes_state(self, tool_name: str) -> bool:
        spec = self.app.registry.get(tool_name)
        return spec is None or spec.side_effect

    async def _use_tools(self, run: Run, tool_uses: list[dict]) -> None:
        results = []
        for use in tool_uses:
            outcome = await self.app.registry.call(use["name"], use.get("input"), self.ctx)
            if outcome.ok and self._changes_state(use["name"]):
                run.side_effects = True
            if use["name"] == "end_call" and outcome.ok:
                run.end_call = True
            self.log.write(
                "tool", response_id=run.id, name=outcome.name, args=outcome.args, ok=outcome.ok,
                result=outcome.data, ms=outcome.ms, drafted=not run.confirmed.is_set(),
            )  # fmt: skip
            await self._emit(run, "tool", outcome)
            result = {"type": "tool_result", "tool_use_id": use["id"], "content": outcome.to_json()}
            if not outcome.ok:
                result["is_error"] = True
            results.append(result)
        run.produced.append({"role": "user", "content": results})

    async def _say(self, run: Run, stream: Any, round_index: int, sentence: str, flush: bool = False) -> None:
        voiced = normalize(sentence)  # written forms -> spoken words, before the voice sees them
        if not voiced:
            return
        sent = voiced + " "
        run.tracker.add_segment(round_index, sentence, sent)
        run.spoken_text = f"{run.spoken_text} {sentence}".strip()
        run.marks.setdefault("first_text_to_voice", _now())
        await stream.send_text(sent, flush=flush)
        await self._emit(run, "caption", sentence + " ")

    async def _pump(self, run: Run, stream: Any) -> None:
        async for chunk in stream.chunks():
            run.marks.setdefault("voice_first_audio", _now())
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
