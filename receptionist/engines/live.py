"""Engine 1: GPT-Live, OpenAI's full-duplex voice model, with a delegated backend.

GPT-Live owns the conversation: it listens while it speaks, decides when to talk,
backchannels and yields to interruptions natively. It does not run tools itself.
When the caller needs something done it *delegates* to a backend:

* ``live``         - a Responses model (GPT-6 Luna by default) picks the tools;
                     this server runs them and returns the results.
* ``live-claude``  - client delegation: this server builds the context from the
                     transcript, runs Claude with the same tools, and hands the
                     answer back for GPT-Live to say.

Audio never touches this server. The browser has a WebRTC connection straight to
OpenAI; this server attaches a second, control-only connection (a "sideband") to
the same session and does everything else from there: tool execution, captions,
nudges and hang-up. That is the same shape a phone deployment has, where the
audio leg is SIP and there is no browser at all.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from ..calls import AppState, CallSession, ClientChannel, NudgePolicy
from ..history import History
from ..lookups import CheckIns
from ..normalize import normalize
from ..prompts import (
    LIVE_GIVE_UP_INSTRUCTION,
    backend_instructions,
    backend_system_blocks,
    caller_added_note,
    live_check_in_instruction,
    live_greeting_item,
    live_instructions,
    live_silence_instruction,
)
from ..text import asks_for_time
from ..tools import ToolOutcome
from .brain import BrainError, run_tool_loop

_NEW_BUBBLE_GAP_MS = 1800  # silence after which a speaker's captions start a new bubble
_COMMENTARY_LIMIT = 1600  # characters; appended context is capped at 500 tokens
# From the voice falling silent to a line handed to it being heard: about half a second to
# learn that it has stopped, and about 1.2 s for it to start on what it was given (measured).
_SPEAK_LAG_S = 1.6
# With the tool results back, the backend's answer is at most about this far off.
_ANSWER_GRACE_S = 4.0
# A check-in handed over this close to the result may have landed on top of it.
_COLLISION_S = 3.0
# The caller can speak while a delegated task runs. Words that begin this long after the task
# was handed off are an addition to the request, not the tail of it.
_ADDED_AFTER_MS = 300
# Their transcript trails their voice by a second or more. So when they have spoken during a
# task, its tool results wait until they have been quiet this long (and no new word has come
# for this long) before going back to the backend with what they said, but never longer than
# the last of these.
_ADDED_SETTLE_S = 1.6
_ADDED_QUIET_S = 0.8
_ADDED_WAIT_S = 3.5
# Said while waiting, and not a change to anything: not worth the backend's attention.
_COURTESIES = {"thanks", "thank", "you", "okay", "ok", "please", "great", "perfect", "alright", "sure", "maya", "so", "much", "mm", "hm", "hmm", "uh", "huh", "take", "your", "time"}
_DONE_EVENTS = {"response.completed", "response.incomplete", "response.failed", "response.cancelled"}
# Hanging up is the voice model's call (it delegates to the backend, which runs end_call), and
# on real calls it sometimes signs off and then never asks. Once both sides have said goodbye
# and the line has been quiet this long, the server ends the call itself.
_GOODBYE_GRACE_S = 3.0
_GOODBYE_MEMORY_S = 30.0  # her own sign-off counts for this long while the caller is still saying theirs
_KIND_WORDS = {"good", "great", "nice", "lovely", "wonderful", "safe"}
_DAY_WORDS = {"day", "one", "afternoon", "evening", "night", "weekend", "morning", "week"}


def is_sign_off(text: str) -> bool:
    """Does this utterance end as a goodbye? ("Thanks, bye." yes; "I'll take care of that now" no.)"""
    if text.rstrip().endswith("?"):
        return False
    tokens = re.findall(r"[a-z']+", text.lower().replace("\u2019", "'"))
    tail = tokens[-8:]
    if any(word in ("bye", "goodbye", "byebye") for word in tail[-3:]):
        return True
    for i, word in enumerate(tail):
        after = tail[i + 1 :]
        if word == "take" and after[:1] == ["care"] and after[1:2] != ["of"] and len(after) <= 4:
            return True  # "Take care." / "Take care, Elena."  (not "take care of ...")
        if word == "see" and after[:1] in (["you"], ["ya"]) and len(after) <= 4:
            return True  # "See you tomorrow."
        wished = after[:1] == ["a"] and after[1:2] and after[1] in _KIND_WORDS and any(w in _DAY_WORDS for w in tail[-2:])
        if word == "have" and wished and tail[max(0, i - 1) : i] not in (["i"], ["we"], ["they"]):
            return True  # "Have a great day."  (not "I have a good day free on Thursday")
    return False


def _now() -> float:
    return time.perf_counter()


@dataclass
class _BackendTurn:
    """One delegated task as seen through nested Responses events."""

    started: float = field(default_factory=_now)
    calls: list[dict] = field(default_factory=list)  # completed function_call items awaiting results
    rounds: int = 0
    text: str = ""
    tools_running: int = 0  # batches of tool calls in flight
    handed_back_at: float = 0.0  # when tool results last went back to the backend
    said_at: float = 0.0  # when the voice was last handed a check-in, and which
    said: str = ""
    gave_up: bool = False  # the voice has been told to stop waiting
    offset_ms: float = float("inf")  # where on the session's clock the task was handed off (unknown: nothing counts as later)
    added: str = ""  # what the caller has said since then, not yet passed to the backend
    extended: int = 0  # times the caller's additions have given the backend more to do
    wait_from: float = 0.0  # when the latest of those began (0: the wait began with the task)


class LiveCall(CallSession):
    engine = "live"

    def __init__(
        self,
        app: AppState,
        channel: ClientChannel,
        caller_phone: str | None = None,
        *,
        backend: str = "responses",  # "responses" | "claude"
        brain: Any = None,
    ) -> None:
        self.engine = "live" if backend == "responses" else "live-claude"
        super().__init__(app, channel, caller_phone)
        self.backend = backend
        self.brain = brain
        self.conn: Any = None
        self.session_id = ""
        self.nudges = NudgePolicy(self.settings, self._nudge_due)
        self._seen: set[str] = set()
        self._handled_calls: set[str] = set()
        self._turns: dict[str, _BackendTurn] = {}
        self._background: set[asyncio.Task] = set()
        self._work = 0  # delegated tasks in flight
        self._event_seq = 0
        # Who is talking, as reported by the browser's activity detectors.
        self.user_speaking = False
        self.agent_speaking = False
        self._agent_quiet = asyncio.Event()
        self._agent_quiet.set()
        self._agent_spoke = asyncio.Event()
        self._quiet_since = _now()  # when the agent last stopped speaking
        self._user_started_at = 0.0  # when the caller last started and stopped speaking, and
        self._user_stopped_at = 0.0  # when their words last arrived as a transcript
        self._user_words_at = 0.0
        self._agent_chars = 0  # how much the agent has been transcribed saying
        self.check_ins = CheckIns()
        # Captions
        self._bubbles: dict[str, dict] = {}
        self._bubble_seq = 0
        self._last_role = ""
        self._lines: list[tuple[str, str]] = []  # (role, text) per bubble, for the Claude delegate
        self._delegated_upto = 0
        # Claude delegate state
        self._delegate_lock = asyncio.Lock()
        self._backend_history = History()
        self._closing = False
        self._close_reason = ""
        self._recovered = False
        # Goodbyes heard, in case the voice model never asks to hang up
        self._caller_signed_off = False
        self._agent_signed_off_at = 0.0
        self._last_words_at = 0.0
        self._goodbye_task: asyncio.Task | None = None

    # ------------------------------------------------------------------
    # Session start
    # ------------------------------------------------------------------
    def _client(self) -> Any:
        if self.app.openai is None:
            from openai import AsyncOpenAI

            # No automatic retries: a retried create could start a second billed session.
            self.app.openai = AsyncOpenAI(api_key=self.settings.openai_api_key, max_retries=0)
        return self.app.openai

    def session_config(self) -> dict:
        s = self.settings
        if self.backend == "responses":
            responses: dict[str, Any] = {
                "model": s.live_backend_model,
                "instructions": backend_instructions(self.app.ehr, self.ctx),
                "tools": self.app.registry.openai_tools(),
                "tool_choice": "auto",
                "parallel_tool_calls": True,
            }
            if s.live_backend_effort:
                responses["reasoning"] = {"effort": s.live_backend_effort}
            # Optional: LIVE_BACKEND_TIER=priority made each backend reply about a quarter faster in
            # evals/backend_latency.py, at that tier's higher price. Unset, the account default is used.
            tier = os.environ.get("LIVE_BACKEND_TIER", "").strip()
            if tier:
                responses["service_tier"] = tier
            delegation: dict[str, Any] = {"type": "responses", "responses": responses}
        else:
            delegation = {"type": "client"}
        if s.live_ack_delay_ms >= 0:
            delegation["acknowledgement_delay_ms"] = min(800, s.live_ack_delay_ms)
        return {
            "model": s.live_model,
            "instructions": live_instructions(self.app.ehr, self.ctx, s.live_model),
            "input": [live_greeting_item()],
            "audio": {"output": {"voice": s.live_voice}},
            "delegation": delegation,
            # The browser's WebRTC data channel is untrusted, and by default it may send any
            # client event, including a session.update that repoints the backend (model,
            # instructions, tools) on this key. The page only listens, and only to these two.
            "client": {
                "data_channel": {
                    "allowed_client_events": [],
                    "allowed_server_events": [{"type": "session.started"}, {"type": "error"}],
                }
            },
        }

    async def run(self, start: dict) -> None:
        sdp = str(start.get("sdp") or "")
        if not sdp.strip():
            await self._fail("The browser did not send a WebRTC offer.")
            return
        if self.backend == "claude" and self.brain is None:
            if self.app.brain is None:
                from .brain import ClaudeBrain

                self.app.brain = ClaudeBrain(self.settings)
            self.brain = self.app.brain
        client = self._client()
        try:
            created = await client.live.create(session=self.session_config(), transport={"type": "webrtc", "sdp": sdp})
        except Exception as err:
            await self._fail(_describe_openai_error(err, self.settings.live_model))
            return
        self.session_id = created.session.id
        self.log.write("live_session", session_id=self.session_id, model=self.settings.live_model, backend=self.backend)
        await self.emit(
            "ready",
            call_id=self.call_id,
            engine=self.engine,
            sdp_answer=created.transport.sdp,
            session_id=self.session_id,
            models={
                "voice": self.settings.live_model,
                "backend": self.settings.live_backend_model if self.backend == "responses" else self.settings.claude_model,
            },
        )
        await self.emit("ehr", **self.app.ehr.snapshot())
        self.start_prefetch()
        if self.backend == "claude":
            self._spawn(self.brain.prewarm(system=self._backend_system(), tools=self.app.registry.anthropic_tools()))
        try:
            async with client.live.sideband.connect(session_id=self.session_id) as conn:
                self.conn = conn
                await self.note("Server control connection attached to the voice session.")
                if self._closing:  # the caller hung up while we were still connecting
                    await self._send({"type": "session.close"})
                self._spawn(self._arm_after_greeting())
                await self._read(conn)
        except Exception as err:
            if not self._closing:
                await self.note(f"Lost the control connection to the voice session: {_describe_openai_error(err, self.settings.live_model)}", "error")
                self._close_reason = self._close_reason or "connection to the voice session was lost"
        finally:
            self.conn = None
            self.nudges.disarm()
            for task in list(self._background):
                task.cancel()
            await asyncio.gather(*self._background, return_exceptions=True)
            await self.finish(self._close_reason or "call ended")

    async def _arm_after_greeting(self) -> None:
        """Start the silence clock even if the browser never reports audio activity."""
        await asyncio.sleep(5.0)
        self._rearm()

    async def _fail(self, message: str) -> None:
        await self.emit("error", message=message)
        await self.finish(f"error: {message}")

    async def _read(self, conn: Any) -> None:
        from websockets.exceptions import ConnectionClosed

        while True:
            try:
                raw = await conn.recv_bytes()
            except ConnectionClosed:
                return
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            try:
                done = await self._on_event(event)
            except Exception as err:  # one malformed event must not drop the call
                await self.note(f"Error handling {event.get('type')}: {type(err).__name__}: {err}", "error")
                continue
            if done:
                return

    def _spawn(self, coro: Any) -> asyncio.Task:
        task = asyncio.ensure_future(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    async def _send(self, event: dict) -> bool:
        conn = self.conn
        if conn is None:
            return False
        self._event_seq += 1
        event.setdefault("event_id", f"app_{self._event_seq}")
        try:
            await conn.send(event)
            self.log.write("sent", **{k: v for k, v in event.items() if k != "item"}, item_type=(event.get("item") or {}).get("type"))
            return True
        except Exception as err:
            self.log.write("send_failed", type=event.get("type"), error=str(err))
            return False

    # ------------------------------------------------------------------
    # Events from the voice session
    # ------------------------------------------------------------------
    async def _on_event(self, event: dict) -> bool:
        kind = event.get("type") or ""
        if kind in ("session.input_audio.append", "session.output_audio.delta"):
            return False  # reflected audio; the browser carries the real media
        event_id = event.get("event_id")
        if event_id:
            # Attaching replays the last few seconds; never act on an event twice.
            if event_id in self._seen:
                return False
            self._seen.add(event_id)

        if kind == "session.input_transcript.delta":
            await self._caption("user", event)
        elif kind == "session.output_transcript.delta":
            await self._caption("agent", event)
        elif kind == "session.delegation.created":
            await self._on_delegation(event)
        elif kind == "response.event":
            await self._on_response_event(event)
        elif kind == "session.started":
            self.log.write("session_started")
        elif kind == "session.closed":
            usage = (event.get("usage") or {}).get("seconds")
            self.log.write("session_closed", reason=event.get("reason"), seconds=usage)
            if not self._close_reason:
                self._close_reason = {
                    "close_requested": "call ended",
                    "remote_hangup": "caller hung up",
                    "expired": "the session reached its time limit",
                    "content": "the session was ended by a safety filter",
                    "connection_lost": "the audio connection was lost",
                }.get(event.get("reason") or "", "call ended")
            self._closing = True
            return True
        elif kind == "session.usage.updated":
            self.log.write("usage", seconds=(event.get("usage") or {}).get("seconds"))
        elif kind == "error":
            await self._on_error(event)
        else:
            self.log.write("event", type=kind)
        return False

    async def _on_error(self, event: dict) -> None:
        error = event.get("error") or {}
        code, message = error.get("code") or "", error.get("message") or "unknown error"
        self.log.write("live_error", code=code, message=message, param=error.get("param"))
        await self.note(f"Voice session error ({code or 'error'}): {message}", "error")
        if code == "responses_validation_failed" and self.backend == "responses" and not self._recovered:
            # A backend setting this model or account does not accept leaves delegation
            # broken until corrected, so fall back to the plainest configuration once.
            self._recovered = True
            await self._send(
                {
                    "type": "session.update",
                    "session": {"delegation": {"type": "responses", "responses": {"reasoning": None, "parallel_tool_calls": False}}},
                }
            )
            await self.note("Reset the backend to default reasoning settings and continued.")

    # -- captions ----------------------------------------------------------------
    async def _caption(self, role: str, event: dict) -> None:
        delta = event.get("delta") or ""
        if not delta:
            return
        start_ms, end_ms = int(event.get("start_ms") or 0), int(event.get("end_ms") or 0)
        bubble = self._bubbles.get(role)
        other_spoke_since = self._last_role not in ("", role)
        if bubble is None or (start_ms - bubble["end_ms"] > _NEW_BUBBLE_GAP_MS) or (other_spoke_since and start_ms - bubble["end_ms"] > 500):
            self._bubble_seq += 1
            bubble = {"id": f"{role[0]}{self._bubble_seq}", "end_ms": end_ms, "index": len(self._lines)}
            self._bubbles[role] = bubble
            self._lines.append((role, ""))
        bubble["end_ms"] = max(bubble["end_ms"], end_ms)
        line_role, text = self._lines[bubble["index"]]
        self._lines[bubble["index"]] = (line_role, text + delta)
        self._last_role = role
        if role == "agent":
            self._agent_chars += len(delta)
        self.log.say("caller" if role == "user" else "agent", delta)
        self.log.write("transcript", role=role, delta=delta, start_ms=start_ms, end_ms=end_ms)
        await self.emit("caption", role=role, id=bubble["id"], text=delta, mode="append")
        if role == "user":
            self._user_words_at = _now()
            for turn in self._turns.values():
                if start_ms > turn.offset_ms + _ADDED_AFTER_MS:
                    turn.added += delta  # said after that task was handed off: the backend has not heard it
            self.nudges.caller_spoke()
            if asks_for_time(self._lines[bubble["index"]][1]):
                self.nudges.caller_asked_for_time()
        self._watch_for_goodbyes(role, self._lines[bubble["index"]][1])

    # -- goodbyes ------------------------------------------------------------------
    def _watch_for_goodbyes(self, role: str, said: str) -> None:
        """Track sign-offs from the transcript; arm the fallback hang-up once both sides have said one."""
        self._last_words_at = _now()
        if role == "user":
            self._caller_signed_off = is_sign_off(said)  # more words after "bye" take it back
        elif is_sign_off(said):
            self._agent_signed_off_at = _now()
        if self._goodbyes_said() and self._goodbye_task is None and not self._closing:
            self._goodbye_task = self._spawn(self._hang_up_after_goodbyes())

    def _goodbyes_said(self) -> bool:
        """Have both sides signed off?"""
        return self._caller_signed_off and _now() - self._agent_signed_off_at < _GOODBYE_MEMORY_S

    async def _hang_up_after_goodbyes(self) -> None:
        try:
            deadline = _now() + 20.0  # never wait on activity reports forever
            while _now() < deadline:
                quiet_for = _now() - self._last_words_at
                if quiet_for < _GOODBYE_GRACE_S:
                    await asyncio.sleep(_GOODBYE_GRACE_S - quiet_for)
                elif self._work or self.agent_speaking or self.user_speaking:
                    await asyncio.sleep(0.2)  # a lookup (perhaps end_call itself) or someone still talking
                else:
                    break
            if self._goodbyes_said() and not self._closing and not self.ctx.end_call_requested:
                await self.note("Both sides said goodbye and the voice model did not ask to hang up; ending the call.")
                await self._close("call ended after goodbyes")
        finally:
            self._goodbye_task = None

    # -- delegation ----------------------------------------------------------------
    async def _on_delegation(self, event: dict) -> None:
        delegation = event.get("delegation") or {}
        delegation_id, target = delegation.get("id") or "", delegation.get("target") or ""
        offset = event.get("offset_ms")
        self._turns[delegation_id] = _BackendTurn(offset_ms=float(offset) if isinstance(offset, (int, float)) else float("inf"))
        self._work += 1
        self.nudges.disarm()
        self.log.write("delegation", id=delegation_id, target=target, offset_ms=event.get("offset_ms"))
        await self.emit("delegation", id=delegation_id, target=target, phase="start")
        self._spawn(self._attend(delegation_id))
        if target == "client":
            self._spawn(self._claude_delegate(delegation_id))

    def _work_done(self, delegation_id: str, summary: str = "") -> None:
        turn = self._turns.pop(delegation_id, None)
        self._work = max(0, self._work - 1)
        elapsed = round((_now() - turn.started) * 1000) if turn else None
        self.log.write("delegation_done", id=delegation_id, ms=elapsed, result=summary)
        if turn is not None and summary and not turn.gave_up and _now() - turn.said_at < _COLLISION_S:
            self._spawn(self._make_sure_it_is_said(summary, turn.said, self._agent_chars))
        self._spawn(self.emit("delegation", id=delegation_id, phase="done", ms=elapsed, result=summary))
        self._rearm()

    async def _on_response_event(self, envelope: dict) -> None:
        """Nested Responses events for a task delegated to an OpenAI backend model."""
        inner = envelope.get("event") or {}
        kind = inner.get("type") or ""
        delegation_id = envelope.get("delegation_id") or ""
        turn = self._turns.get(delegation_id)
        if turn is None:  # e.g. a continuation whose delegation event we attached too late to see
            turn = self._turns[delegation_id] = _BackendTurn()
            self._work += 1
        if kind == "response.created":
            turn.rounds += 1
        elif kind == "response.output_item.done":
            item = inner.get("item") or {}
            call_id = item.get("call_id")
            if item.get("type") == "function_call" and call_id and call_id not in self._handled_calls:
                self._handled_calls.add(call_id)
                turn.calls.append(item)
        elif kind == "response.output_text.done":
            turn.text = str(inner.get("text") or "")
        elif kind in _DONE_EVENTS:
            calls, turn.calls = turn.calls, []
            if calls and kind == "response.completed":
                self._spawn(self._answer_function_calls(calls, turn))
            else:
                if kind != "response.completed":
                    await self.note(f"Backend response ended early ({kind}).", "error")
                self._work_done(delegation_id, turn.text)

    async def _attend(self, delegation_id: str) -> None:
        """Keep the caller company while a delegated task runs long.

        GPT-Live acknowledges a delegation by itself, then says nothing until the result
        is back. Past `lookup_checkin_after_s`, and whenever the line has been quiet for
        `lookup_max_silence_s`, it is handed a short check-in to say: two at most, the
        second with a closing half for a wait that runs on. If the task is still running
        at `lookup_timeout_s`, it is told to stop waiting and offer the caller a text, a
        call back or another try.

        One thing learned from real calls shapes all of it: anything handed to the voice
        just as the result arrives makes it say that and then nothing. So nothing is
        handed over while the backend is writing its answer, and `_work_done` checks
        that a result which did collide was in fact spoken.
        """
        s = self.settings
        turn = self._turns.get(delegation_id)
        if turn is None:
            return
        first, (second, more) = self.check_ins.start()
        lines = [first, second, more][: {0: 0, 1: 1}.get(max(0, s.lookup_max_checkins), 3)]
        spoken = 0
        extended = turn.extended
        while self._turns.get(delegation_id) is turn and not self._closing and not turn.gave_up:
            await asyncio.sleep(0.1)
            if self._goodbyes_said():
                # The call is over bar the hanging up, which is what this task is. On a real call
                # she said "Take care", then "Still pulling that up for you" twice while it ran.
                continue
            if turn.extended != extended:
                # The caller added to the request and the backend has gone back to work on it. That
                # is a new wait: on a real call the first one had used up every check-in, and the
                # second ran for eleven seconds in silence.
                extended = turn.extended
                first, (second, more) = self.check_ins.start()
                lines = [first, second, more][: {0: 0, 1: 1}.get(max(0, s.lookup_max_checkins), 3)]
                spoken = 0
            now = _now()
            age = now - (turn.wait_from or turn.started)
            # The tool results are back with the backend, which is writing its answer.
            answering = turn.tools_running == 0 and turn.handed_back_at > 0 and now - turn.handed_back_at < _ANSWER_GRACE_S
            if s.lookup_timeout_s > 0 and age >= s.lookup_timeout_s and not (turn.tools_running or answering):
                # (A tool still running has its own limit, and reports to `_answer_function_calls`.)
                await self._give_up(turn, f"A delegated task has run {age:.0f}s")
                return
            if answering or spoken >= len(lines) or self.agent_speaking or self.user_speaking:
                continue
            # Same rule as the cascade: the first once the lookup has run a few seconds (but
            # not on top of what was just said), either one before the silence gets long.
            quiet = now - max(self._quiet_since, turn.wait_from or turn.started)
            gap = max(0.3, s.lookup_max_silence_s - _SPEAK_LAG_S)
            if quiet < gap and not (spoken == 0 and age >= s.lookup_checkin_after_s and quiet >= min(1.0, gap)):
                continue
            self.log.write("check_in", delegation=delegation_id, waited_ms=round(age * 1000), text=lines[spoken])
            self._agent_spoke.clear()
            turn.said_at, turn.said = _now(), lines[spoken]
            await self._send({"type": "session.instructions.append", "delegation_id": None, "content": live_check_in_instruction(lines[spoken])})
            spoken += 1
            try:  # let it be said before judging the silence again
                await asyncio.wait_for(self._agent_spoke.wait(), timeout=2.5)
            except asyncio.TimeoutError:
                self._quiet_since = _now()

    async def _give_up(self, turn: _BackendTurn, why: str) -> None:
        if turn.gave_up or self._closing:
            return
        turn.gave_up = True
        await self.note(f"{why}: telling the voice to stop waiting.", "error")
        await self._send({"type": "session.instructions.append", "delegation_id": None, "content": LIVE_GIVE_UP_INSTRUCTION})

    async def _make_sure_it_is_said(self, summary: str, line: str, heard: int) -> None:
        """A check-in was handed to the voice just as the result arrived.

        On real calls GPT-Live then said the check-in and nothing else: the caller never
        got the answer. So watch what it says next, and if that is no more than the
        check-in, hand it the result again, this time as something to say.
        """
        started = _now()  # `heard` is how much the voice had said when the result arrived
        while _now() - started < 8.0:
            await asyncio.sleep(0.1)
            if self._closing:
                return
            if _now() - started >= 2.0 and not self.agent_speaking and _now() - self._quiet_since >= 1.5:
                break
        if self._agent_chars - heard > len(line) + 25 or self._work > 0 or self.user_speaking:
            return  # it went on to say more than the check-in, or the conversation has moved on
        await self.note("A result arrived on top of a check-in and was not spoken: handing it to the voice again.")
        await self._send(
            {"type": "session.commentary.append", "delegation_id": None, "content": ("The lookup has come back. Tell the caller now: " + summary)[:_COMMENTARY_LIMIT]}
        )

    async def _answer_function_calls(self, calls: list[dict], turn: _BackendTurn | None = None) -> None:
        """Run the tools the backend asked for, return every result, then let it continue."""
        # Lookups asked for together run side by side; anything that changes state runs alone, in order.
        batch = [(str(item.get("name") or ""), self.app.registry.parse_arguments(item.get("arguments"))) for item in calls]
        if turn is not None:
            turn.tools_running += 1
        added = ""
        try:
            outcomes = await self.app.registry.call_batch(batch, self.ctx, runner=self.run_tool)
            if turn is not None and not self.ctx.end_call_requested and not any(outcome.source == "timeout" for outcome in outcomes):
                added = await self._what_the_caller_added(turn)
        finally:
            if turn is not None:
                turn.tools_running -= 1
        if turn is not None and any(outcome.source == "timeout" for outcome in outcomes):
            # The practice system never answered. Say so now; the backend's note saying the
            # same is a second or two behind, and the caller has waited long enough.
            await self._give_up(turn, "The practice system did not answer in time")
        for item, outcome in zip(calls, outcomes):
            await self._send(
                {
                    "type": "response.item.create",
                    "item": {"type": "function_call_output", "call_id": item["call_id"], "output": outcome.to_json()},
                }
            )
        if added:
            # The backend only knows what was said up to the hand-off. Tell it the rest with the
            # results, so its next step (a narrower search, say) takes it into account.
            self.log.write("caller_added", text=added)
            turn.extended, turn.wait_from = turn.extended + 1, _now()
            await self._send(
                {
                    "type": "response.item.create",
                    "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": caller_added_note(added)}]},
                }
            )
        await self._send({"type": "response.create"})
        if turn is not None:
            turn.handed_back_at = _now()
        if self.ctx.end_call_requested and not self._closing:
            self._spawn(self._hang_up_after_farewell("agent ended the call"))

    async def _what_the_caller_added(self, turn: _BackendTurn) -> str:
        """What the caller has said since this task was handed off, once they have finished saying it.

        GPT-Live answers a caller who speaks during a lookup, but the backend doing the
        lookup never hears them: on a real call "could you make it an afternoon?" was met
        with the two morning times already on their way. Nothing is waited for unless they
        did speak during the task; if they have only just spoken, this waits briefly for
        their transcript, which trails their voice.
        """
        deadline = _now() + _ADDED_WAIT_S
        while _now() < deadline and not self._closing:
            now = _now()
            if not turn.added and self._user_started_at <= turn.started:
                break  # they have said nothing since the hand-off
            settling = self.user_speaking or now - self._user_stopped_at < _ADDED_SETTLE_S or now - self._user_words_at < _ADDED_QUIET_S
            if not settling:
                break
            await asyncio.sleep(0.05)
        added, turn.added = " ".join(turn.added.split()), ""
        if set(re.findall(r"[a-z']+", added.lower())) <= _COURTESIES:
            return ""  # "Thanks, Maya." or nothing at all
        return added[:400]

    # -- Claude as the delegate (client delegation) ---------------------------------
    def _backend_system(self) -> list[dict]:
        return backend_system_blocks(self.app.ehr, self.ctx)

    def _transcript_since_last_delegation(self) -> str:
        lines = self._lines[self._delegated_upto :]
        self._delegated_upto = len(self._lines)
        return "\n".join(f"{'Caller' if role == 'user' else 'Maya'}: {text.strip()}" for role, text in lines if text.strip())

    async def _claude_delegate(self, delegation_id: str) -> None:
        async with self._delegate_lock:  # one task at a time, in the order they were delegated
            await asyncio.sleep(0.12)  # let the last transcript fragments of the request arrive
            transcript = self._transcript_since_last_delegation() or "(no new speech)"
            self._backend_history.add_user_text(
                "Conversation since your last note (speech transcripts; they can contain mistakes):\n"
                f"{transcript}\n\nHandle the caller's latest request."
            )
            try:
                text, produced = await run_tool_loop(
                    self.brain,
                    system=self._backend_system(),
                    messages=self._backend_history.messages,
                    tools=self.app.registry.anthropic_tools(),
                    registry=self.app.registry,
                    ctx=self.ctx,
                    on_tool=self._delegate_tool_done,
                )
                self._backend_history.extend(produced)
            except BrainError as err:
                await self.note(str(err), "error")
                text = "The scheduling system is not responding right now. Apologize, and offer to take a message or try again in a moment."
            text = (text or "Nothing could be completed. Ask the caller to say what they need once more.").strip()
            text = normalize(text)  # numbers, dates and addresses as words, so the voice model reads them right
            await self._send(
                {"type": "session.commentary.append", "delegation_id": delegation_id, "content": text[:_COMMENTARY_LIMIT]}
            )
            self._work_done(delegation_id, text)
            if self.ctx.end_call_requested and not self._closing:
                self._spawn(self._hang_up_after_farewell("agent ended the call"))

    async def _delegate_tool_done(self, outcome: ToolOutcome) -> None:
        self.log.write("tool", name=outcome.name, args=outcome.args, ok=outcome.ok, result=outcome.data, ms=outcome.ms)
        await self.announce_tool(outcome)

    # ------------------------------------------------------------------
    # Input from the browser (activity for nudging, latency, hang-up)
    # ------------------------------------------------------------------
    async def on_client_json(self, msg: dict) -> None:
        kind = msg.get("type")
        if kind == "hangup":
            await self._close(str(msg.get("reason") or "caller hung up"))
        elif kind == "latency":
            self.record_latency(float(msg.get("ms") or 0))
        elif kind == "activity":
            who, event = msg.get("who"), msg.get("event")
            if who == "user":
                self.user_speaking = event == "speech_start"
                if self.user_speaking:
                    self._user_started_at = _now()
                    self.nudges.disarm()
                else:
                    self._user_stopped_at = _now()
            elif who == "agent":
                self.agent_speaking = event == "audio_start"
                if self.agent_speaking:
                    self._agent_quiet.clear()
                    self._agent_spoke.set()
                else:
                    self._agent_quiet.set()
                    self._quiet_since = _now()
            self._rearm()

    def _rearm(self) -> None:
        """Run the silence clock only while nobody is talking and nothing is in flight."""
        if self.user_speaking or self.agent_speaking or self._work > 0 or self._closing or self.conn is None:
            self.nudges.disarm()
        elif not self.nudges.armed:
            self.nudges.arm()

    async def _nudge_due(self, level: int, seconds: float) -> None:
        if self.user_speaking or self.agent_speaking or self._work > 0 or self._closing:
            self.nudges.retract()
            return
        await self.note(f"Caller silent for {seconds:.0f}s: nudge {level} of 3.")
        await self._send(
            {"type": "session.instructions.append", "delegation_id": None, "content": live_silence_instruction(level, seconds)}
        )
        if level >= 3:
            self._spawn(self._hang_up_after_farewell("no response from caller"))
        else:
            self.nudges.arm()  # restarted when the agent finishes speaking; this covers it not speaking at all

    # ------------------------------------------------------------------
    # Ending the call
    # ------------------------------------------------------------------
    async def _hang_up_after_farewell(self, reason: str) -> None:
        """Let the goodbye play out, then close. Bounded, in case no audio activity is reported."""
        self._agent_spoke.clear()
        if not self.agent_speaking:
            try:
                await asyncio.wait_for(self._agent_spoke.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                pass
        try:
            await asyncio.wait_for(self._agent_quiet.wait(), timeout=8.0)
        except asyncio.TimeoutError:
            pass
        await asyncio.sleep(0.4)
        await self._close(reason)

    async def _close(self, reason: str) -> None:
        if self._closing:
            return
        self._closing = True
        self._close_reason = reason
        self.nudges.disarm()
        if not await self._send({"type": "session.close"}):
            return  # not attached yet; run() sends the close as soon as it is
        # `session.closed` normally arrives within a moment and ends the read loop.
        # If it does not, drop the control connection so the call still ends.
        conn = self.conn

        async def force() -> None:
            await asyncio.sleep(4.0)
            if conn is not None and self.conn is conn:
                try:
                    await conn.close()
                except Exception:
                    pass

        self._spawn(force())


def _describe_openai_error(err: Exception, model: str) -> str:
    status = getattr(err, "status_code", None)
    message = getattr(err, "message", None) or str(err)
    if status == 401:
        return "OpenAI rejected the API key. Check OPENAI_API_KEY."
    if status in (403, 404):
        return f"This OpenAI project cannot use {model} ({message}). Check LIVE_MODEL and your project's model access."
    if status == 429:
        return f"OpenAI rate or session limit reached ({message})."
    if status:
        return f"OpenAI returned HTTP {status}: {message}"
    return f"{type(err).__name__}: {message}"
