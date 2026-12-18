"""Shared plumbing for one phone call, whichever engine carries it.

Both engines speak the same small protocol to the browser (captions, tool
activity, timing, hang-up) and share the same policy for nudging a silent caller,
so the test page and the behaviour are identical apart from the voice pipeline.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from .config import Settings
from .ehr import EHR
from .lookups import LookupCache
from .tools import CallContext, ToolOutcome, ToolRegistry


class ClientChannel:
    """The app WebSocket to the browser. Sends are serialized, bounded in time, and never raise.

    A browser that stops reading its socket would otherwise park every later send
    (and whatever was waiting on it, such as the hang-up at the call limit) forever.
    After one send times out the channel is treated as gone.
    """

    def __init__(self, websocket: Any, send_timeout: float = 5.0) -> None:
        self._ws = websocket
        self._lock = asyncio.Lock()
        self._send_timeout = send_timeout
        self.closed = False
        self.tap: Callable[[str, dict], None] | None = None  # a test run reads along (testbench.py)

    async def _deliver(self, sending: Callable[[], Awaitable[None]]) -> None:
        if self.closed:
            return
        async with self._lock:
            if self.closed:  # an earlier send timed out while this one waited its turn
                return
            try:
                await asyncio.wait_for(sending(), self._send_timeout)
            except Exception:  # includes the timeout
                self.closed = True

    async def send(self, type: str, **fields: Any) -> None:
        if self.tap is not None:
            try:
                self.tap(type, fields)
            except Exception:  # watching a call must never break it
                pass
        text = json.dumps({"type": type, **fields}, ensure_ascii=False)
        await self._deliver(lambda: self._ws.send_text(text))

    async def send_bytes(self, data: bytes) -> None:
        await self._deliver(lambda: self._ws.send_bytes(data))


class CallLog:
    """One JSON line per event, plus a readable transcript when the call ends."""

    def __init__(self, directory: Path, call_id: str) -> None:
        self.call_id = call_id
        self.started = time.time()
        self._t0 = time.perf_counter()
        self.transcript: list[dict] = []
        self.latencies: list[float] = []
        self._dir = directory
        self._file = None
        try:
            directory.mkdir(parents=True, exist_ok=True)
            self._file = open(directory / f"{call_id}.jsonl", "a", encoding="utf-8")
        except OSError:
            self._file = None  # logging must never take a call down

    def elapsed(self) -> float:
        return round(time.perf_counter() - self._t0, 3)

    def write(self, record: str, /, **data: Any) -> None:
        if self._file is None:
            return
        try:
            self._file.write(json.dumps({"t": self.elapsed(), "record": record, **data}, ensure_ascii=False, default=str) + "\n")
            self._file.flush()
        except (OSError, ValueError):
            pass

    def say(self, role: str, text: str) -> None:
        text = text.strip()
        if not text:
            return
        if self.transcript and self.transcript[-1]["role"] == role and role != "tool":
            self.transcript[-1]["text"] += " " + text
        else:
            self.transcript.append({"role": role, "text": text, "t": self.elapsed()})

    def close(self) -> None:
        if self._file is None:
            return
        try:
            self._file.close()
            lines = [f"[{entry['t']:7.1f}s] {entry['role'].upper():6} {entry['text']}" for entry in self.transcript]
            if self.latencies:
                ordered = sorted(self.latencies)
                lines.append("")
                lines.append(
                    f"Voice-to-voice latency over {len(ordered)} turns: "
                    f"median {ordered[len(ordered) // 2]:.0f} ms, max {ordered[-1]:.0f} ms"
                )
            (self._dir / f"{self.call_id}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError:
            pass
        self._file = None


class NudgePolicy:
    """When to check on a caller who has gone quiet.

    Three steps, each after a longer stretch of silence: a gentle in-context
    check-in, then "are you still there?", then a goodbye and hang-up. A caller
    who said "hold on a second" gets a much longer first fuse. The clock only runs
    while the floor is open: nobody is speaking and no work is in flight.
    """

    def __init__(self, settings: Settings, fire: Callable[[int, float], Awaitable[None]]) -> None:
        self._settings = settings
        self._fire = fire
        self._timer: asyncio.Task | None = None
        self._patient = False
        self.level = 0

    def _next_delay(self) -> float | None:
        s = self._settings
        if self.level == 0:
            return s.nudge_patient_s if self._patient else s.nudge_first_s
        if self.level == 1:
            return s.nudge_second_s
        if self.level == 2:
            return s.nudge_final_s
        return None

    def arm(self) -> None:
        self.disarm()
        delay = self._next_delay()
        if delay is not None and delay > 0:
            self._timer = asyncio.create_task(self._wait(delay, self.level + 1))

    async def _wait(self, delay: float, level: int) -> None:
        await asyncio.sleep(delay)
        self._timer = None  # so a disarm() during the callback cannot cancel it half-way
        self.level = level
        self._patient = False
        await self._fire(level, delay)

    def disarm(self) -> None:
        timer, self._timer = self._timer, None
        if timer is not None and not timer.done():
            timer.cancel()

    def caller_spoke(self) -> None:
        self.level = 0
        self.disarm()

    def caller_asked_for_time(self) -> None:
        self._patient = True

    def retract(self) -> None:
        """A nudge was scheduled but never reached the caller."""
        self.level = max(0, self.level - 1)

    @property
    def armed(self) -> bool:
        return self._timer is not None


@dataclass
class AppState:
    settings: Settings
    ehr: EHR
    registry: ToolRegistry
    brain: Any = None  # ClaudeBrain (or a mock), created on first use
    openai: Any = None  # AsyncOpenAI, created on first use
    calls: dict[str, "CallSession"] = field(default_factory=dict)


class CallSession:
    engine = ""
    bench: Any = None  # the test run this call belongs to, if any (testbench.py)

    def __init__(self, app: AppState, channel: ClientChannel, caller_phone: str | None = None) -> None:
        self.app = app
        self.settings = app.settings
        self.channel = channel
        self.call_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        self.ctx = CallContext(call_id=self.call_id, engine=self.engine, caller_phone=caller_phone)
        if app.settings.lookup_cache_s > 0:
            self.ctx.cache = LookupCache(app.ehr, ttl_s=app.settings.lookup_cache_s)
        self.log = CallLog(app.settings.log_dir, self.call_id)
        self.ended = asyncio.Event()
        self.end_reason = ""
        self.log.write("call_started", engine=self.engine, caller_phone=caller_phone)

    # -- overridden by engines -----------------------------------------------
    async def run(self, start: dict) -> None:
        raise NotImplementedError

    async def on_client_json(self, msg: dict) -> None:
        raise NotImplementedError

    async def on_client_audio(self, data: bytes) -> None:
        return None

    # -- shared helpers --------------------------------------------------------
    async def emit(self, type: str, **fields: Any) -> None:
        await self.channel.send(type, **fields)

    async def note(self, message: str, level: str = "info") -> None:
        """A line for the event log in the UI and on disk."""
        self.log.write("note", level=level, message=message)
        await self.emit("event", level=level, message=message)

    def start_prefetch(self) -> None:
        """Read what this call will almost certainly need, now, while the greeting plays."""
        if self.ctx.cache is not None and self.settings.lookup_prefetch:
            self.ctx.cache.prefetch(lambda: self.app.registry.trip(self.ctx), self.ctx.caller_phone)

    async def announce_tool(self, outcome: ToolOutcome) -> None:
        """Show a completed tool call in the UI, and refresh the schedule if it changed something."""
        self.log.say("tool", f"{outcome.name}({json.dumps(outcome.args, ensure_ascii=False)}) -> {outcome.to_json()}")
        await self.emit("tool", name=outcome.name, args=outcome.args, ok=outcome.ok, result=outcome.data, ms=outcome.ms, source=outcome.source)
        spec = self.app.registry.get(outcome.name)
        if spec is not None and spec.side_effect and outcome.ok and outcome.name != "end_call":
            await self.emit("ehr", **self.app.ehr.snapshot())

    async def run_tool(self, name: str, args: Any, *, announce: bool = True) -> ToolOutcome:
        outcome = await self.app.registry.call(name, args, self.ctx)
        self.log.write("tool", name=name, args=outcome.args, ok=outcome.ok, result=outcome.data, ms=outcome.ms, source=outcome.source)
        if announce:
            await self.announce_tool(outcome)
        return outcome

    def record_latency(self, ms: float) -> None:
        if 0 < ms < 30000 and len(self.log.latencies) < 2000:  # reported by the browser, so bounded
            self.log.latencies.append(ms)
        self.log.write("latency", ms=ms)

    async def finish(self, reason: str) -> None:
        """Mark the call over and tell the browser. Engines release their own resources first."""
        if self.ended.is_set():
            return
        self.end_reason = reason
        self.ended.set()
        if self.ctx.cache is not None:
            self.ctx.cache.close()
        self.log.write("call_ended", reason=reason)
        self.log.close()
        await self.emit("ended", reason=reason)
        self.app.calls.pop(self.call_id, None)
