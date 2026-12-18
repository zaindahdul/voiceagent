"""Shared test fixtures: a fixed clock, a throwaway log directory, and a fake browser."""

from __future__ import annotations

import asyncio
import json
import struct
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from receptionist.calls import AppState, ClientChannel
from receptionist.config import Settings
from receptionist.ehr import EHR
from receptionist.tools import ToolRegistry

TZ = ZoneInfo("America/Los_Angeles")
# A Wednesday afternoon, so "today", "tomorrow" and the weekend are all in play.
FIXED_NOW = datetime(2026, 12, 16, 14, 5, tzinfo=TZ)


@pytest.fixture
def ehr() -> EHR:
    return EHR(now_fn=lambda: FIXED_NOW)


@pytest.fixture
def settings(tmp_path) -> Settings:
    s = Settings()
    s.mock = True
    s.log_dir = tmp_path / "calls"
    # No provider keys, whatever the developer's own .env holds: tests never call a paid API.
    s.openai_api_key = s.elevenlabs_api_key = ""
    s.anthropic_api_key_set = False
    # Whatever the developer's own .env says about hosting, tests start from the local defaults.
    s.hosted, s.access_code, s.max_call_seconds, s.max_concurrent_calls = False, "", 0, 0
    s.engines = ""  # ...and from the default choice of engines on offer
    # Short fuses so turn-taking tests run in milliseconds.
    s.nudge_first_s, s.nudge_second_s, s.nudge_final_s, s.nudge_patient_s = 0.25, 0.25, 0.25, 1.0
    s.hold_max_ms, s.hold_after_speech_end_ms = 250, 120
    # Turn detection with its real proportions (short, medium, long) at a test's scale, and no
    # pause before a booking, so tests that book do not each sit through it.
    s.turn_detection, s.turn_action_wait_ms = "semantic", 0
    s.turn_complete_wait_ms, s.turn_unsure_wait_ms, s.turn_incomplete_wait_ms = 60, 150, 450
    s.turn_settle_ms, s.turn_draft_lead_ms = 20, 100
    s.ehr_latency_ms = 0
    # Slow-lookup behaviour is pinned so that only the tests about it depend on it: nothing
    # is fetched ahead of time or started from half a sentence unless a test turns it on.
    s.lookup_prefetch = s.lookup_early = False
    s.lookup_cache_s, s.lookup_direct_offers = 60.0, True
    s.lookup_timeout_s, s.lookup_checkin_after_s, s.lookup_max_silence_s, s.lookup_max_checkins = 13.0, 3.0, 2.0, 2
    return s


@pytest.fixture
def app(settings, ehr) -> AppState:
    return AppState(settings=settings, ehr=ehr, registry=ToolRegistry(ehr))


class FakeBrowser:
    """Plays the browser's part of the protocol: receives audio, reports playback."""

    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.audio_ms: dict[int, float] = {}
        self.autoplay = True  # report started/drained as audio arrives
        self.call = None
        self._waiters: list[tuple] = []

    # -- the websocket surface ClientChannel uses ----------------------------
    async def send_text(self, raw: str) -> None:
        msg = json.loads(raw)
        self.messages.append(msg)
        for predicate, future in list(self._waiters):
            if not future.done() and predicate(msg):
                future.set_result(msg)
        if self.call is None:
            return
        kind, rid = msg.get("type"), msg.get("response_id")
        if kind == "audio_flush":
            await self.call.on_client_json({"type": "playback", "event": "flushed", "response_id": rid, "played_ms": self.played.get(rid, 0.0)})
        elif kind == "audio_end" and self.autoplay:
            await self.finish_playback(rid)

    async def send_bytes(self, data: bytes) -> None:
        (rid,) = struct.unpack("<I", data[:4])
        first = rid not in self.audio_ms
        self.audio_ms[rid] = self.audio_ms.get(rid, 0.0) + (len(data) - 4) / 48.0
        if first and self.call is not None:
            await self.call.on_client_json({"type": "playback", "event": "started", "response_id": rid, "played_ms": 0})

    # -- helpers for tests -----------------------------------------------------
    played: dict[int, float] = {}

    async def finish_playback(self, rid: int) -> None:
        self.played[rid] = self.audio_ms.get(rid, 0.0)
        await self.call.on_client_json({"type": "playback", "event": "drained", "response_id": rid, "played_ms": self.played[rid]})

    def of(self, kind: str) -> list[dict]:
        return [m for m in self.messages if m.get("type") == kind]

    def agent_text(self, rid: int | None = None) -> str:
        parts = [m["text"] for m in self.of("caption") if m["role"] == "agent" and m.get("mode") == "append" and (rid is None or m["id"] == f"a{rid}")]
        return " ".join(parts)

    async def wait_for(self, predicate, timeout: float = 2.0) -> dict:
        for msg in self.messages:
            if predicate(msg):
                return msg
        future = asyncio.get_running_loop().create_future()
        self._waiters.append((predicate, future))
        return await asyncio.wait_for(future, timeout)

    async def wait_type(self, kind: str, timeout: float = 2.0, **fields) -> dict:
        return await self.wait_for(lambda m: m.get("type") == kind and all(m.get(k) == v for k, v in fields.items()), timeout)

    def mark(self) -> int:
        return len(self.messages)

    async def wait_new(self, start: int, predicate, timeout: float = 2.0) -> dict:
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            for msg in self.messages[start:]:
                if predicate(msg):
                    return msg
            if asyncio.get_running_loop().time() > deadline:
                raise asyncio.TimeoutError("no matching message")
            await asyncio.sleep(0.005)


@pytest.fixture
def browser() -> FakeBrowser:
    b = FakeBrowser()
    b.played = {}
    return b


@pytest.fixture
def channel(browser) -> ClientChannel:
    return ClientChannel(browser)
