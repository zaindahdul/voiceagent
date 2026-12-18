"""Streaming speech-to-text: ElevenLabs Scribe over a WebSocket.

Scribe v3 Live reports end-of-turn at two confidence levels as well as the words:

* ``eager_end_of_turn``  - "probably done"
* ``turn_resumed``       - "they kept talking"
* ``committed_transcript`` - "done": this segment's transcript is final

On recorded calls both signals follow silence closely: "probably done" came at most
pauses in the middle of a turn, and "done" at nearly every pause over a second. So the
cascade engine takes them as opinions and decides for itself from the words (`receptionist/turn.py`):
"probably done" can start a draft, and "done" ends a turn only when there is no
silence to measure. `TURN_DETECTION=transcriber` makes them the decision again.
"""

from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass
from typing import Awaitable, Callable, Protocol
from urllib.parse import urlencode

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from ..config import Settings

SAMPLE_RATE = 16000

_FATAL = {"auth_error", "quota_exceeded", "unaccepted_terms"}
_ERRORS = {
    "error", "auth_error", "quota_exceeded", "invalid_request", "input_error", "rate_limited",
    "resource_exhausted", "session_time_limit_exceeded", "transcriber_error", "queue_overflow",
    "chunk_size_exceeded", "unaccepted_terms",
}  # fmt: skip


@dataclass
class STTEvent:
    kind: str  # partial | eager_eot | turn_resumed | committed | error | ready
    text: str = ""
    prob: float | None = None
    message: str = ""
    fatal: bool = False  # for kind == "error": transcription cannot continue


class STTError(Exception):
    pass


STTListener = Callable[[STTEvent], Awaitable[None]]


class SpeechToText(Protocol):
    async def start(self) -> None: ...
    async def send_audio(self, pcm: bytes) -> None: ...
    async def set_keyterms(self, terms: list[str]) -> None: ...
    async def close(self) -> None: ...


class ScribeSTT:
    def __init__(self, settings: Settings, on_event: STTListener) -> None:
        self.settings = settings
        self._on_event = on_event
        self._ws: ClientConnection | None = None
        self._reader: asyncio.Task | None = None
        self._closing = False
        self._buffer = bytearray()
        self._chunk_bytes = max(320, SAMPLE_RATE * 2 * settings.stt_chunk_ms // 1000)
        self._profile: dict | None = None
        self._last_partial = ""
        self._keyterms: list[str] = []
        self.profile_name = ""

    # -- connection ------------------------------------------------------------
    def _profiles(self) -> list[tuple[str, dict]]:
        """Connection settings from most to least capable; later ones are fallbacks."""
        s = self.settings
        base = {"model_id": s.eleven_stt_model, "audio_format": "pcm_16000"}
        if s.stt_language:
            base["language_code"] = s.stt_language
        vad = {**base, "commit_strategy": "vad", "vad_silence_threshold_secs": min(s.stt_vad_silence_secs, 0.7)}
        profiles: list[tuple[str, dict]] = []
        if s.eleven_stt_model == "scribe_v3_live":
            turn = {
                **base,
                "commit_strategy": "turn_prediction",
                "end_of_turn_threshold": s.stt_eot_threshold,
                "vad_silence_threshold_secs": s.stt_vad_silence_secs,
            }
            if s.speculative:
                turn["eager_end_of_turn_threshold"] = min(s.stt_eager_threshold, s.stt_eot_threshold)
            profiles.append(("turn prediction", turn))
            profiles.append(("silence detection", vad))
            profiles.append(("silence detection (scribe_v2_realtime)", {**vad, "model_id": "scribe_v2_realtime"}))
        else:
            profiles.append(("silence detection", vad))
        return profiles

    def _url(self, params: dict) -> str:
        return f"wss://{self.settings.eleven_host}/v1/speech-to-text/realtime?{urlencode(params)}"

    async def _open(self, params: dict) -> ClientConnection:
        headers = {"xi-api-key": self.settings.elevenlabs_api_key}
        try:
            ws = await connect(self._url(params), additional_headers=headers, max_size=None, open_timeout=8)
        except InvalidStatus as err:
            status = err.response.status_code
            if status in (401, 403):
                raise STTError("ElevenLabs rejected the API key (speech-to-text). Check ELEVENLABS_API_KEY.") from err
            raise _Rejected(f"HTTP {status}") from err
        except (OSError, asyncio.TimeoutError) as err:
            raise STTError(f"Could not reach ElevenLabs speech-to-text: {err}") from err
        try:
            first = json.loads(await asyncio.wait_for(ws.recv(), timeout=8))
        except (asyncio.TimeoutError, ConnectionClosed, ValueError) as err:
            await ws.close()
            raise _Rejected("no session_started") from err
        kind = first.get("message_type")
        if kind == "session_started":
            return ws
        await ws.close()
        detail = first.get("error") or first.get("message") or kind
        if kind in _FATAL:
            raise STTError(f"ElevenLabs speech-to-text refused the session: {detail}")
        raise _Rejected(str(detail))

    async def start(self) -> None:
        last_reason = ""
        for name, params in self._profiles():
            try:
                self._ws = await self._open(params)
            except _Rejected as err:  # e.g. a parameter this account or model does not accept
                last_reason = str(err)
                continue
            self._profile, self.profile_name = params, name
            self._reader = asyncio.create_task(self._read_loop())
            await self._on_event(STTEvent("ready", message=name))
            return
        raise STTError(f"ElevenLabs speech-to-text would not start a session ({last_reason}).")

    async def _reconnect(self) -> bool:
        if self._profile is None:
            return False
        for delay in (0.2, 0.6, 1.5):
            if self._closing:
                return False
            await asyncio.sleep(delay)
            try:
                self._ws = await self._open(self._profile)
            except (STTError, _Rejected):
                continue
            self._last_partial = ""
            if self._keyterms:
                await self.set_keyterms(self._keyterms)
            return True
        return False

    # -- receiving ---------------------------------------------------------------
    async def _read_loop(self) -> None:
        while not self._closing:
            ws = self._ws
            if ws is None:
                return
            try:
                async for raw in ws:
                    await self._handle(raw)
            except ConnectionClosed:
                pass
            if self._closing:
                return
            # Sessions have a time limit and networks blip; pick up where we left off.
            if not await self._reconnect():
                await self._on_event(STTEvent("error", message="Speech-to-text connection was lost.", fatal=True))
                return

    async def _handle(self, raw: str | bytes) -> None:
        try:
            msg = json.loads(raw)
        except ValueError:
            return
        kind = msg.get("message_type")
        text = msg.get("text") or ""
        if kind == "partial_transcript":
            if text == self._last_partial:
                return  # keep-alive repeat
            self._last_partial = text
            await self._on_event(STTEvent("partial", text, msg.get("turn_probability")))
        elif kind == "eager_end_of_turn":
            await self._on_event(STTEvent("eager_eot", text, msg.get("turn_probability")))
        elif kind == "turn_resumed":
            self._last_partial = text
            await self._on_event(STTEvent("turn_resumed", text))
        elif kind == "committed_transcript":
            self._last_partial = ""
            await self._on_event(STTEvent("committed", text))
        elif kind in _ERRORS:
            detail = msg.get("error") or msg.get("message") or kind
            if kind in _FATAL:
                self._closing = True
            await self._on_event(STTEvent("error", message=f"Speech-to-text: {detail}", fatal=kind in _FATAL))

    # -- sending -----------------------------------------------------------------
    async def send_audio(self, pcm: bytes) -> None:
        self._buffer.extend(pcm)
        while len(self._buffer) >= self._chunk_bytes:
            chunk = bytes(self._buffer[: self._chunk_bytes])
            del self._buffer[: self._chunk_bytes]
            await self._send(
                {
                    "message_type": "input_audio_chunk",
                    "audio_base_64": base64.b64encode(chunk).decode("ascii"),
                    "commit": False,
                    "sample_rate": SAMPLE_RATE,
                }
            )

    async def set_keyterms(self, terms: list[str]) -> None:
        """Bias recognition toward names the caller is likely to say (rejection is non-fatal)."""
        self._keyterms = [t for t in dict.fromkeys(t.strip() for t in terms) if t][:100]
        if self._keyterms:
            await self._send({"message_type": "update_keyterms", "keyterms": self._keyterms})

    async def _send(self, payload: dict) -> None:
        ws = self._ws
        if ws is None or self._closing:
            return
        try:
            await ws.send(json.dumps(payload))
        except ConnectionClosed:
            pass  # the read loop notices and reconnects

    async def close(self) -> None:
        self._closing = True
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:
                pass
        if self._reader is not None:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)


class _Rejected(Exception):
    """This connection profile was refused; try the next one."""
