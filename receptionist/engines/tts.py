"""Streaming text-to-speech: ElevenLabs over a WebSocket.

One socket per spoken response. Text goes in a sentence at a time as the model
writes it; audio comes back as raw PCM with per-character timings, which is what
lets us record exactly what the caller heard when they interrupt.

Opening a socket costs a TLS + WebSocket handshake, so one is always kept warm:
the moment a response takes the warm socket, the next one starts connecting.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Protocol
from urllib.parse import urlencode

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from ..config import Settings

SAMPLE_RATE = 24000
_BYTES_PER_MS = SAMPLE_RATE * 2 / 1000
_WARM_MAX_AGE_S = 150  # ElevenLabs closes idle sockets after inactivity_timeout (180 s)


@dataclass
class TTSChunk:
    audio: bytes  # PCM16 mono at `sample_rate`
    char_starts_ms: list[float] = field(default_factory=list)  # one per character voiced, from stream start

    @property
    def duration_ms(self) -> float:
        return len(self.audio) / _BYTES_PER_MS


class TTSError(Exception):
    pass


class TTSStream(Protocol):
    async def send_text(self, text: str, flush: bool = False) -> None: ...
    async def finish(self) -> None: ...
    async def abort(self) -> None: ...
    def chunks(self) -> AsyncIterator[TTSChunk]: ...


class TextToSpeech(Protocol):
    sample_rate: int

    async def open(self) -> TTSStream: ...
    def prewarm(self) -> None: ...
    async def close(self) -> None: ...


class ElevenStream:
    def __init__(self, ws: ClientConnection) -> None:
        self._ws = ws
        self._audio_ms = 0.0
        self._closed = False

    async def send_text(self, text: str, flush: bool = False) -> None:
        if self._closed or not text:
            return
        payload: dict = {"text": text if text.endswith(" ") else text + " "}
        if flush:
            payload["flush"] = True
        try:
            await self._ws.send(json.dumps(payload))
        except ConnectionClosed as err:
            raise TTSError("The text-to-speech connection closed unexpectedly.") from err

    async def finish(self) -> None:
        """No more text: the service voices what is buffered, then ends the stream."""
        if self._closed:
            return
        try:
            await self._ws.send(json.dumps({"text": ""}))
        except ConnectionClosed:
            pass

    async def abort(self) -> None:
        self._closed = True
        try:
            await self._ws.close()
        except Exception:
            pass

    async def chunks(self) -> AsyncIterator[TTSChunk]:
        try:
            async for raw in self._ws:
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                if "audio" not in msg and not msg.get("isFinal") and (msg.get("error") or msg.get("message")):
                    raise TTSError(f"ElevenLabs text-to-speech: {msg.get('message') or msg.get('error')}")
                audio_b64 = msg.get("audio")
                if audio_b64:
                    audio = base64.b64decode(audio_b64)
                    starts: list[float] = []
                    alignment = msg.get("alignment") or msg.get("normalizedAlignment") or {}
                    # Timings are relative to this chunk; shift them onto the stream's clock.
                    for relative in alignment.get("charStartTimesMs") or []:
                        starts.append(self._audio_ms + float(relative))
                    self._audio_ms += len(audio) / _BYTES_PER_MS
                    yield TTSChunk(audio, starts)
                if msg.get("isFinal"):
                    break
        except ConnectionClosed:
            pass
        finally:
            await self.abort()


class ElevenTTS:
    sample_rate = SAMPLE_RATE

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._warm: asyncio.Task | None = None
        self._warm_at = 0.0
        self._closed = False

    def _url(self) -> str:
        params = {
            "model_id": self.settings.eleven_tts_model,
            "output_format": f"pcm_{SAMPLE_RATE}",
            "auto_mode": "true",  # we send whole sentences, so skip the service's text buffering
            "sync_alignment": "true",  # per-character timings arrive with the audio
            "inactivity_timeout": "180",
        }
        return f"wss://{self.settings.eleven_host}/v1/text-to-speech/{self.settings.eleven_voice_id}/stream-input?{urlencode(params)}"

    async def _connect(self) -> ClientConnection:
        headers = {"xi-api-key": self.settings.elevenlabs_api_key}
        try:
            ws = await connect(self._url(), additional_headers=headers, max_size=None, open_timeout=8)
        except InvalidStatus as err:
            status = err.response.status_code
            if status in (401, 403):
                raise TTSError("ElevenLabs rejected the API key (text-to-speech). Check ELEVENLABS_API_KEY.") from err
            if status in (400, 404, 422):
                raise TTSError(
                    f"ElevenLabs refused the voice or model (HTTP {status}). "
                    "Check ELEVENLABS_VOICE_ID and ELEVENLABS_TTS_MODEL."
                ) from err
            raise TTSError(f"ElevenLabs text-to-speech refused the connection (HTTP {status}).") from err
        except (OSError, asyncio.TimeoutError) as err:
            raise TTSError(f"Could not reach ElevenLabs text-to-speech: {err}") from err
        init = {
            "text": " ",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.8,
                "speed": max(0.7, min(1.2, self.settings.eleven_tts_speed)),
            },
        }
        await ws.send(json.dumps(init))
        return ws

    def prewarm(self) -> None:
        """Start connecting the socket the next response will use."""
        if self._closed:
            return
        warm = self._warm
        if warm is not None:
            if not warm.done():
                return
            healthy = not warm.cancelled() and warm.exception() is None
            if healthy and self._fresh() and warm.result().close_code is None:
                return
            if healthy:  # connected but gone stale: replace it
                asyncio.ensure_future(warm.result().close())
        self._warm = asyncio.create_task(self._connect())
        self._warm_at = time.monotonic()

    def _fresh(self) -> bool:
        return time.monotonic() - self._warm_at < _WARM_MAX_AGE_S

    async def open(self) -> ElevenStream:
        warm, self._warm = self._warm, None
        ws: ClientConnection | None = None
        if warm is not None:
            try:
                candidate = await warm
                if self._fresh() and candidate.close_code is None:
                    ws = candidate
                else:
                    await candidate.close()
            except TTSError:
                ws = None  # connect fresh below so the real error surfaces
        if ws is None:
            ws = await self._connect()
        self.prewarm()
        return ElevenStream(ws)

    async def close(self) -> None:
        self._closed = True
        warm, self._warm = self._warm, None
        if warm is not None:
            if not warm.done():
                warm.cancel()
            try:
                ws = await warm
                await ws.close()
            except BaseException:
                pass
