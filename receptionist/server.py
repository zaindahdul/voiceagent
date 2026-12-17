"""HTTP + WebSocket server: serves the test page and hosts the calls.

One WebSocket per call (`/ws/call`). The first message picks the engine; after
that the socket carries captions, tool activity and timing to the browser, and,
for the cascade engine, audio in both directions.
"""

from __future__ import annotations

import asyncio
import json
from urllib.parse import urlparse

from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .calls import AppState, CallSession, ClientChannel
from .config import WEB_DIR, Settings, get_settings
from .ehr import EHR, PRACTICE
from .prompts import AGENT_NAME
from .tools import ToolRegistry

ENGINES = {
    "live": "GPT-Live voice, GPT backend",
    "live-claude": "GPT-Live voice, Claude backend",
    "cascade": "ElevenLabs speech + Claude",
}


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    ehr = EHR(timezone=settings.practice_timezone)
    state = AppState(settings=settings, ehr=ehr, registry=ToolRegistry(ehr, latency_ms=settings.ehr_latency_ms))

    app = FastAPI(title="AI receptionist", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.voice = state

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/config")
    async def config() -> dict:
        status = settings.engine_status()
        return {
            "practice": PRACTICE["name"],
            "agent": AGENT_NAME,
            "mock": settings.mock,
            "engines": [
                {"id": engine, "label": label, **status[engine]} for engine, label in ENGINES.items()
            ],
            "models": {
                "live": settings.live_model,
                "live_voice": settings.live_voice,
                "live_backend": settings.live_backend_model,
                "claude": settings.claude_model,
                "stt": settings.eleven_stt_model,
                "tts": settings.eleven_tts_model,
            },
            "nudge_seconds": [settings.nudge_first_s, settings.nudge_second_s, settings.nudge_final_s],
            "ehr": ehr.snapshot(),
        }

    @app.get("/api/ehr")
    async def ehr_snapshot() -> dict:
        return ehr.snapshot()

    @app.post("/api/ehr/reset")
    async def ehr_reset() -> dict:
        ehr.reset()
        return ehr.snapshot()

    @app.post("/api/ehr/conflict")
    async def ehr_conflict() -> dict:
        """Test hook: the next booking attempt finds its slot was just taken."""
        ehr.fail_next_booking = True
        return {"armed": True}

    @app.websocket("/ws/call")
    async def call_socket(ws: WebSocket) -> None:
        if not _same_origin(ws):
            await ws.close(code=1008)
            return
        await ws.accept()
        channel = ClientChannel(ws)
        try:
            start = json.loads(await asyncio.wait_for(ws.receive_text(), timeout=15))
        except Exception:
            await ws.close(code=1003)
            return
        engine = str(start.get("engine") or "")
        status = settings.engine_status().get(engine)
        if start.get("type") != "start" or status is None:
            await channel.send("error", message=f"Unknown engine {engine!r}.")
            await ws.close()
            return
        if not status["ready"]:
            await channel.send("error", message=f"{ENGINES[engine]} needs {' and '.join(status['missing'])} in .env.")
            await ws.close()
            return

        call = _make_call(state, channel, engine, start.get("caller_phone") or None)
        state.calls[call.call_id] = call
        runner = asyncio.ensure_future(call.run(start))
        reader = asyncio.ensure_future(_pump_client(ws, call))
        try:
            await asyncio.wait({runner, reader}, return_when=asyncio.FIRST_COMPLETED)
            if not runner.done():
                # The browser went away: hang up and give the engine a moment to finish cleanly.
                try:
                    await call.on_client_json({"type": "hangup"})
                    await asyncio.wait_for(asyncio.shield(runner), timeout=6)
                except Exception:
                    pass
        finally:
            for task in (reader, runner):
                if not task.done():
                    task.cancel()
            await asyncio.gather(reader, runner, return_exceptions=True)
            state.calls.pop(call.call_id, None)
            try:
                await ws.close()
            except Exception:
                pass

    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    return app


def _make_call(state: AppState, channel: ClientChannel, engine: str, caller_phone: str | None) -> CallSession:
    if engine == "cascade":
        from .engines.cascade import CascadeCall

        return CascadeCall(state, channel, caller_phone)
    from .engines.live import LiveCall

    return LiveCall(state, channel, caller_phone, backend="claude" if engine == "live-claude" else "responses")


async def _pump_client(ws: WebSocket, call: CallSession) -> None:
    """Forward everything the browser sends to the call until it disconnects."""
    while True:
        message = await ws.receive()
        if message.get("type") == "websocket.disconnect":
            return
        data = message.get("bytes")
        if data is not None:
            await call.on_client_audio(data)
            continue
        text = message.get("text")
        if text:
            try:
                payload = json.loads(text)
            except ValueError:
                continue
            if isinstance(payload, dict):
                await call.on_client_json(payload)


def _same_origin(ws: WebSocket) -> bool:
    """Only pages served by this server may open a call (it holds the API keys)."""
    origin = ws.headers.get("origin")
    if not origin:
        return True  # non-browser clients (tests, scripts) send no Origin
    return urlparse(origin).netloc == ws.headers.get("host")


app = create_app()
