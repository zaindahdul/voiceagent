"""HTTP + WebSocket server: serves the test page and hosts the calls.

One WebSocket per call (`/ws/call`). The first message picks the engine; after
that the socket carries captions, tool activity and timing to the browser, and,
for the cascade engine, audio in both directions.

When the server is shared as a link rather than run on localhost, `ACCESS_CODE`
closes the page, the API and the call socket to anyone without the code, and
`MAX_CALL_SECONDS` ends each call before the host's own connection limit does.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
from typing import Any
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, HTTPException, Request, Response, WebSocket
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.requests import HTTPConnection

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

ACCESS_COOKIE = "receptionist_access"
ACCESS_COOKIE_MAX_AGE = 30 * 24 * 3600


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    ehr = EHR(timezone=settings.practice_timezone)
    state = AppState(settings=settings, ehr=ehr, registry=ToolRegistry(ehr, latency_ms=settings.ehr_latency_ms))

    app = FastAPI(title="AI receptionist", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.voice = state

    def require_access(request: Request) -> None:
        if not _has_access(request, settings):
            raise HTTPException(status_code=401, detail="Access code required.")

    guarded = [Depends(require_access)]

    @app.get("/")
    async def index(request: Request, code: str | None = None) -> Response:
        if settings.access_code and code is not None:
            if hmac.compare_digest(code.strip().encode(), settings.access_code.encode()):
                # Remember this browser, and take the code back out of the address bar.
                response = RedirectResponse("/", status_code=303)
                response.set_cookie(
                    ACCESS_COOKIE,
                    _access_token(settings.access_code),
                    max_age=ACCESS_COOKIE_MAX_AGE,
                    httponly=True,
                    samesite="lax",
                    secure=_is_https(request),
                )
                return response
        elif _has_access(request, settings):
            return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-store"})
        return FileResponse(WEB_DIR / "gate.html", status_code=401, headers={"Cache-Control": "no-store"})

    @app.get("/api/config", dependencies=guarded)
    async def config() -> dict:
        status = settings.engine_status()
        return {
            "practice": PRACTICE["name"],
            "agent": AGENT_NAME,
            "mock": settings.mock,
            "hosted": settings.hosted,
            "keys_location": settings.keys_location,
            "call_limit": _duration(settings.max_call_seconds) if settings.max_call_seconds > 0 else None,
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

    @app.get("/api/ehr", dependencies=guarded)
    async def ehr_snapshot() -> dict:
        return ehr.snapshot()

    @app.post("/api/ehr/reset", dependencies=guarded)
    async def ehr_reset() -> dict:
        ehr.reset()
        return ehr.snapshot()

    @app.post("/api/ehr/conflict", dependencies=guarded)
    async def ehr_conflict() -> dict:
        """Test hook: the next booking attempt finds its slot was just taken."""
        ehr.fail_next_booking = True
        return {"armed": True}

    @app.websocket("/ws/call")
    async def call_socket(ws: WebSocket) -> None:
        if not _same_origin(ws) or not _has_access(ws, settings):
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
            await channel.send("error", message=f"{ENGINES[engine]} needs {' and '.join(status['missing'])} in {settings.keys_location}.")
            await ws.close()
            return

        call = _make_call(state, channel, engine, start.get("caller_phone") or None)
        state.calls[call.call_id] = call
        runner = asyncio.ensure_future(call.run(start))
        reader = asyncio.ensure_future(_pump_client(ws, call))
        tasks = [reader, runner]
        if settings.max_call_seconds > 0:
            tasks.append(asyncio.ensure_future(_enforce_time_limit(call, settings.max_call_seconds)))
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
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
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
                if payload.get("type") == "ehr":
                    await _ehr_action(call, payload.get("action"))
                else:
                    await call.on_client_json(payload)


async def _ehr_action(call: CallSession, action: Any) -> None:
    """The page's schedule buttons, while a call is up.

    They travel over the call's own socket so they always reach the server
    instance holding the call; a host may be running more than one, and a plain
    HTTP request could land on another whose schedule is a separate copy.
    """
    ehr = call.app.ehr
    if action == "reset":
        ehr.reset()
        await call.emit("ehr", **ehr.snapshot())
    elif action == "conflict":
        ehr.fail_next_booking = True


async def _enforce_time_limit(call: CallSession, seconds: int) -> None:
    """End the call with an explanation before the host closes the connection without one."""
    warning = 30 if seconds >= 90 else 0
    await asyncio.sleep(seconds - warning)
    if warning:
        await call.emit("notice", message=f"{warning} seconds left: this demo ends each call after {_duration(seconds)}.")
        await asyncio.sleep(warning)
    await call.emit("notice", message=f"This demo ends each call after {_duration(seconds)}. Start another call to carry on.")
    await call.on_client_json({"type": "hangup", "reason": "demo time limit"})


def _duration(seconds: int) -> str:
    if seconds < 120:
        return f"{seconds} second{'' if seconds == 1 else 's'}"
    return f"{round(seconds / 60, 1):g} minutes"


def _access_token(code: str) -> str:
    """What the access cookie holds: derived from the code, so the code itself is not kept in the browser."""
    return hashlib.sha256(f"receptionist-access:{code}".encode()).hexdigest()


def _has_access(conn: HTTPConnection, settings: Settings) -> bool:
    """True when no access code is configured, or this browser has already presented it."""
    if not settings.access_code:
        return True
    presented = conn.cookies.get(ACCESS_COOKIE, "")
    return hmac.compare_digest(presented.encode(), _access_token(settings.access_code).encode())


def _is_https(request: Request) -> bool:
    forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
    return request.url.scheme == "https" or forwarded == "https"


def _same_origin(ws: WebSocket) -> bool:
    """Only pages served by this server may open a call (it holds the API keys)."""
    origin = ws.headers.get("origin")
    if not origin:
        return True  # non-browser clients (tests, scripts) send no Origin
    # Behind a host's proxy the public name can arrive as X-Forwarded-Host.
    served_as = {ws.headers.get("host"), ws.headers.get("x-forwarded-host")} - {None}
    return urlparse(origin).netloc in served_as


app = create_app()
