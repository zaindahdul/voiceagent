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
import re
import time
from typing import Any
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, HTTPException, Request, Response, WebSocket
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import MutableHeaders
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import HTTPConnection

from . import testbench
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

# Limits on what a browser may send over the call socket. The page stays far inside
# them; they are there so a hand-written client cannot inflate cost or memory.
MAX_START_CHARS = 128_000  # the first message carries a WebRTC offer (a few thousand characters)
MAX_TEXT_CHARS = 16_000
MAX_AUDIO_FRAME_BYTES = 32_000  # the page sends 40 ms frames of 1,280 bytes
AUDIO_BYTES_PER_SECOND = 32_000  # 16 kHz, 16-bit, mono
CALLER_PHONE = re.compile(r"[0-9()+\-. ]{7,20}")
# After the hang-up at the call limit, how long the engine gets before the call is torn down.
HANGUP_GRACE_S = 8.0
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")  # values of HOST that mean "this machine only"
LOCAL_NAMES = ("localhost", "127.0.0.1")  # the names a browser uses to reach such a server

# Sent with every HTTP response. The page loads nothing from other sites and has no
# reason to be framed, so these only close doors that were never meant to be open.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "frame-ancestors 'none'; base-uri 'self'; object-src 'none'; form-action 'self'",
}


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    ehr = EHR(timezone=settings.practice_timezone)
    state = AppState(settings=settings, ehr=ehr, registry=ToolRegistry(ehr, latency_ms=settings.ehr_latency_ms, timeout_s=settings.lookup_timeout_s))

    app = FastAPI(title="AI receptionist", docs_url=None, redoc_url=None, openapi_url=None)
    if _local_only(settings):
        # A local server is only ever reached as localhost. Refusing any other Host header
        # stops a web page from reaching it under a name of its own (DNS rebinding) and
        # reading the API; _same_origin does the same for the call socket.
        app.add_middleware(_LocalHostOnly, allowed_hosts=list(LOCAL_NAMES))
    app.add_middleware(_SecurityHeaders)
    app.state.voice = state

    def require_access(request: Request) -> None:
        if not _has_access(request, settings):
            raise HTTPException(status_code=401, detail="Access code required.")

    guarded = [Depends(require_access)]

    @app.get("/")
    async def index(request: Request, code: str | None = None) -> Response:
        if settings.access_problem:
            # Hosted without a usable access code: say what to fix instead of serving the bench.
            return FileResponse(WEB_DIR / "setup.html", status_code=503, headers={"Cache-Control": "no-store"})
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
                {"id": engine, "label": ENGINES[engine], **status[engine]} for engine in settings.offered_engines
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
            "test": testbench.page_options(settings),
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

    @app.put("/api/test/recording/{call_id}", dependencies=guarded)
    async def test_recording(call_id: str, request: Request) -> dict:
        """The browser's recording of a test call, saved next to that call's timings."""
        target = testbench.recording_file(settings, call_id, request.headers.get("content-type", ""))
        if target is None:
            raise HTTPException(status_code=404, detail="No test run with that call id.")
        part, size = target.with_name(target.name + ".part"), 0
        try:
            with open(part, "wb") as out:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > testbench.MAX_RECORDING_BYTES:
                        raise HTTPException(status_code=413, detail="Recording too large.")
                    out.write(chunk)
            if not size:
                raise HTTPException(status_code=400, detail="Empty recording.")
            part.replace(target)
        finally:
            part.unlink(missing_ok=True)
        return {"saved": testbench.shown(target)}

    @app.websocket("/ws/call")
    async def call_socket(ws: WebSocket) -> None:
        if not _same_origin(ws, settings) or not _has_access(ws, settings):
            await ws.close(code=1008)
            return
        await ws.accept()
        channel = ClientChannel(ws)
        try:
            raw = await asyncio.wait_for(ws.receive_text(), timeout=15)
            start = json.loads(raw) if len(raw) <= MAX_START_CHARS else None
        except Exception:
            start = None
        if not isinstance(start, dict):
            await ws.close(code=1003)
            return
        engine = str(start.get("engine") or "")
        status = settings.engine_status().get(engine)
        if start.get("type") != "start" or status is None:
            await channel.send("error", message=f"Unknown engine {engine!r}.")
            await ws.close()
            return
        if engine not in settings.offered_engines:
            # In the repo, but not switched on for this server (see ENGINES in config.py).
            await channel.send("error", message=f"{ENGINES[engine]} is not offered here. Add {engine!r} to ENGINES in {settings.keys_location}.")
            await ws.close()
            return
        if not status["ready"]:
            await channel.send("error", message=f"{ENGINES[engine]} needs {' and '.join(status['missing'])} in {settings.keys_location}.")
            await ws.close()
            return
        if 0 < settings.max_concurrent_calls <= len(state.calls):
            await channel.send("error", message="The demo is busy with other calls right now. Try again in a minute.")
            await ws.close()
            return

        call = _make_call(state, channel, engine, _caller_phone(start.get("caller_phone")))
        test_run = testbench.attach(call, engine, start.get("test"), settings)  # None for an ordinary call
        state.calls[call.call_id] = call
        runner = asyncio.ensure_future(call.run(start))
        reader = asyncio.ensure_future(_pump_client(ws, call))
        tasks = [reader, runner]
        if settings.max_call_seconds > 0:
            # Returns only if the call is still up some seconds after its limit.
            tasks.append(asyncio.ensure_future(_enforce_time_limit(call, settings.max_call_seconds)))
        try:
            await asyncio.wait(set(tasks), return_when=asyncio.FIRST_COMPLETED)
            if not runner.done():
                # The browser went away, or the call outlived its limit: hang up and give
                # the engine a moment to finish cleanly before it is cancelled.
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
            if test_run is not None:
                test_run.finish()
            try:
                await asyncio.wait_for(ws.close(), timeout=5)  # a stalled browser must not hold the handler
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


class _Budget:
    """A token bucket: `rate` units a second, with room for a burst."""

    def __init__(self, rate: float, burst: float) -> None:
        self.rate, self.capacity, self.level, self.at = rate, burst, burst, time.monotonic()

    def take(self, amount: float = 1.0) -> bool:
        now = time.monotonic()
        self.level = min(self.capacity, self.level + (now - self.at) * self.rate)
        self.at = now
        if amount > self.level:
            return False
        self.level -= amount
        return True


def _caller_phone(value: Any) -> str | None:
    """The simulated caller ID. It is quoted in the model's instructions, so only a phone number may pass."""
    return value if isinstance(value, str) and CALLER_PHONE.fullmatch(value) else None


async def _pump_client(ws: WebSocket, call: CallSession) -> None:
    """Forward what the browser sends to the call until it disconnects.

    Anything outside what the page itself would send is dropped: oversized frames,
    audio arriving faster than a microphone produces it (it is billed by the second
    upstream), and floods of messages.
    """
    audio = _Budget(rate=AUDIO_BYTES_PER_SECOND * 1.5, burst=AUDIO_BYTES_PER_SECOND * 3)
    messages = _Budget(rate=100, burst=300)
    while True:
        message = await ws.receive()
        if message.get("type") == "websocket.disconnect":
            return
        data = message.get("bytes")
        if data is not None:
            if len(data) <= MAX_AUDIO_FRAME_BYTES and audio.take(len(data)):
                await call.on_client_audio(data)
            continue
        text = message.get("text")
        if text and len(text) <= MAX_TEXT_CHARS and messages.take():
            try:
                payload = json.loads(text)
            except ValueError:
                continue
            if isinstance(payload, dict):
                if payload.get("type") == "ehr":
                    await _ehr_action(call, payload.get("action"))
                elif payload.get("type") == "bench":
                    if call.bench is not None:  # sound timings from the page, on a test run
                        call.bench.from_page(payload)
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
    # Normally the call ends here and this task is cancelled. If the engine has not let
    # go by the end of the grace period, returning tells the socket handler to tear it down.
    await asyncio.sleep(HANGUP_GRACE_S)


def _duration(seconds: int) -> str:
    if seconds < 120:
        return f"{seconds} second{'' if seconds == 1 else 's'}"
    return f"{round(seconds / 60, 1):g} minutes"


def _access_token(code: str) -> str:
    """What the access cookie holds: derived from the code, so the code itself is not kept in the browser."""
    return hashlib.sha256(f"receptionist-access:{code}".encode()).hexdigest()


def _has_access(conn: HTTPConnection, settings: Settings) -> bool:
    """True when no access code is configured, or this browser has already presented it."""
    if settings.access_problem:
        return False
    if not settings.access_code:
        return True
    presented = conn.cookies.get(ACCESS_COOKIE, "")
    return hmac.compare_digest(presented.encode(), _access_token(settings.access_code).encode())


class _SecurityHeaders:
    """Adds SECURITY_HEADERS to every HTTP response, and keeps API answers out of any cache."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: dict) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS.items():
                    headers.setdefault(name, value)
                if scope["path"].startswith("/api/"):
                    headers.setdefault("Cache-Control", "no-store")
            await send(message)

        await self.app(scope, receive, send_with_headers)


def _is_https(request: Request) -> bool:
    forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
    return request.url.scheme == "https" or forwarded == "https"


def _local_only(settings: Settings) -> bool:
    """A server run on the developer's own machine, bound to it alone."""
    return not settings.hosted and settings.host in LOOPBACK_HOSTS


class _LocalHostOnly(TrustedHostMiddleware):
    """The Host check for plain HTTP requests (the call socket is checked in _same_origin)."""

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            await super().__call__(scope, receive, send)
        else:
            await self.app(scope, receive, send)


def _same_origin(ws: WebSocket, settings: Settings) -> bool:
    """Only pages served by this server may open a call (it holds the API keys)."""
    origin = ws.headers.get("origin")
    if not origin:
        return True  # non-browser clients (tests, scripts) send no Origin; browsers always do
    page = urlparse(origin)
    if _local_only(settings):
        # Matching Origin to Host is not enough here: a page that rebinds its own name to
        # 127.0.0.1 sends both as that name. The page must really be called localhost.
        return page.hostname in LOCAL_NAMES and page.netloc == ws.headers.get("host")
    # Behind a host's proxy the public name can arrive as X-Forwarded-Host.
    served_as = {ws.headers.get("host"), ws.headers.get("x-forwarded-host")} - {None}
    return page.netloc in served_as


app = create_app()
