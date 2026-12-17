"""The HTTP and WebSocket surface, with simulated providers."""

from __future__ import annotations

import json
import struct

import pytest
from fastapi.testclient import TestClient

from receptionist.server import create_app


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def test_config_reports_what_can_run(client, settings):
    body = client.get("/api/config").json()
    assert [e["id"] for e in body["engines"]] == ["live", "live-claude", "cascade"]
    ready = {e["id"]: e["ready"] for e in body["engines"]}
    assert ready == {"live": False, "live-claude": False, "cascade": True} and body["mock"] is True
    assert len(body["ehr"]["patients"]) == 8 and body["ehr"]["appointments"]
    settings.mock = False
    missing = {e["id"]: e["missing"] for e in client.get("/api/config").json()["engines"]}
    assert "OPENAI_API_KEY" in missing["live"] and "ELEVENLABS_API_KEY" in missing["cascade"]


def test_schedule_can_be_reset_and_a_collision_armed(client):
    assert client.post("/api/ehr/conflict").json() == {"armed": True}
    assert client.app.state.voice.ehr.fail_next_booking is True
    client.post("/api/ehr/reset")
    assert client.app.state.voice.ehr.fail_next_booking is False


def test_a_cascade_call_over_the_socket(client):
    with client.websocket_connect("/ws/call") as ws:
        ws.send_text(json.dumps({"type": "start", "engine": "cascade", "caller_phone": "(415) 555-0134"}))
        seen, audio = [], 0
        while True:
            message = ws.receive()
            if message.get("bytes") is not None:
                (response_id,) = struct.unpack("<I", message["bytes"][:4])
                audio += len(message["bytes"]) - 4
                continue
            event = json.loads(message["text"])
            seen.append(event["type"])
            if event["type"] == "audio_end":
                break
        assert seen[0] == "ready" and "ehr" in seen and "audio_begin" in seen and "caption" in seen
        assert audio > 24000, "the greeting was synthesized and streamed"
        ws.send_text(json.dumps({"type": "hangup"}))
        while json.loads(ws.receive_text())["type"] != "ended":
            pass


def test_unknown_engine_and_missing_keys_are_explained(client, settings):
    with client.websocket_connect("/ws/call") as ws:
        ws.send_text(json.dumps({"type": "start", "engine": "nope"}))
        assert "Unknown engine" in json.loads(ws.receive_text())["message"]
    settings.mock = False
    with client.websocket_connect("/ws/call") as ws:
        ws.send_text(json.dumps({"type": "start", "engine": "cascade"}))
        message = json.loads(ws.receive_text())["message"]
        assert "ANTHROPIC_API_KEY" in message and "ELEVENLABS_API_KEY" in message


def test_other_websites_cannot_open_a_call(client):
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/call", headers={"origin": "https://evil.example"}):
            pass
    # Behind a host's proxy the page's own name arrives as X-Forwarded-Host.
    proxied = {"origin": "https://demo.example", "x-forwarded-host": "demo.example"}
    with client.websocket_connect("/ws/call", headers=proxied) as ws:
        ws.send_text(json.dumps({"type": "start", "engine": "nope"}))
        assert "Unknown engine" in json.loads(ws.receive_text())["message"]


def _next_event(ws, kind: str) -> dict:
    """The next JSON message of one type, skipping audio and everything else."""
    while True:
        message = ws.receive()
        if message.get("text"):
            event = json.loads(message["text"])
            if event["type"] == kind:
                return event


def test_an_access_code_closes_the_page_the_api_and_the_call_socket(client, settings):
    from starlette.websockets import WebSocketDisconnect

    settings.access_code = "open-sesame"
    locked = client.get("/")
    assert locked.status_code == 401 and 'name="code"' in locked.text and 'id="transcript"' not in locked.text
    assert client.get("/api/config").status_code == 401
    assert client.post("/api/ehr/reset").status_code == 401
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/call"):
            pass
    assert client.get("/?code=wrong").status_code == 401
    assert client.get("/api/config").status_code == 401

    # A link ending in ?code=... is accepted once, remembered, and taken out of the address.
    accepted = client.get("/?code=open-sesame", follow_redirects=False)
    assert accepted.status_code == 303 and accepted.headers["location"] == "/"
    assert "open-sesame" not in accepted.headers["set-cookie"] and "HttpOnly" in accepted.headers["set-cookie"]
    page = client.get("/")
    assert page.status_code == 200 and 'id="transcript"' in page.text
    assert client.get("/api/config").status_code == 200
    with client.websocket_connect("/ws/call") as ws:
        ws.send_text(json.dumps({"type": "start", "engine": "nope"}))
        assert "Unknown engine" in json.loads(ws.receive_text())["message"]


def test_a_call_that_reaches_the_time_limit_ends_with_an_explanation(client, settings):
    assert client.get("/api/config").json()["call_limit"] is None
    settings.max_call_seconds = 270
    assert client.get("/api/config").json()["call_limit"] == "4.5 minutes"

    settings.max_call_seconds = 1
    settings.nudge_first_s = 30  # so the silence policy is not what ends this call
    with client.websocket_connect("/ws/call") as ws:
        ws.send_text(json.dumps({"type": "start", "engine": "cascade"}))
        assert "ends each call after 1 second." in _next_event(ws, "notice")["message"]
        assert _next_event(ws, "ended")["reason"] == "demo time limit"


async def test_a_long_call_is_warned_thirty_seconds_before_the_limit(monkeypatch):
    from receptionist import server

    waits: list[float] = []
    sent: list[tuple] = []

    async def no_wait(seconds: float) -> None:
        waits.append(seconds)

    class Call:
        async def emit(self, type: str, **fields) -> None:
            sent.append((type, fields["message"]))

        async def on_client_json(self, msg: dict) -> None:
            sent.append(("from_client", msg))

    monkeypatch.setattr(server.asyncio, "sleep", no_wait)
    await server._enforce_time_limit(Call(), 270)
    assert waits == [240, 30]
    assert sent[0][0] == "notice" and sent[0][1].startswith("30 seconds left") and "4.5 minutes" in sent[0][1]
    assert sent[1][0] == "notice" and "Start another call" in sent[1][1]
    assert sent[2] == ("from_client", {"type": "hangup", "reason": "demo time limit"})


def test_schedule_buttons_reach_the_call_over_its_own_socket(client):
    import time

    ehr = client.app.state.voice.ehr
    with client.websocket_connect("/ws/call") as ws:
        ws.send_text(json.dumps({"type": "start", "engine": "cascade"}))
        _next_event(ws, "ehr")  # the schedule as the call starts
        ws.send_text(json.dumps({"type": "ehr", "action": "conflict"}))
        deadline = time.monotonic() + 2
        while not ehr.fail_next_booking and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ehr.fail_next_booking is True
        ws.send_text(json.dumps({"type": "ehr", "action": "reset"}))
        assert _next_event(ws, "ehr")["appointments"]
        assert ehr.fail_next_booking is False
        ws.send_text(json.dumps({"type": "hangup"}))
        _next_event(ws, "ended")


def test_hosted_mode_keeps_logs_in_the_temp_directory_and_caps_calls(monkeypatch):
    import tempfile
    from pathlib import Path

    from receptionist.config import ROOT, Settings

    for name in ("HOSTED", "LOG_DIR", "MAX_CALL_SECONDS"):
        monkeypatch.delenv(name, raising=False)
    local = Settings()
    assert not local.hosted and local.max_call_seconds == 0 and local.log_dir == ROOT / "logs" / "calls"
    monkeypatch.setenv("HOSTED", "1")
    hosted = Settings()
    assert hosted.hosted and hosted.max_call_seconds == 270
    assert hosted.log_dir.parent == Path(tempfile.gettempdir()) and "host" in hosted.keys_location
