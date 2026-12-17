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
