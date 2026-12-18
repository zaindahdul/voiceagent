"""End-to-end check of the test page in a real (headless) browser, with no API keys.

Starts the server in mock mode, opens the page in Chromium with a fake microphone,
places a cascade call and checks that audio, captions, tools, timing and hang-up
all work, then places a second one as a test run and checks that it is timed,
recorded and saved. Run it after changing anything under web/:

    python evals/browser_check.py            # needs: pip install playwright && playwright install chromium
"""

from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = int(os.environ.get("CHECK_PORT", "8765"))
URL = f"http://127.0.0.1:{PORT}"
LOGS = ROOT / "logs" / "browser-check"  # its own folder, so these calls never appear among real test runs


def write_microphone(path: Path) -> None:
    """What the fake microphone hears, on a loop: 9 seconds of silence, then 1.3 seconds of a voice-like buzz.

    Chromium's own fake microphone beeps twice a second without a pause, which reads as a
    caller who never stops talking, so no turn ever ends. One burst every 12 seconds reads
    as a caller saying a line and then waiting for the answer.
    """
    rate, length, start, end = 48000, 12.0, 9.0, 10.3
    frames = bytearray()
    for i in range(int(rate * length)):
        t = i / rate
        value = 0.0
        if start <= t < end:
            swell = 0.6 + 0.4 * math.sin(2 * math.pi * 5 * t)
            value = 0.25 * swell * sum(math.sin(2 * math.pi * 150 * k * t) / k for k in range(1, 9))
        frames += struct.pack("<h", int(max(-1.0, min(1.0, value)) * 32000))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(bytes(frames))


def wait_for_server(timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(URL + "/api/config", timeout=1).read()
            return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError("server did not start")


def main() -> int:
    from playwright.sync_api import sync_playwright

    microphone = LOGS / "microphone.wav"
    write_microphone(microphone)

    env = {**os.environ, "MOCK": "1", "ENGINES": "cascade", "PORT": str(PORT), "NUDGE_FIRST_S": "60", "LOG_DIR": str(LOGS / "calls")}
    server = subprocess.Popen([sys.executable, "-m", "receptionist"], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    problems: list[str] = []
    try:
        wait_for_server()
        with sync_playwright() as p:
            browser = p.chromium.launch(
                args=[
                    "--use-fake-ui-for-media-stream",
                    "--use-fake-device-for-media-stream",
                    f"--use-file-for-fake-audio-capture={microphone}",
                    "--autoplay-policy=no-user-gesture-required",
                ]
            )
            page = browser.new_page()
            page.on("console", lambda m: problems.append(f"console {m.type}: {m.text}") if m.type in ("error", "warning") else None)
            page.on("pageerror", lambda e: problems.append(f"page error: {e}"))
            page.goto(URL)
            page.wait_for_selector(".engine[data-engine='cascade'][aria-disabled='false']")
            page.click(".engine[data-engine='cascade']")
            page.click("#call")
            page.wait_for_function("document.querySelector('#status').dataset.state === 'live'", timeout=15000)
            print("call connected")

            page.wait_for_function("[...document.querySelectorAll('.bubble.agent .text')].some(n => n.textContent.includes('Thanks for calling'))", timeout=10000)
            print("greeting captioned")
            # The greeting must actually play, from its start to its end. (The engine gives up
            # waiting for the page after about 8 seconds, so a plain wait for "listening" would pass
            # even if the audio had been dropped.)
            page.wait_for_function("document.querySelector('#floor').dataset.state === 'speaking'", timeout=3000)
            page.wait_for_function("document.querySelector('#floor').dataset.state === 'listening'", timeout=7000)
            print("greeting played; floor is the caller's")

            page.fill("#say-input", "Hi, I'd like to book a cleaning.")
            page.press("#say-input", "Enter")
            page.wait_for_selector(".tool .tool-head", timeout=10000)
            print("tool call shown:", page.inner_text(".tool .tool-head").replace("\n", " "))
            page.wait_for_function("[...document.querySelectorAll('.bubble.user .text')].some(n => n.textContent.includes('book a cleaning'))")
            page.wait_for_function("[...document.querySelectorAll('.bubble.agent .text')].some(n => n.textContent.includes('found that'))", timeout=10000)
            print("reply after tool captioned")

            # The fake microphone makes a sound every 12 seconds, which the page treats as caller
            # speech; in mock mode each burst stands in for the next scripted caller line.
            page.wait_for_function("window.bench.latencies.length >= 1", timeout=30000)
            print("response time measured (ms):", [round(x["ms"]) for x in page.evaluate("window.bench.latencies")])
            print("bars drawn:", page.locator("#latency-bars .bar").count(), "| hero:", page.inner_text("#latency-last"))

            page.fill("#say-input", "No, that's everything. Thanks, bye.")
            page.press("#say-input", "Enter")
            page.wait_for_function("document.querySelector('#status').dataset.state === 'idle'", timeout=20000)
            print("agent hung up after goodbye")

            # The same page with a scenario picked: the call is timed, recorded and saved.
            page.select_option("#test-scenario", "booking-fast")
            page.click("#call")
            page.wait_for_function("document.querySelector('#status').dataset.state === 'live'", timeout=15000)
            page.wait_for_function("window.testRun && window.testRun.last && window.testRun.last.turns.some(t => t.response_ms != null)", timeout=40000)
            print("test run: turns timed (ms):", page.evaluate("window.testRun.last.turns.map(t => t.response_ms)"))
            if page.evaluate("document.querySelector('#status').dataset.state") == "live":
                page.click("#call")
            page.wait_for_function("window.testRun.status.startsWith('Saved in')", timeout=20000)
            folder = sorted((LOGS / "tests").glob("*_cascade_delay-0s_booking-fast"))[-1]
            saved = sorted(item.name for item in folder.iterdir())
            print("test run saved:", folder.name, saved)
            if not {"recording.wav", "session.json", "call-log.jsonl"} <= set(saved):
                problems.append("the test run's folder is incomplete: " + ", ".join(saved))
            # The log is folded away on the page, so read its text rather than what is visible.
            print("event log:", " | ".join(page.locator('#log div').all_text_contents()[:6]))
            browser.close()
    except Exception as err:  # report, then show what the page complained about
        problems.append(f"check failed: {type(err).__name__}: {err}")
    finally:
        server.terminate()
        try:
            output = server.communicate(timeout=5)[0].decode(errors="replace")
        except Exception:
            server.kill()
            output = ""
    if problems:
        print("\nPROBLEMS:")
        for line in problems:
            print("  -", line)
        if output.strip():
            print("\nserver output:\n" + output[-2000:])
        return 1
    print("\nbrowser check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
