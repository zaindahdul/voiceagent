"""End-to-end check of the test page in a real (headless) browser, with no API keys.

Starts the server in mock mode, opens the page in Chromium with a fake microphone,
places a cascade call and checks that audio, captions, tools, timing and hang-up
all work. Run it after changing anything under web/:

    python evals/browser_check.py            # needs: pip install playwright && playwright install chromium
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = int(os.environ.get("CHECK_PORT", "8765"))
URL = f"http://127.0.0.1:{PORT}"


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

    env = {**os.environ, "MOCK": "1", "PORT": str(PORT), "NUDGE_FIRST_S": "60", "LOG_DIR": str(ROOT / "logs" / "browser-check")}
    server = subprocess.Popen([sys.executable, "-m", "receptionist"], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    problems: list[str] = []
    try:
        wait_for_server()
        with sync_playwright() as p:
            browser = p.chromium.launch(
                args=[
                    "--use-fake-ui-for-media-stream",
                    "--use-fake-device-for-media-stream",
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
            # The greeting must actually play to the end (the player reports it drained).
            page.wait_for_function("document.querySelector('#floor').dataset.state === 'listening'", timeout=15000)
            print("greeting played; floor is the caller's")

            page.fill("#say-input", "Hi, I'd like to book a cleaning.")
            page.press("#say-input", "Enter")
            page.wait_for_selector(".tool .tool-head", timeout=10000)
            print("tool call shown:", page.inner_text(".tool .tool-head").replace("\n", " "))
            page.wait_for_function("[...document.querySelectorAll('.bubble.user .text')].some(n => n.textContent.includes('book a cleaning'))")
            page.wait_for_function("[...document.querySelectorAll('.bubble.agent .text')].some(n => n.textContent.includes('found that'))", timeout=10000)
            print("reply after tool captioned")

            # The fake microphone beeps periodically, which the page treats as caller speech;
            # in mock mode each burst stands in for the next scripted caller line.
            page.wait_for_function("window.bench.latencies.length >= 1", timeout=30000)
            print("response time measured (ms):", [round(x["ms"]) for x in page.evaluate("window.bench.latencies")])
            print("bars drawn:", page.locator("#latency-bars .bar").count(), "| hero:", page.inner_text("#latency-last"))

            page.fill("#say-input", "No, that's everything. Thanks, bye.")
            page.press("#say-input", "Enter")
            page.wait_for_function("document.querySelector('#status').dataset.state === 'idle'", timeout=20000)
            print("agent hung up after goodbye")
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
