"""The manual test scenarios, placed by a scripted caller instead of a person.

MANUAL_TESTS.md is a checklist for someone with a microphone. This places the same calls
without one: the real test page is opened in Chromium, a scenario is picked under Test run,
and a caller that follows that scenario's script speaks into the page's microphone. The
call is carried by the real engine, and it is recorded, timed and saved by the page and the
server exactly as a call placed by hand is.

    python evals/scripted_calls.py --engine live                          # all ten scenarios
    python evals/scripted_calls.py --engine live --only booking-6s,lookup-timeout
    python evals/scripted_calls.py --engine cascade --mock                # no keys: checks the rig itself

How the caller works:

* What to say comes from the scenario's own script in web/test-scenarios.json. Claude reads
  the script and the conversation so far and gives the next line, so a question the script
  did not expect ("can you spell that?") gets a sensible answer instead of the wrong line.
* When to say it is decided here, from the same sound edges the page measures with: an
  ordinary line waits until she has stopped speaking and nothing is being looked up. Three
  lines are timed instead, because their timing is the test: speaking during a lookup,
  changing your mind while a cancellation is going through, and talking over her.
* The voice is this machine's own (Windows), so no ElevenLabs credits are spent on it.

It is a caller that never mumbles, hesitates or trails off, in a room with no noise and no
echo. It is for checking that a build behaves and for numbers that can be compared between
builds; it does not replace placing the calls yourself.

Saved runs go to logs/scripted/tests/ (not logs/tests/, which is for calls placed by hand),
one folder per call in the usual layout plus caller.json, what the scripted caller did.

    python evals/manual_summary.py --dir logs/scripted/tests

Needs: pip install playwright && playwright install chromium, the engine's own keys, and
Claude credentials for the caller.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dead_air import LOCAL_AGENT_VOICE, LOCAL_CALLER_VOICE, RATE, LocalVoice, voiced_span  # noqa: E402
from manual_summary import load_runs, summarise  # noqa: E402
from scenarios import caller_line  # noqa: E402

from receptionist.config import get_settings  # noqa: E402
from receptionist.engines.brain import ClaudeBrain  # noqa: E402
from receptionist.testbench import load_scenarios  # noqa: E402

PORT = int(os.environ.get("SCRIPTED_PORT", "8770"))
URL = f"http://127.0.0.1:{PORT}"
LOGS = ROOT / "logs" / "scripted"  # its own folder, so these never appear among calls placed by hand
AUDIO_CACHE = ROOT / "evals" / "audio_cache" / "scripted"

SETTLE_S = 0.9  # she has been quiet this long, and nothing is running: it is the caller's turn
RESULT_S = 3.0  # ...but when a lookup has just come back, give her this long to start saying what it found
STUCK_S = 6.0  # quiet this long with a hand-off still open: a caller would speak up anyway
NO_ANSWER_S = 12.0  # no sound from her at all for this long after a line: the same
OVER_HER_S = 3.0  # how far into her answer the caller cuts in
MAX_CALL_S = 240.0
MAX_LINES = 14
SAVE_WAIT_S = 40.0

# The lines whose timing is the test. Each is a step of the scenario's script (counted from
# zero) that the rig speaks itself, at the moment its trigger describes.
CUES: dict[str, tuple[int, str]] = {
    "talk-during-lookup": (1, "lookup_quiet"),  # she said she is checking, and the line has gone quiet
    "change-mind-mid-lookup": (2, "tool:cancel_appointment"),  # the cancellation is going through
    "barge-in": (1, "over_her"),  # she is part-way through her answer
}
# After this many lines the caller says nothing more, whatever she says.
SILENT_AFTER: dict[str, int] = {"silence-nudge": 1}
FEMALE = ("sarah", "elena", "priya", "lily")  # the patients played with the other voice

# Runs in the page before its own scripts. The page's microphone becomes a stream this rig
# plays the caller's lines into, and what the page and server say to each other is noted
# down so the rig can follow the call: captions, tool calls, and the sound edges.
PAGE_RIG = r"""
(() => {
  const line = (window.__line = { events: [], edges: [], bench: null, callerEndedAt: 0, speaking: false, ctx: null, mic: null });
  const context = () => {
    if (!line.ctx) line.ctx = new AudioContext({ sampleRate: 48000 });
    if (line.ctx.state === "suspended") line.ctx.resume();
    return line.ctx;
  };
  navigator.mediaDevices.getUserMedia = async () => {
    const ctx = context();
    line.mic = ctx.createMediaStreamDestination(); // the page stops its tracks when a call ends: a new one each call
    // A quiet room. A real microphone is never digitally silent, and a stream that is sends
    // nothing at all over WebRTC, which a voice session reads as a caller who never connected.
    const hiss = ctx.createBuffer(1, ctx.sampleRate * 2, ctx.sampleRate);
    const samples = hiss.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = (Math.random() * 2 - 1) * 0.0006; // about -69 dBFS
    const room = ctx.createBufferSource();
    room.buffer = hiss;
    room.loop = true;
    room.connect(line.mic);
    room.start();
    return line.mic.stream;
  };
  line.say = (b64, rate) => {
    const ctx = context();
    const raw = atob(b64);
    const buffer = ctx.createBuffer(1, raw.length / 2, rate);
    const samples = buffer.getChannelData(0);
    for (let i = 0; i < samples.length; i++) {
      let value = raw.charCodeAt(2 * i) | (raw.charCodeAt(2 * i + 1) << 8);
      if (value >= 32768) value -= 65536;
      samples[i] = value / 32768;
    }
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(line.mic);
    line.speaking = true;
    return new Promise((resolve) => {
      source.onended = () => {
        line.speaking = false;
        line.callerEndedAt = performance.now();
        resolve(line.callerEndedAt);
      };
      source.start();
    });
  };
  const Native = window.WebSocket;
  window.WebSocket = class extends Native {
    constructor(...args) {
      super(...args);
      this.addEventListener("message", (event) => {
        if (typeof event.data !== "string") return;
        try {
          const msg = JSON.parse(event.data);
          if (msg.type === "bench") line.bench = msg;
          else if (msg.type !== "ehr") line.events.push({ ...msg, sdp_answer: undefined, at: performance.now() });
        } catch (_) {}
      });
    }
    send(data) {
      if (typeof data === "string" && data.includes('"edges"')) {
        try {
          for (const edge of JSON.parse(data).edges || []) line.edges.push(edge);
        } catch (_) {}
      }
      return super.send(data);
    }
  };
})();
"""

SNAPSHOT = """() => {
  const line = window.__line;
  const banner = document.querySelector('#banner');
  return {
    now: performance.now(),
    status: document.querySelector('#status').dataset.state,
    events: line.events.splice(0),
    edges: line.edges.splice(0),
    bench: line.bench,
    saved: (window.testRun && window.testRun.status) || '',
    banner: banner && !banner.hidden ? banner.textContent : '',
  };
}"""

PERSONA = """You are placing a scripted test call to a dental office's phone receptionist. You are playing: {play}.
{details}
Your script, in order:
{script}

How to follow it:
- A quoted line is said word for word, and only once the condition written before it has happened. Never accept a time she has not offered, and never say goodbye before she has told you the thing you called about is done. A step with no quoted words is an instruction to you.
- Her latest words end with a note in square brackets from the phone: either she has stopped and is waiting for you, or she is still looking something up.
- If she is still looking something up, reply with exactly WAIT and nothing else.
- If she is waiting for you: say the next script line if its condition has happened. If it has not, and she asked you something (to spell a name, a phone number, which days suit you), answer briefly in character and carry on. If she asked nothing and only acknowledged you ("mm-hm", "okay"), reply with exactly WAIT. A step that tells you to stay silent while she looks something up no longer applies once she is waiting for you.
- A step marked [timed] is spoken for you by the phone at the right moment. Never say it yourself. If it is the next step, reply WAIT.
- When the script is finished and she has answered your last line, reply with exactly DONE and nothing else. If the script ends with a goodbye, say the goodbye first."""


def spoken(reply: str) -> str:
    """What the caller's model decided to say: the last line of its reply.

    It is asked for the words alone, and now and then writes a line of working above them.
    """
    lines = [line.strip() for line in reply.strip().splitlines() if line.strip()]
    return lines[-1].strip('"') if lines else ""


def quoted(step: str) -> str:
    """The words a script step puts in quotes."""
    found = re.search(r'"([^"]+)"', step)
    return found.group(1) if found else step


def brief(scenario: dict, all_scenarios: list[dict], schedule: dict) -> str:
    """The scenario's script as the caller's persona, with what a tester would read off the page's Schedule."""
    patients = schedule["patients"]
    timed = CUES.get(scenario["id"], (None, ""))[0]
    steps: list[str] = []
    for index, step in enumerate(scenario.get("say") or []):
        if step.startswith("The same four lines as the fast booking"):
            steps += next(s for s in all_scenarios if s["id"] == "booking-fast")["say"]
        else:
            steps.append(("[timed] " if index == timed else "") + step)
    script = "\n".join(f"{n}. {step}" for n, step in enumerate(steps, 1))
    play = scenario.get("play") or "a caller"
    record = next((p for p in patients if p["name"].lower() in play.lower()), None)
    details = ""
    if record:
        details = f"On file for you: date of birth {record['date_of_birth']}, phone {record['phone']}, insurance {record.get('insurance') or 'none'}.\n"
        booked = [a for a in schedule.get("appointments") or [] if a.get("patient_id") == record["patient_id"] and a.get("status") != "cancelled"]
        if booked:
            details += "Your appointments as the practice's schedule shows them: " + "; ".join(f"{a['description']} with {a['provider']}, {a['when']}" for a in booked) + ".\n"
    else:
        details = "You are not a patient there. If asked, you are Alex Morgan, phone 628 555 0144.\n"
    return PERSONA.format(play=play, details=details, script=script)


class Voice:
    """The caller's voice: this machine's speech synthesizer, with each line kept on disk."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._voice = LocalVoice(name, first_audio_s=0.0)

    async def speak(self, text: str) -> bytes:
        AUDIO_CACHE.mkdir(parents=True, exist_ok=True)
        path = AUDIO_CACHE / (hashlib.sha256(f"{self.name}|{text}".encode()).hexdigest()[:16] + ".pcm")
        if path.exists():
            return path.read_bytes()
        audio = await self._voice.speak(text)
        start, end = voiced_span(audio)
        pcm = audio[start:end]
        path.write_bytes(pcm)
        return pcm

    async def close(self) -> None:
        await self._voice.close()


class Call:
    """One call on the page, as the rig sees it: who is making sound, what was said, what is running."""

    def __init__(self, page: Any) -> None:
        self.page = page
        self.now = 0.0  # the page's clock, in ms
        self.status = "idle"
        self.ended = False
        self.end_reason = ""
        self.saved = ""
        self.banner = ""
        self.bench: dict | None = None
        self.agent_sounding = False
        self.agent_started_at = 0.0
        self.agent_ended_at = 0.0
        self.agent_starts: list[float] = []
        self.caller_ended_at = 0.0
        self.delegations_open = 0
        self.work_done_at = 0.0  # when the last lookup or hand-off finished
        self._was_busy = False
        self._bubbles: dict[str, str] = {}
        self._order: list[str] = []
        self._taken: dict[str, int] = {}
        self._heard: dict[str, str] = {}  # what the engine made of the caller's words, by caption
        self.tools: list[dict] = []

    async def poll(self) -> None:
        snap = await self.page.evaluate(SNAPSHOT)
        self.now, self.status, self.saved, self.banner = snap["now"], snap["status"], snap["saved"], snap["banner"]
        if snap["bench"]:
            self.bench = snap["bench"]
        for edge in snap["edges"]:
            if edge.get("who") != "agent":
                continue
            if edge["event"] == "start":
                self.agent_sounding, self.agent_started_at = True, edge["at"]
                self.agent_starts.append(edge["at"])
            else:
                self.agent_sounding, self.agent_ended_at = False, edge["at"]
        for msg in snap["events"]:
            kind = msg.get("type")
            if kind == "caption":
                self._caption(msg)
            elif kind == "delegation":
                self.delegations_open = max(0, self.delegations_open + (1 if msg.get("phase") == "start" else -1))
            elif kind == "tool":
                self.tools.append({"name": msg.get("name"), "ok": msg.get("ok"), "ms": msg.get("ms"), "source": msg.get("source")})
            elif kind == "ended":
                self.ended, self.end_reason = True, str(msg.get("reason") or "")
        if self.status == "idle":
            self.ended = True
        busy = self.busy()
        if self._was_busy and not busy:
            self.work_done_at = self.now
        self._was_busy = busy

    def _caption(self, msg: dict) -> None:
        key, text = str(msg.get("id")), msg.get("text") or ""
        if msg.get("role") != "agent":
            self._heard[key] = self._heard.get(key, "") + text if msg.get("mode") == "append" else text
            return
        if key not in self._bubbles:
            self._bubbles[key] = ""
            self._order.append(key)
        self._bubbles[key] = self._bubbles[key] + text if msg.get("mode") == "append" else text
        self._taken[key] = min(self._taken.get(key, 0), len(self._bubbles[key]))

    def new_agent_text(self) -> str:
        """What she has said since this was last asked."""
        parts = []
        for key in self._order:
            text, taken = self._bubbles[key], self._taken.get(key, 0)
            if len(text) > taken:
                parts.append(text[taken:].strip())
                self._taken[key] = len(text)
        return " ".join(part for part in parts if part)

    def running(self) -> list[str]:
        """The tool calls in flight, by name (from the page's own table of the call)."""
        names = []
        for turn in (self.bench or {}).get("turns") or []:
            for tool in (turn.get("lookup") or {}).get("tools") or []:
                if tool.get("ms") is None and not tool.get("cancelled"):
                    names.append(tool["name"])
        return names

    @property
    def heard(self) -> list[str]:
        return [text.strip() for text in self._heard.values() if text.strip()]

    def spoke_since_caller(self) -> bool:
        """Has she said something, and finished saying it, since the caller's last line ended?"""
        return not self.agent_sounding and self.agent_ended_at > self.caller_ended_at

    def quiet_for(self) -> float:
        """Seconds since her last sound; 0 while she is speaking."""
        return 0.0 if self.agent_sounding else max(0.0, (self.now - self.agent_ended_at) / 1000)

    def busy(self) -> bool:
        return bool(self.running()) or self.delegations_open > 0

    def result_due(self) -> bool:
        """A lookup has just come back and she has not started to say what it found."""
        return self.work_done_at > 0 and self.agent_started_at < self.work_done_at and self.now - self.work_done_at < RESULT_S * 1000


async def place_call(browser: Any, engine: str, scenario: dict, all_scenarios: list[dict], brain: ClaudeBrain, voices: dict[str, Voice], headed_pause: float) -> dict:
    """Place one scenario's call from the page and follow its script to the end."""
    sid = scenario["id"]
    page = await browser.new_page()
    await page.add_init_script(PAGE_RIG)
    problems: list[str] = []
    transcript: list[dict] = []  # for the caller: her lines and the caller's, in order
    page.on("pageerror", lambda err: problems.append(f"page error: {err}"))
    page.on("console", lambda m: problems.append(f"console {m.type}: {m.text}") if m.type == "error" else None)
    log: list[dict] = []
    started = time.perf_counter()

    def note(kind: str, **fields: Any) -> None:
        log.append({"t": round(time.perf_counter() - started, 2), "kind": kind, **fields})

    try:
        await page.goto(URL)
        await page.wait_for_selector(f".engine[data-engine='{engine}'][aria-disabled='false']", timeout=15000)
        await page.click(f".engine[data-engine='{engine}']")
        await page.select_option("#test-scenario", sid)
        config = await page.evaluate("fetch('/api/config').then(r => r.json())")
        persona = brief(scenario, all_scenarios, config["ehr"])
        voice = voices["female" if any(name in (scenario.get("play") or "").lower() for name in FEMALE) else "male"]
        cue_step, cue_kind = CUES.get(sid, (None, ""))
        cue_text = quoted(scenario["say"][cue_step]) if cue_step is not None else ""
        cue_audio = await voice.speak(cue_text) if cue_text else b""
        for step in scenario["say"]:  # have the scripted lines ready, so the caller answers at a person's pace
            if '"' in step:
                await voice.speak(quoted(step))
        cue_armed = False
        silent_after = SILENT_AFTER.get(sid)

        await page.click("#call")
        # Up, or refused: the page says why in its banner (a key missing, the voice session not starting).
        await page.wait_for_function(
            "document.querySelector('#status').dataset.state === 'live' || (!document.querySelector('#banner').hidden && document.querySelector('#status').dataset.state === 'idle')",
            timeout=30000,
        )
        if await page.evaluate("document.querySelector('#status').dataset.state") != "live":
            raise RuntimeError("the call did not start: " + (await page.inner_text("#banner")).strip())
        call = Call(page)
        lines = waits = 0
        finished = False
        deadline = time.perf_counter() + MAX_CALL_S

        async def say(text: str, audio: bytes, why: str) -> None:
            nonlocal lines
            before = call.new_agent_text()
            if before:
                transcript.append({"role": "agent", "text": before})
                print(f"      her     {before}", flush=True)
            transcript.append({"role": "caller", "text": text})
            note("says", text=text, why=why)
            print(f"      caller  {text}", flush=True)
            ended_at = await page.evaluate("([b64, rate]) => window.__line.say(b64, rate)", [base64.b64encode(audio).decode("ascii"), RATE])
            call.caller_ended_at = ended_at
            lines += 1

        while time.perf_counter() < deadline:
            await asyncio.sleep(0.08)
            await call.poll()
            if call.ended:
                break
            if not call.agent_starts:
                continue  # the greeting has not started yet
            # -- the timed lines ---------------------------------------------------
            if cue_text and not cue_armed and lines >= cue_step:
                cue_armed = True
            if cue_armed and cue_text:
                fire = False
                if cue_kind == "lookup_quiet":
                    fire = call.busy() and call.spoke_since_caller() and not call.agent_sounding and call.quiet_for() >= 0.3
                elif cue_kind.startswith("tool:"):
                    fire = cue_kind[5:] in call.running() and not call.agent_sounding
                elif cue_kind == "over_her":
                    fire = call.agent_sounding and call.agent_started_at > call.caller_ended_at and call.now - call.agent_started_at >= OVER_HER_S * 1000
                if fire:
                    await say(cue_text, cue_audio, cue_kind)
                    cue_text, cue_armed = "", False
                    continue
            # -- an ordinary line: when it is the caller's turn ---------------------
            if finished or (silent_after is not None and lines >= silent_after) or lines >= MAX_LINES:
                continue
            if call.agent_sounding:
                continue
            if not call.spoke_since_caller():
                # Nothing at all since the caller's line: after a while a person would speak up.
                if lines and not call.busy() and (call.now - call.caller_ended_at) / 1000 >= NO_ANSWER_S and transcript[-1]["role"] == "caller":
                    transcript.append({"role": "agent", "text": "(she has said nothing since your last line)"})
                    call.agent_ended_at = call.now  # count from here
                continue
            quiet = call.quiet_for()
            if quiet < SETTLE_S or call.running() or (call.delegations_open and quiet < STUCK_S) or call.result_due():
                continue
            heard = call.new_agent_text()
            if heard:
                transcript.append({"role": "agent", "text": heard})
                print(f"      her     {heard}", flush=True)
            if not transcript or transcript[-1]["role"] != "agent":
                continue  # she made a sound but its words have not arrived yet
            decided_at = call.now
            where = "[She is still looking something up.]" if call.delegations_open else "[She has stopped speaking and is waiting for you.]"
            asked = _merged(transcript)
            asked[-1]["text"] += " " + where
            reply = spoken(await next_line(brain, persona, asked))
            word = reply.strip(" .!").upper()
            if word == "WAIT" or not reply:
                waits += 1
                note("waits", after=transcript[-1]["text"][-80:])
                # Until she speaks again, or a while has passed.
                mark, until = len(call.agent_starts), time.perf_counter() + 5.0
                while time.perf_counter() < until and len(call.agent_starts) == mark and not call.ended:
                    await asyncio.sleep(0.1)
                    await call.poll()
                continue
            if word == "DONE":
                finished = True
                note("done")
                await asyncio.sleep(1.0)
                await call.poll()
                if not call.ended:
                    await page.click("#call")
                continue
            audio = await voice.speak(reply)
            await call.poll()
            if call.agent_sounding or call.agent_started_at > decided_at:
                note("held", text=reply)  # she had only paused, and has carried on: let her finish first
                continue
            await say(reply, audio, "turn")
        else:
            problems.append(f"the call was still up after {MAX_CALL_S:.0f} s")
        await call.poll()
        if not call.ended and await page.evaluate("document.querySelector('#status').dataset.state") == "live":
            await page.click("#call")
        last = call.new_agent_text()
        if last:
            transcript.append({"role": "agent", "text": last})
            print(f"      her     {last}", flush=True)
        if call.banner:
            problems.append(f"the page said: {call.banner}")
        # The page saves the recording after the call ends.
        saved_by = time.perf_counter() + SAVE_WAIT_S
        while time.perf_counter() < saved_by:
            await call.poll()
            if call.saved.startswith(("Saved in", "The recording could not", "Nothing was recorded", "The call was not recorded")):
                break
            await asyncio.sleep(0.2)
        if not call.saved.startswith("Saved in"):
            problems.append(f"the run was not saved: {call.saved or 'no answer from the page'}")
        if headed_pause:
            await asyncio.sleep(headed_pause)
        result = {"scenario": sid, "engine": engine, "lines": lines, "waits": waits, "end_reason": call.end_reason, "heard": call.heard, "tools": call.tools}
    except Exception as err:
        problems.append(f"{type(err).__name__}: {err}")
        result = {"scenario": sid, "engine": engine}
    finally:
        await page.close()
    result.update(problems=problems, transcript=transcript, log=log)
    folders = sorted((LOGS / "tests").glob(f"*_{engine}_delay-*_{sid}"), key=lambda p: p.stat().st_mtime)
    if folders and folders[-1].stat().st_mtime >= time.time() - (time.perf_counter() - started) - 5:
        result["folder"] = str(folders[-1])
        (folders[-1] / "caller.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    return result


async def next_line(brain: ClaudeBrain, persona: str, transcript: list[dict]) -> str:
    """The caller's next line. One dropped connection must not cost a whole call, so it is asked twice if need be."""
    try:
        return await caller_line(brain, persona, transcript)
    except Exception:
        await asyncio.sleep(0.5)
        return await caller_line(brain, persona, transcript)


def _merged(transcript: list[dict]) -> list[dict]:
    """Neighbouring lines from the same speaker as one, which is how the caller's model takes them."""
    out: list[dict] = []
    for line in transcript:
        if out and out[-1]["role"] == line["role"]:
            out[-1] = {"role": line["role"], "text": out[-1]["text"] + " " + line["text"]}
        else:
            out.append(dict(line))
    return out


def describe(result: dict) -> str:
    folder = result.get("folder")
    if not folder:
        return "  not saved"
    try:
        summary = json.loads((Path(folder) / "session.json").read_text(encoding="utf-8"))["analysis"]["summary"]
    except (OSError, ValueError, KeyError):
        return "  saved, but session.json could not be read"
    p50 = "-" if summary["response_p50_ms"] is None else f"{summary['response_p50_ms']:,} ms"
    return (
        f"  {summary['turns']} turns, response p50 {p50}, longest dead air {summary['longest_dead_air_ms'] / 1000:.1f} s, "
        f"dead air over 2 s: {summary['dead_air_over_flag']}, result before lookup: {summary['early_results']}"
    )


def wait_for_server(timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(URL + "/api/config", timeout=1).read()
            return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError("the server did not start")


async def main() -> int:
    from playwright.async_api import async_playwright

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--engine", default="live", choices=["live", "live-claude", "cascade"])
    parser.add_argument("--only", help="comma-separated scenario ids (default: all of them)")
    parser.add_argument("--mock", action="store_true", help="run the server with stand-in providers: checks the rig, not the receptionist")
    parser.add_argument("--headed", action="store_true", help="show the browser")
    args = parser.parse_args()
    if sys.platform != "win32":
        print("The scripted caller speaks with Windows' built-in voices, so this needs Windows.")
        return 2
    all_scenarios = [s for s in load_scenarios() if s.get("say")]
    wanted = [w.strip() for w in args.only.split(",")] if args.only else [s["id"] for s in all_scenarios]
    unknown = [w for w in wanted if w not in {s["id"] for s in all_scenarios}]
    if unknown:
        print("No such scenario: " + ", ".join(unknown) + ". They are: " + ", ".join(s["id"] for s in all_scenarios))
        return 2
    settings = get_settings()
    brain = ClaudeBrain(settings)
    voices = {"male": Voice(LOCAL_CALLER_VOICE), "female": Voice(LOCAL_AGENT_VOICE)}

    # The page offers GPT-Live alone unless told otherwise, so ask for the engine being called.
    env = {**os.environ, "PORT": str(PORT), "LOG_DIR": str(LOGS / "calls"), "ENGINES": args.engine}
    if args.mock:
        env["MOCK"] = "1"
    server = subprocess.Popen([sys.executable, "-m", "receptionist", "--no-browser", "--port", str(PORT)], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    results: list[dict] = []
    try:
        wait_for_server()
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=not args.headed, args=["--use-fake-ui-for-media-stream", "--autoplay-policy=no-user-gesture-required"])
            for sid in wanted:
                scenario = next(s for s in all_scenarios if s["id"] == sid)
                print(f"\n{args.engine} / {sid} (lookup delay {scenario['delay_s']:g} s)", flush=True)
                result = await place_call(browser, args.engine, scenario, all_scenarios, brain, voices, 1.0 if args.headed else 0.0)
                results.append(result)
                print(describe(result), flush=True)
                for problem in result["problems"]:
                    print(f"  ! {problem}", flush=True)
            await browser.close()
    finally:
        for voice in voices.values():
            await voice.close()
        server.terminate()
        try:
            server.communicate(timeout=5)
        except Exception:
            server.kill()

    folders = {Path(r["folder"]).name for r in results if r.get("folder")}
    runs = [run for run in load_runs(LOGS / "tests") if run["folder"].name in folders]
    if runs:
        table = summarise(runs)
        out = ROOT / "evals" / "out" / "scripted"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{args.engine}{'-mock' if args.mock else ''}.md").write_text(table + "\n", encoding="utf-8")
        print("\n" + table)
        print(f"\nSaved runs: {LOGS / 'tests'}")
    failed = [r for r in results if r["problems"]]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(asyncio.run(main()))
