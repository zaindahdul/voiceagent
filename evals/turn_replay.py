"""Replay recorded calls through the cascade engine's turn-taking. No keys, no network.

`python evals/voice_calls.py --engine cascade` leaves two things behind for every call: a
recording whose left channel is exactly the audio the caller sent, and (in logs/calls/) every
transcript the speech-to-text service sent back, with its timestamp. Turn-taking depends on
nothing else. This script plays both back, in real time, into the real engine, once for each
way of deciding that a caller has finished:

    transcriber   when the speech-to-text service says the turn is over
    semantic      on the caller's own words, then the silence (receptionist/turn.py)

The model and the voice are stand-ins that take as long as the real ones took on that turn and
say what the receptionist really said, so the turn decision is the only thing that differs.

    python evals/turn_replay.py                       # every recorded call, both ways
    python evals/turn_replay.py --only reschedule
    python evals/turn_replay.py --results evals/out/voice/cascade --logs logs/calls

For every caller turn it reports the gap from the end of their speech to the first audio of
the reply, and whether the receptionist started talking while the caller still had more to say.
The summary goes to evals/out/replay/turn-replay.md.
"""

from __future__ import annotations

import argparse
import array
import asyncio
import dataclasses
import json
import re
import statistics
import struct
import sys
import time
import wave
from pathlib import Path
from typing import Any, AsyncIterator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scenarios import NOW  # noqa: E402

from receptionist.calls import AppState, ClientChannel  # noqa: E402
from receptionist.config import get_settings  # noqa: E402
from receptionist.ehr import EHR  # noqa: E402
from receptionist.engines.brain import TextDelta, TurnDone  # noqa: E402
from receptionist.engines.cascade import CascadeCall  # noqa: E402
from receptionist.engines.stt import STTEvent  # noqa: E402
from receptionist.engines.tts import SAMPLE_RATE, TTSChunk  # noqa: E402
from receptionist.prompts import GREETING_TEXT  # noqa: E402
from receptionist.tools import ToolRegistry  # noqa: E402

TRANSCRIBER, SEMANTIC = "transcriber", "semantic"
FRAME_MS = 20
VOICED = 500  # a sample this loud (of 32768) counts as sound, as in voice_calls.py
VAD_ONSET_MS = 40  # the page's voice detector: this much sound before it reports speech...
VAD_HANG_MS = 250  # ...and this much quiet before it reports that speech stopped
HEARD_MS = 60  # less of a reply than this was not really heard
TAIL_S = 12.0  # how long after the caller's last word the line stays open


def key(text: str) -> str:
    return "".join(re.findall(r"[a-z0-9]+", text.lower()))


# ---------------------------------------------------------------------------
# What was recorded
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Recorded:
    name: str
    turns: list[dict]  # start, end (seconds into the call), reply, reply_ms, llm_s, voice_s, recorded_first_byte_ms
    events: list[tuple[float, str, Any]]  # (seconds into the call, "stt" | "voice", payload), in order
    ms_per_char: float
    alignment_ms: float  # how well the transcripts and the audio line up (worst turn)

    def turn_at(self, t: float) -> dict:
        """The caller turn under way, or most recently finished, at time `t`."""
        started = [turn for turn in self.turns if turn["start"] <= t]
        return started[-1] if started else self.turns[0]


def voice_activity(wav: Path) -> list[tuple[float, str, int]]:
    """What the page's voice detector would have reported for the caller's audio: (seconds, event, quiet ms)."""
    with wave.open(str(wav), "rb") as source:
        rate, channels = source.getframerate(), source.getnchannels()
        samples = array.array("h")
        samples.frombytes(source.readframes(source.getnframes()))
    caller = samples[0::channels]
    step = rate * FRAME_MS // 1000
    out: list[tuple[float, str, int]] = []
    speaking, loud_ms, quiet_ms = False, 0, 0
    for index in range(0, len(caller) - step, step):
        t = index / rate
        if max(map(abs, caller[index : index + step])) > VOICED:
            loud_ms, quiet_ms = loud_ms + FRAME_MS, 0
            if not speaking and loud_ms >= VAD_ONSET_MS:
                speaking = True
                out.append((t + FRAME_MS / 1000, "speech_start", 0))
        else:
            loud_ms, quiet_ms = 0, quiet_ms + FRAME_MS
            if speaking and quiet_ms >= VAD_HANG_MS:
                speaking = False
                out.append((t + FRAME_MS / 1000, "speech_end", quiet_ms))
    return out


def match(result: dict, transcripts: list[list[dict]]) -> list[dict] | None:
    """The call log this result came from: the one whose transcripts end the way each of its turns was heard."""
    best, best_score = None, 0
    for rows in transcripts:
        committed = key(" ".join(r["text"] for r in rows if r["event"] == "committed"))
        score = sum(1 for turn in result["turns"] if key(turn["heard"])[-30:] and key(turn["heard"])[-30:] in committed)
        if score > best_score:
            best, best_score = rows, score
    return best if best_score * 2 > len(result["turns"]) else None


def load(results: Path, logs: Path, only: str | None) -> list[Recorded]:
    transcripts = []
    for path in sorted(logs.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        if rows and rows[0].get("engine") == "cascade":
            transcripts.append([r for r in rows if r["record"] == "stt"])
    calls = []
    for path in sorted(results.glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        wav = path.with_suffix(".wav")
        if result.get("engine") != "cascade" or not result.get("turns") or not wav.exists() or (only and result["name"] != only):
            continue
        stt = match(result, transcripts)
        spoke = [r for r in stt or [] if r["event"] == "partial" and r["text"]]
        if not spoke:
            print(f"  {result['name']}: no matching call log in {logs}, skipped")
            continue
        # The recording's clock starts with the first frame sent; the log's starts when the call object is made.
        # Each turn gives one reading of the difference: when its first words were recognised, on both clocks.
        first = result["turns"][0]
        rough = spoke[0]["t"] - (first["true_start_ms"] + (first.get("stt_first_words_after_start_ms") or 700)) / 1000
        readings = []
        for turn in result["turns"]:
            first_words = turn.get("stt_first_words_after_start_ms")
            recognised = next((r["t"] for r in spoke if r["t"] >= rough + turn["true_start_ms"] / 1000 - 0.1), None)
            if first_words is not None and recognised is not None:
                readings.append(recognised - (turn["true_start_ms"] + first_words) / 1000)
        offset = statistics.median(readings) if readings else rough
        drift = max((abs(r - offset) for r in readings), default=0.0) * 1000
        typical = statistics.median([t["engine_metric"].get("llm_first_text_ms") or 900 for t in result["turns"]])
        rates = [t["reply_audio_ms"] / len(t["reply"]) for t in result["turns"] if t["reply"] and t["reply_audio_ms"]]
        turns = []
        for turn in result["turns"]:
            metric = turn.get("engine_metric") or {}
            turns.append({
                "said": turn["said"],
                "start": offset + turn["true_start_ms"] / 1000,
                "end": offset + turn["true_end_ms"] / 1000,
                "reply": turn["reply"] or "Okay.",
                "reply_ms": turn["reply_audio_ms"] or 2500,
                "llm_s": (metric.get("llm_first_text_ms") or typical) / 1000,
                "voice_s": (metric.get("voice_first_audio_ms") or 200) / 1000,
                "recorded_first_byte_ms": turn["first_byte_ms"],
            })
        events = [(r["t"], "stt", STTEvent(r["event"], r["text"], r.get("prob") if isinstance(r.get("prob"), (int, float)) else None)) for r in stt]
        events += [(offset + t, "voice", (event, quiet)) for t, event, quiet in voice_activity(wav)]
        events.sort(key=lambda e: e[0])
        calls.append(Recorded(result["name"], turns, events, statistics.median(rates) if rates else 55.0, drift))
    return calls


# ---------------------------------------------------------------------------
# Stand-ins: a transcriber that says nothing new, and a model and voice that take the time the real ones took
# ---------------------------------------------------------------------------


class ReplayTranscriber:
    profile_name = "replay"
    on_event: Any = None

    async def start(self) -> None:
        await self.on_event(STTEvent("ready", message="replay"))

    async def send_audio(self, pcm: bytes) -> None: ...
    async def set_keyterms(self, terms: list[str]) -> None: ...
    async def close(self) -> None: ...


class ReplayBrain:
    system_notes_supported = True

    def __init__(self, recorded: Recorded, clock: Any) -> None:
        self.recorded, self.clock, self.requests = recorded, clock, 0

    async def stream(self, *, system: list[dict], messages: list[dict], tools: list[dict]) -> AsyncIterator[TextDelta | TurnDone]:
        self.requests += 1
        turn = self.recorded.turn_at(self.clock())
        last = messages[-1]
        nudging = last["role"] == "system" and "interrupted" not in str(last["content"])
        text = "Are you still there?" if nudging else turn["reply"]
        await asyncio.sleep(turn["llm_s"])
        yield TextDelta(text)
        yield TurnDone(blocks=[{"type": "text", "text": text}], stop_reason="end_turn", ttft_ms=turn["llm_s"] * 1000)

    async def prewarm(self, *, system: list[dict], tools: list[dict]) -> None: ...


class ReplayVoiceStream:
    def __init__(self, first_audio_s: float, ms_per_char: float) -> None:
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._first_audio_s, self._ms_per_char = first_audio_s, ms_per_char
        self._aborted = False

    async def send_text(self, text: str, flush: bool = False) -> None:
        if not self._aborted and text.strip():
            self._queue.put_nowait(text)

    async def finish(self) -> None:
        self._queue.put_nowait(None)

    async def abort(self) -> None:
        self._aborted = True
        self._queue.put_nowait(None)

    async def chunks(self) -> AsyncIterator[TTSChunk]:
        at, first = 0.0, True
        while True:
            text = await self._queue.get()
            if text is None or self._aborted:
                return
            await asyncio.sleep(self._first_audio_s if first else 0.05)  # the real voice runs well ahead of playback
            first = False
            ms = len(text) * self._ms_per_char
            starts = [at + i * self._ms_per_char for i in range(len(text))]
            at += ms
            yield TTSChunk(bytes(int(ms * SAMPLE_RATE / 1000) * 2), starts)


class ReplayVoice:
    sample_rate = SAMPLE_RATE

    def __init__(self, recorded: Recorded, clock: Any) -> None:
        self.recorded, self.clock = recorded, clock

    async def open(self) -> ReplayVoiceStream:
        turn = self.recorded.turn_at(self.clock())
        greeting = self.clock() < self.recorded.turns[0]["start"]
        rate = self.recorded.ms_per_char if greeting else turn["reply_ms"] / max(1, len(turn["reply"]))
        return ReplayVoiceStream(0.2 if greeting else turn["voice_s"], rate)

    def prewarm(self) -> None: ...
    async def close(self) -> None: ...


class Page:
    """The browser's side of the protocol: plays what arrives, pauses when the caller makes a sound, reports back."""

    def __init__(self, clock: Any) -> None:
        self.clock = clock
        self.call: Any = None
        self.responses: dict[int, dict] = {}
        self.heard: list[list] = []  # [start, end, response id] for every stretch that was actually audible
        self.metrics: dict[int, dict] = {}
        self.paused_for = 0
        self.no_pause: set[int] = set()
        self._ticked = clock()

    def _playing(self) -> tuple[int, dict] | None:
        for response_id, r in self.responses.items():
            if not r["done"] and r["played"] < r["ms"] and self.paused_for != response_id:
                return response_id, r
        return None

    async def send_bytes(self, data: bytes) -> None:
        (response_id,) = struct.unpack("<I", data[:4])
        r = self.responses.setdefault(response_id, {"kind": "reply", "first_audio": None, "ms": 0.0, "played": 0.0, "ended": False, "done": False})
        r["ms"] += (len(data) - 4) / (SAMPLE_RATE * 2 / 1000)
        if r["first_audio"] is None:
            r["first_audio"] = self.clock()
            await self.call.on_client_json({"type": "playback", "event": "started", "response_id": response_id, "played_ms": 0})

    async def send_text(self, raw: str) -> None:
        msg = json.loads(raw)
        kind, response_id = msg.get("type"), msg.get("response_id")
        r = self.responses.get(response_id)
        if kind == "audio_begin":
            self.responses.setdefault(response_id, {"kind": msg.get("kind"), "first_audio": None, "ms": 0.0, "played": 0.0, "ended": False, "done": False})["kind"] = msg.get("kind")
            if self.paused_for and self.paused_for != response_id:
                self.paused_for = 0
        elif kind == "audio_end" and r is not None:
            r["ended"] = True
        elif kind == "audio_flush":
            if r is not None:
                r["done"] = True
            if self.paused_for == response_id:
                self.paused_for = 0
            await self.call.on_client_json({"type": "playback", "event": "flushed", "response_id": response_id, "played_ms": r["played"] if r else 0})
        elif kind == "audio_resume":
            self.no_pause.add(response_id)
            if self.paused_for == response_id:
                self.paused_for = 0
        elif kind == "metric":
            self.metrics[response_id] = msg

    def caller_made_a_sound(self) -> bool:
        """The page stops playback the instant the microphone hears something. True if it did."""
        playing = self._playing()
        if playing is None or self.paused_for or playing[0] in self.no_pause:
            return False
        self.paused_for = playing[0]
        return True

    async def tick(self) -> None:
        now, before = self.clock(), self._ticked
        self._ticked = now
        playing = self._playing()
        if playing is None:
            return
        response_id, r = playing
        start = max(before, r["first_audio"] or now)
        advance = min(max(0.0, now - start) * 1000, r["ms"] - r["played"])
        if advance > 0:
            r["played"] += advance
            if self.heard and self.heard[-1][2] == response_id and start - self.heard[-1][1] < 0.03:
                self.heard[-1][1] = start + advance / 1000
            else:
                self.heard.append([start, start + advance / 1000, response_id])
        if r["ended"] and r["played"] >= r["ms"] - 0.5:
            r["done"] = True
            await self.call.on_client_json({"type": "playback", "event": "drained", "response_id": response_id, "played_ms": r["ms"]})
        else:
            await self.call.on_client_json({"type": "playback", "event": "position", "response_id": response_id, "played_ms": r["played"]})

    def heard_ms(self, response_id: int, start: float = 0.0, end: float = float("inf")) -> float:
        return sum(max(0.0, min(b, end) - max(a, start)) for a, b, rid in self.heard if rid == response_id) * 1000


# ---------------------------------------------------------------------------
# One call, one way of ending turns
# ---------------------------------------------------------------------------


async def replay(recorded: Recorded, mode: str, overrides: dict, log_dir: Path) -> dict:
    folder = re.sub(r"[^a-z0-9]+", "-", mode.lower()).strip("-")
    settings = dataclasses.replace(get_settings(), mock=False, nudge_first_s=25.0, log_dir=log_dir / folder, ehr_latency_ms=0, **overrides)
    ehr = EHR(now_fn=lambda: NOW)
    state = AppState(settings=settings, ehr=ehr, registry=ToolRegistry(ehr))
    t0 = time.perf_counter()
    clock = lambda: time.perf_counter() - t0  # noqa: E731
    page, transcriber, brain = Page(clock), ReplayTranscriber(), ReplayBrain(recorded, clock)
    call = CascadeCall(state, ClientChannel(page), None, stt=transcriber, tts=ReplayVoice(recorded, clock), brain=brain)
    page.call, transcriber.on_event = call, call._stt_event
    runner = asyncio.ensure_future(call.run({"type": "start", "engine": "cascade"}))

    async def ticking() -> None:
        while True:
            await asyncio.sleep(FRAME_MS / 1000)
            await page.tick()

    ticker = asyncio.ensure_future(ticking())
    try:
        for at, kind, payload in recorded.events:
            delay = at - clock()
            if delay > 0:
                await asyncio.sleep(delay)
            if call.ended.is_set():
                break
            if kind == "stt":
                await call._stt_event(payload)
            else:
                event, quiet_ms = payload
                paused = page.caller_made_a_sound() if event == "speech_start" else False
                await call.on_client_json({"type": "activity", "who": "user", "event": event, "paused": paused, "quiet_ms": quiet_ms})
        await asyncio.sleep(max(0.0, recorded.turns[-1]["end"] + TAIL_S - clock()))
        if not call.ended.is_set():
            await call.on_client_json({"type": "hangup"})
        await asyncio.wait_for(runner, timeout=10)
    finally:
        ticker.cancel()
        if not runner.done():
            runner.cancel()
        await asyncio.gather(ticker, runner, return_exceptions=True)

    replies = {rid: r for rid, r in page.responses.items() if r["kind"] == "reply" and r["first_audio"] is not None}
    turns = []
    for index, turn in enumerate(recorded.turns):
        until = recorded.turns[index + 1]["start"] if index + 1 < len(recorded.turns) else float("inf")
        # The reply: the first one after the caller stopped that was really heard.
        answered = sorted((r["first_audio"], rid) for rid, r in replies.items() if turn["end"] <= r["first_audio"] < until and page.heard_ms(rid) >= HEARD_MS)
        # Cutting in: a reply that began while the caller still had more of this turn to say.
        early = [rid for rid, r in replies.items() if turn["start"] < r["first_audio"] < turn["end"]]
        cut_in_ms = sum(page.heard_ms(rid, turn["start"], turn["end"]) for rid in early)
        metric = page.metrics.get(answered[0][1], {}) if answered else {}
        turns.append({
            "said": turn["said"],
            "first_byte_ms": round((answered[0][0] - turn["end"]) * 1000) if answered else None,
            "recorded_first_byte_ms": turn["recorded_first_byte_ms"],
            "cut_in_ms": round(cut_in_ms),
            "started_early": len(early),
            "turn": {k: v for k, v in metric.items() if k.startswith("turn_")},
            "head_start_ms": metric.get("head_start_ms"),
            "commit_to_audio_ms": metric.get("commit_to_audio_ms"),
        })
    return {"name": recorded.name, "mode": mode, "turns": turns, "requests": brain.requests, "alignment_ms": round(recorded.alignment_ms)}


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def spread(values: list) -> str:
    values = sorted(v for v in values if v is not None)
    if not values:
        return "n/a"
    p90 = values[min(len(values) - 1, round(0.9 * (len(values) - 1)))]
    return f"median {statistics.median(values):.0f}, 90th pct {p90:.0f}, max {values[-1]:.0f} (n={len(values)})"


def summarise(results: list[dict]) -> str:
    names = sorted({r["name"] for r in results})
    modes = list(dict.fromkeys(r["mode"] for r in results))
    by_mode = {mode: [t for r in results if r["mode"] == mode for t in r["turns"]] for mode in modes}
    requests = {mode: sum(r["requests"] for r in results if r["mode"] == mode) for mode in modes}
    headings = {TRANSCRIBER: "Ending turns when the transcriber says so", SEMANTIC: "Ending turns on the caller's words"}
    lines = [
        f"Turn-taking replay: {len(names)} recorded calls, {len(by_mode[modes[0]])} caller turns, "
        f"the same audio and the same transcripts played into the engine {len(modes)} times.",
        "",
        "| | " + " | ".join(headings.get(mode, mode) for mode in modes) + " |",
        "|---|" + "---|" * len(modes),
    ]

    def row(label: str, value: Any) -> None:
        lines.append(f"| {label} | " + " | ".join(str(value(by_mode[mode])) for mode in modes) + " |")

    row("End of the caller's speech to first reply audio, ms", lambda turns: spread([t["first_byte_ms"] for t in turns]))
    row("Turns answered in under 1.5 s", lambda turns: f"{sum(1 for t in turns if t['first_byte_ms'] is not None and t['first_byte_ms'] < 1500)} of {len(turns)}")
    row("Turns that took over 2.5 s", lambda turns: f"{sum(1 for t in turns if t['first_byte_ms'] is not None and t['first_byte_ms'] > 2500)} of {len(turns)}")
    row("Turns with no reply before the caller spoke again", lambda turns: f"{sum(1 for t in turns if t['first_byte_ms'] is None)} of {len(turns)}")
    row("Turns where she spoke while the caller had more to say", lambda turns: f"{sum(1 for t in turns if t['cut_in_ms'] >= HEARD_MS)} of {len(turns)}")
    row("...and how much of her was heard then, ms", lambda turns: spread([t["cut_in_ms"] for t in turns if t["cut_in_ms"] >= HEARD_MS]))
    row("Reply drafted this long before the turn ended, ms", lambda turns: spread([t["head_start_ms"] for t in turns]))
    lines.append("| Model requests started (drafts included) | " + " | ".join(str(requests[mode]) for mode in modes) + " |")
    words_mode = next((mode for mode in modes if mode != TRANSCRIBER), modes[0])
    judged = [t["turn"] for t in by_mode[words_mode] if t["turn"].get("turn_verdict")]
    lines += ["", f"How the caller's words ended each turn ({headings.get(words_mode, words_mode).lower()}):", ""]
    for verdict, label in (("complete", "a finished thought"), ("unsure", "a sentence with nothing to act on yet"), ("incomplete", "an unfinished thought")):
        group = [m for m in judged if m["turn_verdict"] == verdict]
        by_words = sum(1 for m in group if m.get("turn_ended_by") == "words")
        lines.append(f"- **Judged {label}:** {len(group)} turns ({by_words} ended on the words, {len(group) - by_words} when the transcriber closed first); "
                     f"silence before the turn ended, ms: {spread([m.get('turn_silence_ms') for m in group])}")
    recorded = [t["recorded_first_byte_ms"] for t in by_mode[modes[0]]]
    lines += [
        "",
        f"Check on the replay itself: on the live calls these recordings come from, the same gap was {spread(recorded)}. "
        f"Transcripts and audio line up to within {max(r['alignment_ms'] for r in results)} ms.",
    ]
    return "\n".join(lines)


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=ROOT / "evals" / "out" / "voice" / "cascade", help="folder of recorded calls from voice_calls.py")
    parser.add_argument("--logs", type=Path, default=ROOT / "logs" / "calls", help="folder holding those calls' logs")
    parser.add_argument("--only", help="replay a single call by name")
    parser.add_argument("--complete-wait", help="try these silences after a finished thought, in ms, side by side (e.g. 600,1000,1300)")
    args = parser.parse_args()
    modes: list[tuple[str, dict]] = [(TRANSCRIBER, {"turn_detection": TRANSCRIBER})]
    if args.complete_wait:
        for ms in (int(value) for value in args.complete_wait.split(",")):
            unsure = max(get_settings().turn_unsure_wait_ms, ms)
            modes.append((f"On the words, {ms} ms after a finished thought", {"turn_detection": SEMANTIC, "turn_complete_wait_ms": ms, "turn_unsure_wait_ms": unsure}))
    else:
        modes.append((SEMANTIC, {"turn_detection": SEMANTIC}))
    calls = load(args.results, args.logs, args.only)
    if not calls:
        print(f"No recorded cascade calls found in {args.results}. Record some first: python evals/voice_calls.py --engine cascade")
        return 2
    out_dir = ROOT / "evals" / "out" / "replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    longest = max(call.turns[-1]["end"] for call in calls) + TAIL_S
    print(f"Replaying {len(calls)} calls {len(modes)} ways, in real time: about {longest / 60:.1f} minutes.", flush=True)
    results = await asyncio.gather(*(replay(call, mode, overrides, out_dir / "logs") for mode, overrides in modes for call in calls))
    summary = summarise(list(results))
    (out_dir / "turn-replay.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "turn-replay.md").write_text(summary + "\n", encoding="utf-8")
    print("\n" + summary + f"\n\nPer-turn detail and each replayed call's log are in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(asyncio.run(main()))
