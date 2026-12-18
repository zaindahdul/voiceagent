"""Dead air during slow lookups on GPT-Live, measured at the audio.

The same question evals/dead_air.py asks of the cascade engine, put to the GPT-Live
engine: one spoken call per case over the Live API's audio WebSocket, the practice system
slowed down, and every stretch of silence the caller sat through timed from the
receptionist's own audio.

    python evals/dead_air_live.py --label after
    python evals/dead_air_live.py --label after --only 6s

The caller's line is spoken by this machine's built-in voice (no ElevenLabs needed) and
streamed in real time. GPT-Live hears it, delegates the lookup, and what it says while it
waits is whatever the session makes it say. Needs OPENAI_API_KEY with access to the Live
model; each case is one call of well under a minute. Results, a recording (left = caller,
right = receptionist) and a summary go to evals/out/dead_air_live/<label>/.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dead_air import ASK, CASES, GIVE_UP_S, LOCAL_CALLER_VOICE, NEVER_S, NOW, caller_audio  # noqa: E402
from voice_calls import HeadlessLiveCall, LiveLine, now, reply_finished  # noqa: E402

from receptionist.calls import AppState, ClientChannel  # noqa: E402
from receptionist.config import get_settings  # noqa: E402
from receptionist.ehr import EHR  # noqa: E402
from receptionist.tools import ToolRegistry  # noqa: E402


class Recorder:
    """Stands in for the browser socket, and notes when each message arrived."""

    def __init__(self) -> None:
        self.messages: list[tuple[float, dict]] = []

    async def send_text(self, raw: str) -> None:
        self.messages.append((now(), json.loads(raw)))

    async def send_bytes(self, data: bytes) -> None:
        return None

    def of(self, kind: str, **fields) -> list[tuple[float, dict]]:
        return [(at, m) for at, m in self.messages if m.get("type") == kind and all(m.get(k) == v for k, v in fields.items())]


def stretches(line: LiveLine) -> list[list[float]]:
    """Every stretch of audible receptionist audio, with breaths of under a quarter second closed up."""
    merged: list[list[float]] = []
    for start, end, _ in sorted(line.sounding):
        if merged and start - merged[-1][1] < 0.25:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


async def place_call(case: str, settings, out_dir: Path) -> dict:
    delay = CASES[case]
    ehr = EHR(now_fn=lambda: NOW)
    state = AppState(settings=settings, ehr=ehr, registry=ToolRegistry(ehr, latency_ms=int(delay * 1000)))
    line, recorder = LiveLine(), Recorder()
    call = HeadlessLiveCall(state, ClientChannel(recorder), None)
    runner = asyncio.ensure_future(call.run_headless(line))
    result: dict = {"engine": "live", "case": case, "lookup_delay_s": None if delay >= NEVER_S else delay}
    stopped_at = finished_at = None
    gave_up = False
    try:
        ready = asyncio.ensure_future(line.ready.wait())
        await asyncio.wait({ready, runner}, timeout=30, return_when=asyncio.FIRST_COMPLETED)
        ready.cancel()
        if not line._tasks:
            raise RuntimeError("; ".join(line.errors) or "the call did not start")
        await reply_finished(line, call, None)  # the greeting
        await asyncio.sleep(0.4)
        turn = await line.say(ASK, await caller_audio(settings, ASK, LOCAL_CALLER_VOICE, True))
        if turn is None:
            raise RuntimeError("the call ended while the caller was speaking")
        stopped_at = turn.speech_end
        # Over when the lookup is back (or given up on), she has said what it found, and the line is quiet.
        while not call.ended.is_set():
            await asyncio.sleep(0.05)
            settled = [at for at, _ in recorder.of("delegation", phase="done")]
            settled += [at for at, m in recorder.of("event") if "stop waiting" in (m.get("message") or "").lower()]
            if settled and not call._work and not line.agent_playing and line.quiet_for() >= 2.0:
                said_since = line.sound_until > max(settled) + 0.3
                if said_since or now() - max(settled) > 6.0:  # six seconds with nothing said is itself the answer
                    break
            if now() - stopped_at > GIVE_UP_S:
                gave_up = True
                break
        finished_at = now()
        if not call.ended.is_set():
            await call.on_client_json({"type": "hangup"})
        await asyncio.wait_for(asyncio.shield(runner), timeout=12)
    except Exception as err:
        line.errors.append(f"{type(err).__name__}: {err}")
    finally:
        if not runner.done():
            runner.cancel()
        await asyncio.gather(runner, return_exceptions=True)
        await line.stop()

    out_dir.mkdir(parents=True, exist_ok=True)
    line.recording(out_dir / f"live-{case}.wav")
    result["errors"] = line.errors
    if stopped_at is None:
        (out_dir / f"live-{case}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    spoke = [s for s in stretches(line) if s[1] > stopped_at and s[0] < (finished_at or now())]
    reply_end = finished_at if gave_up else (spoke[-1][1] if spoke else finished_at)
    gaps, cursor = [], stopped_at
    for start, end in spoke:
        if start > cursor:
            gaps.append((round(cursor - stopped_at, 2), round(start - cursor, 2)))
        cursor = max(cursor, end)
    if reply_end > cursor:
        gaps.append((round(cursor - stopped_at, 2), round(reply_end - cursor, 2)))
    tools = recorder.of("tool")
    done = recorder.of("delegation", phase="done")
    back = tools[0][0] if tools else None
    # What the lookup found is said once the delegation is over (or the wait has been called off);
    # anything said before that, check-ins included, is not the result.
    settled = [at for at, _ in done] + [at for at, m in recorder.of("event") if "stop waiting" in (m.get("message") or "").lower()]
    after_back = next((start for start, end in spoke if settled and start >= min(settled) - 0.1), None)
    longest = max(gaps, key=lambda g: g[1]) if gaps else (0.0, 0.0)

    def rel(at: float | None) -> float | None:
        return None if at is None else round(at - stopped_at, 2)

    captions: list[dict] = []
    for at, message in recorder.of("caption", role="agent"):
        if captions and at - captions[-1]["_last"] < 1.0:
            captions[-1]["text"] += message.get("text") or ""
        else:
            captions.append({"at_s": rel(at), "text": message.get("text") or ""})
        captions[-1]["_last"] = at
    result.update(
        gave_up=gave_up,
        first_sound_s=rel(spoke[0][0]) if spoke else None,
        lookup_done_s=rel(back),
        result_sound_s=rel(after_back),
        turn_s=None if gave_up else rel(reply_end),
        longest_silence_s=longest[1],
        longest_silence_at_s=longest[0],
        silences_over_half_s=[g for g in gaps if g[1] >= 0.5],
        said=[{"at_s": c["at_s"], "text": c["text"].strip()} for c in captions if c["at_s"] is not None and c["at_s"] > -0.5],
        tools=[{"at_s": rel(at), "name": m.get("name"), "ok": m.get("ok"), "ms": m.get("ms")} for at, m in tools],
        delegations=[{"done_at_s": rel(at), "ms": m.get("ms")} for at, m in done],
        instructions=[{"at_s": rel(at), "text": m.get("message")} for at, m in recorder.of("event") if m.get("level") == "error"],
    )
    (out_dir / f"live-{case}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def _s(value) -> str:
    return "-" if value is None else f"{value:.1f} s"


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--label", default="run")
    parser.add_argument("--only", action="append", choices=list(CASES))
    args = parser.parse_args()
    settings = get_settings()
    if not settings.openai_api_key:
        print("This needs OPENAI_API_KEY.")
        return 2
    out_dir = ROOT / "evals" / "out" / "dead_air_live" / args.label
    settings = dataclasses.replace(settings, log_dir=out_dir / "logs", ehr_latency_ms=0, mock=False)
    rows = []
    for case in args.only or list(CASES):
        result = await place_call(case, settings, out_dir)
        if "longest_silence_s" not in result:
            print(f"live {case}: failed: {'; '.join(result['errors'])}")
            continue
        takes = "never answers" if result["lookup_delay_s"] is None else f"{result['lookup_delay_s']:.0f} s"
        turn = f"not by {GIVE_UP_S:.0f} s" if result["gave_up"] else _s(result["turn_s"])
        silence = (">= " if result["gave_up"] else "") + _s(result["longest_silence_s"])
        print(f"live  {case:<8} first sound {_s(result['first_sound_s']):>7}   result {_s(result['result_sound_s']):>7}   longest silence {silence:>9}   turn {turn}", flush=True)
        for said in result["said"]:
            print(f"        {said['at_s']:>6.2f} s  {said['text']}")
        for note in result["errors"]:
            print(f"        ! {note}")
        rows.append(f"| live | {takes} | {_s(result['first_sound_s'])} | {_s(result['result_sound_s'])} | {silence} | {turn} |")
    table = "\n".join(["| Engine | Lookup takes | First sound | First word of the result | Longest silence | Turn ends |", "|---|---|---|---|---|---|", *rows])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.md").write_text(table + "\n", encoding="utf-8")
    print("\n" + table + f"\n\nRecordings and details: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
