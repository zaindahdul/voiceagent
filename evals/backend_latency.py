"""How long does a record lookup take, and which backend setting makes it shorter?

On a GPT-Live call the voice model hands each task ("verify this caller", "find a
cleaning next week") to a backend model, which calls the tools and writes what the
receptionist should say. The caller waits through all of it. On spoken test calls most
lookups took about 1.5 seconds, but some took 9 to 14, always because individual backend
replies took 4 to 5 seconds instead of half a second.

This replays typical lookups against the same backend model, instructions and tools the
live engine uses, in text, with the real tool loop, once for each reasoning setting, and
times every reply. It is an approximation of a live lookup (GPT-Live builds the request
itself), so read the numbers against each other rather than as absolutes.

    python evals/backend_latency.py                       # low, minimal and none; 4 runs each
    python evals/backend_latency.py --efforts low none --runs 6
    python evals/backend_latency.py --tier priority       # also try a service tier

Needs OPENAI_API_KEY. A full run is about 150 short text requests.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from receptionist.config import get_settings  # noqa: E402
from receptionist.ehr import EHR  # noqa: E402
from receptionist.prompts import backend_instructions  # noqa: E402
from receptionist.tools import CallContext, ToolRegistry  # noqa: E402

NOW = datetime(2026, 12, 16, 14, 5, tzinfo=ZoneInfo("America/Los_Angeles"))
MAX_ROUNDS = 6

# (name, what the caller is after, the conversation so far as the backend would see it)
LOOKUPS = [
    ("verify", "Verify a caller",
     "Maya: Thanks for calling Willow Creek Dental, this is Maya. How can I help?\n"
     "Caller: Hi, this is Sarah Chen. I need to move my cleaning.\n"
     "Maya: Sure, can I get your date of birth?\n"
     "Caller: March fourteenth, nineteen eighty-eight."),
    ("verify_and_search", "Verify, then find openings",
     "Maya: Thanks for calling Willow Creek Dental, this is Maya. How can I help?\n"
     "Caller: Hi, it's James O'Brien. I'd like to book a cleaning, any time is fine.\n"
     "Maya: Sure, could you share your date of birth so I can pull up your chart?\n"
     "Caller: December twenty-fifth, nineteen fifty-eight."),
    ("wrong_birthday", "Verification that fails",
     "Maya: Thanks for calling Willow Creek Dental, this is Maya. How can I help?\n"
     "Caller: This is Elena Rodriguez. When is my appointment?\n"
     "Maya: Sure, I can check. What's your date of birth?\n"
     "Caller: July twelfth, nineteen ninety-two."),
    ("question", "A question that needs no record",
     "Maya: Thanks for calling Willow Creek Dental, this is Maya. How can I help?\n"
     "Caller: Do you have any cleaning openings on Friday morning? I'm just checking for now."),
    ("goodbye", "Hang up",
     "Maya: You're all set for Friday at nine thirty. Anything else I can help with?\n"
     "Caller: No, that's everything. Thanks, bye!\n"
     "Maya: You're welcome. Take care!"),
]


async def one_lookup(client, settings, effort: str, tier: str | None, conversation: str) -> dict:
    """Run one delegated task through the real tool loop, timing each backend reply."""
    ehr = EHR(now_fn=lambda: NOW)
    registry = ToolRegistry(ehr)
    ctx = CallContext(call_id="latency-probe", engine="live", caller_phone="(415) 555-0134")
    options: dict = {
        "model": settings.live_backend_model,
        "instructions": backend_instructions(ehr, ctx),
        "tools": registry.openai_tools(),
        "parallel_tool_calls": True,
        "reasoning": {"effort": effort},
    }
    if tier:
        options["service_tier"] = tier
    request_input: list | str = f"Conversation so far (speech transcripts):\n{conversation}\n\nHandle the caller's latest request."
    previous = None
    replies: list[float] = []
    tools_called: list[str] = []
    started = time.perf_counter()
    for _ in range(MAX_ROUNDS):
        sent = time.perf_counter()
        response = await client.responses.create(input=request_input, previous_response_id=previous, **options)
        replies.append((time.perf_counter() - sent) * 1000)
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            break
        outputs = []
        for call in calls:
            outcome = await registry.call(call.name, registry.parse_arguments(call.arguments), ctx)
            tools_called.append(call.name)
            outputs.append({"type": "function_call_output", "call_id": call.call_id, "output": outcome.to_json()})
        previous, request_input = response.id, outputs
    return {"total_ms": (time.perf_counter() - started) * 1000, "replies_ms": replies, "tools": tools_called}


def spread(values: list[float]) -> str:
    ordered = sorted(values)
    return f"{statistics.median(ordered):>5.0f} / {ordered[-1]:>5.0f}"


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--efforts", nargs="+", default=["low", "minimal", "none"], help="reasoning settings to compare")
    parser.add_argument("--tier", help="also send this service tier (for example: priority)")
    parser.add_argument("--runs", type=int, default=4, help="runs of each lookup per setting")
    args = parser.parse_args()
    settings = get_settings()
    if not settings.openai_api_key:
        print("Missing in .env: OPENAI_API_KEY")
        return 2
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=settings.openai_api_key, max_retries=0)
    configs = [(effort, None) for effort in args.efforts] + ([(args.efforts[0], args.tier)] if args.tier else [])
    results: dict[str, dict[str, list[dict]]] = {}
    for effort, tier in configs:
        label = effort + (f" + {tier} tier" if tier else "")
        results[label] = {}
        for name, _, conversation in LOOKUPS:
            runs = []
            for _ in range(args.runs):
                try:
                    runs.append(await one_lookup(client, settings, effort, tier, conversation))
                except Exception as err:
                    print(f"  {label:<22} {name:<18} failed: {type(err).__name__}: {str(err)[:150]}", flush=True)
                    break
            results[label][name] = runs
            if runs:
                tools = ", ".join(runs[0]["tools"]) or "no tool"
                print(f"  {label:<22} {name:<18} lookup median/worst {spread([r['total_ms'] for r in runs])} ms; "
                      f"per reply {spread([x for r in runs for x in r['replies_ms']])} ms; replies {statistics.mean(len(r['replies_ms']) for r in runs):.1f}; {tools}", flush=True)

    lines = [
        f"Backend model `{settings.live_backend_model}`, {args.runs} runs of each lookup per setting, in text. Milliseconds, median / worst.",
        "",
        "| Reasoning setting | Whole lookup | One backend reply | Replies per lookup | Lookups over 3 s |",
        "|---|---|---|---|---|",
    ]
    for label, by_lookup in results.items():
        runs = [r for group in by_lookup.values() for r in group]
        if not runs:
            lines.append(f"| {label} | not accepted by this model | | | |")
            continue
        totals = [r["total_ms"] for r in runs]
        lines.append(
            f"| {label} | {spread(totals)} | {spread([x for r in runs for x in r['replies_ms']])} | "
            f"{statistics.mean(len(r['replies_ms']) for r in runs):.1f} | {sum(t > 3000 for t in totals)} of {len(totals)} |"
        )
    lines += ["", "By lookup (whole lookup, median / worst):", "", "| Lookup | " + " | ".join(results) + " |", "|---|" + "---|" * len(results)]
    for name, what, _ in LOOKUPS:
        cells = [spread([r["total_ms"] for r in results[label][name]]) if results[label].get(name) else "n/a" for label in results]
        lines.append(f"| {what} | " + " | ".join(cells) + " |")
    out_dir = ROOT / "evals" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "backend-latency.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "backend-latency.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines) + f"\n\nSaved to {out_dir / 'backend-latency.md'}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(asyncio.run(main()))
