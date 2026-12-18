"""Summarise the test calls you placed by hand from the page.

Every call started with a "Test run" scenario picked is saved in its own folder under
logs/tests (recording, session.json, the engine's call log). This reads those folders and
prints one row per engine, scenario and lookup delay:

    python evals/manual_summary.py                    # every saved run
    python evals/manual_summary.py --last 20          # only the 20 most recent
    python evals/manual_summary.py --engine cascade   # one engine
    python evals/manual_summary.py --checklist        # print the scenario checklist (MANUAL_TESTS.md)

Each run is worked out again from its saved timeline, so the numbers always follow the
current rules in receptionist/testbench.py (which also says exactly how they are measured).
Needs no keys and no network.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from receptionist.config import get_settings  # noqa: E402
from receptionist.testbench import DELAY_CHOICES_S, SILENCE_FLAG_S, analyse, delay_label, load_scenarios, percentile, tests_dir  # noqa: E402

ENGINE_ORDER = ["live", "live-claude", "cascade"]


def load_runs(folder: Path) -> list[dict]:
    runs = []
    for path in sorted(folder.glob("*/session.json")):
        try:
            session = json.loads(path.read_text(encoding="utf-8"))
            timeline = session["timeline"]
            session["analysis"] = analyse(timeline, now=timeline.get("ended_at"))
        except (OSError, ValueError, KeyError, TypeError) as err:
            print(f"skipped {path.parent.name}: {type(err).__name__}: {err}", file=sys.stderr)
            continue
        session["folder"] = path.parent
        runs.append(session)
    return runs


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{round(value):,} ms"


def _s(ms: float | None) -> str:
    return "-" if ms is None else f"{ms / 1000:.1f} s"


def _clock(seconds: float) -> str:
    seconds = max(0.0, seconds)
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def table(rows: list[list[str]]) -> str:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines = ["| " + " | ".join(cell.ljust(width) for cell, width in zip(row, widths)) + " |" for row in rows]
    lines.insert(1, "|" + "|".join("-" * (width + 2) for width in widths) + "|")
    return "\n".join(lines)


def summarise(runs: list[dict]) -> str:
    order = [s["id"] for s in load_scenarios()]
    groups: dict[tuple, list[dict]] = {}
    for run in runs:
        key = (run["engine"], run["scenario"]["id"], float(run["lookup_delay_s"]))
        groups.setdefault(key, []).append(run)

    def position(key: tuple) -> tuple:
        engine, scenario, delay = key
        return (
            ENGINE_ORDER.index(engine) if engine in ENGINE_ORDER else len(ENGINE_ORDER),
            order.index(scenario) if scenario in order else len(order),
            delay,
        )

    rows = [["Engine", "Scenario", "Delay", "Runs", "Turns", "Response p50", "Response p95", "Longest dead air", f"Dead air > {SILENCE_FLAG_S:g} s", "Result before lookup"]]
    listen: list[str] = []
    waits: list[str] = []
    for key in sorted(groups, key=position):
        engine, scenario, delay = key
        responses: list[float] = []
        turns = dead_air_count = early = 0
        longest = 0
        for run in groups[key]:
            summary = run["analysis"]["summary"]
            responses += summary["responses_ms"]
            turns += summary["turns"]
            dead_air_count += summary["dead_air_over_flag"]
            early += summary["early_results"]
            longest = max(longest, summary["longest_dead_air_ms"])
            starts_at = (run.get("recording") or {}).get("starts_at_s") or 0.0
            where = f"{engine} / {scenario} / {run['folder'].name}"
            for turn in run["analysis"]["turns"]:
                at = _clock(turn["eos"] - starts_at)
                if turn["early_result"]:
                    listen.append(f"- {where}: turn {turn['n']}, {at} into the recording. Possible result before {turn['early_result']['before']} returned: \"{turn['early_result']['text']}\"")
                if turn["no_reply"]:
                    listen.append(f"- {where}: turn {turn['n']}, {at} into the recording. The call ended before she answered.")
            for silence in run["analysis"]["silences"]:
                at = _clock(silence["start"] - starts_at)
                if silence["flagged"] and silence["waiting_on"] != "caller":
                    reason = "during a lookup" if silence["waiting_on"] == "lookup" else "after the caller spoke"
                    listen.append(f"- {where}: {_s(silence['ms'])} of dead air {reason}, {at} into the recording.")
            checked_in = [s["ms"] for s in run["analysis"]["silences"] if s["flagged"] and s["waiting_on"] == "caller" and s["ended_by"] == "agent"]
            if checked_in:
                waits.append(f"- {where}: she spoke after " + ", ".join(_s(ms) for ms in checked_in) + " of the caller's silence.")
        rows.append([
            engine, scenario, f"{delay:g} s", str(len(groups[key])), str(turns),
            _ms(percentile(responses, 50)), _ms(percentile(responses, 95)), _s(longest), str(dead_air_count), str(early),
        ])  # fmt: skip

    out = [table(rows), ""]
    out.append(
        "Response: end of the caller's last sound to the start of the receptionist's audio, both read off the audio in the browser. "
        "Dead air: nobody making sound while it was her turn or a lookup was running. Pauses while it was the caller's turn are not counted."
    )
    if listen:
        out += ["", "Worth listening to:"] + listen
    if waits:
        out += ["", "When the caller went quiet:"] + waits
    return "\n".join(out)


def checklist() -> str:
    """The scenarios as a page to read from while testing."""
    lines = [
        "# Manual test checklist",
        "",
        "Printed from `web/test-scenarios.json` by `python evals/manual_summary.py --checklist`. Edit the scenarios there.",
        "",
        "1. Start the server: `python -m receptionist`. The page opens in your browser.",
        "2. Pick an engine, then pick a scenario under **Test run**. The lookup delay sets itself, and the script appears on the right.",
        "3. Press **Start call**, follow the script, and hang up (or let her). Headphones give cleaner numbers.",
        "4. Run each scenario once on GPT-Live and once on Cascade, then: `python evals/manual_summary.py`.",
        "",
        "Each run is recorded (left channel you, right channel her), starts from the same schedule, and is saved in",
        "`logs/tests/<call id>_<engine>_delay-<n>s_<scenario>/` with its timings and transcript.",
        "The schedule is built from today's date, so the patients' appointments fall on different days from one day",
        "to the next: read them off the Schedule on the page, not from here.",
        "",
        "Response time runs from the end of your last sound to the start of hers. Both are read off the audio in the",
        "browser by the same detector on every engine: the end of the last 10 ms microphone frame that was loud",
        "(12 dB over the room's noise floor), and the first of two loud frames in her audio on its way to the speakers.",
        f"A silence is nobody making sound; any over {SILENCE_FLAG_S:g} seconds is listed on the page.",
        "",
        f"Lookup delays on offer: {', '.join(delay_label(s) for s in DELAY_CHOICES_S)}.",
    ]
    numbered = [s for s in load_scenarios() if s.get("say")]
    for number, scenario in enumerate(numbered, 1):
        lines += ["", f"## {number}. {scenario['title']}", "", f"Test run: `{scenario['id']}`. Lookup delay: {scenario['delay_s']:g} s. Play: {scenario['play']}."]
        if scenario.get("note"):
            lines += ["", f"Note: {scenario['note']}"]
        lines += ["", "Say:", ""] + [f"{i}. {step}" for i, step in enumerate(scenario["say"], 1)]
        lines += ["", "Pass sounds like:", ""] + [f"- {item}" for item in scenario["pass"]]
        if scenario.get("page"):
            lines += ["", f"On the page: {scenario['page']}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", type=Path, help="folder of saved test runs (default: logs/tests)")
    parser.add_argument("--last", type=int, help="only the most recent N runs")
    parser.add_argument("--engine", help="only this engine: live, live-claude or cascade")
    parser.add_argument("--checklist", action="store_true", help="print the scenario checklist as Markdown and stop")
    args = parser.parse_args()
    if args.checklist:
        print(checklist(), end="")
        return 0
    folder = args.dir or tests_dir(get_settings())
    runs = load_runs(folder)
    if args.engine:
        runs = [run for run in runs if run["engine"] == args.engine]
    if args.last:
        runs = runs[-args.last :]
    if not runs:
        print(f"No test runs in {folder}. Place a call from the page with a scenario picked under Test run.")
        return 1
    print(f"{len(runs)} test run{'' if len(runs) == 1 else 's'} in {folder}\n")
    print(summarise(runs))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
