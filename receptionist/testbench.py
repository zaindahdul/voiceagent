"""Manual test runs: a lookup delay, a labelled recording, and the same timing for every engine.

A test run is an ordinary call placed from the page with a scenario picked. Nothing about
the receptionist changes; this module only watches and writes down:

* every tool call gets a fixed extra delay (the page's "Lookup delay"), so slow lookups can
  be heard on purpose;
* the page reports when the caller's microphone and the receptionist's audio start and stop
  making sound, and the server adds when each tool call started and returned and what was
  said, all on one clock;
* from that one timeline `analyse` works out, per turn, how long the receptionist took to
  answer, what happened around each lookup, and every stretch of silence;
* when the call ends everything is saved in one folder, named after the engine, the delay
  and the scenario: `logs/tests/<call id>_<engine>_delay-<n>s_<scenario>/`.

How the two ends of "response time" are measured (identical on every engine, because both
come from the same detector, `web/worklets/voice-capture.js`, running in the browser):

* End of the caller's speech: the microphone is cut into 10 ms frames. A frame is loud when
  it is 12 dB above the room's noise floor (and above -52 dBFS). The end of speech is the end
  of the last loud frame before the receptionist's next audio begins. It is read off the
  audio itself, not off either engine's own idea of when the turn ended.
* First agent audio: the receptionist's audio, on its way to the speakers, goes through the
  same detector at a fixed threshold (-50 dBFS). Its start is the start of the first of two
  loud frames in a row.

Neither end includes the sound card: what the caller hears is later than these numbers by
the microphone's input delay plus the speakers' output delay, the same amount on both
engines. `session.json` records what the browser reports for those.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from .config import WEB_DIR, Settings

# The delays the page offers, in seconds. A lookup is given up on after LOOKUP_TIMEOUT_S
# (13 s unless changed), so the last one is a lookup that never comes back: on a call with
# it, every trip to the practice system times out. Keep it well past the limit.
PAST_ANY_TIMEOUT_S = 30
DELAY_CHOICES_S = (0, 2, 6, 12, PAST_ANY_TIMEOUT_S)
MAX_DELAY_S = 60.0

SILENCE_FLAG_S = 2.0  # a silence longer than this is flagged
SCENARIOS_FILE = WEB_DIR / "test-scenarios.json"
FREE_FORM = {"id": "free-form", "title": "Free-form test call"}
MAX_RECORDING_BYTES = 250 * 1024 * 1024  # the page records WAV at about 6 MB a minute
CALL_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}")
RECORDING_TYPES = {"audio/wav": "wav", "audio/x-wav": "wav", "audio/wave": "wav", "audio/webm": "webm", "audio/ogg": "ogg"}
_MAX_EDGES = 20_000
_MAX_KEPT_MESSAGES = 20_000
_NOT_KEPT = {"bench", "ehr"}  # the page's own table, and whole-schedule snapshots


def enabled(settings: Settings) -> bool:
    """Test runs write recordings to disk and slow the tools down: for a local server only."""
    return not settings.hosted


def tests_dir(settings: Settings) -> Path:
    return settings.log_dir.parent / "tests"


def load_scenarios() -> list[dict]:
    try:
        listed = json.loads(SCENARIOS_FILE.read_text(encoding="utf-8"))["scenarios"]
    except (OSError, ValueError, KeyError):
        listed = []
    return [s for s in listed if isinstance(s, dict) and _slug(s.get("id")) == s.get("id")] + [dict(FREE_FORM)]


def page_options(settings: Settings) -> dict | None:
    """What the page needs to offer test runs, or None where they are switched off."""
    if not enabled(settings):
        return None
    return {
        "delays": [{"seconds": s, "label": delay_label(s, settings.lookup_timeout_s)} for s in DELAY_CHOICES_S],
        "scenarios": load_scenarios(),
        "silence_flag_s": SILENCE_FLAG_S,
        "folder": shown(tests_dir(settings)),
    }


def delay_label(seconds: float, limit_s: float = 13.0) -> str:
    """A delay as the page lists it. `limit_s` is the lookup time limit (LOOKUP_TIMEOUT_S; 0 = none)."""
    if seconds <= 0:
        return "None"
    if 0 < limit_s < seconds:
        return f"{seconds:g} s (past the {limit_s:g} s time limit: the lookup is given up on)"
    return f"{seconds:g} s"


def _slug(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(value or "").lower()).strip("-")[:40]


def shown(path: Path) -> str:
    """A path as the user would type it: relative to the project folder when it is inside it."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(path)


def _delay(value: Any, default: float) -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return default
    return seconds if 0 <= seconds <= MAX_DELAY_S else default


def attach(call: Any, engine_id: str, options: Any, settings: Settings) -> "TestRun | None":
    """Turn the call that is about to start into a test run, if the page asked for one."""
    if not isinstance(options, dict) or not enabled(settings):
        return None
    wanted = _slug(options.get("scenario")) or FREE_FORM["id"]
    scenario = next((s for s in load_scenarios() if s["id"] == wanted), {"id": wanted, "title": wanted})
    delay = _delay(options.get("delay_s"), settings.ehr_latency_ms / 1000)
    run = TestRun(call, engine_id, scenario, delay, tests_dir(settings))
    # Every run starts from the same schedule, so the same request gets the same offers.
    call.app.ehr.reset()
    call.ctx.lookup_delay_s = delay
    call.ctx.tool_watcher = run
    call.channel.tap = run.on_sent
    call.bench = run
    call.log.write("test_run", scenario=scenario["id"], lookup_delay_s=delay, folder=str(run.folder))
    run.start()
    return run


class TestRun:
    """One test call: collects the timeline, shows the turns on the page, saves the folder."""

    __test__ = False  # not a pytest class, whatever the name suggests

    def __init__(self, call: Any, engine_id: str, scenario: dict, delay_s: float, root: Path) -> None:
        self.call = call
        self.engine = engine_id
        self.scenario = {"id": scenario["id"], "title": scenario.get("title") or scenario["id"]}
        self.delay_s = delay_s
        self.folder = root / f"{call.call_id}_{engine_id}_delay-{delay_s:g}s_{self.scenario['id']}"
        self.now = call.log.elapsed  # seconds since the call began, on the server's clock
        self.info: dict = {}
        self._edges: list[tuple[str, str, float]] = []  # (who, "start" | "end", page clock in ms)
        self._offset: float | None = None  # server seconds minus page seconds
        self._tools: list[dict] = []
        self._kept: list[dict] = []  # what the server sent the page, in order
        self._seq = 0
        self._ready_at: float | None = None
        self._ended_at: float | None = None
        self._end_reason = ""
        self._changed = asyncio.Event()
        self._publisher: asyncio.Task | None = None
        self._shown = ""
        self._finished = False
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    def start(self) -> None:
        self._publisher = asyncio.ensure_future(self._publish())

    # -- what the page reports --------------------------------------------------
    def from_page(self, msg: dict) -> None:
        """Sound edges from the browser's detectors, stamped on the page's clock."""
        now = self.now()
        sent = msg.get("sent")
        if isinstance(sent, (int, float)):
            # The smallest difference seen is the one with the least time spent in transit.
            offset = now - sent / 1000
            if self._offset is None or offset < self._offset:
                self._offset = offset
        edges = msg.get("edges")
        for edge in edges[:50] if isinstance(edges, list) else []:
            if not isinstance(edge, dict) or len(self._edges) >= _MAX_EDGES:
                continue
            who, event, at = edge.get("who"), edge.get("event"), edge.get("at")
            if who in ("caller", "agent") and event in ("start", "end") and isinstance(at, (int, float)):
                self._edges.append((who, event, float(at)))
        info = msg.get("info")
        if isinstance(info, dict):
            for key, value in list(info.items())[:30]:
                if isinstance(value, (int, float, bool)) or (isinstance(value, str) and len(value) <= 300):
                    self.info[str(key)[:60]] = value
        self._changed.set()

    # -- what the tools report (ToolRegistry.call) ------------------------------
    def tool_started(self, name: str) -> dict:
        entry = {"name": name, "start": self.now(), "end": None, "ok": None, "cancelled": False, "lookup": name != "end_call", "ms": None, "announced_seq": None}
        self._tools.append(entry)
        self._changed.set()
        return entry

    def tool_finished(self, entry: dict, outcome: Any) -> None:
        entry["end"] = self.now()
        if outcome is None:
            entry["cancelled"] = True  # the engine gave up on it part-way (an interruption, a dropped draft)
        else:
            entry["ok"], entry["ms"] = outcome.ok, outcome.ms
        self._changed.set()

    # -- what the server sends the page (ClientChannel.tap) -----------------------
    def on_sent(self, kind: str, fields: dict) -> None:
        if kind in _NOT_KEPT or len(self._kept) >= _MAX_KEPT_MESSAGES:
            return
        now = self.now()
        self._seq += 1
        kept = {"seq": self._seq, "t": round(now, 3), "type": kind, **{k: v for k, v in fields.items() if k != "sdp_answer"}}
        self._kept.append(kept)
        if kind == "ready":
            self._ready_at = now
        elif kind == "ended":
            self._ended_at, self._end_reason = now, str(fields.get("reason") or "")
        elif kind == "tool":
            # The result reaching the page: anything said before this was said without it.
            for entry in self._tools:
                if entry["announced_seq"] is None and entry["name"] == fields.get("name") and entry["ms"] == fields.get("ms"):
                    entry["announced_seq"] = self._seq
                    break
        self._changed.set()

    # -- the timeline -----------------------------------------------------------------
    def timeline(self) -> dict:
        """Everything on the server's clock, in seconds since the call began."""
        offset = self._offset or 0.0
        sounds: dict[str, list[list[float | None]]] = {"caller": [], "agent": []}
        for who, event, at in self._edges:
            t = round(at / 1000 + offset, 3)
            spans = sounds[who]
            if event == "start":
                if not spans or spans[-1][1] is not None:
                    spans.append([t, None])
            elif spans and spans[-1][1] is None:
                spans[-1][1] = max(t, spans[-1][0])
        agent_text = [
            {"seq": m["seq"], "t": m["t"], "text": m.get("text") or ""}
            for m in self._kept
            if m["type"] == "caption" and m.get("role") == "agent" and m.get("mode") == "append" and m.get("text")
        ]
        return {
            "ready_at": self._ready_at,
            "ended_at": self._ended_at,
            "caller": sounds["caller"],
            "agent": sounds["agent"],
            "tools": [{**entry, "start": round(entry["start"], 3), "end": None if entry["end"] is None else round(entry["end"], 3)} for entry in self._tools],
            "agent_text": agent_text,
        }

    async def _publish(self) -> None:
        """Keep the page's table current: after anything changes, and once a second while a silence grows."""
        while True:
            try:
                await asyncio.wait_for(self._changed.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                pass
            self._changed.clear()
            await asyncio.sleep(0.05)  # let a burst of events land together
            result = analyse(self.timeline(), now=self.now())
            table = {
                "clock_synced": self._offset is not None,
                "recording_starts_at_s": self.recording_starts_at(),
                "turns": result["turns"],
                "silences": [s for s in result["silences"] if s["flagged"]],
                "summary": result["summary"],
            }
            text = json.dumps(table, sort_keys=True)
            if text != self._shown:  # nothing new to show: leave the page alone
                self._shown = text
                await self.call.channel.send("bench", **table)

    def recording_starts_at(self) -> float | None:
        """When the browser's recording began, in this call's seconds; None until the page has said."""
        at = self.info.get("recording_started_at")
        if not isinstance(at, (int, float)) or self._offset is None:
            return None
        return round(at / 1000 + self._offset, 3)

    # -- the end ------------------------------------------------------------------------
    def session(self) -> dict:
        timeline = self.timeline()
        if timeline["ended_at"] is None:
            timeline["ended_at"] = round(self.now(), 3)
        log = self.call.log
        return {
            "version": 1,
            "call_id": self.call.call_id,
            "engine": self.engine,
            "scenario": self.scenario,
            "lookup_delay_s": self.delay_s,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(log.started)),
            "seconds": timeline["ended_at"],
            "ended_because": self._end_reason,
            "recording": {
                "file": "recording.wav",
                "channels": "left: the caller's microphone; right: the receptionist",
                # Subtract this from a time in this file to find the same moment in the recording.
                "starts_at_s": self.recording_starts_at(),
            },
            "measurement": {
                "times": "seconds since the call began, on the server's clock",
                "end_of_speech": "end of the last loud 10 ms microphone frame before the receptionist's next audio (browser detector, 12 dB over the noise floor)",
                "first_agent_audio": "start of the first of two loud 10 ms frames in the receptionist's audio on its way to the speakers (same detector, -50 dBFS)",
                "not_included": "the microphone's input delay and the speakers' output delay (see browser), the same on every engine",
                "clock_synced": self._offset is not None,
                "browser": self.info,
            },
            "analysis": analyse(timeline, now=timeline["ended_at"]),
            "timeline": timeline,
            "transcript": list(log.transcript),
            "messages": self._kept,
        }

    def finish(self) -> Path | None:
        """Write the session file next to the recording, with the engine's own log of the call."""
        if self._finished:
            return None
        self._finished = True
        if self._publisher is not None:
            self._publisher.cancel()
        self.call.channel.tap = None
        self.call.ctx.tool_watcher = None
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / "session.json").write_text(json.dumps(self.session(), indent=1, ensure_ascii=False, default=str), encoding="utf-8")
            for suffix in (".jsonl", ".txt"):
                source = self.call.settings.log_dir / f"{self.call.call_id}{suffix}"
                if source.exists():
                    shutil.copyfile(source, self.folder / f"call-log{suffix}")
        except OSError:
            return None
        return self.folder


def recording_file(settings: Settings, call_id: str, content_type: str) -> Path | None:
    """Where the browser's recording of that call belongs, or None if there is no such test run."""
    if not enabled(settings) or not CALL_ID.fullmatch(call_id):
        return None
    folders = [p for p in tests_dir(settings).glob(f"{call_id}_*") if p.is_dir()]
    if not folders:
        return None
    extension = RECORDING_TYPES.get(content_type.split(";")[0].strip().lower(), "wav")
    return folders[0] / f"recording.{extension}"


# ---------------------------------------------------------------------------
# Reading a timeline
# ---------------------------------------------------------------------------

_SENTENCE = re.compile(r"[^.!?]+[.!?]*")
# Words that give a lookup's answer: something found or not found, done, or a specific time.
_CLAIM = re.compile(
    r"\b(you(?:'re| are) (?:all set|booked|scheduled|confirmed|verified)"
    r"|i(?:'ve| have) (?:booked|scheduled|cancel+ed|moved|rescheduled|registered|found|got you|put you)"
    r"|i (?:found|see|booked|scheduled|cancel+ed|moved|rescheduled|don't see|do not see|couldn't find|could not find|can't find|cannot find)\b"
    r"|i(?:'m| am) not (?:finding|seeing)"
    r"|(?:is|are|it's|that's|you're) (?:booked|confirmed|cancel+ed|rescheduled|available|open|taken|all set)"
    r"|your (?:appointment|cleaning|visit|exam) is\b"
    r"|(?:we have|we've got|i have|i've got|there(?:'s| is| are)) (?:an? |some |two |three |no |nothing)?(?:opening|openings|availability|appointment|slot|spot|time|times)"
    r"|(?:earliest|next|first) (?:available|opening)"
    r"|\b\d{1,2}(?::\d{2})? ?(?:am|pm|a\.m\.|p\.m\.)"
    r"|\bat (?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)(?:[- ](?:thirty|fifteen|forty[- ]five|o'clock))?\b)",
    re.IGNORECASE,
)
# ...unless the sentence is only saying what she is about to do.
_NOT_YET = re.compile(
    r"\b(let me|i'll|i will|i'm going to|i am going to|one (?:moment|second|sec)|just a (?:moment|second|sec)|checking|looking|pulling|hold on|hang on"
    r"|bear with|give me|see (?:if|what|whether)|while i|so i can|before i)\b",
    re.IGNORECASE,
)


def states_a_result(text: str) -> list[str]:
    """The sentences in `text` that sound like a lookup's answer rather than a promise to look."""
    text = text.replace("\u2019", "'")
    found = []
    for sentence in _SENTENCE.findall(text):
        sentence = sentence.strip()
        if sentence and not sentence.endswith("?") and _CLAIM.search(sentence) and not _NOT_YET.search(sentence):
            found.append(sentence)
    return found


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p / 100
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _ms(seconds: float | None) -> int | None:
    return None if seconds is None else round(seconds * 1000)


def _closed(spans: list, until: float) -> list[tuple[float, float]]:
    """Sound intervals as (start, end); one still going is taken to run until `until`."""
    out = []
    for start, end in spans:
        end = until if end is None else end
        if end >= start:
            out.append((float(start), float(end)))
    return sorted(out)


def _merged(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for start, end in sorted(spans):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def _longest_gap(sounds: list[tuple[float, float]], lo: float, hi: float) -> float:
    """The longest stretch inside [lo, hi] that none of the (merged) sound intervals covers."""
    longest, cursor = 0.0, lo
    for start, end in sounds:
        if end <= lo:
            continue
        if start >= hi:
            break
        longest = max(longest, start - cursor)
        cursor = max(cursor, end)
    return max(longest, hi - cursor, 0.0)


def analyse(timeline: dict, now: float | None = None) -> dict:
    """Turns, lookups and silences from one call's timeline. Pure: the same input gives the same answer.

    A turn is: the caller spoke, then the receptionist's audio began. Its response time runs
    from the end of the caller's last sound to the start of that audio. Audio that begins while
    the caller is still making sound is an overlap, not an answer, and the turn stays open.
    """
    ended_at = timeline.get("ended_at")
    over = ended_at is not None
    horizon = ended_at if over else now
    if horizon is None:
        stamps = [t for span in timeline["caller"] + timeline["agent"] for t in span if t is not None]
        horizon = max(stamps, default=0.0)
    caller = _closed(timeline["caller"], horizon)
    agent = _closed(timeline["agent"], horizon)
    lookups = [t for t in timeline.get("tools", []) if t.get("lookup", True)]
    sounds = _merged(caller + agent)

    # -- turns -------------------------------------------------------------------
    turns: list[dict] = []
    boundary = float("-inf")  # caller speech from here on has not been answered yet
    overlaps = 0
    for a_start, _a_end in agent:
        speech = [c for c in caller if boundary <= c[0] < a_start]
        if not speech:
            continue  # nobody was waiting: the greeting, a check-in, the rest of a reply
        if speech[-1][1] > a_start:
            overlaps += 1  # she started while the caller was still making sound
            continue
        turns.append({"caller_start": speech[0][0], "eos": speech[-1][1], "first_audio": a_start, "overlaps": overlaps})
        boundary, overlaps = a_start, 0
    unanswered = [c for c in caller if c[0] >= boundary]
    if unanswered and unanswered[-1][1] < horizon:
        turns.append({"caller_start": unanswered[0][0], "eos": unanswered[-1][1], "first_audio": None, "overlaps": overlaps})

    windows: list[tuple[float, float]] = []  # from a lookup starting to its result being spoken
    for index, turn in enumerate(turns):
        eos, first = turn["eos"], turn["first_audio"]
        until = turns[index + 1]["caller_start"] if index + 1 < len(turns) else float("inf")
        turn["n"] = index + 1
        turn["response_ms"] = _ms(first - eos) if first is not None else None
        turn["waiting_ms"] = _ms(horizon - eos) if first is None else None
        turn["no_reply"] = first is None and over
        # The caller started while she was talking: how long until she went quiet.
        cut = next((a for a in agent if a[0] < turn["caller_start"] < a[1]), None)
        turn["barge_in_ms"] = _ms(cut[1] - turn["caller_start"]) if cut else None

        mine = [t for t in lookups if turn["caller_start"] <= t["start"] < until]
        turn["lookup"] = None
        turn["early_result"] = None
        if not mine:
            continue
        mine.sort(key=lambda t: t["start"])
        done = [t for t in mine if t["end"] is not None and not t["cancelled"]]
        running = any(t["end"] is None for t in mine)
        tool_start = mine[0]["start"]
        tool_end = max(t["end"] for t in done) if done and not running else None
        # Acknowledgment: audio that begins after the caller stops and before the lookup returns.
        acked = first is not None and (tool_end is None or first < tool_end)
        result_at, approximate = None, False
        if tool_end is not None:
            talking = any(a[0] < tool_end <= a[1] for a in agent)  # still mid-sentence when it returned
            following = next((a[0] for a in agent if a[0] >= tool_end), None)
            next_caller = next((c[0] for c in caller if c[0] > tool_end), None)
            if talking and (following is None or (next_caller is not None and following > next_caller)):
                result_at, approximate = tool_end, True  # she carried straight on: no earlier than this
            else:
                result_at, approximate = following, talking
        window_end = result_at if result_at is not None else (tool_end if tool_end is not None else horizon)
        windows.append((tool_start, max(window_end, tool_start)))
        silence_until = tool_end if tool_end is not None else horizon
        turn["lookup"] = {
            "tools": [{"name": t["name"], "ms": _ms(None if t["end"] is None else t["end"] - t["start"]), "ok": t["ok"], "cancelled": t["cancelled"]} for t in mine],
            "start": round(tool_start, 3),
            "end": None if tool_end is None else round(tool_end, 3),
            "running": running,
            "ack_ms": _ms(first - eos) if acked else None,
            "result_ms": _ms(result_at - eos) if result_at is not None else None,
            "result_after_tool_ms": _ms(result_at - tool_end) if result_at is not None else None,
            "result_approximate": approximate,
            # The longest stretch with nobody making sound: while the tool was running, and across
            # the whole wait (until the result was spoken, which is what the caller sits through).
            "longest_silence_ms": _ms(_longest_gap(sounds, tool_start, max(silence_until, tool_start))),
            "longest_silence_to_result_ms": _ms(_longest_gap(sounds, tool_start, max(window_end, tool_start))),
        }
        # Anything she said between the caller stopping and the first result arriving was said without it.
        first_tool = done[0] if done else None
        said = ""
        for piece in timeline.get("agent_text", []):
            if piece["t"] < eos - 0.2 or piece["t"] >= until:
                continue
            if first_tool is None:
                before = True
            elif first_tool.get("announced_seq") is not None:
                before = piece["seq"] < first_tool["announced_seq"]
            else:
                before = piece["t"] < first_tool["end"]
            if before:
                said += piece["text"]
        claims = states_a_result(said)
        if claims:
            turn["early_result"] = {"text": " ".join(claims), "before": (first_tool or mine[0])["name"]}

    # -- silences: nobody making sound ---------------------------------------------
    silences: list[dict] = []
    gaps = [(sounds[i][1], sounds[i + 1][0], False) for i in range(len(sounds) - 1)]
    if sounds and horizon > sounds[-1][1]:
        gaps.append((sounds[-1][1], horizon, True))
    for start, end, trailing in gaps:
        caller_last = max((c[1] for c in caller if c[1] <= start + 0.001), default=float("-inf"))
        agent_last = max((a[1] for a in agent if a[1] <= start + 0.001), default=float("-inf"))
        if any(lo < end and hi > start for lo, hi in windows):
            waiting_on = "lookup"
        elif caller_last >= agent_last:
            waiting_on = "agent"
        else:
            waiting_on = "caller"
        if trailing and over and waiting_on == "caller":
            continue  # the call ended while it was the caller's turn: not a silence anyone left
        ended_by = None if trailing else ("agent" if any(abs(a[0] - end) < 0.001 for a in agent) else "caller")
        silences.append({
            "start": round(start, 3),
            "end": round(end, 3),
            "ms": _ms(end - start),
            "waiting_on": waiting_on,  # "lookup" and "agent" are dead air; "caller" is the caller's own pause
            "ended_by": ended_by,
            "ongoing": trailing and not over,
            "flagged": end - start > SILENCE_FLAG_S,
        })  # fmt: skip

    dead_air = [s for s in silences if s["waiting_on"] != "caller"]
    responses = [t["response_ms"] for t in turns if t["response_ms"] is not None]
    ready_at = timeline.get("ready_at")
    first_agent = agent[0][0] if agent else None
    for turn in turns:
        for key in ("caller_start", "eos", "first_audio"):
            turn[key] = None if turn[key] is None else round(turn[key], 3)
    return {
        "turns": turns,
        "silences": silences,
        "summary": {
            "turns": len(turns),
            "responses_ms": responses,
            "response_p50_ms": _ms_value(percentile(responses, 50)),
            "response_p95_ms": _ms_value(percentile(responses, 95)),
            "greeting_ms": _ms(first_agent - ready_at) if first_agent is not None and ready_at is not None and first_agent >= ready_at else None,
            "longest_dead_air_ms": max((s["ms"] for s in dead_air), default=0),
            "dead_air_over_flag": sum(1 for s in dead_air if s["flagged"]),
            "longest_caller_pause_ms": max((s["ms"] for s in silences if s["waiting_on"] == "caller"), default=0),
            "early_results": sum(1 for t in turns if t["early_result"]),
            "no_reply": sum(1 for t in turns if t["no_reply"]),
        },
    }


def _ms_value(value: float | None) -> int | None:
    return None if value is None else round(value)
