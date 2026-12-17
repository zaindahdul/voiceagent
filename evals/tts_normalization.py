"""Does the voice say written text so that it is heard correctly?

Each case is a written sentence with a number, a date, an address or a unit symbol in it.
The ElevenLabs voice the app uses speaks it twice, once exactly as written and once after
receptionist.normalize.normalize(), and each recording is played to two listeners:

    live     GPT-Live's own speech recognition (what the main engine hears with)
    scribe   ElevenLabs Scribe (what the cascade engine hears with)

A rendering passes with a listener when the transcript carries what the sentence means
(the digits, the month, the unit as a word, the parts of the address, in order) and none
of the things that must not be voiced (a symbol's name, "https"). Comparing "as written" with "normalized" shows what the
preprocessing step buys, case by case.

    python evals/tts_normalization.py                 # every case, both listeners
    python evals/tts_normalization.py --ear scribe    # one listener
    python evals/tts_normalization.py --only date

Needs ELEVENLABS_API_KEY, plus OPENAI_API_KEY for the live listener. Results go to
evals/out/tts/.
"""

from __future__ import annotations

import argparse
import array
import asyncio
import base64
import json
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from receptionist.config import get_settings  # noqa: E402
from receptionist.engines.stt import ScribeSTT  # noqa: E402
from receptionist.normalize import normalize  # noqa: E402

TTS_RATE = 24000
FRAME_MS = 20


@dataclass
class Case:
    kind: str
    written: str
    expect: list[str]  # tokens that must be heard, in order (see spoken_tokens)
    never: list[str] = field(default_factory=list)  # words that must not be heard


CASES = [
    Case("phone", "My number is 415-555-0158.", ["4155550158"]),
    Case("phone", "You can reach the office at (415) 555-0142.", ["4155550142"]),
    Case("phone", "The best number is 555-0147.", ["5550147"]),
    Case("date", "It's November 2, 1975.", ["november", "21975"]),
    Case("date", "My date of birth is 11/2/1975.", ["november", "21975"]),
    Case("date", "I was born on 1988-03-14.", ["march", "141988"]),
    Case("date", "September 9, 1969.", ["september", "91969"]),
    Case("date", "Could you do Tue, Dec 22nd instead?", ["tuesday", "december", "22"]),
    Case("time", "Is 2:30 PM open, or maybe 10:05 AM?", ["230", "1005"]),
    Case("large number", "We sent 1,250,000 reminders last year.", ["1250000"]),
    Case("large number", "The balance on the account is 12,480.", ["12480"]),
    Case("large number", "There were 3,402 visits and 118,950 calls.", ["3402", "118950"]),
    Case("email", "Please email front.desk@willowcreekdental.com for the forms.", ["front", "desk", "willowcreekdental", "com"]),
    Case("email", "My address is amara.okonkwo95@gmail.com.", ["amara", "okonkwo", "95", "gmail", "com"]),
    Case("url", "The forms are at https://www.willowcreekdental.com/new-patients.", ["willowcreekdental", "com", "new", "patients"], never=["https", "www"]),
    Case("url", "You can pay at willowcreekdental.com/billing.", ["willowcreekdental", "com", "billing"]),
    Case("unit symbol", "The exam is $129 and the plan is $39.50 a month.", ["129", "dollars", "39", "dollars", "50", "cents"], never=["sign"]),
    Case("unit symbol", "It is 40% off, and it was 72\u00b0F outside.", ["40", "percent", "72", "degrees", "fahrenheit"], never=["sign", "symbol"]),
    Case("unit symbol", "The usual amount is 500mg, and we are in suite #3.", ["500", "milligrams", "number", "3"], never=["hashtag", "sign", "mg"]),
    Case("mixed", "Amara Okonkwo, born 6/2/1995, phone 415-555-0199, owes $129.", ["june", "21995", "4155550199", "129", "dollars"]),
]


# ---------------------------------------------------------------------------
# Comparing what was meant with what was heard
# ---------------------------------------------------------------------------

_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_UNITS["oh"] = 0
_TENS = {w: (i + 2) * 10 for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_SCALES = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}
_ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17,
    "eighteenth": 18, "nineteenth": 19, "twentieth": 20, "thirtieth": 30, "fortieth": 40, "fiftieth": 50,
}  # fmt: skip
_SAID_FOR_SYMBOLS = {"dot", "at", "slash", "dash", "hyphen", "underscore", "point", "colon", "period"}


def spoken_tokens(text: str) -> list[str]:
    """A transcript reduced to what it means: words, and each run of numbers as one digit string.

    "November second, nineteen seventy-five", "November 2nd, 1975" and "November 2 1975" all
    become ["november", "21975"]; "four one five, five five five" and "415-555" both ["415555"].
    Words that only stand for punctuation in an address ("dot", "at", "slash") are dropped.
    """
    text = text.lower().replace("\u2019", "'")
    text = re.sub(r"\$\s?(\d[\d,]*)\.(\d{2})\b", r"\1 dollars \2 cents", text)
    text = re.sub(r"\$\s?(\d[\d,]*(?:\.\d+)?)", r"\1 dollars", text)
    text = re.sub(r"(\d)\s?%", r"\1 percent", text)
    text = re.sub(r"(\d)\s?\u00b0\s?f\b", r"\1 degrees fahrenheit", text)
    text = re.sub(r"(\d)\s?mg\b", r"\1 milligrams", text)
    text = re.sub(r"#\s?(\d)", r"number \1", text)
    text = re.sub(r"(\d)(?:st|nd|rd|th)\b", r"\1", text)
    text = re.sub(r"(?<=\d)[,.:/\-](?=\d)", "", text)  # 1,250,000  2:30  11/2/1975  415-555-0158
    raw = re.findall(r"[a-z']+|\d+", text.replace("-", " "))
    out: list[str] = []
    run = ""  # digits of the numbers heard since the last ordinary word
    total = group = 0
    open_group = False  # a number phrase is being built ("two hundred fifty ...")
    last = ""  # kind of the previous number word

    def close() -> None:
        nonlocal run, total, group, open_group, last
        if open_group:
            run += str(total + group)
        total = group = 0
        open_group, last = False, ""

    def flush() -> None:
        nonlocal run
        close()
        if run:
            out.append(run)
            run = ""

    for i, word in enumerate(raw):
        if word.isdigit():
            close()
            run += word
        elif word in ("zero", "oh"):
            if word == "oh" and not (run or open_group):  # "oh, sure"
                flush()
                out.append(word)
                continue
            close()
            run += "0"
        elif word in _UNITS or word in _ORDINALS and _ORDINALS[word] < 20:
            value = _UNITS.get(word, _ORDINALS.get(word, 0))
            fits = last in ("tens", "hundred", "scale") if value < 10 else last in ("hundred", "scale")
            if open_group and not fits:
                close()
            group += value
            open_group, last = True, "unit" if value < 10 else "teen"
        elif word in _TENS or word in _ORDINALS:
            if open_group and last not in ("hundred", "scale"):
                close()
            group += _TENS.get(word, _ORDINALS.get(word, 0))
            open_group, last = True, "tens"
        elif word == "hundred" and open_group and last in ("unit", "teen", "tens"):
            group *= 100
            last = "hundred"
        elif word in _SCALES and open_group:
            total += group * _SCALES[word]
            group, last = 0, "scale"
        elif word == "and" and open_group and i + 1 < len(raw) and (raw[i + 1] in _UNITS or raw[i + 1] in _TENS):
            continue  # "one hundred and five"
        elif word in _SAID_FOR_SYMBOLS:
            close()
        else:
            flush()
            out.append(word)
    flush()
    return out


def verdict(case: Case, heard: str) -> tuple[bool, str]:
    tokens = spoken_tokens(heard)
    joined = "".join(tokens)
    position, missing = 0, []
    for wanted in case.expect:
        # A token, or (for an address the listener wrote as one word) a stretch of the joined text.
        if wanted in tokens[position:]:
            position = tokens.index(wanted, position) + 1
        elif wanted not in joined:
            missing.append(wanted)
    voiced = [word for word in case.never if word in tokens]
    if missing or voiced:
        return False, "; ".join(filter(None, [f"missing {', '.join(missing)}" if missing else "", f"voiced {', '.join(voiced)}" if voiced else ""]))
    return True, ""


# ---------------------------------------------------------------------------
# The voice
# ---------------------------------------------------------------------------


def samples_of(pcm: bytes) -> array.array:
    out = array.array("h")
    out.frombytes(pcm[: len(pcm) // 2 * 2])
    return out


def resample(pcm: bytes, source: int, target: int) -> bytes:
    if source == target:
        return pcm
    samples, step = samples_of(pcm), source / target
    return array.array("h", (samples[min(len(samples) - 1, int(i * step))] for i in range(int(len(samples) / step)))).tobytes()


async def speak(settings: Any, text: str) -> tuple[bytes, float]:
    """The app's ElevenLabs voice reading `text`. Returns 24 kHz audio and the time to its first byte."""
    from voice_calls import CallerVoice

    voice = CallerVoice(settings, TTS_RATE)
    started = time.perf_counter()
    stream = await voice.open()
    await stream.send_text(text, flush=True)
    await stream.finish()
    audio, first = bytearray(), 0.0
    async for chunk in stream.chunks():
        first = first or time.perf_counter() - started
        audio += chunk.audio
    await voice.close()
    return bytes(audio), first


# ---------------------------------------------------------------------------
# The listeners
# ---------------------------------------------------------------------------


class LiveEar:
    """GPT-Live's speech recognition, fed in real time over the Live WebSocket."""

    name, rate = "live", 24000

    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self.heard: list[tuple[float, str]] = []
        self._outgoing = bytearray()
        self._noise = random.Random(3)
        self._tasks: list[asyncio.Task] = []
        self.error = ""

    async def __aenter__(self) -> "LiveEar":
        from openai import AsyncOpenAI

        self._manager = AsyncOpenAI(api_key=self.settings.openai_api_key, max_retries=0).live.connect(max_retries=0)
        self.conn = await self._manager.__aenter__()
        await self.conn.session.start(
            session={
                "model": self.settings.live_model,
                "audio": {"format": {"type": "audio/pcm", "rate": self.rate}},
                "instructions": "This line is a speech-recognition test. Do not speak. Stay silent whatever you hear.",
            }
        )
        while True:
            event = json.loads(await asyncio.wait_for(self.conn.recv_bytes(), timeout=15))
            if event.get("type") == "session.started":
                break
            if event.get("type") == "error":
                raise RuntimeError((event.get("error") or {}).get("message") or "the Live session did not start")
        self._tasks = [asyncio.ensure_future(self._feed()), asyncio.ensure_future(self._read())]
        return self

    async def __aexit__(self, *exc: Any) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        try:
            await self.conn.send({"type": "session.close"})
            await asyncio.wait_for(self._manager.__aexit__(None, None, None), timeout=5)
        except Exception:
            pass

    async def _feed(self) -> None:
        size = self.rate * 2 * FRAME_MS // 1000
        started, sent = time.perf_counter(), 0
        while True:
            if self._outgoing:
                frame = bytes(self._outgoing[:size]).ljust(size, b"\0")
                del self._outgoing[:size]
            else:
                frame = array.array("h", (self._noise.randint(-6, 6) for _ in range(size // 2))).tobytes()
            await self.conn.send({"type": "session.input_audio.append", "audio": base64.b64encode(frame).decode()})
            sent += 1
            await asyncio.sleep(max(0.0, started + sent * FRAME_MS / 1000 - time.perf_counter()))

    async def _read(self) -> None:
        try:
            while True:
                event = json.loads(await self.conn.recv_bytes())
                if event.get("type") == "session.input_transcript.delta":
                    self.heard.append((time.perf_counter(), event.get("delta") or ""))
                elif event.get("type") == "error":
                    self.error = (event.get("error") or {}).get("message") or "error"
        except asyncio.CancelledError:
            raise
        except Exception as err:
            self.error = f"{type(err).__name__}: {err}"

    async def hear(self, pcm: bytes) -> str:
        mark = len(self.heard)
        self._outgoing += pcm
        while self._outgoing:
            await asyncio.sleep(0.05)
        ended = time.perf_counter()
        while time.perf_counter() - ended < 8:  # the transcript trails the audio by about a second
            last = self.heard[-1][0] if len(self.heard) > mark else ended
            if time.perf_counter() - ended > 1.6 and time.perf_counter() - last > 1.2:
                break
            await asyncio.sleep(0.05)
        return "".join(delta for _, delta in self.heard[mark:]).strip()


class ScribeEar:
    """ElevenLabs Scribe, through the app's own speech-to-text client."""

    name, rate = "scribe", 16000

    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self.committed: list[str] = []
        self.partial = ""
        self.last_event = 0.0
        self.error = ""

    async def _on_event(self, event: Any) -> None:
        self.last_event = time.perf_counter()
        if event.kind == "committed" and event.text.strip():
            self.committed.append(event.text.strip())
            self.partial = ""
        elif event.kind in ("partial", "eager_eot", "turn_resumed") and event.text.strip():
            self.partial = event.text.strip()
        elif event.kind == "error":
            self.error = event.message

    async def __aenter__(self) -> "ScribeEar":
        self.stt = ScribeSTT(self.settings, self._on_event)
        await self.stt.start()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.stt.close()

    async def hear(self, pcm: bytes) -> str:
        self.committed, self.partial = [], ""
        size = self.rate * 2 * 80 // 1000
        silence = b"\0" * size
        started, sent = time.perf_counter(), 0
        audio = pcm + b"\0" * (-len(pcm) % size)
        ended = None
        while True:
            if sent * size < len(audio):
                frame = audio[sent * size : (sent + 1) * size]
            else:
                ended = ended or time.perf_counter()
                frame = silence  # keep the line open so the end of the turn is detected
                quiet = time.perf_counter() - max(self.last_event, ended)
                if (self.committed and not self.partial and quiet > 1.0) or time.perf_counter() - ended > 7:
                    break
            await self.stt.send_audio(frame)
            sent += 1
            await asyncio.sleep(max(0.0, started + sent * 0.08 - time.perf_counter()))
        return " ".join(self.committed + ([self.partial] if self.partial else []))


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ear", choices=("live", "scribe", "both"), default="both")
    parser.add_argument("--only", help="run one kind of case (phone, date, time, 'large number', email, url, 'unit symbol', mixed)")
    args = parser.parse_args()
    settings = get_settings()
    cases = [c for c in CASES if not args.only or c.kind == args.only]
    if not cases:
        print("No such kind. Choices:", ", ".join(dict.fromkeys(c.kind for c in CASES)))
        return 2

    # How long the preprocessing step itself takes, on these sentences.
    rounds = 2000
    started = time.perf_counter()
    for _ in range(rounds):
        for case in cases:
            normalize(case.written)
    micros = (time.perf_counter() - started) / (rounds * len(cases)) * 1e6

    ears: list[Any] = []
    if args.ear in ("live", "both"):
        ears.append(LiveEar(settings))
    if args.ear in ("scribe", "both"):
        ears.append(ScribeEar(settings))
    for ear in ears:
        await ear.__aenter__()

    rows = []
    stopped = ""
    try:
        for case in cases:
            row = {"kind": case.kind, "written": case.written, "normalized": normalize(case.written), "expect": case.expect, "never": case.never, "renderings": {}}
            print(f"\n[{case.kind}] {case.written}\n   normalized: {row['normalized']}", flush=True)
            for label, text in (("as written", case.written), ("normalized", row["normalized"])):
                try:
                    audio, first_byte = await speak(settings, text)
                except Exception as err:  # most often the voice account's quota
                    stopped = f"Stopped after {len(rows)} of {len(cases)} sentences: {err}"
                    print("\n" + stopped, flush=True)
                    break
                heard = await asyncio.gather(*(ear.hear(resample(audio, TTS_RATE, ear.rate)) for ear in ears))
                row["renderings"][label] = {"tts_first_byte_ms": round(first_byte * 1000), "audio_ms": round(len(audio) / 48), "ears": {}}
                for ear, text_heard in zip(ears, heard):
                    ok, why = verdict(case, text_heard)
                    row["renderings"][label]["ears"][ear.name] = {"heard": text_heard, "ok": ok, "why": why}
                    print(f"   {label:<11} {ear.name:<6} {'ok  ' if ok else 'FAIL'} heard: {text_heard!r}{'   <- ' + why if why else ''}", flush=True)
            if stopped:
                break
            rows.append(row)
    finally:
        for ear in ears:
            await ear.__aexit__(None, None, None)

    names = [ear.name for ear in ears]
    kinds = list(dict.fromkeys(r["kind"] for r in rows))

    def passed(label: str, ear: str, kind: str | None = None) -> str:
        chosen = [r for r in rows if kind is None or r["kind"] == kind]
        return f"{sum(r['renderings'][label]['ears'][ear]['ok'] for r in chosen)}/{len(chosen)}"

    lines = [
        f"Voice: ElevenLabs `{settings.eleven_tts_model}`. {len(rows)} sentences, each spoken as written and after normalize(), "
        f"each heard by {' and '.join(names)}.",
        "",
        f"normalize() took {micros:.0f} microseconds per sentence on these cases.",
        "",
        "| Kind | " + " | ".join(f"{ear}: as written | {ear}: normalized" for ear in names) + " |",
        "|---|" + "---|---|" * len(names),
    ]
    for kind in kinds + [None]:
        cells = " | ".join(f"{passed('as written', ear, kind)} | {passed('normalized', ear, kind)}" for ear in names)
        lines.append(f"| {kind or '**all**'} | {cells} |")
    failures = [
        f"- [{r['kind']}] {label}, {ear}: \"{r['written']}\" heard as \"{r['renderings'][label]['ears'][ear]['heard']}\" ({r['renderings'][label]['ears'][ear]['why']})"
        for r in rows for label in ("as written", "normalized") for ear in names if not r["renderings"][label]["ears"][ear]["ok"]
    ]
    if failures:
        lines += ["", "What was misheard:", "", *failures]
    if stopped:
        lines += ["", stopped]
    errors = [f"- {ear.name}: {ear.error}" for ear in ears if ear.error]
    if errors:
        lines += ["", "Listener errors:", "", *errors]
    out_dir = ROOT / "evals" / "out" / "tts"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "normalization.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "normalization.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines) + f"\n\nDetail is in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(asyncio.run(main()))
