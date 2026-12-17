"""Text utilities for speech: what to send to the voice, and what the caller actually heard.

Used by the cascade engine, where we own the path from model text to audio.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Numbers as words (the low-latency TTS model does not normalize text itself)
# ---------------------------------------------------------------------------

_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
]  # fmt: skip
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_ORDINALS = {
    "one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
    "nine": "ninth", "twelve": "twelfth",
}  # fmt: skip


def number_words(n: int) -> str:
    if n < 0:
        return "minus " + number_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return f"{_ONES[hundreds]} hundred" + (f" {number_words(rest)}" if rest else "")
    if n < 1_000_000:
        thousands, rest = divmod(n, 1000)
        return f"{number_words(thousands)} thousand" + (f" {number_words(rest)}" if rest else "")
    return " ".join(_ONES[int(d)] for d in str(n))


def ordinal_words(n: int) -> str:
    words = number_words(n)
    head, sep, last = words.rpartition("-")
    if not sep:
        head, sep, last = words.rpartition(" ")
    if last in _ORDINALS:
        last = _ORDINALS[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last = last + "th"
    return f"{head}{sep}{last}"


def _pair_words(value: str) -> str:
    """Read a 4-digit number as two pairs: 2180 -> twenty-one eighty, 1988 -> nineteen eighty-eight."""
    first, second = int(value[:2]), int(value[2:])
    if second == 0:
        return f"{number_words(first)} hundred"
    if second < 10:
        return f"{number_words(first)} oh {number_words(second)}"
    return f"{number_words(first)} {number_words(second)}"


def _year_words(value: str) -> str:
    year = int(value)
    if 2000 <= year <= 2009:
        return "two thousand" + (f" {number_words(year - 2000)}" if year > 2000 else "")
    return _pair_words(value)


def _digit_words(value: str) -> str:
    return " ".join(_ONES[int(d)] for d in value)


def _time_words(hour: int, minute: int, suffix: str) -> str:
    if not suffix and (hour > 12 or hour == 0):  # 24-hour clock
        suffix = "PM" if hour >= 12 else "AM"
        hour = hour % 12 or 12
    hour_words = number_words(hour)
    if minute == 0:
        return f"{hour_words} {suffix}".strip() if suffix else f"{hour_words} o'clock"
    minute_words = f"oh {number_words(minute)}" if minute < 10 else number_words(minute)
    return f"{hour_words} {minute_words} {suffix}".strip()


_EMOJI = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0000FE0F\U0000200D]")
_TAG = re.compile(r"</?[A-Za-z_][^<>]{0,80}>")
# Reasoning or system markup must never be voiced, contents included.
_HIDDEN_BLOCK = re.compile(r"<(thinking|reasoning|system|scratchpad)\b[^>]*>.*?(</\1>|$)", re.S | re.I)
_BRACKETED = re.compile(r"\[[^\[\]]{0,80}\]")
_STREET = r"(?:Street|St\b|Avenue|Ave\b|Road|Rd\b|Boulevard|Blvd\b|Drive|Way|Lane|Place)"


def speechify(text: str) -> str:
    """Turn model text into something a TTS voice reads the way a person would say it."""
    t = _HIDDEN_BLOCK.sub(" ", text)
    t = _TAG.sub(" ", t)
    t = _BRACKETED.sub(" ", t)
    t = _EMOJI.sub("", t)
    t = re.sub(r"[*_`#~|]+", "", t)
    t = re.sub(r"(?m)^\s*[-\u2022]\s+", "", t)
    t = re.sub(r"\s*\u2014\s*", ", ", t)
    t = re.sub(r"(?<=\d)\s*\u2013\s*(?=\d)", " to ", t).replace("\u2013", ", ").replace("&", " and ")
    t = re.sub(r"\bDr\.\s*", "Doctor ", t)
    t = re.sub(r"\b([ap])\.m\.?", lambda m: m[1].upper() + "M", t, flags=re.I)
    # Clock times: 2:30 PM, 14:05, 10 AM
    t = re.sub(
        r"\b(\d{1,2}):(\d{2})(?:\s*([AaPp][Mm])\b)?",
        lambda m: _time_words(int(m[1]), int(m[2]), (m[3] or "").upper()),
        t,
    )
    t = re.sub(r"\b(\d{1,2})\s*([AaPp][Mm])\b", lambda m: f"{number_words(int(m[1]))} {m[2].upper()}", t)
    # Money
    t = re.sub(
        r"\$(\d{1,6})(?:\.(\d{2}))?",
        lambda m: f"{number_words(int(m[1]))} dollars" + (f" and {number_words(int(m[2]))} cents" if m[2] and int(m[2]) else ""),
        t,
    )
    t = re.sub(r"(\d)\s*%", r"\1 percent", t)
    # Phone numbers, then the emergency number
    t = re.sub(
        r"\(?\b(\d{3})\)?[-.\s]\s?(\d{3})[-.\s](\d{4})\b",
        lambda m: f"{_digit_words(m[1])}, {_digit_words(m[2])}, {_digit_words(m[3])}",
        t,
    )
    t = re.sub(r"\b911\b", "nine one one", t)
    # Ordinals, street numbers, years, then any remaining numbers
    t = re.sub(r"\b(\d{1,3})(?:st|nd|rd|th)\b", lambda m: ordinal_words(int(m[1])), t)
    t = re.sub(rf"\b(\d{{4}})(?=\s+(?:[A-Z][a-z]+\s+){{1,2}}{_STREET})", lambda m: _pair_words(m[1]), t)
    t = re.sub(r"\b((?:19|20)\d{2})\b", lambda m: _year_words(m[1]), t)
    t = re.sub(r"\b(\d{1,4})\.(\d{1,3})\b", lambda m: f"{number_words(int(m[1]))} point {_digit_words(m[2])}", t)
    t = re.sub(r"\b\d{5,}\b", lambda m: _digit_words(m[0]), t)
    t = re.sub(r"\b\d{1,4}\b", lambda m: number_words(int(m[0])), t)
    t = re.sub(r"\s+([,.!?;:])", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------------------
# Streaming sentence splitter
# ---------------------------------------------------------------------------

_ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "st", "vs", "etc", "no", "jr", "sr", "a.m", "p.m", "e.g", "i.e", "approx"}
_BOUNDARY = re.compile(r"([.!?\u2026]+[\"')\]]*)(\s+)|(\n+)")


class SentenceChunker:
    """Collects streamed text and releases it a sentence at a time.

    Sentence-sized pieces are what the TTS model voices best, and the first one is
    what the caller is waiting to hear, so a sentence is released the moment the
    text after it starts arriving.
    """

    def __init__(self, max_chars: int = 240) -> None:
        self._buf = ""
        self._max = max_chars

    def feed(self, text: str) -> list[str]:
        self._buf += text
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            piece, self._buf = self._buf[:cut].strip(), self._buf[cut:]
            if piece:
                out.append(piece)
        return out

    def flush(self) -> str:
        piece, self._buf = self._buf.strip(), ""
        return piece

    def _find_cut(self) -> int | None:
        for match in _BOUNDARY.finditer(self._buf):
            if match.group(3) is not None:  # newline
                return match.end()
            if match.group(1).startswith(".") and len(match.group(1)) == 1:
                before = self._buf[: match.start()]
                word = re.search(r"([A-Za-z.]+)$", before)
                token = word.group(1).lower() if word else ""
                if token in _ABBREVIATIONS or (len(token) == 1 and token.isalpha()):
                    continue
                if re.search(r"\d$", before) and self._buf[match.end() : match.end() + 1].isdigit():
                    continue
            return match.end()
        if len(self._buf) > self._max:
            window = self._buf[: self._max]
            cut = max(window.rfind(", "), window.rfind("; "), window.rfind(": "))
            if cut > self._max // 3:
                return cut + 2
            cut = window.rfind(" ")
            return cut + 1 if cut > 0 else self._max
        return None


# ---------------------------------------------------------------------------
# Comparing and classifying what was heard
# ---------------------------------------------------------------------------


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("\u2019", "'"))


def norm_key(text: str) -> str:
    """Punctuation- and case-insensitive key for 'is this the same utterance?'."""
    return "".join(re.findall(r"[a-z0-9]+", text.lower()))


_BACKCHANNELS = {
    "mm", "mmm", "mhm", "mmhm", "mmhmm", "hmm", "hm", "hmmm", "uh", "uhh", "um", "umm", "uhhuh", "uhuh",
    "huh", "ah", "ahh", "oh", "ooh", "eh", "er",
}  # fmt: skip


def is_backchannel(text: str) -> bool:
    """True for listening noises ("mm-hmm", "uh huh") that should not stop the agent."""
    tokens = [re.sub(r"[^a-z]", "", w) for w in words(text)]
    tokens = [t for t in tokens if t]
    return bool(tokens) and all(t in _BACKCHANNELS for t in tokens)


def looks_like_echo(heard: str, agent_text: str) -> bool:
    """True when `heard` is just a run of the agent's own recent words.

    On open speakers some of the agent's voice can leak back into the microphone
    and be transcribed. Treating that as an interruption makes the agent cut
    itself off, so a transcript that is wholly contained in what the agent is
    saying is ignored.
    """
    h, a = words(heard), words(agent_text)
    if not h or len(h) > len(a):
        return False
    n = len(h)
    return any(a[i : i + n] == h for i in range(len(a) - n + 1))


_WAIT_PHRASES = re.compile(
    r"\b(hold on|hang on|one (sec|second|moment|minute)|just a (sec|second|moment|minute)|"
    r"give me a (sec|second|moment|minute)|bear with me|let me (check|look|find|grab|get|see|think|pull)|"
    r"i need to (check|look|find|grab|get)|wait a (sec|second|moment|minute))\b",
    re.I,
)


def asks_for_time(text: str) -> bool:
    """The caller asked us to wait ("hold on, let me grab my calendar")."""
    return bool(_WAIT_PHRASES.search(text))


# ---------------------------------------------------------------------------
# What did the caller actually hear?
# ---------------------------------------------------------------------------


@dataclass
class _Segment:
    key: object  # which piece of the model's output this came from
    raw: str  # the text as the model wrote it
    length: int  # characters sent to the TTS for it
    start: int  # offset of its first character in the TTS stream


@dataclass
class SpokenTracker:
    """Maps "the caller heard N milliseconds" back onto the text the model wrote.

    When the caller interrupts, the conversation history must record only what was
    actually played, or the model will later believe it said things it never did.
    ElevenLabs returns per-character timings with the audio; we use them when
    present and fall back to proportional estimation when not.
    """

    segments: list[_Segment] = field(default_factory=list)
    char_starts_ms: list[float] = field(default_factory=list)
    audio_ms: float = 0.0
    _sent_chars: int = 0

    def add_segment(self, key: object, raw: str, sent_text: str) -> None:
        self.segments.append(_Segment(key, raw, len(sent_text), self._sent_chars))
        self._sent_chars += len(sent_text)

    def add_audio(self, duration_ms: float, char_starts_ms: list[float] | None = None) -> None:
        if char_starts_ms:
            self.char_starts_ms.extend(char_starts_ms)
        self.audio_ms += duration_ms

    @property
    def total_chars(self) -> int:
        return self._sent_chars

    def chars_heard(self, played_ms: float) -> int:
        if played_ms <= 0 or self._sent_chars == 0:
            return 0
        if played_ms >= self.audio_ms > 0 and len(self.char_starts_ms) >= self._sent_chars:
            return self._sent_chars
        if self.char_starts_ms:
            heard = sum(1 for start in self.char_starts_ms if start <= played_ms)
            if heard < len(self.char_starts_ms) or self.audio_ms <= 0:
                return min(heard, self._sent_chars)
            # Played past everything we have timings for: estimate the remainder.
        if self.audio_ms <= 0:
            return 0
        timed = len(self.char_starts_ms)
        fraction = min(1.0, played_ms / self.audio_ms)
        return max(min(timed, self._sent_chars), min(self._sent_chars, int(self._sent_chars * fraction)))

    def heard(self, played_ms: float) -> list[tuple[object, str]]:
        """(key, text) for each piece that was at least partly heard, in order."""
        budget = self.chars_heard(played_ms)
        out: list[tuple[object, str]] = []
        for seg in self.segments:
            if budget >= seg.start + seg.length:
                out.append((seg.key, seg.raw))
            elif budget > seg.start and seg.length > 0:
                fraction = (budget - seg.start) / seg.length
                partial = _leading_words(seg.raw, fraction)
                if partial:
                    out.append((seg.key, partial))
                break
            else:
                break
        return out

    def heard_text(self, played_ms: float) -> str:
        return " ".join(text for _, text in self.heard(played_ms)).strip()


def _leading_words(raw: str, fraction: float) -> str:
    """The whole words that fit in the first `fraction` of `raw`."""
    limit = len(raw) * max(0.0, min(1.0, fraction))
    kept: list[str] = []
    position = 0
    for token in raw.split():
        position = raw.index(token, position) + len(token)
        if position > limit + 0.5:
            break
        kept.append(token)
    return " ".join(kept)
