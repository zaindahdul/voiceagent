"""Text utilities for speech: what to send to the voice, and what the caller actually heard.

Used by the cascade engine, where we own the path from model text to audio.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

# Written text -> speakable text lives in one module, receptionist/normalize.py.
# `speechify` is its older name here and stays as an alias.
from .normalize import digit_words, normalize, number_words, ordinal_words  # noqa: E402,F401

speechify = normalize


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


def repeats_tail(heard: str, said: str) -> bool:
    """True when `heard` is just the last few words of `said` over again.

    A streaming recogniser sometimes re-emits the end of an utterance it has already
    finalised ("...tomorrow then. Thanks." and then, a moment later, "Thanks.").
    """
    h, s = words(heard), words(said)
    return bool(h) and len(h) <= len(s) and s[-len(h) :] == h


_WORD = re.compile(r"[A-Za-z0-9'\u2019]+")


def split_said(text: str, said: list[str]) -> tuple[str, str]:
    """Split a growing transcript into the part that restates `said` and whatever follows it.

    A turn can be taken as finished before the transcriber closes its segment, so the
    transcriber goes on reporting words that are already being answered. It may also have
    changed its mind about them since ("1990" becomes "1995", "2 30" becomes "2:30"), so the
    split falls wherever the opening words match `said` best, within a few words of its length.
    Returns ("", text) when the transcript is not those words at all.
    """
    text = text.strip()
    if not said:
        return "", text
    spoken = words(text)
    target = len(said)
    best, best_score, best_shared = min(target, len(spoken)), float("-inf"), 0
    for cut in range(max(0, target - 3), min(len(spoken), target + 3) + 1):
        blocks = difflib.SequenceMatcher(None, said, spoken[:cut], autojunk=False).get_matching_blocks()
        shared = sum(block.size for block in blocks)
        # Most words in common wins; between equals, the split nearest the original length.
        score = shared - 0.5 * abs(cut - target)
        if score > best_score:
            best, best_score, best_shared = cut, score, shared
    if best_shared * 2 < target:
        return "", text
    found = list(_WORD.finditer(text))
    if best >= len(found):
        return text, ""
    cut = found[best].start()
    return text[:cut].strip(), text[cut:].strip()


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

    def key_at(self, char_index: int) -> object:
        """Which piece of the model's output the character at this offset in the voice stream came from."""
        for seg in self.segments:
            if seg.start <= char_index < seg.start + seg.length:
                return seg.key
        return None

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
