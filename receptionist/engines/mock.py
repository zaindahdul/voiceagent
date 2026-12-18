"""Stand-ins for the paid providers.

They make the whole cascade engine runnable with no API keys: the test-suite
drives them directly to exercise turn-taking, and `MOCK=1` lets you click through
the browser UI (you will hear beeps instead of a voice).
"""

from __future__ import annotations

import array
import asyncio
import math
from typing import AsyncIterator, Callable

from .brain import TextDelta, ToolStart, TurnDone
from .stt import STTEvent, STTListener
from .tts import SAMPLE_RATE, TTSChunk

# What the pretend caller "says", in order, each time the microphone hears something.
DEMO_CALLER_LINES = [
    "Hi, I'd like to book a cleaning.",
    "Sarah Chen, March fourteenth nineteen eighty-eight.",
    "The first one works.",
    "No, that's everything. Thanks, bye.",
]


class MockSTT:
    profile_name = "mock"

    def __init__(self, on_event: STTListener, lines: list[str] | None = None) -> None:
        self._on_event = on_event
        self._lines = list(lines or DEMO_CALLER_LINES)
        self._next = 0
        self.audio_bytes = 0
        self.keyterms: list[str] = []
        self.closed = False

    async def start(self) -> None:
        await self._on_event(STTEvent("ready", message="mock"))

    async def send_audio(self, pcm: bytes) -> None:
        self.audio_bytes += len(pcm)

    async def set_keyterms(self, terms: list[str]) -> None:
        self.keyterms = list(terms)

    async def close(self) -> None:
        self.closed = True

    # -- test / demo controls ------------------------------------------------
    async def emit(self, kind: str, text: str = "", prob: float | None = None) -> None:
        await self._on_event(STTEvent(kind, text, prob))

    async def say(self, text: str, *, eager: bool = True) -> None:
        """A complete caller utterance: growing partials, then end-of-turn."""
        spoken = ""
        for word in text.split():
            spoken = f"{spoken} {word}".strip()
            await self.emit("partial", spoken, 0.1)
        if eager:
            await self.emit("eager_eot", text, 0.65)
        await self.emit("committed", text)

    async def demo_utterance(self) -> None:
        """Browser demo: pretend the sound the microphone just heard was the next scripted line."""
        if self._next < len(self._lines):
            line = self._lines[self._next]
            self._next += 1
            await self.say(line)


Script = Callable[[list[dict]], tuple[str, list[dict]]]


def _last_user_text(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message["role"] != "user":
            continue
        content = message["content"]
        if isinstance(content, str):
            return content
        texts = [b.get("text", "") for b in content if b.get("type") == "text"]
        if texts:
            return texts[-1]
    return ""


def demo_script(messages: list[dict]) -> tuple[str, list[dict]]:
    """A tiny scripted receptionist, just enough to exercise speech, tools and hang-up."""
    last = messages[-1]
    if last["role"] == "system":
        return "Are you still there?", []
    if last["role"] == "user" and not isinstance(last["content"], str) and any(
        b.get("type") == "tool_result" for b in last["content"]
    ) and not any(b.get("type") == "text" for b in last["content"]):
        return "Okay, I found that for you. What would you like to do next?", []
    heard = _last_user_text(messages).lower()
    if "bye" in heard:
        return "Thanks for calling. Take care!", [{"type": "tool_use", "id": "mock_end", "name": "end_call", "input": {"reason": "caller finished"}}]
    if "book" in heard or "cleaning" in heard:
        return "Sure, one second.", [
            {"type": "tool_use", "id": f"mock_{len(messages)}", "name": "find_open_slots", "input": {"appointment_type": "cleaning"}}
        ]
    return f"You said: {heard.strip() or 'nothing'}. How else can I help?", []


class MockBrain:
    def __init__(self, script: Script | None = None, *, first_token_delay: float = 0.0, word_delay: float = 0.0, tool_delay: float = 0.0) -> None:
        self.script = script or demo_script
        self.first_token_delay = first_token_delay
        self.word_delay = word_delay
        self.tool_delay = tool_delay  # how long a tool call takes to write, after it has begun
        self.calls: list[list[dict]] = []
        self.prewarmed = False
        self.system_notes_supported = True

    async def stream(self, *, system: list[dict], messages: list[dict], tools: list[dict]) -> AsyncIterator[TextDelta | ToolStart | TurnDone]:
        self.calls.append(messages)
        text, tool_uses = self.script(messages)
        if self.first_token_delay:
            await asyncio.sleep(self.first_token_delay)
        pieces = text.split(" ") if text else []
        for index, word in enumerate(pieces):
            yield TextDelta(word + (" " if index < len(pieces) - 1 else ""))
            if self.word_delay:
                await asyncio.sleep(self.word_delay)
        for use in tool_uses:
            yield ToolStart(use["name"])
            if self.tool_delay:
                await asyncio.sleep(self.tool_delay)
        blocks: list[dict] = []
        if text:
            blocks.append({"type": "text", "text": text})
        blocks.extend(tool_uses)
        yield TurnDone(blocks=blocks, stop_reason="tool_use" if tool_uses else "end_turn", ttft_ms=self.first_token_delay * 1000)

    async def prewarm(self, *, system: list[dict], tools: list[dict]) -> None:
        self.prewarmed = True


def _beeps(text: str, ms_per_char: float) -> bytes:
    """A soft tone per word, so the mock 'voice' has a speech-like rhythm."""
    samples = array.array("h")
    for word in text.split(" "):
        count = int(SAMPLE_RATE * (len(word) + 1) * ms_per_char / 1000)
        voiced = int(count * 0.8)
        frequency = 260 + (sum(map(ord, word)) % 5) * 35
        for i in range(count):
            if i < voiced:
                envelope = min(1.0, i / 240, (voiced - i) / 240)
                samples.append(int(5200 * envelope * math.sin(2 * math.pi * frequency * i / SAMPLE_RATE)))
            else:
                samples.append(0)
    return samples.tobytes()


class MockTTSStream:
    def __init__(self, ms_per_char: float, first_byte_delay: float) -> None:
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._ms_per_char = ms_per_char
        self._delay = first_byte_delay
        self._audio_ms = 0.0
        self.texts: list[str] = []
        self.finished = False
        self.aborted = False

    async def send_text(self, text: str, flush: bool = False) -> None:
        if self.aborted or not text.strip():
            return
        self.texts.append(text)
        self._queue.put_nowait(text)

    async def finish(self) -> None:
        self.finished = True
        self._queue.put_nowait(None)

    async def abort(self) -> None:
        self.aborted = True
        self._queue.put_nowait(None)

    async def chunks(self) -> AsyncIterator[TTSChunk]:
        while True:
            text = await self._queue.get()
            if text is None or self.aborted:
                return
            if self._delay:
                await asyncio.sleep(self._delay)
            audio = _beeps(text, self._ms_per_char)
            starts = [self._audio_ms + i * self._ms_per_char for i in range(len(text))]
            self._audio_ms += len(audio) / (SAMPLE_RATE * 2 / 1000)
            yield TTSChunk(audio, starts)


class MockTTS:
    sample_rate = SAMPLE_RATE

    def __init__(self, *, ms_per_char: float = 55.0, first_byte_delay: float = 0.0) -> None:
        self.ms_per_char = ms_per_char
        self.first_byte_delay = first_byte_delay
        self.streams: list[MockTTSStream] = []
        self.prewarms = 0

    async def open(self) -> MockTTSStream:
        stream = MockTTSStream(self.ms_per_char, self.first_byte_delay)
        self.streams.append(stream)
        return stream

    def prewarm(self) -> None:
        self.prewarms += 1

    async def close(self) -> None:
        pass
