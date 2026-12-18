"""Spoken synthetic calls against either voice engine, timed at the audio.

Each call is a real voice conversation with no browser and no microphone: a simulated
caller (Claude writes the next line from a persona, ElevenLabs speaks it) phones the
receptionist. Audio is streamed in real time in both directions, 20 ms at a time, the way
a phone line carries it, and every frame is timestamped as it leaves and as it arrives.

    python evals/voice_calls.py --engine live       # GPT-Live, over the Live API's audio WebSocket
    python evals/voice_calls.py --engine cascade    # ElevenLabs speech-to-text -> Claude -> ElevenLabs voice
    python evals/voice_calls.py --engine cascade --only reschedule
    python evals/voice_calls.py --engine live --limit 3

Measured for every caller turn:

  heard          what the engine transcribed, against what was actually said
  first byte     end of the caller's speech -> first audio byte from the receptionist
                 (GPT-Live streams audio without pause, silence included, so there it is the
                 arrival of the first 100 ms chunk that contains sound)
  first sound    end of the caller's speech -> first audible sample of the reply
  talk-over      audio the receptionist produced while the caller was still speaking

and, for voice-activity and end-of-turn detection:

  cascade        ElevenLabs reports it directly: first words recognised, "probably finished",
                 and "finished" are each timed against the true start and end of the speech.
                 The engine's own decision (receptionist/turn.py) is reported next to it: how
                 each turn was judged over, and after how much silence. To hear the difference,
                 run once more with --turn-detection transcriber (saved to cascade-transcriber/).
  live           GPT-Live decides for itself when a caller is done and exposes no such events,
                 so it is observed from outside: where its transcript places the caller's
                 words on its own timeline, and how long after the last word it answers.

Needs ELEVENLABS_API_KEY and ANTHROPIC_API_KEY, plus OPENAI_API_KEY for --engine live.
Results, recordings (left = caller, right = receptionist) and a summary table go to
evals/out/voice/<engine>/.
"""

from __future__ import annotations

import argparse
import array
import asyncio
import base64
import dataclasses
import difflib
import json
import random
import statistics
import struct
import sys
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scenarios import NOW, SCENARIOS, Scenario, World, caller_line  # noqa: E402
from tts_normalization import spoken_tokens  # noqa: E402

from receptionist.calls import AppState, ClientChannel  # noqa: E402
from receptionist.config import get_settings  # noqa: E402
from receptionist.ehr import EHR  # noqa: E402
from receptionist.engines.brain import ClaudeBrain  # noqa: E402
from receptionist.engines.cascade import CascadeCall  # noqa: E402
from receptionist.engines.live import LiveCall  # noqa: E402
from receptionist.engines.tts import ElevenTTS  # noqa: E402
from receptionist.normalize import normalize  # noqa: E402
from receptionist.tools import ToolOutcome, ToolRegistry  # noqa: E402

AGENT_RATE = 24000  # Hz: both engines produce mono 16-bit audio at this rate
FRAME_MS = 20
VOICED = 500  # a sample this loud (of 32768) counts as sound, about -36 dBFS
VAD_HANG_MS = 250  # like the page's voice detector: this much quiet before speech is called over
NO_REPLY_S = 15.0
REPLY_LIMIT_S = 60.0  # however long she talks or works, the caller's next line waits no longer than this
MAX_CALL_S = 170.0


def _quick_question(w: World) -> list[str]:
    problems = []
    if len(w.ehr.appointments) != 6:
        problems.append("booked or changed something for a caller who only had questions")
    if "saturday" not in w.said and "closed" not in w.said:
        problems.append("never answered the Saturday question")
    return problems


CALLS: list[Scenario] = [
    *SCENARIOS,
    Scenario(
        "quick_question",
        "Two quick questions, nothing to book",
        "You are thinking about becoming a patient. Ask what time the office closes on Saturdays. When that is answered, ask whether they "
        "take MetLife. You do not want to book anything today. Once you have both answers, say thanks and goodbye.",
        _quick_question,
    ),
]


def now() -> float:
    return time.perf_counter()


def samples_of(pcm: bytes) -> array.array:
    out = array.array("h")
    out.frombytes(pcm[: len(pcm) // 2 * 2])
    return out


def voiced_span(pcm: bytes) -> tuple[int, int]:
    """Byte offsets of the first and last audible sample (the whole clip if none is)."""
    samples = samples_of(pcm)
    first = next((i for i, s in enumerate(samples) if abs(s) > VOICED), None)
    if first is None:
        return 0, len(pcm)
    last = next(i for i in range(len(samples) - 1, -1, -1) if abs(samples[i]) > VOICED)
    return first * 2, (last + 1) * 2


def heard_ratio(said: str, heard: str) -> float:
    """How much of what was said shows up in what the engine transcribed (1.0 = all of it).

    Compared by meaning: "March 14, 1988" and "March fourteenth, nineteen eighty-eight" are the same.
    """
    a, b = spoken_tokens(said), spoken_tokens(heard)
    if not a:
        return 1.0
    matched = sum(block.size for block in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
    return round(matched / len(a), 3)


def ms(later: float | None, earlier: float | None) -> int | None:
    return round((later - earlier) * 1000) if later and earlier else None


# ---------------------------------------------------------------------------
# The caller: a persona that writes its next line and a voice that speaks it
# ---------------------------------------------------------------------------


class CallerVoice(ElevenTTS):
    """The app's ElevenLabs client, asked for audio at the rate the engine under test takes in."""

    def __init__(self, settings: Any, rate: int) -> None:
        super().__init__(settings)
        self.rate = rate

    def _url(self) -> str:
        params = {"model_id": self.settings.eleven_tts_model, "output_format": f"pcm_{self.rate}", "auto_mode": "true", "inactivity_timeout": "60"}
        return f"wss://{self.settings.eleven_host}/v1/text-to-speech/{self.settings.eleven_voice_id}/stream-input?{urlencode(params)}"

    def prewarm(self) -> None:  # one utterance per connection is plenty here
        return None


class Caller:
    def __init__(self, scenario: Scenario, brain: ClaudeBrain, settings: Any, rate: int, voice_id: str | None) -> None:
        self.scenario = scenario
        self.brain = brain
        self.voice = CallerVoice(dataclasses.replace(settings, eleven_voice_id=voice_id or settings.eleven_voice_id), rate)

    async def next_line(self, transcript: list[dict]) -> str:
        return await caller_line(self.brain, self.scenario.persona, transcript)

    async def speak(self, text: str) -> bytes:
        stream = await self.voice.open()
        # Written forms ("11/2/1975", "415-555-0158") are turned into words first, as for any voice.
        await stream.send_text(normalize(text), flush=True)
        await stream.finish()
        audio = bytearray()
        async for chunk in stream.chunks():
            audio += chunk.audio
        start, end = voiced_span(bytes(audio))
        return bytes(audio[start:end])  # no lead-in or tail, so "the caller stopped" is exact

    async def close(self) -> None:
        await self.voice.close()


# ---------------------------------------------------------------------------
# The line: real-time audio both ways, with a timestamp on everything
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Turn:
    said: str
    speech_start: float = 0.0  # wall clock when the first voiced frame was sent
    speech_end: float = 0.0  # wall clock when the last voiced frame had been sent
    start_media_ms: float = 0.0  # the same two points, in milliseconds of audio sent so far
    end_media_ms: float = 0.0
    first_byte: float | None = None  # wall clock of the first reply audio after speech_end
    first_sound: float | None = None
    talk_over_ms: float = 0.0  # receptionist audio actually played while the caller was still speaking
    heard: str = ""
    reply: str = ""
    reply_audio_ms: float = 0.0
    # live only: where the model's transcript placed things on its own timeline
    heard_start_ms: int | None = None
    heard_end_ms: int | None = None
    reply_start_ms: int | None = None
    # cascade only: when the speech-to-text service reported each stage (wall clock)
    stt_first_words: float | None = None
    stt_probably_done: float | None = None
    stt_done: float | None = None
    early_drafts: int = 0  # "probably finished" while the caller was still speaking
    early_commits: int = 0  # "finished" while the caller was still speaking
    first_response: int | None = None  # which response the first reply audio belonged to
    engine_metric: dict = dataclasses.field(default_factory=dict)


class Line:
    """The audio leg shared by both engines: a steady outgoing stream and a simulated loudspeaker."""

    in_rate = AGENT_RATE  # Hz of the caller audio the engine takes in
    # GPT-Live sends audio without pause, silence included, so "a byte arrived" says nothing
    # there; only audible audio counts. The cascade sends audio only when she is speaking.
    continuous_output = False

    def __init__(self) -> None:
        self.call: Any = None
        self.sound_until = 0.0  # wall clock at which the last audible sample finishes playing
        self.frame_bytes = self.in_rate * 2 * FRAME_MS // 1000
        self.t0 = 0.0  # wall clock of the first frame sent
        self.frames_sent = 0
        self._outgoing = bytearray()
        self._speaking: Turn | None = None
        self._speech_done = asyncio.Event()
        self.turn: Turn | None = None  # the caller turn currently being answered
        self.turns: list[Turn] = []
        self.play_head = 0.0  # wall clock at which everything received so far has finished playing
        self.last_audio_at = 0.0
        self.agent_chunks: list[tuple[float, bytes, int | None]] = []  # (playback start, audio, response)
        self.sounding: list[list] = []  # [start, end, response] for every stretch of receptionist audio played
        self.cut_at: dict[int, float] = {}  # response -> wall clock at which its playback was cut short
        self.caller_frames: list[bytes] = []
        self.greeting_text = ""
        self.greeting_first_byte: float | None = None
        self.errors: list[str] = []
        self.ready = asyncio.Event()
        self._noise = random.Random(7)
        self._tasks: list[asyncio.Task] = []

    # -- to be provided per engine ---------------------------------------------
    async def _deliver(self, frame: bytes) -> None:
        raise NotImplementedError

    async def _tick(self) -> None:
        """Called every 40 ms: report playback progress to the engine the way a browser would."""

    def idle(self) -> bool:
        raise NotImplementedError

    # -- outgoing --------------------------------------------------------------
    def _silence(self) -> bytes:
        # A real line is never digitally silent: a few counts of noise, far below speech.
        return array.array("h", (self._noise.randint(-6, 6) for _ in range(self.frame_bytes // 2))).tobytes()

    async def _activity(self, event: str) -> None:
        await self.call.on_client_json({"type": "activity", "who": "user", "event": event, "paused": False})

    async def _send_loop(self) -> None:
        self.t0 = now()
        while True:
            speaking = self._speaking
            if speaking is not None and self._outgoing:
                frame = bytes(self._outgoing[: self.frame_bytes])
                del self._outgoing[: self.frame_bytes]
                if len(frame) < self.frame_bytes:
                    frame += self._silence()[: self.frame_bytes - len(frame)]
                if not speaking.speech_start:
                    speaking.speech_start = now()
                    speaking.start_media_ms = self.frames_sent * FRAME_MS
                    await self._activity("speech_start")
            else:
                frame = self._silence()
            await self._deliver(frame)
            self.caller_frames.append(frame)
            self.frames_sent += 1
            if speaking is not None and not self._outgoing and speaking.speech_start and not speaking.speech_end:
                speaking.speech_end = now()
                speaking.end_media_ms = self.frames_sent * FRAME_MS
                self._speaking = None
                self._speech_done.set()
                await self._activity("speech_end")
            # Hold a steady 20 ms cadence against the clock rather than sleeping a fixed amount.
            delay = self.t0 + self.frames_sent * FRAME_MS / 1000 - now()
            if delay > 0:
                await asyncio.sleep(delay)

    async def _tick_loop(self) -> None:
        while True:
            await asyncio.sleep(0.04)
            await self._tick()

    def start(self, call: Any) -> None:
        self.call = call
        self._tasks = [asyncio.ensure_future(self._send_loop()), asyncio.ensure_future(self._tick_loop())]
        self.ready.set()

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._speech_done.set()  # nobody is left to finish sending: release a caller mid-sentence

    async def say(self, text: str, pcm: bytes) -> Turn | None:
        """Speak one line down the line. None if the call ended before it was all sent."""
        previous = self.turn
        turn = Turn(said=text)
        self.turns.append(turn)
        self.turn = turn
        self._speech_done.clear()
        self._outgoing += pcm
        self._speaking = turn
        await self._speech_done.wait()
        if not turn.speech_end:  # the receptionist hung up while the caller was still talking
            self.turns.remove(turn)
            self.turn, self._speaking = previous, None
            self._outgoing.clear()
            return None
        return turn

    # -- incoming --------------------------------------------------------------
    def heard_audio(self, pcm: bytes, response: int | None = None) -> float:
        """Account for reply audio as it arrives; returns when it starts playing."""
        arrived = now()
        start = max(arrived, self.play_head)
        seconds = len(pcm) / (AGENT_RATE * 2)
        self.play_head = start + seconds
        self.agent_chunks.append((start, pcm, response))
        samples = samples_of(pcm)
        first_loud = next((i for i, s in enumerate(samples) if abs(s) > VOICED), None)
        if first_loud is None and self.continuous_output:
            return start  # a stretch of streamed silence: nothing was said
        if first_loud is not None:
            last_loud = next(i for i in range(len(samples) - 1, -1, -1) if abs(samples[i]) > VOICED)
            self.sound_until = start + (last_loud + 1) / AGENT_RATE
            sounding_ms = (last_loud - first_loud + 1) / AGENT_RATE * 1000
        else:
            sounding_ms = 0.0
        if self.continuous_output:
            self.sounding.append([start + first_loud / AGENT_RATE, self.sound_until, response])
        else:
            self.sounding.append([start, start + seconds, response])
        self.last_audio_at = arrived
        turn = self.turn
        if turn is None:
            if self.greeting_first_byte is None:
                self.greeting_first_byte = arrived
        elif turn.speech_end and arrived >= turn.speech_end:
            if turn.first_byte is None:
                turn.first_byte, turn.first_response = arrived, response
            turn.reply_audio_ms += sounding_ms if self.continuous_output else seconds * 1000
            if turn.first_sound is None and first_loud is not None:
                turn.first_sound = start + first_loud / AGENT_RATE
        return start

    def cut(self, response: int, at: float) -> float:
        """Playback of one response stopped early (the caller cut in). Returns the ms that had played."""
        played = 0.0
        for stretch in [x for x in self.sounding if x[2] == response]:
            if stretch[0] >= at:
                self.sounding.remove(stretch)
            else:
                stretch[1] = min(stretch[1], at)
                played += (stretch[1] - stretch[0]) * 1000
        self.cut_at[response] = at
        self.play_head = min(self.play_head, at)
        turn = self.turn
        if turn is not None and turn.first_response == response and played < 60:
            # Nothing of it was heard, so it was not the reply: the next audio is.
            turn.first_byte = turn.first_sound = turn.first_response = None
            turn.reply_audio_ms = 0.0
        return played

    def talk_over(self, turn: Turn) -> float:
        """Milliseconds of receptionist audio that played while this caller turn was being spoken."""
        if not turn.speech_end:
            return 0.0
        return sum(max(0.0, min(end, turn.speech_end) - max(start, turn.speech_start)) for start, end, _ in self.sounding) * 1000

    def quiet_for(self) -> float:
        if self.continuous_output:
            return now() - self.sound_until
        return now() - max(self.play_head, self.last_audio_at)

    def recording(self, path: Path) -> None:
        """Left = what the caller sent, right = what the receptionist said, both on the wall clock."""
        if not self.caller_frames:
            return
        sent = samples_of(b"".join(self.caller_frames))
        if self.in_rate != AGENT_RATE:  # bring the caller's audio up to the recording's rate
            step = self.in_rate / AGENT_RATE
            sent = array.array("h", (sent[min(len(sent) - 1, int(i * step))] for i in range(int(len(sent) / step))))
        end = max([self.t0 + len(sent) / AGENT_RATE] + [start + len(pcm) / (AGENT_RATE * 2) for start, pcm, _ in self.agent_chunks])
        total = int((end - self.t0) * AGENT_RATE) + 1
        right = array.array("h", bytes(total * 2))
        for start, pcm, response in self.agent_chunks:
            chunk = samples_of(pcm)
            stop = self.cut_at.get(response) if response is not None else None
            if stop is not None:  # an interrupted reply is only heard up to the cut
                chunk = chunk[: max(0, int((stop - start) * AGENT_RATE))]
            at = max(0, int((start - self.t0) * AGENT_RATE))
            chunk = chunk[: max(0, total - at)]
            right[at : at + len(chunk)] = chunk
        left = array.array("h", bytes(total * 2))
        left[: min(total, len(sent))] = sent[:total]
        stereo = array.array("h", bytes(total * 4))
        stereo[0::2] = left
        stereo[1::2] = right
        with wave.open(str(path), "wb") as out:
            out.setnchannels(2)
            out.setsampwidth(2)
            out.setframerate(AGENT_RATE)
            out.writeframes(stereo.tobytes())


# ---------------------------------------------------------------------------
# GPT-Live: the app's own call logic, with this process as the audio leg
# ---------------------------------------------------------------------------


class _Recorder:
    """Stands in for the browser socket: keeps what the app would have shown on the page."""

    def __init__(self) -> None:
        self.messages: list[dict] = []

    async def send_text(self, raw: str) -> None:
        self.messages.append(json.loads(raw))

    async def send_bytes(self, data: bytes) -> None:
        pass


class LiveLine(Line):
    in_rate = AGENT_RATE
    continuous_output = True
    quiet_after_reply_s = 1.5
    quiet_after_lookup_s = 3.0  # after a lookup returns she still has to say what it found
    speaking_hang_s = 0.45  # a gap shorter than this is a breath, not the end of her turn

    def __init__(self) -> None:
        super().__init__()
        self.conn: Any = None
        self.agent_playing = False
        self.last_lookup_at = 0.0  # wall clock when a lookup was last seen in flight

    async def _deliver(self, frame: bytes) -> None:
        await self.conn.send({"type": "session.input_audio.append", "audio": base64.b64encode(frame).decode()})

    async def _tick(self) -> None:
        if self.call._work:
            self.last_lookup_at = now()
        if self.agent_playing and now() >= self.sound_until + self.speaking_hang_s:
            self.agent_playing = False
            await self.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_end"})

    async def agent_audio(self, pcm: bytes) -> None:
        before = self.sound_until
        self.heard_audio(pcm)
        if self.sound_until > before and not self.agent_playing:
            self.agent_playing = True
            await self.call.on_client_json({"type": "activity", "who": "agent", "event": "audio_start"})

    def transcript(self, role: str, event: dict) -> None:
        delta = event.get("delta") or ""
        start_ms, end_ms = event.get("start_ms"), event.get("end_ms")
        turn = self.turn
        if turn is None:
            if role == "agent":
                self.greeting_text += delta
        elif role == "user":
            turn.heard += delta
            if isinstance(start_ms, int) and (turn.heard_start_ms is None or start_ms < turn.heard_start_ms):
                turn.heard_start_ms = start_ms
            if isinstance(end_ms, int) and (turn.heard_end_ms is None or end_ms > turn.heard_end_ms):
                turn.heard_end_ms = end_ms
        else:
            turn.reply += delta
            if turn.reply_start_ms is None and isinstance(start_ms, int):
                turn.reply_start_ms = start_ms

    def idle(self) -> bool:
        if self.call._work or now() - self.last_lookup_at < self.quiet_after_lookup_s:
            return False
        return self.quiet_for() >= self.quiet_after_reply_s


class HeadlessLiveCall(LiveCall):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.outcomes: list[Any] = []

    async def run_tool(self, name: str, args: Any, *, announce: bool = True) -> ToolOutcome:
        outcome = await super().run_tool(name, args, announce=announce)
        self.outcomes.append(outcome)
        return outcome

    async def run_headless(self, line: LiveLine) -> None:
        config = self.session_config()
        config.pop("client", None)  # governs a browser's data channel; there is no browser on this line
        config["audio"] = {"format": {"type": "audio/pcm", "rate": AGENT_RATE}, "output": {"voice": self.settings.live_voice}}
        try:
            async with self._client().live.connect(max_retries=0) as conn:
                await conn.session.start(session=config)
                while True:
                    event = json.loads(await conn.recv_bytes())
                    kind = event.get("type") or ""
                    if kind == "session.started":
                        self.conn = line.conn = conn
                        self.session_id = ((event.get("session") or {}).get("id")) or ""
                        line.start(self)
                    elif kind == "session.output_audio.delta":
                        await line.agent_audio(base64.b64decode(event.get("delta") or ""))
                        continue
                    elif kind == "session.input_transcript.delta":
                        line.transcript("user", event)
                    elif kind == "session.output_transcript.delta":
                        line.transcript("agent", event)
                    elif kind == "error":
                        error = event.get("error") or {}
                        line.errors.append(f"{error.get('code') or 'error'}: {error.get('message') or ''}")
                    if await self._on_event(event):
                        break
        except Exception as err:
            if not self._closing and not any(type(err).__name__ in e for e in line.errors):
                line.errors.append(f"{type(err).__name__}: {err}")
            self._close_reason = self._close_reason or "the connection to the voice session was lost"
        finally:
            line.ready.set()
            self.conn = None
            self.nudges.disarm()
            for task in list(self._background):
                task.cancel()
            await asyncio.gather(*self._background, return_exceptions=True)
            await line.stop()
            await self.finish(self._close_reason or "call ended")


# ---------------------------------------------------------------------------
# Cascade: this process plays the browser's part of the app's socket protocol
# ---------------------------------------------------------------------------


class CascadeLine(Line):
    """Feeds 16 kHz audio in, takes tagged 24 kHz audio out, and reports playback like the page does."""

    in_rate = 16000
    quiet_after_reply_s = 0.5

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[dict] = []
        self.outcomes: list[Any] = []
        self._playing: dict[int, dict] = {}  # response id -> {"started": wall clock, "ms": audio so far, "ended": bool}
        self._voiced = False
        self._quiet_ms = 0

    async def _activity(self, event: str) -> None:
        """Not per line of dialogue: the detector in `_deliver` reports every pause, as the page does."""

    async def _deliver(self, frame: bytes) -> None:
        await self.call.on_client_audio(frame)
        # The page's detector hears each pause inside a sentence as speech stopping and starting
        # again. The engine has to cope with exactly that, so the benchmark reports it the same way.
        if max(map(abs, samples_of(frame)), default=0) > VOICED:
            self._quiet_ms = 0
            if not self._voiced:
                self._voiced = True
                await self.call.on_client_json({"type": "activity", "who": "user", "event": "speech_start", "paused": False})
        elif self._voiced:
            self._quiet_ms += FRAME_MS
            if self._quiet_ms >= VAD_HANG_MS:
                self._voiced = False
                await self.call.on_client_json({"type": "activity", "who": "user", "event": "speech_end", "quiet_ms": self._quiet_ms})

    def _played_ms(self, info: dict) -> float:
        return max(0.0, min(info["ms"], (now() - info["started"]) * 1000))

    async def _tick(self) -> None:
        for response_id, info in list(self._playing.items()):
            played = self._played_ms(info)
            if info["ended"] and now() >= self.play_head:
                del self._playing[response_id]
                await self.call.on_client_json({"type": "playback", "event": "drained", "response_id": response_id, "played_ms": info["ms"]})
            else:
                await self.call.on_client_json({"type": "playback", "event": "position", "response_id": response_id, "played_ms": played})

    # -- the socket the engine writes to ---------------------------------------
    async def send_bytes(self, data: bytes) -> None:
        (response_id,) = struct.unpack("<I", data[:4])
        pcm = data[4:]
        start = self.heard_audio(pcm, response_id)
        info = self._playing.get(response_id)
        if info is None:
            info = self._playing[response_id] = {"started": start, "ms": 0.0, "ended": False}
            await self.call.on_client_json({"type": "playback", "event": "started", "response_id": response_id, "played_ms": 0})
        info["ms"] += len(pcm) / (AGENT_RATE * 2) * 1000

    async def send_text(self, raw: str) -> None:
        msg = json.loads(raw)
        self.messages.append(msg)
        kind, turn = msg.get("type"), self.turn
        if kind == "ready":
            self.start(self.call)
        elif kind == "audio_end" and msg.get("response_id") in self._playing:
            self._playing[msg["response_id"]]["ended"] = True
        elif kind == "audio_flush":
            info = self._playing.pop(msg.get("response_id"), None)
            played = self.cut(msg.get("response_id"), now()) if info else 0.0
            await self.call.on_client_json({"type": "playback", "event": "flushed", "response_id": msg.get("response_id"), "played_ms": played})
        elif kind == "caption" and msg.get("role") == "agent" and msg.get("mode") == "append":
            if turn is None:
                self.greeting_text += msg.get("text") or ""
            else:
                turn.reply += msg.get("text") or ""
        elif kind == "caption" and msg.get("role") == "user" and msg.get("final") and not msg.get("dismissed") and turn is not None:
            turn.heard = msg.get("text") or ""
        elif kind == "metric" and msg.get("kind") == "reply" and turn is not None and not turn.engine_metric:
            turn.engine_metric = {k: v for k, v in msg.items() if k.endswith("_ms") or k.startswith("turn_")}
        elif kind == "tool":
            self.outcomes.append(SimpleNamespace(name=msg.get("name"), args=msg.get("args"), ok=msg.get("ok"), data=msg.get("result") or {}, ms=msg.get("ms")))
        elif kind == "error":
            self.errors.append(str(msg.get("message")))

    def stt_event(self, event: Any) -> None:
        """Timestamp what the speech-to-text service says about the caller's current utterance."""
        turn = self.turn
        if turn is None or not turn.speech_start or not (getattr(event, "text", "") or "").strip():
            return
        if event.kind == "partial" and turn.stt_first_words is None:
            turn.stt_first_words = now()
        elif event.kind == "eager_eot":
            if not turn.speech_end:
                turn.early_drafts += 1
            elif turn.stt_probably_done is None:
                turn.stt_probably_done = now()
        elif event.kind == "committed":
            if not turn.speech_end:
                turn.early_commits += 1
            elif turn.first_byte is None:
                turn.stt_done = now()  # the commit that the reply follows

    def idle(self) -> bool:
        return not self._playing and self.quiet_for() >= self.quiet_after_reply_s


# ---------------------------------------------------------------------------
# One call
# ---------------------------------------------------------------------------


async def reply_finished(line: Line, call: Any, turn: Turn | None) -> bool:
    """Wait until the receptionist has answered and gone quiet. False if she never answered."""
    asked = now()
    while not call.ended.is_set():
        answered = line.greeting_first_byte is not None if turn is None else turn.first_byte is not None
        if answered and (line.idle() or now() - asked > REPLY_LIMIT_S):
            return True
        if not answered and now() - asked > NO_REPLY_S:
            return False
        await asyncio.sleep(0.05)
    return turn is None or turn.first_byte is not None


async def place_call(engine: str, scenario: Scenario, settings: Any, brain: ClaudeBrain, voice_id: str | None, out_dir: Path, max_turns: int) -> dict:
    ehr = EHR(now_fn=lambda: NOW)
    if scenario.setup:
        scenario.setup(ehr)
    state = AppState(settings=settings, ehr=ehr, registry=ToolRegistry(ehr), brain=brain)
    if engine == "live":
        line: Line = LiveLine()
        recorder = _Recorder()
        call: Any = HeadlessLiveCall(state, ClientChannel(recorder), scenario.caller_phone)
        runner = asyncio.ensure_future(call.run_headless(line))
        outcomes, messages = call.outcomes, recorder.messages
    else:
        line = CascadeLine()
        call = CascadeCall(state, ClientChannel(line), scenario.caller_phone)
        line.call = call
        heard = call._stt_event

        async def tap(event: Any) -> None:
            line.stt_event(event)
            await heard(event)

        call._stt_event = tap  # the speech-to-text client is built with this callback when the call starts
        runner = asyncio.ensure_future(call.run({"type": "start", "engine": "cascade"}))
        outcomes, messages = line.outcomes, line.messages

    caller = Caller(scenario, brain, settings, line.in_rate, voice_id)
    started = now()
    transcript: list[dict] = []
    ended_by = ""
    try:
        ready = asyncio.ensure_future(line.ready.wait())
        await asyncio.wait({ready, runner}, timeout=30, return_when=asyncio.FIRST_COMPLETED)
        ready.cancel()
        if not line.ready.is_set() or line.call is None or not line._tasks:
            raise RuntimeError("; ".join(line.errors) or "the call did not start")
        await reply_finished(line, call, None)
        transcript.append({"role": "agent", "text": line.greeting_text.strip()})
        print(f"    greeting, first byte after {ms(line.greeting_first_byte, line.t0)} ms: {line.greeting_text.strip()[:90]!r}")
        for _ in range(max_turns):
            if call.ended.is_set() or now() - started > MAX_CALL_S:
                break
            said = await caller.next_line(transcript)
            if not said:
                break
            pcm = await caller.speak(said)
            if call.ended.is_set():
                break
            turn = await line.say(said, pcm)
            if turn is None:
                break
            transcript.append({"role": "caller", "text": said})
            answered = await reply_finished(line, call, turn)
            turn.talk_over_ms = line.talk_over(turn)
            transcript.append({"role": "agent", "text": turn.reply.strip() or "(silence: the receptionist says nothing)"})
            print(f"    caller: {said[:72]!r}\n      heard {heard_ratio(said, turn.heard):.0%}, "
                  f"first byte {str(ms(turn.first_byte, turn.speech_end)) + ' ms' if turn.first_byte else 'NO REPLY'}"
                  f"{', talked over the caller for ' + format(turn.talk_over_ms, '.0f') + ' ms' if turn.talk_over_ms >= 1 else ''}"
                  f"{'' if answered else '  (gave up waiting)'}\n      reply: {turn.reply.strip()[:110]!r}")
        if call.ended.is_set():
            ended_by = call.end_reason
            if line.turns and line.turns[-1].first_byte is None and not line.turns[-1].heard.strip():
                line.turns.pop()  # the caller was speaking as the line closed
                del transcript[-2:]
        else:
            ended_by = "the harness hung up (turn or time limit)"
            await call.on_client_json({"type": "hangup"})
        await asyncio.wait_for(runner, timeout=12)
    except Exception as err:
        line.errors.append(f"{type(err).__name__}: {err}")
    finally:
        if not runner.done():
            runner.cancel()
        await asyncio.gather(runner, return_exceptions=True)
        await line.stop()
        await caller.close()

    world = World(ehr, call.ctx, transcript, outcomes)
    problems = scenario.check(world) if line.turns else ["the call never got going"]
    line.recording(out_dir / f"{scenario.name}.wav")
    turns = []
    for turn in line.turns:
        turns.append({
            "said": turn.said,
            "heard": turn.heard.strip(),
            "heard_ratio": heard_ratio(turn.said, turn.heard),
            "speech_ms": ms(turn.speech_end, turn.speech_start),
            "first_byte_ms": ms(turn.first_byte, turn.speech_end),
            "first_sound_ms": ms(turn.first_sound, turn.speech_end),
            "talk_over_ms": round(turn.talk_over_ms),
            "reply": turn.reply.strip(),
            "reply_audio_ms": round(turn.reply_audio_ms),
            # cascade: the speech-to-text service's own detection, against the true start and end
            "stt_first_words_after_start_ms": ms(turn.stt_first_words, turn.speech_start),
            "stt_probably_done_after_end_ms": ms(turn.stt_probably_done, turn.speech_end),
            "stt_done_after_end_ms": ms(turn.stt_done, turn.speech_end),
            "stt_early_probably_done": turn.early_drafts,
            "stt_early_done": turn.early_commits,
            "engine_metric": turn.engine_metric,
            # live: the model's own timeline against the audio we sent (both in ms since the first frame)
            "true_start_ms": round(turn.start_media_ms), "true_end_ms": round(turn.end_media_ms),
            "heard_start_ms": turn.heard_start_ms, "heard_end_ms": turn.heard_end_ms, "reply_start_ms": turn.reply_start_ms,
        })
    result = {
        "engine": engine,
        "name": scenario.name,
        "what_it_tests": scenario.what_it_tests,
        "outcome_ok": not problems,
        "problems": problems,
        "ended_by": ended_by,
        "errors": line.errors,
        "seconds": round(now() - started, 1),
        "greeting": line.greeting_text.strip(),
        "greeting_first_byte_ms": ms(line.greeting_first_byte, line.t0),
        "turns": turns,
        "tools": [{"name": o.name, "args": o.args, "ok": o.ok, "ms": o.ms, "result": o.data} for o in outcomes],
        "delegations": [m for m in messages if m.get("type") == "delegation" and m.get("phase") == "done"],
        "transcript": transcript,
    }
    (out_dir / f"{scenario.name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def spread(values: list[float]) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "n/a"
    ordered = sorted(values)
    p90 = ordered[min(len(ordered) - 1, round(0.9 * (len(ordered) - 1)))]
    return f"median {statistics.median(ordered):.0f}, 90th pct {p90:.0f}, min {ordered[0]:.0f}, max {ordered[-1]:.0f} (n={len(ordered)})"


def summarise(engine: str, results: list[dict], settings: Any) -> str:
    turns = [t for r in results for t in r["turns"]]
    models = (f"voice model `{settings.live_model}`, backend `{settings.live_backend_model}`" if engine == "live"
              else f"speech-to-text `{settings.eleven_stt_model}`, brain `{settings.claude_model}`, voice `{settings.eleven_tts_model}`, "
                   f"turn detection `{settings.turn_detection}`")
    lines = [
        f"Engine: **{engine}** ({models}). {len(results)} calls, {len(turns)} caller turns, audio streamed in real time.",
        "",
        "| Call | Turns | Heard | First byte, ms (median / worst) | Talked over caller | No reply | Outcome | Ended by |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        fb = [t["first_byte_ms"] for t in r["turns"] if t["first_byte_ms"] is not None]
        heard = statistics.mean(t["heard_ratio"] for t in r["turns"]) if r["turns"] else 0
        lines.append(
            f"| {r['name']} | {len(r['turns'])} | {heard:.0%} | "
            f"{(format(statistics.median(fb), '.0f') + ' / ' + format(max(fb), '.0f')) if fb else 'n/a'} | "
            f"{sum(1 for t in r['turns'] if t['talk_over_ms'])} | {sum(1 for t in r['turns'] if t['first_byte_ms'] is None)} | "
            f"{'ok' if r['outcome_ok'] else '; '.join(r['problems'])}{' ERRORS: ' + '; '.join(r['errors']) if r['errors'] else ''} | {r['ended_by']} |"
        )
    if not turns:
        return "\n".join(lines + ["", "No caller turns were completed."])
    lines += [
        "",
        "Across all caller turns (milliseconds):",
        "",
        f"- **End of caller's speech to first {'audible chunk arriving' if engine == 'live' else 'audio byte'}:** {spread([t['first_byte_ms'] for t in turns])}",
        f"- **End of caller's speech to first audible sound:** {spread([t['first_sound_ms'] for t in turns])}",
        f"- **Words heard correctly:** {statistics.mean(t['heard_ratio'] for t in turns):.1%} on average; "
        f"{sum(1 for t in turns if t['heard_ratio'] < 0.8)} of {len(turns)} turns under 80%",
        f"- **Turns where she spoke while the caller was still speaking:** {sum(1 for t in turns if t['talk_over_ms'])} of {len(turns)}",
        f"- **Turns with no reply within {NO_REPLY_S:.0f} s:** {sum(1 for t in turns if t['first_byte_ms'] is None)} of {len(turns)}",
        "",
        "Voice activity and end-of-turn detection:",
        "",
    ]
    if engine == "cascade":
        metric = lambda key: [t["engine_metric"].get(key) for t in turns if t["engine_metric"]]  # noqa: E731
        lines += [
            f"- **Speech detected** (first words recognised after the caller starts): {spread([t['stt_first_words_after_start_ms'] for t in turns])}",
            f"- **\"Probably finished\"** after the caller actually stops: {spread([t['stt_probably_done_after_end_ms'] for t in turns])}",
            f"- **\"Finished\"** (turn committed) after the caller actually stops: {spread([t['stt_done_after_end_ms'] for t in turns])}",
            f"- **Judged finished while the caller was still speaking:** {sum(1 for t in turns if t.get('stt_early_done'))} of {len(turns)} turns "
            f"(and judged probably finished mid-speech in {sum(1 for t in turns if t.get('stt_early_probably_done'))})",
            "",
            "The engine's own end-of-turn decision (the caller's words, then the silence):",
            "",
            *turn_decisions(turns),
            "",
            "Where the rest of the time goes, as the engine timed itself:",
            "",
            f"- **Reply drafted this long before the turn was committed:** {spread(metric('head_start_ms'))}",
            f"- **Model, request to first words:** {spread(metric('llm_first_text_ms'))}",
            f"- **Voice, first sentence to first audio:** {spread(metric('voice_first_audio_ms'))}",
            f"- **Turn committed to first audio sent:** {spread(metric('commit_to_audio_ms'))}",
        ]
    else:
        lines += [
            "GPT-Live exposes no voice-activity events, so these compare its own timeline with the audio that was sent.",
            "",
            f"- **Start of the caller's words, model's placement minus true start:** {spread([t['heard_start_ms'] - t['true_start_ms'] for t in turns if t['heard_start_ms'] is not None])}",
            f"- **End of the caller's words, model's placement minus true end:** {spread([t['heard_end_ms'] - t['true_end_ms'] for t in turns if t['heard_end_ms'] is not None])}",
            f"- **End of the caller's words to the start of its reply, on its own timeline:** {spread([t['reply_start_ms'] - t['true_end_ms'] for t in turns if t['reply_start_ms'] is not None])}",
            "",
            "Lookups (the voice model hands a task to the backend model, which calls the tools):",
            "",
            f"- **Time per lookup:** {spread([d.get('ms') for r in results for d in r['delegations']])}",
            f"- **Tool calls:** {sum(len(r['tools']) for r in results)}, of which {sum(1 for r in results for t in r['tools'] if not t['ok'])} returned an error to the model",
        ]
    return "\n".join(lines)


def turn_decisions(turns: list[dict]) -> list[str]:
    """How the cascade engine judged each caller turn over, from the metric it reports per reply."""
    judged = [t["engine_metric"] for t in turns if t["engine_metric"].get("turn_verdict")]
    if not judged:
        return ["- Not in use on this run: every turn ended when the transcriber said so."]
    by_words = [m for m in judged if m.get("turn_ended_by") == "words"]
    lines = [f"- **Turns ended on the caller's words:** {len(by_words)} of {len(judged)} (the rest when the transcriber closed the segment first)"]
    for verdict, label in (("complete", "a finished thought"), ("unsure", "a sentence with nothing to act on yet"), ("incomplete", "an unfinished thought")):
        group = [m for m in judged if m["turn_verdict"] == verdict]
        if group:
            reasons = sorted({m["turn_why"] for m in group})
            lines.append(f"- **Judged {label}:** {len(group)} turns, silence before answering {spread([m.get('turn_silence_ms') for m in group])}"
                         f" ({'; '.join(reasons[:6])}{'; ...' if len(reasons) > 6 else ''})")
    ended = [t["first_byte_ms"] - t["engine_metric"]["commit_to_audio_ms"] for t in turns
             if t["first_byte_ms"] is not None and t["engine_metric"].get("commit_to_audio_ms") is not None and t["engine_metric"].get("turn_verdict")]
    lines.append(f"- **Turn taken as finished** after the caller actually stops: {spread(ended)}")
    return lines


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--engine", choices=("live", "cascade"), default="live")
    parser.add_argument("--only", help="place a single call by name")
    parser.add_argument("--limit", type=int, help="place only the first N calls")
    parser.add_argument("--skip", type=int, default=0, help="skip the first N calls")
    parser.add_argument("--report", action="store_true", help="place no calls: rebuild the summary from the saved results")
    parser.add_argument("--max-turns", type=int, default=8, help="caller turns before the harness hangs up")
    parser.add_argument("--caller-voice", help="ElevenLabs voice id for the caller (default: the receptionist's own voice)")
    parser.add_argument("--turn-detection", choices=("semantic", "transcriber"),
                        help="cascade only: how a caller's turn is judged over (default: the app's setting, TURN_DETECTION)")
    args = parser.parse_args()
    chosen = [s for s in CALLS if not args.only or s.name == args.only][args.skip :][: args.limit]
    turn_detection = args.turn_detection or get_settings().turn_detection
    # The transcriber-only run is the comparison, so it gets a folder of its own.
    folder = "cascade-transcriber" if args.engine == "cascade" and turn_detection == "transcriber" else args.engine
    if args.report:
        out_dir = ROOT / "evals" / "out" / "voice" / folder
        saved = [json.loads((out_dir / f"{s.name}.json").read_text(encoding="utf-8")) for s in CALLS if (out_dir / f"{s.name}.json").exists()]
        summary = summarise(args.engine, saved, dataclasses.replace(get_settings(), turn_detection=turn_detection))
        (out_dir / "voice-calls.md").write_text(summary + "\n", encoding="utf-8")
        print(summary)
        return 0
    if not chosen:
        print("No such call. Choices:", ", ".join(s.name for s in CALLS))
        return 2

    # A long first fuse, so the silence policy does not speak while the simulated caller is composing a line.
    settings = dataclasses.replace(get_settings(), nudge_first_s=25.0, mock=False, turn_detection=turn_detection)
    needed = [("ELEVENLABS_API_KEY", settings.elevenlabs_api_key), ("ANTHROPIC_API_KEY", settings.anthropic_api_key_set)]
    if args.engine == "live":
        needed.append(("OPENAI_API_KEY", settings.openai_api_key))
    missing = [name for name, present in needed if not present]
    if missing:
        print("Missing in .env:", ", ".join(missing))
        return 2
    out_dir = ROOT / "evals" / "out" / "voice" / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    brain = ClaudeBrain(settings)
    results = []
    for scenario in chosen:
        print(f"\n{scenario.name}: {scenario.what_it_tests}", flush=True)
        try:
            result = await asyncio.wait_for(
                place_call(args.engine, scenario, settings, brain, args.caller_voice, out_dir, args.max_turns), timeout=MAX_CALL_S + 120
            )
        except asyncio.TimeoutError:
            print("  -> the harness itself got stuck on this call and moved on (no result saved)", flush=True)
            continue
        results.append(result)
        print(f"  -> {'ok' if result['outcome_ok'] else 'PROBLEM: ' + '; '.join(result['problems'])}; ended by: {result['ended_by']}"
              f"{'; errors: ' + '; '.join(result['errors']) if result['errors'] else ''}", flush=True)
    summary = summarise(args.engine, results, settings)
    (out_dir / "voice-calls.md").write_text(summary + "\n", encoding="utf-8")
    print("\n" + summary + f"\n\nRecordings, per-call detail and this summary are in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(asyncio.run(main()))
