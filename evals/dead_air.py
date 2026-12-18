"""Dead air during slow lookups, measured at the audio.

Each case is one short simulated phone call to the cascade engine with the practice
system slowed down. The caller gives a name and date of birth and asks when their next
appointment is, which takes exactly one lookup. Claude and the ElevenLabs voice are the
real ones, and audio is played on the wall clock the way the page's player plays it, so
"silence" here is silence a caller would have sat through.

    python evals/dead_air.py --label before                 # 2 s, 6 s, 12 s and a lookup that never answers
    python evals/dead_air.py --label after --only 6s
    python evals/dead_air.py --label after --scenario warm  # the caller's number is on file
    python evals/dead_air.py --compare before after         # the before/after table

What is simulated: the caller's words reach the engine as scripted speech-to-text events,
on the timings measured in this repo's real-audio runs (the transcriber reports "probably
finished" about 0.54 s after the caller stops and "finished" at about 1.4 s). The lookup
delay is the only thing varied between cases.

Reported per case, all from the moment the caller stops speaking:

  first sound      the receptionist's first audible sound (an acknowledgement, or the answer)
  result           the first audible word of what the lookup found
  turn             the end of her reply
  longest silence  the longest stretch with nothing audible on the line before her reply ended

and, from the engine's own marks, where the time went: the model deciding to call the tool,
the tool, the model phrasing the result, and the voice's first audio.

Needs ELEVENLABS_API_KEY and Claude credentials. A full run is about a dozen short calls
and costs a few cents. Recordings (left = caller, right = receptionist), per-case JSON and
a summary go to evals/out/dead_air/<label>/.
"""

from __future__ import annotations

import argparse
import array
import asyncio
import base64
import dataclasses
import hashlib
import json
import statistics
import struct
import sys
import time
import wave
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from receptionist.calls import AppState, ClientChannel  # noqa: E402
from receptionist.config import get_settings  # noqa: E402
from receptionist.ehr import EHR  # noqa: E402
from receptionist.engines.brain import ClaudeBrain  # noqa: E402
from receptionist.engines.cascade import CascadeCall  # noqa: E402
from receptionist.engines.stt import STTEvent  # noqa: E402
from receptionist.engines.tts import ElevenTTS, TTSChunk, TTSError  # noqa: E402
from receptionist.tools import ToolRegistry  # noqa: E402

RATE = 24000  # Hz, mono 16-bit: what the engine's voice produces
FRAME = RATE // 50  # 20 ms
VOICED = 500  # a sample this loud (of 32768) counts as sound, about -36 dBFS
NOW = datetime(2026, 12, 16, 14, 5, tzinfo=ZoneInfo("America/Los_Angeles"))  # the test-suite's Wednesday

# How the real transcriber behaved over 42 spoken turns (evals/voice_calls.py, medians).
STT_FIRST_WORDS_S = 0.75  # first words recognised after the caller starts
STT_PROBABLY_DONE_S = 0.54  # "probably finished" after the caller stops
STT_DONE_S = 1.40  # "finished" after the caller stops

GIVE_UP_S = 30.0  # a caller would have hung up long before this
NEVER_S = 600.0  # the "never answers" lookup
CASES: dict[str, float] = {"2s": 2.0, "6s": 6.0, "12s": 12.0, "timeout": NEVER_S}

CALLER_VOICE = "EXAVITQu4vr4xnSDxMaL"  # an ElevenLabs stock voice, so the two speakers are easy to tell apart
# The stand-in voice (see LocalVoice). ElevenLabs' own first-audio delay, measured over 40
# spoken turns in evals/voice_calls.py, was 204 ms at the median and 221 ms at the 90th percentile.
LOCAL_AGENT_VOICE, LOCAL_CALLER_VOICE = "Microsoft Zira Desktop", "Microsoft David Desktop"
VOICE_FIRST_AUDIO_S = 0.204
ASK = "Hi, this is Sarah Chen, date of birth March fourteenth, nineteen eighty-eight. Can you tell me when my next appointment is?"
ASK_HEARD = "Hi, this is Sarah Chen, date of birth March 14th, 1988. Can you tell me when my next appointment is?"
BUTT_IN = "Oh, and do you take Delta Dental?"
SARAH_PHONE = "(415) 555-0134"

SCENARIOS: dict[str, dict] = {
    # The caller's number is not on file, so nothing can be fetched before she asks.
    "cold": {"what": "one lookup, nothing known in advance", "caller_phone": None},
    # Caller ID matches a patient: whatever the engine fetches ahead of time can pay off.
    "warm": {"what": "one lookup, caller's number on file", "caller_phone": SARAH_PHONE},
    # The caller says something else while the lookup is still running.
    "talks": {"what": "caller speaks during the lookup", "caller_phone": None, "butt_in_after_s": 3.6},
}


def now() -> float:
    return time.perf_counter()


# ---------------------------------------------------------------------------
# The page's audio player, ported: plays what arrives, in order, on the wall clock
# ---------------------------------------------------------------------------


class Speaker:
    """Mirrors web/worklets/pcm-player.js, and keeps everything it played as one track."""

    def __init__(self) -> None:
        self.t0 = now()
        self.track = array.array("h")  # what came out of the loudspeaker, silence included
        self.queue: deque[list] = deque()  # [response id, samples, position]
        self.played: dict[int, int] = {}
        self.started: set[int] = set()
        self.ended: set[int] = set()
        self.drained: set[int] = set()
        self.paused = False
        self.current = 0
        self.fed = 0
        self.play_started: dict[int, float] = {}  # nth piece of audio fed -> wall clock at which it began to play
        self.pieces: dict[int, list[tuple[int, float, float]]] = {}  # response -> (piece, ms of it fed before, ms long)

    def feed(self, response_id: int, pcm: bytes) -> int:
        samples = array.array("h")
        samples.frombytes(pcm[: len(pcm) // 2 * 2])
        self.queue.append([response_id, samples, 0, self.fed])
        mine = self.pieces.setdefault(response_id, [])
        mine.append((self.fed, sum(length for _, _, length in mine), len(samples) / RATE * 1000))
        self.fed += 1
        return self.fed - 1

    def heard_at(self, response_id: int, offset_ms: float) -> float | None:
        """The wall clock at which this point in a response's audio was played."""
        for piece, before, length in self.pieces.get(response_id, []):
            if before <= offset_ms < before + length and piece in self.play_started:
                return self.play_started[piece] + (offset_ms - before) / 1000
        return None

    def played_ms(self, response_id: int) -> float:
        return self.played.get(response_id, 0) / RATE * 1000

    def playing(self) -> bool:
        return bool(self.queue) and not self.paused

    def advance(self) -> list[tuple]:
        """Play up to the present. Returns ("started" | "drained", response id) events."""
        events: list[tuple] = []
        need = int((now() - self.t0) * RATE) - len(self.track)
        while need > 0:
            if self.paused or not self.queue:
                self.track.extend(array.array("h", bytes(need * 2)))
                break
            chunk = self.queue[0]
            response_id, samples, position, piece = chunk
            if position == 0:
                self.play_started[piece] = self.t0 + len(self.track) / RATE
            if response_id not in self.started:
                self.started.add(response_id)
                self.current = response_id
                events.append(("started", response_id))
            n = min(need, len(samples) - position)
            self.track.extend(samples[position : position + n])
            chunk[2] += n
            need -= n
            self.played[response_id] = self.played.get(response_id, 0) + n
            if chunk[2] >= len(samples):
                self.queue.popleft()
                if self._maybe_drained(response_id):
                    events.append(("drained", response_id))
        return events

    def _maybe_drained(self, response_id: int) -> bool:
        if response_id in self.drained or response_id not in self.ended:
            return False
        if any(chunk[0] == response_id for chunk in self.queue):
            return False
        self.drained.add(response_id)
        return True

    def end(self, response_id: int) -> bool:
        self.ended.add(response_id)
        return self._maybe_drained(response_id)

    def flush(self, response_id: int) -> float:
        self.queue = deque(chunk for chunk in self.queue if chunk[0] != response_id)
        self.ended.discard(response_id)
        self.drained.add(response_id)
        self.paused = False
        return self.played_ms(response_id)


class PhoneLine:
    """Plays the browser's part of the app's socket protocol, and records the call."""

    def __init__(self) -> None:
        self.call: Any = None
        self.speaker = Speaker()
        self.messages: list[tuple[float, dict]] = []
        self.arrivals: list[tuple[float, int, int]] = []  # (wall clock, response id, which piece of audio)
        self.caller_audio: list[tuple[float, bytes]] = []
        self.paused_for = 0
        self.no_pause: set[int] = set()
        self.current_response = 0
        self.errors: list[str] = []
        self.ready = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._last_position = 0.0

    # -- the socket the engine writes to ---------------------------------------
    async def send_bytes(self, data: bytes) -> None:
        (response_id,) = struct.unpack("<I", data[:4])
        pcm = data[4:]
        await self._report(self.speaker.advance())
        self.arrivals.append((now(), response_id, self.speaker.feed(response_id, pcm)))

    async def send_text(self, raw: str) -> None:
        msg = json.loads(raw)
        self.messages.append((now(), msg))
        kind, response_id = msg.get("type"), msg.get("response_id")
        if kind == "ready":
            self.ready.set()
        elif kind == "audio_begin":
            self.current_response = response_id
            if self.paused_for and self.paused_for != response_id:
                self.speaker.paused = False
                self.paused_for = 0
        elif kind == "audio_end":
            await self._report(self.speaker.advance())
            if self.speaker.end(response_id):
                await self._playback("drained", response_id)
        elif kind == "audio_flush":
            await self._report(self.speaker.advance())
            played = self.speaker.flush(response_id)
            if self.paused_for == response_id:
                self.paused_for = 0
            await self.call.on_client_json({"type": "playback", "event": "flushed", "response_id": response_id, "played_ms": played})
        elif kind == "audio_resume":
            self.no_pause.add(response_id)
            if self.paused_for == response_id:
                self.paused_for = 0
                self.speaker.paused = False
        elif kind == "error":
            self.errors.append(str(msg.get("message")))

    # -- what the page reports back -----------------------------------------------
    async def _playback(self, event: str, response_id: int) -> None:
        await self.call.on_client_json(
            {"type": "playback", "event": event, "response_id": response_id, "played_ms": self.speaker.played_ms(response_id)}
        )

    async def _report(self, events: list[tuple]) -> None:
        for event, response_id in events:
            await self._playback(event, response_id)

    async def _tick_loop(self) -> None:
        while True:
            await asyncio.sleep(0.01)
            await self._report(self.speaker.advance())
            if self.speaker.playing() and now() - self._last_position >= 0.1:
                self._last_position = now()
                await self._playback("position", self.speaker.current)

    def start(self, call: Any) -> None:
        self.call = call
        self._task = asyncio.ensure_future(self._tick_loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        self.speaker.advance()

    async def caller_started(self) -> None:
        """The page pauses playback the instant the caller makes a sound over the agent."""
        paused = False
        if self.speaker.playing() and not self.paused_for and self.current_response not in self.no_pause:
            self.speaker.advance()
            self.speaker.paused = True
            self.paused_for = self.current_response
            paused = True
        await self.call.on_client_json({"type": "activity", "who": "user", "event": "speech_start", "paused": paused})

    async def caller_stopped(self) -> None:
        await self.call.on_client_json({"type": "activity", "who": "user", "event": "speech_end"})

    def quiet_since(self) -> float:
        """Seconds since the loudspeaker last had anything to play."""
        self.speaker.advance()
        if self.speaker.queue and not self.speaker.paused:
            return 0.0
        track = self.speaker.track
        tail = track[-RATE * 3 :]
        for back in range(len(tail) - 1, -1, -1):
            if abs(tail[back]) > VOICED:
                return (len(tail) - 1 - back) / RATE
        return 3.0

    def of(self, kind: str) -> list[tuple[float, dict]]:
        return [(at, msg) for at, msg in self.messages if msg.get("type") == kind]

    def recording(self, path: Path) -> None:
        """Left = the caller, right = the receptionist, both on the wall clock."""
        right = self.speaker.track
        left = array.array("h", bytes(len(right) * 2))
        for start, pcm in self.caller_audio:
            samples = array.array("h")
            samples.frombytes(pcm[: len(pcm) // 2 * 2])
            at = max(0, int((start - self.speaker.t0) * RATE))
            samples = samples[: max(0, len(left) - at)]
            left[at : at + len(samples)] = samples
        stereo = array.array("h", bytes(len(right) * 4))
        stereo[0::2] = left
        stereo[1::2] = right
        with wave.open(str(path), "wb") as out:
            out.setnchannels(2)
            out.setsampwidth(2)
            out.setframerate(RATE)
            out.writeframes(stereo.tobytes())


# ---------------------------------------------------------------------------
# The caller: a recorded voice and a scripted transcriber
# ---------------------------------------------------------------------------


class ScriptedSTT:
    """Stands in for the transcriber: the harness says what it "heard" and when."""

    profile_name = "scripted"

    def __init__(self, on_event: Any) -> None:
        self._on_event = on_event

    async def start(self) -> None:
        await self._on_event(STTEvent("ready", message="scripted"))

    async def send_audio(self, pcm: bytes) -> None:
        return None

    async def set_keyterms(self, terms: list[str]) -> None:
        return None

    async def close(self) -> None:
        return None

    async def emit(self, kind: str, text: str = "", prob: float | None = None) -> None:
        await self._on_event(STTEvent(kind, text, prob))


_SPEECH_SERVER = r"""
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(24000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
[Console]::Out.WriteLine('ready'); [Console]::Out.Flush()
while ($true) {
  $line = [Console]::In.ReadLine()
  if ($line -eq $null) { break }
  $parts = $line.Split("`t", 3)
  try {
    $s.SelectVoice($parts[0]); $s.Rate = [int]$parts[1]
    $ms = New-Object System.IO.MemoryStream
    $s.SetOutputToAudioStream($ms, $fmt); $s.Speak($parts[2]); $s.SetOutputToNull()
    [Console]::Out.WriteLine([Convert]::ToBase64String($ms.ToArray()))
  } catch { [Console]::Out.WriteLine('!' + $_.Exception.Message) }
  [Console]::Out.Flush()
}
"""


class LocalVoice:
    """Windows' built-in speech synthesizer behind the engine's text-to-speech interface.

    A stand-in for when the ElevenLabs quota is spent: real, intelligible speech, made on
    this machine. It answers faster than a network voice would, so each sentence's audio is
    held back until ElevenLabs' measured first-audio delay has passed.
    """

    sample_rate = RATE

    def __init__(self, voice: str, *, rate: int = 2, first_audio_s: float = VOICE_FIRST_AUDIO_S) -> None:
        self.voice, self.rate, self.first_audio_s = voice, rate, first_audio_s
        self._process: Any = None
        self._lock = asyncio.Lock()

    async def _start(self) -> None:
        self._process = await asyncio.create_subprocess_exec(
            "powershell", "-NoProfile", "-NonInteractive", "-Command", _SPEECH_SERVER,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, limit=64 * 1024 * 1024,
        )  # fmt: skip
        if (await self._process.stdout.readline()).strip() != b"ready":
            raise TTSError("The local speech synthesizer did not start.")

    async def speak(self, text: str) -> bytes:
        text = " ".join(text.replace("\u2019", "'").replace("\u2014", ", ").split())
        async with self._lock:
            if self._process is None:
                await self._start()
            self._process.stdin.write(f"{self.voice}\t{self.rate}\t{text}\n".encode("utf-8"))
            await self._process.stdin.drain()
            reply = (await self._process.stdout.readline()).strip()
        if not reply or reply.startswith(b"!"):
            raise TTSError(f"Local speech synthesizer: {reply[1:].decode(errors='replace') or 'no answer'}")
        return base64.b64decode(reply)

    async def open(self) -> "LocalStream":
        return LocalStream(self)

    def prewarm(self) -> None:
        if self._process is None:
            asyncio.ensure_future(self.speak("ready"))

    async def close(self) -> None:
        process, self._process = self._process, None
        if process is not None:
            try:
                process.stdin.close()
                await asyncio.wait_for(process.wait(), 3)
            except Exception:
                process.kill()


class LocalStream:
    def __init__(self, voice: LocalVoice) -> None:
        self._voice = voice
        self._queue: asyncio.Queue[tuple[str, float] | None] = asyncio.Queue()
        self._audio_ms = 0.0
        self._aborted = False

    async def send_text(self, text: str, flush: bool = False) -> None:
        if not self._aborted and text.strip():
            self._queue.put_nowait((text, now()))

    async def finish(self) -> None:
        self._queue.put_nowait(None)

    async def abort(self) -> None:
        self._aborted = True
        self._queue.put_nowait(None)

    async def chunks(self):
        while True:
            item = await self._queue.get()
            if item is None or self._aborted:
                return
            text, sent = item
            pcm = await self._voice.speak(text)
            await _sleep_until(sent + self._voice.first_audio_s)
            if self._aborted:
                return
            duration = len(pcm) / (RATE * 2) * 1000
            starts = [self._audio_ms + index * duration / max(1, len(text)) for index in range(len(text))]
            self._audio_ms += duration
            yield TTSChunk(pcm, starts)


class CallerVoice(ElevenTTS):
    def _url(self) -> str:
        params = {"model_id": self.settings.eleven_tts_model, "output_format": f"pcm_{RATE}", "auto_mode": "true", "inactivity_timeout": "60"}
        return f"wss://{self.settings.eleven_host}/v1/text-to-speech/{self.settings.eleven_voice_id}/stream-input?{urlencode(params)}"

    def prewarm(self) -> None:
        return None


def voiced_span(pcm: bytes) -> tuple[int, int]:
    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) // 2 * 2])
    loud = [i for i in range(0, len(samples), 8) if abs(samples[i]) > VOICED]
    if not loud:
        return 0, len(pcm)
    return max(0, loud[0] - 240) * 2, min(len(samples), loud[-1] + 240) * 2


async def caller_audio(settings: Any, text: str, voice_id: str, local: bool) -> bytes:
    """The caller's line as speech, cached on disk so repeat runs say exactly the same thing."""
    cache = ROOT / "evals" / "audio_cache" / "dead_air"
    cache.mkdir(parents=True, exist_ok=True)
    model = "local" if local else settings.eleven_tts_model
    path = cache / (hashlib.sha256(f"{voice_id}|{model}|{text}".encode()).hexdigest()[:16] + ".pcm")
    if path.exists():
        return path.read_bytes()
    voice: Any = LocalVoice(voice_id, first_audio_s=0.0) if local else CallerVoice(dataclasses.replace(settings, eleven_voice_id=voice_id))
    try:
        stream = await voice.open()
        await stream.send_text(text, flush=True)
        await stream.finish()
        audio = bytearray()
        async for chunk in stream.chunks():
            audio += chunk.audio
    finally:
        await voice.close()
    start, end = voiced_span(bytes(audio))
    pcm = bytes(audio[start:end])
    path.write_bytes(pcm)
    return pcm


async def caller_says(line: PhoneLine, stt: ScriptedSTT, said: str, heard: str, pcm: bytes) -> tuple[float, float]:
    """Play one caller line down the line. Returns (speech start, speech end) on the wall clock."""
    duration = len(pcm) / (RATE * 2)
    start = now()
    line.caller_audio.append((start, pcm))
    await line.caller_started()
    words = heard.split()
    for index in range(1, len(words) + 1):
        due = start + duration * index / len(words) + 0.25
        if due < start + STT_FIRST_WORDS_S and index < len(words):
            continue  # the transcriber has not produced anything this early
        await _sleep_until(min(due, start + duration + 0.3))
        await stt.emit("partial", " ".join(words[:index]).rstrip(".?!,"), 0.1)
        if index == len(words) - 1:
            await _sleep_until(start + duration)
    end = start + duration
    await _sleep_until(end + 0.1)
    await line.caller_stopped()
    await _sleep_until(end + STT_PROBABLY_DONE_S)
    await stt.emit("eager_eot", heard, 0.7)
    await _sleep_until(end + STT_DONE_S)
    await stt.emit("committed", heard)
    return start, end


async def _sleep_until(wall: float) -> None:
    delay = wall - now()
    if delay > 0:
        await asyncio.sleep(delay)


# ---------------------------------------------------------------------------
# One call
# ---------------------------------------------------------------------------


def silences(track: array.array, t0: float, start: float, end: float) -> list[tuple[float, float]]:
    """(offset from `start` in s, length in s) for every stretch of the track with nothing audible."""
    first = max(0, int((start - t0) * RATE))
    last = min(len(track), int((end - t0) * RATE))
    gaps: list[tuple[float, float]] = []
    quiet_from: int | None = first
    for at in range(first, last, FRAME):
        frame = track[at : at + FRAME]
        loud = bool(frame) and (max(frame) > VOICED or min(frame) < -VOICED)
        if loud and quiet_from is not None:
            gaps.append(((quiet_from - first) / RATE, (at - quiet_from) / RATE))
            quiet_from = None
        elif not loud and quiet_from is None:
            quiet_from = at
    if quiet_from is not None and last > quiet_from:
        gaps.append(((quiet_from - first) / RATE, (last - quiet_from) / RATE))
    return gaps


def without_caller(gaps: list, spoke: dict | None) -> list[tuple[float, float]]:
    """Silences with the stretch in which the caller was speaking taken out: that is not dead air."""
    if not spoke:
        return [(at, length) for at, length in gaps]
    start, end = spoke["start_s"], spoke["end_s"]
    out: list[tuple[float, float]] = []
    for at, length in gaps:
        if at + length <= start or at >= end:
            out.append((at, length))
            continue
        if at < start:
            out.append((at, round(start - at, 2)))
        if at + length > end:
            out.append((end, round(at + length - end, 2)))
    return out


def first_sound_after(track: array.array, t0: float, after: float) -> float | None:
    for at in range(max(0, int((after - t0) * RATE)), len(track), 8):
        if abs(track[at]) > VOICED:
            return t0 + at / RATE
    return None


def last_sound(track: array.array, t0: float) -> float:
    for at in range(len(track) - 1, -1, -8):
        if abs(track[at]) > VOICED:
            return t0 + at / RATE
    return t0


def _engine_idle(call: Any) -> bool:
    active = getattr(call, "active", None)
    waiting = getattr(call, "lookups_in_flight", lambda: 0)()
    return not (active is not None and active.live) and call.spec is None and not call.pending and not call.partial and not waiting


async def place_call(scenario: str, case: str, settings: Any, brain: ClaudeBrain, voice_id: str, out_dir: Path, local: bool) -> dict:
    spec = SCENARIOS[scenario]
    delay = CASES[case]
    ehr = EHR(now_fn=lambda: NOW)
    registry = ToolRegistry(ehr, latency_ms=int(delay * 1000))
    state = AppState(settings=settings, ehr=ehr, registry=registry, brain=brain)
    line = PhoneLine()
    call = CascadeCall(state, ClientChannel(line), spec["caller_phone"], tts=LocalVoice(LOCAL_AGENT_VOICE) if local else None)
    stt = ScriptedSTT(call._stt_event)
    call.stt = stt
    runs: list[Any] = []
    launch = call._launch

    def capture(run: Any) -> None:
        runs.append(run)
        launch(run)

    call._launch = capture
    sentences: list[tuple[float, Any, Any, int]] = []  # (when, response, round or "filler", its place in the response)
    say = call._say

    async def noted(run: Any, stream: Any, round_index: Any, sentence: str, flush: bool = False) -> None:
        sentences.append((now(), run, round_index, len(run.tracker.segments)))
        await say(run, stream, round_index, sentence, flush)

    call._say = noted
    line.start(call)
    ask = await caller_audio(settings, ASK, voice_id, local)
    butt_in = await caller_audio(settings, BUTT_IN, voice_id, local) if "butt_in_after_s" in spec else b""

    line.speaker.t0 = now()
    runner = asyncio.ensure_future(call.run({"type": "start", "engine": "cascade"}))
    result: dict = {"scenario": scenario, "case": case, "what": spec["what"], "lookup_delay_s": None if delay >= NEVER_S else delay}
    try:
        # The greeting, then a beat, then the caller.
        await asyncio.wait_for(line.ready.wait(), 20)
        greeted = now()
        while not (line.speaker.drained and _engine_idle(call)) and now() - greeted < 20:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.5)
        asked_at, stopped_at = await caller_says(line, stt, ASK, ASK_HEARD, ask)
        result["caller_speech_s"] = round(stopped_at - asked_at, 2)

        butted: tuple[float, float] | None = None
        if butt_in:
            # Wait for the lookup to be under way, then speak over the wait.
            while not line.of("tool") and not _lookup_started(runs, call) and now() - stopped_at < 10:
                await asyncio.sleep(0.02)
            await asyncio.sleep(spec["butt_in_after_s"])
            butted = await caller_says(line, stt, BUTT_IN, BUTT_IN, butt_in)

        # The turn is over when the lookup has come back (or been given up on), she has
        # said her piece, and the line has been quiet for a second.
        gave_up = False
        while True:
            await asyncio.sleep(0.05)
            if call.ended.is_set():
                break
            answered = bool(line.of("tool"))
            if answered and _engine_idle(call) and line.quiet_since() >= 1.0:
                break
            if now() - stopped_at > GIVE_UP_S:
                gave_up = True
                break
        finished_at = now()
    finally:
        await line.stop()
        if not call.ended.is_set():
            await call.on_client_json({"type": "hangup", "reason": "test finished"})
        try:
            await asyncio.wait_for(asyncio.shield(runner), 3)
        except (asyncio.TimeoutError, Exception):
            runner.cancel()  # the unchanged engine waits for a lookup in flight before it will hang up
            await asyncio.gather(runner, return_exceptions=True)

    track, t0 = line.speaker.track, line.speaker.t0
    tools = [(at, msg) for at, msg in line.of("tool")]
    lookup_done = tools[0][0] if tools else None
    reply_end = finished_at if gave_up else last_sound(track, t0)
    measure_from = butted[1] if butted else stopped_at
    def rel(at: float | None) -> float | None:
        return None if at is None else round(at - stopped_at, 2)

    spoke_again = None if butted is None else {"start_s": rel(butted[0]), "end_s": rel(butted[1])}
    gaps = without_caller(silences(track, t0, stopped_at, reply_end), spoke_again)
    first_sound = first_sound_after(track, t0, stopped_at)
    result_sound = _result_sound(line, track, t0, sentences) if lookup_done is not None else None
    longest = max(gaps, key=lambda g: g[1]) if gaps else (0.0, 0.0)

    result.update(
        gave_up=gave_up,
        errors=line.errors,
        first_sound_s=rel(first_sound),
        lookup_done_s=rel(lookup_done),
        result_sound_s=rel(result_sound),
        turn_s=None if gave_up else rel(reply_end),
        waited_s=rel(reply_end),
        longest_silence_s=round(longest[1], 2),
        longest_silence_at_s=round(longest[0], 2),
        silences_over_half_s=[(round(at, 2), round(length, 2)) for at, length in gaps if length >= 0.5],
        said=_said(line, stopped_at),
        tools=[{"at_s": rel(at), "name": m.get("name"), "ok": m.get("ok"), "ms": m.get("ms"), "result": m.get("result")} for at, m in tools],
        stages=_stages(runs, stopped_at),
        butt_in=None if butted is None else {"start_s": rel(butted[0]), "end_s": rel(butted[1]), "answer_sound_s": rel(first_sound_after(track, t0, measure_from))},
        notes=[m.get("message") for _, m in line.of("event") if m.get("level") == "error"],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    line.recording(out_dir / f"{scenario}-{case}.wav")
    (out_dir / f"{scenario}-{case}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def _lookup_started(runs: list[Any], call: Any) -> bool:
    return any(key.startswith("tools") and key.endswith("_start") for run in runs for key in run.marks)


def _result_sound(line: PhoneLine, track: array.array, t0: float, sentences: list[tuple]) -> float | None:
    """When the caller first heard words about what the lookup found (or that it had been given up on).

    That is the first sentence a response handed to the voice once its lookup was back,
    leaving out anything said only to fill the wait.
    """
    for said_at, run, key, place in sentences:
        back = [value for name, value in run.marks.items() if name == "owed_back" or (name.startswith("tools") and name.endswith("_done"))]
        if key == "filler" or not back or said_at < min(back) - 0.001 or place >= len(run.tracker.segments):
            continue
        starts = run.tracker.char_starts_ms
        segment = run.tracker.segments[place]
        if segment.start >= len(starts):
            continue
        began = line.speaker.heard_at(run.id, starts[segment.start])
        if began is not None:
            return first_sound_after(track, t0, began)
    return None


def _said(line: PhoneLine, zero: float) -> list[dict]:
    out: list[dict] = []
    for at, msg in line.of("caption"):
        if msg.get("role") != "agent" or not (msg.get("text") or "").strip():
            continue
        if msg.get("mode") == "append":
            out.append({"at_s": round(at - zero, 2), "text": msg["text"].strip()})
        elif msg.get("interrupted"):
            out.append({"at_s": round(at - zero, 2), "text": msg["text"].strip(), "cut_short": True})
    return out


def _stages(runs: list[Any], zero: float) -> list[dict]:
    """The engine's own marks for every response that used a tool, relative to the caller stopping."""
    out = []
    for run in runs:
        marks = run.marks
        if not any(key.startswith("tools") for key in marks):
            continue

        def at(name: str) -> float | None:
            return round(marks[name] - zero, 3) if name in marks else None

        def span(start: str, end: str) -> int | None:
            return round((marks[end] - marks[start]) * 1000) if start in marks and end in marks else None

        out.append(
            {
                "response": run.id,
                "kind": run.kind,
                "cancelled": run.cancelled,
                "drafted_at_s": at("created"),
                "confirmed_at_s": at("confirmed"),
                "model_decides_ms": span("llm0_start", "llm0_done"),
                "model_first_words_ms": span("llm0_start", "llm0_first_text"),
                "ack_to_voice_at_s": at("say0_first"),
                "ack_voice_first_audio_ms": span("say0_first", "audio0_first"),
                "tool_started_at_s": at("tools0_start"),
                "tool_ms": span("tools0_start", "tools0_done"),
                "model_phrases_first_words_ms": span("llm1_start", "llm1_first_text"),
                "model_phrases_first_sentence_ms": span("llm1_start", "say1_first"),
                "model_phrases_done_ms": span("llm1_start", "llm1_done"),
                "result_voice_first_audio_ms": span("say1_first", "audio1_first"),
                "tool_done_to_result_audio_ms": span("tools0_done", "audio1_first"),
                "marks": {name: round(value - zero, 3) for name, value in sorted(marks.items(), key=lambda item: item[1])},
            }
        )
    return out


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _s(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f} s"


def describe(result: dict) -> str:
    if result.get("gave_up"):
        outcome = f"still waiting when the test gave up at {GIVE_UP_S:.0f} s"
    else:
        outcome = f"turn {_s(result['turn_s'])}"
    return (
        f"{result['scenario']:<5} {result['case']:<8} first sound {_s(result['first_sound_s']):>7}   result {_s(result['result_sound_s']):>7}   "
        f"longest silence {_s(result['longest_silence_s']):>7}   {outcome}"
    )


def summary_table(results: list[dict]) -> str:
    rows = [
        "| Scenario | Lookup takes | First sound | First word of the result | Longest silence | Turn ends |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        takes = "never answers" if r["lookup_delay_s"] is None else f"{r['lookup_delay_s']:.0f} s"
        turn = f"not by {GIVE_UP_S:.0f} s" if r.get("gave_up") else _s(r["turn_s"])
        silence = (">= " if r.get("gave_up") else "") + _s(r["longest_silence_s"])
        rows.append(f"| {r['scenario']} | {takes} | {_s(r['first_sound_s'])} | {_s(r['result_sound_s'])} | {silence} | {turn} |")
    return "\n".join(rows)


def stage_table(results: list[dict]) -> str:
    """Where the time goes, from the response that answered the caller in each call."""
    columns = [
        ("model_decides_ms", "Model decides to call the tool"),
        ("tool_ms", "The tool"),
        ("model_phrases_first_words_ms", "Model, result in: first words"),
        ("model_phrases_first_sentence_ms", "Model, result in: first whole sentence"),
        ("result_voice_first_audio_ms", "Voice: sentence in, first audio out"),
        ("tool_done_to_result_audio_ms", "Tool back to first audio of the result"),
    ]
    rows = ["| Lookup takes | " + " | ".join(title for _, title in columns) + " |", "|---|" + "---|" * len(columns)]
    collected: dict[str, list[float]] = {key: [] for key, _ in columns}
    for r in results:
        stages = [s for s in r.get("stages", []) if not s["cancelled"] and s["tool_ms"] is not None]
        if not stages:
            continue
        stage = stages[-1]
        takes = "never answers" if r["lookup_delay_s"] is None else f"{r['lookup_delay_s']:.0f} s"
        cells = []
        for key, _ in columns:
            value = stage.get(key)
            cells.append("-" if value is None else f"{value} ms")
            if value is not None and key != "tool_ms":
                collected[key].append(value)
        rows.append(f"| {r['scenario']} {takes} | " + " | ".join(cells) + " |")
    medians = ["-" if key == "tool_ms" or not collected[key] else f"{statistics.median(collected[key]):.0f} ms" for key, _ in columns]
    rows.append("| **median** | " + " | ".join(medians) + " |")
    return "\n".join(rows)


def compare(before_dir: Path, after_dir: Path) -> str:
    def load(directory: Path) -> dict[tuple[str, str], dict]:
        return {(r["scenario"], r["case"]): r for r in json.loads((directory / "results.json").read_text(encoding="utf-8"))}

    before, after = load(before_dir), load(after_dir)
    rows = [
        "| Scenario | Lookup takes | Longest silence, before | after | First word of the result, before | after | Turn ends, before | after |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def turn(r: dict | None) -> str:
        if r is None:
            return "-"
        return f"not by {GIVE_UP_S:.0f} s" if r.get("gave_up") else _s(r["turn_s"])

    def silence(r: dict | None) -> str:
        if r is None:
            return "-"
        gaps = without_caller(r.get("silences_over_half_s") or [], r.get("butt_in"))
        longest = max((length for _, length in gaps), default=r["longest_silence_s"])
        return (">= " if r.get("gave_up") else "") + _s(longest)

    for key in sorted(set(before) | set(after), key=lambda k: (list(SCENARIOS).index(k[0]), list(CASES).index(k[1]))):
        b, a = before.get(key) or before.get(("cold", key[1])) if key[0] == "warm" else before.get(key), after.get(key)
        takes = "never answers" if CASES[key[1]] >= NEVER_S else f"{CASES[key[1]]:.0f} s"
        rows.append(
            f"| {key[0]} | {takes} | {silence(b)} | {silence(a)} | {_s(b and b['result_sound_s'])} | {_s(a and a['result_sound_s'])} | {turn(b)} | {turn(a)} |"
        )
    return "\n".join(rows)


def save(out_dir: Path, results: list[dict], settings: Any, local: bool) -> str:
    """Merge these results into the folder's results.json and rewrite its summary. Returns the summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = out_dir / "results.json"
    merged = {(r["scenario"], r["case"]): r for r in (json.loads(existing.read_text(encoding="utf-8")) if existing.exists() else [])}
    merged.update({(r["scenario"], r["case"]): r for r in results})
    ordered = sorted(merged.values(), key=lambda r: (list(SCENARIOS).index(r["scenario"]), list(CASES).index(r["case"])))
    existing.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")
    text = "\n\n".join(
        [
            f"Cascade engine, brain `{settings.claude_model}`, voice "
            + (f"this machine's built-in speech, held to ElevenLabs' measured first-audio delay ({VOICE_FIRST_AUDIO_S * 1000:.0f} ms)" if local else f"`{settings.eleven_tts_model}`")
            + ". Times are from the moment the caller stops speaking.",
            summary_table(ordered),
            "Where the time goes in the turn (the engine's own marks):",
            stage_table(ordered),
        ]
    )
    (out_dir / "summary.md").write_text(text + "\n", encoding="utf-8")
    return text


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--label", default="run", help="name of the output folder under evals/out/dead_air/")
    parser.add_argument("--scenario", action="append", choices=list(SCENARIOS), help="default: cold")
    parser.add_argument("--only", action="append", choices=list(CASES), help="run only these lookup delays")
    parser.add_argument("--voice", choices=["local", "eleven"], default="local", help="local = this machine's built-in voices, timed like ElevenLabs; eleven = ElevenLabs itself")
    parser.add_argument("--caller-voice", help="voice for the caller (an ElevenLabs voice id, or a Windows voice name with --voice local)")
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"), help="print the before/after table for two labels")
    args = parser.parse_args()
    base = ROOT / "evals" / "out" / "dead_air"
    if args.compare:
        print(compare(base / args.compare[0], base / args.compare[1]))
        return 0

    settings = get_settings()
    local = args.voice == "local"
    missing = [name for name in settings.engine_status()["cascade"]["missing"] if not (local and name == "ELEVENLABS_API_KEY")]
    if settings.mock or missing:
        print("This needs the real providers. Missing: " + (", ".join(missing) or "MOCK must be off"))
        return 2
    caller_voice = args.caller_voice or (LOCAL_CALLER_VOICE if local else CALLER_VOICE)
    out_dir = base / args.label
    settings = dataclasses.replace(settings, log_dir=out_dir / "logs", ehr_latency_ms=0)
    brain = ClaudeBrain(settings)
    results: list[dict] = []
    for scenario in args.scenario or ["cold"]:
        for case in args.only or list(CASES):
            if scenario == "talks" and case not in ("12s",) and not args.only:
                continue  # one long lookup is enough to show what happens when the caller speaks during it
            try:
                result = await place_call(scenario, case, settings, brain, caller_voice, out_dir, local)
            except Exception as err:
                print(f"{scenario} {case}: failed: {type(err).__name__}: {err}")
                continue
            results.append(result)
            save(out_dir, results, settings, local)  # after every call, so an interrupted run keeps what it measured
            print(describe(result), flush=True)
            for line in result["said"]:
                print(f"        {line['at_s']:>6.2f} s  {line['text']}" + ("  [cut short]" if line.get("cut_short") else ""))
            for note in result["errors"] + result["notes"]:
                print(f"        ! {note}")

    text = save(out_dir, results, settings, local)
    print("\n" + text)
    print(f"\nRecordings and details: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
