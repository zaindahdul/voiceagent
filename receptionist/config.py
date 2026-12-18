"""Runtime settings, read once from the environment (and `.env` in the repo root).

Every knob that changes how the receptionist sounds or how fast it answers lives
here so a reviewer can tune it without reading the engines.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
# Every engine in the repo. Which of them the page offers is `Settings.offered_engines`.
ENGINE_IDS = ("live", "live-claude", "cascade")
# A hosted server holds paid API keys behind this code, so a guessable one is not accepted.
MIN_ACCESS_CODE_LENGTH = 12

load_dotenv(ROOT / ".env")


def _str(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _choice(name: str, default: str, allowed: tuple[str, ...]) -> str:
    value = _str(name, default).lower()
    return value if value in allowed else default


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    try:
        return float(raw) if raw and raw.strip() else default
    except ValueError:
        return default


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    try:
        return int(raw) if raw and raw.strip() else default
    except ValueError:
        return default


def _hosted() -> bool:
    """HOSTED=1 is set by main.py, the entry point a serverless host (Vercel) imports."""
    return _bool("HOSTED", False)


def _default_log_dir() -> Path:
    # A serverless host only lets the app write to its temp directory.
    return Path(tempfile.gettempdir()) / "receptionist-calls" if _hosted() else ROOT / "logs" / "calls"


def _anthropic_credentials_present() -> bool:
    if _str("ANTHROPIC_API_KEY") or _str("ANTHROPIC_AUTH_TOKEN"):
        return True
    # A browser sign-in made with `ant auth login` is stored as a profile on disk.
    profiles = Path.home() / ".config" / "anthropic"
    try:
        return profiles.is_dir() and any(profiles.iterdir())
    except OSError:
        return False


@dataclass
class Settings:
    # --- server ---------------------------------------------------------
    host: str = field(default_factory=lambda: _str("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _int("PORT", 8000))
    log_dir: Path = field(default_factory=lambda: Path(_str("LOG_DIR", str(_default_log_dir()))))
    # MOCK=1 swaps every paid provider for a local fake (beeps instead of a voice).
    # Used by the test-suite and for poking at the UI without keys.
    mock: bool = field(default_factory=lambda: _bool("MOCK", False))
    # Which engines the page offers and the call socket accepts, comma-separated. Blank
    # means GPT-Live alone. The other two ("live-claude", the same voice with Claude as
    # its backend, and "cascade", speech-to-text -> Claude -> text-to-speech) are still in
    # the repo and come back with ENGINES=live,live-claude,cascade.
    engines: str = field(default_factory=lambda: _str("ENGINES"))

    # --- hosting (a shared link instead of localhost) -------------------
    hosted: bool = field(default_factory=_hosted)
    # When set, the page, its API and the call socket are only open to a browser
    # that has presented this code (typed in, or as a link ending in ?code=...).
    # The server holds the API keys, so a public deployment should always set it.
    access_code: str = field(default_factory=lambda: _str("ACCESS_CODE"))
    # End each call cleanly after this many seconds (0 = no limit). Serverless hosts
    # close a connection at a fixed age (300 s on Vercel's Hobby plan), which would
    # otherwise cut the caller off mid-sentence with no explanation.
    max_call_seconds: int = field(default_factory=lambda: _int("MAX_CALL_SECONDS", 270 if _hosted() else 0))
    # Most calls allowed at once (0 = no limit). Bounds how fast a leaked link could run up a bill.
    max_concurrent_calls: int = field(default_factory=lambda: _int("MAX_CONCURRENT_CALLS", 3 if _hosted() else 0))

    # --- credentials ----------------------------------------------------
    openai_api_key: str = field(default_factory=lambda: _str("OPENAI_API_KEY"))
    elevenlabs_api_key: str = field(default_factory=lambda: _str("ELEVENLABS_API_KEY"))
    # The Anthropic SDK resolves its own credentials (ANTHROPIC_API_KEY, or an
    # `ant auth login` profile), so we only record whether a key is in the env.
    anthropic_api_key_set: bool = field(default_factory=lambda: _anthropic_credentials_present())

    # --- engine 1: GPT-Live (full-duplex voice) + delegated backend -----
    live_model: str = field(default_factory=lambda: _str("LIVE_MODEL", "gpt-live-1.1"))
    live_voice: str = field(default_factory=lambda: _str("LIVE_VOICE", "marin"))
    live_backend_model: str = field(default_factory=lambda: _str("LIVE_BACKEND_MODEL", "gpt-6-luna"))
    live_backend_effort: str = field(default_factory=lambda: _str("LIVE_BACKEND_EFFORT", "low"))
    # Milliseconds GPT-Live waits before it auto-acknowledges a delegation
    # ("let me check"). -1 keeps the API default.
    live_ack_delay_ms: int = field(default_factory=lambda: _int("LIVE_ACK_DELAY_MS", -1))

    # --- Claude (cascade brain, and optional GPT-Live delegate) ---------
    claude_model: str = field(default_factory=lambda: _str("BRAIN_MODEL", "claude-haiku-5-5"))
    # Thinking is off for voice turns, which the API allows only at low/medium/high effort.
    claude_effort: str = field(default_factory=lambda: _choice("BRAIN_EFFORT", "low", ("low", "medium", "high")))
    claude_max_tokens: int = field(default_factory=lambda: _int("BRAIN_MAX_TOKENS", 1024))

    # --- engine 2: cascade (ElevenLabs STT -> Claude -> ElevenLabs TTS) -
    eleven_voice_id: str = field(default_factory=lambda: _str("ELEVENLABS_VOICE_ID", "cgSgspJ2msm6clMCkdW9"))
    eleven_tts_model: str = field(default_factory=lambda: _str("ELEVENLABS_TTS_MODEL", "eleven_flash_v2_5"))
    eleven_tts_speed: float = field(default_factory=lambda: _float("ELEVENLABS_TTS_SPEED", 1.0))
    eleven_stt_model: str = field(default_factory=lambda: _str("ELEVENLABS_STT_MODEL", "scribe_v3_live"))
    eleven_host: str = field(default_factory=lambda: _str("ELEVENLABS_HOST", "api.elevenlabs.io"))
    stt_language: str = field(default_factory=lambda: _str("STT_LANGUAGE", "en"))
    # Scribe v3 Live predicts end-of-turn from context. `eager` is the probability at
    # which it reports "probably finished"; `end_of_turn` is where it closes its segment.
    # With TURN_DETECTION=semantic these are second opinions (see "turn detection" below);
    # with "transcriber" they are when a reply is drafted and when it is released.
    stt_eager_threshold: float = field(default_factory=lambda: _float("STT_EAGER_EOT_THRESHOLD", 0.6))
    stt_eot_threshold: float = field(default_factory=lambda: _float("STT_EOT_THRESHOLD", 0.9))
    # Silence fallback for turns the model does not predict.
    stt_vad_silence_secs: float = field(default_factory=lambda: _float("STT_VAD_SILENCE_SECS", 1.2))
    stt_chunk_ms: int = field(default_factory=lambda: _int("STT_CHUNK_MS", 80))
    speculative: bool = field(default_factory=lambda: _bool("SPECULATIVE_REPLIES", True))

    # --- turn detection (cascade) ---------------------------------------
    # "semantic": the caller's own words decide how long a silence must last before the
    # reply is spoken (receptionist/turn.py). "transcriber": wait for the transcriber's
    # end-of-turn, which in practice is its silence timer.
    turn_detection: str = field(default_factory=lambda: _choice("TURN_DETECTION", "semantic", ("semantic", "transcriber")))
    # Silence needed after a finished question, request or answer...
    turn_complete_wait_ms: int = field(default_factory=lambda: _int("TURN_COMPLETE_WAIT_MS", 1000))
    # ...after a finished sentence that gives nothing to act on yet ("Hi, Maya.")...
    turn_unsure_wait_ms: int = field(default_factory=lambda: _int("TURN_UNSURE_WAIT_MS", 1500))
    # ...and after a thought that is plainly unfinished ("I'd like to book a ...").
    turn_incomplete_wait_ms: int = field(default_factory=lambda: _int("TURN_INCOMPLETE_WAIT_MS", 3000))
    # The transcript runs a little behind the voice; a turn is not ended on words that
    # changed more recently than this.
    turn_settle_ms: int = field(default_factory=lambda: _int("TURN_SETTLE_MS", 300))
    # A reply takes about this long to become audio, so drafting starts this far ahead of
    # the moment the turn could end (at once, for the two shorter waits).
    turn_draft_lead_ms: int = field(default_factory=lambda: _int("TURN_DRAFT_LEAD_MS", 1500))
    # Speaking can start early; booking, moving or cancelling waits for this much silence,
    # so "yes ... actually, wait" still arrives in time.
    turn_action_wait_ms: int = field(default_factory=lambda: _int("TURN_ACTION_WAIT_MS", 1500))

    # --- interruption handling (cascade) --------------------------------
    # When the caller starts talking over the agent the browser pauses playback
    # at once. If no real words arrive in time, playback resumes.
    hold_max_ms: int = field(default_factory=lambda: _int("HOLD_MAX_MS", 2000))
    hold_after_speech_end_ms: int = field(default_factory=lambda: _int("HOLD_AFTER_SPEECH_END_MS", 900))
    # Ignore "interruptions" that are just the agent's own words leaking back
    # through the speakers into the microphone.
    echo_guard: bool = field(default_factory=lambda: _bool("ECHO_GUARD", True))
    # ...but only when the browser heard no voice at the microphone in this window.
    echo_voice_window_ms: int = field(default_factory=lambda: _int("ECHO_VOICE_WINDOW_MS", 2500))

    # --- nudging (both engines) -----------------------------------------
    nudge_first_s: float = field(default_factory=lambda: _float("NUDGE_FIRST_S", 8.0))
    nudge_second_s: float = field(default_factory=lambda: _float("NUDGE_SECOND_S", 10.0))
    nudge_final_s: float = field(default_factory=lambda: _float("NUDGE_FINAL_S", 10.0))
    # Used instead of nudge_first_s after the caller asks for a moment.
    nudge_patient_s: float = field(default_factory=lambda: _float("NUDGE_PATIENT_S", 25.0))

    # --- simulated EHR --------------------------------------------------
    practice_timezone: str = field(default_factory=lambda: _str("PRACTICE_TIMEZONE", "America/Los_Angeles"))
    # Artificial delay per EHR call, to hear how the agent covers slow lookups.
    ehr_latency_ms: int = field(default_factory=lambda: _int("EHR_LATENCY_MS", 0))

    # --- slow lookups (both engines; see lookups.py) ---------------------
    # No call to the practice system is waited on for longer than this. When it runs
    # out the caller is offered a text, a call back or another try instead of more waiting.
    # A little over 12 s, so that a lookup that takes 12 s still lands.
    lookup_timeout_s: float = field(default_factory=lambda: _float("LOOKUP_TIMEOUT_S", 13.0))
    # A check-in is spoken once a lookup has run this long...
    lookup_checkin_after_s: float = field(default_factory=lambda: _float("LOOKUP_CHECKIN_AFTER_S", 3.0))
    # ...and in any case before the line has been quiet for this long. At most
    # `lookup_max_checkins` per wait.
    lookup_max_silence_s: float = field(default_factory=lambda: _float("LOOKUP_MAX_SILENCE_S", 2.0))
    lookup_max_checkins: int = field(default_factory=lambda: _int("LOOKUP_MAX_CHECKINS", 2))
    # Read the caller's record (by caller ID) and the schedule as the call connects.
    lookup_prefetch: bool = field(default_factory=lambda: _bool("LOOKUP_PREFETCH", True))
    # How long a read of the schedule may be reused within a call (0 = never reuse anything).
    lookup_cache_s: float = field(default_factory=lambda: _float("LOOKUP_CACHE_S", 60.0))
    # Cascade: start a lookup while the caller is still speaking, once it is inevitable.
    lookup_early: bool = field(default_factory=lambda: _bool("LOOKUP_EARLY", True))
    # Cascade: read a plain search for openings straight from the result, with no second model pass.
    lookup_direct_offers: bool = field(default_factory=lambda: _bool("LOOKUP_DIRECT_OFFERS", True))

    # ------------------------------------------------------------------
    @property
    def access_problem(self) -> str:
        """Why a hosted server must stay shut, or "" when it may open.

        Hosted without a usable ACCESS_CODE would let anyone who finds the address
        place calls on the owner's keys, so that case is refused rather than served.
        """
        if not self.hosted or len(self.access_code) >= MIN_ACCESS_CODE_LENGTH:
            return ""
        if not self.access_code:
            return "ACCESS_CODE is not set"
        return f"ACCESS_CODE is shorter than {MIN_ACCESS_CODE_LENGTH} characters"

    @property
    def keys_location(self) -> str:
        """Where a missing API key should be added, for messages shown on the page."""
        return "the host's environment variables" if self.hosted else ".env"

    @property
    def offered_engines(self) -> tuple[str, ...]:
        """The engines a caller can pick, in the order the page shows them."""
        asked = [part.strip().lower() for part in self.engines.split(",")]
        chosen = tuple(engine for engine in ENGINE_IDS if engine in asked)
        if chosen:
            return chosen
        # MOCK=1 can only run the cascade's stand-in providers: GPT-Live's audio goes
        # straight from the browser to OpenAI, so there is nothing local to simulate.
        return ("cascade",) if self.mock else ("live",)

    def engine_status(self) -> dict[str, dict]:
        """Which engines can run with the credentials present."""
        if self.mock:
            # GPT-Live's audio runs browser-to-OpenAI, so there is nothing local to simulate.
            no_mock = {"ready": False, "missing": ["MOCK=0 (GPT-Live has no simulated mode)"]}
            return {"live": dict(no_mock), "live-claude": dict(no_mock), "cascade": {"ready": True, "missing": []}}
        live_missing = [] if self.openai_api_key else ["OPENAI_API_KEY"]
        claude_missing = [] if self.anthropic_api_key_set else ["ANTHROPIC_API_KEY"]
        eleven_missing = [] if self.elevenlabs_api_key else ["ELEVENLABS_API_KEY"]
        return {
            "live": {"ready": not live_missing, "missing": live_missing},
            "live-claude": {
                "ready": not (live_missing or claude_missing),
                "missing": live_missing + claude_missing,
            },
            "cascade": {
                "ready": not (claude_missing or eleven_missing),
                "missing": claude_missing + eleven_missing,
            },
        }


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
