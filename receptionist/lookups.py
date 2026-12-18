"""Slow lookups: what the caller hears while one runs, and how to need fewer of them.

The practice system can take seconds to answer. Left alone, that is seconds of dead air
after "one moment". Everything here exists to shrink that silence, and it is shared by
both engines:

* **Words for the wait** - a specific acknowledgement for each tool ("Let me check our
  cleaning openings for Tuesday"), a small rotation of check-ins for when it drags on, and
  the line that ends the wait when the system never answers.
* **Results worth saying** - a short spoken summary added to each lookup result (`say`),
  and for a plain search for openings, a complete reply that needs no second model pass.
* **Fewer trips** - `LookupCache`, one per call: what was read is remembered for a short
  while, an identical request joins the one already in flight, and the two things a call
  nearly always needs (the caller's record, by caller ID, and the schedule) are fetched
  the moment the call connects.
* **An earlier start** - `lookup_signal` spots, in a transcript still being spoken, the
  point at which a lookup has become inevitable.

Nothing here ever supplies a result that did not come from the practice system: a
remembered answer is the system's own earlier answer, checked for staleness, and the
identity gate in tools.py applies to it exactly as it does to a fresh one.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
import time
from datetime import date
from typing import Any, Awaitable, Callable

from .ehr import EHR, EHRError, VISIT_TYPES

# ---------------------------------------------------------------------------
# Words for the wait
# ---------------------------------------------------------------------------

_WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _day_phrase(args: dict) -> str:
    """ "for Tuesday afternoon" from a search's own arguments; "" when it has no particular day."""
    part = {"morning": " morning", "afternoon": " afternoon"}.get(str(args.get("time_of_day") or ""), "")
    try:
        first = date.fromisoformat(str(args.get("earliest_date") or ""))
    except ValueError:
        return f" in the{part}s" if part else ""
    if str(args.get("latest_date") or "") == first.isoformat():
        return f" for {_WEEKDAYS[first.weekday()]}{part}"
    return f" from {_WEEKDAYS[first.weekday()]}" + (f", {part.strip()}s" if part else "")


def acknowledgement(name: str, args: dict | None) -> str:
    """What to say as a tool call starts, when the model wrote nothing itself."""
    args = args if isinstance(args, dict) else {}
    if name == "find_patient":
        return "Let me pull up that record."
    if name == "list_appointments":
        return "Let me pull up those appointments."
    if name == "find_open_slots":
        visit = VISIT_TYPES.get(str(args.get("appointment_type") or "").strip().lower())
        what = f"{visit.label} openings" if visit else "openings"
        return f"Let me check our {what}{_day_phrase(args)}."
    return {
        "book_appointment": "Let me book that for you.",
        "reschedule_appointment": "Let me move that for you.",
        "cancel_appointment": "Okay, let me cancel that.",
        "register_patient": "Let me get you set up in our system.",
        "take_message": "Let me get that over to the team.",
    }.get(name, "")


# One short line after the first few seconds, and a second if it is still not back. They
# are deliberately brief: a result that lands while one is being said has to wait for it
# to end, so every extra word here is delay added to some answer. The second has a closing
# half, said only if the wait is about to reach the time limit.
CHECK_INS_FIRST = [
    "Still pulling that up for you.",
    "Still looking, just a moment.",
    "Bear with me, just a moment.",
]
CHECK_INS_SECOND = [
    ("Sorry for the wait, still on it.", "Thanks so much for bearing with me."),
    ("Thanks for your patience, still looking.", "I really appreciate you holding."),
    ("Sorry, it's still loading.", "Thank you for hanging in there with me."),
]

# Said the moment a result lands on a line that has been quiet a while. The model still
# needs most of a second to phrase what was found; this covers it, and is true whatever
# the result turns out to be.
BRIDGES = ["Okay, thank you.", "Alright, thanks.", "Okay, thanks for holding."]

# Said when the wait is called off. No model pass: the caller has waited long enough.
TIMEOUT_LINE = (
    "I'm sorry, our scheduling system isn't answering right now. I can have the front desk text or call you back "
    "with that, or I can try once more. Which would you like?"
)
TIMEOUT_LINE_CHANGE = (
    "I'm sorry, our scheduling system didn't confirm that, so I can't promise it went through. I can have the "
    "front desk text or call you to confirm, or I can try once more. Which would you like?"
)


class CheckIns:
    """Hands out check-in lines for one call, never the same one twice running."""

    def __init__(self) -> None:
        self._turn = 0
        self._bridges = 0

    def bridge(self) -> str:
        self._bridges += 1
        return BRIDGES[(self._bridges - 1) % len(BRIDGES)]

    def start(self) -> tuple[str, tuple[str, str]]:
        """The lines for one wait: (first check-in, (second check-in, its optional continuation))."""
        first = CHECK_INS_FIRST[self._turn % len(CHECK_INS_FIRST)]
        second = CHECK_INS_SECOND[self._turn % len(CHECK_INS_SECOND)]
        self._turn += 1
        return first, second


def timed_out(side_effect: bool) -> dict:
    """The tool result when the practice system did not answer inside the limit."""
    if side_effect:
        return {
            "error": "system_timeout",
            "message": (
                "The scheduling system did not confirm this in time, so it is NOT done. Do not tell the caller it "
                "went through. Apologize, and offer to have the front desk text or call back to confirm "
                "(take_message), or to try once more."
            ),
        }
    return {
        "error": "lookup_timed_out",
        "message": (
            "The scheduling system did not answer in time. Do not guess what it would have said. Apologize briefly "
            "and offer a choice instead of more waiting: a text or call back from the front desk with the answer "
            "(take_message), or trying once more."
        ),
    }


# ---------------------------------------------------------------------------
# Results worth saying
# ---------------------------------------------------------------------------


def _article(noun: str) -> str:
    return ("an " if noun[:1].lower() in "aeiou" else "a ") + noun


def _who(view: dict) -> str:
    return str(view.get("provider") or "").split(",")[0]  # "Jenna, one of our hygienists" -> "Jenna"


def _appointment(view: dict) -> str:
    when = str(view.get("when") or "")
    joiner = " " if when.startswith(("today", "tomorrow")) else " on "
    return f"{_article(str(view.get('description') or 'visit'))} with {_who(view)}{joiner}{when}"


def _slot(view: dict) -> str:
    return f"{view.get('when')} with {_who(view)}"


def summarize(name: str, data: dict) -> str | None:
    """A short spoken form of a lookup result, added to it as `say`."""
    if name == "find_open_slots":
        slots = data.get("slots") or []
        if len(slots) >= 2:
            return f"I have {_slot(slots[0])}, or {_slot(slots[1])}. Does either of those work?"
        if slots:
            return f"I have {_slot(slots[0])}. Does that work?"
        later = data.get("next_available")
        if later:
            return f"I don't have anything open in that window. The next opening is {_slot(later)}. Would that work?"
        return "I don't have anything open in that window. Would a different day work?"
    if name == "list_appointments":
        upcoming = data.get("upcoming_appointments") or []
        if not upcoming:
            return f"There are no upcoming appointments on file for {data.get('patient')}."
        if len(upcoming) == 1:
            return f"There is one appointment coming up: {_appointment(upcoming[0])}."
        return f"There are {len(upcoming)} appointments coming up: " + "; and ".join(_appointment(a) for a in upcoming) + "."
    if name == "find_patient" and data.get("status") == "verified":
        patient = data.get("patient") or {}
        upcoming = patient.get("upcoming_appointments") or []
        if not upcoming:
            return f"{patient.get('name')} is verified. Nothing is booked for them at the moment."
        return f"{patient.get('name')} is verified. Coming up: " + "; and ".join(_appointment(a) for a in upcoming) + "."
    return None


def direct_reply(name: str, data: dict) -> str | None:
    """A complete reply to the caller built from the result alone, where one exists.

    Only a search for openings qualifies: its answer has one sensible shape (offer up to
    two times, ask which works), so a second model pass would add delay and nothing else.
    """
    return summarize(name, data) if name == "find_open_slots" else None


# ---------------------------------------------------------------------------
# An earlier start: has the caller already said enough for a lookup?
# ---------------------------------------------------------------------------

_MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_YEAR = r"(?:(?:19|20)\d{2}|nineteen[\s-]+\w+|two thousand\b|twenty[\s-]+(?:oh|ten|eleven|twelve|thirteen|fourteen|fifteen|twenty)\b)"
_BIRTH_DATE = re.compile(rf"\b{_MONTH}\b.{{1,24}}\b{_YEAR}|\b\d{{1,2}}[/-]\d{{1,2}}[/-](?:19|20)?\d{{2}}\b", re.I)
_WANTS_A_TIME = re.compile(
    r"\b(openings?|available|availability|appointments?|book|schedule|reschedule|come in|get in|fit me in|squeeze me in)\b", re.I
)
_WHEN = re.compile(
    r"\b(today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|next week|this week|mornings?|afternoons?|"
    r"soonest|earliest|as soon as)\b",
    re.I,
)


_SECOND_THOUGHTS = re.compile(r"\d|\b(actually|i mean|no wait|wait|sorry|instead|rather|scratch that|or)\b", re.I)


def still_means_it(said_since: str) -> bool:
    """Do the words that followed an early lookup leave what it looked up untouched?

    False when the caller went on to give another number, date or day, or to correct
    themselves: the lookup may then be for something they no longer want.
    """
    return not (_SECOND_THOUGHTS.search(said_since) or _WHEN.search(said_since) or _BIRTH_DATE.search(said_since))


def lookup_signal(text: str) -> str | None:
    """Which lookup a transcript still in progress already makes inevitable, if any.

    "identity" once a date of birth has been said (the record will be needed), and
    "availability" once the caller has asked for a time and said roughly when.
    """
    if _BIRTH_DATE.search(text):
        return "identity"
    if _WANTS_A_TIME.search(text) and _WHEN.search(text):
        return "availability"
    return None


# ---------------------------------------------------------------------------
# Fewer trips: one call's memory of what it has read
# ---------------------------------------------------------------------------

Fetch = Callable[[], Awaitable[dict]]
RECORD_TTL_S = 600.0  # who a patient is changes rarely; a call is over long before this


class LookupCache:
    """What one call has read from the practice system, and what it is still waiting for.

    Three things are kept, each with the moment it was read and the system's change
    counter at that moment, and each is dropped the instant either says it may be stale:

    * exact results, by tool and arguments;
    * patient records (from a caller-ID prefetch or an earlier lookup), against which a
      later `find_patient` is verified here, with the same two-identifier rule;
    * the schedule, as of its last read, which answers any search for openings until it
      is `ttl_s` old or anything in the schedule changes. A booking always goes to the
      live system, which refuses a time that was taken in the meantime.

    A request that matches one already in flight joins it, and a `find_patient` or a
    search that could be settled by a read already under way takes whichever answer
    lands first. Fetches are shared, so one waiter giving up never cancels them.
    """

    def __init__(self, ehr: EHR, ttl_s: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self.ehr = ehr
        self.ttl_s = ttl_s
        self._clock = clock
        self._results: dict[str, tuple[dict, float, int, float]] = {}  # key -> (data, read at, system version, ttl)
        self._inflight: dict[str, asyncio.Task] = {}
        self._records: dict[str, tuple[float, int]] = {}  # patient id -> (read at, system version)
        self._schedule: tuple[float, int] | None = None
        self._patient_reads: set[asyncio.Task] = set()
        self._schedule_reads: set[asyncio.Task] = set()
        self._closed = False

    # -- freshness ------------------------------------------------------------
    def _is_fresh(self, read_at: float, version: int, ttl: float) -> bool:
        return version == self.ehr.version and self._clock() - read_at < ttl

    def _fresh_result(self, key: str) -> dict | None:
        entry = self._results.get(key)
        if entry is None:
            return None
        data, read_at, version, ttl = entry
        if not self._is_fresh(read_at, version, ttl):
            del self._results[key]
            return None
        return copy.deepcopy(data)

    def _known_patients(self) -> list:
        fresh = [pid for pid, (read_at, version) in self._records.items() if self._is_fresh(read_at, version, RECORD_TTL_S)]
        return [self.ehr.patients[pid] for pid in fresh if pid in self.ehr.patients]

    def _schedule_fresh(self) -> bool:
        return self._schedule is not None and self._is_fresh(*self._schedule, self.ttl_s)

    @staticmethod
    def key(name: str, args: dict) -> str:
        return name + json.dumps(args, sort_keys=True, default=str)

    # -- what the engines ask ---------------------------------------------------
    def may_be_instant(self, name: str) -> bool:
        """Could a call to this tool be answered without a trip? (Its arguments are not known yet.)"""
        if name == "find_patient":
            return bool(self._known_patients()) or any(not t.done() for t in self._patient_reads)
        if name == "find_open_slots":
            return self._schedule_fresh() or any(not t.done() for t in self._schedule_reads)
        if name == "list_appointments":
            return bool(self._known_patients())
        return False

    def is_instant(self, name: str, args: Any) -> bool:
        """Will this exact call be answered from what is already on hand?"""
        if not isinstance(args, dict):
            return False
        if self.key(name, _plain(args)) in self._results and self._fresh_result(self.key(name, _plain(args))) is not None:
            return True
        if name == "find_patient":
            return self._verify_here(args) is not None
        if name == "find_open_slots":
            return self._schedule_fresh()
        if name == "list_appointments":
            return str(args.get("patient_id") or "").strip().upper() in {p.id for p in self._known_patients()}
        return False

    # -- reading through the cache ------------------------------------------------
    async def get(self, name: str, args: dict, fetch: Fetch, answer_here: Callable[[], dict]) -> tuple[dict, str]:
        """The result for a read-only tool call, and where it came from ("cache" or "system").

        `fetch` makes the trip to the practice system. `answer_here` produces the same
        answer from the system's records with no trip, and is only used when what this
        call holds says those records have not changed since they were last read.
        """
        key = self.key(name, args)
        hit = self._fresh_result(key)
        if hit is not None:
            return hit, "cache"
        if name == "find_patient":
            return await self._settle(key, fetch, self._patient_reads, lambda: self._verify_here(args))
        if name == "find_open_slots":
            if self._schedule_fresh():
                return self._remember(name, args, answer_here()), "cache"
            return await self._settle(key, fetch, self._schedule_reads, lambda: answer_here() if self._schedule_fresh() else None)
        if name == "list_appointments" and self.is_instant(name, args):
            return self._remember(name, args, answer_here()), "cache"
        return await self._settle(key, fetch, set(), lambda: None)

    async def _settle(self, key: str, fetch: Fetch, others: set[asyncio.Task], here: Callable[[], dict | None]) -> tuple[dict, str]:
        """Start the trip (or join an identical one), and take whichever answer lands first."""
        answered = here()
        if answered is not None:
            return self._store(key, answered), "cache"
        own = self._inflight.get(key)
        if own is None:
            own = self._inflight[key] = asyncio.ensure_future(self._trip(key, fetch))
            own.add_done_callback(_retrieve)
            others.add(own)  # a later, differently worded request can be settled by this trip too
            own.add_done_callback(others.discard)
        waiting = {own, *[t for t in others if not t.done()]}
        while True:
            done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
            if own in done:
                return copy.deepcopy(own.result()), "system"
            waiting -= done
            answered = here()
            if answered is not None:
                return self._store(key, answered), "cache"

    async def _trip(self, key: str, fetch: Fetch) -> dict:
        try:
            data = await fetch()
        finally:
            self._inflight.pop(key, None)
        name = key.split("{", 1)[0]
        self._store(key, data)
        self._note(name, data)
        return data

    def _remember(self, name: str, args: dict, data: dict) -> dict:
        self._note(name, data)
        return self._store(self.key(name, args), data)

    def _store(self, key: str, data: dict) -> dict:
        ttl = self.ttl_s if key.startswith("find_open_slots") else RECORD_TTL_S
        self._results[key] = (copy.deepcopy(data), self._clock(), self.ehr.version, ttl)
        return data

    def _note(self, name: str, data: dict) -> None:
        """Keep what a result says about a patient or about the schedule, for later calls."""
        stamp = (self._clock(), self.ehr.version)
        if name == "find_open_slots":
            self._schedule = stamp
        elif name == "find_patient" and data.get("status") == "verified":
            self._records[data["patient"]["patient_id"]] = stamp

    def _verify_here(self, args: dict) -> dict | None:
        known = self._known_patients()
        if not known:
            return None
        try:
            result = self.ehr.find_patient(
                first_name=args.get("first_name"),
                last_name=args.get("last_name"),
                date_of_birth=args.get("date_of_birth"),
                phone=args.get("phone"),
                among=known,
            )
        except EHRError:
            return None
        return result if result.get("status") == "verified" else None

    # -- before anyone asks ---------------------------------------------------------
    def prefetch(self, trip: Callable[[], Awaitable[None]], caller_phone: str | None) -> None:
        """Start, as the call connects, the two reads it will almost certainly need.

        `trip` is one round trip to the practice system. The caller's record is read by
        caller ID; it is only ever given out once the caller has verified themselves.
        """
        if self._closed:
            return
        if caller_phone:
            self._background(self._read_caller(trip, caller_phone), self._patient_reads)
        self.refresh_schedule(trip)

    def refresh_schedule(self, trip: Callable[[], Awaitable[None]]) -> None:
        if not self._closed and not any(not t.done() for t in self._schedule_reads):
            self._background(self._read_schedule(trip), self._schedule_reads)

    def schedule_age(self) -> float | None:
        return None if not self._schedule_fresh() else self._clock() - self._schedule[0]

    async def _read_caller(self, trip: Callable[[], Awaitable[None]], phone: str) -> None:
        await trip()
        stamp = (self._clock(), self.ehr.version)
        for patient in self.ehr.patient_by_phone(phone):
            self._records[patient.id] = stamp

    async def _read_schedule(self, trip: Callable[[], Awaitable[None]]) -> None:
        await trip()
        self._schedule = (self._clock(), self.ehr.version)

    def _background(self, coro: Awaitable[None], group: set[asyncio.Task]) -> None:
        task = asyncio.ensure_future(coro)
        group.add(task)
        task.add_done_callback(group.discard)
        task.add_done_callback(_retrieve)

    def close(self) -> None:
        """The call is over: nothing still in flight is wanted any more."""
        self._closed = True
        for task in [*self._inflight.values(), *self._patient_reads, *self._schedule_reads]:
            task.cancel()


def _plain(args: dict) -> dict:
    return {k: v for k, v in args.items() if v is not None}


def _retrieve(task: asyncio.Task) -> None:
    """A shared read may fail or be cancelled with nobody left waiting; that is not an error to report."""
    if not task.cancelled():
        task.exception()
