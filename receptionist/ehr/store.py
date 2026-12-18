"""In-memory stand-in for a dental practice-management system (EHR).

It is deliberately small, but it behaves like the real thing in the ways that
matter for a voice agent: availability is sparse and provider-specific, a slot
can disappear between "offer" and "book", patients are matched from fuzzy,
speech-recognized identifiers, and nothing about a patient is returned until two
identifiers match.

Everything is deterministic for a given calendar day, so a scenario can be
replayed and its end state checked.
"""

from __future__ import annotations

import difflib
import hashlib
import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Callable, Iterable, Iterator
from zoneinfo import ZoneInfo

BLOCK_MINUTES = 30
MAX_SEARCH_DAYS = 45

# ---------------------------------------------------------------------------
# Static practice data
# ---------------------------------------------------------------------------

PRACTICE = {
    "name": "Willow Creek Dental",
    "phone": "(415) 555-0142",
    "address": "2180 Mission Street, Suite 200, San Francisco",
    "directions": "Second floor, above the pharmacy at 18th and Mission. Elevator in the lobby.",
    "parking": "Validated parking in the garage on 18th Street; street parking is metered.",
    "hours": (
        "Monday to Thursday 8 AM to 5 PM, Friday 8 AM to 3 PM. Closed weekends, and on New Year's Day, "
        "July 4th and Christmas Day. The office closes for lunch from noon to 1."
    ),
    "insurance_in_network": ["Delta Dental PPO", "MetLife PPO", "Cigna Dental PPO", "Aetna PPO", "Guardian PPO"],
    "insurance_note": (
        "HMO plans and Medi-Cal Dental are out of network. Uninsured patients can use the "
        "membership plan: 39 dollars a month covers two cleanings, exams and X-rays."
    ),
    "new_patient_offer": "New patient exam, X-rays and cleaning is 129 dollars without insurance.",
    "cancellation_policy": "Please give 24 hours notice. Late cancellations and no-shows may be charged 50 dollars.",
    "new_patient_note": "New patients should arrive 15 minutes early with a photo ID and insurance card.",
    "languages": "English and Spanish are spoken in the office.",
}


@dataclass(frozen=True)
class Provider:
    code: str
    first: str
    last: str
    role: str  # "dentist" | "hygienist"
    weekdays: tuple[int, ...]  # Monday == 0

    @property
    def name(self) -> str:
        """How the agent should refer to this provider out loud."""
        if self.role == "dentist":
            return f"Dr. {self.last}"
        return f"{self.first}, one of our hygienists"

    @property
    def full_name(self) -> str:
        return f"Dr. {self.first} {self.last}" if self.role == "dentist" else f"{self.first} {self.last}"


PROVIDERS: dict[str, Provider] = {
    p.code: p
    for p in (
        Provider("SHAH", "Priya", "Shah", "dentist", (0, 1, 2, 3)),
        Provider("OKAFOR", "Daniel", "Okafor", "dentist", (1, 2, 3, 4)),
        Provider("LIN", "Jenna", "Lin", "hygienist", (0, 1, 2, 3, 4)),
        Provider("REYES", "Marco", "Reyes", "hygienist", (0, 2, 3)),
    )
}


@dataclass(frozen=True)
class VisitType:
    key: str
    label: str
    minutes: int
    role: str


VISIT_TYPES: dict[str, VisitType] = {
    v.key: v
    for v in (
        VisitType("cleaning", "cleaning and checkup", 60, "hygienist"),
        VisitType("new_patient_exam", "new patient exam with X-rays", 90, "dentist"),
        VisitType("exam", "exam", 30, "dentist"),
        VisitType("emergency", "emergency visit", 30, "dentist"),
        VisitType("filling", "filling", 60, "dentist"),
        VisitType("crown", "crown appointment", 90, "dentist"),
        VisitType("consultation", "consultation", 30, "dentist"),
    )
}

# Fixed-date holidays the office is closed (month, day).
HOLIDAYS = {(1, 1), (7, 4), (12, 25)}

# Dentist blocks held back for same-day emergencies.
EMERGENCY_HOLDS = (time(11, 30), time(15, 30))
EMERGENCY_HOLDS_FRIDAY = (time(11, 30), time(14, 0))


@dataclass
class Patient:
    id: str
    first_name: str
    last_name: str
    dob: date
    phone: str
    insurance: str
    notes: str = ""
    last_visit: date | None = None

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}"


@dataclass
class Appointment:
    id: str
    patient_id: str
    provider: str
    type: str
    start: datetime
    minutes: int
    status: str = "scheduled"  # scheduled | cancelled
    reason: str = ""

    @property
    def end(self) -> datetime:
        return self.start + timedelta(minutes=self.minutes)


class EHRError(Exception):
    """A business-rule failure the agent should hear about and recover from."""

    def __init__(self, code: str, message: str, **extra):
        super().__init__(message)
        self.code = code
        self.message = message
        self.extra = extra

    def to_dict(self) -> dict:
        return {"error": self.code, "message": self.message, **self.extra}


# ---------------------------------------------------------------------------
# Small formatting / parsing helpers (also used by the prompts)
# ---------------------------------------------------------------------------

_MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]  # fmt: skip
_WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def spoken_date(d: date) -> str:
    return f"{_WEEKDAYS[d.weekday()]}, {_MONTHS[d.month - 1]} {ordinal(d.day)}"


def spoken_time(t: time | datetime) -> str:
    hour, minute = t.hour, t.minute
    suffix = "AM" if hour < 12 else "PM"
    hour12 = hour % 12 or 12
    return f"{hour12} {suffix}" if minute == 0 else f"{hour12}:{minute:02d} {suffix}"


def spoken_datetime(dt: datetime, today: date | None = None) -> str:
    prefix = ""
    if today is not None:
        if dt.date() == today:
            prefix = "today, "
        elif dt.date() == today + timedelta(days=1):
            prefix = "tomorrow, "
    return f"{prefix}{spoken_date(dt.date())} at {spoken_time(dt)}"


_MONTH_LOOKUP = {m.lower(): i + 1 for i, m in enumerate(_MONTHS)}
_MONTH_LOOKUP.update({m[:3].lower(): i + 1 for i, m in enumerate(_MONTHS)})
_MONTH_LOOKUP["sept"] = 9


def parse_date(value: object) -> date | None:
    """Parse the date formats a model (or a speech transcript) is likely to send."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})(?:[T ].*)?", text)
    if m:
        return _safe_date(int(m[1]), int(m[2]), int(m[3]))
    m = re.fullmatch(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})", text)
    if m:
        return _safe_date(_expand_year(int(m[3])), int(m[1]), int(m[2]))
    cleaned = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", text.lower()).replace(",", " ")
    m = re.fullmatch(r"([a-z]+)\.?\s+(\d{1,2})\s+(\d{2,4})", cleaned.strip())
    if m and m[1] in _MONTH_LOOKUP:
        return _safe_date(_expand_year(int(m[3])), _MONTH_LOOKUP[m[1]], int(m[2]))
    m = re.fullmatch(r"(\d{1,2})\s+([a-z]+)\.?\s+(\d{2,4})", cleaned.strip())
    if m and m[2] in _MONTH_LOOKUP:
        return _safe_date(_expand_year(int(m[3])), _MONTH_LOOKUP[m[2]], int(m[1]))
    return None


def _expand_year(year: int) -> int:
    if year >= 100:
        return year
    return 2000 + year if year <= 30 else 1900 + year


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def digits_only(value: object) -> str:
    return re.sub(r"\D", "", str(value or ""))


def _tidy_name(value: str) -> str:
    value = " ".join(str(value).split())
    return value if any(c.isupper() for c in value[1:]) else value.title()


def _name_key(value: str) -> str:
    return re.sub(r"[^a-z]", "", value.lower())


def names_match(heard: str, on_file: str) -> bool:
    """Tolerant comparison for names that came through speech recognition."""
    a, b = _name_key(heard), _name_key(on_file)
    if not a or not b:
        return False
    if a == b:
        return True
    if min(len(a), len(b)) >= 4 and (a.startswith(b) or b.startswith(a)):
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.72


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------


class EHR:
    def __init__(
        self,
        timezone: str = "America/Los_Angeles",
        now_fn: Callable[[], datetime] | None = None,
        seed: str = "willow-creek",
        busy_ratio: float = 0.45,
    ) -> None:
        self.tz = ZoneInfo(timezone)
        self._now_fn = now_fn
        self._seed = seed
        self._busy_ratio = busy_ratio
        self.patients: dict[str, Patient] = {}
        self.appointments: dict[str, Appointment] = {}
        self.messages: list[dict] = []
        self.fail_next_booking = False  # test hook: the next booking loses a race
        self._extra_busy: set[tuple[str, datetime]] = set()
        # Counts every change to patients or the schedule, so anything read earlier
        # (a call's remembered lookups) can tell that it may be out of date.
        self.version = 0
        self._next_patient = 1001
        self._next_appointment = 5001
        self.reset()

    # -- clock -------------------------------------------------------------
    def now(self) -> datetime:
        if self._now_fn is not None:
            value = self._now_fn()
            return value if value.tzinfo else value.replace(tzinfo=self.tz)
        return datetime.now(self.tz)

    def today(self) -> date:
        return self.now().date()

    # -- seed data ---------------------------------------------------------
    def reset(self) -> None:
        """Back to the starting records. The seeded IDs are the same every time, but an ID
        issued before the reset is never issued again: a call still in progress may hold
        one as a verified patient, and it must not come to mean somebody else."""
        floor = (self._next_patient, self._next_appointment)
        self._load_starting_records()
        self.version += 1
        self._next_patient = max(self._next_patient, floor[0])
        self._next_appointment = max(self._next_appointment, floor[1])

    def _load_starting_records(self) -> None:
        self.patients.clear()
        self.appointments.clear()
        self.messages.clear()
        self._extra_busy.clear()
        self.fail_next_booking = False
        self._next_patient = 1001
        self._next_appointment = 5001
        today = self.today()

        def add(first, last, dob, phone, insurance, notes="", last_visit_days=None) -> Patient:
            patient = Patient(
                id=f"P-{self._next_patient}",
                first_name=first,
                last_name=last,
                dob=date.fromisoformat(dob),
                phone=phone,
                insurance=insurance,
                notes=notes,
                last_visit=today - timedelta(days=last_visit_days) if last_visit_days else None,
            )
            self._next_patient += 1
            self.patients[patient.id] = patient
            return patient

        sarah = add("Sarah", "Chen", "1988-03-14", "(415) 555-0134", "Delta Dental PPO", "Prefers morning appointments.", 170)
        add("Marcus", "Johnson", "1975-11-02", "(415) 555-0177", "MetLife PPO", "Overdue for a cleaning.", 430)
        elena = add("Elena", "Rodriguez", "1992-07-21", "(628) 555-0119", "Cigna Dental PPO", "Nervous about dental work; prefers Dr. Shah.", 35)
        david = add("David", "Kim", "2001-01-30", "(415) 555-0158", "None (membership plan)", "", 60)
        priya = add("Priya", "Patel", "1969-09-09", "(510) 555-0123", "Aetna PPO", "", 180)
        add("Tom", "Nguyen", "1983-05-17", "(415) 555-0166", "Guardian PPO", "Parent of Lily Nguyen.", 200)
        lily = add("Lily", "Nguyen", "2015-04-03", "(415) 555-0166", "Guardian PPO", "Child; parent Tom Nguyen books for her.", 190)
        add("James", "O'Brien", "1958-12-25", "(650) 555-0101", "Delta Dental PPO", "Hard of hearing; speak clearly.", 240)

        # Upcoming appointments, placed on the first real opening on/after a target.
        self._seed_appointment(sarah, "cleaning", "LIN", 4, time(9, 0))
        self._seed_appointment(elena, "crown", "SHAH", 2, time(13, 0))
        self._seed_appointment(david, "filling", "OKAFOR", 3, time(10, 0))
        self._seed_appointment(priya, "cleaning", "REYES", 5, time(13, 0))
        self._seed_appointment(priya, "exam", "SHAH", 8, time(9, 0))
        self._seed_appointment(lily, "cleaning", "LIN", 6, time(14, 0))

    def _seed_appointment(self, patient: Patient, type_key: str, provider: str, business_days: int, at: time) -> None:
        day = self.today()
        remaining = business_days
        while remaining > 0:
            day += timedelta(days=1)
            if day.weekday() < 5:
                remaining -= 1
        visit = VISIT_TYPES[type_key]
        for offset in range(MAX_SEARCH_DAYS):
            candidate_day = day + timedelta(days=offset)
            for start in self._day_starts(candidate_day):
                if candidate_day == day and start.time() < at:
                    continue
                if self._is_free(provider, start, visit.minutes, emergency=False):
                    self._create_appointment(patient.id, provider, type_key, start, "")
                    return

    # -- schedule grid -------------------------------------------------------
    def _closing(self, day: date) -> time | None:
        if (day.month, day.day) in HOLIDAYS:
            return None
        if day.weekday() <= 3:
            return time(17, 0)
        if day.weekday() == 4:
            return time(15, 0)
        return None

    def _day_starts(self, day: date) -> Iterator[datetime]:
        closing = self._closing(day)
        if closing is None:
            return
        current = datetime.combine(day, time(8, 0), tzinfo=self.tz)
        end = datetime.combine(day, closing, tzinfo=self.tz)
        while current < end:
            yield current
            current += timedelta(minutes=BLOCK_MINUTES)

    def _seeded_busy(self, provider: str, block: datetime) -> bool:
        key = f"{self._seed}|{provider}|{block.date().isoformat()}|{block.hour}:{block.minute}"
        value = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return value < self._busy_ratio

    def _is_emergency_hold(self, provider: str, block: datetime) -> bool:
        if PROVIDERS[provider].role != "dentist":
            return False
        holds = EMERGENCY_HOLDS_FRIDAY if block.weekday() == 4 else EMERGENCY_HOLDS
        return block.time() in holds

    def _block_free(self, provider: str, block: datetime, *, emergency: bool, ignore: str | None = None) -> bool:
        prov = PROVIDERS[provider]
        closing = self._closing(block.date())
        if closing is None or block.weekday() not in prov.weekdays:
            return False
        if not (time(8, 0) <= block.time() < closing):
            return False
        if time(12, 0) <= block.time() < time(13, 0):
            return False
        if (provider, block) in self._extra_busy:
            return False
        if self._is_emergency_hold(provider, block):
            if not emergency:
                return False
        elif self._seeded_busy(provider, block):
            return False
        for appt in self.appointments.values():
            if appt.status != "scheduled" or appt.provider != provider or appt.id == ignore:
                continue
            if appt.start <= block < appt.end:
                return False
        return True

    def _is_free(self, provider: str, start: datetime, minutes: int, *, emergency: bool, ignore: str | None = None) -> bool:
        closing = self._closing(start.date())
        if closing is None:
            return False
        end = start + timedelta(minutes=minutes)
        if end > datetime.combine(start.date(), closing, tzinfo=self.tz):
            return False
        block = start
        while block < end:
            if not self._block_free(provider, block, emergency=emergency, ignore=ignore):
                return False
            block += timedelta(minutes=BLOCK_MINUTES)
        return True

    # -- ids -----------------------------------------------------------------
    @staticmethod
    def slot_id(provider: str, start: datetime) -> str:
        return f"{provider}-{start:%Y%m%d}-{start:%H%M}"

    def parse_slot_id(self, slot_id: object) -> tuple[str, datetime]:
        m = re.fullmatch(r"\s*([A-Za-z]+)-(\d{8})-(\d{4})\s*", str(slot_id or ""))
        if not m or m[1].upper() not in PROVIDERS:
            raise EHRError("invalid_slot_id", "That slot_id is not valid. Use a slot_id returned by find_open_slots.")
        try:
            start = datetime.strptime(m[2] + m[3], "%Y%m%d%H%M").replace(tzinfo=self.tz)
        except ValueError:
            raise EHRError("invalid_slot_id", "That slot_id is not valid. Use a slot_id returned by find_open_slots.") from None
        return m[1].upper(), start

    # -- views ---------------------------------------------------------------
    def _slot_view(self, provider: str, start: datetime) -> dict:
        return {
            "slot_id": self.slot_id(provider, start),
            "when": spoken_datetime(start, self.today()),
            "provider": PROVIDERS[provider].name,
        }

    def appointment_view(self, appt: Appointment) -> dict:
        return {
            "appointment_id": appt.id,
            "type": appt.type,
            "description": VISIT_TYPES[appt.type].label,
            "when": spoken_datetime(appt.start, self.today()),
            "start": appt.start.isoformat(timespec="minutes"),
            "provider": PROVIDERS[appt.provider].name,
            "minutes": appt.minutes,
            "status": appt.status,
        }

    def patient_view(self, patient: Patient) -> dict:
        upcoming = self.upcoming_for(patient.id)
        view = {
            "patient_id": patient.id,
            "name": patient.full_name,
            "insurance_on_file": patient.insurance,
            "upcoming_appointments": [self.appointment_view(a) for a in upcoming],
        }
        if patient.last_visit:
            view["last_visit"] = spoken_date(patient.last_visit)
        if patient.notes:
            view["staff_notes"] = patient.notes
        return view

    def upcoming_for(self, patient_id: str) -> list[Appointment]:
        now = self.now()
        items = [
            a
            for a in self.appointments.values()
            if a.patient_id == patient_id and a.status == "scheduled" and a.end > now
        ]
        return sorted(items, key=lambda a: a.start)

    # -- patients ------------------------------------------------------------
    def patient_by_phone(self, phone: str) -> list[Patient]:
        wanted = digits_only(phone)[-10:]
        if len(wanted) < 10:
            return []
        return [p for p in self.patients.values() if digits_only(p.phone)[-10:] == wanted]

    def find_patient(
        self,
        *,
        first_name: str | None = None,
        last_name: str | None = None,
        date_of_birth: str | None = None,
        phone: str | None = None,
        among: Iterable[Patient] | None = None,
    ) -> dict:
        """Match a caller to a patient record.

        A record is only returned ("verified") when two independent identifiers
        agree: name + date of birth, phone + date of birth, or phone + name.
        `among` limits the search to records already in hand (see lookups.py).
        """
        dob = None
        if date_of_birth:
            dob = parse_date(date_of_birth)
            if dob is None:
                raise EHRError(
                    "invalid_date_of_birth",
                    "Could not read that date of birth. Send it as YYYY-MM-DD.",
                )
        phone_digits = digits_only(phone)[-10:] if phone else ""
        if not (last_name or first_name or dob or phone_digits):
            raise EHRError("missing_identifiers", "Provide the caller's last name and date of birth.")

        verified: list[Patient] = []
        partial_name = partial_dob = partial_phone = False
        for p in self.patients.values() if among is None else among:
            name_ok = bool(last_name) and names_match(last_name, p.last_name)
            if name_ok and first_name and not names_match(first_name, p.first_name):
                # Right family, different person (e.g. a parent's name with a child's record).
                name_ok = False
            dob_ok = dob is not None and dob == p.dob
            phone_ok = len(phone_digits) == 10 and digits_only(p.phone)[-10:] == phone_digits
            if (name_ok and dob_ok) or (phone_ok and dob_ok) or (phone_ok and name_ok):
                verified.append(p)
            else:
                partial_name |= name_ok
                partial_dob |= dob_ok
                partial_phone |= phone_ok

        if len(verified) == 1:
            return {"status": "verified", "patient": self.patient_view(verified[0])}
        if len(verified) > 1:
            return {
                "status": "multiple_matches",
                "message": "More than one patient matches. Ask for the patient's first name and date of birth.",
            }
        if partial_name and dob is None:
            message = "A patient with that name may be on file. Ask for the date of birth to verify."
        elif partial_name:
            message = "That date of birth does not match the record for that name. Ask the caller to repeat the date of birth."
        elif partial_dob:
            message = "That date of birth is on file but the name did not match. Ask the caller to spell the last name."
        elif partial_phone:
            message = "That phone number is on file. Ask for the patient's full name and date of birth to verify."
        else:
            return {
                "status": "not_found",
                "message": (
                    "No patient matched. Ask the caller to spell the last name and repeat the date of birth; "
                    "if they are new to the practice, offer to register them."
                ),
            }
        return {"status": "not_verified", "message": message}

    def register_patient(
        self,
        *,
        first_name: str,
        last_name: str,
        date_of_birth: str,
        phone: str,
        insurance: str | None = None,
    ) -> dict:
        dob = parse_date(date_of_birth)
        if dob is None:
            raise EHRError("invalid_date_of_birth", "Could not read that date of birth. Send it as YYYY-MM-DD.")
        if dob > self.today():
            raise EHRError("invalid_date_of_birth", "That date of birth is in the future. Ask the caller to repeat it.")
        if len(digits_only(phone)) < 10:
            raise EHRError("invalid_phone", "A 10-digit phone number is required. Ask the caller to repeat it.")
        if not first_name.strip() or not last_name.strip():
            raise EHRError("missing_name", "Both first and last name are required.")
        for p in self.patients.values():
            if p.dob == dob and names_match(last_name, p.last_name) and names_match(first_name, p.first_name):
                return {"status": "already_registered", "patient": self.patient_view(p)}
        d = digits_only(phone)[-10:]
        patient = Patient(
            id=f"P-{self._next_patient}",
            first_name=_tidy_name(first_name),
            last_name=_tidy_name(last_name),
            dob=dob,
            phone=f"({d[:3]}) {d[3:6]}-{d[6:]}",
            insurance=(insurance or "Not provided").strip(),
            notes="New patient, registered by phone.",
        )
        self._next_patient += 1
        self.patients[patient.id] = patient
        self.version += 1
        return {"status": "registered", "patient": self.patient_view(patient), "note": PRACTICE["new_patient_note"]}

    # -- availability --------------------------------------------------------
    def _iter_open(
        self,
        visit: VisitType,
        first_day: date,
        last_day: date,
        time_of_day: str,
        provider: str | None,
        ignore: str | None = None,
    ) -> Iterator[tuple[str, datetime]]:
        emergency = visit.key == "emergency"
        earliest = self.now() + timedelta(minutes=20)
        providers = [provider] if provider else [p.code for p in PROVIDERS.values() if p.role == visit.role]
        day = first_day
        while day <= last_day:
            for start in self._day_starts(day):
                if start < earliest:
                    continue
                if time_of_day == "morning" and start.hour >= 12:
                    continue
                if time_of_day == "afternoon" and start.hour < 12:
                    continue
                for code in providers:
                    if self._is_free(code, start, visit.minutes, emergency=emergency, ignore=ignore):
                        yield code, start
            day += timedelta(days=1)

    def find_open_slots(
        self,
        *,
        appointment_type: str,
        earliest_date: str | None = None,
        latest_date: str | None = None,
        time_of_day: str = "any",
        provider: str | None = None,
        limit: int = 3,
        _ignore_appointment: str | None = None,
    ) -> dict:
        visit = VISIT_TYPES.get(str(appointment_type or "").strip().lower())
        if visit is None:
            raise EHRError(
                "unknown_appointment_type",
                f"appointment_type must be one of: {', '.join(VISIT_TYPES)}.",
            )
        time_of_day = (time_of_day or "any").strip().lower()
        if time_of_day not in {"any", "morning", "afternoon"}:
            time_of_day = "any"
        provider_code = self._resolve_provider(provider, visit)
        today = self.today()
        default_first = today if visit.key == "emergency" else today + timedelta(days=1)
        first = parse_date(earliest_date) if earliest_date else default_first
        if first is None:
            raise EHRError("invalid_date", "earliest_date must be YYYY-MM-DD.")
        first = max(first, default_first)
        last = parse_date(latest_date) if latest_date else first + timedelta(days=6 if visit.key == "emergency" else 13)
        if last is None:
            raise EHRError("invalid_date", "latest_date must be YYYY-MM-DD.")
        if last < first:
            last = first
        last = min(last, today + timedelta(days=MAX_SEARCH_DAYS))
        limit = max(1, min(int(limit or 3), 6))

        found = list(self._iter_open(visit, first, last, time_of_day, provider_code, _ignore_appointment))
        chosen = self._spread(found, limit)
        result: dict = {
            "appointment_type": visit.key,
            "searched": f"{spoken_date(first)} through {spoken_date(last)}"
            + ("" if time_of_day == "any" else f", {time_of_day}s only"),
            "slots": [self._slot_view(code, start) for code, start in chosen],
            "more_available": len(found) > len(chosen),
        }
        if not chosen:
            later = next(
                self._iter_open(visit, last + timedelta(days=1), today + timedelta(days=MAX_SEARCH_DAYS), "any", provider_code, _ignore_appointment),
                None,
            )
            result["message"] = "Nothing is open in that window."
            if later is not None:
                result["next_available"] = self._slot_view(*later)
        return result

    @staticmethod
    def _spread(found: list[tuple[str, datetime]], limit: int) -> list[tuple[str, datetime]]:
        """Pick options a person would actually offer: soonest first, spread across days."""
        if not found:
            return []
        found = sorted(found, key=lambda item: (item[1], item[0]))
        chosen = [found[0]]
        used_days = {found[0][1].date()}
        for code, start in found[1:]:  # prefer a different day for each option
            if len(chosen) >= limit:
                break
            if start.date() not in used_days:
                chosen.append((code, start))
                used_days.add(start.date())
        for code, start in found[1:]:  # then fill with well-separated times
            if len(chosen) >= limit:
                break
            if all(abs((start - other).total_seconds()) >= 2 * 3600 for _, other in chosen):
                chosen.append((code, start))
        for item in found[1:]:  # finally, whatever is left, soonest first
            if len(chosen) >= limit:
                break
            if item not in chosen:
                chosen.append(item)
        return sorted(chosen, key=lambda item: item[1])

    def _resolve_provider(self, provider: str | None, visit: VisitType) -> str | None:
        """Map "Dr. Shah", "Priya", "jenna" or a provider code to a provider."""
        if not provider or not str(provider).strip():
            return None
        tokens = [t for t in re.split(r"[^a-z]+", str(provider).lower()) if t and t not in {"dr", "doctor", "the"}]
        for p in PROVIDERS.values():
            names = (p.code.lower(), p.first.lower(), p.last.lower())
            if any(t == n or (len(t) >= 4 and names_match(t, n)) for t in tokens for n in names):
                if p.role != visit.role:
                    raise EHRError(
                        "provider_mismatch",
                        f"{p.full_name} does not do {visit.label} visits; those are with a {visit.role}. "
                        "Search again without a provider.",
                    )
                return p.code
        raise EHRError(
            "unknown_provider",
            "No provider by that name. Providers: " + "; ".join(f"{p.full_name} ({p.role})" for p in PROVIDERS.values()),
        )

    # -- bookings ------------------------------------------------------------
    def _create_appointment(self, patient_id: str, provider: str, type_key: str, start: datetime, reason: str) -> Appointment:
        appt = Appointment(
            id=f"A-{self._next_appointment}",
            patient_id=patient_id,
            provider=provider,
            type=type_key,
            start=start,
            minutes=VISIT_TYPES[type_key].minutes,
            reason=reason,
        )
        self._next_appointment += 1
        self.appointments[appt.id] = appt
        self.version += 1
        return appt

    def _require_patient(self, patient_id: str) -> Patient:
        patient = self.patients.get(str(patient_id or "").strip().upper())
        if patient is None:
            raise EHRError("unknown_patient", "No patient with that patient_id. Use find_patient first.")
        return patient

    def _check_slot(self, visit: VisitType, provider: str, start: datetime, ignore: str | None = None) -> None:
        if PROVIDERS[provider].role != visit.role:
            raise EHRError(
                "provider_mismatch",
                f"That slot is with {PROVIDERS[provider].name}, who does not do {visit.label} visits. Search again for this appointment type.",
            )
        if start < self.now():
            raise EHRError("slot_in_past", "That time has already passed. Search for new openings.")
        if not self._is_free(provider, start, visit.minutes, emergency=visit.key == "emergency", ignore=ignore):
            raise self._slot_taken(visit, start, ignore)

    def _slot_taken(self, visit: VisitType, start: datetime, ignore: str | None = None) -> EHRError:
        alternatives = self.find_open_slots(
            appointment_type=visit.key,
            earliest_date=start.date().isoformat(),
            limit=2,
            _ignore_appointment=ignore,
        )
        options = alternatives.get("slots") or ([alternatives["next_available"]] if alternatives.get("next_available") else [])
        return EHRError(
            "slot_no_longer_available",
            "That time was just taken by someone else. Apologize briefly and offer these alternatives.",
            alternatives=options,
        )

    def book_appointment(self, *, patient_id: str, slot_id: str, appointment_type: str, reason: str | None = None) -> dict:
        patient = self._require_patient(patient_id)
        visit = VISIT_TYPES.get(str(appointment_type or "").strip().lower())
        if visit is None:
            raise EHRError("unknown_appointment_type", f"appointment_type must be one of: {', '.join(VISIT_TYPES)}.")
        provider, start = self.parse_slot_id(slot_id)
        if self.fail_next_booking:
            self.fail_next_booking = False
            self.version += 1  # someone else just took the time
            block = start
            while block < start + timedelta(minutes=visit.minutes):
                self._extra_busy.add((provider, block))
                block += timedelta(minutes=BLOCK_MINUTES)
        self._check_slot(visit, provider, start)
        end = start + timedelta(minutes=visit.minutes)
        for other in self.upcoming_for(patient.id):
            if other.start < end and start < other.end:
                raise EHRError(
                    "patient_conflict",
                    "The patient already has an appointment that overlaps this time.",
                    existing=self.appointment_view(other),
                )
        appt = self._create_appointment(patient.id, provider, visit.key, start, (reason or "").strip())
        return {
            "status": "booked",
            "patient": patient.full_name,
            "appointment": self.appointment_view(appt),
            "reminder": PRACTICE["new_patient_note"] if visit.key == "new_patient_exam" else PRACTICE["cancellation_policy"],
        }

    def _require_appointment(self, appointment_id: str) -> Appointment:
        appt = self.appointments.get(str(appointment_id or "").strip().upper())
        if appt is None:
            raise EHRError("unknown_appointment", "No appointment with that appointment_id. Use list_appointments.")
        if appt.status != "scheduled":
            raise EHRError("appointment_not_active", "That appointment was already cancelled.")
        return appt

    def reschedule_appointment(self, *, appointment_id: str, new_slot_id: str) -> dict:
        appt = self._require_appointment(appointment_id)
        visit = VISIT_TYPES[appt.type]
        provider, start = self.parse_slot_id(new_slot_id)
        if provider == appt.provider and start == appt.start:
            raise EHRError("same_slot", "That is the time the appointment is already booked for.")
        if self.fail_next_booking:
            self.fail_next_booking = False
            self.version += 1  # someone else just took the time
            block = start
            while block < start + timedelta(minutes=visit.minutes):
                self._extra_busy.add((provider, block))
                block += timedelta(minutes=BLOCK_MINUTES)
        self._check_slot(visit, provider, start, ignore=appt.id)
        previous = self.appointment_view(appt)
        appt.provider, appt.start = provider, start
        self.version += 1
        return {
            "status": "rescheduled",
            "patient": self.patients[appt.patient_id].full_name,
            "previous": {"when": previous["when"], "provider": previous["provider"]},
            "appointment": self.appointment_view(appt),
        }

    def cancel_appointment(self, *, appointment_id: str, reason: str | None = None) -> dict:
        appt = self._require_appointment(appointment_id)
        late = (appt.start - self.now()) < timedelta(hours=24)
        appt.status = "cancelled"
        appt.reason = (reason or appt.reason or "").strip()
        self.version += 1
        result = {
            "status": "cancelled",
            "patient": self.patients[appt.patient_id].full_name,
            "appointment": self.appointment_view(appt),
            "late_cancellation": late,
        }
        if late:
            result["policy"] = PRACTICE["cancellation_policy"]
        return result

    # -- messages --------------------------------------------------------------
    def take_message(
        self,
        *,
        caller_name: str,
        callback_number: str,
        message: str,
        urgency: str = "normal",
        patient_id: str | None = None,
    ) -> dict:
        if not str(message or "").strip():
            raise EHRError("missing_message", "A message is required.")
        if len(digits_only(callback_number)) < 10:
            raise EHRError("invalid_phone", "A 10-digit callback number is required. Ask the caller to repeat it.")
        urgency = urgency if urgency in {"normal", "urgent"} else "normal"
        entry = {
            "message_id": f"M-{len(self.messages) + 1:03d}",
            "taken_at": self.now().isoformat(timespec="minutes"),
            "caller_name": str(caller_name or "").strip() or "Unknown caller",
            "callback_number": callback_number,
            "message": message.strip(),
            "urgency": urgency,
            "patient_id": patient_id,
        }
        self.messages.append(entry)
        return {
            "status": "message_saved",
            "message_id": entry["message_id"],
            "callback_expectation": "within the hour during office hours" if urgency == "urgent" else "by the end of the next business day",
        }

    # -- for the UI and the prompts ----------------------------------------------
    def snapshot(self) -> dict:
        now = self.now()
        appointments = sorted(
            (a for a in self.appointments.values() if a.end > now or a.status == "cancelled"),
            key=lambda a: a.start,
        )
        return {
            "now": now.isoformat(timespec="minutes"),
            "appointments": [
                {**self.appointment_view(a), "patient": self.patients[a.patient_id].full_name, "patient_id": a.patient_id}
                for a in appointments
            ],
            "patients": [
                {
                    "patient_id": p.id,
                    "name": p.full_name,
                    "date_of_birth": p.dob.isoformat(),
                    "phone": p.phone,
                    "insurance": p.insurance,
                }
                for p in self.patients.values()
            ],
            "messages": list(self.messages),
        }

    def calendar_lines(self, days: int = 15) -> list[str]:
        today = self.today()
        lines = []
        for offset in range(days):
            d = today + timedelta(days=offset)
            label = " (today)" if offset == 0 else " (tomorrow)" if offset == 1 else ""
            closed = " - office closed" if self._closing(d) is None else ""
            lines.append(f"{d.isoformat()} {_WEEKDAYS[d.weekday()]}{label}{closed}")
        return lines
