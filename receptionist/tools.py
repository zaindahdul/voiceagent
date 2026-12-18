"""The receptionist's tools: one definition, used by every engine.

Each tool is declared once (name, description, JSON schema, handler) and rendered
into whichever shape a model provider wants. Swapping in a different EHR means
re-pointing the handlers; the engines and prompts do not change.

Two guard-rails live here rather than in a prompt, because prompts can be argued
with and code cannot:

* **Identity gate** - anything that reads or changes a patient's appointments
  fails unless `find_patient` has verified that patient on this call.
* **Side-effect flag** - tools that change state are marked, so the cascade engine
  never runs them for a reply it is only drafting speculatively.

A third thing lives here because every engine needs it: the practice system can be
slow, so each call is bounded in time, read-only calls go through the call's
`LookupCache` (lookups.py), and the lookups in one model turn run side by side.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .ehr import EHR, EHRError, VISIT_TYPES
from .lookups import summarize, timed_out


@dataclass
class CallContext:
    """Per-call state the tools need."""

    call_id: str
    engine: str = ""
    caller_phone: str | None = None  # simulated caller ID
    verified: set[str] = field(default_factory=set)
    end_call_requested: bool = False
    end_call_reason: str = ""
    cache: Any = None  # this call's LookupCache, when it has one
    # Set only on a test run (testbench.py): a delay for this call's lookups in place of
    # EHR_LATENCY_MS, and something to tell when each tool call starts and returns.
    lookup_delay_s: float | None = None
    tool_watcher: Any = None


@dataclass
class ToolOutcome:
    name: str
    args: dict
    ok: bool
    data: dict
    ms: float
    source: str = "system"  # "system" (a trip to the practice system), "cache", or "timeout"

    def to_json(self) -> str:
        return json.dumps(self.data, separators=(",", ":"), ensure_ascii=False)


@dataclass
class ToolSpec:
    name: str
    description: str
    properties: dict[str, dict]
    required: list[str]
    handler: Callable[[CallContext, dict], dict]
    side_effect: bool = False
    # Needs a patient verified on this call, so within one batch it waits for find_patient.
    gated: bool = False
    # Applied to a successful result for the call that asked, wherever the result came from.
    on_result: Callable[[CallContext, dict], None] | None = None

    @property
    def schema(self) -> dict:
        return {
            "type": "object",
            "properties": self.properties,
            "required": self.required,
            "additionalProperties": False,
        }


ToolListener = Callable[[ToolOutcome], Awaitable[None] | None]


class ToolRegistry:
    def __init__(self, ehr: EHR, latency_ms: int = 0, timeout_s: float = 13.0) -> None:
        self.ehr = ehr
        self.latency_ms = latency_ms
        # No call to the practice system is waited on for longer than this (0 = no limit).
        self.timeout_s = timeout_s
        self._specs: dict[str, ToolSpec] = {}
        self._register_all()

    # -- provider-specific renderings ---------------------------------------
    def specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def openai_tools(self) -> list[dict]:
        """Function tools for the Responses backend that GPT-Live delegates to."""
        return [
            {"type": "function", "name": s.name, "description": s.description, "parameters": s.schema}
            for s in self._specs.values()
        ]

    def anthropic_tools(self, *, direct_offers: bool = False) -> list[dict]:
        """Tools for the Claude Messages API (inputs stream as generated; we validate them).

        With `direct_offers` (the cascade engine, which speaks for itself), a search for
        openings gains a flag the model sets when all it will do with the result is offer
        the times: the engine then reads them out from the result with no second model pass.
        """
        tools = []
        for s in self._specs.values():
            schema = s.schema
            if direct_offers and s.name == "find_open_slots":
                schema = {**schema, "properties": {**schema["properties"], "offer_directly": _OFFER_DIRECTLY}}
            tools.append({"name": s.name, "description": s.description, "input_schema": schema, "eager_input_streaming": True})
        return tools

    # -- execution ------------------------------------------------------------
    async def call(self, name: str, args: Any, ctx: CallContext) -> ToolOutcome:
        watcher = ctx.tool_watcher
        if watcher is None:
            return await self._call(name, args, ctx)
        entry, outcome = watcher.tool_started(name), None
        try:
            outcome = await self._call(name, args, ctx)
            return outcome
        finally:
            watcher.tool_finished(entry, outcome)  # no outcome: the call was cancelled part-way

    async def _call(self, name: str, args: Any, ctx: CallContext) -> ToolOutcome:
        started = time.perf_counter()
        spec = self._specs.get(name)
        if spec is None:
            data = {"error": "unknown_tool", "message": f"No tool named {name!r}."}
            return ToolOutcome(name, args if isinstance(args, dict) else {}, False, data, 0.0)
        try:
            clean = self._validate(spec, args)
        except EHRError as err:
            return ToolOutcome(name, args if isinstance(args, dict) else {}, False, err.to_dict(), _ms(started))
        source = "system"
        try:
            data, source = await asyncio.wait_for(self._obtain(spec, clean, ctx), self.timeout_s if self.timeout_s > 0 else None)
            ok = True
        except asyncio.TimeoutError:
            # A change that had not gone through is abandoned with the wait (nothing was
            # written); a read carries on in the background in case it is asked for again.
            data, ok, source = timed_out(spec.side_effect), False, "timeout"
        except EHRError as err:
            data, ok = err.to_dict(), False
        except Exception as err:  # never let a tool bug take the call down
            data, ok = {"error": "tool_failed", "message": f"The system had a problem ({type(err).__name__}). Apologize and offer to take a message."}, False
        if ok and spec.on_result is not None:
            spec.on_result(ctx, data)
        if ok and not spec.side_effect:
            say = summarize(name, data)
            if say:
                data = {**data, "say": say}
        return ToolOutcome(name, clean, ok, data, _ms(started), source)

    async def trip(self, ctx: CallContext | None = None) -> None:
        """One round trip to the practice system.

        The simulated one answers instantly; this is how a slow one is rehearsed:
        `latency_ms` for every call, or a test run's own delay for its call (testbench.py).
        """
        delay_s = self.latency_ms / 1000 if ctx is None or ctx.lookup_delay_s is None else ctx.lookup_delay_s
        if delay_s > 0:
            await asyncio.sleep(delay_s)

    async def _fetch(self, spec: ToolSpec, ctx: CallContext, clean: dict) -> dict:
        if spec.name != "end_call":  # hanging up is not a lookup
            await self.trip(ctx)
        return spec.handler(ctx, clean)

    async def _obtain(self, spec: ToolSpec, clean: dict, ctx: CallContext) -> tuple[dict, str]:
        if spec.side_effect or ctx.cache is None:
            return await self._fetch(spec, ctx, clean), "system"
        return await ctx.cache.get(spec.name, clean, lambda: self._fetch(spec, ctx, clean), lambda: spec.handler(ctx, clean))

    async def call_batch(
        self,
        calls: list[tuple[str, Any]],
        ctx: CallContext,
        on_outcome: ToolListener | None = None,
        runner: Callable[[str, Any], Awaitable[ToolOutcome]] | None = None,
    ) -> list[ToolOutcome]:
        """Run the tool calls of one model turn; results come back in the order they were asked.

        Lookups that sit next to each other run side by side, so two slow reads cost the
        time of one. A lookup that needs a verified patient waits for a `find_patient`
        in the same group. Anything that changes state runs alone, in its place in the order.
        `runner` replaces the plain call for an engine that wraps each one (logging, the UI).
        """
        outcomes: list[ToolOutcome | None] = [None] * len(calls)

        async def run(index: int) -> None:
            name, args = calls[index]
            outcomes[index] = await (runner(name, args) if runner is not None else self.call(name, args, ctx))
            if on_outcome is not None:
                waiting = on_outcome(outcomes[index])
                if waiting is not None:
                    await waiting

        def is_lookup(index: int) -> bool:
            spec = self._specs.get(calls[index][0])
            return spec is not None and not spec.side_effect

        position = 0
        while position < len(calls):
            if not is_lookup(position):
                await run(position)
                position += 1
                continue
            end = position
            while end < len(calls) and is_lookup(end):
                end += 1
            group = range(position, end)
            for wave in ([i for i in group if not self._specs[calls[i][0]].gated], [i for i in group if self._specs[calls[i][0]].gated]):
                if wave:
                    await asyncio.gather(*(run(i) for i in wave))
            position = end
        return [outcome for outcome in outcomes if outcome is not None]

    @staticmethod
    def parse_arguments(raw: Any) -> Any:
        """Tool arguments arrive as a JSON string (OpenAI) or an object (Anthropic)."""
        if isinstance(raw, str):
            try:
                return json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                return None
        return raw

    def _validate(self, spec: ToolSpec, args: Any) -> dict:
        if not isinstance(args, dict):
            raise EHRError("invalid_arguments", "Arguments must be a JSON object.")
        clean: dict = {}
        for key, prop in spec.properties.items():
            value = args.get(key)
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            kind = prop.get("type")
            if kind == "integer":
                try:
                    value = int(value)
                except (TypeError, ValueError, OverflowError):
                    raise EHRError("invalid_arguments", f"{key} must be a whole number.") from None
            elif kind == "string":
                if isinstance(value, (dict, list)):
                    raise EHRError("invalid_arguments", f"{key} must be text.")
                value = str(value).strip()
                options = prop.get("enum")
                if options:
                    match = next((o for o in options if o.lower() == value.lower().replace(" ", "_")), None)
                    if match is None:
                        raise EHRError("invalid_arguments", f"{key} must be one of: {', '.join(options)}.")
                    value = match
            clean[key] = value
        missing = [key for key in spec.required if key not in clean]
        if missing:
            raise EHRError("missing_arguments", f"Missing required argument(s): {', '.join(missing)}. Ask the caller for them.")
        return clean

    # -- identity gate ----------------------------------------------------------
    def _require_verified(self, ctx: CallContext, patient_id: str) -> str:
        patient_id = str(patient_id).strip().upper()
        if patient_id not in ctx.verified:
            raise EHRError(
                "identity_not_verified",
                "This patient has not been verified on this call. Verify with find_patient "
                "(full name and date of birth) before reading or changing their appointments.",
            )
        return patient_id

    def _require_verified_appointment(self, ctx: CallContext, appointment_id: str) -> str:
        appointment_id = str(appointment_id).strip().upper()
        appt = self.ehr.appointments.get(appointment_id)
        if appt is None:
            raise EHRError("unknown_appointment", "No appointment with that appointment_id. Use list_appointments.")
        self._require_verified(ctx, appt.patient_id)
        return appointment_id

    # -- tool definitions -------------------------------------------------------
    def _register_all(self) -> None:
        ehr = self.ehr
        visit_types = list(VISIT_TYPES)
        visit_help = "; ".join(f"{v.key} = {v.label} ({v.minutes} min)" for v in VISIT_TYPES.values())

        def find_patient(ctx: CallContext, a: dict) -> dict:
            return ehr.find_patient(
                first_name=a.get("first_name"),
                last_name=a.get("last_name"),
                date_of_birth=a.get("date_of_birth"),
                phone=a.get("phone"),
            )

        def verified(ctx: CallContext, result: dict) -> None:
            # The gate opens for the call that asked, whether the record came from a trip
            # to the practice system or from one this call had already read.
            if result.get("status") == "verified":
                ctx.verified.add(result["patient"]["patient_id"])

        self._add(
            ToolSpec(
                name="find_patient",
                description=(
                    "Look up and verify a patient before discussing or changing anything on their record. "
                    "Send the last name and date of birth the caller gave (first name too if you have it). "
                    "A record is returned only when two identifiers match; otherwise the result says what to ask next. "
                    "When verified, the result includes the patient_id and their upcoming appointments. "
                    "Names come from speech and may be misspelled; send your best spelling."
                ),
                properties={
                    "last_name": {"type": "string", "description": "Patient's last name."},
                    "first_name": {"type": "string", "description": "Patient's first name, if known."},
                    "date_of_birth": {"type": "string", "description": "Date of birth as YYYY-MM-DD."},
                    "phone": {"type": "string", "description": "Phone number on file, digits only. Use the caller ID when it is provided."},
                },
                required=[],
                handler=find_patient,
                on_result=verified,
            )
        )

        def register_patient(ctx: CallContext, a: dict) -> dict:
            result = ehr.register_patient(
                first_name=a["first_name"],
                last_name=a["last_name"],
                date_of_birth=a["date_of_birth"],
                phone=a["phone"],
                insurance=a.get("insurance"),
            )
            ctx.verified.add(result["patient"]["patient_id"])
            return result

        self._add(
            ToolSpec(
                name="register_patient",
                description=(
                    "Create a record for someone new to the practice. Use only after find_patient returned not_found "
                    "and the caller confirmed they are a new patient. Confirm the spelling of the name and read the "
                    "date of birth and phone number back before calling this."
                ),
                properties={
                    "first_name": {"type": "string"},
                    "last_name": {"type": "string"},
                    "date_of_birth": {"type": "string", "description": "YYYY-MM-DD."},
                    "phone": {"type": "string", "description": "10-digit phone number."},
                    "insurance": {"type": "string", "description": "Insurance carrier, or 'none'."},
                },
                required=["first_name", "last_name", "date_of_birth", "phone"],
                handler=register_patient,
                side_effect=True,
            )
        )

        def list_appointments(ctx: CallContext, a: dict) -> dict:
            patient_id = self._require_verified(ctx, a["patient_id"])
            upcoming = ehr.upcoming_for(patient_id)
            return {
                "patient": ehr.patients[patient_id].full_name,
                "upcoming_appointments": [ehr.appointment_view(x) for x in upcoming],
            }

        self._add(
            ToolSpec(
                name="list_appointments",
                description="List a verified patient's upcoming appointments, with the appointment_id needed to reschedule or cancel.",
                properties={"patient_id": {"type": "string", "description": "From find_patient, e.g. P-1001."}},
                required=["patient_id"],
                handler=list_appointments,
                gated=True,
            )
        )

        def find_open_slots(ctx: CallContext, a: dict) -> dict:
            return ehr.find_open_slots(
                appointment_type=a["appointment_type"],
                earliest_date=a.get("earliest_date"),
                latest_date=a.get("latest_date"),
                time_of_day=a.get("time_of_day", "any"),
                provider=a.get("provider"),
                limit=a.get("limit", 3),
            )

        self._add(
            ToolSpec(
                name="find_open_slots",
                description=(
                    "Search the schedule for openings. Returns up to a few options spread across days, soonest first, "
                    "each with a slot_id to book. Narrow with dates and time_of_day to match what the caller asked for; "
                    "omit dates to get the soonest openings. If nothing is open in the window the result includes "
                    f"next_available. Appointment types: {visit_help}. Emergency visits can be same-day."
                ),
                properties={
                    "appointment_type": {"type": "string", "enum": visit_types},
                    "earliest_date": {"type": "string", "description": "First acceptable day, YYYY-MM-DD. Defaults to the next business day."},
                    "latest_date": {"type": "string", "description": "Last acceptable day, YYYY-MM-DD. Defaults to two weeks out."},
                    "time_of_day": {"type": "string", "enum": ["any", "morning", "afternoon"]},
                    "provider": {"type": "string", "description": "Only if the caller asks for a specific provider, e.g. 'Dr. Shah'."},
                    "limit": {"type": "integer", "description": "How many options to return (1-6). Default 3."},
                },
                required=["appointment_type"],
                handler=find_open_slots,
            )
        )

        def book_appointment(ctx: CallContext, a: dict) -> dict:
            patient_id = self._require_verified(ctx, a["patient_id"])
            return ehr.book_appointment(
                patient_id=patient_id,
                slot_id=a["slot_id"],
                appointment_type=a["appointment_type"],
                reason=a.get("reason"),
            )

        self._add(
            ToolSpec(
                name="book_appointment",
                description=(
                    "Book an opening for a verified patient. Call only after the caller has clearly said yes to that "
                    "specific day and time. If the result is slot_no_longer_available, apologize and offer the "
                    "alternatives it returns. Do not tell the caller they are booked until this returns status 'booked'."
                ),
                properties={
                    "patient_id": {"type": "string"},
                    "slot_id": {"type": "string", "description": "Exactly as returned by find_open_slots."},
                    "appointment_type": {"type": "string", "enum": visit_types},
                    "reason": {"type": "string", "description": "Short note for the dental team, in the caller's words."},
                },
                required=["patient_id", "slot_id", "appointment_type"],
                handler=book_appointment,
                side_effect=True,
            )
        )

        def reschedule_appointment(ctx: CallContext, a: dict) -> dict:
            appointment_id = self._require_verified_appointment(ctx, a["appointment_id"])
            return ehr.reschedule_appointment(appointment_id=appointment_id, new_slot_id=a["new_slot_id"])

        self._add(
            ToolSpec(
                name="reschedule_appointment",
                description=(
                    "Move an existing appointment to a new opening of the same type. Find the new time with "
                    "find_open_slots first, and call this only after the caller has said yes to the new day and time."
                ),
                properties={
                    "appointment_id": {"type": "string", "description": "From find_patient or list_appointments, e.g. A-5001."},
                    "new_slot_id": {"type": "string", "description": "Exactly as returned by find_open_slots."},
                },
                required=["appointment_id", "new_slot_id"],
                handler=reschedule_appointment,
                side_effect=True,
            )
        )

        def cancel_appointment(ctx: CallContext, a: dict) -> dict:
            appointment_id = self._require_verified_appointment(ctx, a["appointment_id"])
            return ehr.cancel_appointment(appointment_id=appointment_id, reason=a.get("reason"))

        self._add(
            ToolSpec(
                name="cancel_appointment",
                description=(
                    "Cancel an appointment. Call only after the caller confirmed they want to cancel that specific "
                    "appointment (offer to reschedule first). If late_cancellation is true, mention the policy gently."
                ),
                properties={
                    "appointment_id": {"type": "string"},
                    "reason": {"type": "string", "description": "Why they are cancelling, if they said."},
                },
                required=["appointment_id"],
                handler=cancel_appointment,
                side_effect=True,
            )
        )

        def take_message(ctx: CallContext, a: dict) -> dict:
            patient_id = a.get("patient_id")
            if patient_id and str(patient_id).strip().upper() not in ctx.verified:
                patient_id = None
            return ehr.take_message(
                caller_name=a["caller_name"],
                callback_number=a["callback_number"],
                message=a["message"],
                urgency=a.get("urgency", "normal"),
                patient_id=patient_id,
            )

        self._add(
            ToolSpec(
                name="take_message",
                description=(
                    "Leave a message for the office team to call the person back. Use for anything you cannot do "
                    "yourself: billing and insurance claims, clinical or medication questions, records requests, "
                    "complaints, or a caller who wants a person. Use urgency 'urgent' for pain or distress."
                ),
                properties={
                    "caller_name": {"type": "string"},
                    "callback_number": {"type": "string", "description": "10-digit number to call back."},
                    "message": {"type": "string", "description": "What they need, in one or two sentences."},
                    "urgency": {"type": "string", "enum": ["normal", "urgent"]},
                    "patient_id": {"type": "string", "description": "If the caller was verified."},
                },
                required=["caller_name", "callback_number", "message"],
                handler=take_message,
                side_effect=True,
            )
        )

        def end_call(ctx: CallContext, a: dict) -> dict:
            ctx.end_call_requested = True
            ctx.end_call_reason = a.get("reason", "")
            return {"status": "ending_call"}

        self._add(
            ToolSpec(
                name="end_call",
                description=(
                    "Hang up the phone. Use after the caller says goodbye or confirms they need nothing else, "
                    "and after you have said goodbye. Also use when the line stays silent after you have checked in."
                ),
                properties={"reason": {"type": "string", "description": "e.g. 'caller finished', 'no response'."}},
                required=[],
                handler=end_call,
                side_effect=True,
            )
        )

    def _add(self, spec: ToolSpec) -> None:
        self._specs[spec.name] = spec


_OFFER_DIRECTLY = {
    "type": "boolean",
    "description": (
        "Set true when all you will do with the result is offer these times to the caller, which is the usual case: "
        "the phone system then reads out the best two and asks which works, and you write nothing more this turn. "
        "Leave it out when you need to see the result first, for example to book a time the caller already agreed to."
    ),
}


def _ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
