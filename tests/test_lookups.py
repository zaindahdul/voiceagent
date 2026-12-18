"""Slow lookups, below the engines: the per-call cache, prefetch, side-by-side batches,
the time limit, and the words that go with them."""

from __future__ import annotations

import asyncio
import time

import pytest

from receptionist.lookups import (
    CHECK_INS_FIRST,
    CheckIns,
    LookupCache,
    acknowledgement,
    direct_reply,
    lookup_signal,
    summarize,
)
from receptionist.tools import CallContext, ToolRegistry

SARAH = {"last_name": "Chen", "date_of_birth": "1988-03-14"}
SARAH_PHONE = "(415) 555-0134"


class Trips:
    """Counts round trips to the practice system, each of which takes `seconds`."""

    def __init__(self, registry: ToolRegistry, seconds: float) -> None:
        self.count = 0
        self.seconds = seconds
        registry.trip = self._trip  # type: ignore[method-assign]

    async def _trip(self, ctx=None) -> None:
        self.count += 1
        await asyncio.sleep(self.seconds)


@pytest.fixture
def registry(ehr) -> ToolRegistry:
    return ToolRegistry(ehr)


def context(ehr, phone: str | None = None, ttl: float = 60.0, clock=time.monotonic) -> CallContext:
    return CallContext(call_id="t", caller_phone=phone, cache=LookupCache(ehr, ttl_s=ttl, clock=clock))


# -- side by side ----------------------------------------------------------------


async def test_lookups_in_one_batch_run_side_by_side_and_come_back_in_order(registry, ehr):
    trips = Trips(registry, 0.15)
    ctx = CallContext(call_id="t")
    started = time.perf_counter()
    outcomes = await registry.call_batch([("find_patient", SARAH), ("find_open_slots", {"appointment_type": "cleaning"})], ctx)
    elapsed = time.perf_counter() - started
    assert [o.name for o in outcomes] == ["find_patient", "find_open_slots"] and all(o.ok for o in outcomes)
    assert trips.count == 2 and elapsed < 0.28, "two lookups should cost the time of one"


async def test_a_lookup_that_needs_a_verified_patient_waits_for_the_verification_beside_it(registry):
    Trips(registry, 0.05)
    ctx = CallContext(call_id="t")
    outcomes = await registry.call_batch([("list_appointments", {"patient_id": "P-1001"}), ("find_patient", SARAH)], ctx)
    assert [o.ok for o in outcomes] == [True, True]
    assert outcomes[0].data["upcoming_appointments"]


async def test_a_change_runs_alone_and_in_its_place(registry, ehr):
    Trips(registry, 0.05)
    ctx = CallContext(call_id="t")
    slot = ehr.find_open_slots(appointment_type="cleaning")["slots"][0]["slot_id"]
    order: list[str] = []
    outcomes = await registry.call_batch(
        [("find_patient", SARAH), ("book_appointment", {"patient_id": "P-1001", "slot_id": slot, "appointment_type": "cleaning"}), ("list_appointments", {"patient_id": "P-1001"})],
        ctx,
        lambda outcome: order.append(outcome.name),
    )
    assert order == ["find_patient", "book_appointment", "list_appointments"]
    assert outcomes[1].data["status"] == "booked"
    assert len(outcomes[2].data["upcoming_appointments"]) == 2, "the listing after the booking sees the booking"


# -- the time limit ----------------------------------------------------------------


async def test_a_lookup_that_does_not_answer_in_time_is_given_up_on(registry):
    Trips(registry, 0.5)
    registry.timeout_s = 0.1
    outcome = await registry.call("find_patient", SARAH, CallContext(call_id="t"))
    assert not outcome.ok and outcome.source == "timeout"
    assert outcome.data["error"] == "lookup_timed_out" and "text or call back" in outcome.data["message"]


async def test_a_change_that_does_not_answer_in_time_is_not_made(registry, ehr):
    Trips(registry, 0.2)
    ctx = CallContext(call_id="t", verified={"P-1001"})
    slot = ehr.find_open_slots(appointment_type="cleaning")["slots"][0]["slot_id"]
    before = len(ehr.appointments)
    registry.timeout_s = 0.05
    outcome = await registry.call("book_appointment", {"patient_id": "P-1001", "slot_id": slot, "appointment_type": "cleaning"}, ctx)
    assert outcome.data["error"] == "system_timeout" and "NOT done" in outcome.data["message"]
    await asyncio.sleep(0.3)
    assert len(ehr.appointments) == before, "an abandoned booking must not land later"


# -- remembering what was read ---------------------------------------------------------


async def test_the_same_lookup_twice_makes_one_trip_until_the_schedule_changes(registry, ehr):
    trips = Trips(registry, 0.01)
    ctx = context(ehr)
    ctx.verified.add("P-1001")
    first = await registry.call("list_appointments", {"patient_id": "P-1001"}, ctx)
    again = await registry.call("list_appointments", {"patient_id": "P-1001"}, ctx)
    assert (first.source, again.source, trips.count) == ("system", "cache", 1)
    assert again.data == first.data
    ehr.cancel_appointment(appointment_id="A-5001")
    after = await registry.call("list_appointments", {"patient_id": "P-1001"}, ctx)
    assert after.source == "system" and after.data["upcoming_appointments"] == []


async def test_one_read_of_the_schedule_answers_every_search_until_it_is_stale(registry, ehr):
    trips = Trips(registry, 0.01)
    clock = [100.0]
    ctx = context(ehr, ttl=60.0, clock=lambda: clock[0])
    await registry.call("find_open_slots", {"appointment_type": "cleaning"}, ctx)
    other = await registry.call("find_open_slots", {"appointment_type": "exam", "time_of_day": "afternoon"}, ctx)
    assert other.source == "cache" and other.ok and trips.count == 1
    assert all(slot["provider"].startswith("Dr.") for slot in other.data["slots"]), "a different search, answered correctly"
    clock[0] += 61
    stale = await registry.call("find_open_slots", {"appointment_type": "exam", "time_of_day": "afternoon"}, ctx)
    assert stale.source == "system" and trips.count == 2


async def test_two_requests_for_the_same_thing_at_once_share_one_trip(registry, ehr):
    trips = Trips(registry, 0.1)
    ctx = context(ehr)
    a, b = await asyncio.gather(registry.call("find_patient", SARAH, ctx), registry.call("find_patient", SARAH, ctx))
    assert trips.count == 1 and a.data == b.data and a.data["status"] == "verified"


async def test_giving_up_on_a_read_does_not_cancel_it_for_the_next_asker(registry, ehr):
    trips = Trips(registry, 0.2)
    ctx = context(ehr)
    registry.timeout_s = 0.05
    assert (await registry.call("find_patient", SARAH, ctx)).source == "timeout"
    registry.timeout_s = 5
    again = await registry.call("find_patient", SARAH, ctx)
    assert again.ok and trips.count == 1, "the first read carried on and answered the second request"


# -- reading ahead ---------------------------------------------------------------------


async def test_caller_id_prefetch_makes_verification_instant_but_still_needs_two_identifiers(registry, ehr):
    trips = Trips(registry, 0.02)
    ctx = context(ehr, SARAH_PHONE)
    ctx.cache.prefetch(registry.trip, ctx.caller_phone)
    await asyncio.sleep(0.06)
    assert trips.count == 2, "the caller's record and the schedule, read as the call connects"
    assert not ctx.verified, "having the record on hand verifies nobody"
    wrong = await registry.call("find_patient", {"last_name": "Chen", "date_of_birth": "1990-01-01"}, ctx)
    assert wrong.data["status"] != "verified" and wrong.source == "system" and "P-1001" not in ctx.verified
    right = await registry.call("find_patient", SARAH, ctx)
    assert right.source == "cache" and right.data["patient"]["patient_id"] == "P-1001" and "P-1001" in ctx.verified
    slots = await registry.call("find_open_slots", {"appointment_type": "cleaning"}, ctx)
    assert slots.source == "cache" and trips.count == 3, "only the wrong date of birth went to the system"


async def test_a_prefetch_still_in_flight_is_waited_on_rather_than_repeated_from_scratch(registry, ehr):
    trips = Trips(registry, 0.2)
    ctx = context(ehr, SARAH_PHONE)
    ctx.cache.prefetch(registry.trip, ctx.caller_phone)
    await asyncio.sleep(0.15)
    started = time.perf_counter()
    outcome = await registry.call("find_patient", SARAH, ctx)
    assert outcome.ok and time.perf_counter() - started < 0.15, "answered when the prefetch landed, not a full trip later"


async def test_someone_else_on_the_callers_phone_is_still_looked_up(registry, ehr):
    Trips(registry, 0.01)
    ctx = context(ehr, SARAH_PHONE)
    ctx.cache.prefetch(registry.trip, ctx.caller_phone)
    await asyncio.sleep(0.05)
    outcome = await registry.call("find_patient", {"last_name": "Johnson", "date_of_birth": "1975-11-02"}, ctx)
    assert outcome.source == "system" and outcome.data["patient"]["name"] == "Marcus Johnson"


async def test_closing_the_call_drops_whatever_was_still_in_flight(registry, ehr):
    Trips(registry, 5)
    ctx = context(ehr, SARAH_PHONE)
    ctx.cache.prefetch(registry.trip, ctx.caller_phone)
    await asyncio.sleep(0.01)
    ctx.cache.close()
    await asyncio.sleep(0.01)
    assert not [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]


# -- words ---------------------------------------------------------------------------


async def test_results_carry_a_line_that_can_be_spoken(registry, ehr):
    ctx = CallContext(call_id="t")
    found = await registry.call("find_patient", SARAH, ctx)
    assert found.data["say"].startswith("Sarah Chen is verified. Coming up: a cleaning and checkup with Jenna on ")
    slots = await registry.call("find_open_slots", {"appointment_type": "cleaning", "limit": 3}, ctx)
    assert slots.data["say"].startswith("I have ") and slots.data["say"].endswith("Does either of those work?")
    assert slots.data["say"].count(" with ") == 2, "two options at most, however many came back"
    assert direct_reply("find_open_slots", slots.data) == slots.data["say"]
    assert direct_reply("find_patient", found.data) is None, "only a search for openings can stand in for the model's reply"
    assert summarize("find_open_slots", {"slots": [], "next_available": {"when": "Monday at 9 AM", "provider": "Jenna"}}).startswith(
        "I don't have anything open in that window. The next opening is Monday at 9 AM with Jenna."
    )


def test_acknowledgements_name_what_is_being_looked_up():
    assert acknowledgement("find_open_slots", {"appointment_type": "cleaning", "earliest_date": "2026-12-22", "latest_date": "2026-12-22", "time_of_day": "afternoon"}) == (
        "Let me check our cleaning and checkup openings for Tuesday afternoon."
    )
    assert acknowledgement("find_open_slots", {"appointment_type": "exam"}) == "Let me check our exam openings."
    assert acknowledgement("find_patient", {"last_name": "Chen"}) == "Let me pull up that record."
    assert acknowledgement("end_call", {}) == ""


def test_check_ins_rotate():
    lines = CheckIns()
    firsts = [lines.start()[0] for _ in range(len(CHECK_INS_FIRST) + 1)]
    assert len(set(firsts[:-1])) == len(CHECK_INS_FIRST) and firsts[-1] == firsts[0]
    assert all(a != b for a, b in zip(firsts, firsts[1:]))


@pytest.mark.parametrize(
    "heard, expected",
    [
        ("Hi, this is Sarah Chen, date of birth March 14th, 1988", "identity"),
        ("It's December twenty-fifth, nineteen fifty-eight", "identity"),
        ("my birthday is 3/14/1988", "identity"),
        ("Do you have any openings tomorrow afternoon", "availability"),
        ("I'd like to book a cleaning for next week", "availability"),
        ("Hi, this is Sarah Chen, date of birth March", None),
        ("What are your hours on Friday", None),
        ("I need to cancel", None),
    ],
)
def test_a_lookup_is_recognised_as_inevitable_from_half_a_sentence(heard, expected):
    assert lookup_signal(heard) == expected
