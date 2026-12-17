"""The simulated practice system and the tool layer in front of it."""

from __future__ import annotations

import pytest

from receptionist.ehr import EHRError, parse_date
from receptionist.ehr.store import names_match
from receptionist.tools import CallContext, ToolRegistry


@pytest.fixture
def registry(ehr) -> ToolRegistry:
    return ToolRegistry(ehr)


@pytest.fixture
def ctx() -> CallContext:
    return CallContext(call_id="test")


# -- matching people from speech ---------------------------------------------------


@pytest.mark.parametrize(
    "said, expected",
    [
        ("1988-03-14", (1988, 3, 14)),
        ("03/14/1988", (1988, 3, 14)),
        ("March 14th, 1988", (1988, 3, 14)),
        ("14 March 1988", (1988, 3, 14)),
        ("3-14-88", (1988, 3, 14)),
        ("the fourteenth", None),
        ("1988-02-30", None),
    ],
)
def test_dates_of_birth_are_read_in_the_forms_people_and_models_use(said, expected):
    parsed = parse_date(said)
    assert (parsed and (parsed.year, parsed.month, parsed.day)) == expected


def test_names_survive_speech_recognition_spelling():
    assert names_match("Rodrigues", "Rodriguez")
    assert names_match("OBrien", "O'Brien")
    assert names_match("chen", "Chen")
    assert not names_match("Chan", "Kim")


def test_a_record_needs_two_matching_identifiers(ehr):
    assert ehr.find_patient(last_name="Chen", date_of_birth="1988-03-14")["status"] == "verified"
    assert ehr.find_patient(phone="415-555-0134", date_of_birth="1988-03-14")["status"] == "verified"
    name_only = ehr.find_patient(last_name="Chen")
    assert name_only["status"] == "not_verified" and "patient" not in name_only
    wrong_dob = ehr.find_patient(last_name="Chen", date_of_birth="1990-01-01")
    assert wrong_dob["status"] == "not_verified" and "date of birth" in wrong_dob["message"]
    assert ehr.find_patient(last_name="Zzyzx", date_of_birth="1970-01-01")["status"] == "not_found"


def test_a_shared_family_phone_does_not_pick_a_person(ehr):
    assert ehr.find_patient(last_name="Nguyen", phone="(415) 555-0166")["status"] == "multiple_matches"
    lily = ehr.find_patient(first_name="Lily", last_name="Nguyen", phone="(415) 555-0166")
    assert lily["status"] == "verified" and lily["patient"]["name"] == "Lily Nguyen"


# -- the schedule ------------------------------------------------------------------


def test_openings_respect_hours_roles_and_holidays(ehr):
    cleaning = ehr.find_open_slots(appointment_type="cleaning", limit=6)
    assert cleaning["slots"] and all(s["slot_id"].split("-")[0] in {"LIN", "REYES"} for s in cleaning["slots"])
    assert not any("today" in s["when"] for s in cleaning["slots"]), "routine visits are not same-day"
    emergency = ehr.find_open_slots(appointment_type="emergency")
    assert "today" in emergency["slots"][0]["when"]
    christmas = ehr.find_open_slots(appointment_type="exam", earliest_date="2026-12-25", latest_date="2026-12-25")
    assert christmas["slots"] == [] and "next_available" in christmas
    weekend = ehr.find_open_slots(appointment_type="exam", earliest_date="2026-12-19", latest_date="2026-12-20")
    assert weekend["slots"] == []
    with pytest.raises(EHRError) as err:
        ehr.find_open_slots(appointment_type="cleaning", provider="Dr. Shah")
    assert err.value.code == "provider_mismatch"


def test_options_are_spread_across_days(ehr):
    slots = ehr.find_open_slots(appointment_type="cleaning", limit=3)["slots"]
    days = {s["slot_id"].split("-")[1] for s in slots}
    assert len(days) == 3


def test_book_reschedule_cancel_round_trip(ehr):
    slots = ehr.find_open_slots(appointment_type="cleaning", limit=3)["slots"]
    booked = ehr.book_appointment(patient_id="P-1002", slot_id=slots[0]["slot_id"], appointment_type="cleaning")
    appointment_id = booked["appointment"]["appointment_id"]
    assert booked["status"] == "booked" and booked["appointment"]["when"] == slots[0]["when"]
    # The time is gone for everyone else, and the same patient cannot double-book it.
    assert slots[0]["slot_id"] not in [s["slot_id"] for s in ehr.find_open_slots(appointment_type="cleaning", limit=6)["slots"]]
    with pytest.raises(EHRError) as err:
        ehr.book_appointment(patient_id="P-1008", slot_id=slots[0]["slot_id"], appointment_type="cleaning")
    assert err.value.code == "slot_no_longer_available" and err.value.extra["alternatives"]

    moved = ehr.reschedule_appointment(appointment_id=appointment_id, new_slot_id=slots[1]["slot_id"])
    assert moved["status"] == "rescheduled" and moved["previous"]["when"] == slots[0]["when"]
    assert slots[0]["slot_id"] in [s["slot_id"] for s in ehr.find_open_slots(appointment_type="cleaning", limit=6)["slots"]], "old time is freed"

    cancelled = ehr.cancel_appointment(appointment_id=appointment_id)
    assert cancelled["status"] == "cancelled"
    with pytest.raises(EHRError) as err:
        ehr.cancel_appointment(appointment_id=appointment_id)
    assert err.value.code == "appointment_not_active"


def test_a_slot_can_be_lost_between_offer_and_booking(ehr):
    slot = ehr.find_open_slots(appointment_type="exam")["slots"][0]["slot_id"]
    ehr.fail_next_booking = True
    with pytest.raises(EHRError) as err:
        ehr.book_appointment(patient_id="P-1002", slot_id=slot, appointment_type="exam")
    assert err.value.code == "slot_no_longer_available"
    alternatives = err.value.extra["alternatives"]
    assert alternatives and alternatives[0]["slot_id"] != slot
    assert ehr.book_appointment(patient_id="P-1002", slot_id=alternatives[0]["slot_id"], appointment_type="exam")["status"] == "booked"


def test_cancelling_inside_24_hours_flags_the_policy(ehr):
    slot = ehr.find_open_slots(appointment_type="emergency")["slots"][0]["slot_id"]
    booked = ehr.book_appointment(patient_id="P-1004", slot_id=slot, appointment_type="emergency")
    result = ehr.cancel_appointment(appointment_id=booked["appointment"]["appointment_id"])
    assert result["late_cancellation"] is True and "24 hours" in result["policy"]


def test_new_patients_can_register_and_are_not_duplicated(ehr):
    first = ehr.register_patient(first_name="amara", last_name="okonkwo", date_of_birth="1995-06-02", phone="415 555 0199")
    assert first["status"] == "registered" and first["patient"]["name"] == "Amara Okonkwo"
    again = ehr.register_patient(first_name="Amara", last_name="Okonkwo", date_of_birth="June 2, 1995", phone="4155550199")
    assert again["status"] == "already_registered" and again["patient"]["patient_id"] == first["patient"]["patient_id"]
    with pytest.raises(EHRError):
        ehr.register_patient(first_name="A", last_name="B", date_of_birth="2031-01-01", phone="4155550199")


# -- the tool layer ----------------------------------------------------------------


async def test_identity_gate_is_enforced_in_code(registry, ctx, ehr):
    slot = ehr.find_open_slots(appointment_type="cleaning")["slots"][0]["slot_id"]
    for name, args in [
        ("list_appointments", {"patient_id": "P-1001"}),
        ("book_appointment", {"patient_id": "P-1001", "slot_id": slot, "appointment_type": "cleaning"}),
        ("cancel_appointment", {"appointment_id": "A-5001"}),
        ("reschedule_appointment", {"appointment_id": "A-5001", "new_slot_id": slot}),
    ]:
        outcome = await registry.call(name, args, ctx)
        assert not outcome.ok and outcome.data["error"] == "identity_not_verified", name
    verified = await registry.call("find_patient", {"last_name": "Chen", "date_of_birth": "1988-03-14"}, ctx)
    assert verified.ok and ctx.verified == {"P-1001"}
    assert (await registry.call("list_appointments", {"patient_id": "p-1001"}, ctx)).ok
    # Verifying Sarah does not open Elena's record.
    other = await registry.call("list_appointments", {"patient_id": "P-1003"}, ctx)
    assert other.data["error"] == "identity_not_verified"


async def test_bad_arguments_come_back_as_instructions_not_exceptions(registry, ctx):
    missing = await registry.call("book_appointment", {"patient_id": "P-1001"}, ctx)
    assert not missing.ok and "slot_id" in missing.data["message"]
    bad_enum = await registry.call("find_open_slots", {"appointment_type": "root canal"}, ctx)
    assert not bad_enum.ok and "must be one of" in bad_enum.data["message"]
    loose = await registry.call("find_open_slots", {"appointment_type": "New Patient Exam", "limit": "2", "unknown": 1}, ctx)
    assert loose.ok and loose.args == {"appointment_type": "new_patient_exam", "limit": 2}
    assert not (await registry.call("no_such_tool", {}, ctx)).ok
    assert registry.parse_arguments('{"a": 1}') == {"a": 1} and registry.parse_arguments("{oops") is None


async def test_end_call_sets_the_flag_the_engines_act_on(registry, ctx):
    outcome = await registry.call("end_call", {"reason": "caller finished"}, ctx)
    assert outcome.ok and ctx.end_call_requested and ctx.end_call_reason == "caller finished"


def test_one_definition_renders_for_both_providers(registry):
    openai_tools, anthropic_tools = registry.openai_tools(), registry.anthropic_tools()
    assert [t["name"] for t in openai_tools] == [t["name"] for t in anthropic_tools]
    assert all(t["type"] == "function" and t["parameters"]["additionalProperties"] is False for t in openai_tools)
    assert all(t["input_schema"]["type"] == "object" and t["eager_input_streaming"] is True for t in anthropic_tools)
    changing = {s.name for s in registry.specs() if s.side_effect}
    assert changing == {"register_patient", "book_appointment", "reschedule_appointment", "cancel_appointment", "take_message", "end_call"}


def test_a_reset_never_reissues_an_id_from_before_it(ehr):
    def register(first: str) -> str:
        return ehr.register_patient(first_name=first, last_name="Okafor", date_of_birth="1990-05-05", phone="(415) 555-0199")["patient"]["patient_id"]

    seeded = sorted(ehr.patients)
    first = register("Ada")
    assert first not in seeded
    ehr.reset()
    assert sorted(ehr.patients) == seeded, "the starting records keep the same IDs"
    second = register("Ben")
    assert second not in seeded and second != first, "a call still holding the old ID must not now see someone else"


async def test_a_number_too_large_to_be_a_count_is_refused_not_raised(registry, ctx):
    outcome = await registry.call("find_open_slots", {"appointment_type": "cleaning", "limit": float("inf")}, ctx)
    assert outcome.ok is False and outcome.data["error"] == "invalid_arguments"
