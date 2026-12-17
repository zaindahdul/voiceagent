"""Speech text handling, and the conversation history rules the Claude API requires."""

from __future__ import annotations

import pytest

from receptionist.history import History, demote_system_notes, truncate_to_heard
from receptionist.text import SentenceChunker, SpokenTracker, asks_for_time, is_backchannel, looks_like_echo, norm_key, speechify


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("Thursday, December 17th at 2:30 PM with Dr. Shah", "Thursday, December seventeenth at two thirty PM with Doctor Shah"),
        ("We open at 8 AM and close at 17:00.", "We open at eight AM and close at five PM."),
        ("Call (415) 555-0142.", "Call four one five, five five five, zero one four two."),
        ("That's $129, or $39.50 a month.", "That's one hundred twenty-nine dollars, or thirty-nine dollars and fifty cents a month."),
        ("2180 Mission Street, Suite 200", "twenty-one eighty Mission Street, Suite two hundred"),
        ("Born March 14, 1988? Call 911.", "Born March fourteenth, nineteen eighty-eight? Call nine one one."),
        ("**Great!** 😀 <thinking>plan</thinking>Sure.", "Great! Sure."),
        ("It takes 3.5 hours — okay?", "It takes three point five hours, okay?"),
    ],
)
def test_text_is_rewritten_the_way_a_person_would_say_it(written, spoken):
    assert speechify(written) == spoken


def test_sentences_are_released_as_soon_as_they_complete():
    chunker, out = SentenceChunker(), []
    for piece in ["Sure, one sec", "ond. I have Thurs", "day at 2:30 with Dr. Sh", "ah. Does that wo", "rk?"]:
        out += chunker.feed(piece)
    assert out == ["Sure, one second.", "I have Thursday at 2:30 with Dr. Shah."]
    assert chunker.flush() == "Does that work?"


def test_long_unpunctuated_text_is_still_released():
    chunker = SentenceChunker(max_chars=60)
    out = chunker.feed("this is a very long run of words without any sentence punctuation at all, that keeps going and going")
    assert out and all(len(piece) <= 60 for piece in out)


def test_listening_noises_and_echo():
    assert is_backchannel("Mm-hmm.") and is_backchannel("uh huh") and not is_backchannel("yeah, Friday") and not is_backchannel("")
    assert looks_like_echo("Thursday at two", "I have Thursday at two thirty") and not looks_like_echo("actually wait", "I have Thursday at two thirty")
    assert norm_key("I need to reschedule.") == norm_key("i need to reschedule")
    assert asks_for_time("Hold on, let me grab my calendar") and not asks_for_time("Tuesday works")


def test_what_the_caller_heard_is_cut_at_a_word_boundary():
    tracker = SpokenTracker()
    tracker.add_segment(0, "Sure, one second.", "Sure, one second. ")
    tracker.add_segment(1, "I have Thursday at 2:30 PM.", "I have Thursday at two thirty PM. ")
    total = tracker.total_chars
    tracker.add_audio(total * 50, [i * 50 for i in range(total)])  # 50 ms per character
    assert tracker.heard(0) == []
    assert tracker.heard(300) == [(0, "Sure,")]
    assert tracker.heard(1500) == [(0, "Sure, one second."), (1, "I have")]
    assert tracker.heard_text(10**6) == "Sure, one second. I have Thursday at 2:30 PM."


def test_heard_text_is_estimated_when_the_voice_returns_no_timings():
    tracker = SpokenTracker()
    tracker.add_segment(0, "Hello there my friend.", "Hello there my friend. ")
    tracker.add_audio(1000)
    assert tracker.heard_text(500) == "Hello there"
    assert tracker.heard_text(1000) == "Hello there my friend."


# -- history -------------------------------------------------------------------------


def test_notes_follow_a_user_turn_and_use_the_system_role():
    history = History()
    history.commit(user_text="(The call just connected.)", produced=[{"role": "assistant", "content": [{"type": "text", "text": "Hi!"}]}])
    history.commit(user_text="(silence on the line)", note="Phone system: silent 8s.", produced=[{"role": "assistant", "content": [{"type": "text", "text": "Still there?"}]}])
    roles = [m["role"] for m in history.messages]
    assert roles == ["user", "assistant", "user", "system", "assistant"]
    for index, message in enumerate(history.messages):
        if message["role"] == "system":
            assert history.messages[index - 1]["role"] == "user" and history.messages[index + 1]["role"] == "assistant"


def test_caller_words_after_tool_results_share_one_user_turn():
    history = History()
    history.commit(
        user_text="Book it.",
        produced=[
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "book_appointment", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "{}"}]},
        ],
    )
    preview = history.preview(user_text="Actually, wait.", note="Phone system: interrupted.")
    assert [m["role"] for m in preview] == ["user", "assistant", "user", "system"]
    assert [b["type"] for b in preview[2]["content"]] == ["tool_result", "text"]
    assert len(history.messages) == 3, "previewing records nothing"


def test_a_note_without_a_reply_is_not_recorded():
    history = History()
    history.commit(user_text="Hello?", note=None, produced=[])
    history.commit(user_text="Anyone there?", produced=[{"role": "assistant", "content": [{"type": "text", "text": "Yes!"}]}])
    assert history.messages[0] == {"role": "user", "content": [{"type": "text", "text": "Hello?"}, {"type": "text", "text": "Anyone there?"}]}


def test_interrupted_reply_keeps_completed_tool_calls_and_only_heard_words():
    produced = [
        {"role": "assistant", "content": [{"type": "text", "text": "One second."}, {"type": "tool_use", "id": "t1", "name": "book_appointment", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": '{"status":"booked"}'}]},
        {"role": "assistant", "content": [{"type": "text", "text": "You're booked for Thursday at two. Anything else?"}]},
    ]
    kept = truncate_to_heard(produced, {0: "One second.", 1: "You're booked for"})
    assert kept[0]["content"][0]["text"] == "One second." and kept[0]["content"][1]["type"] == "tool_use"
    assert kept[1]["content"][0]["type"] == "tool_result"
    assert kept[2]["content"] == [{"type": "text", "text": "You're booked for"}]
    # Nothing of the final answer heard: the booking is still on record, the words are not.
    kept = truncate_to_heard(produced, {0: "One"})
    assert [m["role"] for m in kept] == ["assistant", "user"]
    # A tool call with no result never ran, so it is dropped.
    assert truncate_to_heard(produced[:1], {0: "One second."}) == [{"role": "assistant", "content": [{"type": "text", "text": "One second."}]}]


def test_notes_fold_into_the_user_turn_for_models_without_the_system_role():
    messages = [
        {"role": "user", "content": "Friday please."},
        {"role": "system", "content": "Phone system: interrupted."},
    ]
    demoted = demote_system_notes(messages)
    assert len(demoted) == 1 and demoted[0]["role"] == "user"
    assert demoted[0]["content"][-1]["text"] == "<phone_system>Phone system: interrupted.</phone_system>"
