"""The turn detector: is the caller's thought finished, judged from their words.

The transcripts are ones the streaming transcriber really produced on recorded calls,
including the places where a caller paused and then carried on.
"""

from __future__ import annotations

import pytest

from receptionist.turn import COMPLETE, INCOMPLETE, UNSURE, TurnDetector, judge

HELP = "Thanks for calling Willow Creek Dental, this is Maya. How can I help?"
DOB = "First I need to verify your record. Could you give me your date of birth?"
NAME_AND_DOB = "Can I get your husband's full name and date of birth so I can pull up his record?"
PHONE = "Before I register you, I need a few details. Could you give me your phone number first?"
CONFIRM = "Let me read that back: 415, 555, 0199. Is that correct?"
ANYTHING_ELSE = "You're all set for Tuesday at 2:30. Is there anything else I can help with?"


@pytest.mark.parametrize(
    "said, asked",
    [
        ("I'd like to book a", HELP),  # ends on a word that needs another
        ("It's really-", HELP),  # the transcriber's mark for a word it has not finished hearing
        ("November 2nd,", DOB),  # paused on a comma
        ("Hmm.", DOB),  # thinking out loud
        ("Um, 1:30 works, but wait.", HELP),  # changing their mind
        ("November 2nd.", DOB),  # a date of birth with no year
        ("Hmm. It should be July 12th.", DOB),
        ("Sure.", DOB),  # agreed to answer, has not answered
        ("Okay, thank you.", NAME_AND_DOB),
        ("It's 4415", PHONE),  # four digits of a phone number
    ],
)
def test_an_unfinished_thought_is_held(said, asked):
    assert judge(said, asked).state == INCOMPLETE


@pytest.mark.parametrize(
    "said, asked",
    [
        ("I'd like to book a cleaning.", HELP),
        ("I'm calling to find out when my appointment is.", HELP),  # a sentence that really does end on "is"
        ("Is he okay to drive himself, or should I call 911?", ""),
        ("November 2nd, 1975.", DOB),
        ("It's 441-555-0199.", PHONE),
        ("Yes, that's right.", CONFIRM),
        ("No, that's everything.", ANYTHING_ELSE),
        ("That's all I need.", ""),
        ("Hold on, let me grab my calendar.", HELP),  # asking for a moment is itself a finished turn
    ],
)
def test_a_finished_thought_is_answered_promptly(said, asked):
    assert judge(said, asked).state == COMPLETE


@pytest.mark.parametrize(
    "said, asked",
    [
        ("Hi, Maya.", HELP),  # a greeting, with the reason for calling still to come
        ("Hi, Maya. I'm calling about my husband.", HELP),  # a finished sentence, but nothing to act on yet
        ("Sure. It's Amara Okonkwo, O-K-O-N-K-W-O.", NAME_AND_DOB),  # the name, not yet the date of birth
    ],
)
def test_a_sentence_that_gives_nothing_to_act_on_gets_a_longer_wait(said, asked):
    assert judge(said, asked).state == UNSURE


def test_a_transcriber_that_punctuates_is_believed_when_it_leaves_a_sentence_open():
    # With nothing to go on, an unpunctuated line could be finished or not.
    assert judge("I need to reschedule").state == UNSURE
    # Once this line's transcriber has been seen to end sentences, a missing ending means "still going".
    detector = TurnDetector()
    detector.judge("Hi, Maya.")
    verdict = detector.judge("Hi, Maya. I'm thinking")
    assert verdict.state == INCOMPLETE and verdict.why == "sentence not finished"


def test_every_verdict_says_why():
    assert judge("I'd like to book a", HELP).why == "ends on 'a'"
    assert judge("November 2nd.", DOB).why == "date of birth has no year yet"
    assert judge("").state == INCOMPLETE


def test_a_full_stop_after_a_title_is_not_the_end_of_a_sentence():
    which = "I see two visits. Which one would you like to cancel?"
    assert judge("The exam with Dr.", which).state == INCOMPLETE
    assert judge("The exam with Dr. Shah on the 28th.", which).state == COMPLETE


def test_her_question_still_stands_after_a_closing_remark():
    asked = "Could you repeat your date of birth for me? In the meantime, I do have an opening today at 2:30 with Dr. Shah."
    assert judge("It's June 2nd.", asked).why == "date of birth has no year yet"
    assert judge("It's June 2nd, 1995.", asked).state == COMPLETE


def test_a_full_stop_the_transcriber_wrote_and_then_dropped_still_counts():
    # Seen on a recorded call: "Tell me what's on it." and then, the same words, "Tell me what's on it".
    detector = TurnDetector()
    assert detector.judge("Tell me what's on it.").state == COMPLETE
    assert detector.judge("Tell me what's on it").state == COMPLETE
    # Different words are a different sentence, and one the transcriber has left open.
    assert detector.judge("Tell me what's on it for next").state == INCOMPLETE
