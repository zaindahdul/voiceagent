"""Has the caller finished their thought? Decided from their words, not from the clock.

A silence timer cannot tell "I'd like to book a ... (thinking)" from "I'd like to book a
cleaning." Both are followed by the same quiet. The words can: the first ends on a word that
needs another, the second is a finished request. `judge` reads the transcript so far, and what
the receptionist last asked, and gives one of three verdicts:

* ``complete``    a finished question, request or answer: reply after a short pause
* ``unsure``      finished as a sentence, but nothing to act on yet ("Hi, Maya."): wait longer
* ``incomplete``  cut off, trailing off, or an answer still missing a piece: wait much longer

The cascade engine turns the verdict into how much silence it needs before it speaks
(`engines/cascade.py`). Nothing here is timed, and nothing here calls a model: it is a few
dozen word-level rules, run on every transcript update, written against what the streaming
transcriber actually emits (it punctuates as it goes, and marks a word it has not finished
hearing with a trailing hyphen).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .text import asks_for_time, norm_key, words

COMPLETE = "complete"
UNSURE = "unsure"
INCOMPLETE = "incomplete"


@dataclass(frozen=True)
class Verdict:
    state: str  # COMPLETE | UNSURE | INCOMPLETE
    why: str  # a few words for the call log and the test page

    @property
    def complete(self) -> bool:
        return self.state == COMPLETE

    @property
    def incomplete(self) -> bool:
        return self.state == INCOMPLETE


# ---------------------------------------------------------------------------
# Word lists
# ---------------------------------------------------------------------------

# Words a sentence cannot end on, whatever punctuation the transcriber put after them.
_NEEDS_MORE = {
    "a", "an", "the", "my", "your", "our", "their", "and", "but", "or", "nor", "because", "cause", "cuz",
    "if", "unless", "although", "whereas", "while", "plus", "than", "i", "we", "i'm", "we're", "you're",
    "they're", "he's", "she's", "it's", "that's", "there's", "here's", "what's", "who's", "i've", "we've",
    "you've", "they've", "i'd", "we'd", "i'll", "we'll", "you'll", "they'll", "let's", "gonna", "wanna",
    "gotta", "every", "another", "very", "really", "whether", "like", "also", "actually", "basically",
    "well", "wait", "um", "uh", "umm", "uhh", "er", "erm",
}  # fmt: skip
# Words a sentence only sometimes ends on ("...when my appointment is.", "Yes, I do.").
_USUALLY_NEEDS_MORE = {
    "to", "for", "at", "on", "in", "with", "of", "from", "by", "about", "around", "before", "after",
    "between", "into", "until", "till", "is", "are", "was", "were", "am", "be", "been", "can", "could",
    "will", "would", "should", "do", "does", "did", "have", "has", "had", "need", "want",
}  # fmt: skip
# A full stop after one of these is part of the word, not the end of a sentence ("with Dr.").
_TITLES = {"dr", "mr", "mrs", "ms", "st", "jr", "sr", "prof", "vs"}
_SUBJECTS = {"i", "you", "we", "they", "he", "she", "it", "that", "there", "this"}
_CLAUSE_OPENERS = {"what", "when", "where", "who", "how", "why", "which", "whether", "if", "whatever", "whenever"}
_SO_AFTER = {"think", "hope", "guess", "suppose", "believe", "imagine", "expect", "said", "say", "do", "did", "does", "or"}
_HESITATIONS = {"um", "uh", "umm", "uhh", "er", "erm", "hmm", "hm", "hmmm", "mm", "mmm", "ah", "oh", "well", "so", "like"}

_YES = {"yes", "yeah", "yep", "yup", "correct", "absolutely", "definitely", "certainly", "exactly"}
_NO = {"no", "nope", "nah"}
# Agreeing or acknowledging without quite saying yes ("Okay.", "Got it, thanks.", "Sounds good.").
_ACKS = _YES | {
    "sure", "okay", "ok", "alright", "right", "please", "perfect", "great", "fine", "mhm", "got", "see", "understood",
    "helpful", "good", "know", "cool", "awesome", "wonderful", "nice", "works", "sounds",
}  # fmt: skip
# Words that can pad an answer without adding to it ("Yes, thank you.", "Okay, that would be great.").
_PADDING = {"thanks", "thank", "you", "so", "much", "of", "course", "that", "that's", "it", "is", "would", "be",
            "for", "me", "maya", "very", "all", "oh", "to", "i"}  # fmt: skip
_GREETINGS = {"hi", "hello", "hey", "hiya", "good", "morning", "afternoon", "evening", "there", "maya", "yes", "yeah"}

_MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_HAS_MONTH = re.compile(rf"\b{_MONTH}\b|\b\d{{1,2}}\s*[/-]\s*\d{{1,2}}\b", re.I)
_HAS_YEAR = re.compile(
    r"\b(?:19|20)\d{2}\b|\b\d{1,2}\s*[/-]\s*\d{1,2}\s*[/-]\s*\d{2}\b|'\d{2}\b|\bnineteen\b|\btwo thousand\b|\btwenty[- ](?:oh|o|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b",
    re.I,
)
_DIGIT_WORDS = {"zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"}

_CLOSING = re.compile(
    r"\b(?:bye|goodbye|good night|take care|see you|talk to you (?:later|soon)|have a (?:good|great|nice|wonderful) (?:day|one|night|evening|weekend)|"
    r"that's (?:all|everything|it)|that is (?:all|everything)|that'll be all|nothing else|i'm (?:all )?set|never ?mind|forget it|"
    r"thanks|thank you)\b",
    re.I,
)
_REQUEST = re.compile(
    r"\b(?:i'd like|i would like|i need|i want|i wanted|i was hoping|i was wondering|i'm wondering|i'm hoping|i'm looking|i have to|"
    r"i've got to|i'm calling to|i'm calling because|calling to|i'm trying to|should i|do i|"
    r"can you|could you|would you|will you|can i|could i|may i|can we|could we|do you|does (?:it|that|he|she)|is there|are there|"
    r"is it|is that|are you|what (?:time|day|days|is|are|about|do|does)|what's|when (?:is|are|do|does|can)|where (?:is|are|do)|"
    r"how (?:much|long|many|do|does|soon)|please|tell me|let me know|go ahead|book (?:it|that|me)|cancel (?:it|that)|"
    r"i'll take|i'll do|let's do|let's go with|sign me up|put me down)\b",
    re.I,
)

# What the receptionist asked for, read off her last question.
_ASKS_DOB = re.compile(r"\b(?:date of birth|birth ?date|birthday|(?:were|was) (?:you|he|she|they) born)\b", re.I)
_ASKS_PHONE = re.compile(r"\b(?:phone|ten[- ]digit|10[- ]digit|best number|number (?:on|for|to)|call ?back number|reach you)\b", re.I)
_ASKS_NAME = re.compile(r"\bname\b|\bspell", re.I)
_ASKS_OPEN = re.compile(r"\bhow (?:can|may) i (?:help|assist)|\bwhat can i (?:do|help)|\bwhat's going on|\bwhat brings", re.I)
_ASKS_MORE = re.compile(r"\b(?:anything|something) else\b", re.I)
_ASKS_FOR_WORDS = re.compile(r"\b(?:give|tell|share|spell|repeat|say|provide|describe|explain|let me know|get your|have your|what|which|who|when|where|how)\b", re.I)
_YES_NO_OPENING = re.compile(r"^(?:and |so |okay,? |alright,? |great,? |now,? )*(?:is|are|was|were|do|does|did|can|could|will|would|should|have|has|shall|may)\b", re.I)
_YES_NO_TAG = re.compile(r"\b(?:is that (?:right|correct|okay|ok)|does that (?:work|sound)|sound (?:good|okay|ok|right)|right|correct|okay|ok)\?\s*$", re.I)

_SENTENCE_END = re.compile(r"[.?!]+[\"')\]]*(?:\s+|$)")
_TRAILING_CLOSERS = "\"')] \t\r\n"


_TITLE_STOP = re.compile(r"\b(dr|mr|mrs|ms|st|jr|sr|prof|vs)\.", re.I)


def _sentences(text: str) -> list[str]:
    """Sentences with their closing punctuation. "Dr. Shah" is not two of them."""
    plain = _TITLE_STOP.sub(r"\1", text or "")
    return [s.strip() for s in re.findall(r"[^.?!]+[.?!]*", plain) if s.strip()]


def _last_sentence(text: str) -> str:
    """The sentence still being said, without its closing punctuation."""
    sentences = _sentences(text)
    return sentences[-1].rstrip(".?! ") if sentences else ""


def _digits_said(text: str) -> int:
    return sum(ch.isdigit() for ch in text) + sum(1 for w in words(text) if w in _DIGIT_WORDS)


class _Asked:
    """What kind of answer the receptionist's last line called for."""

    def __init__(self, agent_text: str) -> None:
        # Her last question still stands if all she added after it was a remark.
        question = next((s for s in reversed(_sentences(agent_text)[-3:]) if s.endswith("?")), "")
        self.any = bool(question)
        confirming = bool(_YES_NO_TAG.search(question))  # "Born June 2nd, 1995, is that right?" asks for a yes
        self.dob = bool(_ASKS_DOB.search(question)) and not confirming
        self.phone = bool(_ASKS_PHONE.search(question)) and not self.dob and not confirming
        self.name = bool(_ASKS_NAME.search(question)) and not confirming
        self.detail = self.dob or self.phone or self.name
        self.open = bool(_ASKS_OPEN.search(question))
        self.more = bool(_ASKS_MORE.search(question))
        choice = bool(re.search(r"\bor\b|\bwhich\b|\bprefer\b", question, re.I))
        yes_no = bool(_YES_NO_OPENING.search(question) or _YES_NO_TAG.search(question) or self.more)
        self.yes_no = yes_no and not self.detail and not choice and not (_ASKS_FOR_WORDS.search(question) and not _YES_NO_TAG.search(question))
        # A question with a particular answer: any plain statement back is probably that answer.
        self.specific = self.any and not self.open and not self.more


class TurnDetector:
    """Judges one caller's turns over a call.

    It remembers two things about the line's transcriber. Whether it punctuates: once it has
    been seen to end sentences, a transcript that stops without an ending is a sentence the
    transcriber itself does not think is finished. And which sentences it has already ended:
    it sometimes drops a full stop it had written a moment before, the words unchanged, and
    that does not reopen the sentence.
    """

    def __init__(self) -> None:
        self.punctuates = False
        self._endings: dict[str, str] = {}  # the words of a transcript -> the punctuation it once ended with

    def judge(self, said: str, asked: str = "") -> Verdict:
        text = (said or "").strip()
        tokens = words(text)
        if not tokens:
            return Verdict(INCOMPLETE, "nothing said yet")
        stripped = text.rstrip(_TRAILING_CLOSERS)
        end = stripped[-1] if stripped else ""
        ended = end in ".?!" and not stripped.endswith(("...", "\u2026"))
        if _SENTENCE_END.search(text):
            self.punctuates = True
        said_key = norm_key(text)
        if ended:
            self._endings[said_key] = end
            while len(self._endings) > 16:
                self._endings.pop(next(iter(self._endings)))
        elif said_key in self._endings and stripped[-1:].isalnum():
            ended, end = True, self._endings[said_key]  # same words, and it had closed them once already
        question = _Asked(asked)
        last = tokens[-1]
        sentence = words(_last_sentence(text)) or tokens

        # -- cut off or trailing off ------------------------------------------------
        if stripped.endswith(("-", "\u2013", "\u2014", "...", "\u2026")):
            return Verdict(INCOMPLETE, "cut off mid-word")
        if end in ",;:":
            return Verdict(INCOMPLETE, "paused mid-sentence")
        if all(t in _HESITATIONS for t in tokens):
            return Verdict(INCOMPLETE, "only a hesitation")
        if last in _TITLES and end == ".":
            return Verdict(INCOMPLETE, f"ends on '{last}.'")
        if asks_for_time(_last_sentence(text)) and ended:
            return Verdict(COMPLETE, "asked for a moment")
        if last == "so" and not (len(tokens) > 1 and tokens[-2] in _SO_AFTER):
            return Verdict(INCOMPLETE, "ends on 'so'")
        if last in _NEEDS_MORE:
            return Verdict(INCOMPLETE, f"ends on '{last}'")
        if last in _USUALLY_NEEDS_MORE and not self._may_end_on(last, sentence, end, question):
            return Verdict(INCOMPLETE, f"ends on '{last}'")

        # -- an answer that is still missing a piece ----------------------------------
        answer_words = [t for t in tokens if t not in _PADDING and t not in _HESITATIONS]
        only_ack = all(t in _ACKS for t in answer_words)  # includes a bare "Thank you."
        only_no = bool(answer_words) and all(t in _NO for t in answer_words)
        said_yes = only_ack and any(t in _YES for t in answer_words)
        closing = bool(_CLOSING.search(_last_sentence(text)))
        has_month, has_year = bool(_HAS_MONTH.search(text)), bool(_HAS_YEAR.search(text))
        if question.dob and has_month and not has_year:
            return Verdict(INCOMPLETE, "date of birth has no year yet")
        if question.phone:
            digits = _digits_said(text)
            if 0 < digits < 10 and digits != 7:
                return Verdict(INCOMPLETE, f"phone number has {digits} digits so far")
        if question.detail and only_ack:
            return Verdict(INCOMPLETE, "agreed to answer, has not answered yet")

        # -- finished, and something to act on ----------------------------------------
        if question.dob and has_month and has_year:
            return Verdict(COMPLETE, "gave a full date of birth")
        if question.phone and _digits_said(text) >= 10:
            return Verdict(COMPLETE, "gave a full phone number")
        if question.yes_no and not question.more and (said_yes or only_no):
            return Verdict(COMPLETE, "answered yes or no")
        if not ended:
            # A transcriber that punctuates has just told us the sentence is still open.
            if self.punctuates:
                return Verdict(INCOMPLETE, "sentence not finished")
            if closing:
                return Verdict(COMPLETE, "wrapping up")
            return Verdict(UNSURE, "no sentence ending heard")
        if end == "?":
            return Verdict(COMPLETE, "asked a question")
        if all(t in _GREETINGS for t in tokens):
            return Verdict(UNSURE, "only a greeting")
        if question.dob and not has_month and not only_no and not closing:
            return Verdict(UNSURE, "no date of birth in it yet")
        if _REQUEST.search(text):
            return Verdict(COMPLETE, "made a request")
        if question.more:
            # "Anything else?": only a no ends it. A yes, or a thank-you, usually has more behind it.
            if tokens[0] in _NO or (closing and not only_ack):
                return Verdict(COMPLETE, "nothing more to ask")
            return Verdict(UNSURE, "has not said what else yet")
        if question.yes_no and (tokens[0] in _YES or tokens[0] in _NO):
            return Verdict(COMPLETE, "answered yes or no")
        if question.specific and not only_ack:
            return Verdict(COMPLETE, "answered the question")
        if closing:
            return Verdict(COMPLETE, "wrapping up")
        if only_ack or only_no:
            return Verdict(UNSURE, "an acknowledgement, maybe more to come")
        return Verdict(UNSURE, "a statement, nothing asked for yet")

    @staticmethod
    def _may_end_on(last: str, sentence: list[str], end: str, question: _Asked) -> bool:
        """Sentences do end on "is", "to" or "with", but only in a few shapes."""
        if end == "?":
            return True  # "Who is it with?"
        if end not in ".!":
            return False
        before = sentence[:-1]
        if last == "to":
            return question.yes_no and len(sentence) <= 5  # "I'd love to."
        if any(t in _CLAUSE_OPENERS for t in before):
            return True  # "...find out when my appointment is."
        if before and before[-1] in _SUBJECTS:
            return True  # "Yes, I do.", "It is."
        # The transcriber closed a full sentence on it: "That's all I need.", "...before I come in."
        return len(sentence) >= 4


def judge(said: str, asked: str = "") -> Verdict:
    """One-off verdict with no memory of the call (see `TurnDetector`)."""
    return TurnDetector().judge(said, asked)
