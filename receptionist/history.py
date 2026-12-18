"""Conversation history for the cascade engine, in Claude Messages format.

Three kinds of entries go to the model:

* ``user``      - what the caller said (speech-recognition text)
* ``assistant`` - what the agent said and which tools it called
* ``system``    - notes from the phone system ("the line is silent", "the caller
                  interrupted you"). These use Claude's mid-conversation system
                  role so they carry operator authority and cannot be spoofed by
                  something the caller says out loud.

The API requires a system note to follow a user message, and tool results to sit
in the user message right after the assistant message that called the tools; this
class keeps those invariants so the engine can just say what happened.
"""

from __future__ import annotations

import copy

SILENCE_PLACEHOLDER = "(silence on the line)"
CONNECTED_PLACEHOLDER = "(The call just connected.)"
WAITING_PLACEHOLDER = "(The caller is waiting.)"


class History:
    def __init__(self) -> None:
        self.messages: list[dict] = []

    # -- building blocks -----------------------------------------------------
    def add_user_text(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        last = self.messages[-1] if self.messages else None
        if last is not None and last["role"] == "user":
            # e.g. the caller spoke right after tool results: keep one user turn,
            # with their words after the tool_result blocks.
            content = last["content"]
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            last["content"] = [*content, {"type": "text", "text": text}]
        else:
            self.messages.append({"role": "user", "content": text})

    def add_note(self, note: str) -> None:
        """A phone-system note. Must directly follow a user message."""
        if not self.messages or self.messages[-1]["role"] != "user":
            self.messages.append({"role": "user", "content": SILENCE_PLACEHOLDER})
        self.messages.append({"role": "system", "content": note})

    def extend(self, messages: list[dict]) -> None:
        for message in messages:
            if message.get("content"):
                self.messages.append(copy.deepcopy(message))

    # -- whole turns -----------------------------------------------------------
    def commit(self, *, user_text: str = "", note: str | None = None, produced: list[dict] | None = None) -> None:
        """Record one exchange: the caller's words, an optional note, and what the agent produced."""
        self.add_user_text(user_text)
        if note:
            self.add_note(note)
        self.extend(produced or [])

    def preview(self, *, user_text: str = "", note: str | None = None) -> list[dict]:
        """The messages for a request, without recording anything yet."""
        draft = History()
        draft.messages = copy.deepcopy(self.messages)
        draft.add_user_text(user_text)
        if note:
            draft.add_note(note)
        return draft.messages


def demote_system_notes(messages: list[dict]) -> list[dict]:
    """Fallback for models without mid-conversation system messages.

    Folds each note into the preceding user turn inside a tag the prompt explains.
    """
    out: list[dict] = []
    for message in messages:
        if message["role"] != "system":
            out.append(copy.deepcopy(message))
            continue
        tagged = {"type": "text", "text": f"<phone_system>{message['content']}</phone_system>"}
        if out and out[-1]["role"] == "user":
            content = out[-1]["content"]
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            out[-1]["content"] = [*content, tagged]
        else:
            out.append({"role": "user", "content": [tagged]})
    return out


def truncate_to_heard(produced: list[dict], heard_by_round: dict[int, str]) -> list[dict]:
    """Rewrite what the agent produced so it only contains what the caller heard.

    `produced` alternates assistant messages and tool-result messages; assistant
    message number N corresponds to "round" N of the reply. Text is cut back to the
    heard portion. Tool calls are kept only when their results are present, because
    those tools really ran and the model must remember what they did.
    """
    out: list[dict] = []
    round_index = -1
    for position, message in enumerate(produced):
        if message["role"] != "assistant":
            if out and out[-1]["role"] == "assistant" and any(b.get("type") == "tool_use" for b in out[-1]["content"]):
                out.append(copy.deepcopy(message))
            continue
        round_index += 1
        has_results = position + 1 < len(produced) and produced[position + 1]["role"] == "user"
        blocks: list[dict] = []
        heard = heard_by_round.get(round_index, "").strip()
        if heard:
            blocks.append({"type": "text", "text": heard})
        if has_results:
            blocks.extend(copy.deepcopy(b) for b in message["content"] if b.get("type") == "tool_use")
        if blocks:
            out.append({"role": "assistant", "content": blocks})
    # Text from a round that was cut off before its message completed.
    for extra_round in sorted(r for r in heard_by_round if r > round_index):
        heard = heard_by_round[extra_round].strip()
        if heard:
            out.append({"role": "assistant", "content": [{"type": "text", "text": heard}]})
    return out
