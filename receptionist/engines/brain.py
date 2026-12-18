"""Claude as the reasoning model.

Used two ways:

* by the cascade engine, streaming text token-by-token so speech can start on the
  first sentence (`ClaudeBrain.stream`);
* as the delegate behind GPT-Live in the hybrid engine, where only the finished
  answer matters (`run_tool_loop`).

Latency choices, all for time-to-first-spoken-word:

* **Haiku-class model with thinking off.** A voice turn is judged on how soon the
  first sentence arrives; any thinking happens before it.
* **Prompt caching** on the stable system prompt and tools, pre-warmed at call
  start so the caller's first turn is already a cache hit.
* **Eager tool-input streaming**, so a tool call is known as soon as it is written
  (the registry validates inputs, since the API no longer does).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, Protocol

import anthropic

from ..config import Settings
from ..history import demote_system_notes
from ..lookups import direct_reply
from ..tools import CallContext, ToolOutcome, ToolRegistry


@dataclass
class TextDelta:
    text: str


@dataclass
class ToolStart:
    """The model has begun writing a call to this tool; its arguments are still streaming.

    Whatever it was going to say before the call is complete at this point, which is a
    few hundred milliseconds before the call itself is.
    """

    name: str


@dataclass
class TurnDone:
    blocks: list[dict]  # assistant content as plain dicts: text and tool_use
    stop_reason: str
    usage: dict = field(default_factory=dict)
    ttft_ms: float | None = None  # request sent -> first text
    total_ms: float = 0.0

    @property
    def tool_uses(self) -> list[dict]:
        return [b for b in self.blocks if b.get("type") == "tool_use"]

    @property
    def text(self) -> str:
        return "".join(b.get("text", "") for b in self.blocks if b.get("type") == "text")


class BrainError(Exception):
    """The model call failed in a way the caller should hear an apology for."""


class Brain(Protocol):
    def stream(self, *, system: list[dict], messages: list[dict], tools: list[dict]) -> AsyncIterator[TextDelta | ToolStart | TurnDone]: ...

    async def prewarm(self, *, system: list[dict], tools: list[dict]) -> None: ...


class ClaudeBrain:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: anthropic.AsyncAnthropic | None = None
        # Flipped off automatically if the configured model rejects role "system".
        self.system_notes_supported = True

    @property
    def client(self) -> anthropic.AsyncAnthropic:
        if self._client is None:
            # Zero-argument client: picks up ANTHROPIC_API_KEY or an `ant auth login` profile.
            self._client = anthropic.AsyncAnthropic(max_retries=1, timeout=30.0)
        return self._client

    def _request(self, system: list[dict], messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        if not self.system_notes_supported:
            messages = demote_system_notes(messages)
        request: dict[str, Any] = {
            "model": self.settings.claude_model,
            "max_tokens": self.settings.claude_max_tokens,
            "system": system,
            "messages": messages,
            # No thinking: nothing may delay the first spoken sentence.
            "thinking": {"type": "disabled"},
            "output_config": {"effort": self.settings.claude_effort},
        }
        if tools:
            request["tools"] = tools
        return request

    async def stream(self, *, system: list[dict], messages: list[dict], tools: list[dict]) -> AsyncIterator[TextDelta | ToolStart | TurnDone]:
        """Yield text as it is written and tool calls as they begin, then one `TurnDone` with the complete turn."""
        attempt = 0
        while True:
            attempt += 1
            started = time.perf_counter()
            first_text: float | None = None
            try:
                async with self.client.messages.stream(**self._request(system, messages, tools)) as stream:
                    async for event in stream:
                        if event.type == "text" and event.text:
                            if first_text is None:
                                first_text = time.perf_counter()
                            yield TextDelta(event.text)
                        elif event.type == "content_block_start" and getattr(event.content_block, "type", "") == "tool_use":
                            yield ToolStart(str(getattr(event.content_block, "name", "") or ""))
                    final = await stream.get_final_message()
                break
            except ValueError as err:
                # Tool-input JSON the SDK could not parse (possible with eager input
                # streaming). Nothing ran; re-issue the turn once if nothing was spoken.
                if attempt > 1 or first_text is not None:
                    raise BrainError(f"The model produced an unreadable tool call: {err}") from err
            except anthropic.BadRequestError as err:
                message = str(getattr(err, "message", err)).lower()
                if self.system_notes_supported and "system" in message and "role" in message and attempt == 1:
                    self.system_notes_supported = False  # older model: fold notes into user turns
                    continue
                raise BrainError(f"Claude rejected the request: {getattr(err, 'message', err)}") from err
            except anthropic.AuthenticationError as err:
                raise BrainError("Anthropic credentials were rejected. Check ANTHROPIC_API_KEY.") from err
            except anthropic.PermissionDeniedError as err:
                raise BrainError(f"Anthropic denied access to {self.settings.claude_model}.") from err
            except anthropic.NotFoundError as err:
                raise BrainError(f"Unknown Claude model {self.settings.claude_model!r}. Check BRAIN_MODEL.") from err
            except anthropic.RateLimitError as err:
                raise BrainError("Anthropic rate limit reached.") from err
            except anthropic.APIStatusError as err:
                raise BrainError(f"Anthropic API error ({err.status_code}).") from err
            except anthropic.APIConnectionError as err:
                raise BrainError("Could not reach the Anthropic API.") from err

        blocks: list[dict] = []
        for block in final.content:
            if block.type == "text":
                if block.text:
                    blocks.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                blocks.append({"type": "tool_use", "id": block.id, "name": block.name, "input": block.input})
        usage = final.usage
        yield TurnDone(
            blocks=blocks,
            stop_reason=final.stop_reason or "end_turn",
            usage={
                "input_tokens": getattr(usage, "input_tokens", 0) or 0,
                "output_tokens": getattr(usage, "output_tokens", 0) or 0,
                "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
                "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
            },
            ttft_ms=None if first_text is None else round((first_text - started) * 1000, 1),
            total_ms=round((time.perf_counter() - started) * 1000, 1),
        )

    async def prewarm(self, *, system: list[dict], tools: list[dict]) -> None:
        """Write the prompt cache before the caller's first turn (max_tokens=0, no output billed)."""
        try:
            request = self._request(system, [{"role": "user", "content": "(warm-up)"}], tools)
            request["max_tokens"] = 0
            await self.client.messages.create(**request)
        except Exception:
            pass  # purely an optimization; the first real request will report any real problem


ToolCallback = Callable[[ToolOutcome], Awaitable[None]]


async def run_tool_loop(
    brain: Brain,
    *,
    system: list[dict],
    messages: list[dict],
    tools: list[dict],
    registry: ToolRegistry,
    ctx: CallContext,
    on_tool: ToolCallback | None = None,
    max_rounds: int = 6,
    direct_offers: bool = False,
) -> tuple[str, list[dict]]:
    """Run a complete tool-using turn. Returns (final text, messages produced).

    With `direct_offers`, a search for openings the model flagged `offer_directly` is
    answered from the result itself, as the cascade engine does, with no further pass.
    """
    produced: list[dict] = []
    text = ""
    for _ in range(max_rounds):
        done: TurnDone | None = None
        async for event in brain.stream(system=system, messages=messages + produced, tools=tools):
            if isinstance(event, TurnDone):
                done = event
        if done is None:
            break
        tool_uses = [] if done.stop_reason in {"refusal", "max_tokens"} else done.tool_uses
        blocks = done.blocks if tool_uses else [b for b in done.blocks if b.get("type") == "text"]
        if blocks:
            produced.append({"role": "assistant", "content": blocks})
        text = done.text.strip() or text
        if not tool_uses:
            break
        results = []
        outcomes = await registry.call_batch([(use["name"], use.get("input")) for use in tool_uses], ctx, on_tool)
        for use, outcome in zip(tool_uses, outcomes):
            result = {"type": "tool_result", "tool_use_id": use["id"], "content": outcome.to_json()}
            if not outcome.ok:
                result["is_error"] = True
            results.append(result)
        produced.append({"role": "user", "content": results})
        if ctx.end_call_requested and all(use["name"] == "end_call" for use in tool_uses):
            break
        given = tool_uses[0].get("input") if len(tool_uses) == 1 else None
        if direct_offers and isinstance(given, dict) and given.get("offer_directly") is True and outcomes[0].ok:
            offer = direct_reply(outcomes[0].name, outcomes[0].data)
            if offer:
                text = f"{text} {offer}".strip()
                produced.append({"role": "assistant", "content": [{"type": "text", "text": offer}]})
                break
    return text, produced
