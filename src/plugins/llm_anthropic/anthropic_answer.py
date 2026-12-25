"""An answer of the Messages API, read the same way from a stream and as the whole Message a batch brings."""
from __future__ import annotations

import json
from typing import Any, Optional

from agent_system.utils.id import short_id
from plugins.llm_common.answers import AnswerFailed
from plugins.llm_common.refusal import refusal_reason

from . import thinking_layout

#: Anthropic's stop_reason in the words the agent loop reads. One it has no word for passes as it is.
_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "refusal": "content_filter",
}

#: The status each error type has outside a stream; an ``error`` event comes under the 200 of the stream.
_STATUS = {"invalid_request_error": 400, "authentication_error": 401, "billing_error": 402, "permission_error": 403,
           "not_found_error": 404, "request_too_large": 413, "rate_limit_error": 429, "api_error": 500,
           "timeout_error": 504, "overloaded_error": 529}

#: How much of what is no answer its error quotes.
_QUOTED = 2000


class AnthropicAnswer:
    """Fed with the events of a stream (:meth:`feed`) or a whole Message (:meth:`take`)."""

    def __init__(self, provider: str, model: str) -> None:
        self._names = {"provider": provider, "model": model}
        self.text = ""
        self.usage: Optional[dict[str, Any]] = None
        self.finish_reason: Optional[str] = None
        #: The end was announced: nothing comes behind it.
        self.over = False
        self._counts: dict[str, Any] = {}
        self._refusal: Optional[str] = None
        self._begun = False
        #: The content blocks by index. The input of a call is the JSON as the model wrote it, broken JSON as well:
        #: the agent loop refuses that one, and the model sends the call again.
        self._blocks: dict[int, dict[str, Any]] = {}
        self._inputs: dict[int, str] = {}

    def feed(self, event: str) -> list[dict[str, Any]]:
        """Take in one event; returns the deltas it brings the caller."""
        try:
            data = json.loads(event)
            return self._feed(data)
        except (ValueError, AttributeError, TypeError, KeyError) as error:
            raise AnswerFailed(f"unreadable answer: {event[:_QUOTED]}", **self._names) from error

    def _feed(self, data: dict[str, Any]) -> list[dict[str, Any]]:
        kind = data.get("type")
        if kind == "error" or (kind is None and data.get("error")):  # a gateway's has no type
            raise self._failed(data.get("error"))
        if kind == "message":  # from a server that does not stream
            self.take(data)
        elif kind == "message_start":
            self._begun = True
            self._count(data["message"].get("usage"))
        elif kind == "content_block_start":
            return self._start(data["index"], data["content_block"])
        elif kind == "content_block_delta":
            return self._delta(data["index"], data["delta"])
        elif kind == "content_block_stop":
            return self._call_complete(data["index"])
        elif kind == "message_delta":
            self._count(data.get("usage"))
            self._end(data["delta"])
        elif kind == "message_stop":
            self.over = True
        return []

    def take(self, message: dict[str, Any]) -> None:
        """Take in a whole Message."""
        self._begun = self.over = True
        self._blocks = {index: _named(block) for index, block in enumerate(message.get("content") or [])}
        self.text = "".join(block.get("text") or "" for block in self._blocks.values() if block.get("type") == "text")
        self._count(message.get("usage"))
        self._end(message)

    def _start(self, index: int, block: dict[str, Any]) -> list[dict[str, Any]]:
        """A block begins; Anthropic's are empty, another server's may hold their first words."""
        self._blocks[index] = _named(block)
        deltas = []
        for name in ("text", "thinking"):
            if block.get("type") == name and block.get(name):
                self._blocks[index][name] = ""
                deltas += self._delta(index, {"type": f"{name}_delta", name: block[name]})
        return deltas

    def _delta(self, index: int, delta: dict[str, Any]) -> list[dict[str, Any]]:
        block, kind = self._blocks[index], delta.get("type")
        if kind == "text_delta":
            block["text"] = (block.get("text") or "") + delta["text"]
            self.text += delta["text"]
            return [{"type": "content_delta", "delta": delta["text"], "accumulated": self.text}]
        if kind == "thinking_delta":
            block["thinking"] = (block.get("thinking") or "") + delta["thinking"]
            return [{"type": "thinking_delta", "delta": delta["thinking"]}]
        if kind == "signature_delta":
            block["signature"] = (block.get("signature") or "") + delta["signature"]
        elif kind == "input_json_delta":
            self._inputs[index] = self._inputs.get(index, "") + delta["partial_json"]
        return []

    def _call_complete(self, index: int) -> list[dict[str, Any]]:
        if self._blocks[index].get("type") != "tool_use":
            return []
        call = self._call(index)
        place = sum(block.get("type") == "tool_use" for block in self._blocks.values()) - 1
        return [{"type": "tool_call_delta", "index": place, "delta": {"function": {"name": call["function"]["name"]}},
                 "accumulated": call}]

    def _call(self, index: int) -> dict[str, Any]:
        block = self._blocks[index]
        arguments = self._inputs.get(index) or json.dumps(block.get("input") or {})
        return {"id": block["id"], "type": "function",
                "function": {"name": block.get("name") or "", "arguments": arguments}}

    def _count(self, usage: Optional[dict[str, Any]]) -> None:
        """The counts of a later event replace the earlier ones; one it leaves out stays."""
        self._counts.update((name, count) for name, count in (usage or {}).items() if count is not None)
        if self._counts:
            self.usage = usage_to_openai(self._counts)

    def _end(self, end: dict[str, Any]) -> None:
        if not (stop := end.get("stop_reason")):
            return
        self.finish_reason = _FINISH_REASONS.get(stop, stop)
        if stop == "refusal":
            details = end.get("stop_details") or {}
            self._refusal = refusal_reason(details.get("category"), details.get("explanation"))

    def _failed(self, error: Any) -> Exception:
        kind = error.get("type") if isinstance(error, dict) else None
        failure = AnswerFailed(json.dumps(error)[:_QUOTED], **self._names, status_code=_STATUS.get(kind, 500))
        failure.upstream = True
        return failure

    def require_answer(self) -> None:
        if not self._begun:
            raise AnswerFailed("answered 200 without a message", **self._names)

    def result(self, retried: bool = False) -> dict[str, Any]:
        """The answer as the clients return it."""
        blocks = [self._blocks[index] for index in sorted(self._blocks)]
        calls = [self._call(index) for index in sorted(self._blocks) if self._blocks[index].get("type") == "tool_use"]
        finish_reason = self.finish_reason or "incomplete_stream"
        if calls and finish_reason not in ("tool_calls", "stop") and blocks[-1].get("type") == "tool_use" and (
                not self._inputs.get(max(self._blocks)) and not blocks[-1].get("input")):
            calls[-1]["function"]["arguments"] = ""  # cut before its input came: with {} it would run without it
        assistant: dict[str, Any] = {"role": "assistant", "content": self.text}
        if calls:
            assistant["tool_calls"] = calls
        if thinking := thinking_layout.capture(blocks):
            assistant.update(thinking_blocks=thinking, thinking_model=self._names["model"])
        return {"assistant": assistant, "finish_reason": finish_reason,
                **({"usage": self.usage} if self.usage else {}), **({"refusal": self._refusal} if self._refusal else {})}


def _named(block: dict[str, Any]) -> dict[str, Any]:
    """A copy of *block*; a call without an id gets one, which its result will name."""
    return {**block, "id": f"call_{short_id()}"} if block.get("type") == "tool_use" and not block.get("id") else dict(block)


def usage_to_openai(usage: dict[str, Any]) -> dict[str, Any]:
    """Anthropic's counts in OpenAI's terms, which every reader of a usage expects.

    ``input_tokens`` leaves out what was read from the cache or written to it; ``prompt_tokens`` is the whole input,
    with both as parts of it. Any count may be null.
    """
    read, write = usage.get("cache_read_input_tokens") or 0, usage.get("cache_creation_input_tokens") or 0
    prompt, output = (usage.get("input_tokens") or 0) + read + write, usage.get("output_tokens") or 0
    result: dict[str, Any] = {"prompt_tokens": prompt, "completion_tokens": output, "total_tokens": prompt + output}
    if read or write:
        # The part written for an hour is billed at twice the input price instead of 1.25 times.
        long_write = (usage.get("cache_creation") or {}).get("ephemeral_1h_input_tokens")
        result["prompt_tokens_details"] = {"cached_tokens": read, "cache_creation_tokens": write,
                                           **({"cache_creation_1h_tokens": long_write} if long_write else {})}
    return result
