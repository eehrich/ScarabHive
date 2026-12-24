"""An answer of the Responses API, streamed or whole, as every client returns it."""
from __future__ import annotations

import contextlib
import json
import logging
from typing import Any, AsyncIterator, Optional

import httpx

from agent_system.utils.fields import field_of
from agent_system.utils.reasoning_artifacts import RESPONSES_ITEMS_FORMAT
from plugins.llm_common.answers import AnswerFailed, error_answer, passing_failure
from plugins.llm_common.refusal import refusal_reason
from plugins.llm_common.streams import read_events

from .openrouter_routing import openrouter_routing_info

__all__ = ["RESPONSES_ITEMS_TYPE", "ResponsesAnswer"]

logger = logging.getLogger(__name__)

#: The type of the block that holds an answer's output items; its format is RESPONSES_ITEMS_FORMAT.
RESPONSES_ITEMS_TYPE = "reasoning.responses_items"

#: Why an answer is incomplete, in the words of Chat Completions. A reason not listed is passed on as it is.
_FINISH_REASONS = {"max_output_tokens": "length", "content_filter": "content_filter"}

#: The events that end a run. Each carries the object a request without a stream gets as its body.
_ENDS = ("response.completed", "response.incomplete", "response.failed")
_THINKS = ("response.reasoning_text.delta", "response.reasoning_summary_text.delta")

#: How much of a body that is no answer an error quotes.
_QUOTED = 300


class ResponsesAnswer:
    """What one answer holds. *model* is the entry's: the items it brings can only be replayed to that one."""

    def __init__(self, provider: str, model: str) -> None:
        #: The text of the deltas: all there is of an answer whose stream ends too early.
        self.text = ""
        #: The answer as the provider sent it.
        self.body: Optional[dict[str, Any]] = None
        self.usage: Optional[dict[str, Any]] = None
        self.finish_reason: Optional[str] = None
        self._names = {"provider": provider, "model": model}
        self._assistant: dict[str, Any] = {}
        self._refusal: Optional[str] = None
        self._begun = False
        self._no_json = ""

    async def read(self, response: httpx.Response, cancellation_token: Any = None, read_timeout: Optional[float] = None,
                   silence_limit: Optional[float] = None) -> AsyncIterator[dict[str, Any]]:
        """Take in the body of *response*, events or one JSON object, and yield the deltas for the caller.

        Raises ``AnswerFailed`` for a body that holds no answer. Behind a complete one nothing more is read.
        """
        async with contextlib.aclosing(
                read_events(response, cancellation_token, read_timeout, silence_limit)) as events:
            async for event in events:
                if event == "[DONE]":
                    break
                if delta := self.feed(event):
                    yield delta
                if self.body is not None:  # not every server closes the connection behind the last event
                    break
        self.require_answer()

    def feed(self, event: str) -> Optional[dict[str, Any]]:
        """Take in one event, or a whole body; returns the delta it brings the caller."""
        try:
            data = json.loads(event)
        except ValueError:
            data = None
        kind = data.get("type") if isinstance(data, dict) else None
        if kind is None and not (isinstance(data, dict) and data.keys() & {"output", "status", "error"}):
            self._no_json = self._no_json or event[:_QUOTED]
            return None
        self._begun = True
        delta = data.get("delta") or ""
        if kind is None:
            self.take(data)
        elif kind in _ENDS:
            self.take(data.get("response") or {})
        elif kind == "error":
            self.take({"error": data.get("error") or {"code": data.get("code"), "message": data.get("message")}})
        elif kind == "response.output_text.delta":
            self.text += delta
            return {"type": "content_delta", "delta": delta, "accumulated": self.text}
        elif kind in _THINKS:
            return {"type": "thinking_delta", "delta": delta}
        elif kind == "response.function_call_arguments.delta":
            return {"type": "tool_call_delta", "index": data.get("output_index", 0),
                    "delta": {"function": {"arguments": delta}}}
        return None

    def take(self, body: dict[str, Any]) -> None:
        """Take in the whole answer."""
        self._begun = True
        self.body = body
        try:
            self.usage = _chat_usage(body.get("usage"))
            self._take_items([item for item in body.get("output") or [] if isinstance(item, dict)])
        except (AttributeError, TypeError) as error:  # a text where the format has an object
            raise AnswerFailed(f"unreadable answer: {str(body)[:_QUOTED]}", **self._names) from error

    def _take_items(self, items: list[dict[str, Any]]) -> None:
        body = self.body or {}
        parts = [part for item in items if item.get("type") == "message"
                 for part in item.get("content") or [] if isinstance(part, dict)]
        text = "".join(part.get("text") or "" for part in parts if part.get("type") == "output_text")
        refusal = "".join(part.get("refusal") or "" for part in parts if part.get("type") == "refusal")
        calls = [{"id": item.get("call_id") or item.get("id"), "type": "function",
                  "function": {"name": item.get("name") or "", "arguments": item.get("arguments") or "{}"}}
                 for item in items if item.get("type") == "function_call"]
        self._assistant = {"role": "assistant", "content": text, **({"tool_calls": calls} if calls else {})}
        if items:
            # Whole and unchanged: the next request replays them (responses_input). Also the one place of the turn's
            # thinking (reasoning_artifacts.thinking_text).
            answered_by, newest = body.get("model"), _newest_model_passed_over(body)
            self._assistant["reasoning_details"] = [{
                "type": RESPONSES_ITEMS_TYPE, "format": RESPONSES_ITEMS_FORMAT, "index": 0,
                "model": self._names["model"],
                # for a run on an alias, which stays on the model that answered or goes back to the newest
                **({"served_model": answered_by} if isinstance(answered_by, str) else {}),
                **({"run_model": newest} if newest else {}),
                "items": items}]
        if served_by := (self.routing or {}).get("selected"):
            self._assistant["served_by"] = served_by  # the run's next request goes back to it
        if body.get("status") == "incomplete":
            # The status decides: the details may be empty. A cut answer without a reason counts as cut by its length.
            reason = field_of(body.get("incomplete_details"), "reason")
            self.finish_reason = _FINISH_REASONS.get(reason, reason or "length")
        elif refusal and not text and not calls:
            self.finish_reason = "content_filter"  # OpenAI completes a refusal like any answer
        self._refusal = refusal_reason(refusal) if self.finish_reason == "content_filter" else None

    @property
    def routing(self) -> Optional[dict[str, Any]]:
        return openrouter_routing_info(self.body or {})

    @property
    def failure(self) -> Any:
        """The error in the place of the answer."""
        body = self.body or {}
        if body.get("status") == "failed" and not body.get("error"):
            return {"code": "server_error", "message": "the response failed"}
        return body.get("error")

    @property
    def cut_off(self) -> bool:
        """Whether the stream ended before the event that carries the answer."""
        return self.body is None

    def require_answer(self) -> None:
        """Raise when another attempt may bring what is missing here."""
        if not self._begun:
            raise AnswerFailed(f"unreadable answer: {self._no_json}" if self._no_json else "answered 200 without a body",
                               **self._names)
        if failure := self.failure:
            if passes := passing_failure(failure, **self._names):
                raise passes
        elif not self.cut_off and not self.body.get("output") and self.finish_reason is None:
            raise AnswerFailed("answered 200 without output", **self._names)

    def result(self, retried: bool = False) -> dict[str, Any]:
        """The answer as a client returns it; *retried* tells the agent loop that asking once more was tried."""
        usage = {"usage": self.usage} if self.usage else {}
        if failure := self.failure:
            return {"assistant": error_answer(failure, retried), **usage}
        if self.cut_off:
            # What came is handed on, and the agent loop asks for the rest: an error would change the run's model.
            return {"assistant": {"role": "assistant", "content": self.text}, "finish_reason": "incomplete_stream"}
        return {"assistant": self._assistant, **usage,
                **({"finish_reason": self.finish_reason} if self.finish_reason else {}),
                **({"refusal": self._refusal} if self._refusal else {})}


def _chat_usage(usage: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """The usage under the names of Chat Completions, which cost and token readers know. What has no counterpart there
    (``cost``, ``is_byok``) keeps its name."""
    if not usage:
        return None
    rest = dict(usage)
    asked, answered = rest.pop("input_tokens", None) or 0, rest.pop("output_tokens", None) or 0
    details = {"prompt_tokens_details": rest.pop("input_tokens_details", None),
               "completion_tokens_details": rest.pop("output_tokens_details", None)}
    return {**rest, "prompt_tokens": asked, "completion_tokens": answered,
            "total_tokens": rest.get("total_tokens") or asked + answered,
            **{name: dict(counts) for name, counts in details.items() if counts}}


def _newest_model_passed_over(body: dict[str, Any]) -> Optional[str]:
    """The model the alias stands for, when an older one answered because that one was rate-limited.

    Only a rate limit counts, which passes in seconds. After a 5xx each turn that went back to the newest model would
    wait for the failure again.
    """
    meta = body.get("openrouter_metadata")
    if not isinstance(meta, dict):
        return None
    steps = [step.get("data") for step in meta.get("pipeline") or () if isinstance(step, dict)]
    resolved = next((step["resolved_to"] for step in reversed(steps)
                     if isinstance(step, dict) and isinstance(step.get("resolved_to"), str)), None)
    answered = next((endpoint["model"] for endpoint in field_of(meta.get("endpoints"), "available") or ()
                     if isinstance(endpoint, dict) and endpoint.get("selected")
                     and isinstance(endpoint.get("model"), str)), None)
    limited = any(isinstance(attempt, dict) and attempt.get("model") == resolved and attempt.get("status") == 429
                  for attempt in meta.get("attempts") or ())
    return resolved if resolved and answered and answered != resolved and limited else None
