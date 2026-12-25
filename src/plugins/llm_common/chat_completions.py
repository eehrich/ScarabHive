"""A Chat Completions answer, streamed or whole, as every client of that format returns it."""
from __future__ import annotations

import contextlib
import json
from typing import Any, AsyncIterator, Optional

import httpx

from agent_system.utils.id import short_id
from agent_system.utils.reasoning_artifacts import thinking_text_from_details

from .answers import AnswerFailed, error_answer, passing_failure
from .network_errors import NETWORK_ERRORS
from .refusal import refusal_reason
from .streams import read_events

__all__ = ["ChatCompletionsAnswer"]

#: How much of a body that is no answer an error quotes.
_QUOTED = 300


def _text_of(content: Any) -> str:
    """The text of a message's *content*, which may come in parts."""
    if not isinstance(content, list):
        return content or ""
    return "".join(part.get("text") or "" for part in content if isinstance(part, dict))


class ChatCompletionsAnswer:
    """What one answer holds, whatever part of the format its server leaves out or gets wrong."""

    def __init__(self, provider: str = "", model: str = "") -> None:
        self.text = ""
        self.thinking = ""
        self.usage: Optional[dict[str, Any]] = None
        self.finish_reason: Optional[str] = None
        #: The upstream's own word for the end, where a gateway translates it.
        self.native_finish_reason: Optional[str] = None
        #: What a gateway put in the place of the answer or its rest: an object with ``code`` and ``message``, or a text.
        self.error: Any = None
        #: Every chunk's fields beside the choices, the last one's word first (OpenRouter names its backend there).
        self.envelope: dict[str, Any] = {}
        #: The answer as it was sent, when it came whole.
        self.body: Optional[dict[str, Any]] = None
        self._names = {"provider": provider, "model": model}
        self._choice_error: Any = None
        self._begun = False
        self._streamed = False
        self._over = False  # the last event came
        self._done = False  # and it was [DONE]
        self._refusal = ""
        self._calls: list[dict[str, Any]] = []
        self._places: dict[Any, int] = {}  # the wire's index -> the place in _calls
        self._ids: dict[int, str] = {}  # the ids the server gave
        self._details: list[dict[str, Any]] = []
        self._no_json = ""

    async def read(self, response: httpx.Response, cancellation_token: Any = None,
                   read_timeout: Optional[float] = None,
                   silence_limit: Optional[float] = None) -> AsyncIterator[dict[str, Any]]:
        """Take in the body of *response*, events or one JSON object, and yield the deltas for the caller.

        Raises ``AnswerFailed`` for a body that holds no answer. One that is complete stays an answer when the
        connection drops or falls silent behind it, and an error the one it is.
        """
        try:
            async with contextlib.aclosing(
                    read_events(response, cancellation_token, read_timeout, silence_limit)) as events:
                async for event in events:
                    if event == "[DONE]":
                        self._done = True
                        break
                    for delta in self.feed(event):
                        yield delta
                    if self._over:  # not every server closes the connection behind an error
                        break
        except NETWORK_ERRORS:
            if not (self.finish_reason or self._choice_error):
                raise
        self.require_answer()

    def feed(self, event: str) -> list[dict[str, Any]]:
        """Take in one event, or a whole body; returns the deltas it brings the caller."""
        try:
            data = json.loads(event)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            self._no_json = self._no_json or event[:_QUOTED]
            return []
        try:
            return self.take(data)
        except (AttributeError, TypeError) as error:  # a text where the format has an object
            raise AnswerFailed(f"unreadable answer: {event[:_QUOTED]}", **self._names) from error

    def take(self, data: dict[str, Any]) -> list[dict[str, Any]]:
        """:meth:`feed`, for one that is decoded already."""
        self.envelope.update((key, value) for key, value in data.items()
                             if value is not None and key not in ("choices", "error"))
        self.usage = data.get("usage") or self.usage
        # Behind a complete answer an error takes nothing from it.
        complete = self.finish_reason not in (None, "error") and bool(self.text or self._calls)
        if error := data.get("error"):
            self._over = True
            self.error = None if complete else error
            if not self._begun:
                self.body = data
        choice = next((choice for choice in data.get("choices") or () if isinstance(choice, dict)), None)
        if choice is None:
            return []
        self._begun = True
        if not complete:
            self._choice_error = self._choice_error or choice.get("error")
        self.finish_reason = choice.get("finish_reason") or self.finish_reason
        self.native_finish_reason = choice.get("native_finish_reason") or self.native_finish_reason
        # A server may send the message so far beside each delta.
        whole = choice.get("delta") is None and choice.get("message") is not None
        self._streamed = self._streamed or not whole
        if whole:
            self.body = data
        return self._feed_message(choice["message"] if whole else choice.get("delta") or {}, whole)

    def _feed_message(self, message: dict[str, Any], whole: bool) -> list[dict[str, Any]]:
        deltas = []
        thinking = message.get("reasoning_content") or message.get("reasoning")  # two names for one text
        if thinking and isinstance(thinking, str):
            self.thinking += thinking
            deltas.append({"type": "thinking_delta", "delta": thinking})
        for block in message.get("reasoning_details") or ():
            if isinstance(block, dict):
                self._feed_detail(block, whole)
        if text := _text_of(message.get("content")):
            self.text += text
            deltas.append({"type": "content_delta", "delta": text, "accumulated": self.text})
        if isinstance(message.get("refusal"), str):
            self._refusal += message["refusal"]
        for part in message.get("tool_calls") or ():
            if isinstance(part, dict):
                place = self._feed_call(part, whole)
                deltas.append({"type": "tool_call_delta", "index": place, "delta": part,
                               "accumulated": self._calls[place]})
        return deltas

    def _feed_call(self, part: dict[str, Any], whole: bool) -> int:
        """Take in one call or a piece of one; returns its place among the calls."""
        function = part.get("function") or {}
        name = function.get("name") or ""
        raw_arguments = function.get("arguments")
        arguments = "" if raw_arguments is None else raw_arguments
        given = "" if part.get("id") is None else str(part["id"])
        index = part.get("index")
        place = self._places.get(index) if index is not None else len(self._calls) - 1 if self._calls else None
        if place is not None:
            # Some servers number every call 0 or none at all: an id and a name of its own is a call of its own.
            other_id = given and self._ids.get(place) not in (None, given)
            if whole or (other_id and name and self._calls[place]["function"]["name"]):
                place = None
        if place is None:
            place = len(self._calls)
            self._calls.append({"id": f"call_{short_id()}", "type": "function", "function": {"name": "", "arguments": ""}})
        if index is not None:
            self._places[index] = place
        call = self._calls[place]
        if given and place not in self._ids:
            call["id"] = self._ids[place] = given
        if name != call["function"]["name"]:  # a piece of the name, not the name again
            call["function"]["name"] += name
        call["function"]["arguments"] += arguments if isinstance(arguments, str) else json.dumps(arguments)
        if part.get("extra_content") is not None:  # Gemini's thought signature
            call["extra_content"] = part["extra_content"]
        return place

    def _feed_detail(self, block: dict[str, Any], whole: bool) -> None:
        """Take in one ``reasoning_details`` block or a piece of one.

        A piece belongs to the last block of its index and type; one without an index continues the last block of
        its type that has no signature yet: a signature ends a block.
        """
        def same(kept: dict[str, Any]) -> bool:
            if kept.get("type") != block.get("type") or kept.get("index") != block.get("index"):
                return False
            return "index" in block or (kept is self._details[-1] and not kept.get("signature"))

        kept = None if whole else next((kept for kept in reversed(self._details) if same(kept)), None)
        if kept is None:
            self._details.append(dict(block))
            return
        for key, value in block.items():
            if key in ("data", "text", "summary") and kept.get(key) and isinstance(value, str):
                kept[key] += value
            elif value is not None or key not in kept:
                kept[key] = value

    @property
    def _usable_calls(self) -> bool:
        """Whether there are calls and each came whole, although the choice ended with an error."""
        def whole(call: dict[str, Any]) -> bool:
            with contextlib.suppress(ValueError):  # also for no arguments at all: they may have been still to come
                return bool(call["function"]["name"]) and isinstance(json.loads(call["function"]["arguments"]), dict)
            return False
        return bool(self._calls) and all(map(whole, self._calls))

    @property
    def failure(self) -> Any:
        """The upstream's error when it failed, not merely ended."""
        if self.error or not (self._choice_error or self.finish_reason == "error"):
            return self.error
        if self._usable_calls:  # Gemini marks a malformed call beside good ones so
            return None
        return self._choice_error or {"code": self.native_finish_reason, "message": "the upstream ended with an error"}

    def require_answer(self) -> None:
        """Raise when another attempt may bring what is missing here."""
        if failure := self.failure:
            if passes := passing_failure(failure, **self._names):
                raise passes
        elif not self._begun and self._no_json:
            raise AnswerFailed(f"unreadable answer: {self._no_json}", **self._names)
        elif not self._begun:
            raise AnswerFailed("answered 200 without choices", **self._names)

    def result(self, retried: bool = False) -> dict[str, Any]:
        """The answer as a client returns it; *retried* tells the agent loop that asking once more was tried."""
        usage = {"usage": self.usage} if self.usage else {}
        if failure := self.failure:
            return {"assistant": error_answer(failure, retried), **usage}
        assistant: dict[str, Any] = {"role": "assistant", "content": self.text}
        if self.thinking and not thinking_text_from_details(self._details):  # OpenRouter sends it in both
            assistant["reasoning_content"] = self.thinking
        if self._calls:
            if self.finish_reason in ("tool_calls", "function_call", "stop"):
                # Ended whole: a tool without parameters, which some servers send no arguments for. Cut off
                # ("length", no reason at all) an empty text stays one, and the call is refused.
                for call in self._calls:
                    call["function"]["arguments"] = call["function"]["arguments"] or "{}"
            assistant["tool_calls"] = self._calls
        if self._details:
            assistant["reasoning_details"] = self._details
        reason = self.finish_reason or ("incomplete_stream" if self._streamed and not self._done else None)
        if self._refusal and not self.text and not self._calls:
            reason = "content_filter"  # OpenAI ends a refusal with "stop"
        native = self.native_finish_reason if self.native_finish_reason != "content_filter" else None
        why = refusal_reason(native, self._refusal) if reason == "content_filter" else None
        return {"assistant": assistant, **usage, **({"finish_reason": reason} if reason else {}),
                **({"refusal": why} if why else {})}
