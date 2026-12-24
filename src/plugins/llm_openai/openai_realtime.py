"""The realtime (WebSocket) path of ``OpenAIAsyncClient``: one ``response.create`` per request."""
from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, AsyncIterator, Optional

from agent_system.llm.models import ChatMessage
from agent_system.llm.retry_utils import execute_with_cancellation
from agent_system.llm.tls import httpx_verify
from plugins.llm_common.answers import error_answer, passing_failure
from plugins.llm_common.refusal import refusal_reason

from . import realtime_adapter as adapter
from .realtime_session import RealtimeError, RealtimeSession, realtime_url

if TYPE_CHECKING:
    from .openai_client import OpenAIAsyncClient

logger = logging.getLogger(__name__)

#: How long the server may take to greet a new connection.
_GREETING_SECONDS = 10.0


class RealtimeAnswer:
    """What the events of one response hold: deltas for the live view, the answer itself from ``response.done``."""

    def __init__(self) -> None:
        self.usage: Optional[dict[str, Any]] = None
        self.finish_reason: Optional[str] = None
        #: The ``error`` object of a response or a session that failed.
        self.failure: Optional[dict[str, Any]] = None
        self.ended = False
        self._text = ""
        self._calls: dict[Any, dict[str, Any]] = {}  # by call_id, in output order
        self._assistant: dict[str, Any] = {}
        self._refusal = ""

    def feed(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        """Take in one server event; returns the deltas it brings the caller."""
        kind = event.get("type")
        if kind == "response.output_text.delta":
            self._text += event.get("delta") or ""
            return [{"type": "content_delta", "delta": event.get("delta") or "", "accumulated": self._text}]
        if kind == "response.output_item.added" and (item := event.get("item") or {}).get("type") == "function_call":
            # The name comes only here; the argument deltas carry the call_id.
            name = item.get("name")
            self._calls[item.get("call_id")] = {"id": item.get("call_id"), "type": "function",
                                                "function": {"name": name, "arguments": ""}}
            return [self._call_delta(item.get("call_id"), {"name": name, "arguments": ""}, first=True)]
        if kind == "response.function_call_arguments.delta" and event.get("call_id") in self._calls:
            piece = event.get("delta") or ""
            self._calls[event["call_id"]]["function"]["arguments"] += piece
            return [self._call_delta(event["call_id"], {"name": None, "arguments": piece})]
        if kind == "error":
            self.failure = event.get("error") or {"message": "the session ended with an error"}
            self.ended = True
        elif kind == "response.done":
            self._take(event.get("response") or {})
            self.ended = True
        return []

    def _call_delta(self, call_id: Any, function: dict[str, Any], first: bool = False) -> dict[str, Any]:
        return {"type": "tool_call_delta", "index": list(self._calls).index(call_id),
                "delta": {"id": call_id if first else None, "function": function}, "accumulated": self._calls[call_id]}

    def _take(self, response: dict[str, Any]) -> None:
        self.usage = adapter.to_openai_usage(response.get("usage"))
        self.finish_reason, self.failure = adapter.outcome(response)
        self._assistant = adapter.to_assistant_message(response)
        self._refusal = adapter.refusal_text(response)
        if self.failure is None and self.finish_reason is None:
            refused = self._refusal and not self._assistant["content"] and not self._assistant.get("tool_calls")
            self.finish_reason = "content_filter" if refused else (
                "tool_calls" if self._assistant.get("tool_calls") else "stop")

    def result(self, retried: bool = False) -> dict[str, Any]:
        usage = {"usage": self.usage} if self.usage else {}
        if self.failure is not None:
            return {"assistant": error_answer(self.failure, retried), **usage}
        why = refusal_reason(self._refusal) if self.finish_reason == "content_filter" else None
        return {"assistant": self._assistant, **usage, "finish_reason": self.finish_reason,
                **({"refusal": why} if why else {})}


class OpenAIRealtimeMixin:
    """Chat over a realtime session."""

    #: What a session raises when its connection failed.
    realtime_connection_errors = (RealtimeError,)
    _realtime_extra_reported = False

    async def _realtime_body(self: "OpenAIAsyncClient", messages: list[ChatMessage],
                             tools: list[dict]) -> dict[str, Any]:
        """The ``response`` of the ``response.create``: the whole history as its input, no conversation kept."""
        # in a thread: attachments are read and encoded here
        instructions, items = await asyncio.to_thread(
            adapter.to_request_input, messages,
            attachment=lambda message: self._create_multimodal_injection(message, supports_audio=False))
        body: dict[str, Any] = {"conversation": "none", "input": items}
        if instructions:
            body["instructions"] = instructions
        if functions := adapter.to_realtime_tools(tools or []):
            body.update(tools=functions, tool_choice="auto")
        if self.max_tokens:
            body["max_output_tokens"] = self.max_tokens
        if self._default_extra and not self._realtime_extra_reported:
            self._realtime_extra_reported = True
            logger.warning("Realtime API: %s not sent, it has no such fields (model=%s)",
                           sorted(self._default_extra), self.model)
        return body

    async def _read_realtime(self: "OpenAIAsyncClient", answer: RealtimeAnswer, body: dict[str, Any],
                             cancellation_token) -> AsyncIterator[dict[str, Any]]:
        url = realtime_url(self._base_url)
        ssl_context = httpx_verify(self._verify) if self._verify is not None and url.startswith("wss:") else None
        session = RealtimeSession(self.model, self.api_key, url, ssl_context)
        try:
            await execute_with_cancellation(session.connect(), cancellation_token)
            timeout = min(_GREETING_SECONDS, self._read_timeout)
            while not answer.ended:
                event = await execute_with_cancellation(session.next_event(timeout), cancellation_token)
                if event.get("type") == "session.created":
                    # Text output is set on the session: in response.create it makes gpt-realtime-2.1 report
                    # input_tokens 0.
                    await session.send_event({"type": "session.update", "session": {
                        "type": "realtime", "output_modalities": ["text"]}})
                    await session.send_event({"type": "response.create", "response": body})
                    timeout = self._read_timeout
                for delta in answer.feed(event):
                    yield delta
        finally:
            await session.close()
        if answer.failure is not None and (
                passes := passing_failure(answer.failure, provider="openai", model=self.model)):
            raise passes
