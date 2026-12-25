"""The three ways to ask a chat model, over the one its client writes."""
from __future__ import annotations

from contextlib import aclosing
from typing import Any, AsyncIterator, Optional

from agent_system.llm.models import LLMClient
from agent_system.llm.structured_output import ResponseFormat

from .answers import answer_text

__all__ = ["EventChatClient"]


class EventChatClient(LLMClient):
    """A chat client that writes :meth:`_events`: the deltas of a streamed request, and the ``final`` of any."""

    #: The name of the route in reports and errors.
    PROVIDER = ""

    model: str

    async def chat(self, messages: list, cancellation_token=None, *,
                   response_format: Optional[ResponseFormat] = None) -> str:
        """The answer's text; an answer that is none raises."""
        result = await self.chat_tools(messages, [], cancellation_token, response_format=response_format)
        return answer_text(result, provider=self.PROVIDER, model=self.model)

    async def chat_tools(self, messages: list, tools: list, cancellation_token=None, status_scope=None, *,
                         response_format: Optional[ResponseFormat] = None) -> dict[str, Any]:
        final: dict[str, Any] = {}
        self._require_response_format(response_format)
        async with aclosing(self._events(messages, tools, cancellation_token, status_scope, response_format,
                                         streaming=self._streams(asked=False))) as events:
            async for final in events:
                pass
        del final["type"]
        return final

    async def chat_tools_streaming(self, messages: list, tools: list, cancellation_token=None, status_scope=None, *,
                                   response_format: Optional[ResponseFormat] = None) -> AsyncIterator[dict[str, Any]]:
        self._require_response_format(response_format)
        # aclosing: a caller that stops reading closes the connection with it
        async with aclosing(self._events(messages, tools, cancellation_token, status_scope, response_format,
                                         streaming=self._streams(asked=True))) as events:
            async for event in events:
                yield event

    def _streams(self, asked: bool) -> bool:
        """Whether a request is streamed; *asked* is what its caller wants."""
        return asked

    def _events(self, messages: list, tools: list, cancellation_token: Any, status_scope: Any,
                response_format: Optional[ResponseFormat], streaming: bool) -> AsyncIterator[dict[str, Any]]:
        """*response_format* is one the client's route and model take."""
        raise NotImplementedError
