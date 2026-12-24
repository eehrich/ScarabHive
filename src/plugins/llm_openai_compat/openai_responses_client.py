"""The Responses API, OpenAI's own or OpenRouter's.

A model that thinks answers with a sequence of items: reasoning, function calls, message. Chat Completions flattens it
into one message, and a gateway that rebuilds the sequence for the next request can damage the encrypted reasoning.
Here the items come back as they were: the assistant message keeps them in one ``reasoning_details`` block of the format
``RESPONSES_ITEMS_FORMAT``, beside the ``content`` and ``tool_calls`` that the agent loop and the display read.

A turn whose items another route or model produced, or whose history was edited, is rebuilt from its content and calls:
the chain of reasoning starts anew, which the API accepts.

``responses_input`` builds the input items, ``responses_payload`` the body, ``responses_request`` says which model it goes
to and what a refusal changes, ``responses_output`` reads the answer.
"""
from __future__ import annotations

import contextlib
import logging
from contextlib import aclosing
from typing import Any, AsyncIterator, Optional

import httpx

from agent_system.llm.factory import is_openrouter
from agent_system.llm.models import ChatMessage, LLMClient
from agent_system.llm.structured_output import JSON_OBJECT, JSON_SCHEMA, ResponseFormat
from agent_system.llm.tls import httpx_verify
from plugins.llm_common.answers import AnswerFailed, answer_text
from plugins.llm_common.api_keys import shown_url, targets_openai
from plugins.llm_common.errors import with_cause
from plugins.llm_common.model_dialects import resolve_reasoning_details_mode, resolve_tool_schema_dialect
from plugins.llm_common.request_end import RequestReport
from plugins.llm_common.transport import open_answer

from .gateway import GatewayAttempts, HTTPXTimeoutConfig
from .responses_input import ResponsesInputMixin
from .responses_output import ResponsesAnswer
from .responses_payload import ResponsesPayloadMixin
from .responses_request import ResponsesRequest

__all__ = ["OpenAIResponsesClient"]

logger = logging.getLogger(__name__)


class _Attempts(GatewayAttempts):
    """The attempts of a Responses request."""

    async def _after_rate_limit(self, error: Exception) -> None:
        # One inside a 200 is an upstream's full queue, which clears within seconds. For a real one the agent loop has
        # its own wait and its fallback.
        if not isinstance(error, AnswerFailed):
            raise with_cause(self.typed(error), error)
        await super()._after_rate_limit(error)

    async def after_answer(self, answer: ResponsesAnswer) -> bool:
        if not answer.cut_off or self.number >= self.retries:
            return await super().after_answer(answer)
        # The items, the usage and the backend come with the last event only.
        cut = AnswerFailed("the stream ended before the answer was complete")
        await self.again("Stream cut off", self.pause(cut), detail=str(cut))
        return True


class OpenAIResponsesClient(ResponsesInputMixin, ResponsesPayloadMixin, LLMClient):
    """A Responses endpoint as a chat client. What its fields mean is written at the model entry's
    (``config/models/llm.py``)."""

    #: The name in the hooks, the debugger, the cost records and the errors. A subclass with a transport of its own
    #: has a name of its own.
    _PROVIDER = "openai_responses"

    #: Whether :meth:`_open` can answer with an event stream. A subclass whose transport cannot says no.
    _STREAMS_SSE = True

    #: The Responses API carries both as ``text.format``.
    response_format_kinds = (JSON_SCHEMA, JSON_OBJECT)

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        context_window: int = 200000,
        request_timeout: int = 600,
        max_retries: int = 2,
        retry_backoff: float = 2.0,
        ssl_verify: bool = True,
        timeout_config: Optional[HTTPXTimeoutConfig] = None,
        capabilities: Any = None,
        parallel_tool_calls: Optional[bool] = True,
        tool_schema_dialect: Optional[str] = None,
        reasoning_details_mode: Optional[str] = None,
        thinking_level: Optional[str] = None,
        include_thoughts: bool = False,
        max_tokens: Optional[int] = None,
        service_tier: Optional[str] = None,
        provider_routing: Optional[dict] = None,
        provider_affinity_minutes: Optional[float] = None,
        safety_settings: Optional[dict] = None,
        prompt_cache_key: Optional[str] = None,
        prompt_cache_mode: Optional[str] = None,
        prompt_cache_marker_style: Optional[str] = None,
        temperature: Optional[float] = None,
        plugins: Optional[list] = None,
        prompt_cache_options: Optional[dict] = None,
        safety_identifier: Optional[str] = None,
        stream_silence_timeout: Optional[float] = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.context_window = context_window
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.timeout_config = timeout_config or HTTPXTimeoutConfig(
            connect=10.0, read=float(request_timeout), write=30.0, pool=5.0)
        self.stream_silence_timeout = stream_silence_timeout
        self.capabilities = capabilities
        self.parallel_tool_calls = parallel_tool_calls
        self.tool_schema_dialect = resolve_tool_schema_dialect(tool_schema_dialect, model=model)
        # An encrypted chain without its earlier links does not verify, so every turn is replayed.
        self.reasoning_details_mode = resolve_reasoning_details_mode(
            reasoning_details_mode, model=model, default="keep_all")
        self.thinking_level = thinking_level
        self.include_thoughts = include_thoughts
        self.max_tokens = max_tokens
        self.service_tier = service_tier
        self.provider_routing = provider_routing
        self.provider_affinity_minutes = provider_affinity_minutes
        self.safety_settings = safety_settings
        self.prompt_cache_key = prompt_cache_key
        self.prompt_cache_mode = prompt_cache_mode
        self.prompt_cache_marker_style = prompt_cache_marker_style
        self.prompt_cache_options = prompt_cache_options
        self.temperature = temperature
        self.plugins = plugins
        self.safety_identifier = safety_identifier
        #: How many media parts were left out because the model cannot take them (_drop_media).
        self.dropped_media_parts: int = 0

        self._verify = httpx_verify(ssl_verify)
        self._is_openrouter = is_openrouter(self.base_url)
        self._targets_openai = targets_openai(self.base_url)
        for field, value in (("plugins", plugins), ("provider_routing", provider_routing)):
            if value and not self._is_openrouter:
                logger.warning("%s are configured for model=%s but its endpoint is not OpenRouter (%s) — they are "
                               "NOT sent.", field, model, shown_url(self.base_url))

    def supports_streaming(self) -> bool:
        return self._STREAMS_SSE and super().supports_streaming()

    async def chat(self, messages: list[ChatMessage], cancellation_token=None, *,
                   response_format: Optional[ResponseFormat] = None) -> str:
        """The answer's text; an answer that is none raises."""
        result = await self.chat_tools(messages, [], cancellation_token, response_format=response_format)
        return answer_text(result, provider=self._PROVIDER, model=self.model)

    async def chat_tools(self, messages: list[ChatMessage], tools: list[dict], cancellation_token=None,
                         status_scope=None, *, response_format: Optional[ResponseFormat] = None) -> dict:
        async with aclosing(self._events(messages, tools, cancellation_token, status_scope, response_format,
                                         streaming=False)) as events:
            [final] = [event async for event in events]
        del final["type"]
        return final

    async def chat_tools_streaming(self, messages: list[ChatMessage], tools: list[dict], cancellation_token=None,
                                   status_scope=None, *, response_format: Optional[ResponseFormat] = None):
        # aclosing: a caller that stops reading closes the connection with it
        async with aclosing(self._events(messages, tools, cancellation_token, status_scope, response_format,
                                         streaming=self.supports_streaming())) as events:
            async for event in events:
                yield event

    async def _events(self, messages: list, tools: Optional[list], cancellation_token, status_scope, response_format,
                      streaming: bool) -> AsyncIterator[dict[str, Any]]:
        """The deltas of a request, when it is streamed, and its ``final``."""
        self._require_response_format(response_format)
        request = ResponsesRequest(self, messages, tools)
        await request.build(response_format, streaming)
        await request.route()

        async with RequestReport(self, self._PROVIDER, is_streaming=streaming, status_scope=status_scope,
                                 extra=request.report_fields) as report:
            await report.start(f"{shown_url(self.base_url)}/responses", dict(request.body))  # a refusal changes the body
            attempts = _Attempts(request, report, cancellation_token, retries=self.max_retries,
                                 backoff=lambda number: self.retry_backoff * 2 ** number)
            async with aclosing(attempts.run(request.new_answer, lambda answer: self._read(
                    answer, request.body, cancellation_token, streaming))) as events:
                async for event in events:
                    yield event

    def new_answer(self) -> ResponsesAnswer:
        """The reader of one answer, also of one that a batch brings."""
        return ResponsesAnswer(self._PROVIDER, self.model)

    async def _read(self, answer: ResponsesAnswer, body: dict[str, Any], cancellation_token,
                    streaming: bool) -> AsyncIterator[dict[str, Any]]:
        async with self._open(body, cancellation_token) as response, aclosing(
                answer.read(response, cancellation_token, self.timeout_config.read,
                            self.stream_silence_timeout if streaming else None)) as deltas:
            async for delta in deltas:
                yield delta

    @contextlib.asynccontextmanager
    async def _open(self, body: dict[str, Any], cancellation_token) -> AsyncIterator[httpx.Response]:
        """The answer to *body*; ``httpx.HTTPStatusError`` for a refusal. What a subclass with another transport
        replaces: attempts, heals and reports stay the same."""
        async with open_answer(f"{self.base_url}/responses", cancellation_token, timeout=self.timeout_config.for_httpx(),
                               verify=self._verify, json=body, headers=self._headers()) as response:
            yield response
