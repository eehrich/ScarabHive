"""Chat Completions over plain httpx: OpenRouter, DeepSeek and any other endpoint of OpenAI's format.

``httpx_payload`` builds the request body, ``gateway`` and ``httpx_recovery`` say what a refusal changes in it; what an
answer holds and which failure is worth another attempt is the same for every client (``llm_common``).
"""
from __future__ import annotations

import logging
from contextlib import aclosing
from typing import Any, AsyncIterator, Optional
from urllib.parse import quote

from agent_system.llm.cache_key import MARKER_STYLE_ANTHROPIC
from agent_system.llm.factory import is_openrouter
from agent_system.llm.models import LLMClient
from agent_system.llm.structured_output import JSON_OBJECT, JSON_SCHEMA, ResponseFormat
from agent_system.llm.tls import httpx_verify
from plugins.llm_common.answers import answer_text
from plugins.llm_common.api_keys import shown_url, targets_openai
from plugins.llm_common.model_dialects import (
    ASSISTANT_REASONING_FIELDS,
    MARKER_STYLES,
    declared_choice,
    resolve_reasoning_details_mode,
    resolve_tool_schema_dialect,
)
from plugins.llm_common.request_end import RequestReport
from plugins.llm_common.transport import open_answer

from .gateway import GatewayAttempts, HTTPXTimeoutConfig
from .httpx_payload import HTTPXPayloadMixin
from .httpx_recovery import PROVIDER, ChatRequest, GatewayAnswer
from .openrouter_routing import METADATA_HEADER

__all__ = ["HTTPXOpenAIClient", "HTTPXTimeoutConfig"]

logger = logging.getLogger(__name__)

_APP_URL = "https://github.com/eehrich/ScarabHive"


def _app_headers(app: str = "") -> dict[str, str]:
    """Name *app* to OpenRouter, which gives each referer a row of its own in the account's activity."""
    return {"HTTP-Referer": f"{_APP_URL}/{quote(app)}" if app else _APP_URL,
            "X-Title": (app or "ScarabHive").encode("ascii", "replace").decode()}


class HTTPXOpenAIClient(HTTPXPayloadMixin, LLMClient):
    """A Chat Completions endpoint as a chat client. What its fields mean is written at the model entry's
    (``config/models/llm.py``); *extra_params* go into every request as they are."""

    #: Chat Completions carries both as ``response_format``.
    response_format_kinds = (JSON_SCHEMA, JSON_OBJECT)

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        timeout_config: Optional[HTTPXTimeoutConfig] = None,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
        rate_limit_backoff: float = 60.0,
        rate_limit_max_retries: int = 2,
        verify: Optional[bool] = None,
        context_window: Optional[int] = None,
        capabilities: Any = None,
        parallel_tool_calls: Optional[bool] = True,
        max_tokens: Optional[int] = None,
        safety_settings: Optional[dict[str, str]] = None,
        thinking_level: Optional[str] = None,
        thinking_budget: Optional[int] = None,
        temperature: Optional[float] = None,
        service_tier: Optional[str] = None,
        prompt_cache_key: Optional[str] = None,
        prompt_cache_mode: Optional[str] = None,
        prompt_cache_marker_style: Optional[str] = None,
        prompt_cache_ttl: Optional[str] = None,
        prompt_cache_options: Optional[dict] = None,
        tool_schema_dialect: Optional[str] = None,
        assistant_reasoning_field: Optional[str] = None,
        reasoning_details_mode: Optional[str] = None,
        provider_routing: Optional[dict] = None,
        provider_affinity_minutes: Optional[float] = None,
        plugins: Optional[list] = None,
        stream_silence_timeout: Optional[float] = None,
        **extra_params: Any,
    ) -> None:
        self.model = model
        self.provider = "openai"
        self.context_window = context_window
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout_config = timeout_config or HTTPXTimeoutConfig()
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.rate_limit_backoff = rate_limit_backoff
        self.rate_limit_max_retries = rate_limit_max_retries
        self.capabilities = capabilities or {}
        self.parallel_tool_calls = parallel_tool_calls
        self.max_tokens = max_tokens
        self.safety_settings = safety_settings
        self.thinking_level = thinking_level
        self.thinking_budget = thinking_budget
        self.temperature = temperature
        self.service_tier = service_tier
        self.extra_params = extra_params

        self.prompt_cache_key = prompt_cache_key
        self.prompt_cache_mode = prompt_cache_mode
        self.prompt_cache_marker_style: Optional[str] = declared_choice(
            prompt_cache_marker_style, default=None, allowed=MARKER_STYLES,
            field="prompt_cache_marker_style", model=model)
        self.prompt_cache_ttl = prompt_cache_ttl
        #: Whether that ttl goes out at all; build_client reads it for the cache's life.
        self.sends_anthropic_markers: bool = self.prompt_cache_marker_style == MARKER_STYLE_ANTHROPIC
        self.prompt_cache_options = prompt_cache_options

        # Declared per model, never read off its name: a gateway may translate what the bare endpoint refuses.
        self.tool_schema_dialect: str = resolve_tool_schema_dialect(tool_schema_dialect, model=model)
        self.assistant_reasoning_field: str = declared_choice(
            assistant_reasoning_field, default="omit", allowed=ASSISTANT_REASONING_FIELDS,
            field="assistant_reasoning_field", model=model)
        self.reasoning_details_mode: str = resolve_reasoning_details_mode(
            reasoning_details_mode, model=model, default="keep_last")

        self.provider_routing = provider_routing
        self.provider_affinity_minutes = provider_affinity_minutes
        self.plugins = plugins
        self.stream_silence_timeout = stream_silence_timeout

        self._is_openrouter = is_openrouter(self.base_url)
        self._targets_openai = targets_openai(self.base_url)
        if plugins and not self._is_openrouter:
            logger.warning("plugins are configured for model=%s but its endpoint is not OpenRouter (%s) — they are "
                           "NOT sent.", model, shown_url(self.base_url))
        api_type = getattr(self.capabilities, "default_api_type", None) or "chat_completions"
        if (api_type := getattr(api_type, "value", api_type)) != "chat_completions":
            raise NotImplementedError(f"provider openai_httpx only speaks chat_completions, not {api_type!r} "
                                      f"(model {model}). The realtime API needs provider: openai.")

        self._verify = httpx_verify(verify)
        self._timeout = self.timeout_config.for_httpx()
        self._headers = {"Authorization": f"Bearer {api_key}", "User-Agent": "ScarabHive-HTTPX/1.0",
                         **({**_app_headers(), **METADATA_HEADER} if self._is_openrouter else {})}

    def set_app_title(self, title: str) -> None:
        super().set_app_title(title)
        if self._is_openrouter and title:
            self._headers.update(_app_headers(title))

    async def chat(self, messages: list, cancellation_token=None, *,
                   response_format: Optional[ResponseFormat] = None) -> str:
        """The answer's text; an answer that is none raises."""
        result = await self.chat_tools(messages, [], cancellation_token, response_format=response_format)
        return answer_text(result, provider=PROVIDER, model=self.model)

    async def chat_tools(self, messages: list, tools: list, cancellation_token=None, status_scope=None, *,
                         response_format: Optional[ResponseFormat] = None) -> dict:
        # Streamed where the entry allows it: a long answer then never looks like a dead connection.
        async with aclosing(self._events(messages, tools, cancellation_token, status_scope, response_format,
                                         streaming=self.supports_streaming())) as events:
            async for event in events:
                final = event
        del final["type"]
        return final

    async def chat_tools_streaming(self, messages: list, tools: list, cancellation_token=None, status_scope=None, *,
                                   response_format: Optional[ResponseFormat] = None):
        # aclosing: a caller that stops reading closes the connection with it
        async with aclosing(self._events(messages, tools, cancellation_token, status_scope, response_format,
                                         streaming=True)) as events:
            async for event in events:
                yield event

    async def _events(self, messages: list, tools: list, cancellation_token, status_scope, response_format,
                      streaming: bool) -> AsyncIterator[dict[str, Any]]:
        """The deltas of a request, when it is streamed, and its ``final``."""
        self._require_response_format(response_format)
        request = ChatRequest(self, messages, await self._request_body(messages, tools, response_format, streaming))
        await request.route()

        async with RequestReport(self, PROVIDER, is_streaming=streaming, status_scope=status_scope,
                                 extra=request.report_fields) as report:
            await report.start(f"{shown_url(self.base_url)}/chat/completions", dict(request.body))  # a refusal changes the body
            attempts = GatewayAttempts(
                request, report, cancellation_token, retries=self.max_retries,
                backoff=lambda number: self.retry_backoff * 2 ** number,
                rate_limit_retries=self.rate_limit_max_retries, rate_limit_wait=self.rate_limit_backoff)
            async with aclosing(attempts.run(request.new_answer, lambda answer: self._read(
                    answer, request.body, cancellation_token, streaming))) as events:
                async for event in events:
                    yield event

    def new_answer(self) -> GatewayAnswer:
        """The reader of one answer, also of one that a batch brings."""
        return GatewayAnswer(self)

    async def _read(self, answer: GatewayAnswer, body: dict[str, Any], cancellation_token,
                    streaming: bool) -> AsyncIterator[dict[str, Any]]:
        async with open_answer(f"{self.base_url}/chat/completions", cancellation_token, timeout=self._timeout,
                               verify=self._verify, json=body, headers=self._headers) as response:
            async with aclosing(answer.read(response, cancellation_token, self.timeout_config.read,
                                            self.stream_silence_timeout if streaming else None)) as deltas:
                async for delta in deltas:
                    yield delta
