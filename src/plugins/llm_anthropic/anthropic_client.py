"""
Anthropic Claude Client - Native SDK Implementation

Native implementation using the official anthropic SDK with full feature support:
- Full streaming support with tool calls
- Extended thinking (Claude reasoning)
- Prompt caching for cost optimization
- Image/vision support
- Native error handling

Key features over OpenAI-compatibility layer:
- Prompt caching (70-80% cost savings on repeated prompts)
- Extended thinking with full reasoning output
- Native beta features via custom headers
- Better error messages and handling

Layout: this module holds the client and its non-streaming ``chat``; ``anthropic_payload``
builds the request, ``anthropic_streaming`` runs the streaming path, ``anthropic_api`` holds the
default URL and the error kinds both paths share.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

from agent_system.llm.models import (
    ChatMessage,
    LLMClient,
)
from agent_system.llm.structured_output import JSON_SCHEMA, ResponseFormat
from agent_system.llm.tls import httpx_verify
from agent_system.utils.reasoning_artifacts import BINDING_REFUSAL
from plugins.llm_common import cancellation
from plugins.llm_common.model_dialects import (
    resolve_reasoning_details_mode,
    resolve_thinking_request_shape,
)
from plugins.llm_common.request_end import ending_error as _ending_error

from . import anthropic_utils, thinking_layout
from .anthropic_api import _DEFAULT_URL, _error_kind, _retry_after, _typed_error
from .anthropic_payload import AnthropicPayloadMixin
from .anthropic_streaming import AnthropicStreamingMixin

logger = logging.getLogger(__name__)


class AnthropicAsyncClient(AnthropicPayloadMixin, AnthropicStreamingMixin, LLMClient):
    """Anthropic Claude client using official SDK.
    
    Full-featured client with:
    - Streaming support for text and tool calls
    - Extended thinking integration
    - Prompt caching for cost savings
    - Vision/image support
    - Token tracking
    - Retry logic with exponential backoff
    
    Usage:
        client = AnthropicAsyncClient(
            model="claude-sonnet-4-20250514",
            api_key="sk-ant-...",
            context_window=200000,
        )
        
        # Streaming with tools
        async for chunk in client.chat_tools_streaming(messages, tools):
            if chunk["type"] == "content_delta":
                print(chunk["delta"], end="")
    """

    #: Structured outputs travel as ``output_config.format`` (a JSON schema; the Messages
    #: API has no schema-less JSON mode, so json_object is not offered here). The API takes
    #: it beside tools; changing it invalidates the conversation's prompt cache, which is why
    #: an agent sends it on every step of a run, not only on the last.
    response_format_kinds = (JSON_SCHEMA,)

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: Optional[str] = None,
        context_window: int = 200000,
        request_timeout: int = 180,
        max_retries: int = 3,
        rate_limit_max_retries: int = 2,
        max_tokens: int = 8192,
        include_thinking: bool = False,
        thinking_budget: Optional[int] = None,
        enable_prompt_caching: bool = True,
        prompt_cache_mode: Optional[str] = None,
        prompt_cache_ttl: Optional[str] = None,
        reasoning_details_mode: Optional[str] = None,
        thinking_request_shape: Optional[str] = None,
        thinking_level: Optional[str] = None,
        capabilities=None,
        ssl_verify: Optional[bool] = None,
        **extra_params
    ):
        """Initialize Anthropic client.
        
        Args:
            model: Model name (e.g., "claude-sonnet-4-20250514", "claude-opus-4-20250514")
            api_key: Anthropic API key
            base_url: Optional custom base URL
            context_window: Maximum context window size
            request_timeout: Request timeout in seconds
            max_retries: Maximum retry attempts
            max_tokens: Maximum tokens to generate
            include_thinking: Enable extended thinking output
            thinking_budget: Token budget for thinking (requires include_thinking=True)
            enable_prompt_caching: Enable prompt caching for cost savings
            ssl_verify: False disables certificate verification (TLS proxies);
                None keeps the SDK default.
            **extra_params: Additional parameters (temperature, top_p, etc.)
        """
        try:
            from anthropic import AsyncAnthropic
        except ImportError as e:
            raise RuntimeError("anthropic package required for AnthropicAsyncClient. Install with: pip install anthropic") from e
        
        self.model = model
        self.model_name = model  # For token tracking compatibility
        self.capabilities = capabilities
        self.api_key = api_key
        self.base_url = base_url or _DEFAULT_URL   # where it goes: the SDK's default without one
        self.context_window = context_window
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.rate_limit_max_retries = rate_limit_max_retries
        self.max_tokens = max_tokens
        self.include_thinking = include_thinking
        self.thinking_budget = thinking_budget
        # output_config.effort: how much a 5.x model thinks (a budget is refused there).
        self.thinking_level = thinking_level
        self.enable_prompt_caching = enable_prompt_caching
        # Anthropic cache policy (shared with the OpenRouter httpx path):
        # controls whether the growing conversation tail is marked as a
        # cache_control breakpoint in addition to system/tools (multi-turn).
        self.prompt_cache_mode = prompt_cache_mode
        # The ttl every cache_control marker asks for (agent, via llm_params "*"),
        # and whether it goes out at all (build_client reads it for the cache's life).
        self.prompt_cache_ttl = prompt_cache_ttl
        self.sends_anthropic_markers = bool(enable_prompt_caching)
        # Governs the thinking-block replay (anthropic_payload). keep_all is what this
        # client has always done and what a tool round trip needs: the blocks
        # of the latest assistant turn must come back complete, and the
        # earlier ones keep the cached prefix byte-identical.
        self.reasoning_details_mode = resolve_reasoning_details_mode(
            reasoning_details_mode, model=model, default="keep_all")
        # "budget" or "adaptive" — declared per model entry, see
        # _build_thinking_param. Unknown value: fail here, not on the wire.
        self.thinking_request_shape = resolve_thinking_request_shape(
            thinking_request_shape, model=model)
        # The API refuses budget_tokens >= max_tokens on every call; say so once, here.
        if include_thinking and self.thinking_request_shape == "budget":
            budget = thinking_budget or 8192
            if budget >= max_tokens:
                raise ValueError(
                    f"model {model}: thinking budget {budget} must be below max_tokens "
                    f"{max_tokens} (set max_tokens or thinking_budget in the entry)")
        self.extra_params = extra_params
        
        # Initialize the official client
        client_kwargs: Dict[str, Any] = {
            "api_key": api_key,
            "timeout": request_timeout,
            "max_retries": 0,  # We handle retries ourselves
        }
        if base_url:
            client_kwargs["base_url"] = base_url
        if ssl_verify is False:
            # network.ssl_verify: false reaches every other TLS provider —
            # this one used to accept the flag and ignore it, so behind a
            # TLS-intercepting proxy Anthropic alone kept failing on the
            # certificate with nothing pointing at the setting.
            import httpx as _httpx
            client_kwargs["http_client"] = _httpx.AsyncClient(
                verify=httpx_verify(False), timeout=request_timeout)

        self._client = AsyncAnthropic(**client_kwargs)
        
        logger.info(
            f"Initialized AnthropicAsyncClient with model={model} "
            f"context_window={context_window} "
            f"include_thinking={include_thinking} "
            f"thinking_budget={thinking_budget} "
            f"enable_prompt_caching={enable_prompt_caching}"
        )

    async def chat(self, messages: List[ChatMessage], cancellation_token=None, *,
                   response_format: Optional[ResponseFormat] = None) -> str:
        """Simple chat without tools - returns text response."""
        self._require_response_format(response_format)
        # Attachments are read, converted and encoded here: not on the event loop.
        system_prompt, converted_messages = await asyncio.to_thread(self._convert_messages, messages)
        self._cap_anthropic_cache(system_prompt, converted_messages)

        request_kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": converted_messages,
            "max_tokens": self.max_tokens,
        }

        if system_prompt:
            request_kwargs["system"] = system_prompt

        self._add_sampling(request_kwargs)
        self._add_output_config(request_kwargs, response_format)

        # Reported like chat_tools: callers of chat() (llm_router, summaries)
        # were invisible to the message debugger and the cost figures.
        url = str(getattr(self._client, "_base_url", _DEFAULT_URL))
        await self._notify_pre_request({
            "provider": "anthropic", "model": self.model, "url": url,
            "payload": request_kwargs, "is_streaming": False,
            "timestamp_ms": time.time() * 1000,
        })
        started = time.time()
        ended = False

        async def report_end(**info: Any) -> None:
            nonlocal ended
            ended = True
            await self._notify_post_response({
                "provider": "anthropic", "model": self.model, "url": url,
                "is_streaming": False, "duration_ms": (time.time() - started) * 1000,
                "timestamp_ms": time.time() * 1000, **info,
            })

        try:
            if cancellation_token and cancellation_token.is_cancelled:
                raise asyncio.CancelledError("Request cancelled by user")
            for healing in (True, False):
                try:
                    if cancellation_token:
                        # The token has to be watched while the call runs; without it a
                        # cancelled request kept billing until the answer arrived.
                        call = asyncio.create_task(self._client.messages.create(**request_kwargs))
                        response = await cancellation.await_call(call, cancellation_token)
                    else:
                        response = await self._client.messages.create(**request_kwargs)
                    break
                except Exception as e:
                    # A refused thinking binding heals once, as in chat_tools_streaming.
                    if healing and BINDING_REFUSAL in str(e).lower():
                        thinking_layout.strip_from_refused(messages, request_kwargs["messages"], str(e))
                        system_prompt, converted_messages = await asyncio.to_thread(self._convert_messages, messages)
                        self._cap_anthropic_cache(system_prompt, converted_messages)
                        request_kwargs["messages"] = converted_messages
                        continue
                    typed = _typed_error(e, _error_kind(e), self.model, _retry_after(e))
                    if typed is e:
                        raise
                    raise typed from e

            text = "".join(block.text for block in response.content if hasattr(block, "text"))
            await report_end(
                usage=self._extract_usage(getattr(response, "usage", None)) or None,
                finish_reason=anthropic_utils.finish_reason(getattr(response, "stop_reason", None)))
            return text
        except BaseException as error:
            # One report per request: whatever ended it without one travels on unchanged.
            if not ended:
                await report_end(error=_ending_error(error))
            raise

    async def chat_tools(
        self,
        messages: List[ChatMessage],
        tools: List[Dict],
        cancellation_token=None,
        status_scope=None,
        *,
        response_format: Optional[ResponseFormat] = None,
    ) -> Dict[str, Any]:
        """Chat with tools - non-streaming."""
        result = {}
        async for chunk in self.chat_tools_streaming(messages, tools, cancellation_token, status_scope,
                                                     response_format=response_format):
            if chunk.get("type") == "final":
                result = chunk

        return result

    def supports_streaming(self) -> bool:
        """Streaming unless the model's capabilities explicitly disable it."""
        if self.capabilities is not None:
            if isinstance(self.capabilities, dict):
                return self.capabilities.get("streaming", True)
            if hasattr(self.capabilities, "streaming"):
                return self.capabilities.streaming
        return True

    async def close(self) -> None:
        """Close the client."""
        await self._client.close()
