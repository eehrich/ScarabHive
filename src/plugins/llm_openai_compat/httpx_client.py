"""
HTTPX-based LLM client with superior cancellation, timeout, and error handling.

This client uses HTTPX directly for better async control compared to the official
OpenAI client which has known hanging/timeout issues.
"""

from contextlib import aclosing
import logging
import ssl
from typing import Any, Optional

import httpx

from agent_system.core.cancellation import CancellationToken
from agent_system.llm.cache_key import MARKER_STYLE_ANTHROPIC
from agent_system.llm.models import LLMClient
from agent_system.llm.structured_output import JSON_OBJECT, JSON_SCHEMA, ResponseFormat
from agent_system.llm.tls import httpx_verify
from plugins.llm_common.model_dialects import (
    ASSISTANT_REASONING_FIELDS,
    MARKER_STYLES,
    declared_choice,
    resolve_reasoning_details_mode,
    resolve_tool_schema_dialect,
)

from .httpx_config import (
    HTTPXTimeoutConfig,
    MAX_RETRY_AFTER_SECONDS,  # noqa: F401
)
from .httpx_non_streaming import HTTPXNonStreamingMixin
from .httpx_payload import HTTPXPayloadMixin
from .httpx_recovery import HTTPXRecoveryMixin
from .httpx_streaming import HTTPXStreamingMixin
from .openrouter_routing import (
    PREFERRED_MAX_PRICE,  # noqa: F401
    is_price_wish_refusal,  # noqa: F401
    openrouter_routing_info,  # noqa: F401
    release_provider_pin,  # noqa: F401
    routing_on_the_wire,  # noqa: F401
)

logger = logging.getLogger(__name__)


class HTTPXOpenAIClient(
    HTTPXPayloadMixin,
    HTTPXRecoveryMixin,
    HTTPXNonStreamingMixin,
    HTTPXStreamingMixin,
    LLMClient,
):
    """
    HTTPX-based OpenAI API client with superior async handling.

    Advantages over official OpenAI client:
    - Native asyncio.CancelledError support (no polling required)
    - Fine-grained timeout control (connect, read, write, pool)
    - Direct HTTP error handling without exception wrapping
    - Better connection management and retry logic
    - Cleaner cancellation without complex task management
    """

    #: Chat Completions carries both as ``response_format``; whether the model behind this
    #: endpoint honours it is its entry's capabilities.structured_output.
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
        **extra_params
    ):
        # LLMClient doesn't have __init__, so no super() call needed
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
        self.verify = verify
        self.parallel_tool_calls = parallel_tool_calls
        self.max_tokens = max_tokens  # Limit output tokens (None = provider default)
        self.extra_params = extra_params

        # Thinking/reasoning params — pop from extra_params to avoid raw injection
        self.thinking_level: str | None = self.extra_params.pop("thinking_level", None)
        self.thinking_budget: int | None = self.extra_params.pop("thinking_budget", None)

        # Sampling temperature. None = provider default (about 1.0 on
        # DeepSeek/OpenAI) -- until 2026-07 the framework could not set the
        # param at all, so mechanical tasks ran with full variance. Popped
        # from extra_params on purpose, like service_tier: an explicit field
        # in the payload instead of an opaque passthrough.
        self.temperature: float | None = self.extra_params.pop("temperature", None)

        # Service tier (Google Flex etc.) — set via config, injected as a
        # top-level field in the chat-completions payload. Common values:
        #   - "flex":     Google Flex Processing (cheaper, slower)
        #   - "standard": default speed/billing (often equivalent to omitting it)
        #   - "priority": fast queue (where supported, usually more expensive)
        # Popped out of extra_params so the field gets explicit per-call
        # handling (and a clear log surface) instead of opaque passthrough.
        self.service_tier: str | None = self.extra_params.pop("service_tier", None)

        # OpenAI GPT-5.6+ cache routing key: without it the prompt cache
        # practically never matches from the 5.6 family on (docs: "you must
        # set prompt_cache_key"). Set it only on OpenAI profiles, by config
        # discipline -- other providers might reject the param.
        self.prompt_cache_key: str | None = self.extra_params.pop("prompt_cache_key", None)

        # Cache-Verhalten (Agent, via llm_params "*") + Marker-Stil (Modell).
        self.prompt_cache_mode: str | None = self.extra_params.pop("prompt_cache_mode", None)
        self.prompt_cache_marker_style: str | None = declared_choice(
            self.extra_params.pop("prompt_cache_marker_style", None),
            default=None, allowed=MARKER_STYLES,
            field="prompt_cache_marker_style", model=model)
        # The ttl the cache_control markers ask for (agent, via llm_params "*").
        self.prompt_cache_ttl: str | None = self.extra_params.pop("prompt_cache_ttl", None)
        # Whether that ttl goes out at all (build_client reads it for the cache's life).
        self.sends_anthropic_markers: bool = self.prompt_cache_marker_style == MARKER_STYLE_ANTHROPIC

        # Which tool schema the endpoint accepts. "json_schema" (default) sends
        # the schema as it is; "gemini_function_declarations" strips what
        # Gemini's function declarations reject. Declared per model — the same
        # family is reachable through gateways that translate and gateways that
        # do not, so the model name says nothing about it.
        self.tool_schema_dialect: str = resolve_tool_schema_dialect(
            self.extra_params.pop("tool_schema_dialect", None), model=model)

        # What an assistant message carries back as its thinking, next to the
        # standard reasoning_details. "omit" (default) sends the field to no
        # one — it is not part of the OpenAI schema. "reasoning_content" fills
        # it on EVERY assistant message, empty string included: DeepSeek's
        # thinking mode answers 400 without it on a tool round trip.
        # See: https://api-docs.deepseek.com/guides/thinking_mode#tool-call
        self.assistant_reasoning_field: str = declared_choice(
            self.extra_params.pop("assistant_reasoning_field", None),
            default="omit", allowed=ASSISTANT_REASONING_FIELDS,
            field="assistant_reasoning_field", model=model)

        # Provider routing (OpenRouter) — soft preference over the available backends.
        # Example: {"order": ["google-vertex", "google-ai-studio"], "allow_fallbacks": true}
        # Pinning to a sticky backend keeps OpenRouter's implicit prompt cache
        # warm (cache is backend-local; cross-backend load-balancing breaks it).
        # Popped from extra_params and injected as top-level "provider" field below.
        self.provider_routing: dict | None = self.extra_params.pop("provider_routing", None)
        # How long a new run starts on the backend that answered this agent
        # type last (routing_pinned_to_last_backend); None = the default.
        self.provider_affinity_minutes = self.extra_params.pop("provider_affinity_minutes", None)

        # Gateway request plugins (context-compression, response-healing,
        # moderation, ...) and the request-level cache controls. Both are
        # passed through verbatim and default to unset — see the config model
        # for why none of them is on by default.
        self.plugins: list | None = self.extra_params.pop("plugins", None)
        self.prompt_cache_options: dict | None = self.extra_params.pop(
            "prompt_cache_options", None)

        # How to round-trip provider-side reasoning blocks (reasoning_details)
        # across turns. Provider-specific requirement, set per-model in config —
        # NOT inferred from the model name. Values:
        #   "keep_last" (default): keep reasoning_details only on the most recent
        #       assistant message, strip it from older ones. Correct for Gemini —
        #       thought signatures are validated for the CURRENT turn only, and
        #       accumulating stale encrypted blocks raises the 400 surface + cost.
        #   "keep_all": keep reasoning_details on EVERY assistant message. Required
        #       for OpenAI reasoning models (gpt-5.x, o-series): their encrypted
        #       reasoning items form a chain — the latest item is verified against
        #       the prior ones, so dropping earlier items yields HTTP 400
        #       "encrypted content for item rs_… could not be verified". Keeping
        #       the chain also avoids re-reasoning (cheaper: cached input vs new
        #       output reasoning tokens).
        #   "strip": drop reasoning_details entirely (providers that don't accept
        #       it back).
        self.reasoning_details_mode: str = resolve_reasoning_details_mode(
            self.extra_params.pop("reasoning_details_mode", None),
            model=model, default="keep_last")
        # Seconds a stream may send only keep-alive comments before the attempt
        # is retried; None leaves such a stream to the endpoint (see the model key).
        self.stream_silence_timeout: Optional[float] = self.extra_params.pop("stream_silence_timeout", None)

        # Content-filter thresholds, sent whenever they are configured — a
        # model whose backend does not know the field must not carry it.
        self.safety_settings = safety_settings

        self.capabilities = capabilities or {}

        # Gates the gateway-only parts of a request: provider_routing, the
        # app-title header and the metadata header. Derived from the declared
        # base_url — the gateway extras really do hang off the endpoint.
        self._is_openrouter = "openrouter.ai" in base_url.lower()
        if self.plugins and not self._is_openrouter:
            # Configured but not sent is exactly the silent drift this field
            # is meant to make visible.
            logger.warning(
                "plugins are configured for model=%s but its endpoint is not "
                "OpenRouter (%s) — they are NOT sent.", model, base_url)

        # Validate API type - HTTPX client only supports chat_completions
        if self.capabilities and hasattr(self.capabilities, 'default_api_type'):
            api_type = self.capabilities.default_api_type
            # Extract value from enum if it's an enum
            if hasattr(api_type, 'value'):
                api_type = api_type.value
            else:
                api_type = str(api_type) if api_type else 'chat_completions'

            if api_type != 'chat_completions':
                raise NotImplementedError(
                    f"HTTPX client only supports 'chat_completions' API. "
                    f"Requested API type: '{api_type}'. "
                    f"For Realtime API, use provider='openai' instead of 'openai_httpx'. "
                    f"Current model: {self.model}"
                )

        # One shared SSLContext (verifying or not) instead of letting httpx
        # build a fresh one per AsyncClient -- this client opens a new
        # AsyncClient per REQUEST, so that was 160 ms on every LLM call.
        self._verify: ssl.SSLContext = httpx_verify(self.verify)

        logger.debug(f"HTTPXOpenAIClient initialized model={model} base_url={base_url} verify={self._verify}")

        # Create timeout object for HTTPX
        self._timeout = httpx.Timeout(
            connect=self.timeout_config.connect,
            read=self.timeout_config.read,
            write=self.timeout_config.write,
            pool=self.timeout_config.pool
        )

        # HTTPX client will be created per request to ensure proper cleanup
        self._headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "ScarabHive-HTTPX/1.0"
        }

        # OpenRouter app attribution headers
        # See https://openrouter.ai/docs/api-reference/overview#headers
        # OpenRouter creates a unique app_id per (API-key, HTTP-Referer) pair.
        # We use set_app_title() to append the agent name to the referer,
        # giving each agent its own entry in the OpenRouter dashboard.
        self._openrouter_base_referer = "https://github.com/eehrich/ScarabHive"
        if self._is_openrouter:
            self._headers["HTTP-Referer"] = self._openrouter_base_referer
            self._headers["X-Title"] = "ScarabHive"
            # Opt-in, off by default at the gateway: without it no response
            # says WHICH backend answered. With provider_routing.order in
            # play that is the one thing worth knowing, and it costs a header.
            self._headers["X-OpenRouter-Metadata"] = "enabled"

    def set_app_title(self, title: str) -> None:
        """Set per-agent OpenRouter app identity.

        OpenRouter keys apps by (API-key, HTTP-Referer). By appending the
        agent name to the referer URL each agent gets its own row in the
        OpenRouter activity dashboard.  X-Title is set to match so the
        dashboard shows a human-readable name.
        """
        super().set_app_title(title)
        if self._is_openrouter and title:
            self._headers["HTTP-Referer"] = f"{self._openrouter_base_referer}/{title}"
            self._headers["X-Title"] = title

    async def chat(
        self,
        messages: list,
        cancellation_token: Optional[CancellationToken] = None,
        *,
        response_format: Optional[ResponseFormat] = None,
    ) -> str:
        """Send chat completion request without tools."""
        result = await self._make_request(messages, tools=[], cancellation_token=cancellation_token,
                                          response_format=response_format)
        return result.get("assistant", {}).get("content", "")

    async def chat_tools(
        self,
        messages: list,
        tools: list,
        cancellation_token: Optional[CancellationToken] = None,
        status_scope=None,
        *,
        response_format: Optional[ResponseFormat] = None,
    ) -> dict:
        """Send chat completion request with tools."""
        return await self._make_request(messages, tools=tools, cancellation_token=cancellation_token,
                                        status_scope=status_scope, response_format=response_format)

    async def chat_tools_streaming(
        self,
        messages: list,
        tools: list,
        cancellation_token: Optional[CancellationToken] = None,
        status_scope=None,
        *,
        response_format: Optional[ResponseFormat] = None,
    ):
        """Stream chat completion request with tools.

        Yields:
            dict: Streaming chunks with different types:
                {"type": "content_delta", "delta": str, "accumulated": str}
                {"type": "tool_call_delta", "index": int, "delta": dict}
                {"type": "final", "assistant": dict}
        """
        # aclosing: a caller that stops reading closes this generator, and the
        # request underneath must close with it -- not whenever the garbage
        # collector gets to it -- so its end is reported while it matters.
        async with aclosing(self._make_request_streaming(
                messages, tools=tools, cancellation_token=cancellation_token,
                status_scope=status_scope, response_format=response_format)) as stream:
            async for chunk in stream:
                yield chunk

    def supports_streaming(self) -> bool:
        """Check if this client supports streaming based on model capabilities."""
        # Check if capabilities explicitly disable streaming (handle both dict and object)
        if self.capabilities:
            if isinstance(self.capabilities, dict):
                return self.capabilities.get('streaming', True)
            elif hasattr(self.capabilities, 'streaming'):
                return self.capabilities.streaming
        return True  # Default to True if capabilities not set

    async def _report_status(self, status_scope, message: str) -> None:
        """Report status update if scope is available."""
        if status_scope is None:
            return
        try:
            await status_scope.progress(message)
        except Exception as e:
            logger.debug(f"Failed to report LLM status: {e}")

    async def _make_request(
        self,
        messages: list,
        tools: list,
        cancellation_token: Optional[CancellationToken] = None,
        status_scope=None,
        response_format: Optional[ResponseFormat] = None,
    ) -> dict:
        """Make the actual HTTP request with proper cancellation and error handling."""

        # Check if streaming is disabled in capabilities (handle both dict and object)
        streaming_enabled = True  # Default
        if self.capabilities:
            if isinstance(self.capabilities, dict):
                streaming_enabled = self.capabilities.get('streaming', True)
            elif hasattr(self.capabilities, 'streaming'):
                streaming_enabled = self.capabilities.streaming

        logger.debug(f"_make_request: streaming_enabled={streaming_enabled}, capabilities type={type(self.capabilities)}")

        if not streaming_enabled:
            # Use non-streaming request
            logger.debug("Using non-streaming request path")
            return await self._make_request_non_streaming(messages, tools, cancellation_token, status_scope,
                                                          response_format=response_format)

        # Use streaming request (default behavior)
        logger.debug("Using streaming request path")
        final_result = None
        async for chunk in self._make_request_streaming(messages, tools, cancellation_token, status_scope,
                                                        response_format=response_format):
            if chunk.get("type") == "final":
                # Extract all fields from final chunk (assistant, usage, etc.)
                final_result = {k: v for k, v in chunk.items() if k != "type"}
                break

        return final_result if final_result else {"assistant": {"role": "assistant", "content": ""}}


# Factory function for easy integration
def create_httpx_openai_client(
    model: str,
    api_key: str,
    base_url: str = "https://api.openai.com/v1",
    verify: Optional[bool] = None,
    **kwargs
) -> HTTPXOpenAIClient:
    """Create HTTPX-based OpenAI client with sensible defaults."""
    return HTTPXOpenAIClient(
        model=model,
        api_key=api_key,
        base_url=base_url,
        verify=verify,
        **kwargs
    )
