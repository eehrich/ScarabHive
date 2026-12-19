"""
Gemini SDK Client - Using Official Google Gen AI SDK

Alternative implementation using the official google-genai SDK instead of raw HTTP.
This serves as a comparison to verify if the current HTTP-based implementation 
has issues with system instruction handling.

Key differences from gemini_client.py (HTTP-based):
- Uses official google.genai Client
- SDK handles message conversion internally
- SDK handles thought signatures automatically
- SDK supports automatic function calling

Feature parity with gemini_client.py:
- Thoughts/Thinking support
- Token tracking with cached tokens
- Streaming with deltas
- Tool calls with thought signatures
- Retry logic

Layout: this module holds the client and its lazily built SDK client; mixins hold the
conversions (``gemini_sdk_convert``), the cancellable calls (``gemini_sdk_cancel``) and the
two request paths (``gemini_sdk_streaming``, ``gemini_sdk_non_streaming``).
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
from typing import List, Optional

from agent_system.llm.models import (
    ChatMessage,
    LLMClient,
)
from agent_system.llm.structured_output import JSON_OBJECT, JSON_SCHEMA, ResponseFormat

from .gemini_sdk_cancel import GeminiSDKCancelMixin
from .gemini_sdk_common import _LazyModule
from .gemini_sdk_convert import GeminiSDKConvertMixin
from .gemini_sdk_non_streaming import GeminiSDKNonStreamingMixin
from .gemini_sdk_streaming import GeminiSDKStreamingMixin

logger = logging.getLogger(__name__)

#: google.genai, imported on first use (gemini_sdk_common._LazyModule).
genai = _LazyModule("google.genai")


class GeminiSDKClient(
    GeminiSDKConvertMixin,
    GeminiSDKCancelMixin,
    GeminiSDKStreamingMixin,
    GeminiSDKNonStreamingMixin,
    LLMClient,
):
    """Gemini client using official Google Gen AI SDK.
    
    Feature-complete alternative to GeminiClient (HTTP-based) with:
    - Full streaming support
    - Thoughts/Thinking integration
    - Token tracking with cached tokens
    - Tool calling with thought signatures
    - Retry logic with exponential backoff
    """

    #: GenerateContentConfig.response_mime_type (+ response_json_schema), the SDK names of
    #: the REST client's fields; the same capability decides (see GeminiClient).
    response_format_kinds = (JSON_SCHEMA, JSON_OBJECT)

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",  # Ignored, kept for compatibility
        context_window: int = 200000,
        request_timeout: int = 180,
        ssl_verify: bool | str = True,  # Ignored by SDK, kept for compatibility
        httpx_timeouts: dict | None = None,  # only "read" is used, see read_timeout
        max_retries: int = 3,
        rate_limit_max_retries: int = 2,
        parallel_tool_calls: bool = True,  # Ignored, kept for compatibility
        include_thoughts: bool | None = None,
        thinking_budget: int | None = None,
        thinking_level: str | None = None,
        safety_settings: dict[str, str] | None = None,
        capabilities=None,
        **extra_params
    ):
        """Initialize Gemini SDK client.
        
        Args:
            model: Model name (e.g., "gemini-2.5-flash", "gemini-3-pro-preview")
            api_key: Google AI API key
            base_url: Ignored (SDK handles endpoint)
            context_window: Maximum context window size
            request_timeout: Read timeout in seconds unless httpx_timeouts names one
            ssl_verify: Ignored by SDK
            httpx_timeouts: Only "read" is used; the SDK's connections are its own
            max_retries: Maximum retry attempts
            parallel_tool_calls: Ignored (SDK handles this)
            include_thoughts: Enable thought/reasoning output
            thinking_budget: Token budget for thinking (Gemini 2.5 models)
            thinking_level: Thinking level: minimal, low, medium, high (Gemini 3 models)
            safety_settings: Gemini safety settings: {HarmCategory: HarmBlockThreshold}
            **extra_params: Additional generation parameters (temperature)
        """
        self.model = model
        self.model_name = model  # For token tracking compatibility
        # Explicit named param on purpose: **extra_params feeds the generation
        # config, a capabilities kwarg must never end up there.
        self.capabilities = capabilities
        self.api_key = api_key
        self.context_window = context_window
        self.request_timeout = request_timeout
        # The longest wait for the answer (not streamed) or between two
        # pieces of a stream. The SDK is built without a timeout, so without
        # this a silent endpoint held the call until someone cancelled it.
        self.read_timeout = float((httpx_timeouts or {}).get("read") or request_timeout)
        self.max_retries = max_retries
        self.rate_limit_max_retries = rate_limit_max_retries
        self.extra_params = extra_params
        
        # Store include_thoughts in extra_params for consistency
        if include_thoughts is not None:
            self.extra_params["include_thoughts"] = include_thoughts
        
        # Store thinking_budget in extra_params for consistency
        if thinking_budget is not None:
            self.extra_params["thinking_budget"] = thinking_budget
        
        # Store thinking_level in extra_params for consistency (Gemini 3 models)
        if thinking_level is not None:
            self.extra_params["thinking_level"] = thinking_level
        
        # Store safety settings for Gemini content filtering
        self.safety_settings = safety_settings

        # The SDK is imported and its client built on the first call (see
        # ``_client``) -- ``import google.genai`` costs ~1.1 s and 88 MB, and
        # most agents that get built never make a Gemini call. A MISSING
        # package must still fail here, where Agent.__init__ turns it into
        # the startup warning an operator looks for; find_spec resolves the
        # module without executing it.
        if importlib.util.find_spec("google.genai") is None:
            raise ImportError("google-genai is not installed (provider gemini_sdk needs it)")
        # The other way genai.Client() fails is a missing key -- and that one
        # would surface inside the first call's retry loop, where a
        # deterministic failure is retried to exhaustion instead of being
        # reported once at startup. Checked here, without the SDK, and
        # with the SDK's own environment fallbacks (a key in the env or
        # Vertex mode is a valid setup with no api_key argument).
        if not self.api_key and not any(os.environ.get(name) for name in
                                        ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI")):
            raise ValueError("gemini_sdk needs an api_key: none configured, and none of "
                             "GOOGLE_API_KEY / GEMINI_API_KEY / GOOGLE_GENAI_USE_VERTEXAI is set")
        self._sdk_client = None

        logger.info(
            f"Initialized GeminiSDKClient with model={model} "
            f"context_window={context_window} "
            f"include_thoughts={self.extra_params.get('include_thoughts')} "
            f"thinking_budget={self.extra_params.get('thinking_budget')} "
            f"thinking_level={self.extra_params.get('thinking_level')}"
        )

    @property
    def _client(self):
        """The SDK client, built on first use (see __init__ for why)."""
        if self._sdk_client is None:
            self._sdk_client = genai.Client(api_key=self.api_key)
        return self._sdk_client

    @_client.setter
    def _client(self, value) -> None:
        self._sdk_client = value

    async def chat(self, messages: List[ChatMessage], cancellation_token=None, *,
                   response_format: Optional[ResponseFormat] = None) -> str:
        """Simple chat without tools."""
        result = await self.chat_tools(messages, [], cancellation_token, response_format=response_format)
        return result["assistant"]["content"]

    def supports_streaming(self) -> bool:
        """Streaming unless the model's capabilities explicitly disable it."""
        if self.capabilities is not None:
            if isinstance(self.capabilities, dict):
                return self.capabilities.get("streaming", True)
            if hasattr(self.capabilities, "streaming"):
                return self.capabilities.streaming
        return True
