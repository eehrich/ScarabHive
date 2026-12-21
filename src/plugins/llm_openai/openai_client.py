"""OpenAI SDK client: Chat Completions and the realtime session.

Layout: this module holds the client, its request options, the developer-role rung and the
retry waits; ``openai_completions`` and ``openai_streaming`` run the two Chat Completions
paths, ``openai_realtime_calls`` the realtime one, ``openai_api`` the error readers they share.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
from typing import Any, Optional

import httpx

from agent_system.config.models import ModelCapabilitiesConfig
from agent_system.llm.message_roles import (
    DEVELOPER,
    NOTE_CLOSE,
    NOTE_OPEN,
    USER,
    as_note,
    conversation_opener,
    notes_that_ask,
    resolve_rung,
    rung_for_position,
)
from agent_system.llm.models import (
    ChatMessage,
    LLMClient,
    LLMConnectionError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMServerError,
)
from agent_system.llm.structured_output import JSON_OBJECT, JSON_SCHEMA, ResponseFormat
from agent_system.llm.tls import httpx_verify
from agent_system.utils.reasoning_artifacts import own_tool_call_signatures_only
from plugins.llm_common import openai_utils
from plugins.llm_common.network_errors import NETWORK_ERRORS, is_permanent_network_error
from plugins.llm_common.structured_output import chat_completions_response_format

from .openai_api import _is_quota, _rate_limit_hint, _status_of
from .openai_completions import OpenAICompletionsMixin
from .openai_realtime_calls import OpenAIRealtimeMixin
from .openai_streaming import OpenAIStreamingMixin


class OpenAIAsyncClient(
    OpenAICompletionsMixin, OpenAIStreamingMixin, OpenAIRealtimeMixin, LLMClient
):
    """Async client using OpenAI SDK.

    Can talk to:
      - OpenAI (default base)
      - OpenAI-compatible servers (e.g., Ollama) via base_url="http://host:port/v1"
    """

    #: Chat Completions carries both as ``response_format`` (the realtime session has no such
    #: field: supports_response_format says no there).
    response_format_kinds = (JSON_SCHEMA, JSON_OBJECT)

    def __init__(self, model: str, api_key: str, base_url: Optional[str] = None, default_extra: Optional[dict] = None, timeout: Optional[float] = None, *, max_attempts: int = 5, base_backoff: float = 2.0, min_backoff: float = 2.0, backoff_cap: float = 300.0, verify: Optional[bool] = None, context_window: Optional[int] = None, capabilities: Optional[ModelCapabilitiesConfig] = None, max_tokens: Optional[int] = None) -> None:
        try:
            from openai import AsyncOpenAI  # type: ignore
        except Exception as e:
            raise RuntimeError("openai package required for OpenAIAsyncClient") from e
        self._AsyncOpenAI = AsyncOpenAI
        # max_retries 0: the retries are this client's own (_retry_wait). The
        # SDK's two hidden ones multiplied them (5 attempts sent 15 requests on
        # a 429) and reached no hook and no status line.
        kwargs: dict = {"api_key": api_key, "max_retries": 0}
        if base_url:
            kwargs["base_url"] = base_url
        if timeout is not None:
            kwargs["timeout"] = timeout

        httpx_client = None
        if verify is not None:
            try:
                import httpx as _httpx
                httpx_client = _httpx.AsyncClient(verify=httpx_verify(verify), timeout=timeout)
            except Exception as e:
                logger = logging.getLogger(__name__)
                logger.warning(f"Failed to create custom httpx client for OpenAI, will use SDK default: {e}", exc_info=True)
                httpx_client = None

        if httpx_client is not None:
            try:
                import inspect
                params = inspect.signature(AsyncOpenAI).parameters
                supported = None
                for param in ("httpx_client", "http_client", "client"):
                    if param in params:
                        supported = param
                        break
                if supported:
                    _kwargs = dict(kwargs)
                    _kwargs[supported] = httpx_client
                    self._client = AsyncOpenAI(**_kwargs)
                else:
                    logger = logging.getLogger(__name__)
                    logger.debug("OpenAI AsyncClient does not support custom httpx_client parameter, falling back to default")
                    self._client = AsyncOpenAI(**kwargs)
            except Exception as e:
                logger = logging.getLogger(__name__)
                logger.warning(f"Failed to initialize OpenAI client with custom httpx_client: {e}", exc_info=True)
                self._client = AsyncOpenAI(**kwargs)
        else:
            self._client = AsyncOpenAI(**kwargs)

        try:
            _logger = logging.getLogger(__name__)
            _logger.debug("OpenAIAsyncClient initialized model=%s base_url=%s timeout=%s verify=%s custom_httpx=%s", model, kwargs.get('base_url'), timeout, verify, httpx_client is not None)
        except Exception as e:
            _logger = logging.getLogger(__name__)
            _logger.debug(f"Failed to log OpenAIAsyncClient initialization: {e}")

        self._retry_max_attempts = int(max_attempts)
        self._retry_base_backoff = float(base_backoff)
        self._retry_min_backoff = float(min_backoff)
        self._retry_backoff_cap = float(backoff_cap)
        self.model = model
        self.api_key = api_key  # Store for Realtime API
        self.provider = "openai"
        self.context_window = context_window
        self.max_tokens = max_tokens  # Limit output tokens (None = provider default)
        self._default_extra = default_extra or {}
        self._timeout = timeout
        self.capabilities = capabilities  # Pydantic model or None
        
        self._base_url = base_url or ""
        self._verify = verify  # the Realtime WebSocket needs it too

    def _apply_developer_rung(self, message_dicts: list) -> list:
        """Rewrite developer messages to the rung this endpoint takes.

        Chat Completions has the role -- "with o1 models and newer, `developer`
        messages replace the previous `system` messages" -- so nothing moves by
        default. The step exists because ``base_url`` can point this client at
        something else, and because a model entry must be able to lower it in
        one declared place rather than per call site.
        """
        rung = resolve_rung(getattr(self.capabilities, "developer_role", None),
                            ceiling=DEVELOPER, default=DEVELOPER,
                            route=f"the endpoint at {self._base_url or 'api.openai.com'}")
        # No early return on the developer rung: a note that asks (the last, and
        # later the one the model answered: notes_that_ask) rides the user rung
        # whatever the endpoint allows, because a request ending on
        # something that demands no answer gets none. The rule and its measurement
        # live in message_roles.rung_for_position; this route kept the early return
        # after the two openai_compat routes lost it, which is the argument for the
        # rule living in one place.
        asking = notes_that_ask(message_dicts)
        opener = conversation_opener(message_dicts)
        for d in message_dicts:
            # Fields that are ours, not the conversation's, dropped here for all three
            # serialisers -- after the opener above, which tells a wake from a note
            # by injected_by. One list, one place: each serialiser used to pop its
            # own, and the tool-calling path once sent injected_by to the API.
            # API fields only (openai_utils.CHAT_MESSAGE_FIELDS, the batch path's
            # list): the whole ChatMessage was dumped, so other routes' reasoning
            # carriers -- kept in the history across a model switch
            # (reasoning_artifacts.produced_by_another_model) -- and bookkeeping
            # such as timestamp and content_format reached this API. Another model's
            # tool-call signatures go first, while reasoning_model still says whose.
            own_tool_call_signatures_only(d, d, self.model)
            for key in [k for k in d if k not in openai_utils.CHAT_MESSAGE_FIELDS]:
                d.pop(key)
            if d.get("role") != DEVELOPER:
                continue
            content = d.get("content")
            target = rung_for_position(rung, last=id(d) in asking, opens=d is opener)
            if target != USER:
                d["role"] = target
                continue
            d["role"] = USER
            if isinstance(content, list):
                d["content"] = [{"type": "text", "text": NOTE_OPEN}, *content,
                                {"type": "text", "text": NOTE_CLOSE}]
            else:
                d["content"] = as_note(content if isinstance(content, str) else "")
        return message_dicts

    def _create_multimodal_injection(self, tool_msg: ChatMessage, supports_audio: Optional[bool] = None) -> Optional[dict]:
        """Create injected user message for multimodal tool content.

        Delegates to the central utility function in multimodal_tool_content.py.
        ``supports_audio`` overrides the capability: the Realtime path sends no
        audio input, so the model gets the "not supported" note instead.
        """
        from agent_system.utils.multimodal_tool_content import (
            check_vision_support,
            create_multimodal_injection,
        )
        
        # Check if model supports audio input
        if supports_audio is None:
            supports_audio = bool(self.capabilities and getattr(self.capabilities, 'audio_input', False))
        
        return create_multimodal_injection(
            tool_msg=tool_msg,
            supports_vision=check_vision_support(self.capabilities),
            model_name=self.model,
            supports_audio=supports_audio
        )

    def _retry_wait(self, error: Exception, attempt: int) -> Optional[tuple[str, float]]:
        """``(label, seconds)`` when *error* is worth another attempt, else None.

        The one retry schedule of both paths: a rate limit, a 5xx, a connection
        that failed or dropped. The SDK's own retries are off (see __init__).
        """
        from openai import APIConnectionError

        status = _status_of(error)
        backoff = max(self._retry_min_backoff,
                      min(self._retry_backoff_cap, self._retry_base_backoff * (2 ** (attempt - 1))))
        if status == 429:
            hint = _rate_limit_hint(error)
            if _is_quota(str(error)) or (hint and hint > self._retry_backoff_cap):
                # No wait helps a spent quota, and one past the cap is not slept
                # here: the server blocks the model for it and falls back.
                return None
            return "Rate limit (429)", (max(hint, backoff) if hint else backoff + random.random() * 0.5)  # noqa: S311 -- jitter, order or load spread, not a secret
        if status is not None and status >= 500:
            return f"Server error ({status})", backoff
        if status is None and isinstance(error, (APIConnectionError, *NETWORK_ERRORS)) \
                and not is_permanent_network_error(error):
            return f"Network error: {error}", backoff
        return None

    def _final_error(self, error: Exception, attempt: int,
                     rate_limit_waits: int = 0) -> Optional[Exception]:
        """What a failure no retry covers reaches the agent server as.

        The types its fallback chain reads: a rate limit blocks the model, a
        5xx and a lost connection switch profile, and any other status is the
        ``httpx.HTTPStatusError`` that switches profile (and blocks a dead key
        or model). None: not a provider failure, the caller's error dict.
        """
        from openai import APIConnectionError

        status = _status_of(error)
        text = str(error)
        if status == 429:
            retry = self._retry_wait(error, attempt)
            wait = retry[1] if retry else _rate_limit_hint(error)
            if _is_quota(text):
                return LLMQuotaExhaustedError(f"Quota exhausted: {text}", provider="openai",
                                              model=self.model, retry_after=wait)
            return LLMRateLimitError(f"Rate limit exceeded: {text}", provider="openai",
                                     model=self.model, retry_after=wait,
                                     retried=rate_limit_waits > 0)
        if status is not None and status >= 500:
            return LLMServerError(f"HTTP {status}: {text}", provider="openai", model=self.model, status_code=status)
        if status is not None:
            if isinstance(error, httpx.HTTPStatusError):
                return error
            response = error.response  # type: ignore[attr-defined]  # an APIStatusError
            return httpx.HTTPStatusError(f"HTTP {status}: {text}", request=response.request, response=response)
        if isinstance(error, (APIConnectionError, *NETWORK_ERRORS)):
            return LLMConnectionError(f"Network/protocol error: {text}", provider="openai", model=self.model)
        return None

    async def chat(self, messages: list[ChatMessage], cancellation_token=None, *,
                   response_format: Optional[ResponseFormat] = None) -> str:
        # Before anything is sent: a format this route cannot carry is the caller's
        # mistake, not the provider's.
        self._require_response_format(response_format)
        if self.get_api_type() == 'realtime':
            # Not served on /v1/chat/completions.
            result = await self._chat_tools_realtime(messages, [], cancellation_token)
        else:
            # The tool path without tools: one retry loop, one pair of hook reports.
            # chat() had its own copy of the loop and reported to no hook at all.
            result = await self._chat_tools_chat_completions(messages, [], cancellation_token,
                                                             response_format=response_format)
        error = result["assistant"].get("error")
        if error:
            return json.dumps({"_llm_error": {"error": True, "message": error.get("message")}}, ensure_ascii=False)
        return result["assistant"].get("content") or ""

    async def chat_tools(self, messages: list[ChatMessage], tools: list[dict], cancellation_token=None, status_scope=None,
                         *, response_format: Optional[ResponseFormat] = None) -> dict:
        """Dispatch to appropriate API based on model capabilities.

        Routes to either Chat Completions API or Realtime API based on
        the model's default_api_type capability.
        """
        self._require_response_format(response_format)
        api_type = self.get_api_type()

        if api_type == 'realtime':
            return await self._chat_tools_realtime(messages, tools, cancellation_token)
        else:
            return await self._chat_tools_chat_completions(messages, tools, cancellation_token, status_scope,
                                                           response_format=response_format)

    async def _request_opts(self, messages: list[ChatMessage], tools: list[dict],
                            response_format: Optional[ResponseFormat], **head: Any) -> dict:
        """The Chat Completions request body, streaming or not (*head* follows the messages)."""
        logger = logging.getLogger(__name__)
        # NOTE: model_dump() is CPU-intensive for large messages, run in thread pool
        def _serialize_messages() -> list[dict]:
            result = []
            injections = openai_utils.ToolRunInjections()
            for m in messages:
                # Use model_dump() to properly serialize nested Pydantic models
                d = m.model_dump(exclude_none=True, mode='json')
                # Remove multimodal_content from serialized dict - it's processed separately
                d.pop('multimodal_content', None)
                # Kept for us, not for the API — see chat() above.
                d.pop('reasoning_content', None)

                # Filter out audio content from user messages - OpenAI Chat Completions
                # Normalize content for OpenAI API
                if isinstance(d.get('content'), list):
                    d['content'] = openai_utils.normalize_content_list(d['content'])
                    if not d['content']:
                        d['content'] = ""
                
                injections.add(result, d)

                # OpenAI doesn't support native multimodal tool responses: the
                # content follows the run of tool messages as a user message
                if m.role == "tool" and m.multimodal_content:
                    injection = self._create_multimodal_injection(m)
                    if injection:
                        injections.hold(injection)
            injections.flush(result)
            return self._apply_developer_rung(result)
        
        msgs = await asyncio.to_thread(_serialize_messages)

        normalized_tools: list[dict] = []
        for idx, t in enumerate(tools):
            if not isinstance(t, dict):
                logger.warning("Skipping non-dict tool schema at index %d: %r", idx, t)
                continue
            tool_obj = dict(t)
            if "type" not in tool_obj:
                tool_obj["type"] = "function"
            if tool_obj.get("type") == "function" and "function" not in tool_obj:
                fn_fields = {k: tool_obj.get(k) for k in ("name", "description", "parameters") if k in tool_obj}
                if fn_fields:
                    for k in list(fn_fields.keys()):
                        tool_obj.pop(k, None)
                    tool_obj["function"] = fn_fields
            fn = tool_obj.get("function") if tool_obj.get("type") == "function" else None
            if tool_obj.get("type") == "function" and (not isinstance(fn, dict) or not fn.get("name")):
                logger.warning("Tool schema at index %d missing function.name; skipping: %r", idx, tool_obj)
                continue
            normalized_tools.append(tool_obj)
        if len(normalized_tools) != len(tools):
            logger.debug("Normalized tool schemas: input=%d, output=%d", len(tools), len(normalized_tools))
        opts = {"model": self.model, "messages": msgs, **head}
        # Only include tools if we have at least one tool (some providers reject empty arrays)
        if normalized_tools:
            opts["tools"] = normalized_tools
            opts["tool_choice"] = "auto"
        opts.update(self._default_extra)
        if response_format is not None:
            opts["response_format"] = chat_completions_response_format(response_format)
        if self.max_tokens:
            opts["max_tokens"] = self.max_tokens
        return opts

    async def chat_tools_streaming(self, messages: list[ChatMessage], tools: list[dict], cancellation_token=None, status_scope=None,
                                   *, response_format: Optional[ResponseFormat] = None):
        """Dispatch streaming to appropriate API based on model capabilities."""
        self._require_response_format(response_format)
        api_type = self.get_api_type()

        if api_type == 'realtime':
            inner = self._chat_tools_streaming_realtime(messages, tools, cancellation_token)
        else:
            inner = self._chat_tools_streaming_chat_completions(messages, tools, cancellation_token, status_scope,
                                                                response_format=response_format)
        # aclosing: a caller that stops reading closes this generator, and the
        # request underneath must close with it -- not whenever the garbage
        # collector gets to it -- so its end is reported while it matters.
        async with contextlib.aclosing(inner) as stream:
            async for event in stream:
                yield event

    def supports_response_format(self, response_format: Any) -> bool:
        """As every client -- except on the realtime session, which has no such field."""
        return self.get_api_type() != 'realtime' and super().supports_response_format(response_format)

    def supports_streaming(self) -> bool:
        """Check if this client supports streaming based on model capabilities."""
        # Check if capabilities explicitly disable streaming
        if self.capabilities and hasattr(self.capabilities, 'streaming'):
            return self.capabilities.streaming
        return True  # Default to True if capabilities not set

    def get_api_type(self) -> str:
        """Get the API type this client will use based on capabilities.

        Returns:
            API type string: 'chat_completions', 'assistants', or 'realtime'

        Raises:
            NotImplementedError: If 'assistants' API type is configured
        """
        if not self.capabilities:
            return 'chat_completions'

        # Access Pydantic model attribute
        if not hasattr(self.capabilities, 'default_api_type') or not self.capabilities.default_api_type:
            return 'chat_completions'

        api_type = self.capabilities.default_api_type

        # Extract value from enum if it's an enum
        if hasattr(api_type, 'value'):
            api_type = api_type.value
        else:
            api_type = str(api_type)

        # Validate that Assistants API is not used
        if api_type == 'assistants':
            raise NotImplementedError(
                "Assistants API is not implemented. "
                "The AgentSystem already provides its own session management and state handling. "
                "Please use 'chat_completions' (default) or 'realtime' API instead. "
                f"Current model: {self.model}"
            )

        return api_type

    def supports_api_type(self, api_type: str) -> bool:
        """Check if this client supports a specific API type.

        Args:
            api_type: API type to check ('chat_completions', 'assistants', 'realtime')

        Returns:
            True if the API type is supported
        """
        if not self.capabilities:
            return api_type == 'chat_completions'  # Default only supports chat

        # Check if supported_api_types list exists in Pydantic model
        if not hasattr(self.capabilities, 'supported_api_types') or not self.capabilities.supported_api_types:
            return api_type == 'chat_completions'

        # supported_api_types is List[str] in Pydantic model
        return api_type in self.capabilities.supported_api_types
