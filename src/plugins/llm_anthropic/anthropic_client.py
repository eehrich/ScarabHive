"""Claude over Anthropic's Messages API, or a server that speaks it."""
from __future__ import annotations

import asyncio
import os
from contextlib import aclosing
from typing import Any, AsyncIterator, Callable, Optional

import httpx

from agent_system.llm.models import ChatMessage
from agent_system.llm.structured_output import JSON_SCHEMA, ResponseFormat
from agent_system.llm.tls import httpx_verify
from agent_system.utils.reasoning_artifacts import BINDING_REFUSAL
from plugins.llm_common.api_keys import shown_url
from plugins.llm_common.attempts import Attempts
from plugins.llm_common.chat_client import EventChatClient
from plugins.llm_common.errors import status_of, typed_error
from plugins.llm_common.model_dialects import resolve_reasoning_details_mode, resolve_thinking_request_shape
from plugins.llm_common.request_end import RequestReport
from plugins.llm_common.streams import read_events
from plugins.llm_common.transport import open_answer

from . import thinking_layout
from .anthropic_answer import AnthropicAnswer
from .anthropic_payload import DEFAULT_THINKING_BUDGET, AnthropicPayload

#: Anthropic's own endpoint, without the version.
ANTHROPIC_URL = "https://api.anthropic.com"

#: The version of the API's format; it is no date to move along.
API_VERSION = "2023-06-01"


class AnthropicAsyncClient(AnthropicPayload, EventChatClient):
    """A Claude model as a chat client. What its fields mean is written at the model entry's
    (``config/models/llm.py``); *extra_params* holds the sampling settings."""

    PROVIDER = "anthropic"

    #: As ``output_config.format``. The API has no JSON mode without a schema.
    response_format_kinds = (JSON_SCHEMA,)

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: Optional[str] = None,
        context_window: int = 200000,
        request_timeout: float = 180,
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
        capabilities: Any = None,
        ssl_verify: Optional[bool] = None,
        **extra_params: Any,
    ) -> None:
        self.model = model
        self.model_name = model  # the token tracking reads it
        self.capabilities = capabilities
        self.api_key = api_key
        self.base_url = (base_url or os.getenv("ANTHROPIC_BASE_URL") or ANTHROPIC_URL).rstrip("/")
        self.context_window = context_window
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self.rate_limit_max_retries = rate_limit_max_retries
        self.max_tokens = max_tokens
        self.include_thinking = include_thinking
        self.thinking_budget = thinking_budget
        self.thinking_level = thinking_level
        self.enable_prompt_caching = enable_prompt_caching
        self.prompt_cache_mode = prompt_cache_mode
        self.prompt_cache_ttl = prompt_cache_ttl
        #: Whether that ttl goes out at all; build_client reads it for the cache's life.
        self.sends_anthropic_markers = bool(enable_prompt_caching)
        # keep_all: a tool round trip needs the blocks of the latest turn complete, and the earlier ones keep the
        # cached prefix as it was.
        self.reasoning_details_mode = resolve_reasoning_details_mode(
            reasoning_details_mode, model=model, default="keep_all")
        self.thinking_request_shape = resolve_thinking_request_shape(thinking_request_shape, model=model)
        self.extra_params = extra_params
        budget = thinking_budget or DEFAULT_THINKING_BUDGET
        if include_thinking and self.thinking_request_shape == "budget" and budget >= max_tokens:
            raise ValueError(f"model {model}: thinking budget {budget} must be below max_tokens {max_tokens} "
                             f"(set max_tokens or thinking_budget in the entry)")
        self._verify = httpx_verify(ssl_verify)
        self._timeout = httpx.Timeout(request_timeout, connect=30.0)
        self._headers = {"x-api-key": api_key, "anthropic-version": API_VERSION}

    async def _events(self, messages: list[ChatMessage], tools: list[dict], cancellation_token: Any,
                      status_scope: Any, response_format: Optional[ResponseFormat],
                      streaming: bool) -> AsyncIterator[dict[str, Any]]:
        def body() -> dict[str, Any]:
            # Streamed also for a caller that waits: a long answer then never looks like a dead connection.
            return {**self.request_body(messages, tools, response_format), "stream": True}

        async with RequestReport(self, self.PROVIDER, is_streaming=streaming, status_scope=status_scope) as report:
            attempts = _Attempts(self, report, cancellation_token, messages, body)
            # In a thread: attachments are read and encoded here.
            attempts.body = await asyncio.to_thread(body)
            await report.start(f"{shown_url(self.base_url)}/v1/messages", attempts.body)
            async with aclosing(attempts.run(
                    lambda: AnthropicAnswer(self.PROVIDER, self.model),
                    lambda answer: self._read(answer, attempts.body, cancellation_token))) as events:
                async for event in events:
                    yield event

    async def _read(self, answer: AnthropicAnswer, body: dict[str, Any],
                    cancellation_token: Any) -> AsyncIterator[dict[str, Any]]:
        """One attempt: fills *answer*, yields its deltas."""
        try:
            async with open_answer(f"{self.base_url}/v1/messages", cancellation_token, timeout=self._timeout,
                                   verify=self._verify, json=body, headers=self._headers) as response:
                async with aclosing(read_events(response, cancellation_token)) as events:
                    async for event in events:
                        for delta in answer.feed(event):
                            yield delta
                        if answer.over:  # not every server closes the connection behind the last event
                            break
        except Exception:
            if not answer.finish_reason:  # one that is complete stays an answer, whatever follows it
                raise
        answer.require_answer()


class _Attempts(Attempts):
    """The attempts of one request; *build* makes its body anew from *messages*, which are the session's own."""

    body: dict[str, Any]

    def __init__(self, client: AnthropicAsyncClient, report: RequestReport, cancellation_token: Any,
                 messages: list[ChatMessage], build: Callable[[], dict[str, Any]]) -> None:
        super().__init__(report, cancellation_token, retries=client.max_retries,
                         backoff=lambda number: 2.0 * 2 ** number, rate_limit_retries=client.rate_limit_max_retries,
                         rate_limit_wait=60.0)
        self._messages, self._build, self._healed = messages, build, False

    def typed(self, error: Exception) -> BaseException:
        # An account that is empty is refused like a wrong request; the next one would be, too: 402 blocks the model.
        if status_of(error) == 400 and "credit balance" in str(error).lower():
            return typed_error(error, provider=self.report.provider, model=self.report.client.model, status=402)
        return super().typed(error)

    async def after_error(self, error: Exception) -> None:
        said = str(error)
        if self._healed or BINDING_REFUSAL not in said.lower():
            return await super().after_error(error)
        # Thinking behind a history that was edited since is refused, in every later request as well: the block the
        # refusal names and all behind it leave the session, too.
        self._healed = True
        stripped = thinking_layout.strip_from_refused(self._messages, self.body["messages"], said)
        self.body = await asyncio.to_thread(self._build)
        await self.again(f"Refused, the thinking of {stripped} messages left out", 0.0, detail=said, counted=False)
