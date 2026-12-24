"""OpenAI's SDK as a chat client: Chat Completions, streamed or whole, and the realtime session.

``openai_request`` builds the request body, ``openai_realtime`` runs the realtime session; what an answer holds
and which failure is worth another attempt is the same for every client (``llm_common``).
"""
from __future__ import annotations

import contextlib
from contextlib import aclosing
from typing import Any, AsyncIterator, Optional

import httpx
import openai

from agent_system.config.models import ModelCapabilitiesConfig
from agent_system.llm.models import ChatMessage, LLMClient
from agent_system.llm.retry_utils import execute_with_cancellation
from agent_system.llm.structured_output import JSON_OBJECT, JSON_SCHEMA, ResponseFormat
from agent_system.llm.tls import httpx_verify
from plugins.llm_common.answers import answer_text
from plugins.llm_common.api_keys import targets_openai
from plugins.llm_common.attempts import Attempts
from plugins.llm_common.chat_completions import ChatCompletionsAnswer
from plugins.llm_common.request_end import RequestReport

from .openai_realtime import OpenAIRealtimeMixin, RealtimeAnswer
from .openai_request import OpenAIRequestMixin


class OpenAIAsyncClient(OpenAIRequestMixin, OpenAIRealtimeMixin, LLMClient):
    """OpenAI, or an endpoint of the same format named by *base_url*, over the ``openai`` SDK."""

    #: Chat Completions carries both as ``response_format``; the realtime session has no such field.
    response_format_kinds = (JSON_SCHEMA, JSON_OBJECT)

    def __init__(self, model: str, api_key: str, base_url: Optional[str] = None, default_extra: Optional[dict] = None,
                 timeout: Optional[float] = None, *, max_attempts: int = 5, base_backoff: float = 2.0,
                 min_backoff: float = 2.0, backoff_cap: float = 300.0, verify: Optional[bool] = None,
                 context_window: Optional[int] = None, capabilities: Optional[ModelCapabilitiesConfig] = None,
                 max_tokens: Optional[int] = None) -> None:
        self.model = model
        self.provider = "openai"
        self.api_key = api_key
        self.context_window = context_window
        self.capabilities = capabilities
        self.max_tokens = max_tokens
        self._base_url = base_url or ""
        self._default_extra = default_extra or {}
        self._verify = verify
        #: The longest wait for the answer, or between two pieces of a stream.
        self._read_timeout = (timeout if isinstance(timeout, (int, float)) else getattr(timeout, "read", None)) or 60.0
        self._max_attempts = int(max_attempts)
        self._backoff = lambda number: max(min_backoff, min(backoff_cap, base_backoff * 2 ** number))
        # max_retries=0: the attempts are this client's own, which the hooks and the status line see.
        self._client = openai.AsyncOpenAI(
            api_key=api_key, base_url=base_url or None, max_retries=0,
            **({} if timeout is None else {"timeout": timeout}),
            **({} if verify is None else {
                "http_client": httpx.AsyncClient(verify=httpx_verify(verify), timeout=timeout)}))
        if not targets_openai(base_url):  # the SDK takes them from the environment, for whichever host
            self._client.organization = self._client.project = None

    async def close(self) -> None:
        await self._client.close()

    async def chat(self, messages: list[ChatMessage], cancellation_token=None, *,
                   response_format: Optional[ResponseFormat] = None) -> str:
        """The answer's text; an answer that is none raises."""
        result = await self.chat_tools(messages, [], cancellation_token, response_format=response_format)
        return answer_text(result, provider="openai", model=self.model)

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
                                         streaming=True)) as events:
            async for event in events:
                yield event

    async def _events(self, messages, tools, cancellation_token, status_scope, response_format,
                      streaming: bool) -> AsyncIterator[dict[str, Any]]:
        self._require_response_format(response_format)
        realtime = self.get_api_type() == "realtime"
        body = await (self._realtime_body(messages, tools) if realtime
                      else self._request_body(messages, tools, response_format, streaming))
        async with RequestReport(self, "openai", is_streaming=streaming, status_scope=status_scope) as report:
            await report.start(self._base_url, body)
            attempts = Attempts(report, cancellation_token, retries=self._max_attempts - 1, backoff=self._backoff,
                                repeat_timeouts=not realtime,  # its silence is the whole request_timeout
                                connection_errors=(openai.APIConnectionError, *self.realtime_connection_errors))
            if realtime:
                run = attempts.run(RealtimeAnswer, lambda answer: self._read_realtime(answer, body, cancellation_token))
            else:
                run = attempts.run(lambda: ChatCompletionsAnswer("openai", self.model),
                                   lambda answer: self._read(answer, body, cancellation_token))
            async with aclosing(run) as events:
                async for event in events:
                    yield event

    async def _read(self, answer: ChatCompletionsAnswer, body: dict[str, Any],
                    cancellation_token) -> AsyncIterator[dict[str, Any]]:
        async with self._open(body, cancellation_token) as response, aclosing(
                answer.read(response, cancellation_token, self._read_timeout)) as deltas:
            async for delta in deltas:
                yield delta

    @contextlib.asynccontextmanager
    async def _open(self, body: dict[str, Any], cancellation_token) -> AsyncIterator[httpx.Response]:
        """The answer as it comes over the wire: the SDK's own objects drop what it does not know."""
        call = self._client.chat.completions.with_streaming_response.create(**body)
        try:
            yield (await execute_with_cancellation(call.__aenter__(), cancellation_token)).http_response
        finally:
            await call.__aexit__(None, None, None)  # also where the cancel came with the answer

    def supports_response_format(self, response_format: Any) -> bool:
        """As every client -- except on the realtime session, which has no such field."""
        return self.get_api_type() != "realtime" and super().supports_response_format(response_format)

    def get_api_type(self) -> str:
        """``chat_completions`` or ``realtime``, as the entry's ``capabilities.default_api_type`` says."""
        api_type = getattr(self.capabilities, "default_api_type", None) or "chat_completions"
        api_type = getattr(api_type, "value", api_type)
        if api_type == "assistants":
            raise NotImplementedError(f"There is no client for the Assistants API: sessions and their state are the "
                                      f"agent system's own. Use chat_completions or realtime (model {self.model}).")
        return api_type

    def supports_api_type(self, api_type: str) -> bool:
        return api_type in (getattr(self.capabilities, "supported_api_types", None) or ("chat_completions",))
