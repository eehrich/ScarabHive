"""What the two Gemini chat clients share: the request in the REST shape, its attempts, and what becomes of the answer.

They differ in how a request travels: over plain httpx (``gemini_client``) or through Google's SDK (``gemini_sdk_client``).
"""
from __future__ import annotations

import asyncio
from contextlib import aclosing
from typing import Any, AsyncIterator, Optional

from agent_system.llm.models import ChatMessage, LLMClient
from agent_system.llm.structured_output import JSON_OBJECT, JSON_SCHEMA, ResponseFormat
from agent_system.utils.fields import field_of
from plugins.llm_common.answers import answer_text
from plugins.llm_common.request_end import RequestReport

from .gemini_answer import GeminiAnswer
from .gemini_attempts import GeminiAttempts
from .gemini_rest import DEFAULT_BASE_URL
from .gemini_thinking import build_thinking_config, response_format_fields
from .gemini_utils import convert_openai_tools_to_gemini, prepare_messages_for_gemini


class GeminiChat(LLMClient):
    """A Gemini model as a chat client. What its fields mean is written at the model entry's (``config/models/llm.py``);
    *extra_params* holds the temperature."""

    #: The name of the route in reports and errors.
    PROVIDER = ""

    #: ``responseMimeType``, with ``responseJsonSchema`` for a schema. Gemini 3 takes one beside function
    #: declarations, earlier models refuse it: the entry's ``capabilities.structured_output`` says so.
    response_format_kinds = (JSON_SCHEMA, JSON_OBJECT)

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: Optional[str] = DEFAULT_BASE_URL,
        context_window: int = 200000,
        request_timeout: float = 180,
        ssl_verify: bool | str = True,
        httpx_timeouts: Optional[dict[str, float]] = None,
        max_retries: int = 3,
        rate_limit_max_retries: int = 2,
        parallel_tool_calls: bool = True,  # not sent: Gemini has no such switch
        include_thoughts: Optional[bool] = None,
        thinking_budget: Optional[int] = None,
        thinking_level: Optional[str] = None,
        max_tokens: Optional[int] = None,
        safety_settings: Optional[dict[str, str]] = None,
        capabilities: Any = None,
        **extra_params: Any,
    ) -> None:
        self.model = model
        self.model_name = model  # the token tracking reads it
        self.api_key = api_key
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.verify = ssl_verify
        self.context_window = context_window
        #: The longest wait for the answer, and between two pieces of a stream.
        self.read_timeout = float((httpx_timeouts or {}).get("read") or request_timeout)
        self.max_retries = max_retries
        self.rate_limit_max_retries = rate_limit_max_retries
        self.max_tokens = max_tokens
        self.safety_settings = safety_settings
        self.capabilities = capabilities
        thinking = {"include_thoughts": include_thoughts, "thinking_budget": thinking_budget,
                    "thinking_level": thinking_level}
        self.extra_params = {**extra_params, **{name: value for name, value in thinking.items() if value is not None}}

    async def chat(self, messages: list[ChatMessage], cancellation_token=None, *,
                   response_format: Optional[ResponseFormat] = None) -> str:
        """The answer's text; an answer that is none raises."""
        result = await self.chat_tools(messages, [], cancellation_token, response_format=response_format)
        return answer_text(result, provider=self.PROVIDER, model=self.model)

    async def chat_tools(self, messages: list[ChatMessage], tools: list[dict], cancellation_token=None,
                         status_scope=None, *, response_format: Optional[ResponseFormat] = None) -> dict[str, Any]:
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
        """The deltas of a request, when it is streamed, and its ``final``."""
        self._require_response_format(response_format)
        # In a thread: attachments are read and encoded here.
        body = await asyncio.to_thread(self.request_body, messages, tools, response_format)
        async with RequestReport(self, self.PROVIDER, is_streaming=streaming, status_scope=status_scope) as report:
            await report.start(self._shown_url(streaming), body)
            attempts = GeminiAttempts(self, report, cancellation_token, body)
            async with aclosing(attempts.run(
                    lambda: GeminiAnswer(streaming),
                    lambda answer: self._read(answer, attempts.body(), cancellation_token, streaming))) as events:
                async for event in events:
                    yield event

    def request_body(self, messages: list[ChatMessage], tools: list[dict],
                     response_format: Optional[ResponseFormat] = None) -> dict[str, Any]:
        """The body of ``generateContent`` for the first attempt."""
        system_instruction, contents = prepare_messages_for_gemini(
            messages, tools, developer_role=field_of(self.capabilities, "developer_role"), model=self.model)
        # Sampling only where the entry sets it: Google ignores it since Gemini 3.6 Flash, and later models refuse it.
        config = {name: value for name, value in (("temperature", self.extra_params.get("temperature")),
                                                  ("maxOutputTokens", self.max_tokens)) if value is not None}
        if thinking := build_thinking_config(*map(self.extra_params.get, (
                "include_thoughts", "thinking_budget", "thinking_level"))):
            config["thinkingConfig"] = thinking
        if response_format is not None:
            config.update(response_format_fields(response_format))
        body: dict[str, Any] = {"contents": contents, "generationConfig": config}
        if system_instruction:
            body["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        if declarations := convert_openai_tools_to_gemini(tools):
            body["tools"] = [{"functionDeclarations": declarations}]
        if self.safety_settings:
            body["safetySettings"] = [{"category": category, "threshold": threshold}
                                      for category, threshold in self.safety_settings.items()]
        return body

    async def _read(self, answer: GeminiAnswer, body: dict[str, Any], cancellation_token,
                    streaming: bool) -> AsyncIterator[dict[str, Any]]:
        """One attempt: fills *answer*, yields its deltas."""
        try:
            async with aclosing(self._pieces(body, cancellation_token, streaming)) as pieces:
                async for piece in pieces:
                    for delta in answer.feed(piece):
                        yield delta
        except Exception:
            if not answer.finish_reason:  # one that is complete stays an answer, whatever follows it
                raise
        answer.require_answer(self.PROVIDER, self.model)

    def _shown_url(self, streaming: bool) -> str:
        """Where a request goes, for the reports."""
        raise NotImplementedError

    def _pieces(self, body: dict[str, Any], cancellation_token, streaming: bool) -> AsyncIterator[dict[str, Any]]:
        """Send *body*; the answer, or each chunk of a streamed one, in the REST shape."""
        raise NotImplementedError
