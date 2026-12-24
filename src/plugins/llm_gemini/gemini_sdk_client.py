"""Gemini through Google's ``google-genai`` SDK: the client, its two request paths and its waits.

``gemini_answer`` reads what an answer holds, ``gemini_attempts`` decides on another attempt,
``gemini_sdk_convert`` builds the SDK's types.
"""
from __future__ import annotations

import asyncio
import importlib
import importlib.util
import logging
import os
from contextlib import aclosing
from typing import Any, AsyncGenerator, Awaitable, Dict, List, Optional

from agent_system.llm.models import ChatMessage, LLMClient
from agent_system.llm.structured_output import JSON_OBJECT, JSON_SCHEMA, ResponseFormat
from plugins.llm_common.answers import answer_text
from plugins.llm_common.cancellation import await_call
from plugins.llm_common.request_end import RequestReport
from plugins.llm_common.streams import StreamWatch

from .gemini_answer import GeminiAnswer
from .gemini_attempts import Attempts
from .gemini_rest import DEFAULT_BASE_URL
from .gemini_sdk_common import genai, rest_shape, sdk_options
from .gemini_sdk_convert import GeminiSDKConvertMixin
from .gemini_tool_filter import extract_available_tool_names, filter_unavailable_tool_calls

logger = logging.getLogger(__name__)

#: How many chunks may have arrived unread when a stream is given up.
_MAX_UNREAD = 1000


class GeminiSDKClient(GeminiSDKConvertMixin, LLMClient):
    """Gemini over the official SDK."""

    #: GenerateContentConfig.response_mime_type (+ response_json_schema), the SDK names of
    #: the REST client's fields; the same capability decides (see GeminiClient).
    response_format_kinds = (JSON_SCHEMA, JSON_OBJECT)

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        context_window: int = 200000,
        request_timeout: int = 180,
        ssl_verify: bool | str = True,
        httpx_timeouts: dict | None = None,
        max_retries: int = 3,
        rate_limit_max_retries: int = 2,
        parallel_tool_calls: bool = True,
        include_thoughts: bool | None = None,
        thinking_budget: int | None = None,
        thinking_level: str | None = None,
        safety_settings: dict[str, str] | None = None,
        capabilities=None,
        **extra_params
    ):
        """
        Args:
            request_timeout: Read timeout in seconds unless httpx_timeouts names one
            httpx_timeouts: Only "read" is used; the SDK's connections are its own
            parallel_tool_calls: Ignored: Gemini has no such switch
            thinking_budget: Token budget for thinking (Gemini 2.5 models)
            thinking_level: minimal, low, medium, high (Gemini 3 models)
            safety_settings: {HarmCategory: HarmBlockThreshold}
            **extra_params: Generation parameters (temperature, max_tokens)
        """
        self.model = model
        self.model_name = model  # For token tracking compatibility
        # A parameter of its own: **extra_params feeds the generation config.
        self.capabilities = capabilities
        self.api_key = api_key
        self.base_url = base_url
        self.verify = ssl_verify
        self.context_window = context_window
        self.request_timeout = request_timeout
        #: The longest wait for the answer (not streamed) or between two pieces of a stream.
        self.read_timeout = float((httpx_timeouts or {}).get("read") or request_timeout)
        self.max_retries = max_retries
        self.rate_limit_max_retries = rate_limit_max_retries
        self.safety_settings = safety_settings
        thinking = {"include_thoughts": include_thoughts, "thinking_budget": thinking_budget,
                    "thinking_level": thinking_level}
        self.extra_params = {**extra_params, **{name: value for name, value in thinking.items() if value is not None}}

        # The SDK itself is imported on the first call. What makes that call fail for good is found here,
        # where Agent.__init__ turns it into the warning at start-up: a missing package, a missing key.
        if importlib.util.find_spec("google.genai") is None:
            raise ImportError("google-genai is not installed (provider gemini_sdk needs it)")
        if not self.api_key and not any(os.environ.get(name) for name in
                                        ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI")):
            raise ValueError("gemini_sdk needs an api_key: none configured, and none of "
                             "GOOGLE_API_KEY / GEMINI_API_KEY / GOOGLE_GENAI_USE_VERTEXAI is set")
        self._sdk_client = None

    @property
    def _client(self):
        """The SDK client, built on first use."""
        if self._sdk_client is None:
            self._sdk_client = genai.Client(api_key=self.api_key,
                                            http_options=sdk_options(self.base_url, self.verify))
        return self._sdk_client

    @_client.setter
    def _client(self, value) -> None:
        self._sdk_client = value

    async def chat(self, messages: List[ChatMessage], cancellation_token=None, *,
                   response_format: Optional[ResponseFormat] = None) -> str:
        """The answer's text; an answer that is none raises."""
        result = await self.chat_tools(messages, [], cancellation_token, response_format=response_format)
        return answer_text(result, provider="gemini_sdk", model=self.model)

    async def chat_tools(self, messages: List[ChatMessage], tools: List[Dict], cancellation_token=None,
                         status_scope=None, *, response_format: Optional[ResponseFormat] = None) -> Dict[str, Any]:
        self._require_response_format(response_format)
        async with RequestReport(self, "gemini_sdk", is_streaming=False, status_scope=status_scope) as report:
            attempts, request = await self._start(report, messages, tools, cancellation_token, response_format)
            while True:
                attempts.begin()
                answer, arguments = GeminiAnswer(streamed=False), request()
                try:
                    answer.feed(rest_shape(await self._cancellable_request(
                        self._client.aio.models.generate_content(**arguments), cancellation_token)))
                except Exception as error:
                    await attempts.after_error(error)
                    continue
                if not await attempts.after_answer(answer):
                    return await attempts.finish(answer)

    async def chat_tools_streaming(self, messages: List[ChatMessage], tools: List[Dict], cancellation_token=None,
                                   status_scope=None, *, response_format: Optional[ResponseFormat] = None,
                                   ) -> AsyncGenerator[Dict[str, Any], None]:
        self._require_response_format(response_format)
        async with RequestReport(self, "gemini_sdk", is_streaming=True, status_scope=status_scope) as report:
            # aclosing: a caller that stops reading closes the request with it
            async with aclosing(self._stream(report, messages, tools, cancellation_token, response_format)) as stream:
                async for chunk in stream:
                    yield chunk

    async def _stream(self, report: RequestReport, messages, tools, cancellation_token,
                      response_format) -> AsyncGenerator[Dict[str, Any], None]:
        attempts, request = await self._start(report, messages, tools, cancellation_token, response_format)
        shown = False  # whether the caller has deltas of an attempt that came to nothing
        while True:
            attempts.begin()
            if shown:
                shown = False
                yield {"type": "stream_restart"}
            answer, arguments = GeminiAnswer(streamed=True), request()
            try:
                async with aclosing(self._cancellable_stream(
                        self._client.aio.models.generate_content_stream(**arguments), cancellation_token)) as chunks:
                    async for chunk in chunks:
                        deltas = answer.feed(rest_shape(chunk))
                        report.usage = answer.usage
                        for delta in deltas:
                            shown = True
                            yield delta
            except Exception as error:
                # A complete answer stays one, whatever follows it.
                if not answer.finish_reason:
                    report.usage = None
                    await attempts.after_error(error)
                    continue
            if await attempts.after_answer(answer):
                report.usage = None
                continue
            yield {"type": "final", **await attempts.finish(answer)}
            return

    async def _start(self, report: RequestReport, messages, tools, cancellation_token, response_format):
        """``(attempts, the arguments of the SDK call for the attempt due)``, the request reported as started."""
        # A call in the history whose tool the request does not offer ends in UNEXPECTED_TOOL_CALL.
        messages = filter_unavailable_tool_calls(messages, extract_available_tool_names(tools))
        # In a thread: attachments are read and encoded here.
        system_instruction, contents = await asyncio.to_thread(self._convert_messages_to_sdk, messages)
        sdk_tools = self._convert_tools_to_sdk(tools)
        await report.start("", {"contents_count": len(contents), "has_tools": sdk_tools is not None,
                                "has_system": system_instruction is not None})
        attempts = Attempts(self, report, cancellation_token, has_tools=sdk_tools is not None)

        def request() -> dict[str, Any]:
            return {"model": self.model, "contents": contents, "config": self._build_generation_config(
                system_instruction, sdk_tools, attempts.thinking(), attempts.force_call, response_format)}
        return attempts, request

    async def _cancellable_request(self, call: Awaitable[Any], cancellation_token) -> Any:
        """The result of an SDK *call*, for at most the read timeout; a cancel ends the wait at once."""
        try:
            return await asyncio.wait_for(await_call(asyncio.ensure_future(call), cancellation_token),
                                          self.read_timeout)
        except TimeoutError:
            raise TimeoutError(f"No answer within {self.read_timeout:g}s") from None

    async def _cancellable_stream(self, call: Awaitable[Any], cancellation_token) -> AsyncGenerator[Any, None]:
        """The chunks of a streamed SDK *call*, none more than the read timeout after the one before."""
        chunks = await self._cancellable_request(call, cancellation_token)
        try:
            with StreamWatch(cancellation_token) as watch:
                while True:
                    try:
                        chunk = await watch.next(chunks, self.read_timeout)
                    except StopAsyncIteration:
                        return
                    yield chunk
        finally:
            await _hang_up(chunks)

    def supports_streaming(self) -> bool:
        """Streaming unless the model's capabilities explicitly disable it."""
        if isinstance(self.capabilities, dict):
            return self.capabilities.get("streaming", True)
        return getattr(self.capabilities, "streaming", True)


async def _hang_up(chunks: Any) -> None:
    """Close the connection under *chunks*, the SDK's stream, unless it has ended.

    ``aclose()`` ends the outermost of the SDK's nested generators; the one that holds the connection stays
    until the garbage collector comes. A read that is cancelled ends them all.
    """
    for _ in range(_MAX_UNREAD):
        read = asyncio.ensure_future(chunks.__anext__())
        await asyncio.sleep(0)  # it takes a chunk that is there, or waits for the network
        read.cancel()
        await asyncio.wait({read})
        if read.cancelled() or read.exception() is not None:
            return
