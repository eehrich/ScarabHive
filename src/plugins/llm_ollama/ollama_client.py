"""Ollama's native API (``/api/chat``): the messages it takes, and the requests with their repeats."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import Any, AsyncGenerator, Optional

import httpx

from agent_system.config.models import ModelCapabilitiesConfig
from agent_system.llm.cache_key import strip_cache_breakpoints
from agent_system.llm.message_roles import (
    DEVELOPER, NOTE_CLOSE, NOTE_OPEN, SYSTEM, USER, conversation_opener, developer_turn,
    notes_that_ask, resolve_rung, rung_for_position,
)
from agent_system.llm.models import ChatMessage, LLMClient
from agent_system.llm.structured_output import JSON_OBJECT, JSON_SCHEMA, ResponseFormat
from agent_system.llm.tls import httpx_verify
from agent_system.utils.json_utils import repair_json
from plugins.llm_common.answers import answer_text
from plugins.llm_common.attempts import Attempts
from plugins.llm_common.cancellation import await_call
from plugins.llm_common.model_dialects import (
    reasoning_replay_flags, resolve_reasoning_details_mode,
)
from plugins.llm_common.openai_utils import ToolRunInjections
from plugins.llm_common.request_end import RequestReport
from plugins.llm_common.streams import open_stream, read_lines

from . import ollama_utils
from .ollama_answer import OllamaAnswer

logger = logging.getLogger(__name__)


class _Attempts(Attempts):
    def reported(self, answer: OllamaAnswer) -> dict[str, Any]:
        return {} if self.report.is_streaming else {"response_data": answer.data}


class OllamaNativeAsyncClient(LLMClient):
    """Ollama over ``/api/chat``, which takes per-request options such as num_ctx."""

    #: /api/chat ``format``: "json" or a JSON schema; the model entry says whether the model
    #: holds to it (capabilities.structured_output).
    response_format_kinds = (JSON_SCHEMA, JSON_OBJECT)

    #: Repeats after a 5xx or a dropped connection, and the first wait (doubling: 1, 2, 4 s).
    max_retries = 3
    retry_backoff = 1.0

    def __init__(self, model: str, base_url: Optional[str] = None, options: Optional[dict[str, Any]] = None,
                 timeout: Optional[float] = None, verify: Optional[bool] = None, context_window: Optional[int] = None,
                 capabilities: Optional[ModelCapabilitiesConfig] = None, think: Optional[bool | str] = None,
                 reasoning_details_mode: Optional[str] = None) -> None:
        api_type = getattr(capabilities, "default_api_type", None)
        api_type = getattr(api_type, "value", api_type)
        if api_type not in (None, "chat_completions"):
            raise NotImplementedError(f"Ollama has no {api_type!r} API (model {model}); default_api_type must be "
                                      f"chat_completions")
        #: Also the key of the model's health blocks: the same name on another host is another model.
        self.base_url = (base_url or "http://127.0.0.1:11434").rstrip("/")
        self.model = model
        self.provider = "ollama"
        self.context_window = context_window
        self.capabilities = capabilities
        self._options = options or {}
        self._timeout = timeout or 60.0
        self._verify = httpx_verify(True if verify is None else verify)
        #: `think` of /api/chat: a bool or a level; None leaves it to the model.
        self._think = think
        self._can_think: Optional[bool] = None  # asked once, see _think_for_request
        #: Which stored reasoning goes back as `thinking` (keep_all | keep_last | strip).
        self.reasoning_details_mode = resolve_reasoning_details_mode(
            reasoning_details_mode, model=model, default="keep_all")

    @property
    def _developer_rung(self) -> str:
        return resolve_rung(getattr(self.capabilities, "developer_role", None),
                            ceiling=SYSTEM, default=SYSTEM, route="Ollama /api/chat")

    def _map_messages(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        injections = ToolRunInjections()
        opener = conversation_opener(messages)
        asking = notes_that_ask(messages)
        may_replay = reasoning_replay_flags(messages, self.reasoning_details_mode)
        for i, m in enumerate(messages):
            # mode='json': nested models and datetimes as JSON has them
            d = m.model_dump(exclude_none=True, mode='json')
            for internal in ("injected_by", "rd_orphaned", "reasoning_model"):
                d.pop(internal, None)

            # A role the model's chat template does not know is dropped behind a 200, so a developer note
            # goes as a system turn, or as the entry's `capabilities.developer_role` says. A note that asks
            # goes as a user turn: a request that ends on a system turn asks for nothing.
            if d.get("role") == DEVELOPER:
                content = d.get("content")
                role, text = developer_turn(
                    content if isinstance(content, str) else "",
                    rung_for_position(self._developer_rung, last=id(m) in asking,
                                      opens=m is opener))
                d["role"] = role
                if role == USER and isinstance(content, list):
                    # the tags go round the parts: normalize_message still has to find the images
                    d["content"] = [{"type": "text", "text": NOTE_OPEN}, *content,
                                    {"type": "text", "text": NOTE_CLOSE}]
                elif role == USER:
                    d["content"] = text

            # Ollama takes a call's arguments as an object, not as a string.
            for call in d.get("tool_calls") or ():
                function = call.get("function") or {}
                if isinstance(function.get("arguments"), str):
                    function["arguments"] = _arguments(function["arguments"])

            d = ollama_utils.normalize_message(d)
            d["content"] = strip_cache_breakpoints(d["content"])
            if not may_replay[i]:
                d.pop("thinking", None)
            injections.add(out, d)

            # A tool's image rides a user message behind the run of results, as on every other route.
            if m.role == "tool" and m.multimodal_content:
                from agent_system.utils.multimodal_tool_content import (
                    check_vision_support, create_multimodal_injection,
                )
                injection = create_multimodal_injection(
                    tool_msg=m, supports_vision=check_vision_support(self.capabilities),
                    model_name=self.model,
                    supports_audio=bool(getattr(self.capabilities, "audio_input", False)))
                if injection:
                    injections.hold(ollama_utils.normalize_message(injection))
        injections.flush(out)
        return out

    async def _body(self, messages: list[ChatMessage], tools: Optional[list[dict]], stream: bool,
                    response_format: Optional[ResponseFormat], cancellation_token) -> dict[str, Any]:
        self._require_response_format(response_format)
        body: dict[str, Any] = {
            "model": self.model,
            "messages": await asyncio.to_thread(self._map_messages, messages),
            "stream": stream,
        }
        if tools:
            body["tools"] = tools
        if response_format is not None:
            # /api/chat: "json" is JSON mode, a JSON schema constrains the answer to it.
            body["format"] = "json" if response_format.type == JSON_OBJECT else response_format.schema
        if self._options:
            body["options"] = self._options
        think = await self._think_for_request(cancellation_token)
        if think is not None:
            body["think"] = think
        return body

    async def _think_for_request(self, cancellation_token=None) -> Optional[bool | str]:
        """`think` as configured, or None for a model that cannot think: Ollama refuses the field with a 400.

        A level set for a whole fallback chain reaches such a model too, so Ollama is asked once.
        """
        if not self._think:
            return self._think
        if self._can_think is None:
            try:
                async with self._http(min(self._timeout, 10.0)) as http:
                    resp = await await_call(asyncio.ensure_future(
                        http.post(f"{self.base_url}/api/show", json={"model": self.model})), cancellation_token)
                    resp.raise_for_status()
                    self._can_think = "thinking" in (resp.json().get("capabilities") or [])
            except Exception:
                self._can_think = True  # unknown: the request itself will say why it fails
            if not self._can_think:
                logger.warning("think=%r dropped for %s: the model does not support thinking.", self._think, self.model)
        return self._think if self._can_think else None

    def _http(self, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=timeout, verify=self._verify)

    async def chat(self, messages: list[ChatMessage], cancellation_token=None, *,
                   response_format: Optional[ResponseFormat] = None) -> str:
        """The answer's text; an answer that is none raises."""
        result = await self.chat_tools(messages, [], cancellation_token, response_format=response_format)
        return answer_text(result, provider="ollama", model=self.model)

    async def chat_tools(self, messages: list[ChatMessage], tools: list[dict], cancellation_token=None, status_scope=None,
                         *, response_format: Optional[ResponseFormat] = None) -> dict:
        async with contextlib.aclosing(self._events(messages, tools, cancellation_token, status_scope, response_format,
                                                    streaming=False)) as events:
            [final] = [event async for event in events]
        del final["type"]
        return final

    async def chat_tools_streaming(self, messages: list[ChatMessage], tools: list[dict], cancellation_token=None,
                                   status_scope=None, *, response_format: Optional[ResponseFormat] = None):
        # aclosing: a caller that stops reading closes the connection with it
        async with contextlib.aclosing(self._events(messages, tools, cancellation_token, status_scope, response_format,
                                                    streaming=True)) as events:
            async for event in events:
                yield event

    async def _events(self, messages, tools, cancellation_token, status_scope, response_format,
                      streaming: bool) -> AsyncGenerator[dict[str, Any], None]:
        """The deltas of a request, when it is streamed, and its ``final``."""
        body = await self._body(messages, tools, streaming, response_format, cancellation_token)
        url = f"{self.base_url}/api/chat"
        async with RequestReport(self, "ollama", is_streaming=streaming, status_scope=status_scope) as report:
            await report.start(url, body)
            # Not repeated: a timeout was as long as the entry allows, a 429 the agent loop moves on from.
            attempts = _Attempts(report, cancellation_token, retries=self.max_retries, rate_limit_retries=0,
                                 backoff=lambda number: self.retry_backoff * 2 ** number, repeat_timeouts=False)
            async with contextlib.aclosing(attempts.run(
                    lambda: OllamaAnswer(self.model, streaming),
                    lambda answer: self._read(answer, url, body, cancellation_token))) as events:
                async for event in events:
                    yield event

    async def _read(self, answer: OllamaAnswer, url: str, body: dict[str, Any],
                    cancellation_token) -> AsyncGenerator[dict[str, Any], None]:
        """One attempt: fills *answer*, yields its deltas."""
        async with self._http(self._timeout) as http, open_stream(
                http, "POST", url, cancellation_token, json=body) as response:
            if not response.is_success:
                raise await _refusal(response, cancellation_token)
            async with contextlib.aclosing(read_lines(response, cancellation_token, self._timeout)) as lines:
                if body["stream"]:
                    async for line in lines:
                        for delta in answer.feed(line) if line.strip() else ():
                            yield delta
                        if answer.complete or answer.error:
                            break
                else:
                    answer.feed("\n".join([line async for line in lines]))
            answer.require_end(response.status_code)

    def supports_streaming(self) -> bool:
        """Streaming unless the entry's capabilities switch it off."""
        return getattr(self.capabilities, "streaming", True)


def _arguments(text: str) -> dict[str, Any]:
    """A call's stored arguments; repaired where a small model wrote them badly, else none."""
    try:
        arguments = json.loads(text)
    except ValueError:
        arguments = repair_json(text)
    return arguments if isinstance(arguments, dict) else {}


async def _refusal(response: httpx.Response, cancellation_token) -> httpx.HTTPStatusError:
    """The status with Ollama's own reason for it, which the body's ``error`` holds."""
    with contextlib.suppress(httpx.HTTPError):
        await await_call(asyncio.ensure_future(response.aread()), cancellation_token)
    reason = response.reason_phrase
    with contextlib.suppress(httpx.ResponseNotRead):
        reason = response.text or reason
        with contextlib.suppress(ValueError, AttributeError):
            reason = response.json().get("error") or reason
    return httpx.HTTPStatusError(f"HTTP {response.status_code}: {reason}", request=response.request, response=response)
