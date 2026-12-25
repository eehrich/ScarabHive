"""Ollama's native API (``/api/chat``): the messages it takes, and the requests with their repeats."""
from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any, AsyncGenerator, Optional

import httpx

from agent_system.config.models import ModelCapabilitiesConfig
from agent_system.llm.cache_key import strip_cache_breakpoints
from agent_system.llm.message_roles import SYSTEM
from agent_system.llm.models import ChatMessage
from agent_system.llm.retry_utils import execute_with_cancellation
from agent_system.llm.structured_output import JSON_OBJECT, JSON_SCHEMA, ResponseFormat
from agent_system.llm.tls import httpx_verify
from agent_system.utils.json_utils import parse_tool_arguments
from agent_system.utils.multimodal_tool_content import check_vision_support, create_multimodal_injection
from plugins.llm_common.attempts import Attempts
from plugins.llm_common.chat_client import EventChatClient
from plugins.llm_common.developer_notes import place_developer_notes
from plugins.llm_common.model_dialects import reasoning_replay_flags, resolve_reasoning_details_mode
from plugins.llm_common.openai_utils import ToolRunInjections
from plugins.llm_common.request_end import RequestReport
from plugins.llm_common.streams import read_lines
from plugins.llm_common.transport import open_answer

from . import ollama_utils
from .ollama_answer import OllamaAnswer

logger = logging.getLogger(__name__)


class _Attempts(Attempts):
    def reported(self, answer: OllamaAnswer) -> dict[str, Any]:
        return {} if self.report.is_streaming else {"response_data": answer.data}


class OllamaNativeAsyncClient(EventChatClient):
    """Ollama over ``/api/chat``, which takes per-request options such as num_ctx."""

    PROVIDER = "ollama"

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
        self.provider = self.PROVIDER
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

    def _map_messages(self, messages: list[ChatMessage]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        injections = ToolRunInjections()
        rows = [message.model_dump(exclude_none=True, mode="json") for message in messages]
        # A role the model's chat template does not know is dropped behind a 200.
        place_developer_notes(rows, getattr(self.capabilities, "developer_role", None), default=SYSTEM, ceiling=SYSTEM,
                              route="Ollama /api/chat")
        allow_image = check_vision_support(self.capabilities) if self.capabilities is not None else True
        for m, d, replayed in zip(messages, rows, reasoning_replay_flags(messages, self.reasoning_details_mode)):
            for call in d.get("tool_calls") or ():  # Ollama takes the arguments as an object
                function = call.get("function") or {}
                arguments, _ = parse_tool_arguments(function.get("arguments") or "{}")
                function["arguments"] = arguments or {}

            d = ollama_utils.normalize_message(d, allow_image=allow_image)
            d["content"] = strip_cache_breakpoints(d["content"])
            if not replayed:
                d.pop("thinking", None)
            injections.add(out, d)

            # A tool's image rides a user message behind the run of results, as on every other route.
            if m.role == "tool" and m.multimodal_content:
                injection = create_multimodal_injection(
                    tool_msg=m, supports_vision=check_vision_support(self.capabilities), model_name=self.model)
                if injection:
                    injections.hold(ollama_utils.normalize_message(injection))
        injections.flush(out)
        return out

    async def _body(self, messages: list[ChatMessage], tools: Optional[list[dict]], stream: bool,
                    response_format: Optional[ResponseFormat], cancellation_token) -> dict[str, Any]:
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
                async with self._ask("show", {"model": self.model}, cancellation_token, min(self._timeout, 10.0)) as response:
                    await execute_with_cancellation(response.aread(), cancellation_token)
                    self._can_think = "thinking" in (response.json().get("capabilities") or [])
            except Exception:
                self._can_think = True  # unknown: the request itself will say why it fails
            if not self._can_think:
                logger.warning("think=%r dropped for %s: the model does not support thinking.", self._think, self.model)
        return self._think if self._can_think else None

    def _ask(self, endpoint: str, body: dict[str, Any], cancellation_token, timeout: float):
        return open_answer(f"{self.base_url}/api/{endpoint}", cancellation_token, timeout=httpx.Timeout(timeout),
                           verify=self._verify, json=body)

    async def _events(self, messages, tools, cancellation_token, status_scope, response_format,
                      streaming: bool) -> AsyncGenerator[dict[str, Any], None]:
        """The deltas of a request, when it is streamed, and its ``final``."""
        body = await self._body(messages, tools, streaming, response_format, cancellation_token)
        async with RequestReport(self, self.PROVIDER, is_streaming=streaming, status_scope=status_scope) as report:
            await report.start(f"{self.base_url}/api/chat", body)
            # Not repeated: a timeout was as long as the entry allows, a 429 the agent loop moves on from.
            attempts = _Attempts(report, cancellation_token, retries=self.max_retries, rate_limit_retries=0,
                                 backoff=lambda number: self.retry_backoff * 2 ** number, repeat_timeouts=False)
            async with contextlib.aclosing(attempts.run(
                    lambda: OllamaAnswer(self.model, streaming),
                    lambda answer: self._read(answer, body, cancellation_token))) as events:
                async for event in events:
                    yield event

    async def _read(self, answer: OllamaAnswer, body: dict[str, Any], cancellation_token) -> AsyncGenerator[dict[str, Any], None]:
        """One attempt: fills *answer*, yields its deltas."""
        async with self._ask("chat", body, cancellation_token, self._timeout) as response:
            async with contextlib.aclosing(read_lines(response, cancellation_token)) as lines:
                if body["stream"]:
                    async for line in lines:
                        for delta in answer.feed(line) if line.strip() else ():
                            yield delta
                        if answer.complete or answer.error:
                            break
                else:
                    answer.feed("\n".join([line async for line in lines]))
            answer.require_end(response.status_code)
