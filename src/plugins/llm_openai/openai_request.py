"""The Chat Completions request body of the OpenAI SDK client."""
from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Optional

from agent_system.llm.cache_key import strip_cache_breakpoints
from agent_system.llm.message_roles import (
    DEVELOPER, NOTE_CLOSE, NOTE_OPEN, USER, as_note, conversation_opener, notes_that_ask, resolve_rung,
    rung_for_position,
)
from agent_system.llm.models import ChatMessage
from agent_system.llm.structured_output import ResponseFormat
from agent_system.utils.multimodal_media import MediaLimits
from agent_system.utils.reasoning_artifacts import own_tool_call_signatures_only
from plugins.llm_common import openai_utils
from plugins.llm_common.api_keys import targets_openai
from plugins.llm_common.structured_output import chat_completions_response_format

if TYPE_CHECKING:
    from .openai_client import OpenAIAsyncClient

logger = logging.getLogger(__name__)


class OpenAIRequestMixin:
    async def _request_body(self: "OpenAIAsyncClient", messages: list[ChatMessage], tools: list[dict],
                            response_format: Optional[ResponseFormat], streaming: bool) -> dict[str, Any]:
        # in a thread: attachments are read and encoded here
        body: dict[str, Any] = {"model": self.model, "messages": await asyncio.to_thread(self._wire_messages, messages)}
        if streaming:
            body.update(stream=True, stream_options={"include_usage": True})
        if functions := [function for tool in tools or () if (function := _function_tool(tool))]:
            body.update(tools=functions, tool_choice="auto")
        body.update(self._default_extra)
        if response_format is not None:
            body["response_format"] = chat_completions_response_format(response_format)
        if self.max_tokens:
            # OpenAI's reasoning models refuse the old name, other servers do not know the new one.
            body["max_completion_tokens" if targets_openai(self._base_url) else "max_tokens"] = self.max_tokens
        return body

    def _wire_messages(self: "OpenAIAsyncClient", messages: list[ChatMessage]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        injections = openai_utils.ToolRunInjections()
        takes = {"allow_audio": self._takes_audio, "limits": self._media_limits}
        for message in messages:
            wire, shown = message.model_dump(exclude_none=True, mode="json"), None
            if isinstance(wire.get("content"), list):
                if message.role == "tool":
                    wire["content"], shown = openai_utils.tool_result_content(wire["content"], message.name, **takes)
                else:
                    wire["content"] = openai_utils.normalize_content_list(wire["content"], **takes) or ""
            if isinstance(wire.get("content"), str):
                wire["content"] = strip_cache_breakpoints(wire["content"])
            for part in wire["content"] if isinstance(wire.get("content"), list) else ():
                if isinstance(part.get("text"), str):
                    part["text"] = strip_cache_breakpoints(part["text"])
            injections.add(out, wire)
            # A tool message takes no image: it follows the run of tool messages as a user message.
            if shown:
                injections.hold(shown)
            if message.role == "tool" and message.multimodal_content and (
                    injection := self._create_multimodal_injection(message)):
                injections.hold(injection)
        injections.flush(out)
        return self._apply_developer_rung(out)

    def _apply_developer_rung(self: "OpenAIAsyncClient", messages: list[dict]) -> list[dict]:
        """Leave each message with the API's fields, and a developer note on the rung this endpoint takes.

        Chat Completions knows the role; an entry for another endpoint can lower it
        (``capabilities.developer_role``). A note that asks goes as a user turn on any rung: a request that ends
        on a turn that asks for nothing gets no answer.
        """
        rung = resolve_rung(getattr(self.capabilities, "developer_role", None), ceiling=DEVELOPER, default=DEVELOPER,
                            route=f"the endpoint at {self._base_url or 'api.openai.com'}")
        asking, opener = notes_that_ask(messages), conversation_opener(messages)
        for message in messages:
            own_tool_call_signatures_only(message, message, self.model)  # reads reasoning_model, which goes next
            for name in [name for name in message if name not in openai_utils.CHAT_MESSAGE_FIELDS]:
                del message[name]
            if message.get("role") != DEVELOPER:
                continue
            message["role"] = rung_for_position(rung, last=id(message) in asking, opens=message is opener)
            if message["role"] == USER:
                content = message.get("content")
                message["content"] = [{"type": "text", "text": NOTE_OPEN}, *content, {
                    "type": "text", "text": NOTE_CLOSE}] if isinstance(content, list) else as_note(content or "")
        return messages

    @property
    def _takes_audio(self: "OpenAIAsyncClient") -> bool:
        return bool(getattr(self.capabilities, "audio_input", False))

    @property
    def _media_limits(self: "OpenAIAsyncClient") -> MediaLimits:
        return openai_utils.media_limits(self.model, self._base_url)

    def _create_multimodal_injection(self: "OpenAIAsyncClient", tool_msg: ChatMessage,
                                     supports_audio: Optional[bool] = None) -> Optional[dict]:
        """The user message for what a tool returned beside its text; *supports_audio* overrides the capability."""
        from agent_system.utils.multimodal_tool_content import check_vision_support, create_multimodal_injection

        return create_multimodal_injection(
            tool_msg=tool_msg, supports_vision=check_vision_support(self.capabilities), model_name=self.model,
            supports_audio=self._takes_audio if supports_audio is None else supports_audio, limits=self._media_limits)


def _function_tool(tool: Any) -> Optional[dict[str, Any]]:
    """*tool* as the API takes it, also from the flat form; None for a function without a name."""
    if not isinstance(tool, dict):
        logger.warning("Tool schema skipped, it is no object: %r", tool)
        return None
    tool = {"type": "function", **tool}
    if tool["type"] != "function":
        return tool
    if "function" not in tool:
        fields = ("name", "description", "parameters")
        tool = {**{key: value for key, value in tool.items() if key not in fields},
                "function": {key: tool[key] for key in fields if key in tool}}
    if not isinstance(tool["function"], dict) or not tool["function"].get("name"):
        logger.warning("Tool schema skipped, it names no function: %r", tool)
        return None
    return tool
