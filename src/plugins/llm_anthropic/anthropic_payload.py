"""The body of a Messages API request: the conversation, the tools, and what the model entry sets."""
from __future__ import annotations

from typing import Any, Optional

from agent_system.llm.cache_key import (
    anthropic_cache_conversation,
    cap_cache_control,
    mark_conversation_tail,
    mark_last_text_block,
    mark_last_tool,
    messages_have_history,
    stamp_cache_ttl,
    strip_cache_breakpoints,
)
from agent_system.llm.message_roles import DEVELOPER, USER
from agent_system.llm.models import ChatMessage, content_as_text
from agent_system.llm.structured_output import ResponseFormat
from agent_system.utils.fields import field_of
from agent_system.utils.json_utils import parse_tool_arguments
from agent_system.utils.multimodal_tool_content import check_vision_support, create_anthropic_multimodal_injection
from agent_system.utils.reasoning_artifacts import RD_ORPHANED_FLAG
from plugins.llm_common.developer_notes import place_developer_notes
from plugins.llm_common.model_dialects import reasoning_replay_flags

from . import anthropic_utils, thinking_layout

#: The tokens an entry of the "budget" shape thinks for when it names none.
DEFAULT_THINKING_BUDGET = 8192


class AnthropicPayload:
    """Builds the request from the settings of the client it is mixed into."""

    model: str
    capabilities: Any
    max_tokens: int
    include_thinking: bool
    thinking_budget: Optional[int]
    thinking_level: Optional[str]
    thinking_request_shape: str
    reasoning_details_mode: str
    enable_prompt_caching: bool
    prompt_cache_mode: Optional[str]
    prompt_cache_ttl: Optional[str]
    extra_params: dict[str, Any]

    def request_body(self, messages: list[ChatMessage], tools: list[dict[str, Any]],
                     response_format: Optional[ResponseFormat] = None) -> dict[str, Any]:
        system, conversation = self._conversation(messages)
        declared = self._declared_tools(tools)
        if self.enable_prompt_caching:
            groups = [declared, system, conversation]  # in the order the API reads them
            cap_cache_control(groups)
            stamp_cache_ttl(groups, self.prompt_cache_ttl)
        body: dict[str, Any] = {"model": self.model, "max_tokens": self.max_tokens, "messages": conversation}
        if system:
            body["system"] = system
        if declared:
            body["tools"] = declared
        if self.include_thinking:
            # Declared per model: the newer ones take no fixed budget, the older ones nothing else.
            body["thinking"] = {"type": "adaptive"} if self.thinking_request_shape == "adaptive" else {
                "type": "enabled", "budget_tokens": self.thinking_budget or DEFAULT_THINKING_BUDGET}
        output = {"effort": self.thinking_level} if self.thinking_level else {}
        if response_format is not None:
            output["format"] = {"type": "json_schema", "schema": response_format.schema}
        if output:
            body["output_config"] = output
        return {**body, **self._sampling()}

    def _sampling(self) -> dict[str, Any]:
        """What the entry sets, but for what a model that thinks refuses. One of the "adaptive" shape always thinks."""
        thinks = self.include_thinking or self.thinking_request_shape == "adaptive"
        names = ("stop_sequences",) if thinks else ("temperature", "top_p", "top_k", "stop_sequences")
        return {name: self.extra_params[name] for name in names if self.extra_params.get(name) is not None}

    def _conversation(self, messages: list[ChatMessage]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """The system blocks and the turns, with the cache markers."""
        system: list[str] = []
        turns: list[dict[str, Any]] = []
        # The images of tool results: a turn has to begin with all its results, so they follow the whole run of them.
        images: list[dict[str, Any]] = []
        replays = reasoning_replay_flags(messages, self.reasoning_details_mode)
        allow_image = check_vision_support(self.capabilities) if self.capabilities is not None else True
        for msg, replay in zip(messages, replays, strict=True):
            if msg.role != "tool" and images:
                turns += images
                images = []
            if msg.role == "system":
                system.append(_text(msg))
            elif msg.role == "tool":
                turns.append({"role": "user", "content": [{
                    "type": "tool_result", "tool_use_id": msg.tool_call_id or "",
                    "content": strip_cache_breakpoints(content_as_text(msg.content))}]})
                if shown := self._shown(msg):
                    images.append(shown)
            elif content := self._assistant(msg, replay) if msg.role == "assistant" else _content(
                    msg, allow_image=allow_image):
                turns.append({"role": msg.role if msg.role in ("assistant", DEVELOPER) else "user", "content": content})
        turns += images

        blocks = [{"type": "text", "text": "\n".join(system)}] if any(system) else []
        if self.enable_prompt_caching:
            mark_last_text_block(blocks)
            if anthropic_cache_conversation(self.prompt_cache_mode, messages_have_history(turns)):
                mark_conversation_tail(turns)
        # After the markers, which pass over a developer note: it is written anew for every call.
        place_developer_notes(turns, field_of(self.capabilities, "developer_role"), default=USER, ceiling=USER,
                              route="the Anthropic Messages API")
        return blocks, turns

    def _assistant(self, msg: ChatMessage, replay: bool) -> list[dict[str, Any]]:
        """A turn of the model, its thinking blocks where it wrote them; empty for one that holds nothing."""
        text = _text(msg)
        blocks: list[dict[str, Any]] = [{"type": "text", "text": text}] if text.strip() else []
        for call in msg.tool_calls or ():
            function = call.get("function") or {}
            arguments, _ = parse_tool_arguments(function.get("arguments") or "{}")
            blocks.append({"type": "tool_use", "id": call.get("id") or "", "name": function.get("name") or "",
                           "input": arguments or {}})
        # Another model's blocks go back too: the API leaves out what the model cannot read, unbilled. Those behind a
        # history that was rewritten since are bound to the old one and would be refused.
        if not blocks or not replay or not msg.thinking_blocks or getattr(msg, RD_ORPHANED_FLAG, None):
            return blocks
        return thinking_layout.interleave(thinking_layout.sendable(msg.thinking_blocks), blocks)

    def _shown(self, msg: ChatMessage) -> Optional[dict[str, Any]]:
        """The images of a tool result as a turn of their own. Claude sees them unless the entry says otherwise."""
        if not msg.multimodal_content:
            return None
        sees = check_vision_support(self.capabilities) if self.capabilities else True
        return create_anthropic_multimodal_injection(msg, supports_vision=sees, model_name=self.model)

    def _declared_tools(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        functions = [tool.get("function") or {} for tool in tools or () if tool.get("type") == "function"]
        declared = [{"name": function.get("name") or "", "description": function.get("description") or "",
                     "input_schema": input_schema(function.get("parameters"))} for function in functions]
        if self.enable_prompt_caching:
            mark_last_tool(declared)
        return declared


def _text(msg: ChatMessage) -> str:
    return strip_cache_breakpoints(msg.get_text_content())


def _content(msg: ChatMessage, *, allow_image: bool = True) -> Any:
    """What a person or the run said; empty for nothing at all, which the API refuses."""
    if not isinstance(msg.content, list):
        return _text(msg) if _text(msg).strip() else ""
    parts = []
    for part in anthropic_utils.normalize_content_list(msg.content, allow_image=allow_image):
        if part.get("type") == "text":
            part = {**part, "text": strip_cache_breakpoints(part["text"])}
            if not part["text"].strip():
                continue
        parts.append(part)
    return parts


#: Says nothing to the model that the rest of a schema does not.
_LEFT_OUT = ("$schema", "$id", "examples")


def input_schema(parameters: Optional[dict[str, Any]]) -> dict[str, Any]:
    """A tool's parameters as ``input_schema``: JSON Schema as it is, and an object at the top."""
    return {"type": "object", "properties": {}, **_trimmed(parameters or {})}


def _trimmed(schema: Any) -> Any:
    if isinstance(schema, list):
        return [_trimmed(part) for part in schema]
    if not isinstance(schema, dict):
        return schema
    trimmed = {}
    for key, value in schema.items():
        if key in _LEFT_OUT or (key == "additionalProperties" and not isinstance(value, dict)):
            continue
        if key in ("properties", "$defs", "definitions") and isinstance(value, dict):  # names, not keywords
            value = {name: _trimmed(part) for name, part in value.items()}
        elif key in ("items", "additionalProperties", "anyOf", "oneOf", "allOf"):
            value = _trimmed(value)
        trimmed[key] = value
    return trimmed
