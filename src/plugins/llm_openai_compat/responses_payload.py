"""The Responses API request body: tools, prompt-cache breakpoints, the payload and its headers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from agent_system.llm.cache_key import (
    CACHE_BP_SENTINEL,
    CACHE_MODE_TASK_SEQUENCE,
    MARKER_STYLE_ANTHROPIC,
    MARKER_STYLE_NONE,
    MARKER_STYLE_OPENAI,
    anthropic_cache_conversation,
    boundary_registry,
    derive_prompt_cache_key,
    plan_cache_blocks,
    strip_cache_breakpoints,
)
from agent_system.llm.message_roles import DEVELOPER
from agent_system.utils.fields import field_of
from plugins.llm_common.developer_notes import place_developer_notes
from plugins.llm_common.model_dialects import tool_schema_sanitizer

from .openrouter_routing import METADATA_HEADER

if TYPE_CHECKING:
    from .openai_responses_client import OpenAIResponsesClient


class ResponsesPayloadMixin:
    """Tools, cache breakpoints, the payload and the headers of a Responses request."""

    def _convert_tools(self: "OpenAIResponsesClient", tools: Optional[list]) -> Optional[list]:
        """The tools without the nesting of Chat Completions, their schemas as the entry's ``tool_schema_dialect`` says.

        ``parameters`` is always there, ``{}`` for a tool without any.
        """
        if not tools:
            return None
        sanitize = tool_schema_sanitizer(self.tool_schema_dialect)
        # Without the field OpenAI makes a schema strict, and with it every optional parameter required.
        loose = {"strict": False} if self._targets_openai else {}
        converted = []
        for t in tools:
            fn = t.get("function") if isinstance(t, dict) else None
            if fn:
                params = fn.get("parameters", {})
                if sanitize and params:
                    params = sanitize(params)
                converted.append({
                    "type": "function",
                    "name": fn.get("name", ""),
                    "description": fn.get("description", ""),
                    "parameters": params,
                    **loose,
                    **({"strict": fn["strict"]} if fn.get("strict") is not None else {}),
                })
            elif isinstance(t, dict) and t.get("name"):
                clean = {**loose, **t}
                if sanitize and clean.get("parameters"):
                    clean["parameters"] = sanitize(clean["parameters"])
                clean.setdefault("type", "function")
                converted.append(clean)
        return converted or None

    def _apply_cache_blocks(self: "OpenAIResponsesClient",
                            items: list, resolved_key: Optional[str]) -> None:
        """Turn the cache-breakpoint sentinels in the input items into ``prompt_cache_breakpoint`` parts, in place.

        Without a cache key, or with the marker style ``none``, the sentinel goes and leaves nothing. ``task_sequence``
        adds the read anchor of the segment ladder (cache_key.py).
        """
        style = self.prompt_cache_marker_style or MARKER_STYLE_OPENAI
        ladder_used = False
        for item in items:
            if not isinstance(item, dict) or item.get("type") != "message":
                continue
            content = item.get("content")
            if not isinstance(content, str) or CACHE_BP_SENTINEL not in content:
                continue
            if style == MARKER_STYLE_NONE or not resolved_key:
                item["content"] = strip_cache_breakpoints(content)
                continue
            # The ladder is the first message's: a second one would overwrite the same key.
            item_mode = self.prompt_cache_mode
            if item_mode == CACHE_MODE_TASK_SEQUENCE:
                if ladder_used:
                    item_mode = None
                ladder_used = True
            plan = plan_cache_blocks(
                content, mode=item_mode, key=resolved_key,
                registry=boundary_registry,
            )
            if plan is None:
                continue
            parts = []
            for block, marked in plan:
                part: dict = {"type": "input_text", "text": block}
                if marked:
                    part["prompt_cache_breakpoint"] = {"mode": "explicit"}
                parts.append(part)
            item["content"] = parts

    def _apply_top_level_cache_control(self: "OpenAIResponsesClient",
                                       payload: dict, messages: list) -> None:
        """Claude over the Responses API: one ``cache_control`` at the top of the body.

        OpenRouter forwards it on this route from nowhere else. It is Anthropic's automatic placement, one breakpoint
        on the last block: the conversation's tail. The modes that cache only the system prompt or the tools get none.

        Whether there is a conversation is read from *messages*: the items of a tool loop carry no role.
        """
        for item in payload["input"]:
            content = item.get("content") if isinstance(item, dict) else None
            if isinstance(content, str):
                item["content"] = strip_cache_breakpoints(content)
            elif isinstance(content, list):
                for part in content:
                    if (isinstance(part, dict)
                            and isinstance(part.get("text"), str)
                            and CACHE_BP_SENTINEL in part["text"]):
                        part["text"] = strip_cache_breakpoints(part["text"])
        has_history = any(field_of(m, "role") in ("assistant", "tool") for m in messages)
        if anthropic_cache_conversation(self.prompt_cache_mode, has_history):
            payload["cache_control"] = {"type": "ephemeral"}

    def _build_payload(self: "OpenAIResponsesClient", messages: list, tools: Optional[list],
                       model: Optional[str] = None) -> dict:
        # No `instructions`: it stands before the input, so a text there that changes takes the cached prefix with it.
        payload: dict = {
            "model": model or self.model,
            "input": self._messages_to_input(messages, model),
            "store": False,
        }
        if not self._is_openrouter:
            # With store=False OpenAI hands the reasoning back only when asked;
            # the next tool step must replay it. OpenRouter adds it itself.
            payload["include"] = ["reasoning.encrypted_content"]
        if self.thinking_level:
            payload["reasoning"] = {"effort": self.thinking_level}
            # OpenAI returns its reasoning only encrypted, unless a summary is asked for.
            if self.include_thoughts and self.thinking_level != "none":
                payload["reasoning"]["summary"] = "auto"
        # A model that thinks refuses a temperature, OpenAI's hybrids even with the thinking switched off.
        if self.temperature is not None and not self.thinking_level:
            payload["temperature"] = self.temperature
        if self.max_tokens:
            payload["max_output_tokens"] = self.max_tokens
        if self.service_tier:
            payload["service_tier"] = self.service_tier
        if self.safety_settings:
            payload["safety_settings"] = [
                {"category": category, "threshold": threshold}
                for category, threshold in self.safety_settings.items()
            ]
        resolved_key = None
        if self.prompt_cache_key:
            # From the messages: the items have lost `injected_by`, without which a plugin's block, new on every call,
            # would count as prompt.
            resolved_key = derive_prompt_cache_key(
                self.prompt_cache_key, messages
            )
            payload["prompt_cache_key"] = resolved_key
            # Keeps calls that share a prefix on one backend of the gateway, whose cache is its own.
            if self._is_openrouter:
                payload["session_id"] = resolved_key
        if self.plugins and self._is_openrouter:
            payload["plugins"] = self.plugins
        if self.prompt_cache_options:
            payload["prompt_cache_options"] = self.prompt_cache_options
        if self.safety_identifier:
            payload["safety_identifier"] = self.safety_identifier
        converted_tools = self._convert_tools(tools)
        if self.prompt_cache_marker_style == MARKER_STYLE_ANTHROPIC:
            self._apply_top_level_cache_control(payload, messages)
        else:
            self._apply_cache_blocks(payload["input"], resolved_key)
        # After the markers, which have to tell a note from the conversation.
        from plugins.llm_common.api_keys import shown_url

        place_developer_notes(payload["input"], getattr(self.capabilities, "developer_role", None), default=DEVELOPER,
                              route=f"the Responses API at {shown_url(self.base_url)}", text_type="input_text")
        if converted_tools:
            payload["tools"] = converted_tools
            payload["tool_choice"] = "auto"
            # None leaves the field out: a backend that does not know it refuses the request.
            if self.parallel_tool_calls is not None:
                payload["parallel_tool_calls"] = bool(self.parallel_tool_calls)
        return payload

    def _headers(self: "OpenAIResponsesClient") -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", **(METADATA_HEADER if self._is_openrouter else {})}
