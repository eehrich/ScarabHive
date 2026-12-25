"""The request body of Chat Completions: messages, reasoning, tools and prompt-cache markers."""
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Callable, Optional

from agent_system.llm.cache_key import (
    CACHE_BP_SENTINEL,
    CACHE_MODE_TASK_SEQUENCE,
    MARKER_STYLE_ANTHROPIC,
    MARKER_STYLE_NONE,
    MARKER_STYLE_OPENAI,
    MAX_EXPLICIT_BREAKPOINTS,
    anthropic_cache_conversation,
    boundary_registry,
    cap_cache_control,
    derive_prompt_cache_key,
    mark_conversation_tail,
    mark_last_system,
    mark_last_tool,
    messages_have_history,
    plan_cache_blocks,
    stamp_cache_ttl,
    strip_cache_breakpoints,
)
from agent_system.llm.message_roles import SYSTEM
from agent_system.llm.structured_output import ResponseFormat
from agent_system.utils.multimodal_media import MediaLimits
from agent_system.utils.multimodal_tool_content import check_vision_support, create_multimodal_injection
from agent_system.utils.reasoning_artifacts import (
    RESPONSES_ITEMS_FORMAT,
    own_tool_call_signatures_only,
    produced_by_another_model,
    thinking_text,
    thinking_text_from_details,
)
from plugins.llm_common import openai_utils
from plugins.llm_common.developer_notes import place_developer_notes
from plugins.llm_common.model_dialects import reasoning_replay_flags, tool_schema_sanitizer
from plugins.llm_common.structured_output import chat_completions_response_format

if TYPE_CHECKING:
    from .httpx_client import HTTPXOpenAIClient


#: The fields of a message that go out, and three that a later step reads and takes away: ``rd_orphaned``
#: (:meth:`_place_reasoning`), ``injected_by`` (``place_developer_notes``) and ``reasoning_content``, which only a
#: model that declares it gets. ``reasoning_details`` are a gateway's, and Gemini refuses a turn that lost them.
_MESSAGE_FIELDS = {"role", "content", "name", "tool_call_id", "tool_calls", "reasoning_details", "reasoning_content",
                   "rd_orphaned", "injected_by"}


class HTTPXPayloadMixin:
    """The body of a request, as the model's entry says."""

    def _apply_gateway_extras(self: HTTPXOpenAIClient, payload: dict,
                              resolved_cache_key: str | None) -> None:
        """The cache key, and what a gateway takes beside the request.

        ``session_id`` keeps calls that share a prefix on one backend, whose cache is its own: the cache key is that
        grouping. Any other host refuses the field.
        """
        if resolved_cache_key:
            payload["prompt_cache_key"] = resolved_cache_key
            if self._is_openrouter:
                payload["session_id"] = resolved_cache_key
        if self.plugins and self._is_openrouter:
            payload["plugins"] = self.plugins
        if self.prompt_cache_options:
            payload["prompt_cache_options"] = self.prompt_cache_options

    def _apply_tool_fields(self: HTTPXOpenAIClient, payload: dict, tools: Optional[list]) -> None:
        """The tools in the entry's schema dialect, with its cache marker, and whether several may be called at once."""
        if not tools:
            return
        # The cache marker goes into the last one, and the caller's list serves every step and model of its run.
        tools = [dict(tool) for tool in tools]
        sanitize = tool_schema_sanitizer(self.tool_schema_dialect)
        if sanitize is not None:
            payload["tools"] = self._sanitize_tools_for_dialect(tools, sanitize)
        else:
            payload["tools"] = tools
        if self._marker_style() == MARKER_STYLE_ANTHROPIC:
            mark_last_tool(payload["tools"])
        payload["tool_choice"] = "auto"
        # None leaves the field out: a backend that does not know it refuses the request. False has to be said, the
        # default is true: an OpenAI model that thinks loses the order of its items in a turn with parallel calls, and
        # its encrypted reasoning no longer verifies.
        if self.parallel_tool_calls is not None:
            payload["parallel_tool_calls"] = bool(self.parallel_tool_calls)

    def _marker_style(self: HTTPXOpenAIClient) -> str:
        """The cache markers the entry declares; without a word OpenAI's, if it has a cache key, else none."""
        if self.prompt_cache_marker_style is not None:
            return self.prompt_cache_marker_style
        return MARKER_STYLE_OPENAI if self.prompt_cache_key else MARKER_STYLE_NONE

    def _apply_cache_breakpoints(
        self: HTTPXOpenAIClient, message_dicts: list, resolved_key: str | None = None,
    ) -> None:
        """Turn the cache-breakpoint sentinels in the messages into the entry's markers, in place.

        ``openai`` marks ``prompt_cache_breakpoint`` parts, ``anthropic`` ``cache_control`` parts; without a marker
        style, or an OpenAI one without a cache key, the sentinel goes and leaves nothing. ``task_sequence`` adds the
        read anchor of the segment ladder (cache_key.py).
        """
        style = self._marker_style()
        mode = self.prompt_cache_mode
        # Anthropic takes four markers, two of them on the system prompt and the tools, and matches prefixes by itself:
        # no ladder. OpenAI has no such limit.
        marker_budget = 2 if style == MARKER_STYLE_ANTHROPIC else None
        if style == MARKER_STYLE_ANTHROPIC and mode == CACHE_MODE_TASK_SEQUENCE:
            mode = None
        ladder_used = False
        for msg in message_dicts:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, list):  # marked already, or with attachments
                msg["content"] = [piece for part in content for piece in _without_sentinel(part)]
                continue
            if not isinstance(content, str) or CACHE_BP_SENTINEL not in content:
                continue
            # The ladder is the first message's: a second one would overwrite the same key.
            msg_mode = mode
            if mode == CACHE_MODE_TASK_SEQUENCE:
                if ladder_used:
                    msg_mode = None
                ladder_used = True
            if style == MARKER_STYLE_NONE or (
                style == MARKER_STYLE_OPENAI and not self.prompt_cache_key
            ):
                # OpenAI matches by the key.
                msg["content"] = strip_cache_breakpoints(content)
                continue
            if marker_budget is not None and marker_budget <= 0:
                msg["content"] = strip_cache_breakpoints(content)
                continue
            plan = plan_cache_blocks(
                content, mode=msg_mode, key=resolved_key or self.prompt_cache_key,
                max_markers=(marker_budget if marker_budget is not None
                             else MAX_EXPLICIT_BREAKPOINTS),
                registry=boundary_registry,
            )
            if plan is None:
                continue
            parts = []
            for block, marked in plan:
                bp_part: dict[str, Any] = {"type": "text", "text": block}
                if marked:
                    if style == MARKER_STYLE_ANTHROPIC:
                        bp_part["cache_control"] = {"type": "ephemeral"}
                    else:
                        bp_part["prompt_cache_breakpoint"] = {"mode": "explicit"}
                parts.append(bp_part)
            if marker_budget is not None:
                marker_budget -= sum(1 for _, m in plan if m)
            msg["content"] = parts

    def _media_limits(self: HTTPXOpenAIClient) -> MediaLimits:
        return openai_utils.media_limits(self.model, self.base_url, self._marker_style())

    def _wire_content(self: HTTPXOpenAIClient, row: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Put the content of *row* into the form of the API; for a tool's result with media in it, the user message
        that shows them."""
        allow_image = check_vision_support(self.capabilities) if self.capabilities else True   # {}: none declared
        takes: dict[str, Any] = {"allow_image": allow_image,
                                 "allow_audio": bool(getattr(self.capabilities, "audio_input", False)),
                                 "allow_video": bool(getattr(self.capabilities, "video_input", False)),
                                 "limits": self._media_limits()}
        if row.get("role") == "tool" and isinstance(row.get("content"), list):
            row["content"], shown = openai_utils.tool_result_content(row["content"], row.get("name"), **takes)
            return shown
        if "content" in row:
            row["content"] = openai_utils.normalize_message_content(row["content"], **takes)
        return None

    def _create_multimodal_injection(self: HTTPXOpenAIClient, tool_msg: Any) -> Optional[dict]:
        """The user message for what a tool returned beside its text."""
        return create_multimodal_injection(tool_msg=tool_msg, supports_vision=check_vision_support(self.capabilities),
                                           model_name=self.model, limits=self._media_limits(),
                                           supports_audio=bool(getattr(self.capabilities, "audio_input", False)))

    @staticmethod
    def _sanitize_tools_for_dialect(tools: list, sanitize: Callable[[dict], dict]) -> list:
        """The tools with schemas as the entry's ``tool_schema_dialect`` takes them; one without parameters goes
        without the field."""
        sanitized = []
        for tool in tools:
            if tool.get("type") != "function" or "function" not in tool:
                sanitized.append(tool)
                continue
            func = tool["function"]
            clean = {"name": func.get("name", ""), "description": func.get("description", "")}
            if params := func.get("parameters"):
                clean["parameters"] = sanitize(params)
            sanitized.append({"type": "function", "function": clean})
        return sanitized

    @staticmethod
    def _sanitize_message_for_api(d: dict) -> dict:
        """The message without what only this program reads, its calls without what a stream added to them (``index``),
        which Gemini refuses. ``extra_content`` holds Gemini's signature of a call and stays."""
        clean = {k: v for k, v in d.items() if k in _MESSAGE_FIELDS}
        if clean.get("tool_calls"):
            clean["tool_calls"] = [
                {"id": call.get("id", ""), "type": call.get("type", "function"), "function": call.get("function", {}),
                 **({"extra_content": call["extra_content"]} if "extra_content" in call else {})}
                for call in clean["tool_calls"]]
        return clean

    def _own_reasoning_only(self: HTTPXOpenAIClient, d: dict, msg: Any) -> None:
        """Leave out the reasoning_details this request's model cannot use; the history keeps them for a switch back.

        These are another model's, and the items of the Responses route, which are no form of Chat Completions. Their
        text moves to ``reasoning_content``, for a dialect that echoes it.
        """
        blocks = d.get("reasoning_details")
        if not blocks:
            return
        keep = [] if produced_by_another_model(msg, self.model) else [
            b for b in blocks if not (isinstance(b, dict) and b.get("format") == RESPONSES_ITEMS_FORMAT)]
        if len(keep) == len(blocks):
            return
        if not d.get("reasoning_content"):
            text = thinking_text_from_details([b for b in blocks if b not in keep])
            if text:
                d["reasoning_content"] = text
        if keep:
            d["reasoning_details"] = keep
        else:
            d.pop("reasoning_details")

    def _postprocess_messages_for_provider(self: HTTPXOpenAIClient, message_dicts: list) -> None:
        """Cache markers, reasoning and roles as the entry declares them, in place."""
        if self._marker_style() == MARKER_STYLE_ANTHROPIC:
            mark_last_system(message_dicts)
            if anthropic_cache_conversation(self.prompt_cache_mode, messages_have_history(message_dicts)):
                mark_conversation_tail(message_dicts)
        for msg in message_dicts:
            if self.assistant_reasoning_field != "reasoning_content":
                msg.pop("reasoning_content", None)
            elif msg.get("role") == "assistant" and not msg.get("reasoning_content"):
                # On every answer, or the request is refused. An empty one is taken, but the model then thinks its
                # way through the whole run again.
                msg["reasoning_content"] = thinking_text(msg)
        self._place_reasoning(message_dicts)
        # Last: as `system`, the default here, a note that changes every turn would get the system prompt's marker.
        # That is the default because a server that does not know `developer` may drop the message without a word.
        from plugins.llm_common.api_keys import shown_url

        place_developer_notes(message_dicts, getattr(self.capabilities, "developer_role", None), default=SYSTEM,
                              route=f"the endpoint at {shown_url(self.base_url)}")

    def _place_reasoning(self: HTTPXOpenAIClient, message_dicts: list) -> None:
        """Keep ``reasoning_details`` where ``reasoning_details_mode`` lets them go back.

        ``keep_all`` is for an encrypted chain, which verifies only whole: a message that lost its predecessors to a
        rewritten history (``rd_orphaned``) goes without. ``keep_last`` ignores that mark: Gemini needs the latest
        signature for its open call, and each stands for itself.
        """
        mode = self.reasoning_details_mode
        for msg, replay in zip(message_dicts, reasoning_replay_flags(message_dicts, mode)):
            orphaned = msg.pop("rd_orphaned", None)
            if msg.get("role") == "assistant" and (not replay or (mode == "keep_all" and orphaned)):
                msg.pop("reasoning_details", None)

    def _reasoning_fields(self: HTTPXOpenAIClient) -> dict[str, Any]:
        """How much the model thinks, under the endpoint's name for it; {} leaves that to the provider.

        A gateway takes an effort or a budget, not both: the effort goes. OpenAI itself knows no budget.
        """
        if self.thinking_level and self._targets_openai:
            return {"reasoning_effort": self.thinking_level}
        if self.thinking_level:
            return {"reasoning": {"effort": self.thinking_level}}
        if self.thinking_budget and not self._targets_openai:
            return {"reasoning": {"max_tokens": self.thinking_budget}}
        return {}

    def _serialize_messages(self: HTTPXOpenAIClient, messages: list) -> list[dict[str, Any]]:
        """The history as API messages, dicts or message objects."""
        result: list[dict[str, Any]] = []
        injections = openai_utils.ToolRunInjections()
        for msg in messages:
            row = msg.model_dump(exclude_none=True, mode="json") if hasattr(msg, "model_dump") else dict(msg)
            shown = self._wire_content(row)
            row = self._sanitize_message_for_api(row)
            self._own_reasoning_only(row, msg)
            own_tool_call_signatures_only(row, msg, self.model)
            injections.add(result, row)
            if shown:
                injections.hold(shown)
            # A tool message takes no image: it follows the run of tool messages as a user message.
            if getattr(msg, "role", None) == "tool" and getattr(msg, "multimodal_content", None) and (
                    injection := self._create_multimodal_injection(msg)):
                injections.hold(injection)
        injections.flush(result)
        return result

    async def _request_body(self: HTTPXOpenAIClient, messages: list, tools: Optional[list],
                            response_format: Optional[ResponseFormat], streaming: bool) -> dict[str, Any]:
        # In a thread: a long history takes a while, and attachments are read and encoded here.
        rows = await asyncio.to_thread(self._serialize_messages, messages)
        return {**self._chat_body(messages, rows, tools, response_format), "stream": streaming,
                **({"stream_options": {"include_usage": True}} if streaming else {})}

    def _chat_body(self: HTTPXOpenAIClient, messages: list, rows: list[dict[str, Any]], tools: Optional[list],
                   response_format: Optional[ResponseFormat] = None) -> dict[str, Any]:
        """The request for *rows*, the serialized *messages*. A gateway's routing is not in it (``gateway``)."""
        self._postprocess_messages_for_provider(rows)
        # From the messages: the rows have lost `injected_by`, without which a plugin's block, new on every call,
        # would count as prompt.
        cache_key = derive_prompt_cache_key(self.prompt_cache_key, messages) if self.prompt_cache_key else None
        self._apply_cache_breakpoints(rows, cache_key)

        body: dict[str, Any] = {"model": self.model, "messages": rows, **self.extra_params, **self._reasoning_fields()}
        # A model that thinks refuses a temperature, OpenAI's hybrids even with the thinking switched off.
        if self.temperature is not None and not (body.keys() & {"reasoning", "reasoning_effort"}):
            body["temperature"] = self.temperature
        if self.max_tokens:
            # OpenAI's reasoning models refuse the old name, which every other server still goes by.
            body["max_completion_tokens" if self._targets_openai else "max_tokens"] = self.max_tokens
        if self.service_tier:
            body["service_tier"] = self.service_tier
        self._apply_gateway_extras(body, cache_key)
        self._apply_tool_fields(body, tools)
        if self._marker_style() == MARKER_STYLE_ANTHROPIC:
            groups = [body.get("tools"), rows]  # in the order of Anthropic's prefix
            cap_cache_control(groups)
            stamp_cache_ttl(groups, self.prompt_cache_ttl)  # one ttl on all, so after the last
        if response_format is not None:
            body["response_format"] = chat_completions_response_format(response_format)
        if self.safety_settings:
            body["safety_settings"] = [{"category": category, "threshold": threshold}
                                       for category, threshold in self.safety_settings.items()]
        return body


def _without_sentinel(part: Any) -> list[Any]:
    """The content *part* without its cache-breakpoint sentinels. In a part that is marked, the marker stands where the
    last of them stood: behind it is what changes from call to call."""
    text = part.get("text") if isinstance(part, dict) else None
    if not isinstance(text, str) or CACHE_BP_SENTINEL not in text:
        return [part]
    stable, changing = map(strip_cache_breakpoints, text.rsplit(CACHE_BP_SENTINEL, 1))
    if "cache_control" not in part or not stable or not changing.strip():
        return [{**part, "text": stable + changing}]
    return [{**part, "text": stable}, {"type": "text", "text": changing}]
