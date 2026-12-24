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
from agent_system.utils.fields import field_of
from plugins.llm_common.model_dialects import (
    tool_schema_sanitizer,
)

from .openrouter_routing import (
    routing_on_the_wire,
)

if TYPE_CHECKING:
    from .openai_responses_client import OpenAIResponsesClient


class ResponsesPayloadMixin:
    """Tools, cache breakpoints, the payload and the headers of a Responses request."""

    def _convert_tools(self: "OpenAIResponsesClient", tools: Optional[list]) -> Optional[list]:
        """Chat-format tool schemas -> Responses-format (flat, no nesting).

        The declared ``tool_schema_dialect`` names the sanitiser the endpoint
        needs (llm_common.model_dialects), and this route looks it up rather
        than asking which family it is: e.g. Gemini's Function Declarations
        reject JSON Schema keywords (additionalProperties, default, format,
        oneOf, ...) and complex nested schemas then fail with
        MALFORMED_FUNCTION_CALL. Declared per model entry because the model
        NAME says nothing about it — the same family is reachable through
        gateway aliases (``~google/gemini-flash-latest``) and through
        translating gateways.

        Unlike the Chat Completions route this one always sends
        ``parameters``, ``{}`` for a tool without any.
        """
        if not tools:
            return None
        sanitize = tool_schema_sanitizer(self.tool_schema_dialect)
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
                })
            elif isinstance(t, dict) and t.get("name"):
                clean = dict(t)
                if sanitize and clean.get("parameters"):
                    clean["parameters"] = sanitize(clean["parameters"])
                # "Flat" does not imply "tagged": a caller that hands over
                # {name, description, parameters} produced an item without a
                # discriminator, which is not a valid Responses tool. The
                # nested branch above always tags; this one used to pass the
                # gap through to the provider.
                clean.setdefault("type", "function")
                converted.append(clean)
        return converted or None

    def _apply_cache_blocks(self: "OpenAIResponsesClient",
                            items: list, resolved_key: Optional[str]) -> None:
        """Cache-Breakpoint-Sentinels in input-Items verarbeiten (in place).

        This client serves OpenAI models only -> marker style is openai
        (prompt_cache_breakpoint), unless set to none in the config.
        With prompt_cache_mode=task_sequence the segment ladder adds the
        BP1 read anchor from the process registry (see cache_key.py).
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
            # Ladder only for the FIRST sentinel message per request -- two
            # messages would otherwise thrash the same registry key.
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
        """Claude over the Responses API: one top-level ``cache_control``.

        Named apart from httpx's ``_apply_anthropic_cache_control``: that one
        marks content parts, this route has nowhere to put them.

        OpenRouter forwards ``cache_control`` on this route ONLY at the top of
        the body. Measured 2026-09-22 (claude-haiku-4.5, ~15.6k prompt tokens,
        the same request twice): on an ``input_text`` part, on the message
        item, on a tool and with a ``ttl`` the second call read 0 tokens from
        the cache; top-level it read 15,628, and a growing conversation read
        the whole previous turn every round. Chat Completions takes both forms.

        Top-level means Anthropic's automatic placement: ONE breakpoint on the
        last block, which is exactly the shared policy's conversation tail.
        What this route cannot do is a separate breakpoint on the system prefix
        or the tools, so the modes that cache only those (``one_shot``,
        ``task_sequence``, ``auto`` before the first answer) get no cache here.

        History is read from the ChatMessages, not from ``input``: a tool loop
        replays function_call/function_call_output items, which carry no
        role, and would never count as a conversation.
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
                       model: Optional[str] = None, items: Optional[list] = None) -> dict:
        """The request body; *items* is the ``input`` a caller has built already."""
        # No `instructions` field. It used to carry the newest volatile note
        # (a developer message with `injected_by`), lifted out of `input` --
        # the one place a text can sit without joining the conversation, since
        # OpenAI does not carry it over with previous_response_id. Two things
        # killed it. It stands at the TOP of the context, so a text that
        # changes every call rewrites the head of the prompt and takes the
        # cached prefix with it. And "the newest marked note" stopped naming
        # one thing once the hook plugins began appending marked blocks of
        # their own: the pick became a race, and the loop's own last word --
        # the max-steps request, which only works as the LAST thing the model
        # reads -- was the most likely one to be carried off to the head.
        payload: dict = {
            "model": model or self.model,
            "input": self._messages_to_input(messages, model) if items is None else items,
            "store": False,
        }
        if not self._is_openrouter:
            # With store=False OpenAI hands the reasoning back only when asked;
            # the next tool step must replay it. OpenRouter adds it itself.
            payload["include"] = ["reasoning.encrypted_content"]
        if self.thinking_level:
            payload["reasoning"] = {"effort": self.thinking_level}
            # OpenAI models return their reasoning only encrypted unless a
            # summary is asked for (summary: null in the echo, measured over
            # every stored GPT item). DeepSeek and Gemini take the field and
            # answer as before (live 06.11.2026, replay with the summary 200).
            if self.include_thoughts and self.thinking_level != "none":
                payload["reasoning"]["summary"] = "auto"
        # Sampling temperature only without reasoning: the o-/gpt-5.x series
        # does not accept the param (400 "temperature is not supported"),
        # reasoning.effort steers there. 0.0 is valid -> check for None.
        # Suppressed ON PURPOSE for thinking_level="none" too: OpenAI hybrids
        # reject temperature != 1 even with thinking switched off.
        if self.temperature is not None and not self.thinking_level:
            payload["temperature"] = self.temperature
        if self.max_tokens:
            payload["max_output_tokens"] = self.max_tokens
        if self.service_tier:
            payload["service_tier"] = self.service_tier
        if self.provider_routing:
            payload["provider"] = routing_on_the_wire(self.provider_routing)
        # Gemini via OpenRouter: content-filter thresholds (BLOCK_NONE for
        # fiction prose etc.) — same shape the Chat Completions route sends.
        if self.safety_settings:
            payload["safety_settings"] = [
                {"category": category, "threshold": threshold}
                for category, threshold in self.safety_settings.items()
            ]
        # GPT-5.6+: practically no cache matching without prompt_cache_key
        # (OpenAI docs: "you must set prompt_cache_key ..."). "auto" =
        # prefix hash, collision-free for parallel runs
        # (see cache_key.py); no extended-retention opt-in.
        resolved_key = None
        if self.prompt_cache_key:
            # From the ORIGINAL messages, not payload["input"]: its items are
            # built fresh, and only developer items keep `injected_by` (until
            # _lower_developer_items). Without the marker the derivation takes a
            # plugin block rebuilt on every call for part of the prompt.
            resolved_key = derive_prompt_cache_key(
                self.prompt_cache_key, messages
            )
            payload["prompt_cache_key"] = resolved_key
            # Sticky routing on the same key. OpenRouter's prompt cache is
            # BACKEND-local, so calls that share a prefix only hit it while
            # they share a backend; session_id is the gateway's key for
            # keeping them together (measured 2026-09-01: 6/6 calls on one
            # provider with it, 4 different providers without). The cache key
            # is exactly the right grouping — it already means "same stable
            # prefix" — and needs no plumbing the client does not have.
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
        # After every marker pass, never before -- see _lower_developer_items.
        self._lower_developer_items(payload["input"])
        if converted_tools:
            payload["tools"] = converted_tools
            payload["tool_choice"] = "auto"
            # None means "leave the field out" (declared per model): a backend
            # that does not know it refuses the request, and Gemini answers
            # worse when it is sent at all. bool(None) would have sent False.
            if self.parallel_tool_calls is not None:
                payload["parallel_tool_calls"] = bool(self.parallel_tool_calls)
        return payload

    def _headers(self: "OpenAIResponsesClient") -> dict:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self._is_openrouter:
            # Opt-in, off by default at the gateway: without it the response
            # carries no `openrouter_metadata` and nothing says WHICH backend
            # answered. With provider_routing.order in play that is the one
            # thing worth knowing, and it costs a header.
            headers["X-OpenRouter-Metadata"] = "enabled"
        return headers
