"""Payload serialization, prompt-cache breakpoints, tool sanitization, and developer-rung mixin."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import time
from typing import TYPE_CHECKING, Any, Callable, Optional

from agent_system.llm.cache_key import (
    ANTHROPIC_MAX_CACHE_BLOCKS,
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
    mark_conversation_tail as _shared_mark_conversation_tail,
    mark_last_system as _shared_mark_last_system,
    mark_last_tool as _shared_mark_last_tool,
    mark_message_tail as _shared_mark_message_tail,
    messages_have_history,
    plan_cache_blocks,
    stamp_cache_ttl,
    strip_cache_breakpoints,
)
from agent_system.llm.message_roles import (
    DEVELOPER,
    NOTE_CLOSE,
    NOTE_OPEN,
    SYSTEM,
    USER,
    as_note,
    conversation_opener,
    notes_that_ask,
    resolve_rung,
    rung_for_position,
)
from agent_system.llm.structured_output import ResponseFormat
from agent_system.utils.multimodal_media import MediaLimits
from agent_system.utils.reasoning_artifacts import (
    RESPONSES_ITEMS_FORMAT,
    own_tool_call_signatures_only,
    produced_by_another_model,
    thinking_text,
    thinking_text_from_details,
)
from plugins.llm_common import openai_utils
from plugins.llm_common.model_dialects import (
    reasoning_replay_flags,
    tool_schema_sanitizer,
)
from plugins.llm_common.structured_output import chat_completions_response_format

from . import openrouter_routing
from .openrouter_routing import (
    is_price_wish_refusal,
    release_provider_pin,
    routing_on_the_wire,
)

if TYPE_CHECKING:
    from .httpx_client import HTTPXOpenAIClient

logger = logging.getLogger(__name__)


@dataclass
class _PreparedRequest:
    """Per-request mutable payload, OpenRouter pin/price-wish state, and retry/heal counters."""

    payload: dict[str, Any]
    url: str
    pinned: bool = False
    price_wish: bool = True
    provider: Optional[dict] = None
    heals: int = 0
    enc_retries: int = 0
    sig_retried: bool = False
    rate_limit_waits: int = 0

    def release_pin(self, client: HTTPXOpenAIClient) -> bool:
        """A refusal sends the retry out as the model entry is configured."""
        if not self.pinned:
            return False
        self.pinned = False
        client.forget_backend()
        release_provider_pin(self.payload, client.provider_routing, self.price_wish)
        logger.info("Provider pin released after a refusal (model=%s)", client.model)
        return True

    def drop_price_wish(self, client: HTTPXOpenAIClient, status_code: int, body: str) -> bool:
        """No endpoint under the preferred max price: the retry goes without it."""
        if not (client._is_openrouter and self.price_wish
                and is_price_wish_refusal(client.provider_routing, status_code, body)):
            return False
        self.price_wish = False
        routing = routing_on_the_wire(
            self.provider if self.pinned else client.provider_routing, False
        )
        if routing:
            self.payload["provider"] = routing
        else:
            self.payload.pop("provider", None)
        logger.warning(
            "No endpoint under the preferred max price; sent again without it (model=%s)",
            client.model,
        )
        return True


class HTTPXPayloadMixin:
    """Message serialization, tool/cache formatting, reasoning replay, and developer-rung helpers."""

    def _apply_gateway_extras(self: HTTPXOpenAIClient, payload: dict,
                              resolved_cache_key: str | None) -> None:
        """Gateway-specific payload fields shared by streaming and non-streaming requests.

        ``session_id`` is the gateway's sticky-routing key: OpenRouter's
        prompt cache is backend-local, so calls sharing a prefix only hit it
        while they share a backend. The resolved cache key IS that grouping,
        so it doubles as the session. OpenRouter-only — a plain OpenAI
        endpoint rejects unknown parameters.
        """
        if resolved_cache_key:
            # GPT-5.6+ cache routing key (see __init__); "auto" = prefix hash,
            # collision-free for parallel runs (see cache_key.py).
            payload["prompt_cache_key"] = resolved_cache_key
            if self._is_openrouter:
                payload["session_id"] = resolved_cache_key
        if self.plugins and self._is_openrouter:
            payload["plugins"] = self.plugins
        if self.prompt_cache_options:
            payload["prompt_cache_options"] = self.prompt_cache_options

    def _apply_tool_fields(self: HTTPXOpenAIClient, payload: dict, tools: Optional[list],
                           message_dicts: list) -> None:
        """Tool schema, cache-marker, and parallel-call payload fields for both paths.

        All three decisions come from declared per-model keys:
        ``tool_schema_dialect`` picks the schema the endpoint accepts,
        ``prompt_cache_marker_style == "anthropic"`` adds the tool cache marker
        and enforces Anthropic's hard 4-block limit, and
        ``parallel_tool_calls`` is sent as configured — *None* means the field
        stays out of the request, because a backend that does not know it
        refuses it while a backend that does defaults to true.
        """
        if not tools:
            return
        # The cache marker goes into the last one, and the caller's list serves every step and model of its run.
        tools = [dict(tool) for tool in tools]
        sanitize = tool_schema_sanitizer(self.tool_schema_dialect)
        if sanitize is not None:
            payload["tools"] = self._sanitize_tools_for_dialect(tools, sanitize)
            logger.info(
                "Sanitized %d tool schemas for dialect %s "
                "(model=%s, stream=%s)", len(tools), self.tool_schema_dialect,
                self.model, payload.get("stream"))
        else:
            payload["tools"] = tools
        if self._marker_style() == MARKER_STYLE_ANTHROPIC:
            self._apply_anthropic_tool_cache_control(payload["tools"])
            # Enforce Anthropic's hard 4-block cache_control limit across
            # system + conversation-tail + tools + any sentinels.
            self._cap_anthropic_cache_control(message_dicts, payload["tools"])
        payload["tool_choice"] = "auto"
        # Send the configured value explicitly: omitting it means the provider
        # default applies (OpenAI: true), so a configured False MUST be sent.
        # parallel_tool_calls=false is required for OpenAI reasoning models —
        # a turn with multiple parallel tool_calls loses the fc_* item ids in
        # Chat-Completions format, the Responses backend can't reconstruct the
        # item sequence, and the turn's encrypted reasoning item fails
        # verification (HTTP 400 "encrypted content ... could not be verified").
        if self.parallel_tool_calls is not None:
            payload["parallel_tool_calls"] = bool(self.parallel_tool_calls)

    def _marker_style(self: HTTPXOpenAIClient) -> str:
        """The model's declared cache-marker style — one resolution, all sites.

        Unset falls back to the OpenAI style exactly when a prompt_cache_key is
        configured (config discipline: the key only sits on GPT entries), and
        to "none" otherwise. A model that speaks cache_control says so in its
        config; nothing here reads the model name.
        """
        if self.prompt_cache_marker_style is not None:
            return self.prompt_cache_marker_style
        return MARKER_STYLE_OPENAI if self.prompt_cache_key else MARKER_STYLE_NONE

    def _apply_cache_breakpoints(
        self: HTTPXOpenAIClient, message_dicts: list, resolved_key: str | None = None,
    ) -> None:
        """Cache-Breakpoint-Sentinels in Message-Contents verarbeiten (in place).

        The marker style comes from the model config (prompt_cache_marker_style):
        "openai" -> prompt_cache_breakpoint parts (GPT-5.6+), "anthropic" ->
        cache_control parts, "none"/no key -> strip the sentinel without
        residue (deepseek & co. know neither marker nor field).
        With prompt_cache_mode=task_sequence the segment ladder adds the
        BP1 read anchor from the process registry (see cache_key.py).
        """
        style = self._marker_style()
        mode = self.prompt_cache_mode
        # Anthropic: hard 4-marker limit (system/tool markers already take
        # 2 slots) and native prefix match -> NO cumulative ladder,
        # only declared boundaries with a tight budget.
        if style == MARKER_STYLE_ANTHROPIC:
            # Request-wide budget: hard Anthropic limit of 4 markers,
            # system + tool markers already take 2 slots.
            marker_budget = 2
            if mode == "task_sequence":
                mode = None
        else:
            marker_budget = None  # OpenAI: no hard marker limit
        ladder_used = False
        for msg in message_dicts:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            # List content (e.g. system message after _apply_anthropic_
            # cache_control, multimodal parts): strip sentinels in text parts
            # -- marker placement happens on string content only.
            if isinstance(content, list):
                for part in content:
                    if (isinstance(part, dict)
                            and isinstance(part.get("text"), str)
                            and CACHE_BP_SENTINEL in part["text"]):
                        part["text"] = strip_cache_breakpoints(part["text"])
                continue
            if not isinstance(content, str) or CACHE_BP_SENTINEL not in content:
                continue
            # Ladder only for the FIRST sentinel message per request -- two
            # messages would otherwise thrash the same registry key.
            msg_mode = mode
            if mode == CACHE_MODE_TASK_SEQUENCE:
                if ladder_used:
                    msg_mode = None
                ladder_used = True
            if style == MARKER_STYLE_NONE or (
                style == MARKER_STYLE_OPENAI and not self.prompt_cache_key
            ):
                # No marker field, or OpenAI style without a key (5.6 needs the
                # key for matching) -> strip the sentinel without residue.
                msg["content"] = strip_cache_breakpoints(content)
                continue
            if marker_budget is not None and marker_budget <= 0:
                # Anthropic budget used up: strip further sentinel messages
                # only (hard 4-marker limit, otherwise HTTP 400).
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

    def _create_multimodal_injection(self: HTTPXOpenAIClient, tool_msg) -> Optional[dict]:
        """Create injected user message for multimodal tool content.

        Delegates to the central utility function in multimodal_tool_content.py.
        """
        from agent_system.utils.multimodal_tool_content import create_multimodal_injection, check_vision_support

        # Check if model supports audio input
        supports_audio = False
        if self.capabilities:
            supports_audio = getattr(self.capabilities, 'audio_input', False)

        return create_multimodal_injection(
            tool_msg=tool_msg,
            supports_vision=check_vision_support(self.capabilities),
            model_name=self.model,
            supports_audio=supports_audio,
            limits=self._media_limits(),
        )

    # Fields accepted by the OpenAI Chat Completions API
    # Note: reasoning_content is NOT universally accepted — it's a DeepSeek extension.
    # It's handled separately in _postprocess_messages_for_provider().
    # reasoning_details is OpenRouter's pass-through of provider-side thinking blocks
    # (e.g. Gemini 3.x thought_signature). Must round-trip to upstream or Gemini 3.x
    # rejects subsequent turns with MALFORMED_FUNCTION_CALL (verified 2026-05-26).
    # rd_orphaned is an INTERNAL marker (utils/reasoning_artifacts.py): history
    # mutation removed this message's reasoning-chain predecessors. It must
    # survive _sanitize_message_for_api so _postprocess_messages_for_provider
    # (which runs after serialization in both request paths) can honor it —
    # postprocess unconditionally pops it before the payload is built, so it
    # never reaches a provider. injected_by likewise: _apply_developer_rung tells
    # a wake from a note by it (message_roles.conversation_opener), then pops it.
    _API_MESSAGE_FIELDS = {"role", "content", "name", "tool_call_id", "tool_calls", "reasoning_details",
                           "rd_orphaned", "injected_by"}

    @staticmethod
    def _sanitize_tool_calls(tool_calls: list) -> list:
        """Strip non-standard fields from tool_calls.

        OpenRouter/Gemini may include extra fields like 'index' from the
        streaming delta format in non-streaming responses. When these
        contaminated tool_calls are re-sent to Gemini, they cause
        MALFORMED_FUNCTION_CALL errors.

        Standard OpenAI tool_call fields: id, type, function
        """
        sanitized = []
        for tc in tool_calls:
            clean = {
                "id": tc.get("id", ""),
                "type": tc.get("type", "function"),
                "function": tc.get("function", {})
            }
            # Preserve extra_content if present (Gemini thought_signature for round-trip)
            if "extra_content" in tc:
                clean["extra_content"] = tc["extra_content"]
            sanitized.append(clean)
        return sanitized

    @staticmethod
    def _sanitize_tools_for_dialect(tools: list, sanitize: Callable[[dict], dict]) -> list:
        """Rewrite every tool's parameter schema with the dialect's sanitiser.

        Which sanitiser that is comes from the model's declared
        ``tool_schema_dialect`` (llm_common.model_dialects) — this route never
        asks which family it is talking to. The endpoint behind an
        OpenAI-shaped API may accept far less than JSON Schema: Gemini's
        Function Declarations reject additionalProperties, default, format,
        title, oneOf, anyOf and answer MALFORMED_FUNCTION_CALL for a schema
        that keeps them.

        A tool without parameters keeps the field OUT of the request — the
        chat route has always sent it that way.
        """
        sanitized = []
        for tool in tools:
            if tool.get("type") != "function" or "function" not in tool:
                sanitized.append(tool)
                continue
            func = tool["function"]
            clean_func: dict[str, Any] = {
                "name": func.get("name", ""),
                "description": func.get("description", ""),
            }
            params = func.get("parameters", {})
            if params:
                clean_func["parameters"] = sanitize(params)
            clean_tool: dict[str, Any] = {
                "type": "function",
                "function": clean_func,
            }
            sanitized.append(clean_tool)
        return sanitized

    @classmethod
    def _sanitize_message_for_api(cls, d: dict) -> dict:
        """Keep only fields accepted by the OpenAI Chat Completions API.

        Strips internal BookKeeping fields like estimated_tokens, timestamp,
        content_format, etc. that would cause errors with strict providers
        like Gemini via OpenRouter.
        """
        clean = {k: v for k, v in d.items() if k in cls._API_MESSAGE_FIELDS}
        # Sanitize tool_calls sub-structures too
        if 'tool_calls' in clean and clean['tool_calls']:
            clean['tool_calls'] = cls._sanitize_tool_calls(clean['tool_calls'])
        # Preserve reasoning_content if present (handled by _postprocess_messages_for_provider)
        if 'reasoning_content' in d:
            clean['reasoning_content'] = d['reasoning_content']
        return clean

    def _own_reasoning_only(self: HTTPXOpenAIClient, d: dict, msg: Any) -> None:
        """Leave out the reasoning_details this request's model cannot use.

        That is another model's (``produced_by_another_model``) and the
        Responses route's verbatim item blocks, which are no Chat Completions
        shape even for the same model. The history keeps them for a switch
        back; they used to be stripped from it on every switch. Their text
        moves to ``reasoning_content`` as the strip did, for a dialect that
        echoes it.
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

    # The Anthropic cache policy lives centrally in cache_key.py (single source
    # of truth for all Claude paths). These methods are thin, format-adapting
    # delegators: they pass this client's OpenAI chat-completions dicts on to
    # the shared helpers. Anthropic via OpenRouter tunnels Claude through the
    # OpenAI-compatible API -- so the cache_control injection MUST happen here
    # in the OpenAI payload; the DECISION (what/how often) is shared, though.

    #: Backward-compatible alias for the shared hard API limit.
    ANTHROPIC_MAX_CACHE_BLOCKS = ANTHROPIC_MAX_CACHE_BLOCKS

    def _apply_anthropic_cache_control(self: HTTPXOpenAIClient, message_dicts: list) -> None:
        """Mark the last system message for Anthropic prompt caching (delegates to
        the shared policy). Modifies message_dicts in-place."""
        _shared_mark_last_system(message_dicts)

    def _apply_anthropic_tool_cache_control(self: HTTPXOpenAIClient, tools: list) -> None:
        """Mark the last tool definition (delegates). Modifies tools in-place."""
        _shared_mark_last_tool(tools)

    @staticmethod
    def _mark_last_text_block(msg: dict) -> bool:
        """Delegate: put cache_control on a message's last text block."""
        return _shared_mark_message_tail(msg)

    def _apply_anthropic_conversation_cache_control(self: HTTPXOpenAIClient, message_dicts: list) -> None:
        """Mark the growing conversation tail for multi-turn caching (delegates).
        Gated by the caller on ``prompt_cache_mode``."""
        _shared_mark_conversation_tail(message_dicts)

    @classmethod
    def _cap_anthropic_cache_control(cls, message_dicts: list, tools: Optional[list]) -> None:
        """Delegate: keep at most ANTHROPIC_MAX_CACHE_BLOCKS cache_control blocks
        across tools + messages (Anthropic prefix order), in-place."""
        cap_cache_control([tools, message_dicts])

    def _postprocess_messages_for_provider(self: HTTPXOpenAIClient, message_dicts: list) -> None:
        """Post-process serialized messages for the model's declared dialect.

        ``assistant_reasoning_field == "reasoning_content"`` fills that field on
        ALL assistant messages (empty string included), otherwise it is
        stripped — it is not part of the OpenAI Chat Completions schema.

        ``prompt_cache_marker_style == "anthropic"``: inject cache_control on
        system messages (and the conversation tail) for prompt caching.

        Modifies message_dicts in-place.
        """
        if self._marker_style() == MARKER_STYLE_ANTHROPIC:
            self._apply_anthropic_cache_control(message_dicts)
            # Conversation-tail caching for multi-turn agents — shared policy
            # (multi_turn seeds from turn 1; auto/None only once real history
            # exists; task_sequence/one_shot/off opt out).
            if anthropic_cache_conversation(
                self.prompt_cache_mode, messages_have_history(message_dicts)
            ):
                self._apply_anthropic_conversation_cache_control(message_dicts)

        if self.assistant_reasoning_field == "reasoning_content":
            # Ensure ALL assistant messages carry the field (DeepSeek & co.).
            # With tools in the request the REAL text has to come back, not
            # just the key — an empty string satisfies the schema while losing
            # the chain of thought, and the model then re-derives it on every
            # turn. Since the text is stored once, it may sit in the artifacts
            # instead of on the message, so ask the shared reader first; "" is
            # only the last resort that keeps the field present.
            for msg in message_dicts:
                if msg.get("role") == "assistant" and not msg.get("reasoning_content"):
                    msg["reasoning_content"] = thinking_text(msg)
        else:
            # "omit": strip reasoning_content (non-standard field)
            for msg in message_dicts:
                msg.pop("reasoning_content", None)

        # reasoning_details round-trip is governed by the per-model config field
        # `reasoning_details_mode` (see __init__) — NOT by model-name detection.
        #
        #   keep_all  → keep on every assistant message. OpenAI reasoning models
        #               need the full encrypted chain (latest item verified
        #               against prior ones); also avoids re-reasoning.
        #   strip     → drop entirely.
        #   keep_last → (default) keep only on the most recent assistant message.
        #               Correct for Gemini: thought signatures are validated for
        #               the CURRENT turn only; accumulating stale encrypted blocks
        #               raises the 400 surface + cost. NOT a standalone fix for
        #               "Corrupted thought signature" 400s (a known Gemini 3.x
        #               parallel-call bug — see the body-400 signature-bypass
        #               retry in the request loop).
        #
        # History-mutation interplay (rd_orphaned, set by
        # utils/reasoning_artifacts.invalidate_reasoning_artifacts when
        # compaction/summarization rewrote history and removed a message's
        # chain predecessors):
        #   keep_all  → an orphaned message's reasoning_details are stripped:
        #               its chain is broken beyond repair, and sending a
        #               partial chain is exactly the "encrypted content could
        #               not be verified" 400. Items generated on LATER turns
        #               (after the reset request ran clean) form a fresh chain
        #               and are kept. That includes the OPEN tool-use turn
        #               (at a pre_llm_call hook the flagged turn is usually
        #               that one): Claude with preserved thinking binds a block to the
        #               history it was produced in, so after the edit the
        #               block is a 400 where Anthropic enforces the check,
        #               while a tool turn without its thinking is accepted
        #               (measured 2026-11-05, Sonnet 5.5 via OpenRouter).
        #               ponytail: Claude without preserved thinking wanted it
        #               echoed; none is configured -- a declared per-model key
        #               if one comes back.
        #   keep_last → flag ignored: the latest signature is still required
        #               for the open Gemini tool round-trip; older ones are
        #               stripped here anyway. (Contract of
        #               utils/reasoning_artifacts, which sets the flag.)
        # Which messages may replay at all is the shared policy, used by all
        # three routes — the flag is the only thing this route adds on top.
        # The flag is ALWAYS popped below — it never reaches a provider.
        mode = self.reasoning_details_mode
        may_replay = reasoning_replay_flags(message_dicts, mode)
        try:
            for msg, replay in zip(message_dicts, may_replay):
                if msg.get("role") != "assistant":
                    continue
                orphaned = mode == "keep_all" and msg.get("rd_orphaned")
                if not replay or orphaned:
                    msg.pop("reasoning_details", None)
        finally:
            for msg in message_dicts:
                msg.pop("rd_orphaned", None)

        # LAST, deliberately: a lowered developer note becomes a `system`
        # message here, and mark_last_system above picks system messages. A
        # note that changes every turn must not carry the cache breakpoint, so
        # the markers have to run while it still says `developer`. (The tail
        # marker skips developer notes by itself -- cache_key.py -- because it
        # takes the last message whatever its role.)
        self._apply_developer_rung(message_dicts)

    def _apply_developer_rung(self: HTTPXOpenAIClient, message_dicts: list) -> None:
        """Rewrite developer messages to the rung this endpoint takes.

        The wire format has the role -- "with o1 models and newer, `developer`
        messages replace the previous `system` messages" -- but this client
        points at whatever ``base_url`` says. OpenRouter documents only
        user/assistant/system/tool, and an OpenAI-compatible host may be
        llama.cpp, whose chat template renders a role it does not know as
        nothing at all: the note would vanish with a 200 and no log line. So
        `system` is the default and the model entry opts up.
        """
        # capabilities is a ModelCapabilitiesConfig, or the empty dict __init__
        # substitutes for None -- getattr answers both.
        declared = getattr(self.capabilities, "developer_role", None)
        rung = resolve_rung(declared, ceiling=DEVELOPER, default=SYSTEM,
                            route=f"the endpoint at {self.base_url}")
        # No early return on the developer rung any more: a note that asks (the
        # last, and later the one the model answered: notes_that_ask) rides the
        # user rung whatever the route allows, because a request ending on
        # something that demands no answer gets none. The
        # rule and its measurement live in message_roles.rung_for_position --
        # this route learned it an hour after the Responses route, from a
        # review, and that hour is the argument for it living in one place.
        asking = notes_that_ask(message_dicts)
        opener = conversation_opener(message_dicts)
        for msg in message_dicts:
            msg.pop("injected_by", None)  # read by conversation_opener, never sent
            if msg.get("role") != DEVELOPER:
                continue
            content = msg.get("content")
            target = rung_for_position(rung, last=id(msg) in asking, opens=msg is opener)
            if target != USER:
                msg["role"] = target
                continue
            msg["role"] = USER
            if isinstance(content, list):
                msg["content"] = [{"type": "text", "text": NOTE_OPEN}, *content,
                                  {"type": "text", "text": NOTE_CLOSE}]
            else:
                msg["content"] = as_note(content if isinstance(content, str) else "")

    def _build_reasoning_param(self: HTTPXOpenAIClient) -> dict | None:
        """Build the ``reasoning`` parameter for providers that support it.

        OpenRouter (and the OpenAI o-series API) accept::

            "reasoning": {"effort": "high"}

        Maps ``thinking_level`` (from config) → ``effort`` value.
        ``thinking_budget`` maps to ``max_tokens`` inside ``reasoning``.
        OpenRouter treats ``effort`` and ``max_tokens`` as mutually exclusive
        ("one of the following, not both"), so when both are configured only
        ``effort`` is sent.

        Returns:
            Dict suitable for ``payload["reasoning"]``, or *None* if no
            thinking parameters are configured (then NO reasoning field is
            sent and the provider default applies).
        """
        if not self.thinking_level and not self.thinking_budget:
            return None

        reasoning: dict[str, Any] = {}
        if self.thinking_level:
            reasoning["effort"] = self.thinking_level
            if self.thinking_budget:
                logger.debug(
                    "thinking_budget=%s dropped: effort and max_tokens are "
                    "mutually exclusive in the reasoning param (model=%s)",
                    self.thinking_budget, self.model,
                )
        elif self.thinking_budget:
            reasoning["max_tokens"] = self.thinking_budget
        return reasoning

    @staticmethod
    def _reasoning_text_from_details(blocks: Any) -> str:
        """Plain thinking text carried inside ``reasoning_details`` blocks.

        Which block type keeps its text in which field is decided once, in
        ``reasoning_artifacts.thinking_text_from_details``; this is the name
        the client calls it by. Accepts the streaming accumulator
        (index -> block) or a plain list.

        Why it exists: three names carry one payload — DeepSeek sends
        ``reasoning_content``, OpenRouter sends ``reasoning``, and both routes
        also carry the text inside ``reasoning_details``. Measured over 4.000
        stored answers before the fix, ``reasoning_content`` was filled in NONE
        of them while the text was present in 52. Reading a single name meant
        receiving the thinking and dropping it on the floor.
        """
        return thinking_text_from_details(blocks)

    def _filter_audio_from_content(self: HTTPXOpenAIClient, content: Any) -> Any:
        """Filter and normalize content for OpenAI API.

        Uses shared openai_utils for consistent normalization across all OpenAI clients.
        Respects model capabilities - if model supports audio/video, keeps that content.

        Args:
            content: Message content (str, list, or dict)

        Returns:
            Normalized content for OpenAI API
        """
        return openai_utils.normalize_message_content(content, **self._takes())

    def _takes(self: HTTPXOpenAIClient) -> dict[str, Any]:
        """What the model and the provider behind the route take, as the converters' keywords."""
        return {"allow_audio": bool(getattr(self.capabilities, "audio_input", False)),
                "allow_video": bool(getattr(self.capabilities, "video_input", False)),
                "limits": self._media_limits()}

    def _wire_content(self: HTTPXOpenAIClient, message: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Put the message's content into the form of the API; for a tool result with media in it, their user message."""
        content = message.get("content")
        if message.get("role") == "tool" and isinstance(content, list):
            message["content"], shown = openai_utils.tool_result_content(content, message.get("name"), **self._takes())
            return shown
        if "content" in message:
            message["content"] = self._filter_audio_from_content(content)
        return None

    def _serialize_messages(self: HTTPXOpenAIClient, messages: list) -> list[dict[str, Any]]:
        """Serialize ChatMessage/dict history into API-ready message dicts (runs in worker thread)."""
        result: list[dict[str, Any]] = []
        injections = openai_utils.ToolRunInjections()
        for msg in messages:
            if hasattr(msg, "model_dump"):
                d = msg.model_dump(exclude_none=True, mode="json")
                # Remove multimodal_content from serialized dict - it's processed separately
                d.pop("multimodal_content", None)
                shown = self._wire_content(d)
                # Whitelist only API-accepted fields, sanitize tool_calls
                d = self._sanitize_message_for_api(d)
                self._own_reasoning_only(d, msg)
                own_tool_call_signatures_only(d, msg, self.model)
                injections.add(result, d)
                if shown:
                    injections.hold(shown)

                # A tool result's images follow the run of tool messages as a user message
                if getattr(msg, "role", None) == "tool" and getattr(msg, "multimodal_content", None):
                    injection = self._create_multimodal_injection(msg)
                    if injection:
                        injections.hold(injection)
            elif isinstance(msg, dict):
                d = dict(msg)
                shown = self._wire_content(d)
                d = self._sanitize_message_for_api(d)
                self._own_reasoning_only(d, msg)
                own_tool_call_signatures_only(d, msg, self.model)
                injections.add(result, d)
                if shown:
                    injections.hold(shown)
            else:
                injections.add(result, dict(msg))
        injections.flush(result)
        return result

    async def _prepare_request(
        self: HTTPXOpenAIClient,
        messages: list,
        tools: list,
        *,
        is_streaming: bool,
        response_format: Optional[ResponseFormat] = None,
    ) -> _PreparedRequest:
        """Build the request payload, resolve OpenRouter pinning, and fire pre-request hooks."""
        self._require_response_format(response_format)

        # NOTE: model_dump() is CPU-intensive for large messages (can take 150ms+ for 30+ messages)
        # Run in thread pool to avoid blocking event loop
        message_dicts = await asyncio.to_thread(self._serialize_messages, messages)
        self._postprocess_messages_for_provider(message_dicts)
        # The key is resolved BEFORE the block split: the segment ladder needs it
        # for the registry. From the ORIGINAL messages, not message_dicts: the
        # rung step in the postprocess above has dropped `injected_by` from them,
        # and without the marker the derivation takes a plugin block rebuilt on
        # every call for prompt.
        resolved_cache_key = (
            derive_prompt_cache_key(self.prompt_cache_key, messages)
            if self.prompt_cache_key else None
        )
        self._apply_cache_breakpoints(message_dicts, resolved_cache_key)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": message_dicts,
            "stream": is_streaming,
            **({"stream_options": {"include_usage": True}} if is_streaming else {}),
            **self.extra_params,
        }

        # Thinking/reasoning config for thinking models (OpenRouter, DeepSeek, etc.)
        reasoning = self._build_reasoning_param()
        if reasoning:
            payload["reasoning"] = reasoning

        # Service tier (e.g. Google Flex via OpenRouter)
        if self.service_tier:
            payload["service_tier"] = self.service_tier

        self._apply_gateway_extras(payload, resolved_cache_key)

        # Provider routing (OpenRouter): the known backend as a hard pin, so
        # the prompt cache stays warm. Only honored by OpenRouter. ``pinned``
        # lives on the per-request object, never on self: one client serves parallel runs.
        pinned = False
        provider: Optional[dict] = None
        if self._is_openrouter:
            provider = await openrouter_routing.routing_pinned_to_last_backend(
                self.provider_routing, messages, self.base_url, self._verify,
                recent_backend=self.recent_backend(),
            )
            if provider:
                payload["provider"] = routing_on_the_wire(provider)
            pinned = provider is not self.provider_routing

        # Add max_tokens if configured (limits output length)
        if self.max_tokens:
            payload["max_tokens"] = self.max_tokens

        # Sampling temperature, only if explicitly configured (0.0 is a
        # valid value -> check for None, not falsy). Reasoning models do not
        # accept the param: exactly when a reasoning field is sent, do NOT
        # send it -- otherwise a 400.
        # (Same predicate as the payload build -- the guards used to diverge
        # and thinking_budget=0 suppressed temperature although no reasoning
        # field was sent. Applies ON PURPOSE to effort="none" as well: OpenAI
        # hybrids reject temperature != 1 even with thinking switched off --
        # suppress conservatively.)
        if self.temperature is not None:
            if reasoning is not None:
                logger.debug(
                    "temperature=%s ignored (reasoning model, model=%s)",
                    self.temperature, self.model,
                )
            else:
                payload["temperature"] = self.temperature

        self._apply_tool_fields(payload, tools, message_dicts)
        if self._marker_style() == MARKER_STYLE_ANTHROPIC:
            # After every marker is placed and capped: one ttl on all of them.
            stamp_cache_ttl([payload.get("tools"), message_dicts], self.prompt_cache_ttl)
        if response_format is not None:
            payload["response_format"] = chat_completions_response_format(response_format)

        # Content-filter thresholds, sent whenever they are configured
        if self.safety_settings:
            payload["safety_settings"] = [
                {"category": category, "threshold": threshold}
                for category, threshold in self.safety_settings.items()
            ]

        url = f"{self.base_url}/chat/completions"

        # Notify pre-request hook (LLM-client level)
        await self._notify_pre_request({
            "provider": "openai_httpx",
            "model": self.model,
            "url": url,
            "payload": payload,
            "is_streaming": is_streaming,
            "timestamp_ms": time.time() * 1000,
        })

        return _PreparedRequest(
            payload=payload,
            url=url,
            pinned=pinned,
            provider=provider,
        )
