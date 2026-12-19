"""The Messages API request: thinking, messages (with the replay of earlier thinking blocks and the
lowering of developer messages), tools and their schemas, prompt-cache caps, sampling, the output
config, and the usage of an answer."""

from __future__ import annotations

import json
import logging
import uuid
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from agent_system.llm.cache_key import (
    CACHE_BP_SENTINEL,
    anthropic_cache_conversation,
    cap_cache_control,
    mark_conversation_tail,
    mark_last_text_block,
    mark_last_tool,
    messages_have_history,
    stamp_cache_ttl,
    strip_cache_breakpoints,
)
from agent_system.llm.message_roles import (
    DEVELOPER,
    NOTE_CLOSE,
    NOTE_OPEN,
    USER,
    developer_turn,
    resolve_rung,
)
from agent_system.llm.models import (
    ChatMessage,
)
from agent_system.llm.structured_output import ResponseFormat
from agent_system.utils.json_utils import repair_json
from agent_system.utils.reasoning_artifacts import RD_ORPHANED_FLAG
from plugins.llm_common.model_dialects import (
    reasoning_replay_flags,
)

from . import anthropic_utils, thinking_layout

if TYPE_CHECKING:
    from .anthropic_client import AnthropicAsyncClient

# one logger, as before the split
logger = logging.getLogger("plugins.llm_anthropic.anthropic_client")


class AnthropicPayloadMixin:
    """Everything a Messages API request is built from, and the usage it reports."""

    def _build_thinking_param(self: "AnthropicAsyncClient") -> Dict[str, Any]:
        """Thinking config for this model, per its declared request shape.

        Newer models take only ``{"type": "adaptive"}`` and 400 on a fixed
        budget; older ones still require ``budget_tokens``. Sending the wrong
        shape fails the request outright, and the model NAME is not allowed to
        decide it: the entry declares ``thinking_request_shape``, so the next
        family is a config line instead of a table in here.

        ``thinking_budget`` stays a config field for the budget models (and as a
        soft-cap indicator elsewhere) but must NOT be sent to adaptive ones.
        """
        if self.thinking_request_shape == "adaptive":
            if self.thinking_budget:
                logger.debug(
                    "thinking_budget=%s ignored: %s is declared "
                    "thinking_request_shape=adaptive",
                    self.thinking_budget, self.model,
                )
            return {"type": "adaptive"}
        return {"type": "enabled", "budget_tokens": self.thinking_budget or 8192}

    @staticmethod
    def _serialize_thinking_blocks(message: Any) -> List[Dict[str, Any]]:
        """Verbatim copy of every thinking/redacted_thinking block, in order and
        with its position among the answer's blocks (thinking_layout.capture).

        A partial echo is a 400 ("...blocks in the latest assistant message
        cannot be modified"), and so is a block moved: copy everything, unchanged.
        """
        return thinking_layout.capture(getattr(message, "content", None))

    def _replayable_thinking(self: "AnthropicAsyncClient", msg: ChatMessage,
                             allowed: bool = True) -> List[Dict[str, Any]]:
        """This message's thinking blocks, if they may be replayed (positions kept).

        Another model's blocks go back unchanged: Anthropic drops the ones the
        model cannot read, unbilled, and a newer model reads an older one's
        (Opus 5.5 reads Sonnet/Haiku 5.5, Fable 5.1 reads Opus 5.5). Removing
        them here cost that reasoning and, per the docs, risks ordering or
        signature 400s. They used to be dropped on a refuted billing premise.

        ``allowed`` is this turn's verdict from ``reasoning_details_mode``
        (keep_all / keep_last / strip): thinking blocks ARE this route's
        reasoning round trip — it carries them on ``ChatMessage.thinking_blocks``
        instead of ``reasoning_details``, so the declared key governs them.
        """
        blocks = getattr(msg, "thinking_blocks", None)
        if not blocks or not allowed:
            return []
        # A history mutation before this turn orphaned it (rd_orphaned, set by
        # utils/reasoning_artifacts): its blocks are bound to the history before
        # the edit, so they go -- in every mode (``allowed`` already applied the
        # mode) and also on a turn still waiting for its tool results, which
        # Claude models with preserved thinking accept without it.
        if getattr(msg, RD_ORPHANED_FLAG, None):
            return []
        return thinking_layout.sendable(blocks)

    def _convert_messages(
        self: "AnthropicAsyncClient", messages: List[ChatMessage]
    ) -> tuple[Optional[str | List[Dict[str, Any]]], List[Dict[str, Any]]]:
        """Convert ChatMessage list to Anthropic format.
        
        Returns:
            (system_prompt, messages_list)
            system_prompt is a string or list of content blocks (with cache_control)
        """
        system_prompt: Optional[str] = None
        converted_messages: List[Dict[str, Any]] = []
        may_replay = reasoning_replay_flags(messages, self.reasoning_details_mode)

        # A tool result's images go in as a user message AFTER the whole run of
        # tool results: right after its own result, a non-last one of parallel
        # calls ended up between them ([tool_result, image, tool_result] once
        # the user turns merge), and tool_result blocks must come first.
        held_injections: List[Dict[str, Any]] = []
        for index, msg in enumerate(messages):
            role = msg.role
            if role != "tool" and held_injections:
                converted_messages.extend(held_injections)
                held_injections.clear()

            # Extract system message(s) - Anthropic only supports a single system param
            if role == "system":
                text = msg.content if isinstance(msg.content, str) else msg.get_text_content()
                if system_prompt:
                    system_prompt += "\n" + text
                else:
                    system_prompt = text
                continue
            
            # A developer note: the RUN talking to the model mid-conversation.
            # The Messages API has no role for it -- "there is no `system` role
            # for input messages" -- so it rides the lowest rung: a user turn in
            # <developer_note> tags. The top-level system parameter is the wrong
            # home for it, and not because of style: a note hoisted up there
            # reads as if it had held since the first turn, and the whole reason
            # to send it mid-run is that it did not.
            if role == DEVELOPER:
                # Built as `developer` and lowered at the END of this function,
                # after the cache markers: while it says `developer` they look
                # past it, and a note must never carry a breakpoint -- its text
                # is rewritten every call, so the marked prefix would differ
                # every turn and the cache would never hit again.
                if isinstance(msg.content, list):
                    converted_messages.append({
                        "role": DEVELOPER,
                        "content": anthropic_utils.normalize_content_list(msg.content)})
                else:
                    converted_messages.append({
                        "role": DEVELOPER,
                        "content": msg.content if isinstance(msg.content, str)
                        else msg.get_text_content()})
                continue

            # Map roles
            if role == "assistant":
                anthropic_role = "assistant"
            else:
                anthropic_role = "user"
            
            # Handle tool results
            if role == "tool":
                # Tool results need to be converted to tool_result content blocks
                tool_result_content = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id or "",
                    "content": msg.content if isinstance(msg.content, str) else msg.get_text_content()
                }
                converted_messages.append({
                    "role": "user",
                    "content": [tool_result_content]
                })
                
                # Inject multimodal content as separate user message if present
                if msg.multimodal_content:
                    from agent_system.utils.multimodal_tool_content import (
                        check_vision_support,
                        create_anthropic_multimodal_injection,
                    )
                    # Anthropic Claude models generally support vision, so an
                    # unset capabilities means "allow" here. getattr because
                    # test doubles and partially built clients turn up on this
                    # path — the factory does wire capabilities through.
                    _caps = getattr(self, "capabilities", None)
                    supports_vision = check_vision_support(_caps) if _caps else True
                    injection = create_anthropic_multimodal_injection(
                        msg, supports_vision=supports_vision, model_name=self.model
                    )
                    if injection:
                        held_injections.append(injection)

                continue
            
            # Handle assistant messages with tool calls
            if role == "assistant" and msg.tool_calls:
                content_blocks: List[Dict[str, Any]] = []

                # Add text content if present
                text_content = msg.content if isinstance(msg.content, str) else msg.get_text_content()
                if text_content:
                    content_blocks.append({"type": "text", "text": text_content})
                
                # Add tool_use blocks
                for tool_call in msg.tool_calls:
                    func = tool_call.get("function", {})
                    args_str = func.get("arguments", "{}")
                    try:
                        args = json.loads(args_str) if isinstance(args_str, str) else args_str
                    except json.JSONDecodeError:
                        repaired = repair_json(args_str)
                        args = repaired if repaired is not None and isinstance(repaired, dict) else {}
                    
                    content_blocks.append({
                        "type": "tool_use",
                        "id": tool_call.get("id", f"call_{uuid.uuid4().hex[:16]}"),
                        "name": func.get("name", ""),
                        "input": args
                    })
                
                # The thinking blocks back where the model wrote them (a
                # progress update sits before the tool_use it introduces): they
                # have to come back complete and unmodified, order included.
                converted_messages.append({
                    "role": "assistant",
                    "content": thinking_layout.interleave(
                        self._replayable_thinking(msg, may_replay[index]), content_blocks)
                })
                continue

            # Handle multimodal content
            if isinstance(msg.content, list):
                content_blocks = anthropic_utils.normalize_content_list(msg.content)
                
                converted_messages.append({
                    "role": anthropic_role,
                    "content": content_blocks
                })
            else:
                # Simple text content. An assistant turn that carried thinking
                # blocks keeps them here too, so the echo stays complete across
                # the whole history — but only alongside real text: blocks with
                # no content would produce an empty assistant message.
                replay = (
                    self._replayable_thinking(msg, may_replay[index])
                    if anthropic_role == "assistant" else []
                )
                if replay and isinstance(msg.content, str) and msg.content:
                    converted_messages.append({
                        "role": anthropic_role,
                        "content": thinking_layout.interleave(
                            replay, [{"type": "text", "text": msg.content}]),
                    })
                else:
                    converted_messages.append({
                        "role": anthropic_role,
                        "content": msg.content or ""
                    })
        converted_messages.extend(held_injections)

        # Strip cache breakpoint sentinels (safety net, on the CONVERTED
        # output -- session messages stay untouched): the native Anthropic
        # path uses cache_control (not the OpenAI sentinel breakpoints); a
        # sentinel marker must never reach the model (see cache_key.py).
        if isinstance(system_prompt, str) and CACHE_BP_SENTINEL in system_prompt:
            system_prompt = strip_cache_breakpoints(system_prompt)
        for cm in converted_messages:
            content = cm.get("content")
            if isinstance(content, str) and CACHE_BP_SENTINEL in content:
                cm["content"] = strip_cache_breakpoints(content)
            elif isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    # text blocks carry "text", tool_result blocks carry "content"
                    for key in ("text", "content"):
                        val = block.get(key)
                        if isinstance(val, str) and CACHE_BP_SENTINEL in val:
                            block[key] = strip_cache_breakpoints(val)

        # Prompt caching (geteilte Anthropic-Policy, s. cache_key.py):
        # Mark the system prefix as a cache_control breakpoint; on multi-turn
        # also the growing conversation tail (this used to be missing in the
        # native path -- so provider=anthropic did NOT cache the history,
        # while or-claude-sonnet via OpenRouter did -> now consistent).
        if self.enable_prompt_caching and system_prompt:
            if isinstance(system_prompt, str):
                system_prompt = [{"type": "text", "text": system_prompt}]
            mark_last_text_block(system_prompt)
            # multi_turn from round 1; auto/None only with real history. System +
            # tool + tail stay <= 4 blocks; the cap at the assembly point
            # (chat / chat_tools_streaming) enforces the hard limit anyway.
            if anthropic_cache_conversation(
                self.prompt_cache_mode, messages_have_history(converted_messages)
            ):
                mark_conversation_tail(converted_messages)

        # AFTER the markers, never before: this format has no `developer` role
        # at all ("there is no `system` role for input messages" either), so a
        # note becomes a tagged user turn -- but only once nothing is left that
        # would put a cache breakpoint on it.
        self._lower_developer_messages(converted_messages)
        return system_prompt, converted_messages

    def _lower_developer_messages(self: "AnthropicAsyncClient",
                                  converted_messages: List[Dict[str, Any]]) -> None:
        """Rewrite developer notes to the rung the Messages API permits.

        resolve_rung for the warning as much as for the answer: the ceiling
        here is `user`, so a model entry claiming `developer` can only be a
        mistake, and ignoring it in silence is how a mistake survives.
        """
        # getattr twice: test doubles and partially built clients reach this
        # path without a `capabilities` attribute at all -- the same reason the
        # vision check a few lines up spells it out.
        rung = resolve_rung(
            getattr(getattr(self, "capabilities", None), "developer_role", None),
            ceiling=USER, default=USER, route="the Anthropic Messages API")
        for message in converted_messages:
            if message.get("role") != DEVELOPER:
                continue
            message["role"] = rung
            content = message.get("content")
            if isinstance(content, list):
                message["content"] = [{"type": "text", "text": NOTE_OPEN}, *content,
                                      {"type": "text", "text": NOTE_CLOSE}]
            else:
                _role, message["content"] = developer_turn(
                    content if isinstance(content, str) else "", rung)

    def _convert_tools(self: "AnthropicAsyncClient", tools: List[Dict]) -> List[Dict[str, Any]]:
        """Convert OpenAI tool schema to Anthropic format."""
        anthropic_tools = []
        
        for tool in tools:
            if tool.get("type") != "function":
                continue
            
            func = tool.get("function", {})
            params = func.get("parameters", {})
            
            # Clean schema for Anthropic (similar to Gemini)
            input_schema = self._clean_schema(params)
            
            anthropic_tools.append({
                "name": func.get("name", ""),
                "description": func.get("description", ""),
                "input_schema": input_schema
            })
        
        # Prompt caching: mark the last tool definition (shared policy)
        if self.enable_prompt_caching:
            mark_last_tool(anthropic_tools)

        return anthropic_tools

    def _clean_schema(self: "AnthropicAsyncClient", schema: Dict) -> Dict:
        """Clean JSON schema for Anthropic compatibility.

        NOT llm_common's ``sanitize_schema_for_gemini``, although it looks like
        a fourth copy of it. Measured over the same four schemas (a pydantic
        tool signature, a nested array of objects, enum/const, a oneOf union):
        0 of 4 came out the same. Anthropic's ``input_schema`` IS JSON Schema
        and keeps ``minimum``, ``maximum``, ``pattern``, ``format``, ``const``
        and ``oneOf``; the Gemini dialect deletes all of them and appends their
        values to the description as prose. Unifying would hand Claude tools
        whose constraints are only a hint — a loss, for no bug.
        """
        if not schema:
            return {"type": "object", "properties": {}}
        
        cleaned = {}
        
        for key, value in schema.items():
            # Skip unsupported fields
            if key in ("additionalProperties", "examples", "$schema", "$id"):
                continue
            
            if key == "properties" and isinstance(value, dict):
                cleaned["properties"] = {
                    k: self._clean_schema(v) for k, v in value.items()
                }
            elif key == "items" and isinstance(value, dict):
                cleaned["items"] = self._clean_schema(value)
            elif isinstance(value, dict):
                cleaned[key] = self._clean_schema(value)
            else:
                cleaned[key] = value
        
        return cleaned

    def _extract_usage(self: "AnthropicAsyncClient", usage) -> Dict[str, Any]:
        """Extract usage info in OpenAI-compatible format."""
        if not usage:
            return {}
        return anthropic_utils.usage_to_openai(usage)

    def _cap_anthropic_cache(
        self: "AnthropicAsyncClient",
        system_prompt: Optional[str | List[Dict[str, Any]]],
        converted_messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Defense in depth: at most 4 cache_control blocks across system + tools +
        messages (Anthropic prefix order). No-op without caching. Shared
        policy (cache_key.cap_cache_control)."""
        if not self.enable_prompt_caching:
            return
        groups = [
            tools or [],
            system_prompt if isinstance(system_prompt, list) else [],
            converted_messages,
        ]
        cap_cache_control(groups)
        stamp_cache_ttl(groups, self.prompt_cache_ttl)

    def _add_sampling(self: "AnthropicAsyncClient",
                      request_kwargs: Dict[str, Any], *also: str) -> None:
        """temperature/top_p/top_k where the model takes them.

        A thinking model refuses sampling changes with a 400, and an adaptive
        one (the 5.x models) thinks whether asked or not -- omitting the
        ``thinking`` field there means adaptive thinking, not none. The guard
        used to ask include_thinking only, so a "no thinking" entry forwarded a
        temperature its model refuses.
        """
        thinks = self.include_thinking or self.thinking_request_shape == "adaptive"
        for key in ("temperature", "top_p", "top_k", *also):
            if key not in self.extra_params:
                continue
            if thinks and key in ("temperature", "top_p", "top_k"):
                logger.debug("%s=%s dropped (the model thinks, model=%s)",
                             key, self.extra_params[key], self.model)
                continue
            request_kwargs[key] = self.extra_params[key]

    def _add_output_config(self: "AnthropicAsyncClient", request_kwargs: Dict[str, Any],
                           response_format: Optional[ResponseFormat]) -> None:
        """``output_config``: the structured answer's format, and ``effort``
        from the entry's ``thinking_level`` -- the knob that sets how much a 5.x
        model thinks, where a budget is refused."""
        config: Dict[str, Any] = {}
        if self.thinking_level:
            config["effort"] = self.thinking_level
        if response_format is not None:
            config.update(self._output_config(response_format))
        if config:
            request_kwargs["output_config"] = config

    @staticmethod
    def _output_config(response_format: ResponseFormat) -> Dict[str, Any]:
        """``output_config`` for a structured answer. The schema goes as the caller wrote it:
        the API refuses one it cannot enforce (an object without ``additionalProperties:
        false``, say) with a 400 -- loud, where rewriting it would quietly change the contract."""
        return {"format": {"type": "json_schema", "schema": response_format.schema}}
