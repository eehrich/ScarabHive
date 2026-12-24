"""The ``input`` items of a Responses request: content parts, media left out, earlier turns replayed as they came."""
from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any, Optional

from agent_system.llm.cache_key import strip_cache_breakpoints
from agent_system.llm.message_roles import ASSISTANT, DEVELOPER, SYSTEM, TOOL, USER
from agent_system.llm.models import ContentPart, content_as_text, leave_out, read_part
from agent_system.utils.fields import field_of
from agent_system.utils.multimodal_media import MediaLimits, fit_part
from agent_system.utils.reasoning_artifacts import RESPONSES_ITEMS_FORMAT, carries_proof
from plugins.llm_common.model_dialects import reasoning_replay_flags
from plugins.llm_common.openai_utils import input_audio_item, media_address, media_limits

if TYPE_CHECKING:
    from .openai_responses_client import OpenAIResponsesClient

logger = logging.getLogger(__name__)

#: The containers OpenAI documents for ``input_audio``. Another one goes out with a warning: a gateway's backend may take
#: it, and a refusal is better than audio that is silently missing.
RESPONSES_AUDIO_FORMATS = ("mp3", "wav")


class ResponsesInputMixin:
    """ChatMessage list -> Responses ``input`` items."""

    @property
    def _supports_audio_input(self: "OpenAIResponsesClient") -> bool:
        return bool(getattr(self.capabilities, "audio_input", False)) if self.capabilities else False

    @property
    def _supports_vision(self: "OpenAIResponsesClient") -> bool:
        from agent_system.utils.multimodal_tool_content import check_vision_support
        return check_vision_support(self.capabilities)

    @property
    def _media_limits(self: "OpenAIResponsesClient") -> MediaLimits:
        return media_limits(self.model, self.base_url, self.prompt_cache_marker_style)

    def _drop_media(self: "OpenAIResponsesClient", part: ContentPart, reason: str) -> dict:
        """The text that says a media part is missing. Never the payload as text, which a model reads and judges as if
        it had heard it."""
        self.dropped_media_parts += 1
        return {"type": "input_text", "text": leave_out(part, reason, model=self.model)}

    def _content_to_parts(self: "OpenAIResponsesClient", content: Any, role: str) -> Any:
        """The content as Responses parts; a string stays one."""
        if not isinstance(content, list):
            return content if content is not None else ""
        return [wire for item in content for wire in self._input_items(item)]

    def _input_items(self: "OpenAIResponsesClient", item: Any) -> list[dict]:
        """One part in Responses form; behind an image made smaller for the provider, a line that says so."""
        if isinstance(item, dict) and item.get("type") == "input_file":
            return [item]  # the one part of this wire that read_part has no kind for
        given = read_part(item)
        sent = (given.kind == "image" and self._supports_vision) or (given.kind == "audio" and self._supports_audio_input)
        part, note = fit_part(given, self._media_limits) if sent else (given, None)
        if part is None:
            return [self._drop_media(given, note or "")]
        wire = [self._input_item(part)]
        return [*wire, {"type": "input_text", "text": note}] if note else wire

    def _input_item(self: "OpenAIResponsesClient", part: ContentPart) -> dict:
        if part.kind in ("text", "text_file"):
            return {"type": "input_text", "text": strip_cache_breakpoints(part.as_text())}
        if part.kind == "image":
            if not self._supports_vision:
                return self._drop_media(part, "model has no image_input capability")
            url = media_address(part)
            if not url:
                return self._drop_media(part, "no usable image data (neither image_url nor source)")
            return {"type": "input_image", "image_url": url, **({"detail": part.detail} if part.detail else {})}
        if part.kind == "audio":
            if not self._supports_audio_input:
                return self._drop_media(part, "model has no audio_input capability")
            audio = input_audio_item(part)
            if not audio:
                return self._drop_media(part, "no usable audio data (neither audio_url nor base64 source)")
            if (fmt := audio["input_audio"]["format"]) not in RESPONSES_AUDIO_FORMATS:
                logger.warning("Responses input_audio: format %r is outside the officially supported set %s -- "
                               "passing through to the provider.", fmt, RESPONSES_AUDIO_FORMATS)
            return audio
        if part.kind == "video":
            return self._drop_media(part, "the Responses API has no video input item")
        return self._drop_media(part, "unknown kind of content")

    def _extract_verbatim_items(self: "OpenAIResponsesClient",
                                msg: Any, model: Optional[str] = None) -> Optional[list]:
        """The output items of an own earlier turn, or None for one that is to be rebuilt.

        The encrypted payload is bound to the model that wrote it. So is a block another model of an alias answered,
        when this request goes to *model*, unless it is plain text, which binds to none. A message can carry several
        blocks (the validator merges assistant turns), and one foreign block makes all of it foreign: replayed in part,
        a tool result would lack its call.
        """
        collected: list = []
        for block in (field_of(msg, "reasoning_details") or []):
            if isinstance(block, dict) and block.get("format") == RESPONSES_ITEMS_FORMAT:
                if block.get("model") != self.model:
                    return None
                if (model and model != self.model and block.get("served_model") != model
                        and carries_proof(block.get("items"))):
                    return None
                items = block.get("items")
                if isinstance(items, list) and items:
                    collected.extend(items)
        if not collected:
            return None
        # Every call needs its output and every output its call. They differ in a message merged from two routes, and
        # where the loop or a plugin took a call away after the answer.
        replayed = {item.get("call_id") or item.get("id") for item in collected
                    if isinstance(item, dict) and item.get("type") == "function_call"}
        if replayed != {field_of(call, "id") for call in (field_of(msg, "tool_calls") or [])}:
            return None
        return collected

    def _messages_to_input(self: "OpenAIResponsesClient",
                           messages: list, model: Optional[str] = None) -> list:
        """The input items of a history.

        An own turn goes back as the items it came as, if ``reasoning_details_mode`` lets it. Any other is rebuilt from
        content and calls, without reasoning: it cannot verify here, and the chain starts anew.
        """
        may_replay = reasoning_replay_flags(messages, self.reasoning_details_mode)
        items: list = []
        for index, msg in enumerate(messages):
            role = field_of(msg, "role")
            content = field_of(msg, "content")

            # A developer item stays one here, and its cache sentinels stay in the text: _build_payload sets the markers
            # and then the role, in that order.
            if role in (SYSTEM, USER, DEVELOPER):
                item = {
                    "type": "message",
                    "role": role,
                    "content": self._content_to_parts(content, role),
                }
                if role == DEVELOPER and field_of(msg, "injected_by"):
                    # tells a wake from a note (place_developer_notes)
                    item["injected_by"] = field_of(msg, "injected_by")
                items.append(item)

            elif role == ASSISTANT:
                # rd_orphaned: the turns before it were rewritten, and a part of a chain does not verify.
                verbatim = None if (field_of(msg, "rd_orphaned") or not may_replay[index]) \
                    else self._extract_verbatim_items(msg, model)
                if verbatim is not None:
                    # The items hold the arguments as the model wrote them, tool_calls their repaired copy: broken JSON
                    # would be refused in every later request.
                    safe_args = {
                        tc.get("id"): tc["function"]["arguments"]
                        for tc in (field_of(msg, "tool_calls") or [])
                        if isinstance(tc, dict)
                        and isinstance((tc.get("function") or {}).get("arguments"), str)
                    }
                    for item in verbatim:
                        # With store=False OpenAI looks up a reasoning item without its payload by an id it does not
                        # know. A gateway wants its text-only reasoning back.
                        if (not self._is_openrouter and isinstance(item, dict)
                                and item.get("type") == "reasoning"
                                and not item.get("encrypted_content")):
                            continue
                        if isinstance(item, dict) and item.get("type") == "function_call":
                            args = safe_args.get(item.get("call_id") or item.get("id"))
                            if args is not None and args != item.get("arguments"):
                                item = {**item, "arguments": args}
                        items.append(item)
                    continue
                if content:
                    items.append({
                        "type": "message",
                        "role": "assistant",
                        "content": content if isinstance(content, str) else self._content_to_parts(content, role),
                    })
                for tc in (field_of(msg, "tool_calls") or []):
                    fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                    items.append({
                        "type": "function_call",
                        "call_id": tc.get("id") if isinstance(tc, dict) else None,
                        "name": fn.get("name", ""),
                        "arguments": fn.get("arguments", "{}"),
                    })

            elif role == TOOL:
                out = content
                if isinstance(out, list):
                    out = content_as_text(out)
                elif not isinstance(out, str):
                    out = json.dumps(out, ensure_ascii=False) if out is not None else ""
                items.append({
                    "type": "function_call_output",
                    "call_id": field_of(msg, "tool_call_id"),
                    "output": out,
                })
                # The media follow their output at once, also between two parallel outputs, which this API allows.
                if field_of(msg, "multimodal_content"):
                    injection = self._create_multimodal_injection(msg)
                    if injection:
                        items.append({
                            "type": "message",
                            "role": "user",
                            "content": self._content_to_parts(injection.get("content"), "user"),
                        })

            else:
                logger.warning("unknown message role %r at index %d sent as a "
                               "user turn (model=%s)", role, index, self.model)
                items.append({
                    "type": "message",
                    "role": USER,
                    "content": self._content_to_parts(content, USER),
                })
        return items

    def _create_multimodal_injection(self: "OpenAIResponsesClient",
                                     tool_msg: Any) -> Optional[dict]:
        from agent_system.utils.multimodal_tool_content import create_multimodal_injection
        return create_multimodal_injection(
            tool_msg=tool_msg,
            supports_vision=self._supports_vision,
            model_name=self.model,
            supports_audio=self._supports_audio_input,
            limits=self._media_limits,
        )
