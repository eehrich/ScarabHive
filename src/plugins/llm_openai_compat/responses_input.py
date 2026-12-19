"""Input building for the Responses API: a ChatMessage list becomes the ``input`` item list --
content parts, dropped media, developer items, the verbatim replay of earlier reasoning items."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any, Optional

from agent_system.llm.cache_key import (
    strip_cache_breakpoints,
)
from agent_system.llm.message_roles import (
    ASSISTANT,
    DEVELOPER,
    NOTE_CLOSE,
    NOTE_OPEN,
    SYSTEM,
    TOOL,
    USER,
    as_note,
    conversation_opener,
    notes_that_ask,
    resolve_rung,
    rung_for_position,
)
from agent_system.utils.reasoning_artifacts import (
    RESPONSES_ITEMS_FORMAT,
    carries_proof,
)
from plugins.llm_common.model_dialects import (
    reasoning_replay_flags,
)
from plugins.llm_common.openai_utils import convert_audio_to_input_audio

if TYPE_CHECKING:
    from .openai_responses_client import OpenAIResponsesClient

# one logger for the client, as before the split
logger = logging.getLogger("plugins.llm_openai_compat.openai_responses_client")


#: Audio containers the Responses input item officially accepts (openai SDK
#: ``ResponseInputAudioParam.format``: Literal["mp3", "wav"]). Other containers
#: are passed through with a warning — the receiving bridge (OpenRouter ->
#: Gemini) accepts more than OpenAI's own literal, and a loud 400 beats
#: silently dropping the audio.
RESPONSES_AUDIO_FORMATS = ("mp3", "wav")

def _get(msg: Any, key: str, default: Any = None) -> Any:
    """Field access for both dict messages and ChatMessage objects."""
    if isinstance(msg, dict):
        return msg.get(key, default)
    return getattr(msg, key, default)

def _part_to_dict(part: Any) -> Any:
    """Normalize one content part to a plain dict.

    The agent loop hands ChatMessage OBJECTS to the client, so a multimodal
    ``content`` list still holds the pydantic models from llm/models.py
    (TextContent, ImageContent, AudioContent, ...) — unlike the Chat
    Completions route, which runs ``model_dump()`` on every message before
    normalizing. Without this step an AudioContent fell through to
    ``str(part)`` and the ENTIRE base64 payload travelled as TEXT (live find
    2026-07-25: a 1.9 MB ``input_text`` part, rejected with "[invalid_prompt]
    The input token count exceeds the maximum ... 1048576").
    """
    if isinstance(part, dict):
        return part
    if hasattr(part, "model_dump"):
        return part.model_dump(exclude_none=True, mode="json")
    return part

def _image_to_input_image(part: dict) -> Optional[dict]:
    """Internal image part -> Responses ``input_image`` (or None if unusable).

    Accepts both house shapes: OpenAI-style (``image_url`` as string or
    ``{"url": ...}``) and Anthropic-style (``source={"type": "base64",
    "media_type": ..., "data": ...}``). The Responses item always carries the
    picture in ``image_url`` — base64 goes in as a ``data:`` URL.
    """
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    if not url:
        source = part.get("source")
        if isinstance(source, dict):
            if source.get("data"):
                media_type = (source.get("media_type")
                              or part.get("media_type") or "image/png")
                url = f"data:{media_type};base64,{source['data']}"
            else:
                url = source.get("url")
    if not isinstance(url, str) or not url:
        return None
    converted: dict = {"type": "input_image", "image_url": url}
    detail = part.get("detail")
    if detail:
        converted["detail"] = detail
    return converted

def _audio_to_input_audio(part: dict) -> Optional[dict]:
    """Internal audio part -> Responses ``input_audio`` (or None if unusable).

    Same item shape as on the Chat Completions route (proven there: the
    OpenRouter -> Gemini bridge consumes ``input_audio``), so the converter is
    reused from openai_utils — no second audio dialect.
    """
    converted = convert_audio_to_input_audio(part)
    if not isinstance(converted, dict) or converted.get("type") != "input_audio":
        return None  # converter could not read the payload
    fmt = (converted.get("input_audio") or {}).get("format")
    if fmt not in RESPONSES_AUDIO_FORMATS:
        logger.warning(
            "Responses input_audio: format %r is outside the officially "
            "supported set %s — passing through to the provider.",
            fmt, RESPONSES_AUDIO_FORMATS,
        )
    return converted


class ResponsesInputMixin:
    """ChatMessage list -> Responses ``input`` items."""

    @property
    def _supports_audio_input(self: "OpenAIResponsesClient") -> bool:
        return bool(getattr(self.capabilities, "audio_input", False)) if self.capabilities else False

    @property
    def _supports_vision(self: "OpenAIResponsesClient") -> bool:
        from agent_system.utils.multimodal_tool_content import check_vision_support
        return check_vision_support(self.capabilities)

    def _drop_media(self: "OpenAIResponsesClient", kind: str, reason: str, part: dict) -> dict:
        """Replace an un-sendable media part with a VISIBLE text note.

        Never a serialized blob of the payload: that is what let the model
        judge audio against a truncated JSON string and answer confidently
        anyway (live find 2026-07-25). The note tells the model the media is
        missing, the WARNING tells the operator, and ``dropped_media_parts``
        gives the caller a countable signal.
        """
        self.dropped_media_parts += 1
        name = part.get("name")
        logger.warning(
            "Responses input: dropped %s part%s — %s (model=%s). The model "
            "answers WITHOUT this media.",
            kind, f" {name!r}" if name else "", reason, self.model,
        )
        return {"type": "input_text",
                "text": f"[{kind} input omitted: {reason}]"}

    def _content_to_parts(self: "OpenAIResponsesClient", content: Any, role: str) -> Any:
        """Convert message content to Responses format.

        Plain strings pass through (accepted for message items). Content arrays
        — chat-format parts from the multimodal injection AS WELL AS the
        pydantic content models a caller puts on ChatMessage — are converted to
        the Responses items input_text / input_image / input_audio.

        Media is capability-gated: if the model has no audio/vision input the
        part is DROPPED and replaced by a visible note (see ``_drop_media``).
        The generic ``[:2000]`` degradation stays as the last resort for
        genuinely unknown part types, and can no longer swallow media.
        """
        if not isinstance(content, list):
            return content if content is not None else ""
        parts = []
        for raw_part in content:
            part = _part_to_dict(raw_part)
            if not isinstance(part, dict):
                parts.append({"type": "input_text", "text": str(part)})
                continue
            ptype = part.get("type")
            if ptype == "text":
                parts.append({"type": "input_text",
                              "text": strip_cache_breakpoints(part.get("text", ""))})
            elif ptype == "text_file":
                # parity with openai_utils.normalize_content_item
                parts.append({"type": "input_text",
                              "text": f"[File: {part.get('name') or 'file'}]\n"
                                      f"{part.get('content', '')}"})
            elif ptype in ("image", "image_url", "input_image"):
                if not self._supports_vision:
                    parts.append(self._drop_media(
                        "image", "model has no image_input capability", part))
                    continue
                converted = _image_to_input_image(part)
                parts.append(converted if converted else self._drop_media(
                    "image", "no usable image data (neither image_url nor source)", part))
            elif ptype in ("audio", "input_audio"):
                if not self._supports_audio_input:
                    parts.append(self._drop_media(
                        "audio", "model has no audio_input capability", part))
                    continue
                converted = _audio_to_input_audio(part)
                parts.append(converted if converted else self._drop_media(
                    "audio", "no usable audio data (neither audio_url nor base64 source)", part))
            elif ptype == "video":
                # The Responses API has no video input item (openai SDK
                # ResponseInputContentParam = text | image | file).
                parts.append(self._drop_media(
                    "video", "the Responses API has no video input item", part))
            elif ptype in ("input_text", "input_file"):
                parts.append(part)  # already Responses format
            else:
                # Unknown part type: degrade to text so the request stays valid
                # instead of 400ing. Media never reaches this branch.
                parts.append({"type": "input_text", "text": json.dumps(part, ensure_ascii=False)[:2000]})
        return parts

    @property
    def _developer_rung(self: "OpenAIResponsesClient") -> str:
        # The Responses API has the role itself -- a declaration can only lower
        # it, for a gateway that forwards to a backend without one.
        return resolve_rung(getattr(self.capabilities, "developer_role", None),
                            ceiling=DEVELOPER, default=DEVELOPER,
                            route=f"the Responses API at {self.base_url}")

    def _lower_developer_items(self: "OpenAIResponsesClient", items: list) -> None:
        """Put every developer item on the rung this route uses.

        LAST, after the cache markers (see _build_payload). Claude on this
        route does not depend on that order any more: its one top-level
        cache_control lands on the last block, whatever the role. A step that
        ends on a note (the step budget) therefore reads nothing from the
        cache -- measured 2026-09-22, and the Chat Completions route with its
        explicit breakpoints shows the same.

        Only the user rung touches the content: there the role no longer says
        what the text is, so the tags have to. Parts are wrapped part by part
        rather than stringified, so an image inside a note survives.

        A NOTE THAT ASKS (the last, and later the one the model answered) AND
        THE ONE THE CONVERSATION OPENS ON ARE SPECIAL CASES, whatever the rung
        says (``message_roles.notes_that_ask``) -- ``message_roles.rung_for_position``
        decides that and carries the measurement. Every route needs it, so it
        does not live here.
        """
        rung = self._developer_rung
        asking = notes_that_ask(items)
        opener = conversation_opener(items)
        for item in items:
            item.pop("injected_by", None)  # read by conversation_opener, never sent
            if item.get("role") != DEVELOPER:
                continue
            item["role"] = rung_for_position(rung, last=id(item) in asking, opens=item is opener)
            if item["role"] != USER:
                continue
            content = item.get("content")
            if isinstance(content, list):
                item["content"] = [{"type": "input_text", "text": NOTE_OPEN}, *content,
                                   {"type": "input_text", "text": NOTE_CLOSE}]
            else:
                item["content"] = as_note(content if isinstance(content, str) else "")

    def _extract_verbatim_items(self: "OpenAIResponsesClient",
                                msg: Any, model: Optional[str] = None) -> Optional[list]:
        """Return the verbatim output items stored on an assistant message,
        or None if the message carries none (foreign/legacy history).

        The format tag is not enough to decide that: every model on this route
        writes the same tag, while the encrypted payload inside is bound to the
        model that produced it. A block from a DIFFERENT model is therefore
        foreign — replaying it gets the turn rejected (the gateway answers
        "produced under a different model"), which is how a mid-run model
        switch used to poison the whole session. Blocks written before the
        model was recorded count as foreign too: a fresh chain start is the
        cheap side of that bet.

        A message can carry MORE than one matching block: the message
        validator merges consecutive assistant messages by concatenating
        their reasoning_details. Collect ALL matching blocks in order —
        returning only the first silently dropped the second turn's items
        (reasoning, text AND function_calls), and a tool result answering a
        dropped call is a 400.

        ``model``: where this request goes when it is not ``self.model`` -- the
        concrete model a run on an alias is pinned to (``_run_model``). A block
        another model of that alias answered is foreign there as well, if it
        ``carries_proof``. Plain reasoning text (DeepSeek) is bound to no model:
        after a 429 had the alias answer from a sibling, treating it as foreign
        rebuilt the run's earlier turns without reasoning and broke the cache.

        One foreign block makes the whole message foreign. Replaying a merged
        message in part dropped the foreign half's function_calls while their
        outputs stayed in the request -- a 400 that no heal recognised, on every
        later request of the run.
        """
        collected: list = []
        for block in (_get(msg, "reasoning_details") or []):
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
        # A merged message whose other half came from another route has no block for that half:
        # its calls would be missing while their outputs stay.
        replayed = {i.get("call_id") for i in collected if isinstance(i, dict) and i.get("type") == "function_call"}
        if any(_get(call, "id") not in replayed for call in (_get(msg, "tool_calls") or [])):
            return None
        return collected

    def _messages_to_input(self: "OpenAIResponsesClient",
                           messages: list, model: Optional[str] = None) -> list:
        """Build the Responses `input` item list from a ChatMessage history.

        Assistant turns produced by THIS client replay their output items
        verbatim (the lossless path). Assistant turns from other routes are
        reconstructed from content/tool_calls — without their foreign
        reasoning artifacts, which cannot verify here (fresh chain start).

        ``reasoning_details_mode`` decides HOW MANY of the own turns replay:
        ``keep_all`` (default here) every one of them, ``keep_last`` only the
        most recent, ``strip`` none. A turn that may not replay is
        reconstructed from content/tool_calls exactly like a foreign one, so
        the request stays valid either way — what changes is whether the
        encrypted chain (and the cached prefix) survives the turn.
        """
        may_replay = reasoning_replay_flags(messages, self.reasoning_details_mode)
        items: list = []
        for index, msg in enumerate(messages):
            role = _get(msg, "role")
            content = _get(msg, "content")

            # A developer item stays `developer` through this whole function,
            # even when the rung is lowered: the cache markers run after it and
            # must be able to tell a run note from the conversation. The rung
            # is applied at the very end of _build_payload.
            if role in (SYSTEM, USER, DEVELOPER):
                # Cache breakpoint sentinels stay in the string here --
                # the split happens in _build_payload AFTER the key derivation
                # (the segment ladder needs the resolved key).
                item = {
                    "type": "message",
                    "role": role,
                    "content": self._content_to_parts(content, role),
                }
                if role == DEVELOPER and _get(msg, "injected_by"):
                    # read and dropped by _lower_developer_items: it tells a wake from a note
                    item["injected_by"] = _get(msg, "injected_by")
                items.append(item)

            elif role == ASSISTANT:
                # rd_orphaned (set by invalidate_reasoning_artifacts after a
                # history mutation): this turn's chain predecessors were
                # stripped — replaying its reasoning items verbatim would send
                # a PARTIAL chain, which fails verification. Reconstruct from
                # content/tool_calls instead (clean chain restart).
                verbatim = None if (_get(msg, "rd_orphaned") or not may_replay[index]) \
                    else self._extract_verbatim_items(msg, model)
                if verbatim is not None:
                    # The block keeps the model's RAW arguments string, while
                    # tool_calls on the same message carry the copy
                    # history_safe_tool_calls repaired. Replaying the raw one
                    # got every later request rejected ("function.arguments
                    # must be valid JSON") until a fallback model rebuilt the
                    # turn from tool_calls. Resolving here, at replay, also
                    # heals sessions persisted before this fix.
                    safe_args = {
                        tc.get("id"): tc["function"]["arguments"]
                        for tc in (_get(msg, "tool_calls") or [])
                        if isinstance(tc, dict)
                        and isinstance((tc.get("function") or {}).get("arguments"), str)
                    }
                    for item in verbatim:
                        # OpenAI keeps nothing with store=False: a reasoning item
                        # without its payload names an id it cannot find (400
                        # "Item with id 'rs_…' not found"). OpenRouter's text-only
                        # reasoning (DeepSeek) is wanted back and stays.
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
                # Foreign/legacy assistant turn: reconstruct without artifacts.
                if content:
                    items.append({
                        "type": "message",
                        "role": "assistant",
                        "content": content if isinstance(content, str) else self._content_to_parts(content, role),
                    })
                for tc in (_get(msg, "tool_calls") or []):
                    fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                    items.append({
                        "type": "function_call",
                        "call_id": tc.get("id") if isinstance(tc, dict) else None,
                        "name": fn.get("name", ""),
                        "arguments": fn.get("arguments", "{}"),
                    })

            elif role == TOOL:
                out = content
                if not isinstance(out, str):
                    out = json.dumps(out, ensure_ascii=False) if out is not None else ""
                items.append({
                    "type": "function_call_output",
                    "call_id": _get(msg, "tool_call_id"),
                    "output": out,
                })
                # Multimodal tool content (images from comfyui etc.): inject as
                # a user message item right AFTER its tool output. Between two
                # parallel outputs too, unlike Chat Completions (which refuses
                # that): measured 2026-11-08, OpenAI's Responses API and
                # OpenRouter's (GPT, Gemini) take it and the model sees the image.
                if _get(msg, "multimodal_content"):
                    injection = self._create_multimodal_injection(msg)
                    if injection:
                        items.append({
                            "type": "message",
                            "role": "user",
                            "content": self._content_to_parts(injection.get("content"), "user"),
                        })

            else:
                # No else used to exist here, so a role this chain does not know
                # left the request without a trace -- which is how a developer
                # message was lost before this client learned the role. Send it
                # as a user turn rather than drop it, and say so.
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
        )
