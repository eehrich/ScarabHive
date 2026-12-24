"""Shared utilities for Anthropic API conversion.

Provides common conversion logic used by AnthropicClient and AnthropicBatchClient
to normalize message content for Anthropic format.

Anthropic Messages API accepts:
- {"type": "text", "text": "..."}
- {"type": "image", "source": {"type": "base64", "media_type": "...", "data": "..."}}
- {"type": "image", "source": {"type": "url", "url": "..."}}

It takes no audio and no video: a note stands in their place.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from agent_system.llm.models import ContentPart, leave_out, read_part
from agent_system.utils.multimodal_media import CLAUDE_IMAGES, fit_part
from plugins.llm_common.refusal import refusal_reason


#: Blocks of the API that ``read_part`` has no kind for: they pass as they are.
_NATIVE = frozenset({"document", "search_result", "tool_use", "tool_result", "thinking", "redacted_thinking"})


def _blocks(item: Any) -> List[Dict[str, Any]]:
    """One part of a message as content blocks: none for a text without words, two for an image made smaller."""
    if isinstance(item, dict) and item.get("type") in _NATIVE:
        return [item]
    part = read_part(item)
    if part.kind in ("text", "text_file"):
        text = part.as_text()
        return [{"type": "text", "text": text}] if text.strip() else []
    reason = "unknown kind of content" if not part.kind else f"the Messages API takes no {part.kind}"
    if part.kind == "image":
        fitted, note = fit_part(part, CLAUDE_IMAGES)
        block = _convert_image_content(fitted) if fitted else None
        if block:
            return [block, {"type": "text", "text": note}] if note else [block]
        reason = note or "it holds neither data nor an address"
    return [{"type": "text", "text": leave_out(part, reason)}]


def normalize_content_item(item: Any) -> Optional[Dict[str, Any]]:
    """One part of a message as a content block; None for a text without words, which the API refuses."""
    return next(iter(_blocks(item)), None)


def _convert_image_content(item: Any) -> Optional[Dict[str, Any]]:
    """An image part as an image block, or None when it holds neither data nor an address."""
    part = item if isinstance(item, ContentPart) else read_part(item)
    if part.data:
        source = {"type": "base64", "media_type": part.mime or "image/jpeg", "data": part.data}
    elif part.url:
        source = {"type": "url", "url": part.url}
    else:
        return None
    return {"type": "image", "source": source}


# Anthropic's stop_reason in the words the agent loop reads (OpenAI's finish_reason).
# "refusal": the safety classifiers stopped the answer -- what other providers call a content filter.
_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "refusal": "content_filter",
}


def finish_reason(stop_reason: Any) -> Optional[str]:
    """The finish_reason for an Anthropic stop_reason; one the loop has no word for passes as it is."""
    if not isinstance(stop_reason, str) or not stop_reason:
        return None
    return _FINISH_REASONS.get(stop_reason, stop_reason)


def refusal_text(message: Any) -> Optional[str]:
    """Why the classifiers refused (``stop_details``: category and explanation), or None.

    The agent loop puts it into the content-filter error, so the log says what tripped the filter."""
    if getattr(message, "stop_reason", None) != "refusal":
        return None
    details = getattr(message, "stop_details", None)
    return refusal_reason(getattr(details, "category", None), getattr(details, "explanation", None))


def usage_to_openai(usage: Any) -> Dict[str, Any]:
    """Map Anthropic usage (SDK object or JSON dict) onto OpenAI semantics.

    Anthropic's ``input_tokens`` counts only the input that was neither read
    from nor written to the cache; reads and writes arrive beside it. Every
    consumer (pricing, context usage tracker, compaction gates, CLI footer)
    expects ``prompt_tokens`` to be the WHOLE input with reads and writes as
    parts of it -- the format OpenRouter delivers for the same models.

    Every field may be None: MessageDeltaUsage declares them Optional, and a
    batch result line can carry nulls.
    """
    if isinstance(usage, dict):
        get = usage.get
    else:
        def get(name: str) -> Any:
            return getattr(usage, name, None)
    uncached = get("input_tokens") or 0
    read = get("cache_read_input_tokens") or 0
    write = get("cache_creation_input_tokens") or 0
    output = get("output_tokens") or 0
    # The part of the writes made for 1 h (prompt_cache_ttl long): billed 2x input instead of 1.25x.
    split = get("cache_creation")
    long_write = (split.get("ephemeral_1h_input_tokens") if isinstance(split, dict)
                  else getattr(split, "ephemeral_1h_input_tokens", None)) or 0
    prompt = uncached + read + write
    result: Dict[str, Any] = {
        "prompt_tokens": prompt,
        "completion_tokens": output,
        "total_tokens": prompt + output,
    }
    if read or write:
        result["prompt_tokens_details"] = {
            "cached_tokens": read,
            "cache_creation_tokens": write,
        }
        if long_write:
            result["prompt_tokens_details"]["cache_creation_1h_tokens"] = long_write
    return result


def normalize_content_list(content: List[Any]) -> List[Dict[str, Any]]:
    """The parts of a message -- models, dicts or strings -- as content blocks, an image within what the API takes."""
    return [block for item in content for block in _blocks(item)]
