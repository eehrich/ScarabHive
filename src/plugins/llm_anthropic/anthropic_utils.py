"""The parts of a message as content blocks of the Messages API.

It takes no audio and no video: a note stands in their place.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from agent_system.llm.models import ContentPart, leave_out, read_part
from agent_system.utils.multimodal_media import CLAUDE_IMAGES, fit_part

#: Blocks of the API that ``read_part`` has no kind for: they pass as they are.
_NATIVE = frozenset({"document", "search_result", "tool_use", "tool_result", "thinking", "redacted_thinking"})


def _blocks(item: Any, allow_image: bool = True) -> List[Dict[str, Any]]:
    """One part of a message as content blocks: none for a text without words, two for an image made smaller."""
    if isinstance(item, dict) and item.get("type") in _NATIVE:
        return [dict(item)]  # the session's own, and a request marks what is cached
    part = read_part(item)
    if part.kind in ("text", "text_file"):
        text = part.as_text()
        return [{"type": "text", "text": text}] if text.strip() else []
    reason = "unknown kind of content" if not part.kind else f"the Messages API takes no {part.kind}"
    if part.kind == "image":
        if not allow_image:
            reason = "no image input for this model on this route"
        else:
            fitted, note = fit_part(part, CLAUDE_IMAGES)
            block = _convert_image_content(fitted) if fitted else None
            if block:
                return [block, {"type": "text", "text": note}] if note else [block]
            reason = note or "it holds neither data nor an address"
    return [{"type": "text", "text": leave_out(part, reason)}]


def normalize_content_item(item: Any, allow_image: bool = True) -> Optional[Dict[str, Any]]:
    """One part of a message as a content block; None for a text without words, which the API refuses."""
    return next(iter(_blocks(item, allow_image=allow_image)), None)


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


def normalize_content_list(content: List[Any], allow_image: bool = True) -> List[Dict[str, Any]]:
    """The parts of a message -- models, dicts or strings -- as content blocks, an image within what the API takes."""
    return [block for item in content for block in _blocks(item, allow_image=allow_image)]
