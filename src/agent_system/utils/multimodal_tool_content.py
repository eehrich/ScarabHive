"""The media of a tool result in the shape a provider takes: a user message behind the tool's answer, as OpenAI's and
Anthropic's formats want it. Gemini takes the files beside the function response, the coding CLIs as files; both read
them with ``multimodal_media.encode_media`` themselves.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from agent_system.utils.fields import field_of
from agent_system.utils.media_types import audio_format

from .multimodal_media import (
    CLAUDE_IMAGES,
    EncodedMultimodalContent,
    MediaLimits,
    MultimodalError,
    encode_media,
)

logger = logging.getLogger(__name__)


def _openai_image(item: EncodedMultimodalContent) -> Dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": f"data:{item.mime_type};base64,{item.data}"}}


def _anthropic_image(item: EncodedMultimodalContent) -> Dict[str, Any]:
    return {"type": "image", "source": {"type": "base64", "media_type": item.mime_type, "data": item.data}}


def create_injection_message_content(
    tool_name: Optional[str],
    tool_call_id: Optional[str],
    encoded_items: List[EncodedMultimodalContent],
    supports_audio: bool = False,
    image_block: Callable[[EncodedMultimodalContent], Dict[str, Any]] = _openai_image,
) -> List[Dict[str, Any]]:
    """The content of the user message: a line naming the tool, then every item, or a note for one the model is not
    shown (no data, or audio for a model without audio input).

    ``image_block`` gives an image the form of the wire; ``tool_name`` is None when a note before it named the tool.
    """
    if tool_name:
        prefix = f"📎 [TOOL OUTPUT: {tool_name}"
        if tool_call_id:
            prefix += f", call_id={tool_call_id}"
        prefix += "]"
    elif tool_call_id:
        prefix = f"📎 [TOOL OUTPUT, call_id={tool_call_id}]"
    else:
        prefix = "📎 [TOOL OUTPUT]"
    
    descriptions = [e.description for e in encoded_items if e.description]
    if descriptions:
        prefix += "\n" + "\n".join(descriptions)
    
    content: List[Dict[str, Any]] = [{"type": "text", "text": prefix}]
    
    for item in encoded_items:
        if item.data and item.type == "image":
            content.append(image_block(item))
            if item.note:
                content.append({"type": "text", "text": item.note})
        elif item.data and item.type == "audio" and supports_audio:
            content.append({"type": "input_audio",
                            "input_audio": {"data": item.data, "format": audio_format(item.mime_type)}})
        else:
            content.append({"type": "text", "text": f"\n[{item.type.title()} file: {item.description or 'attached'} - "
                                                    f"{item.type} input not supported by this model on this route]"})

    return content


def _item_line(item_type: Any, desc: Optional[str], path: Optional[str]) -> str:
    """One item's line in the text-only note: its description, else its path, else its type alone."""
    if desc:
        return f"- {item_type}: {desc}"
    elif path:
        return f"- {item_type}: {path}"
    else:
        return f"- {item_type}"


def _text_only_injection(tool_name: str, items: List[Any]) -> Dict[str, Any]:
    """The user message for a model that takes none of the items: a note naming what was generated.

    Not whether a file is still there: the note of an old turn would change with the disk, and break the prompt cache.
    """
    lines = [_item_line(field_of(item, "type") or "unknown", field_of(item, "description"), field_of(item, "path"))
             for item in items]
    text = f"📎 [TOOL OUTPUT: {tool_name}]\nGenerated {len(items)} multimodal item(s):\n" + "\n".join(lines)
    text += "\n\n⚠️ Note: The current model does not support vision/multimodal input on this route. "
    text += "The generated content was saved at the file paths above but cannot be displayed to you."
    return {"role": "user", "content": text}


def _named(item: Any, kind: str) -> EncodedMultimodalContent:
    """An item the model does not take, for the note about it: its file is not looked at."""
    return EncodedMultimodalContent(type=kind, mime_type=field_of(item, "mime_type") or "", data="",
                                    description=field_of(item, "description") or str(field_of(item, "path") or ""))


def create_multimodal_injection(
    tool_msg: Any,
    supports_vision: bool,
    model_name: str = "unknown",
    supports_audio: bool = False,
    limits: MediaLimits = MediaLimits(),
    image_block: Callable[[EncodedMultimodalContent], Dict[str, Any]] = _openai_image,
) -> Optional[Dict[str, Any]]:
    """The user message that shows the model the media of a tool result (OpenAI's format), or None without any.

    Item by item: what the model takes goes in, within the provider's ``limits``; for everything else there is a line
    that says what is missing and why.
    """
    items = field_of(tool_msg, "multimodal_content")
    if not items:
        return None
    tool_name = field_of(tool_msg, "name") or "tool"
    takes = {kind for kind, taken in (("image", supports_vision), ("audio", supports_audio)) if taken}
    kinds = [str(field_of(item, "type") or "image") for item in items]
    if not supports_vision and not takes.intersection(kinds):
        logger.debug("Model %s takes none of the media of %s: a note names them", model_name, tool_name)
        return _text_only_injection(tool_name, items)

    shown: List[EncodedMultimodalContent] = []
    left_out: List[MultimodalError] = []
    for item, kind in zip(items, kinds, strict=True):
        entry = encode_media(item, limits) if kind in takes else _named(item, kind)
        if isinstance(entry, MultimodalError):
            left_out.append(entry)
        else:
            shown.append(entry)
    content: List[Dict[str, Any]] = []
    if left_out:
        content.append({"type": "text", "text": "\n".join(
            [f"📎 [TOOL OUTPUT: {tool_name}]", *(f"⚠️ {entry.as_text()}" for entry in left_out)])})
    if shown:
        content += create_injection_message_content(
            tool_name=None if left_out else tool_name, tool_call_id=field_of(tool_msg, "tool_call_id"),
            encoded_items=shown, supports_audio=supports_audio, image_block=image_block)
    return {"role": "user", "content": content}


def create_anthropic_multimodal_injection(
    tool_msg: Any, supports_vision: bool, model_name: str = "unknown",
) -> Optional[Dict[str, Any]]:
    """``create_multimodal_injection`` in Anthropic's format and within its limits."""
    return create_multimodal_injection(tool_msg, supports_vision=supports_vision, model_name=model_name,
                                       limits=CLAUDE_IMAGES, image_block=_anthropic_image)


def check_vision_support(capabilities: Any) -> bool:
    """Whether the capabilities (ModelCapabilities or a dict) include image input."""
    if not capabilities:
        return False
    
    if hasattr(capabilities, 'image_input') and capabilities.image_input:
        return True
    if hasattr(capabilities, 'capabilities') and 'image_input' in getattr(capabilities, 'capabilities', []):
        return True
    if isinstance(capabilities, dict):
        return capabilities.get('image_input', False) or 'image_input' in capabilities.get('capabilities', [])
    
    return False
