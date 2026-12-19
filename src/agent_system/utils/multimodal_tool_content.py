"""Utilities for handling multimodal content in tool responses.

This module turns a tool response's encoded media (images, audio) into the
shape each LLM provider takes. Reading, checking and encoding the media
itself -- limits, image conversion, frozen copies, audio conversion,
encode_multimodal_item -- lives in multimodal_media.

The conversion happens at the LLM client level, allowing provider-specific
handling:
- Gemini: Native multimodal tool response (inline parts)
- OpenAI/Anthropic: Inject as synthetic user message after tool response

Usage:
    # For standard LLM clients (working with ChatMessage objects)
    from agent_system.utils.multimodal_media import encode_multimodal_item
    from agent_system.utils.multimodal_tool_content import (
        create_injection_message_content,
        create_multimodal_injection,
        create_anthropic_multimodal_injection,
        check_vision_support
    )
    
    # For batch clients (working with serialized dict messages)
    from agent_system.utils.multimodal_tool_content import (
        create_multimodal_injection_from_dict,
        create_anthropic_multimodal_injection_from_dict,
        create_gemini_multimodal_parts_from_dict
    )
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

from .multimodal_media import (
    EncodedMultimodalContent,
    _local_path,
    _media_available,
    encode_multimodal_item,
)

logger = logging.getLogger(__name__)


def create_injection_message_content(
    tool_name: Optional[str],
    tool_call_id: Optional[str],
    encoded_items: List[EncodedMultimodalContent],
    supports_audio: bool = False
) -> List[Dict[str, Any]]:
    """Create content array for injected user message (OpenAI format).
    
    This creates the content for a synthetic "user" message that will be
    inserted after the tool response message. The format is OpenAI-compatible
    with text prefix and image_url entries.
    
    Args:
        tool_name: Name of the tool that generated the content
        tool_call_id: Optional call ID for traceability
        encoded_items: List of encoded multimodal items
        supports_audio: Whether the model supports audio input (gpt-4o-audio-preview)
    
    Returns:
        List of content items for ChatMessage.content
    """
    # Build prefix text. tool_name is None when the caller already printed
    # it in a preceding note block -- interpolating None showed the model a
    # literal "TOOL OUTPUT: None".
    if tool_name:
        prefix = f"📎 [TOOL OUTPUT: {tool_name}"
        if tool_call_id:
            prefix += f", call_id={tool_call_id}"
        prefix += "]"
    elif tool_call_id:
        prefix = f"📎 [TOOL OUTPUT, call_id={tool_call_id}]"
    else:
        prefix = "📎 [TOOL OUTPUT]"
    
    # Add descriptions
    descriptions = [e.description for e in encoded_items if e.description]
    if descriptions:
        prefix += "\n" + "\n".join(descriptions)
    
    content: List[Dict[str, Any]] = [{"type": "text", "text": prefix}]
    
    for item in encoded_items:
        if item.type == "image":
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{item.mime_type};base64,{item.data}"
                }
            })
        elif item.type == "audio":
            if supports_audio:
                # OpenAI audio input format - only for audio-capable models
                audio_format = _get_audio_format(item.mime_type)
                content.append({
                    "type": "input_audio",
                    "input_audio": {
                        "data": item.data,
                        "format": audio_format
                    }
                })
            else:
                # Model doesn't support audio - add as text note
                content.append({
                    "type": "text",
                    "text": f"\n[Audio file: {item.description or 'attached'} - audio input not supported by this model]"
                })
        # Video: Most providers don't support video yet, add as text note
        elif item.type == "video":
            content.append({
                "type": "text",
                "text": f"\n[Video file: {item.description or 'attached'}]"
            })
    
    return content


def create_gemini_parts(
    text_content: str,
    encoded_items: List[EncodedMultimodalContent]
) -> List[Dict[str, Any]]:
    """Create parts array for Gemini native multimodal tool response.
    
    Gemini supports multimodal content directly in functionResponse.parts,
    so we don't need to inject a separate user message.
    
    Args:
        text_content: The text content of the tool response
        encoded_items: List of encoded multimodal items
    
    Returns:
        List of parts for Gemini functionResponse
    """
    parts: List[Dict[str, Any]] = [{"text": text_content}]
    
    for item in encoded_items:
        parts.append({
            "inlineData": {
                "mimeType": item.mime_type,
                "data": item.data
            }
        })
    
    return parts


def _get_audio_format(mime_type: str) -> str:
    """Get OpenAI audio format from MIME type.
    
    Note: After encoding, unsupported formats (FLAC, OGG) have already
    been converted to MP3, so mime_type should be audio/mpeg.
    """
    mime_to_format = {
        "audio/wav": "wav",
        "audio/x-wav": "wav",
        "audio/mp3": "mp3",
        "audio/mpeg": "mp3",
        # These should not appear after conversion, but map to mp3 as fallback
        "audio/flac": "mp3",
        "audio/ogg": "mp3",
        "audio/webm": "mp3",
    }
    return mime_to_format.get(mime_type.lower(), "wav")


# `should_inject_multimodal(provider)` lived here and hardcoded
# `native_providers = {"gemini", "google"}` — provider dispatch in core code,
# and it had ZERO production callers (only its own tests): every client
# already decides for itself, by calling the injection helper that fits its
# wire format. Removed 2026-08-26 rather than kept as a name for a later
# caller to trust; the list was already stale (`gemini_sdk` was missing).


def _item_line(item_type: Any, desc: Optional[str], path: Optional[str]) -> str:
    """One item's line in the text-only note: its description, else its path, else its type alone."""
    if desc:
        return f"- {item_type}: {desc}"
    elif path:
        return f"- {item_type}: {path}"
    else:
        return f"- {item_type}"


def _text_only_injection(
    tool_name: str,
    item_count: int,
    items_info: List[str],
    error_items: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """The injected user message for a model without vision: a note naming what was generated.

    ``items_info`` are the _item_line lines; ``error_items`` (the ChatMessage
    path checks files, the dict path does not) list the missing files.
    """
    text_content = f"📎 [TOOL OUTPUT: {tool_name}]\n"
    text_content += f"Generated {item_count} multimodal item(s):\n"
    text_content += "\n".join(items_info)

    # Add error items info
    if error_items:
        text_content += "\n\n⚠️ Missing files:\n"
        for item in error_items:
            text_content += f"- {item['type']}: {item['error']}\n"

    text_content += "\n\n⚠️ Note: The current model does not support vision/multimodal input. "
    text_content += "The generated content is available at the file paths above but cannot be displayed to you."

    return {"role": "user", "content": text_content}


def _anthropic_injection(
    multimodal_content: List[Any],
    tool_name: str,
    tool_call_id: Optional[str],
) -> Optional[Dict[str, Any]]:
    """The injected user message in Anthropic format for a vision model; None if nothing encodes.

    Images become ``source.type="base64"`` blocks behind one text prefix.
    Shared by create_anthropic_multimodal_injection (ChatMessage) and
    create_anthropic_multimodal_injection_from_dict (serialized batch dict);
    each catches and logs what this raises under its own message.
    """
    content_blocks: List[Dict[str, Any]] = []

    # Add text prefix
    prefix = f"📎 [TOOL OUTPUT: {tool_name}"
    if tool_call_id:
        prefix += f", call_id={tool_call_id}"
    prefix += "]"

    descriptions = []
    encoded_items = []

    for item in multimodal_content:
        encoded = encode_multimodal_item(item)
        if encoded:
            encoded_items.append(encoded)
            if encoded.description:
                descriptions.append(encoded.description)

    if not encoded_items:
        return None

    if descriptions:
        prefix += "\n" + "\n".join(descriptions)

    content_blocks.append({"type": "text", "text": prefix})

    # Add images in Anthropic format
    for item in encoded_items:
        if item.type == "image":
            content_blocks.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": item.mime_type,
                    "data": item.data
                }
            })
        # Audio/Video: Anthropic doesn't support these yet, add as text note
        else:
            content_blocks.append({
                "type": "text",
                "text": f"\n[{item.type.title()} file: {item.description or 'attached'}]"
            })

    return {"role": "user", "content": content_blocks}


def create_multimodal_injection(
    tool_msg: Any,
    supports_vision: bool,
    model_name: str = "unknown",
    supports_audio: bool = False
) -> Optional[Dict[str, Any]]:
    """Create injected user message for multimodal tool content (OpenAI-compatible format).
    
    This is the central function used by OpenAI, HTTPX, and Anthropic clients
    to handle multimodal content in tool responses.
    
    Handles:
    - Normal items: Encode to base64 and inject
    - Missing files: Inject error message explaining file not found
    
    Args:
        tool_msg: ChatMessage with role='tool' and multimodal_content
        supports_vision: Whether the model supports vision/image_input
        model_name: Model name for logging
        supports_audio: Whether the model supports audio input (e.g., gpt-4o-audio-preview)
    
    Returns:
        dict for user message or None if no content to inject
    """
    multimodal_content = getattr(tool_msg, 'multimodal_content', None)
    if not multimodal_content:
        return None
    
    tool_name = getattr(tool_msg, 'name', None) or 'tool'
    tool_call_id = getattr(tool_msg, 'tool_call_id', None)
    
    # Collect info about all items (for both vision and non-vision models)
    items_info = []
    error_items = []
    missing = set()  # checked once here; the vision loop below reuses it

    for item in multimodal_content:
        item_type = getattr(item, 'type', None) or (item.get('type') if isinstance(item, dict) else 'unknown')
        desc = getattr(item, 'description', None) or (item.get('description') if isinstance(item, dict) else None)
        path = getattr(item, 'path', None) or (item.get('path') if isinstance(item, dict) else None)

        local = _local_path(path) if path else None
        # Frozen bytes only reach a vision model; told about a path, a model
        # without vision would go and read a file that is gone.
        available = (_media_available(item, local) if supports_vision
                     else local is not None and local.exists())
        if path and not available:
            # File doesn't exist (or is a refused host path) - this is an error!
            missing.add(path)
            error_items.append({
                'type': item_type,
                'path': path,
                'error': f"File not found: {path}"
            })
        else:
            # Normal item
            items_info.append(_item_line(item_type, desc, path))
    
    if not supports_vision:
        # Model doesn't support vision - inject text note about available content
        logger.debug(
            "Model %s doesn't support vision - injecting text note instead of multimodal",
            model_name
        )
        return _text_only_injection(tool_name, len(multimodal_content), items_info, error_items)
    
    # Model supports vision - encode and inject images
    try:
        encoded_items = []
        text_notes = []  # Additional text notes for error items
        
        for item in multimodal_content:
            path = getattr(item, 'path', None) or (item.get('path') if isinstance(item, dict) else None)
            
            if path in missing:
                # File doesn't exist - add error note
                item_type = item.get('type') if isinstance(item, dict) else getattr(item, 'type', 'unknown')
                text_notes.append(f"⚠️ {item_type} file not found: {path}")
                continue
            
            encoded = encode_multimodal_item(item)
            if encoded:
                encoded_items.append(encoded)
        
        # If we have some encoded items OR some notes to show
        if encoded_items or text_notes:
            content = []
            
            # Add any error/compacted notes first
            if text_notes:
                content.append({
                    "type": "text",
                    "text": f"📎 [TOOL OUTPUT: {tool_name}]\n" + "\n".join(text_notes)
                })
            
            # Add encoded multimodal content
            if encoded_items:
                injection_content = create_injection_message_content(
                    tool_name=tool_name if not text_notes else None,  # Don't repeat tool name
                    tool_call_id=tool_call_id,
                    encoded_items=encoded_items,
                    supports_audio=supports_audio
                )
                content.extend(injection_content)
            
            return {"role": "user", "content": content}
        
        return None
        
    except Exception as e:
        logger.warning("Failed to create multimodal injection: %s", e)
        return None


def create_anthropic_multimodal_injection(
    tool_msg: Any,
    supports_vision: bool,
    model_name: str = "unknown"
) -> Optional[Dict[str, Any]]:
    """Create injected user message for Anthropic format.
    
    Anthropic uses a slightly different format for images (source.type="base64").
    
    Args:
        tool_msg: ChatMessage with role='tool' and multimodal_content
        supports_vision: Whether the model supports vision/image_input
        model_name: Model name for logging
    
    Returns:
        dict for user message in Anthropic format or None
    """
    multimodal_content = getattr(tool_msg, 'multimodal_content', None)
    if not multimodal_content:
        return None
    
    tool_name = getattr(tool_msg, 'name', None) or 'tool'
    tool_call_id = getattr(tool_msg, 'tool_call_id', None)
    
    if not supports_vision:
        # Same text fallback as OpenAI
        return create_multimodal_injection(tool_msg, supports_vision=False, model_name=model_name)
    
    # Model supports vision - encode in Anthropic format
    try:
        return _anthropic_injection(multimodal_content, tool_name, tool_call_id)
        
    except Exception as e:
        logger.warning("Failed to create Anthropic multimodal injection: %s", e)
        return None


def check_vision_support(capabilities: Any) -> bool:
    """Check if model capabilities include vision/image_input support.
    
    Args:
        capabilities: ModelCapabilities or dict with capability info
    
    Returns:
        True if vision is supported
    """
    if not capabilities:
        return False
    
    # Check for vision capability in different formats
    if hasattr(capabilities, 'image_input') and capabilities.image_input:
        return True
    if hasattr(capabilities, 'capabilities') and 'image_input' in getattr(capabilities, 'capabilities', []):
        return True
    if isinstance(capabilities, dict):
        return capabilities.get('image_input', False) or 'image_input' in capabilities.get('capabilities', [])
    
    return False


# =============================================================================
# Batch Client Utilities (work with serialized dict messages)
# =============================================================================

def create_multimodal_injection_from_dict(
    tool_msg_dict: Dict[str, Any],
    supports_vision: bool,
    model_name: str = "unknown",
    supports_audio: bool = False
) -> Optional[Dict[str, Any]]:
    """Create injected user message from a serialized tool message dict.
    
    This is used by batch clients where messages are already serialized to dicts
    via Pydantic's model_dump(mode='json').
    
    Args:
        tool_msg_dict: Dict with role='tool', content, and optionally multimodal_content
        supports_vision: Whether the model supports vision/image_input
        model_name: Model name for logging
        supports_audio: Whether the model supports audio input (e.g., gpt-4o-audio-preview)
    
    Returns:
        dict for user message or None if no content to inject
    """
    multimodal_content = tool_msg_dict.get('multimodal_content')
    if not multimodal_content:
        return None
    
    tool_name = tool_msg_dict.get('name') or 'tool'
    tool_call_id = tool_msg_dict.get('tool_call_id')
    
    if not supports_vision:
        # Model doesn't support vision - inject text note about available content
        logger.debug(
            "Model %s doesn't support vision - injecting text note instead of multimodal",
            model_name
        )
        items_info = []
        for item in multimodal_content:
            item_type = item.get('type', 'unknown')
            desc = item.get('description')
            path = item.get('path')
            items_info.append(_item_line(item_type, desc, path))
        
        return _text_only_injection(tool_name, len(multimodal_content), items_info)
    
    # Model supports vision - encode and inject images
    try:
        encoded_items = []
        for item in multimodal_content:
            # item is already a dict
            encoded = encode_multimodal_item(item)
            if encoded:
                encoded_items.append(encoded)
        
        if not encoded_items:
            return None
        
        content = create_injection_message_content(
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            encoded_items=encoded_items,
            supports_audio=supports_audio
        )
        
        return {"role": "user", "content": content}
        
    except Exception as e:
        logger.warning("Failed to create multimodal injection from dict: %s", e)
        return None


def create_anthropic_multimodal_injection_from_dict(
    tool_msg_dict: Dict[str, Any],
    supports_vision: bool,
    model_name: str = "unknown"
) -> Optional[Dict[str, Any]]:
    """Create injected user message from serialized dict for Anthropic format.
    
    This is used by Anthropic batch client where messages are serialized dicts.
    
    Args:
        tool_msg_dict: Dict with role='tool', content, and optionally multimodal_content
        supports_vision: Whether the model supports vision/image_input
        model_name: Model name for logging
    
    Returns:
        dict for user message in Anthropic format or None
    """
    multimodal_content = tool_msg_dict.get('multimodal_content')
    if not multimodal_content:
        return None
    
    tool_name = tool_msg_dict.get('name') or 'tool'
    tool_call_id = tool_msg_dict.get('tool_call_id')
    
    if not supports_vision:
        # Same text fallback
        return create_multimodal_injection_from_dict(tool_msg_dict, supports_vision=False, model_name=model_name)
    
    # Model supports vision - encode in Anthropic format
    try:
        return _anthropic_injection(multimodal_content, tool_name, tool_call_id)
        
    except Exception as e:
        logger.warning("Failed to create Anthropic multimodal injection from dict: %s", e)
        return None


def create_gemini_multimodal_parts_from_dict(
    tool_msg_dict: Dict[str, Any]
) -> Optional[List["EncodedMultimodalContent"]]:
    """Encode multimodal content from serialized dict for Gemini inline parts.
    
    This is used by Gemini batch client where messages are serialized dicts.
    Gemini supports native multimodal in tool responses via inlineData parts.
    
    Args:
        tool_msg_dict: Dict with role='tool' and optionally multimodal_content
    
    Returns:
        List of EncodedMultimodalContent items or None
    """
    multimodal_content = tool_msg_dict.get('multimodal_content')
    if not multimodal_content:
        return None
    
    try:
        encoded_items = []
        for item in multimodal_content:
            encoded = encode_multimodal_item(item)
            if encoded:
                encoded_items.append(encoded)
        
        return encoded_items if encoded_items else None
        
    except Exception as e:
        logger.warning("Failed to encode multimodal content for Gemini batch: %s", e)
        return None
