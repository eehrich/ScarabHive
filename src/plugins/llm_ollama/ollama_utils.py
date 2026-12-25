"""Utility functions for Ollama API content normalization.

Ollama uses a different format than OpenAI/Anthropic:
- Images are in a separate 'images' field (base64 strings)
- Content is always a string, not an array
- No support for audio/video

Format:
{
    "role": "user",
    "content": "What is in this image?",
    "images": ["<base64-encoded-data>"]
}
"""
from typing import Any

from agent_system.llm.models import leave_out, read_part
from agent_system.utils.multimodal_media import MediaLimits, fit_part


def extract_images_from_content(content: Any, *, allow_image: bool = True) -> tuple[str, list[str]]:
    """The text of a message and its images as base64.

    Audio, video and an image that is only an address leave a note in the text: Ollama takes none of them.
    """
    if not isinstance(content, list):
        return str(content) if content else "", []

    texts, images = [], []
    for part in map(read_part, content):
        image, reason = None, f"Ollama takes text and images, no {part.kind or 'such part'}"
        if part.kind == "image":
            if not allow_image:
                image, reason = None, "no image input for this model on this route"
            else:
                image, reason = fit_part(part, MediaLimits()) if part.data else (
                    None, "Ollama takes the data, not an address" if part.url else "it holds no data")
        if image and image.data:
            images.append(image.data)
        elif part.kind in ("text", "text_file"):
            texts.append(part.as_text())
        else:
            texts.append(leave_out(part, reason or ""))
    return "\n".join(text for text in texts if text), images


def normalize_message(message: dict[str, Any], *, allow_image: bool = True) -> dict[str, Any]:
    """Normalize a message for Ollama API format.
    
    Extracts images from content and puts them in separate 'images' field.
    
    Args:
        message: Message dict with role, content, etc.
        allow_image: If False, replace image parts with a note instead of populating ``images``.
        
    Returns:
        Normalized message dict for Ollama API
    """
    result = {}
    
    # Copy standard fields
    if "role" in message:
        result["role"] = message["role"]
    
    # Handle content - extract images
    content = message.get("content")
    text_content, images = extract_images_from_content(content, allow_image=allow_image)
    
    result["content"] = text_content
    
    if images:
        result["images"] = images
    
    # Copy tool_calls if present
    if "tool_calls" in message:
        result["tool_calls"] = message["tool_calls"]
    
    # Copy tool_call_id for tool responses
    if "tool_call_id" in message:
        result["tool_call_id"] = message["tool_call_id"]
    
    # Copy name if present
    if "name" in message:
        result["name"] = message["name"]
        # /api/chat names a tool result's tool in `tool_name`; `name` is not
        # a field it reads.
        if message.get("role") == "tool":
            result["tool_name"] = message["name"]

    # A thinking model's reasoning goes back in the field it came out of.
    # The chat template decides how much of it to render (typically only the
    # current turn's, which is what a tool-calling model needs to continue).
    if message.get("role") == "assistant" and message.get("reasoning_content"):
        result["thinking"] = message["reasoning_content"]

    return result


def normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize a list of messages for Ollama API.
    
    Args:
        messages: List of message dicts
        
    Returns:
        List of normalized messages for Ollama API
    """
    return [normalize_message(msg) for msg in messages]
