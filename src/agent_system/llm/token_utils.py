"""How many prompt tokens a message, a tool list or a media file will cost, estimated without a tokenizer.

How the constants were found and how far off they are: docs/llm_usage_tracking.md, "The token estimate".
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from ..paths import resolve_data_path
from ..utils.fields import field_of
from ..utils.media_duration import (
    AUDIO_BYTES_PER_SECOND, VIDEO_BYTES_PER_SECOND, audio_duration_seconds, video_duration_seconds,
)
from .models import ChatMessage


logger = logging.getLogger(__name__)

# One image, whatever its size and form (file, inline payload, remote URL): the provider bills the picture, not the
# bytes it came in. Gemini 3's flat cost, not an upper bound: the hooks take max(provider count, estimate), which
# corrects an estimate that is too low after one call and never one that is too high.
TOKENS_PER_IMAGE = 1120
# https://ai.google.dev/gemini-api/docs/tokens
TOKENS_PER_AUDIO_SECOND = 41  # Gemini: audio = 32 tokens/second, increased by ~30% for accuracy
TOKENS_PER_VIDEO_SECOND = 263  # Gemini: video = 263 tokens/second

# Characters per token, fitted to the prompt tokens of real requests, most of them German prose. Plain English and code
# come out too high, which is the safe side: a budget built on the estimate trims early rather than overflows.
CHARS_PER_TOKEN = 3.3
JSON_CHARS_PER_TOKEN = 2.85

AUDIO_EXTENSIONS = {'.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac', '.wma', '.aiff', '.opus'}
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.wmv', '.flv', '.m4v'}


def estimate_file_tokens(path: Union[str, Path], file_type: str | None = None) -> int:
    """What a media file costs: audio and video by their duration, or by their size when it cannot be read; an image
    TOKENS_PER_IMAGE. *file_type* ("audio", "video", "image") helps where the extension says nothing. 0 for a file that
    does not exist or cannot be read. May decode an audio file: call it off the event loop."""
    try:
        # Where the request encodes it from: a stored data/... path is in the data directory (multimodal_media).
        file_path = resolve_data_path(path)
        if not file_path.exists():
            return 0
        
        suffix = file_path.suffix.lower()
        
        is_audio = file_type == 'audio' or suffix in AUDIO_EXTENSIONS
        is_video = file_type == 'video' or suffix in VIDEO_EXTENSIONS
        
        if is_audio:
            duration = audio_duration_seconds(file_path)
            if duration is not None:
                tokens = int(duration * TOKENS_PER_AUDIO_SECOND)
                logger.debug(f"Estimated {tokens:,} tokens for audio {file_path} ({duration:.1f}s)")
                return tokens
            file_size = file_path.stat().st_size
            estimated_seconds = file_size / AUDIO_BYTES_PER_SECOND
            tokens = int(estimated_seconds * TOKENS_PER_AUDIO_SECOND)
            logger.debug(f"Estimated {tokens:,} tokens for audio {file_path} (fallback from {file_size:,} bytes)")
            return tokens
            
        elif is_video:
            duration = video_duration_seconds(file_path)
            if duration is not None:
                tokens = int(duration * TOKENS_PER_VIDEO_SECOND)
                logger.debug(f"Estimated {tokens:,} tokens for video {file_path} ({duration:.1f}s)")
                return tokens
            file_size = file_path.stat().st_size
            estimated_seconds = file_size / VIDEO_BYTES_PER_SECOND
            tokens = int(estimated_seconds * TOKENS_PER_VIDEO_SECOND)
            logger.debug(f"Estimated {tokens:,} tokens for video {file_path} (fallback)")
            return tokens
        
        else:
            # An image, or an unknown file: one image, however large.
            return TOKENS_PER_IMAGE

    except Exception as e:
        logger.debug(f"Could not estimate tokens for file {path}: {e}")
    return 0


#: A key of a dict item, or an attribute of a pydantic one (extras included).
_field = field_of


def inline_payload(item: Any) -> tuple[int, str] | None:
    """Base64 length of an item's inline payload and its MIME type ("" when it names none); None without a payload.

    For dicts and pydantic items in the shapes of extract_inline_media, which decodes; this runs on every call for
    every media item still in the conversation. Raw bytes count as the base64 they are sent as.
    """
    for container, mime_key in (("source", "media_type"), ("inline_data", "mime_type")):
        box = _field(item, container)
        data = _field(box, "data")
        if isinstance(data, (str, bytes)) and data:
            length = len(data) if isinstance(data, str) else -(-len(data) // 3) * 4
            return length, str(_field(box, mime_key) or _field(item, "media_type")
                               or _field(item, "mime_type") or "")
    for key in ("image_url", "audio_url", "video_url"):
        url = _field(item, key)
        if isinstance(url, dict):
            url = url.get("url")
        cut = url.find(";base64,") if isinstance(url, str) else -1
        if cut >= 0:
            # Indices, not split(): the payload may be megabytes.
            head = url[:cut]
            return len(url) - cut - len(";base64,"), head[5:] if head.startswith("data:") else ""
    return None


def estimate_media_tokens(item: Any) -> int:
    """What a media item costs in the prompt, the same for every form it can take (file, inline payload, URL).

    Audio is counted by ``duration_seconds``, else by its size, video by its size; one that is only a URL is assumed to
    run 10 or 30 seconds. The medium comes from ``type``, and from the payload's MIME type only when ``type`` names
    none. Anything else costs 0.
    """
    kind = _field(item, "type")
    path = _field(item, "path")
    if path and kind in ("audio", "image", "video"):
        tokens = estimate_file_tokens(path, file_type=kind)
        if tokens:
            return tokens
        # The file is gone, but a request still sends the bytes its tool returned (multimodal_media).
        from agent_system.utils.multimodal_media import frozen_media
        frozen = frozen_media(item)
        if frozen is None:
            return 0
        if kind == "image":
            return TOKENS_PER_IMAGE
        per_second = AUDIO_BYTES_PER_SECOND if kind == "audio" else VIDEO_BYTES_PER_SECOND
        rate = TOKENS_PER_AUDIO_SECOND if kind == "audio" else TOKENS_PER_VIDEO_SECOND
        return int(len(frozen) / per_second * rate)
    payload = inline_payload(item)
    # Compared, not looked up: ``type`` is not promised to be a hashable str.
    if kind in ("image", "image_url"):
        kind = "image"
    elif kind not in ("audio", "video"):
        kind = payload[1].split("/")[0] if payload else ""
    raw_bytes = payload[0] * 3 // 4 if payload else 0
    if kind == "audio":
        duration = _field(item, "duration_seconds")
        if duration is not None:
            return int(duration * TOKENS_PER_AUDIO_SECOND)
        if payload:
            return int(raw_bytes / AUDIO_BYTES_PER_SECOND * TOKENS_PER_AUDIO_SECOND)
        return TOKENS_PER_AUDIO_SECOND * 10
    if kind == "video":
        if payload:
            return int(raw_bytes / VIDEO_BYTES_PER_SECOND * TOKENS_PER_VIDEO_SECOND)
        return TOKENS_PER_VIDEO_SECOND * 30
    return TOKENS_PER_IMAGE if kind == "image" else 0


def extract_text_from_content(content: Union[str, List[Any], Any]) -> str:
    """The text parts of a message's content (a text, a list of parts, None), text files included."""
    if content is None:
        return ""
    
    if isinstance(content, str):
        return content
    
    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, str):
                text_parts.append(item)
            elif isinstance(item, dict):
                item_type = item.get('type', '')
                if item_type == 'text':
                    text_parts.append(item.get('text', ''))
                elif item_type == 'text_file':
                    text_parts.append(item.get('content', ''))
            elif hasattr(item, 'type'):
                item_type = getattr(item, 'type', '')
                if item_type == 'text':
                    text_parts.append(getattr(item, 'text', ''))
                elif item_type == 'text_file':
                    text_parts.append(getattr(item, 'content', ''))
        return ' '.join(text_parts)
    
    return str(content)


def estimate_tools_token_count(tools_schema: List[Dict[str, Any]]) -> int:
    """What the tool definitions (OpenAI format) of a request cost; they go out with every call."""
    if not tools_schema:
        return 0

    total = 0
    for tool in tools_schema:
        tool_tokens = 10  # the wrapper: {"type": "function", "function": {...}}

        func = tool.get("function", {}) if isinstance(tool, dict) else {}
        if func:
            name = func.get("name", "")
            if name:
                tool_tokens += max(1, len(name) // 4)

            description = func.get("description", "")
            if description:
                tool_tokens += estimate_content_tokens(description)

            params = func.get("parameters", {})
            if params:
                import json
                try:
                    params_str = json.dumps(params)
                    tool_tokens += estimate_json_tokens(params_str)
                except (TypeError, ValueError):
                    tool_tokens += len(str(params)) // 4

            if func.get("strict"):
                tool_tokens += 2

        total += tool_tokens

    return total


def estimate_token_count(
    messages: Sequence[Union[ChatMessage, Dict[str, Any]]],
    tools: Optional[List[Dict[str, Any]]] = None
) -> int:
    """What a request with these messages (objects, or the dicts a session file stores) and *tools* costs in the prompt,
    media included."""
    total_tokens = 0

    for msg in messages:
        msg_tokens = 0
        
        if isinstance(msg, dict):
            msg_content = msg.get('content')
            msg_multimodal = msg.get('multimodal_content')
            msg_tool_calls = msg.get('tool_calls')
            msg_tool_call_id = msg.get('tool_call_id')
        else:
            msg_content = msg.content
            msg_multimodal = getattr(msg, 'multimodal_content', None)
            msg_tool_calls = getattr(msg, 'tool_calls', None)
            msg_tool_call_id = getattr(msg, 'tool_call_id', None)

        msg_tokens += 4  # role and structure

        if msg_content:
            text_content = extract_text_from_content(msg_content)
            msg_tokens += estimate_content_tokens(text_content)
            if isinstance(msg_content, list):
                msg_tokens += sum(estimate_media_tokens(item) for item in msg_content)

        # Attachments of a tool (mostly file paths) are encoded only at the call, but they are part of its cost.
        if msg_multimodal:
            msg_tokens += sum(estimate_media_tokens(item) for item in msg_multimodal)

        if msg_tool_calls:
            for tc in msg_tool_calls:
                msg_tokens += 10  # id, type, function wrapper

                func = tc.get("function", {})
                func_name = func.get("name", "")
                if func_name:
                    msg_tokens += len(func_name) // 4

                args_str = str(func.get("arguments", ""))
                if args_str:
                    msg_tokens += estimate_json_tokens(args_str)

        # Only the id: a tool result's content is counted above, like any message's.
        if msg_tool_call_id:
            msg_tokens += 8

        total_tokens += msg_tokens

    if tools:
        total_tokens += estimate_tools_token_count(tools)

    return total_tokens


def estimate_content_tokens(content: str) -> int:
    """Tokens of a text by its characters (CHARS_PER_TOKEN). Not by its words: tokenizers split long German words and
    dense punctuation."""
    if not content:
        return 0
    return int(len(content) / CHARS_PER_TOKEN)


def estimate_json_tokens(json_str: str) -> int:
    """Tokens of JSON: tool call arguments, tool schemas."""
    if not json_str:
        return 0
    return int(len(json_str) / JSON_CHARS_PER_TOKEN)
