"""Content parts as the Chat Completions API takes them, for the SDK, the HTTPX and the batch client.

The API refuses fields it does not know (the ``name`` beside an image), and a model without audio or video input
refuses such a part: a note stands in its place (``llm.models.leave_out``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from agent_system.llm.cache_key import MARKER_STYLE_ANTHROPIC
from agent_system.llm.models import MEDIA_KINDS, ContentPart, content_as_text, leave_out, read_part
from agent_system.utils.media_types import audio_format
from agent_system.utils.multimodal_media import CLAUDE_IMAGES, MediaLimits, fit_part
from plugins.llm_common.api_keys import targets_openai

#: Parts of the wire that ``read_part`` has no kind for: they pass as they are.
_NATIVE = frozenset({"file", "refusal"})


def media_limits(model: str, base_url: Optional[str], marker_style: Optional[str] = None) -> MediaLimits:
    """What an OpenAI-shaped route takes of an image and a recording.

    Claude behind a router refuses the images it refuses on its own API. OpenAI itself takes WAV and MP3 only, a router
    may know more.
    """
    if marker_style == MARKER_STYLE_ANTHROPIC or "claude" in model.lower():
        return CLAUDE_IMAGES
    return MediaLimits(other_audio=not targets_openai(base_url))


def input_audio_item(part: ContentPart) -> Optional[Dict[str, Any]]:
    """An audio part as ``input_audio``, the form of Chat Completions and of the Responses API; None without data.

    The wire names a format instead of a MIME type and takes no address.
    """
    if not part.data:
        return None
    return {"type": "input_audio",
            "input_audio": {"data": part.data, "format": audio_format(part.mime or "audio/wav")}}


def media_address(part: ContentPart) -> Optional[str]:
    """Where an image or a video lies, its data as a ``data:`` URL; None when the part holds neither."""
    mime = part.mime or ("video/mp4" if part.kind == "video" else "image/png")
    return f"data:{mime};base64,{part.data}" if part.data else part.url


def _wire_parts(item: Any, allow_audio: bool, allow_video: bool, limits: MediaLimits,
                allow_image: bool = True) -> List[Dict[str, Any]]:
    """One content part as the API takes it, or a note in its place; behind an image made smaller, a line that says so."""
    if isinstance(item, dict) and item.get("type") in _NATIVE:
        return [item]
    given = read_part(item)
    if given.kind in ("text", "text_file"):
        return [{"type": "text", "text": given.as_text()}]
    if not given.kind:
        return [{"type": "text", "text": leave_out(given, "unknown kind of content")}]
    if not {"image": allow_image, "audio": allow_audio, "video": allow_video}[given.kind]:
        return [{"type": "text", "text": leave_out(given, f"no {given.kind} input for this model on this route")}]
    part, note = fit_part(given, limits)
    if part is None:
        return [{"type": "text", "text": leave_out(given, note or "")}]
    converted, reason = None, "it holds neither data nor an address"
    if part.kind == "audio":
        converted, reason = input_audio_item(part), "it holds no audio data"
    elif url := media_address(part):
        detail = {"detail": part.detail} if part.detail else {}
        converted = {"type": f"{part.kind}_url", f"{part.kind}_url": {"url": url, **detail}}
    wire = [converted or {"type": "text", "text": leave_out(part, reason)}]
    return [*wire, {"type": "text", "text": note}] if note else wire


def normalize_content_item(item: Any, allow_audio: bool = False, allow_video: bool = False,
                           allow_image: bool = True) -> Dict[str, Any]:
    """One content part as the API takes it, or a note in the place of one that cannot be sent.

    ``allow_audio`` / ``allow_video``: the model behind the route takes it (Gemini through OpenRouter does).
    """
    return _wire_parts(item, allow_audio, allow_video, MediaLimits(), allow_image=allow_image)[0]


def normalize_content_list(content: List[Any], allow_audio: bool = False, allow_video: bool = False,
                           limits: MediaLimits = MediaLimits(), allow_image: bool = True) -> List[Dict[str, Any]]:
    """The parts of a message -- models, dicts or strings -- as the API takes them (``normalize_content_item``).

    ``limits``: what the provider behind the route takes of an image and a recording (``media_limits``).
    """
    return [wire for item in content
            for wire in _wire_parts(item, allow_audio, allow_video, limits, allow_image=allow_image)]


def normalize_message_content(
    content: Any,
    allow_audio: bool = False,
    allow_video: bool = False,
    limits: MediaLimits = MediaLimits(),
    allow_image: bool = True,
) -> Any:
    """Normalize message content for OpenAI API.
    
    Handles both string content and list content.
    
    Args:
        content: Message content (str, list, or other)
        allow_audio: If True, keep audio content (for Gemini via OpenRouter)
        allow_video: If True, keep video content (for Gemini via OpenRouter)
        limits: What the provider behind the route takes of one image
        allow_image: If True, keep image content; False replaces images with a note
        
    Returns:
        Normalized content - string, list of dicts, or empty string
    """
    if isinstance(content, str):
        return content
    
    if isinstance(content, list):
        normalized = normalize_content_list(content, allow_audio=allow_audio, allow_video=allow_video,
                                            limits=limits, allow_image=allow_image)
        if not normalized:
            return ""
        # If only one text item, simplify to string
        if len(normalized) == 1 and normalized[0].get("type") == "text":
            return normalized[0].get("text", "")
        return normalized
    
    # Non-string, non-list content - convert to string
    if content is not None:
        return str(content)
    return ""


def tool_result_content(content: List[Any], name: Optional[str] = None, **takes: Any,
                        ) -> tuple[str, Optional[Dict[str, Any]]]:
    """A tool result given as parts: its text, and the user message that shows its media, or None without any.

    A tool message of the wire is text only; hold the user message in ``ToolRunInjections``. ``takes``: the keywords of
    ``normalize_content_list``.
    """
    media = [part for part in content if read_part(part).kind in MEDIA_KINDS]
    shown = {"role": "user", "content": [{"type": "text", "text": f"📎 [TOOL OUTPUT: {name or 'tool'}]"},
                                         *normalize_content_list(media, **takes)]}
    return content_as_text(content), shown if media else None


#: Message fields of the Chat Completions API.
CHAT_MESSAGE_FIELDS = frozenset({"role", "content", "name", "tool_calls", "tool_call_id"})


class ToolRunInjections:
    """Synthetic user messages that carry a tool result's images, placed AFTER
    the whole run of tool messages they belong to.

    The Chat Completions wire takes no image in a tool message, so a result's
    pictures follow it as a user message. Placed right after its own result,
    a non-last result of PARALLEL calls put a user message between tool
    messages (tool, user, tool), and the API refused the request: "tool_calls
    must be followed by tool messages". Held until the run of tool messages
    ends, the order is stable from one request to the next (cache prefix).

    Use: ``add(result, message_dict)`` for every message in order,
    ``hold(injection)`` after a tool message, ``flush(result)`` at the end.
    """

    def __init__(self) -> None:
        self._pending: List[Dict[str, Any]] = []

    def add(self, result: List[Dict[str, Any]], message: Dict[str, Any]) -> None:
        if message.get("role") != "tool":
            self.flush(result)
        result.append(message)

    def hold(self, injection: Dict[str, Any]) -> None:
        self._pending.append(injection)

    def flush(self, result: List[Dict[str, Any]]) -> None:
        result.extend(self._pending)
        self._pending.clear()
