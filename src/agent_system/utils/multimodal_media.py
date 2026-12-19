"""Media a tool hands back, before any provider sees it: the size limits, image checks and conversion, the frozen copies of local files, audio conversion, and the encoding into base64 content."""
from __future__ import annotations

import base64
import hashlib
import io
import logging
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

# A stored data/... path (session history, a media store's index) lands in
# the data directory, wherever it is configured.
from agent_system.paths import resolve_data_path
from agent_system.utils.path_sandbox import remote_outside

if TYPE_CHECKING:
    from ..llm.models import MultimodalToolContent

logger = logging.getLogger(__name__)


# Default size limits
DEFAULT_MAX_IMAGE_SIZE_MB = 20.0
DEFAULT_MAX_AUDIO_SIZE_MB = 25.0


def attach_limit_mb(kind: str) -> float:
    """The largest file of ``kind`` ("image", "audio", "video") an LLM request
    still carries; a larger attachment is dropped silently at encoding time."""
    return DEFAULT_MAX_AUDIO_SIZE_MB if kind == "audio" else DEFAULT_MAX_IMAGE_SIZE_MB


def attach_problem(path: "Path | str", kind: str) -> Optional[str]:
    """Why a file would not reach the model as an attachment, or None.

    For tools that attach files: a file above the limit is dropped silently
    per request, and a tool answering "loaded" for it reports a success the
    model never sees.
    """
    try:
        size_mb = Path(path).stat().st_size / (1024 * 1024)
    except OSError as exc:
        return f"{Path(path).name}: cannot be read ({type(exc).__name__})"
    limit = attach_limit_mb(kind)
    if size_mb > limit:
        return f"{Path(path).name}: {size_mb:.1f} MB is over the {limit:g} MB a request carries for {kind}"
    if kind == "image":
        try:
            return _image_problem(Path(path))
        except OSError as exc:
            return f"{Path(path).name}: cannot be read ({type(exc).__name__})"
    return None


def _sniff_image(data: bytes) -> Optional[str]:
    """The mime type of PNG, JPEG or WebP bytes, else None."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _to_eight_bit(img: Any) -> Any:
    """``img`` in a mode PNG keeps as it is.

    16-bit and float pictures are scaled from their own range: a plain
    convert() clipped them (3000 in 16 bit became white, 0.5 as float black).
    """
    if img.mode in ("1", "L", "LA", "P", "RGB", "RGBA"):
        return img
    if img.mode.startswith(("I", "F")):
        low, high = img.convert("F").getextrema()
        scale = 255.0 / ((high - low) or 1.0)
        return img.convert("F").point(lambda v: (v - low) * scale).convert("L")
    has_alpha = "A" in img.getbands() or "transparency" in img.info
    return img.convert("RGBA" if has_alpha else "RGB")


def _encoded(img: Any, fmt: str, **options: Any) -> bytes:
    out = io.BytesIO()
    img.save(out, fmt, **options)
    return out.getvalue()


def viewable_image(data: bytes) -> Optional[Tuple[bytes, str]]:
    """The image as PNG, JPEG or WebP bytes with their mime type, or None.

    Those three are what every vision API takes; a router's provider refused
    GIF, and any other format (BMP, an IFF picture named .png) fails the whole
    request with 400. The attachment is encoded again for every later
    request, so one wrong file ended every call of the session. The type is
    read from the bytes, not from the file name. Other formats Pillow reads
    become PNG, lossless; a photo whose PNG would be over the image limit
    becomes JPEG, unless it has transparency.
    """
    mime = _sniff_image(data)
    if mime is not None:
        return data, mime
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            flat = _to_eight_bit(img)
            png = _encoded(flat, "PNG")
            if (len(png) <= DEFAULT_MAX_IMAGE_SIZE_MB * 1024 * 1024
                    or "A" in flat.getbands() or "transparency" in flat.info):
                return png, "image/png"
            return _encoded(flat.convert("RGB"), "JPEG", quality=90), "image/jpeg"
    except Exception:
        return None


def _image_problem(path: Path) -> Optional[str]:
    data = path.read_bytes()
    viewable = viewable_image(data)
    if viewable is None:
        return (f"{path.name}: not an image a model can view: the content is no PNG, JPEG "
                f"or WebP, nor an image format that converts (it starts with {data[:12]!r}). "
                f"Convert it to PNG first.")
    size_mb = len(viewable[0]) / (1024 * 1024)
    limit = attach_limit_mb("image")
    if size_mb > limit:
        return (f"{path.name}: {size_mb:.1f} MB once converted to {viewable[1]}, over the "
                f"{limit:g} MB a request carries for image")
    return None


# OpenAI only supports these audio formats
OPENAI_SUPPORTED_AUDIO_FORMATS = {"wav", "mp3"}
OPENAI_AUDIO_CONVERSION_TARGET = "mp3"  # Convert unsupported formats to MP3


def _local_path(value: Any) -> Optional[Path]:
    """A history path as it will be opened, or None for a host or device path.

    This runs on every LLM request for every path in the history, and any tool
    can write one there. On Windows, exists()/stat() on ``\\\\host\\share\\...``
    (or ``\\\\?\\UNC\\...``, ``\\??\\UNC\\...``) connects to that host and signs
    in with the user's NTLM credentials -- so it is refused on the text alone,
    before any file system call. The caller treats None like a missing file.
    """
    path = resolve_data_path(value)
    if remote_outside(str(path), Path.cwd(), ()):
        logger.warning("Multimodal host/device path refused: %s", path)
        return None
    return path


# A tool's media as it returned it, by (path, sha256). Every request encodes
# the history's media again from disk, so a tool rendering again to the same
# path showed the newer image in the older turn too, a deleted file turned it
# into "not found", and the prompt cache broke there (measured on one image
# agent: 23 breaks in 26 sessions within a day).
# ponytail: per process and capped; after a restart a changed file is dropped
# from its turn instead (still no wrong image). A snapshot on disk would keep
# it across restarts, at the price of a store that needs its own cleanup.
_FROZEN: "OrderedDict[Tuple[str, str], bytes]" = OrderedDict()
_FROZEN_MAX_BYTES = 256 * 1024 * 1024
_frozen_size = 0


def content_sha256(value: Any, kind: str = "image") -> Optional[str]:
    """The sha256 of a local media file, or None when there is none to read.

    None as well above the size a request carries for *kind*: such a file is
    never encoded, and hashing it would only hold up the tool's answer.
    """
    path = _local_path(value) if value else None
    try:
        if path is None or path.stat().st_size > attach_limit_mb(kind) * 1024 * 1024:
            return None
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    except OSError:
        return None


def _freeze(key: Tuple[str, str], data: bytes) -> None:
    global _frozen_size
    if key in _FROZEN or len(data) > _FROZEN_MAX_BYTES:
        return
    _FROZEN[key] = data
    _frozen_size += len(data)
    while _frozen_size > _FROZEN_MAX_BYTES:
        _frozen_size -= len(_FROZEN.popitem(last=False)[1])


def _frozen_key(item: Any, path: Path) -> Optional[Tuple[str, str]]:
    sha = getattr(item, "sha256", None) if not isinstance(item, dict) else item.get("sha256")
    return (str(path), sha) if sha else None


def frozen_media(item: Any) -> Optional[bytes]:
    """The bytes a request sends for *item* although its file is gone, or None."""
    path = getattr(item, "path", None) if not isinstance(item, dict) else item.get("path")
    local = _local_path(path) if path else None
    key = _frozen_key(item, local) if local is not None else None
    return _FROZEN.get(key) if key else None


def _media_available(item: Any, path: Optional[Path]) -> bool:
    """Whether *item* can still be shown: as frozen, or from its file."""
    if path is None:
        return False
    key = _frozen_key(item, path)
    return (key is not None and key in _FROZEN) or path.exists()


def _convert_audio_for_openai(
    audio_bytes: bytes,
    source_format: str,
) -> Tuple[bytes, str]:
    """Convert audio to OpenAI-compatible format if needed.
    
    OpenAI only supports WAV and MP3 for input_audio. This function
    converts unsupported formats (FLAC, OGG, etc.) to MP3.
    
    Args:
        audio_bytes: Raw audio bytes
        source_format: Source format (e.g., "flac", "ogg", "wav")
    
    Returns:
        Tuple of (converted_bytes, new_mime_type)
        If no conversion needed, returns original bytes with original mime_type
    """
    source_format = source_format.lower().lstrip(".")
    
    # Already supported - no conversion needed
    if source_format in OPENAI_SUPPORTED_AUDIO_FORMATS:
        mime_map = {"wav": "audio/wav", "mp3": "audio/mpeg"}
        return audio_bytes, mime_map.get(source_format, f"audio/{source_format}")
    
    # Need to convert to MP3
    try:
        from pydub import AudioSegment
        
        # Load audio from bytes
        audio = AudioSegment.from_file(io.BytesIO(audio_bytes), format=source_format)
        
        # Export to MP3
        output_buffer = io.BytesIO()
        audio.export(output_buffer, format="mp3", bitrate="128k")
        output_buffer.seek(0)
        
        converted_bytes = output_buffer.read()
        logger.debug(
            "Converted audio from %s to MP3: %d bytes → %d bytes",
            source_format, len(audio_bytes), len(converted_bytes)
        )
        return converted_bytes, "audio/mpeg"
        
    except ImportError:
        logger.warning(
            "pydub not available for audio conversion. FLAC/OGG files may not work with OpenAI."
        )
        return audio_bytes, f"audio/{source_format}"
    except Exception as e:
        logger.error("Failed to convert audio from %s to MP3: %s", source_format, e)
        # Return original - let OpenAI reject it with a clear error
        return audio_bytes, f"audio/{source_format}"


@dataclass
class EncodedMultimodalContent:
    """Base64-encoded multimodal content ready for LLM consumption."""
    type: str  # "image", "audio", "video"
    mime_type: str  # e.g., "image/png", "audio/wav"
    data: str  # Base64 encoded content
    description: Optional[str] = None


@dataclass
class MultimodalError:
    """Error information for multimodal content that couldn't be encoded."""
    type: str  # "image", "audio", "video"
    path: str
    error: str  # Human-readable error message


def extract_inline_media(item: Any) -> Tuple[Optional[bytes], Optional[str], Optional[str]]:
    """Pull the payload back out of a message content item — the inverse of the
    injection builders in multimodal_tool_content.

    Media sits in a conversation in one of five shapes, all written by the
    builders in multimodal_tool_content (or by multimodal_processor.encode_*_to_data_url):

    1. ``{"source": {"data": <base64 str|bytes>, "media_type": ...}}``  Anthropic
    2. ``{"image_url": {"url": "data:<mime>;base64,..."}}``             OpenAI
    3. ``{"inline_data": {"data": ..., "mime_type": ...}}``             Gemini
    4. ``{"audio_url": "data:<mime>;base64,..."}``                      OpenAI audio
    5. ``{"video_url": "data:<mime>;base64,..."}``

    Items that carry only a file path (MultimodalToolContent) or a remote URL
    have no inline payload and yield ``(None, mime, name)``.

    Args:
        item: Content item — dict or pydantic model (ImageContent, AudioContent, …).

    Returns:
        (raw bytes or None, mime type or None, original filename or None)

    Raises:
        ValueError: a base64 payload is present but cannot be decoded.
    """
    if isinstance(item, dict):
        d: Any = item
    elif hasattr(item, "model_dump"):
        d = item.model_dump()
    else:
        return None, None, None
    if not isinstance(d, dict):
        return None, None, None

    name = d.get("name")
    mime = d.get("media_type") or d.get("mime_type")

    def _from_data_url(url: Any) -> Tuple[Optional[str], Optional[str]]:
        if isinstance(url, str) and ";base64," in url:
            head, payload = url.split(";base64,", 1)
            return payload, (head[5:] if head.startswith("data:") else None)
        return None, None

    b64: Optional[str] = None

    for container, mime_key in ((d.get("source"), "media_type"),
                                (d.get("inline_data"), "mime_type")):
        if isinstance(container, dict) and container.get("data"):
            data = container["data"]
            mime = container.get(mime_key) or mime
            if isinstance(data, bytes):
                return data, mime, name
            b64 = data
            break

    if b64 is None:
        image_url = d.get("image_url")
        url = image_url.get("url") if isinstance(image_url, dict) else image_url
        for candidate in (url, d.get("audio_url"), d.get("video_url")):
            payload, url_mime = _from_data_url(candidate)
            if payload:
                b64, mime = payload, (url_mime or mime)
                break

    if b64 is None:
        # Last resort: payload directly on the item. Not written by any builder
        # in multimodal_tool_content, but older conversation entries and hand-built items
        # carry it, and dropping the shape here silently disables both
        # deduplication and pre-compaction storage for them.
        loose = d.get("data")
        if isinstance(loose, bytes):
            return loose, mime, name
        if isinstance(loose, str) and loose:
            b64 = loose

    if b64 is None:
        return None, mime, name
    # binascii.Error is a ValueError subclass — a corrupt payload surfaces
    # instead of silently becoming "no media here".
    return base64.b64decode(b64), mime, name


def encode_multimodal_item(
    item: "MultimodalToolContent | Dict[str, Any]",
    max_size_mb: Optional[float] = None
) -> Optional[EncodedMultimodalContent]:
    """Encode a single multimodal item to base64.
    
    Args:
        item: MultimodalToolContent or dict with type, path, mime_type, description
        max_size_mb: Maximum file size in MB (default: type-specific limits)
    
    Returns:
        EncodedMultimodalContent or None if encoding fails/skipped
    """
    # Handle both Pydantic model and dict
    if hasattr(item, "path"):
        path = _local_path(item.path)
        content_type = item.type
        mime_type = item.mime_type
        description = getattr(item, "description", None)
    else:
        path = _local_path(item.get("path", ""))
        content_type = item.get("type", "image")
        mime_type = item.get("mime_type", "application/octet-stream")
        description = item.get("description")

    if path is None:
        return None
    key = _frozen_key(item, path)
    file_bytes = _FROZEN.get(key) if key else None
    if file_bytes is not None:
        _FROZEN.move_to_end(key)
    else:
        if not path.exists():
            logger.warning("Multimodal file not found: %s", path)
            return None

        # Determine size limit
        if max_size_mb is None:
            max_size_mb = (
                DEFAULT_MAX_AUDIO_SIZE_MB if content_type == "audio"
                else DEFAULT_MAX_IMAGE_SIZE_MB
            )

        # Check size
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > max_size_mb:
            logger.warning(
                "Multimodal file too large: %s (%.1f MB > %.1f MB limit)",
                path, size_mb, max_size_mb
            )
            return None

        # Read file bytes
        try:
            file_bytes = path.read_bytes()
        except Exception as e:
            logger.error("Failed to read multimodal file %s: %s", path, e)
            return None
        if key and hashlib.sha256(file_bytes).hexdigest() != key[1]:
            # Another file now: showing it would put it into the older turn.
            logger.warning("Multimodal file changed since its tool returned it: %s", path)
            return None
        if content_type == "image":
            viewable = viewable_image(file_bytes)
            if viewable is None:
                logger.warning("Not an image a model can view, left out of the request: %s", path)
                return None
            file_bytes = viewable[0]
            if len(file_bytes) > max_size_mb * 1024 * 1024:
                logger.warning("Image too large once converted, left out: %s (%.1f MB)",
                               path, len(file_bytes) / (1024 * 1024))
                return None
        if key:
            # The converted bytes: a conversion runs once per file, not per request.
            _freeze(key, file_bytes)
    size_mb = len(file_bytes) / (1024 * 1024)

    if content_type == "image":
        # Read from the bytes: a file's own, a conversion's or a frozen copy.
        mime_type = _sniff_image(file_bytes) or mime_type

    # For audio: convert to OpenAI-compatible format if needed
    if content_type == "audio":
        source_format = path.suffix.lstrip(".").lower() or mime_type.split("/")[-1]
        file_bytes, mime_type = _convert_audio_for_openai(file_bytes, source_format)
    
    # Base64 encode
    data = base64.b64encode(file_bytes).decode("utf-8")
    
    logger.debug(
        "Encoded multimodal content: %s (%s, %.1f MB)",
        path, mime_type, size_mb
    )
    
    return EncodedMultimodalContent(
        type=content_type,
        mime_type=mime_type,
        data=data,
        description=description
    )
