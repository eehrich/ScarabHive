"""Media types: one table of file extensions, and what the bytes themselves say.

Not ``mimetypes``: its answer depends on the machine (the Windows registry says ``audio/x-flac``, newer Pythons
``audio/vnd.wave``), and a provider refuses a name it does not know. Where the bytes are at hand they decide
(``sniff_image``, ``sniff_audio``), the name is only the fallback.
"""
from __future__ import annotations

from typing import Optional

#: Extension -> (kind, MIME type). No allowlist: a tool that takes only some of these names its own selection.
MEDIA_TYPES: dict[str, tuple[str, str]] = {
    ".png": ("image", "image/png"),
    ".jpg": ("image", "image/jpeg"),
    ".jpeg": ("image", "image/jpeg"),
    ".webp": ("image", "image/webp"),
    ".gif": ("image", "image/gif"),
    ".bmp": ("image", "image/bmp"),
    ".tiff": ("image", "image/tiff"),
    ".tif": ("image", "image/tiff"),
    ".wav": ("audio", "audio/wav"),
    ".mp3": ("audio", "audio/mpeg"),
    ".ogg": ("audio", "audio/ogg"),
    ".flac": ("audio", "audio/flac"),
    ".m4a": ("audio", "audio/mp4"),
    ".aac": ("audio", "audio/aac"),
    ".aiff": ("audio", "audio/aiff"),
    ".mp4": ("video", "video/mp4"),
    ".webm": ("video", "video/webm"),  # also what a browser records speech into: "audio/webm" where the kind is known
    ".mov": ("video", "video/quicktime"),
    ".avi": ("video", "video/avi"),
}

#: Other names of the same types, as browsers, operating systems and MCP servers send them.
_OTHER_NAMES = {
    "image/jpg": "image/jpeg",
    "audio/mp3": "audio/mpeg",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/vnd.wave": "audio/wav",
    "audio/x-flac": "audio/flac",
    "audio/m4a": "audio/mp4",
    "audio/x-m4a": "audio/mp4",
    "audio/x-aac": "audio/aac",
    "audio/x-aiff": "audio/aiff",
    "video/x-msvideo": "video/avi",
}

# Reversed, so that the first extension listed for a type wins (.jpg, not .jpeg).
_EXTENSIONS = {mime: extension for extension, (_, mime) in reversed(MEDIA_TYPES.items())} | {"audio/webm": ".webm"}


def plain_mime(mime: str) -> str:
    """*mime* under the name of the table, without parameters (``audio/webm;codecs=opus``)."""
    name = mime.split(";", 1)[0].strip().lower()
    return _OTHER_NAMES.get(name, name)


def extension_of(mime: str) -> str:
    """The file extension for a MIME type, or "" for one that is not in the table."""
    return _EXTENSIONS.get(plain_mime(mime), "")


def audio_mime(audio_format: str) -> str:
    """The MIME type of an audio format named as a wire or a file suffix names it ("mp3", ".m4a")."""
    short = audio_format.lower().lstrip(".")
    kind, mime = MEDIA_TYPES.get(f".{short}", ("", ""))
    return mime if kind == "audio" else f"audio/{short}"


def audio_format(mime: str) -> str:
    """The short name some wires want beside the data ("mp3", "wav", "m4a")."""
    return extension_of(mime).lstrip(".") or plain_mime(mime).rpartition("/")[2]


def sniff_image(data: bytes) -> Optional[str]:
    """The MIME type of PNG, JPEG, WebP or GIF bytes, else None."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return None


def sniff_heif(data: bytes) -> Optional[str]:
    """"image/heic" or "image/heif", as phones take pictures, else None. AVIF is the same container and not meant."""
    if data[4:8] != b"ftyp":
        return None
    box = data[:min(int.from_bytes(data[:4], "big"), 256)]
    brands = {box[8:12], *(box[at:at + 4] for at in range(16, len(box), 4))}
    if brands & {b"avif", b"avis"}:
        return None
    if brands & {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"hevm", b"hevs"}:
        return "image/heic"
    return "image/heif" if brands & {b"mif1", b"msf1"} else None


def sniff_audio(data: bytes) -> Optional[str]:
    """The MIME type of audio bytes, else None. MP4 and WebM hold video too: ask only for what is meant to be audio."""
    if data[:4] == b"RIFF" and data[8:12] not in (b"WEBP", b"AVI "):
        return "audio/wav"
    if data.startswith(b"fLaC"):
        return "audio/flac"
    if data.startswith(b"OggS"):
        return "audio/ogg"
    if data[:4] == b"FORM" and data[8:12] in (b"AIFF", b"AIFC"):  # other IFF files are pictures, or audio nobody takes
        return "audio/aiff"
    if data[4:8] == b"ftyp":
        return "audio/mp4"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "audio/webm"
    if data.startswith(b"ID3"):
        return "audio/mpeg"
    if len(data) > 1 and data[0] == 0xFF:
        if data[1] & 0xF6 == 0xF0:  # AAC (ADTS): 12 sync bits, then layer 00, which no MPEG audio frame has
            return "audio/aac"
        if data[1] & 0xE0 == 0xE0:  # MPEG audio frame: 11 sync bits
            return "audio/mpeg"
    return None
