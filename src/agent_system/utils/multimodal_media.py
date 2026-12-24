"""Media a tool hands back, on the way to a provider: size limits, image checks and conversion, and base64 encoding.

A request encodes the history's media again each time, so the bytes a tool returned are kept here (``_FROZEN``), with
what was made from them for a provider.
"""
from __future__ import annotations

import base64
import hashlib
import io
import logging
import shutil
import threading
import zlib
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Tuple

from agent_system.paths import resolve_data_path
from agent_system.utils.fields import field_of
from agent_system.utils.media_types import audio_format, audio_mime, plain_mime, sniff_audio, sniff_heif, sniff_image
from agent_system.utils.path_sandbox import opens_device, remote_outside

if TYPE_CHECKING:
    from ..llm.models import ContentPart, MultimodalToolContent

logger = logging.getLogger(__name__)


DEFAULT_MAX_IMAGE_SIZE_MB = 20.0
DEFAULT_MAX_AUDIO_SIZE_MB = 25.0


def attach_limit_mb(kind: str) -> float:
    """The largest file of ``kind`` ("image", "audio", "video") a request carries; for a larger one the model reads a note."""
    return DEFAULT_MAX_AUDIO_SIZE_MB if kind == "audio" else DEFAULT_MAX_IMAGE_SIZE_MB


def attach_problem(path: "Path | str", kind: str) -> Optional[str]:
    """Why a file would not reach the model as an attachment, or None.

    For tools that attach files: without it a tool answers "loaded" for a file that no request will carry.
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


class _LeftOut(Exception):
    """The reason an item does not go into the request."""


_NO_IMAGE = "its content is no image a model can view"
_TOO_LARGE = "it is larger than this provider takes and could not be made smaller"
#: Pillow's own limit for a picture that is no decompression bomb: some 90 megapixels, 360 MB as RGBA.
_MAX_PIXELS = 1024 * 1024 * 1024 // 4 // 3
_MAX_DECODER_BYTES = 400 * 1024 * 1024
_PNG_MODES = ("1", "L", "LA", "P", "RGB", "RGBA")


def _png_picture(data: bytes) -> bytes:
    """A PNG with the chunks its picture needs, and its EXIF tags. Pillow refuses one whose texts or colour profile are large
    or damaged; no other reader looks at them.

    Raises:
        ValueError: it is cut off, or damaged in a chunk no reader can do without.
    """
    kept, at, kind = [data[:8]], 8, b""
    while kind != b"IEND":
        size, kind = int.from_bytes(data[at:at + 4], "big"), data[at + 4:at + 8]
        chunk = memoryview(data)[at:at + 12 + size]
        if len(chunk) < 12 + size:
            raise ValueError("cut off")
        intact = zlib.crc32(chunk[4:-4]) == int.from_bytes(chunk[-4:], "big")
        critical = kind[:1].isupper()
        if critical and not intact:
            raise ValueError("damaged")
        if critical or (intact and kind in (b"tRNS", b"eXIf")):
            kept.append(chunk)
        at += 12 + size
    if not any(chunk[4:8] == b"IDAT" for chunk in kept):
        raise ValueError("no pixels")
    return b"".join(kept)


def open_image(data: bytes) -> Any:
    """The image with its header read and nothing decoded yet; a PNG is checked for damage.

    Raises:
        _LeftOut: no image, or one with too many pixels to decode. A JPEG may have more: it decodes at an eighth of its size.
    """
    from PIL import Image, JpegImagePlugin
    mime = sniff_image(data)
    try:
        if mime == "image/jpeg":
            return JpegImagePlugin.JpegImageFile(io.BytesIO(data))
        img = Image.open(io.BytesIO(_png_picture(data) if mime == "image/png" else data))
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise _LeftOut(f"it has more than {_MAX_PIXELS // 10**6} megapixels") from exc
    except Exception as exc:
        raise _LeftOut(_NO_IMAGE) from exc
    if img.width * img.height > _MAX_PIXELS:
        raise _LeftOut(f"it has more than {_MAX_PIXELS // 10**6} megapixels")
    return img


def _eight_bit(img: Any, factor: int = 1) -> Any:
    """*img* in a mode PNG keeps, *factor* times smaller.

    Strip by strip: a converted copy of the whole picture beside it would take its memory twice. 16-bit and float
    pictures are scaled from their own range: a plain convert() clips them to white or black.
    """
    from PIL import Image
    if factor == 1 and img.mode in _PNG_MODES:
        img.load()  # before the caller closes its file
        return img
    width, height = img.size
    rows = 64 * factor
    tops = range(0, height, rows)

    def strip(top: int) -> Any:
        return img.crop((0, top, width, min(top + rows, height)))

    deep = img.mode.startswith(("I", "F"))
    mode = "L" if deep else "RGBA" if img.has_transparency_data else "RGB"
    if deep:
        lows, highs = zip(*(strip(top).convert("F").getextrema() for top in tops))
        low = min(lows)
        scale = 255.0 / ((max(highs) - low) or 1.0)
    flat = Image.new(mode, (-(-width // factor), -(-height // factor)))
    for top in tops:
        part = strip(top)
        if deep:
            part = part.convert("F").point(lambda v: (v - low) * scale)
        flat.paste(part.convert(mode).reduce(factor), (0, top // factor))
    return flat


def _encoded(img: Any, fmt: str, **options: Any) -> bytes:
    out = io.BytesIO()
    img.save(out, fmt, **options)
    return out.getvalue()


def viewable_image(data: bytes) -> Optional[Tuple[bytes, str]]:
    """The image as PNG, JPEG or WebP bytes with their mime type, or None for what no model can be shown."""
    try:
        return _viewable(data)
    except _LeftOut:
        return None


def _viewable(data: bytes) -> Tuple[bytes, str]:
    """The image as PNG, JPEG or WebP bytes with their mime type: the gate every image of a request goes through.

    Every vision API takes those three; any other format, or a file cut off, fails the request with 400, and every later
    one of the session with it. The type is read from the bytes, not from the name. What else Pillow reads is converted.

    Raises:
        _LeftOut: why no model can be shown it.
    """
    mime = sniff_image(data)
    with open_image(data) as img:
        if mime in ("image/png", "image/jpeg", "image/webp"):
            return data, mime
        made = _made_once(_VIEWABLE, data, lambda: _converted(img))
    if made is None:
        raise _LeftOut("converting it failed")
    limit = attach_limit_mb("image")
    if len(made) > limit * 1024 * 1024:
        raise _LeftOut(f"{len(made) / (1024 * 1024):.1f} MB once converted is over the {limit:g} MB a request carries")
    if not made:
        raise _LeftOut(_NO_IMAGE)
    return made, sniff_image(made) or ""


def _converted(img: Any) -> bytes:
    """*img* as PNG, or as JPEG for a photo whose PNG would be over the image limit."""
    # Any other mode is a copy beside the picture: of a very large one half the size, still more than a model looks at.
    copied = 0 if img.mode in _PNG_MODES else img.width * img.height * 8
    flat = _eight_bit(img, 2 if copied > _MAX_DECODER_BYTES else 1)
    png = _encoded(flat, "PNG")
    if len(png) <= DEFAULT_MAX_IMAGE_SIZE_MB * 1024 * 1024 or flat.has_transparency_data:
        return png
    return _encoded(flat.convert("RGB"), "JPEG", quality=90)


def _image_problem(path: Path) -> Optional[str]:
    data = path.read_bytes()
    try:
        _viewable(data)
    except _LeftOut as exc:
        hint = f" (it starts with {data[:12]!r}). Convert it to PNG first." if str(exc) == _NO_IMAGE else ""
        return f"{path.name}: {exc}{hint}"
    return None


@dataclass(frozen=True)
class MediaLimits:
    """What a provider takes of one item. Its route hands them to the encoder, which makes the item fit or says why not."""

    image_chars: Optional[int] = None  #: the longest base64 text of an image; None: the framework's own limit is enough
    image_side: Optional[int] = None  #: the longest side of an image in pixels
    #: Image types it takes beside PNG, JPEG and WebP. Such an image goes out unchecked: Pillow cannot read it.
    image_types: frozenset[str] = frozenset()
    audio_formats: frozenset[str] = frozenset({"wav", "mp3"})  #: short names; any other format is converted to MP3
    #: Whether audio that does not convert goes out as what it is: a router may know more formats than it names.
    other_audio: bool = True


#: Anthropic refuses the whole request over a larger image, whichever way it comes there. 5 MB of base64: its own API
#: takes 10, but a router may answer over Bedrock. 3000 pixels: the limit of every image once a request holds more than 20.
#: Held from the first one on, because an image that changes when others follow breaks the prompt cache.
CLAUDE_IMAGES = MediaLimits(image_chars=5 * 1024 * 1024, image_side=3000)


def _local_path(value: Any) -> Optional[Path]:
    """A history path as it will be opened, or None for a host or device path.

    Any tool can write a path into the history. On Windows, exists()/stat() on ``\\\\host\\share`` or ``\\\\?\\UNC\\...``
    connects to that host and signs in with the user's NTLM credentials, so it is refused on the text alone, before any
    file system call. The caller treats None like a missing file.
    """
    path = resolve_data_path(value)
    if remote_outside(str(path), Path.cwd(), ()) or opens_device(path):  # CON waits for the console
        logger.warning("Multimodal host/device path refused: %s", path)
        return None
    return path


# A tool's media as it returned it, by (path, sha256): read again from disk, a file that was rendered anew would show the
# newer image in the older turn, a deleted one would be missing there, and the prompt cache would break. Beside them what
# was made from such bytes for a provider, by (what it was made into, sha256 of the bytes).
# ponytail: per process and capped; after a restart a changed file is dropped from its turn. A snapshot on disk would
# keep it, at the price of a store that needs its own cleanup.
_FROZEN: "OrderedDict[Tuple[str, str], bytes]" = OrderedDict()
_FROZEN_MAX_BYTES = 256 * 1024 * 1024
_frozen_size = 0
_VIEWABLE = "viewable"  #: what an image was converted into for every provider
#: The clients build their requests in worker threads.
_FROZEN_LOCK = threading.Lock()


def content_sha256(value: Any, kind: str = "image") -> Optional[str]:
    """The sha256 of a local media file, or None when there is none to read.

    None as well above the size a request carries for *kind*: such a file is never encoded.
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
    with _FROZEN_LOCK:
        if key in _FROZEN or len(data) > _FROZEN_MAX_BYTES:
            return
        _FROZEN[key] = data
        _frozen_size += len(data)
        while _frozen_size > _FROZEN_MAX_BYTES:
            _frozen_size -= len(_FROZEN.popitem(last=False)[1])


def _thaw(key: Optional[Tuple[str, str]]) -> Optional[bytes]:
    """The bytes kept under *key*, or None; they are now the last to make room for others."""
    with _FROZEN_LOCK:
        data = _FROZEN.get(key) if key else None
        if data is not None:
            _FROZEN.move_to_end(key)
        return data


def _frozen_key(item: Any, path: Path) -> Optional[Tuple[str, str]]:
    sha = field_of(item, "sha256")
    return (str(path), sha) if sha else None


def _made_once(what: str, data: bytes, make: Callable[[], bytes]) -> Optional[bytes]:
    """What *make* makes of *data*: once per content, for every later request. b"" for what it cannot read, which is kept as well.

    None when the machine failed (no memory, no ffmpeg, a full disk): the next request tries again.
    """
    key = (what, hashlib.sha256(data).hexdigest())
    made = _thaw(key)
    if made is None:
        try:
            made = make()
        except Exception as exc:
            logger.warning("Media could not be converted (%s): %s: %s", what, type(exc).__name__, exc)
            cause = exc.__cause__ or exc
            # Pillow raises OSError for a broken picture as well, without an errno.
            if isinstance(cause, MemoryError) or (isinstance(cause, OSError) and cause.errno is not None):
                return None
            made = b""
        _freeze(key, made)
    return made


def frozen_media(item: Any) -> Optional[bytes]:
    """The bytes a request sends for *item* although its file is gone, or None."""
    path = field_of(item, "path")
    local = _local_path(path) if path else None
    key = _frozen_key(item, local) if local is not None else None
    return _FROZEN.get((_VIEWABLE, key[1]), _FROZEN.get(key)) if key else None


def _to_mp3(data: bytes, source_format: str) -> bytes:
    from pydub import AudioSegment

    out = io.BytesIO()
    AudioSegment.from_file(io.BytesIO(data), format=source_format).export(out, format="mp3", bitrate="128k")
    return out.getvalue()


def _audio_for(data: bytes, mime: str, limits: MediaLimits) -> Tuple[bytes, str]:
    """*data* in a format the provider takes, with its MIME type.

    What does not convert goes out as what it is, never under a wrong name -- or is left out where the provider refuses it.
    """
    mime = sniff_audio(data) or plain_mime(mime)
    short = audio_format(mime)
    if short in limits.audio_formats:
        return data, mime
    if mp3 := _made_once("mp3", data, lambda: _to_mp3(data, short)):
        return mp3, "audio/mpeg"
    if limits.other_audio:
        return data, mime
    why = "ffmpeg cannot read it" if shutil.which("ffmpeg") else "ffmpeg is missing"
    raise _LeftOut(f"it is {short}, which this provider does not take, and could not be converted ({why})")


def _base64_chars(data: bytes) -> int:
    return (len(data) + 2) // 3 * 4


def _image_for(data: bytes, limits: MediaLimits) -> Tuple[bytes, str, Optional[str]]:
    """*data* as an image the provider takes, its MIME type, and the line for the model if it was made smaller for that."""
    mime = sniff_heif(data)
    if mime in limits.image_types:
        return data, mime, None
    fitted, note = _fit_image(_viewable(data)[0], limits)
    return fitted, sniff_image(fitted) or "", note


def _fit_image(data: bytes, limits: MediaLimits) -> Tuple[bytes, Optional[str]]:
    """A PNG, JPEG or WebP within *limits*, and the line that tells the model when it was made smaller for that.

    The same image always gives the same bytes: it is in every request of the session, and others would break the prompt
    cache there.
    """
    with open_image(data) as img:
        size = img.size
    too_long = limits.image_chars is not None and _base64_chars(data) > limits.image_chars
    if not too_long and max(size) <= (limits.image_side or max(size)):
        return data, None
    smaller = _made_once(f"image {limits.image_chars} {limits.image_side}", data, lambda: _shrunk(data, limits))
    if not smaller:
        raise _LeftOut(_TOO_LARGE)
    with open_image(smaller) as img:
        was, now = ("x".join(map(str, pixels)) for pixels in (size, img.size))
    return smaller, f"[image reduced to what this provider takes: {was} pixels sent as {now} {sniff_image(smaller)}]"


def _shrunk(data: bytes, limits: MediaLimits) -> bytes:
    """*data* as JPEG (WebP where it is transparent), in as many pixels as fit into *limits*; b"" if none do."""
    from PIL import ExifTags, Image, ImageOps
    with open_image(data) as img:
        longest = max(img.size)
        side = min(longest, limits.image_side or longest)
        # Bytes a pixel beyond the picture itself: WebP decodes into several buffers, a progressive JPEG in full first.
        cost = 16 if img.format == "WEBP" else 8 if "progressive" in img.info else 0
        if img.width * img.height * cost > _MAX_DECODER_BYTES:
            return b""
        img.draft(None, _scaled(img.size, side))  # a JPEG only
        flat = _eight_bit(img, max(1, max(img.size) // side))
        transparent = img.has_transparency_data
        turned = _orientation(img)
    del img  # the picture in full: each copy from here on would stand beside it
    if flat.mode != (mode := "RGBA" if transparent else "RGB"):
        flat = flat.convert(mode)
    if turned != 1:  # as its EXIF tag says: the new file has no such tag
        flat.getexif()[ExifTags.Base.Orientation] = turned
        flat = ImageOps.exif_transpose(flat)
    side = min(side, max(flat.size))
    while side >= 1:
        scaled = flat if side == max(flat.size) else flat.resize(_scaled(flat.size, side), Image.Resampling.LANCZOS)
        encoded = _encoded(scaled, "WEBP" if transparent else "JPEG", quality=90)
        if limits.image_chars is None or _base64_chars(encoded) <= limits.image_chars:
            return encoded
        side = int(side * min(0.9, (limits.image_chars / _base64_chars(encoded)) ** 0.5))
    return b""


def _orientation(img: Any) -> int:
    """How *img* is turned, by its EXIF tags; 1 (upright) for damaged ones, over which Pillow raises."""
    from PIL import ExifTags
    try:
        return img.getexif().get(ExifTags.Base.Orientation, 1)
    except Exception:
        return 1


def _scaled(size: Tuple[int, int], side: int) -> Tuple[int, int]:
    """*size* with *side* as its longest side; a line of one pixel stays one pixel wide."""
    width, height = (max(1, round(pixels * side / max(size))) for pixels in size)
    return width, height


def fit_part(part: "ContentPart", limits: MediaLimits) -> Tuple[Optional["ContentPart"], Optional[str]]:
    """The media a message carries itself, as the provider takes it, and a line for the model if that made an image
    smaller. ``(None, reason)`` for what the provider would refuse.

    Every image goes through here, on every route: its type is the one of its bytes. A text comes back as it is.
    """
    try:
        if part.url and not part.url.lower().startswith(("http://", "https://")):
            raise _LeftOut("its address is none a provider can open")
        if part.data:
            part = replace(part, data="".join(part.data.split()))  # base64 in lines, as mail has it, is refused
        if part.data and part.kind == "audio":
            given = part.mime or "audio/wav"
            mime = sniff_audio(base64.b64decode(part.data[:64])) or given
            if audio_format(mime) == audio_format(given):
                mime = given  # one format has several names (audio/mp3, audio/mpeg), and a provider may know only one
            if audio_format(mime) in limits.audio_formats:
                return replace(part, mime=mime), None
            data, mime = _audio_for(base64.b64decode(part.data), mime, limits)
            return replace(part, data=base64.b64encode(data).decode("ascii"), mime=mime), None
        if part.data and part.kind == "image":
            data, mime, note = _image_for(base64.b64decode(part.data), limits)
            return replace(part, data=base64.b64encode(data).decode("ascii"), mime=mime), note
    except _LeftOut as exc:
        return None, str(exc)
    except ValueError:
        return None, "its data is no base64"
    return part, None


@dataclass
class EncodedMultimodalContent:
    """Base64-encoded multimodal content ready for LLM consumption."""
    type: str  # "image", "audio", "video"
    mime_type: str  # e.g., "image/png", "audio/wav"
    data: str  # Base64 encoded content; "" for a file named to the model, not shown
    description: Optional[str] = None
    note: Optional[str] = None  # a line for the model: what was done to the image to make it fit


@dataclass
class MultimodalError:
    """A tool's file that does not go into the request, and why."""
    type: str  # "image", "audio", "video"
    path: str
    error: str

    def as_text(self) -> str:
        """The line the model reads in the place of the file."""
        return f"{self.type} not shown, {self.error}: {self.path}"


def extract_inline_media(item: Any) -> Tuple[Optional[bytes], Optional[str], Optional[str]]:
    """The media a content part carries itself, as (bytes, MIME type, file name); no bytes for a path or an address.

    Raises:
        ValueError: the payload is no base64; "no media here" would hide a broken part.
    """
    from agent_system.llm.models import read_part

    part = read_part(item)
    return base64.b64decode(part.data) if part.data else None, part.mime, part.name


def _returned_bytes(item: Any, kind: str, path: Path) -> bytes:
    """What the tool returned: as frozen, else from its file while that is still the same one."""
    key = _frozen_key(item, path)
    data = _thaw(key)
    if data is not None:
        return data
    if not path.exists():
        raise _LeftOut("file not found")
    limit_mb = attach_limit_mb(kind)
    try:
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > limit_mb:
            raise _LeftOut(f"{size_mb:.1f} MB is over the {limit_mb:g} MB a request carries")
        data = path.read_bytes()
    except OSError as exc:
        raise _LeftOut(f"the file cannot be read ({type(exc).__name__})") from exc
    if key and hashlib.sha256(data).hexdigest() != key[1]:
        # Another file now: showing it would put it into the older turn.
        raise _LeftOut("the file has changed since the tool returned it")
    if key:
        # Also what is no image: the reason in the older turn stays the same when the file is gone.
        _freeze(key, data)
    return data


def encode_media(
    item: "MultimodalToolContent | Dict[str, Any]", limits: MediaLimits = MediaLimits(),
) -> "EncodedMultimodalContent | MultimodalError":
    """A file a tool returned as base64, within what the provider takes -- or why the model is not shown it.

    Whoever asks passes the reason on (``MultimodalError.as_text``): a model that reads "rendered" and gets no picture
    describes one it never saw.
    """
    kind = str(field_of(item, "type") or "image")
    source = str(field_of(item, "path") or "")
    mime = str(field_of(item, "mime_type") or "application/octet-stream")
    note = None
    try:
        path = _local_path(source) if source else None
        if path is None:
            return MultimodalError(kind, source, "file not found")
        data = _returned_bytes(item, kind, path)
        if kind == "image":
            data, mime, note = _image_for(data, limits)
        elif kind == "audio":
            data, mime = _audio_for(data, mime if mime.startswith("audio/") else audio_mime(path.suffix), limits)
        return EncodedMultimodalContent(type=kind, mime_type=mime, data=base64.b64encode(data).decode("ascii"),
                                        description=field_of(item, "description"), note=note)
    except _LeftOut as exc:
        reason = str(exc)
    except Exception as exc:  # one file must not cost the request
        logger.warning("Encoding a tool's %s failed", kind, exc_info=True)
        reason = f"encoding it failed ({type(exc).__name__})"
    logger.warning("Left out of the request: %s: %s", source, reason)
    return MultimodalError(kind, source, reason)
