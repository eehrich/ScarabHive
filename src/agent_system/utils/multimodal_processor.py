"""Files a user attaches (images, audio, text), validated and put into one message for the model.

Used by the CLI, the API and the chat alike: ``message_with_attachments`` checks them against the model first.
"""
from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import List, Optional, Union

from ..llm.models import ChatMessage, TextContent, ImageContent, AudioContent, TextFileContent
from .media_duration import AUDIO_BYTES_PER_SECOND, audio_duration_seconds
from .media_types import audio_mime, sniff_audio
from .multimodal_media import open_image, viewable_image
from .text_decoding import decode_text


logger = logging.getLogger(__name__)


class ImageProcessingError(Exception):
    """Raised when image processing fails."""
    pass


class AudioProcessingError(Exception):
    """Raised when audio processing fails."""
    pass


class TextFileProcessingError(Exception):
    """Raised when text file processing fails."""
    pass


# By extension, for detect_file_type; jfif and jpe are JPEG, as a browser saves it. An image is opened to be validated,
# audio and text are refused by these sets.
SUPPORTED_IMAGE_FORMATS = {'jpeg', 'jpg', 'jfif', 'jpe', 'png', 'gif', 'webp',
                           'bmp', 'tiff', 'tif'}
SUPPORTED_AUDIO_FORMATS = {'mp3', 'wav', 'ogg', 'flac', 'm4a', 'webm', 'aac'}
SUPPORTED_TEXT_EXTENSIONS = {
    '.txt', '.md', '.csv', '.json', '.xml', '.html', '.htm',
    '.py', '.js', '.ts', '.css', '.yaml', '.yml', '.log', '.ini',
    '.cfg', '.conf', '.sh', '.bat', '.ps1', '.sql', '.r', '.java',
    '.c', '.cpp', '.h', '.hpp', '.rs', '.go', '.rb', '.swift', '.kt'
}


def _existing_file(file_path: Path | str, error: type[Exception], kind: str) -> Path:
    """``file_path`` as a Path, once it names an existing regular file; else ``error``, about a *kind* of file.
    """
    if isinstance(file_path, str):
        file_path = Path(file_path)

    if not file_path.exists():
        raise error(f"{kind} file not found: {file_path}")

    if not file_path.is_file():
        raise error(f"Not a file: {file_path}")
    return file_path


#: PIL format names that are not the MIME subtype of the bytes: "MPO" is a camera JPEG with a second frame.
_PIL_FORMAT_SUBTYPES = {"mpo": "jpeg", "dib": "bmp", "jpeg2000": "jp2"}


def validate_image_file(file_path: Path | str) -> tuple[str, tuple[int, int]]:
    """(format, (width, height)) of an image, its format in lower case; ImageProcessingError when Pillow cannot open it."""
    file_path = _existing_file(file_path, ImageProcessingError, "Image")
    
    try:
        with open_image(file_path.read_bytes()) as img:
            img_format = img.format.lower() if img.format else "unknown"
            img_format = _PIL_FORMAT_SUBTYPES.get(img_format, img_format)
            dimensions = img.size
            return img_format, dimensions
    except Exception as e:
        raise ImageProcessingError(f"Cannot open image {file_path.name}: {e}") from e


def encode_image_to_data_url(
    file_path: Path | str,
    max_size_mb: Optional[float] = None,
    warn_size_mb: float = 10.0
) -> tuple[str, dict]:
    """(data URL, metadata) of an image, as a type every vision API takes.

    The metadata has format and dimensions of the file, and ``size_mb`` of what is sent. Raises ImageProcessingError, also
    above ``max_size_mb`` (None: no limit); above ``warn_size_mb`` it only logs.
    """
    if isinstance(file_path, str):
        file_path = Path(file_path)
    
    img_format, dimensions = validate_image_file(file_path)
    
    try:
        with open(file_path, "rb") as f:
            img_data = f.read()
    except Exception as e:
        raise ImageProcessingError(f"Failed to read image file {file_path.name}: {e}") from e
    
    # A BMP, TIFF or GIF sent as it is fails this request with 400, and every later one of the session.
    viewable = viewable_image(img_data)
    if viewable is None:
        raise ImageProcessingError(f"Image {file_path.name} cannot be sent to a model")
    img_data, mime_type = viewable

    size_mb = len(img_data) / (1024 * 1024)
    
    if max_size_mb and size_mb > max_size_mb:
        raise ImageProcessingError(
            f"Image {file_path.name} size {size_mb:.1f} MB exceeds maximum {max_size_mb} MB"
        )
    
    if size_mb > warn_size_mb:
        logger.warning(
            f"Image {file_path} is {size_mb:.1f} MB, may exceed model limits"
        )
    
    try:
        b64_data = base64.b64encode(img_data).decode("utf-8")
        data_url = f"data:{mime_type};base64,{b64_data}"
    except Exception as e:
        raise ImageProcessingError(f"Failed to encode image {file_path.name}: {e}") from e
    
    metadata = {
        "format": img_format,
        "dimensions": dimensions,
        "size_mb": size_mb,
        "path": str(file_path)
    }
    
    return data_url, metadata


def validate_audio_file(file_path: Path | str) -> tuple[str, int]:
    """(extension without the dot, size in bytes); AudioProcessingError for a missing file or an unsupported extension."""
    file_path = _existing_file(file_path, AudioProcessingError, "Audio")
    
    ext = file_path.suffix.lower().lstrip('.')
    if ext not in SUPPORTED_AUDIO_FORMATS:
        raise AudioProcessingError(
            f"Unsupported audio format: {ext}. Supported: {', '.join(SUPPORTED_AUDIO_FORMATS)}"
        )
    
    size_bytes = file_path.stat().st_size
    return ext, size_bytes


def encode_audio_to_data_url(
    file_path: Path | str,
    max_size_mb: Optional[float] = None,
    warn_size_mb: float = 10.0
) -> tuple[str, dict]:
    """(data URL, metadata) of a recording, its ``duration_seconds`` among the metadata (for the token estimate).

    Raises AudioProcessingError, also above ``max_size_mb`` (None: no limit); above ``warn_size_mb`` it only logs.
    """
    if isinstance(file_path, str):
        file_path = Path(file_path)
    
    audio_format, size_bytes = validate_audio_file(file_path)
    size_mb = size_bytes / (1024 * 1024)
    
    if max_size_mb and size_mb > max_size_mb:
        raise AudioProcessingError(
            f"Audio {file_path.name} size {size_mb:.1f} MB exceeds maximum {max_size_mb} MB"
        )
    
    if size_mb > warn_size_mb:
        logger.warning(
            f"Audio {file_path} is {size_mb:.1f} MB, may exceed model limits"
        )
    
    # What the token estimate of this file counts, by its size where the duration cannot be read.
    duration_seconds = audio_duration_seconds(file_path)
    if duration_seconds is None:
        duration_seconds = size_bytes / AUDIO_BYTES_PER_SECOND
    
    try:
        with open(file_path, "rb") as f:
            audio_data = f.read()
        b64_data = base64.b64encode(audio_data).decode("utf-8")
        
        # The bytes decide: a recording under another format's name would be refused, or misread.
        mime_type = sniff_audio(audio_data) or audio_mime(audio_format)
        data_url = f"data:{mime_type};base64,{b64_data}"
        
    except Exception as e:
        raise AudioProcessingError(f"Failed to encode audio {file_path.name}: {e}") from e
    
    metadata = {
        "format": audio_format,
        "size_mb": size_mb,
        "path": str(file_path),
        "mime_type": mime_type,
        "duration_seconds": duration_seconds,
    }
    
    return data_url, metadata


def validate_text_file(file_path: Path | str) -> tuple[str, int]:
    """(extension, size in bytes); TextFileProcessingError for a missing file or an unsupported extension."""
    file_path = _existing_file(file_path, TextFileProcessingError, "Text")
    
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_TEXT_EXTENSIONS:
        raise TextFileProcessingError(
            f"Unsupported text format: {ext}. Supported: {', '.join(sorted(SUPPORTED_TEXT_EXTENSIONS))}"
        )
    
    size_bytes = file_path.stat().st_size
    return ext, size_bytes


def read_text_file(
    file_path: Path | str,
    max_size_mb: Optional[float] = 5.0,
) -> tuple[str, dict]:
    """(content, metadata) of a text file, the ``encoding`` it was read in and its ``lines`` among the metadata.

    Raises TextFileProcessingError, also above ``max_size_mb``.
    """
    if isinstance(file_path, str):
        file_path = Path(file_path)
    
    ext, size_bytes = validate_text_file(file_path)
    size_mb = size_bytes / (1024 * 1024)
    
    if max_size_mb and size_mb > max_size_mb:
        raise TextFileProcessingError(
            f"Text file {file_path.name} size {size_mb:.1f} MB exceeds maximum {max_size_mb} MB"
        )
    
    try:
        content, encoding = decode_text(file_path.read_bytes())
        if encoding != "utf-8-sig":
            logger.info("File %s read as %s", file_path, encoding)
    except Exception as e:
        raise TextFileProcessingError(f"Failed to read text file {file_path.name}: {e}") from e
    
    lines = content.count('\n') + 1
    
    metadata = {
        "extension": ext,
        "size_mb": size_mb,
        "path": str(file_path),
        "lines": lines,
        "encoding": encoding
    }
    
    return content, metadata


def create_multimodal_message_extended(
    text: str,
    image_paths: Optional[List[Path | str]] = None,
    audio_paths: Optional[List[Path | str]] = None,
    text_file_paths: Optional[List[Path | str]] = None,
    max_image_size_mb: Optional[float] = None,
    max_audio_size_mb: Optional[float] = None,
    max_text_size_mb: Optional[float] = 5.0
) -> ChatMessage:
    """A user message: *text*, then the text files, images and recordings, each as a part of its own.

    Raises the processing error of the first file that cannot be read or is over its limit (in MB; None: no limit).
    """
    content_list: List[Union[TextContent, ImageContent, AudioContent, TextFileContent]] = []
    
    content_list.append(TextContent(text=text))
    
    if text_file_paths:
        for txt_path in text_file_paths:
            try:
                content, metadata = read_text_file(txt_path, max_size_mb=max_text_size_mb)
                filename = Path(txt_path).name
                content_list.append(TextFileContent(
                    type="text_file",
                    content=content,
                    name=filename
                ))
                logger.debug(
                    f"Attached text file: {metadata['path']} "
                    f"({metadata['extension']}, {metadata['lines']} lines, {metadata['size_mb']:.2f} MB)"
                )
            except TextFileProcessingError:
                raise
            except Exception as e:
                raise TextFileProcessingError(f"Unexpected error processing {Path(txt_path).name}: {e}") from e
    
    if image_paths:
        for img_path in image_paths:
            try:
                data_url, metadata = encode_image_to_data_url(
                    img_path,
                    max_size_mb=max_image_size_mb
                )
                content_list.append(ImageContent(
                    type="image_url",
                    image_url={"url": data_url},
                    name=Path(img_path).name
                ))
                logger.debug(
                    f"Attached image: {metadata['path']} "
                    f"({metadata['format']}, {metadata['dimensions'][0]}x{metadata['dimensions'][1]}, "
                    f"{metadata['size_mb']:.1f} MB)"
                )
            except ImageProcessingError:
                raise
            except Exception as e:
                raise ImageProcessingError(f"Unexpected error processing {Path(img_path).name}: {e}") from e
    
    if audio_paths:
        for audio_path in audio_paths:
            try:
                data_url, metadata = encode_audio_to_data_url(
                    audio_path,
                    max_size_mb=max_audio_size_mb
                )
                content_list.append(AudioContent(
                    type="audio",
                    audio_url=data_url,
                    media_type=metadata["mime_type"],
                    name=Path(audio_path).name,
                    duration_seconds=metadata.get("duration_seconds"),
                ))
                logger.debug(
                    f"Attached audio: {metadata['path']} "
                    f"({metadata['format']}, {metadata['size_mb']:.1f} MB, "
                    f"{metadata.get('duration_seconds', 0):.1f}s)"
                )
            except AudioProcessingError:
                raise
            except Exception as e:
                raise AudioProcessingError(f"Unexpected error processing {Path(audio_path).name}: {e}") from e
    
    return ChatMessage(role="user", content=content_list)  # type: ignore[arg-type]


class AttachmentRejected(ValueError):
    """The model cannot take the attachments, or a file could not be read; the message says which.

    Each entry point turns it into its own answer (HTTP 400, exit 1, "Not sent").
    """


def message_with_attachments(text: str, kinds: dict, llm_override: object,
                             agent: object) -> Union[str, ChatMessage]:
    """*text* plus the sorted attachments as one message, *text* alone without any.

    *kinds* maps "image", "audio" and "text" to paths (``sort_attachments``); a missing key is empty. Checked against the
    model they will reach: the request's override before the agent's default. Raises AttachmentRejected.
    """
    from ..llm.capabilities import capability_model_name, ensure_model_supports

    images, audio, texts = (list(kinds.get(kind) or []) for kind in ("image", "audio", "text"))
    if not (images or audio or texts):
        return text
    problem = ensure_model_supports(capability_model_name(llm_override, agent),
                                    images=len(images), audio=len(audio))
    if problem:
        raise AttachmentRejected(problem)
    try:
        message = create_multimodal_message_extended(
            text=text, image_paths=images or None, audio_paths=audio or None,
            text_file_paths=texts or None)
    except (ImageProcessingError, AudioProcessingError, TextFileProcessingError) as e:
        raise AttachmentRejected(str(e)) from e
    logger.info("Attachments: %d image(s), %d audio(s), %d text file(s)",
                len(images), len(audio), len(texts))
    return message


def upload_extensions() -> dict[str, list[str]]:
    """The extensions detect_file_type knows, with their dot, by the type it answers."""
    return {
        'image': sorted(f'.{ext}' for ext in SUPPORTED_IMAGE_FORMATS),
        'audio': sorted(f'.{ext}' for ext in SUPPORTED_AUDIO_FORMATS),
        'text': sorted(SUPPORTED_TEXT_EXTENSIONS),
    }


def detect_file_type(file_path: Path | str) -> str:
    """'image', 'audio', 'text' or 'unknown', by the extension alone."""
    if isinstance(file_path, str):
        file_path = Path(file_path)
    
    ext = file_path.suffix.lower().lstrip('.')
    
    if ext in SUPPORTED_IMAGE_FORMATS:
        return 'image'
    elif ext in SUPPORTED_AUDIO_FORMATS:
        return 'audio'
    elif file_path.suffix.lower() in SUPPORTED_TEXT_EXTENSIONS:
        return 'text'
    else:
        return 'unknown'
