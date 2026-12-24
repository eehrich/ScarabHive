"""The shared media table and the sniffers: a name leads to a type, and the bytes overrule the name."""
from __future__ import annotations

import io
import wave

import pytest
from PIL import Image

from agent_system.utils.media_types import (
    MEDIA_TYPES,
    audio_format,
    audio_mime,
    extension_of,
    plain_mime,
    sniff_audio,
    sniff_heif,
    sniff_image,
)


def test_every_type_of_the_table_leads_back_to_an_extension_of_that_type():
    for extension, (kind, mime) in MEDIA_TYPES.items():
        assert mime.startswith(f"{kind}/"), extension
        assert MEDIA_TYPES[extension_of(mime)] == (kind, mime)
    assert extension_of("image/jpeg") == ".jpg"
    assert extension_of("audio/webm;codecs=opus") == ".webm"
    assert extension_of("application/pdf") == ""


@pytest.mark.parametrize("name, plain", [
    ("audio/x-flac", "audio/flac"),         # Windows' registry
    ("audio/vnd.wave", "audio/wav"),        # newer Pythons
    ("audio/mp3", "audio/mpeg"),
    ("Audio/WebM;codecs=opus", "audio/webm"),  # a browser's recorder
    ("image/jpg", "image/jpeg"),
    ("application/x-unheard-of", "application/x-unheard-of"),
])
def test_other_names_of_a_type_are_read_as_the_one_of_the_table(name, plain):
    assert plain_mime(name) == plain


@pytest.mark.parametrize("short, mime", [
    ("mp3", "audio/mpeg"), ("wav", "audio/wav"), ("flac", "audio/flac"), ("m4a", "audio/mp4"),
    ("webm", "audio/webm"),  # .webm alone is a video; named as an audio format it is not
    ("pcm16", "audio/pcm16"),
])
def test_an_audio_formats_short_name_and_its_mime_type_lead_to_each_other(short, mime):
    assert audio_mime(short) == audio_mime(f".{short.upper()}") == mime
    assert audio_format(mime) == short


@pytest.mark.parametrize("fmt, mime", [
    ("PNG", "image/png"), ("JPEG", "image/jpeg"), ("WEBP", "image/webp"), ("GIF", "image/gif"), ("BMP", None)])
def test_an_image_is_known_by_its_bytes(fmt, mime):
    out = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(out, fmt)
    assert sniff_image(out.getvalue()) == mime
    assert sniff_image(b"") is None


@pytest.mark.parametrize("brands, mime", [
    (b"heic\0\0\0\0mif1heic", "image/heic"), (b"mif1\0\0\0\0mif1heix", "image/heic"), (b"mif1\0\0\0\0mif1", "image/heif"),
    (b"mif1\0\0\0\0mif1avif", None), (b"isom\0\0\0\0mp42", None)], ids=["heic", "heic behind", "heif", "avif", "mp4"])
def test_a_phones_picture_is_known_by_the_brands_of_its_container(brands, mime):
    box = (8 + len(brands)).to_bytes(4, "big") + b"ftyp" + brands
    assert sniff_heif(box + b"heic" * 9) == mime, "what follows the box is no brand"
    assert sniff_heif(brands) is None


def _wav() -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(b"\0\0" * 8)
    return out.getvalue()


@pytest.mark.parametrize("data, mime", [
    (_wav(), "audio/wav"),
    (b"fLaC\x00\x00\x00\x22", "audio/flac"),
    (b"OggS\x00\x02", "audio/ogg"),
    (b"FORM\x00\x00\x00\x2eAIFF", "audio/aiff"),
    (b"FORM\x00\x00\x00\x2eAIFC", "audio/aiff"),
    (b"FORM\x00\x00\x00\x2e8SVX", None),    # the same container, a format no provider knows
    (b"FORM\x00\x00\x00\x2eILBM", None),    # ... or a picture
    (b"\x00\x00\x00\x20ftypM4A ", "audio/mp4"),
    (b"\x1a\x45\xdf\xa3\x9f\x42", "audio/webm"),
    (b"ID3\x04\x00\x00", "audio/mpeg"),
    (b"\xff\xfb\x90\x00", "audio/mpeg"),
    (b"\xff\xf1\x50\x80", "audio/aac"),   # one bit from an MP3 frame: the layer
    (b"RIFF\x24\x00\x00\x00WEBPVP8 ", None),
    (b"\x00\x01garbage", None),
    (b"", None),
])
def test_audio_is_known_by_its_bytes(data, mime):
    assert sniff_audio(data) == mime
