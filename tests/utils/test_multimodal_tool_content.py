"""Tests for multimodal tool content utilities."""

import array
import base64
import hashlib
import io
import json
import logging
import os
import sys
import threading
import zlib
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import ExifTags, Image

from agent_system.llm.models import ContentPart
from agent_system.utils import multimodal_tool_content
from agent_system.utils.multimodal_media import (
    EncodedMultimodalContent,
    MediaLimits,
    attach_problem,
    content_sha256,
    encode_media,
    fit_part,
)
from agent_system.utils.multimodal_tool_content import (
    create_anthropic_multimodal_injection,
    create_injection_message_content,
    create_multimodal_injection,
)


def _encoded(item):
    """What the model is shown of a tool's file, None for a file that is left out."""
    encoded = encode_media(item)
    return encoded if isinstance(encoded, EncodedMultimodalContent) else None


def _image_bytes(fmt: str, colour=(200, 30, 30)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (4, 4), colour).save(out, fmt)
    return out.getvalue()


class TestAnEarlierTurnKeepsTheImageItsToolReturned:
    """Every request encodes the history's media again from disk. A tool that
    rendered again to the same path showed the newer image in the older turn
    too, a deleted file turned the turn into "not found", and the prompt cache
    broke there each time."""

    @pytest.fixture(autouse=True)
    def frozen(self, monkeypatch):
        from collections import OrderedDict
        from agent_system.utils import multimodal_media
        monkeypatch.setattr(multimodal_media, "_FROZEN", OrderedDict())
        monkeypatch.setattr(multimodal_media, "_frozen_size", 0)

    def _tool_message(self, image):
        from agent_system.llm.models import ChatMessage
        from agent_system.servers.agent.components.tool_call_contract import pop_multimodal_content
        items = pop_multimodal_content(
            {"_multimodal_content": [{"type": "image", "path": str(image), "mime_type": "image/png"}]}, "render")
        assert items and items[0].sha256, "the tool result recorded no content hash"
        return ChatMessage(role="tool", tool_call_id="c1", name="render", content="ok",
                           multimodal_content=items)

    def _images(self, msg):
        injection = create_multimodal_injection(msg, supports_vision=True)
        return json.dumps(injection["content"])

    def test_a_rerender_to_the_same_path_does_not_reach_the_older_turn(self, tmp_path):
        image = tmp_path / "cover.png"
        image.write_bytes(_image_bytes("PNG"))
        msg = self._tool_message(image)
        first = self._images(msg)
        image.write_bytes(_image_bytes("PNG", "navy"))
        assert self._images(msg) == first

    def test_a_deleted_file_still_shows_in_its_turn(self, tmp_path):
        image = tmp_path / "cover.png"
        image.write_bytes(_image_bytes("PNG"))
        msg = self._tool_message(image)
        first = self._images(msg)
        image.unlink()
        assert self._images(msg) == first

    def test_a_file_changed_before_its_first_request_is_not_shown(self, tmp_path):
        """Not frozen yet (a restart in between): the new picture would still be the wrong one."""
        image = tmp_path / "cover.png"
        image.write_bytes(_image_bytes("PNG"))
        msg = self._tool_message(image)
        image.write_bytes(_image_bytes("PNG", "navy"))
        content = create_multimodal_injection(msg, supports_vision=True)["content"]
        assert [block["type"] for block in content] == ["text"] and "changed" in content[0]["text"]

    def test_a_frozen_file_still_counts_in_the_context(self, tmp_path):
        """Counted as 0 it was never compacted although every request carries it."""
        from agent_system.llm.token_utils import TOKENS_PER_IMAGE, estimate_media_tokens
        image = tmp_path / "cover.png"
        image.write_bytes(_image_bytes("PNG"))
        msg = self._tool_message(image)
        self._images(msg)
        image.unlink()
        item = msg.multimodal_content[0]
        assert estimate_media_tokens(item.model_dump()) == TOKENS_PER_IMAGE
        assert estimate_media_tokens(item) == TOKENS_PER_IMAGE

    @pytest.mark.parametrize("supports_audio", [False, True], ids=["takes nothing", "only hears"])
    def test_what_a_model_does_not_take_is_named_alike_with_and_without_its_file(self, tmp_path, supports_audio):
        """A note that follows the disk changes an old turn, and the prompt cache breaks there."""
        image, talk = tmp_path / "cover.png", tmp_path / "talk.wav"
        image.write_bytes(_image_bytes("PNG"))
        talk.write_bytes(_WAV)
        msg = _tool_message(*({"type": kind, "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                              for kind, path in (("image", image), ("audio", talk))))

        first = create_multimodal_injection(msg, supports_vision=False, supports_audio=supports_audio)
        image.unlink()

        assert str(image) in _text_of(first)
        assert create_multimodal_injection(msg, supports_vision=False, supports_audio=supports_audio) == first

    def test_a_file_too_large_to_send_is_not_hashed(self, tmp_path, monkeypatch):
        from agent_system.utils import multimodal_media
        monkeypatch.setattr(multimodal_media, "DEFAULT_MAX_IMAGE_SIZE_MB", 0.00001)
        image = tmp_path / "big.png"
        image.write_bytes(b"\x89PNG" + b"x" * 100)
        assert multimodal_media.content_sha256(image, "image") is None
        image.write_bytes(b"\x89PNG")
        assert multimodal_media.content_sha256(image, "image")


# An IFF ILBM picture, as found under a .png name in a project.
_IFF_ILBM = b"FORM\x00\x00JFILBMBMHD" + b"\x00" * 64


class TestOnlyImagesAVisionApiTakesAreSent:
    """A provider refused an IFF file named .png with 400 ("unsupported image
    format"). The history's attachments are encoded again for every request,
    so from then on every call of the session failed the same way."""

    def test_an_image_no_api_takes_is_left_out(self, tmp_path: Path):
        path = tmp_path / "banner.png"
        path.write_bytes(_IFF_ILBM)
        assert _encoded(
            {"type": "image", "path": str(path), "mime_type": "image/png"}) is None

    def test_the_type_comes_from_the_bytes_not_the_name(self, tmp_path: Path):
        path = tmp_path / "photo.png"
        path.write_bytes(_image_bytes("JPEG"))
        result = _encoded(
            {"type": "image", "path": str(path), "mime_type": "image/png"})
        assert result is not None and result.mime_type == "image/jpeg"

    @pytest.mark.parametrize("fmt", ["BMP", "GIF"])
    def test_a_format_pillow_reads_is_sent_as_png(self, tmp_path: Path, fmt):
        path = tmp_path / f"pic.{fmt.lower()}"
        path.write_bytes(_image_bytes(fmt))
        result = _encoded(
            {"type": "image", "path": str(path), "mime_type": f"image/{fmt.lower()}"})
        assert result is not None and result.mime_type == "image/png"
        assert base64.b64decode(result.data).startswith(b"\x89PNG\r\n\x1a\n")

    def test_attach_problem_names_a_file_no_api_takes(self, tmp_path: Path):
        bad = tmp_path / "banner.png"
        bad.write_bytes(_IFF_ILBM)
        good = tmp_path / "ok.png"
        good.write_bytes(_image_bytes("PNG"))
        problem = attach_problem(bad, "image")
        assert problem is not None and "banner.png" in problem and "FORM" in problem
        assert attach_problem(good, "image") is None


class TestAConversionStaysSendable:
    """Review of the conversion: a 2 MB JPEG2000 photo became a 23 MB PNG, over
    the limit the encoder holds every other image to, converted again on every
    request; 16-bit pictures were clipped to white."""

    @staticmethod
    def _noise(mode: str) -> "object":
        import os as _os
        from PIL import Image
        size = (64, 64)
        return Image.frombytes(mode, size, _os.urandom(size[0] * size[1] * len(mode)))

    def test_a_photo_too_large_as_png_goes_as_jpeg(self, tmp_path, monkeypatch):
        from agent_system.utils import multimodal_media
        monkeypatch.setattr(multimodal_media, "DEFAULT_MAX_IMAGE_SIZE_MB", 0.01)
        path = tmp_path / "photo.bmp"
        self._noise("RGB").save(path, "BMP")
        data, mime = multimodal_media.viewable_image(path.read_bytes())
        assert mime == "image/jpeg" and data.startswith(b"\xff\xd8\xff")

    def test_a_conversion_over_the_limit_is_not_sent(self, tmp_path, monkeypatch):
        from agent_system.utils import multimodal_media
        from agent_system.utils.multimodal_media import viewable_image
        # Lossy inside, lossless out: the PNG is larger than the file.
        path = tmp_path / "photo.tif"
        self._noise("RGB").save(path, "TIFF", compression="jpeg", quality=30)
        raw_mb = path.stat().st_size / (1024 * 1024)
        converted_mb = len(viewable_image(path.read_bytes())[0]) / (1024 * 1024)
        assert converted_mb > raw_mb, "fixture: the conversion does not grow the file"
        item = {"type": "image", "path": str(path), "mime_type": "image/tiff"}
        assert _encoded(item) is not None, "fixture: the file is not sendable at all"
        monkeypatch.setattr(multimodal_media, "attach_limit_mb", lambda kind: (raw_mb + converted_mb) / 2)
        assert "once converted" in encode_media(item).error

    def test_attach_problem_measures_the_converted_size(self, tmp_path, monkeypatch):
        from agent_system.utils import multimodal_media
        # Lossy inside, lossless out: the PNG is larger than the file.
        path = tmp_path / "photo.tif"
        self._noise("RGB").save(path, "TIFF", compression="jpeg", quality=30)
        raw_mb = path.stat().st_size / (1024 * 1024)
        converted_mb = len(multimodal_media.viewable_image(path.read_bytes())[0]) / (1024 * 1024)
        assert converted_mb > raw_mb, "fixture: the conversion does not grow the file"
        monkeypatch.setattr(multimodal_media, "attach_limit_mb", lambda kind: (raw_mb + converted_mb) / 2)
        problem = multimodal_media.attach_problem(path, "image")
        assert problem is not None and "converted" in problem

    def test_the_freeze_keeps_the_converted_bytes(self, tmp_path, monkeypatch):
        from collections import OrderedDict
        from agent_system.utils import multimodal_media
        monkeypatch.setattr(multimodal_media, "_FROZEN", OrderedDict())
        monkeypatch.setattr(multimodal_media, "_frozen_size", 0)
        path = tmp_path / "shot.bmp"
        self._noise("RGB").save(path, "BMP")
        item = {"type": "image", "path": str(path), "mime_type": "image/bmp",
                "sha256": multimodal_media.content_sha256(str(path), "image")}
        assert _encoded(item) is not None
        frozen = multimodal_media.frozen_media(item)
        assert frozen is not None and frozen.startswith(b"\x89PNG\r\n\x1a\n")

    def test_sixteen_bit_is_scaled_not_clipped(self, tmp_path):
        import io
        from PIL import Image
        from agent_system.utils.multimodal_media import viewable_image
        img = Image.new("I;16", (2, 1))
        img.putpixel((0, 0), 1000)
        img.putpixel((1, 0), 3000)
        path = tmp_path / "scan.tif"
        img.save(path, "TIFF")
        data, mime = viewable_image(path.read_bytes())
        with Image.open(io.BytesIO(data)) as out:
            assert (out.getpixel((0, 0)), out.getpixel((1, 0))) == (0, 255), out.mode


class TestEncodeMedia:

    def test_encode_image_file(self, tmp_path: Path):
        """Test encoding an image file to base64."""
        # Create a test image file
        image_path = tmp_path / "test_image.png"
        image_data = _image_bytes("PNG")
        image_path.write_bytes(image_data)
        
        item = {
            "type": "image",
            "path": str(image_path),
            "mime_type": "image/png",
            "description": "Test image"
        }
        
        result = _encoded(item)
        
        assert result is not None
        assert result.type == "image"
        assert result.mime_type == "image/png"
        assert result.description == "Test image"
        # Verify base64 encoding
        decoded = base64.b64decode(result.data)
        assert decoded == image_data
    
    def test_encode_audio_file(self, tmp_path: Path):
        """Test encoding an audio file to base64."""
        audio_path = tmp_path / "test_audio.wav"
        audio_data = b"RIFF" + b"\x00" * 100  # Fake WAV header
        audio_path.write_bytes(audio_data)
        
        item = {
            "type": "audio",
            "path": str(audio_path),
            "mime_type": "audio/wav",
            "description": "Test audio"
        }
        
        result = _encoded(item)
        
        assert result is not None
        assert result.type == "audio"
        assert result.mime_type == "audio/wav"
    
    def test_encode_file_not_found(self):
        """Test encoding returns None for non-existent file."""
        item = {
            "type": "image",
            "path": "/nonexistent/path/image.png",
            "mime_type": "image/png"
        }
        
        result = _encoded(item)
        
        assert result is None
    
    def test_encode_file_too_large(self, tmp_path: Path, monkeypatch):
        """Test encoding returns None for file exceeding size limit."""
        large_file = tmp_path / "large.png"
        # Create a 5MB file
        large_file.write_bytes(b"\x00" * (5 * 1024 * 1024))
        
        item = {
            "type": "image",
            "path": str(large_file),
            "mime_type": "image/png"
        }
        
        monkeypatch.setattr("agent_system.utils.multimodal_media.DEFAULT_MAX_IMAGE_SIZE_MB", 1.0)
        result = _encoded(item)
        
        assert result is None
    
    def test_encode_with_pydantic_model(self, tmp_path: Path):
        """Test encoding works with Pydantic model input."""
        from agent_system.llm.models import MultimodalToolContent
        
        image_path = tmp_path / "test.png"
        image_path.write_bytes(_image_bytes("PNG"))
        
        item = MultimodalToolContent(
            type="image",
            path=str(image_path),
            mime_type="image/png",
            description="Pydantic model test"
        )
        
        result = _encoded(item)
        
        assert result is not None
        assert result.description == "Pydantic model test"


HOST_PATHS = [r"\\evil.example\share\x.png", r"\\?\UNC\evil.example\share\x.png",
              r"\??\UNC\evil.example\share\x.png", "//evil.example/share/x.png"]


@pytest.fixture
def touched(monkeypatch):
    """Every path the file system is asked about -- exists(), stat(), open, read."""
    seen: list = []

    def spy(owner, name):
        real = getattr(owner, name)

        def wrapper(target, *args, **kwargs):
            seen.append(str(target))
            if name in ("open", "read_bytes"):
                seen.append(f"read {target}")
            return real(target, *args, **kwargs)
        monkeypatch.setattr(owner, name, wrapper)

    for name in ("exists", "stat", "open", "read_bytes"):
        spy(Path, name)
    spy(os, "stat")
    return seen


class TestHostPathsAreNeverTouched:
    """exists()/stat() on a share makes Windows sign in to the host (NTLM leak),
    and this runs on every LLM request for every path in the history."""

    @pytest.mark.parametrize("hostile", HOST_PATHS)
    def test_encode_skips_a_host_path_without_stat(self, touched, hostile):
        item = {"type": "image", "path": hostile, "mime_type": "image/png"}
        assert _encoded(item) is None
        assert not [p for p in touched if "evil" in p]

    @pytest.mark.parametrize("hostile", HOST_PATHS)
    def test_injection_skips_a_host_path_and_keeps_the_local_file(self, tmp_path, touched, caplog, hostile):
        image = tmp_path / "ok.png"
        image.write_bytes(_image_bytes("PNG"))
        msg = SimpleNamespace(name="shot", tool_call_id="c1", multimodal_content=[
            {"type": "image", "path": hostile, "mime_type": "image/png"},
            {"type": "image", "path": str(image), "mime_type": "image/png"},
        ])

        with caplog.at_level(logging.WARNING):
            result = create_multimodal_injection(msg, supports_vision=True)

        assert not [p for p in touched if "evil" in p]
        assert str(image) in touched, "spy saw nothing -- the test would be vacuous"
        refused = [r for r in caplog.records if "evil" in r.getMessage()]
        assert len(refused) == 1 and refused[0].levelno == logging.WARNING
        assert "not found" in json.dumps(result)  # reported like a missing file
        images = [c for c in result["content"] if c.get("type") == "image_url"]
        assert len(images) == 1
        assert base64.b64encode(image.read_bytes()).decode() in images[0]["image_url"]["url"]

    def test_a_local_file_still_encodes_under_the_spy(self, tmp_path, touched):
        image = tmp_path / "ok.png"
        image.write_bytes(_image_bytes("PNG"))
        result = _encoded({"type": "image", "path": str(image), "mime_type": "image/png"})
        assert result is not None
        assert base64.b64decode(result.data) == image.read_bytes()
        assert str(image) in touched


class TestCreateInjectionMessageContent:
    """Tests for create_injection_message_content function."""
    
    def test_create_single_image_injection(self):
        """Test creating injection content with single image."""
        encoded = EncodedMultimodalContent(
            type="image",
            mime_type="image/png",
            data="base64encodeddata",
            description="A test image"
        )
        
        content = create_injection_message_content(
            tool_name="comfyui_workflow",
            tool_call_id="call_123",
            encoded_items=[encoded]
        )
        
        assert len(content) == 2
        # First item is text prefix
        assert content[0]["type"] == "text"
        assert "📎 [TOOL OUTPUT: comfyui_workflow, call_id=call_123]" in content[0]["text"]
        assert "A test image" in content[0]["text"]
        # Second item is image
        assert content[1]["type"] == "image_url"
        assert "data:image/png;base64,base64encodeddata" in content[1]["image_url"]["url"]
    
    def test_create_multiple_images_injection(self):
        """Test creating injection content with multiple images."""
        encoded_items = [
            EncodedMultimodalContent(type="image", mime_type="image/png", data="img1data"),
            EncodedMultimodalContent(type="image", mime_type="image/jpeg", data="img2data"),
        ]
        
        content = create_injection_message_content(
            tool_name="test_tool",
            tool_call_id=None,
            encoded_items=encoded_items
        )
        
        # Text + 2 images
        assert len(content) == 3
        assert content[0]["type"] == "text"
        assert content[1]["type"] == "image_url"
        assert content[2]["type"] == "image_url"
    
    def test_create_audio_injection(self):
        """Test creating injection content with audio."""
        encoded = EncodedMultimodalContent(
            type="audio",
            mime_type="audio/wav",
            data="audiodata"
        )
        
        # Test with supports_audio=True (audio-capable model)
        content = create_injection_message_content(
            tool_name="tts_tool",
            tool_call_id="call_456",
            encoded_items=[encoded],
            supports_audio=True
        )
        
        assert len(content) == 2
        assert content[0]["type"] == "text"
        assert content[1]["type"] == "input_audio"
        assert content[1]["input_audio"]["data"] == "audiodata"
        assert content[1]["input_audio"]["format"] == "wav"
    
    def test_create_audio_injection_without_audio_support(self):
        """Test audio is added as text note when model doesn't support audio."""
        encoded = EncodedMultimodalContent(
            type="audio",
            mime_type="audio/wav",
            data="audiodata",
            description="Test audio"
        )
        
        # Test with supports_audio=False (default - non-audio model)
        content = create_injection_message_content(
            tool_name="tts_tool",
            tool_call_id="call_456",
            encoded_items=[encoded],
            supports_audio=False
        )
        
        assert len(content) == 2
        assert content[0]["type"] == "text"
        assert content[1]["type"] == "text"
        assert "audio input not supported" in content[1]["text"].lower()
    
    def test_create_video_injection_as_text_note(self):
        """Test video is added as text note (not supported by most providers)."""
        encoded = EncodedMultimodalContent(
            type="video",
            mime_type="video/mp4",
            data="videodata",
            description="A video file"
        )
        
        content = create_injection_message_content(
            tool_name="video_tool",
            tool_call_id=None,
            encoded_items=[encoded]
        )
        
        assert len(content) == 2
        assert content[0]["type"] == "text"
        # Video becomes text note
        assert content[1]["type"] == "text"
        assert "[Video file:" in content[1]["text"]


def test_an_item_with_a_non_string_key_is_dropped_not_raised(tmp_path):
    """``MultimodalToolContent(**item)`` raises TypeError, not ValidationError,
    on such a key. Raised, it cost tool_preload the pair of a call that had run."""
    from agent_system.servers.agent.components.tool_call_contract import pop_multimodal_content
    image = tmp_path / "ok.png"
    image.write_bytes(b"\x89PNG")
    result = {"status": "ok", "_multimodal_content": [
        {1: "x", "type": "image", "path": "/x/bad.png", "mime_type": "image/png"},
        {"type": "image", "path": str(image), "mime_type": "image/png"}]}

    items = pop_multimodal_content(result, "render")

    assert [item.path for item in items] == [str(image)]
    assert result == {"status": "ok"}


def _tool_message(*items, name="render"):
    return SimpleNamespace(name=name, tool_call_id="c1", multimodal_content=list(items))


def _text_of(injection) -> str:
    content = injection["content"]
    return content if isinstance(content, str) else "\n".join(b["text"] for b in content if b["type"] == "text")


def _types_of(injection) -> list:
    return [block["type"] for block in injection["content"]]


@pytest.fixture
def no_frozen_media(monkeypatch):
    from collections import OrderedDict
    from agent_system.utils import multimodal_media
    monkeypatch.setattr(multimodal_media, "_FROZEN", OrderedDict())
    monkeypatch.setattr(multimodal_media, "_frozen_size", 0)
    return multimodal_media


@pytest.fixture
def conversions(monkeypatch, no_frozen_media):
    """pydub as it is with ffmpeg installed: every conversion gives an MP3 and is written down by its source format."""
    runs: list = []

    class AudioSegment:
        @classmethod
        def from_file(cls, file, format=None):
            runs.append(format)
            return cls()

        def export(self, out, format, bitrate=None):
            out.write(b"ID3 converted")

    monkeypatch.setitem(sys.modules, "pydub", SimpleNamespace(AudioSegment=AudioSegment))
    return runs


@pytest.fixture
def no_ffmpeg(monkeypatch, no_frozen_media):
    class AudioSegment:
        @classmethod
        def from_file(cls, file, format=None):
            raise FileNotFoundError(2, "No such file", "ffmpeg")

    monkeypatch.setitem(sys.modules, "pydub", SimpleNamespace(AudioSegment=AudioSegment))


class TestTheModelReadsWhatItIsNotShown:
    """A file was left out of the request with a line in the log only: the model read "rendered", got no picture and
    described one it never saw."""

    @staticmethod
    def _too_large(path, monkeypatch):
        monkeypatch.setattr("agent_system.utils.multimodal_media.DEFAULT_MAX_IMAGE_SIZE_MB", 0.01)
        path.write_bytes(_image_bytes("PNG") + b"\0" * 20_000)
        return {}

    @staticmethod
    def _changed(path, monkeypatch):
        path.write_bytes(_image_bytes("PNG"))
        return {"sha256": "0" * 64}

    @staticmethod
    def _no_image(path, monkeypatch):
        path.write_bytes(_IFF_ILBM)
        return {}

    @staticmethod
    def _gone(path, monkeypatch):
        return {}

    @staticmethod
    def _unreadable(path, monkeypatch):
        path.write_bytes(_image_bytes("PNG"))
        real = Path.read_bytes

        def locked(self):
            if self == path:
                raise PermissionError(13, "locked")
            return real(self)
        monkeypatch.setattr(Path, "read_bytes", locked)
        return {}

    @pytest.mark.parametrize("build", [create_multimodal_injection, create_anthropic_multimodal_injection],
                             ids=["openai", "anthropic"])
    @pytest.mark.parametrize("make, reason", [
        (_too_large, "0.0 MB is over the 0.01 MB"), (_changed, "changed"), (_no_image, "no image a model can view"),
        (_gone, "not found"), (_unreadable, "PermissionError")])
    @pytest.mark.usefixtures("no_frozen_media")
    def test_every_format_names_the_file_and_the_reason(self, build, make, reason, tmp_path, monkeypatch):
        bad, good = tmp_path / "bad.png", tmp_path / "good.png"
        good.write_bytes(_image_bytes("PNG"))
        item = {"type": "image", "path": str(bad), "mime_type": "image/png", **make.__func__(bad, monkeypatch)}

        injection = build(_tool_message(item, {"type": "image", "path": str(good), "mime_type": "image/png"}),
                          supports_vision=True)

        note = _text_of(injection)
        assert str(bad) in note and reason in note, note
        assert str(good) not in note
        assert len([kind for kind in _types_of(injection) if kind != "text"]) == 1, "the other image has to arrive"

    def test_a_fault_nobody_thought_of_is_named_too_and_costs_no_other_file(self, tmp_path, monkeypatch, no_frozen_media):
        good = tmp_path / "good.png"
        good.write_bytes(_image_bytes("PNG"))
        real = no_frozen_media._local_path

        def broken(value):
            if "bad" in str(value):
                raise RuntimeError("boom")
            return real(value)
        monkeypatch.setattr(no_frozen_media, "_local_path", broken)

        injection = create_multimodal_injection(_tool_message(
            {"type": "image", "path": "bad.png"}, {"type": "image", "path": str(good)}), supports_vision=True)

        assert "bad.png" in _text_of(injection) and "RuntimeError" in _text_of(injection)
        assert "image_url" in _types_of(injection)


class TestEachItemByWhatTheModelTakes:
    """A model without vision was told it takes no media before anybody asked whether it hears."""

    @pytest.fixture
    def picture_and_recording(self, tmp_path):
        (tmp_path / "a.png").write_bytes(_image_bytes("PNG"))
        (tmp_path / "a.wav").write_bytes(_WAV)
        return _tool_message({"type": "image", "path": str(tmp_path / "a.png"), "description": "a cover"},
                             {"type": "audio", "path": str(tmp_path / "a.wav"), "mime_type": "audio/wav"})

    def test_a_model_that_only_hears_gets_the_recording(self, picture_and_recording):
        injection = create_multimodal_injection(picture_and_recording, supports_vision=False, supports_audio=True)

        spoken = [block for block in injection["content"] if block["type"] == "input_audio"]
        assert [base64.b64decode(block["input_audio"]["data"]) for block in spoken] == [_WAV]
        assert "image_url" not in _types_of(injection)
        assert "a cover - image input not supported" in _text_of(injection)

    def test_without_anything_it_takes_the_note_stays(self, picture_and_recording):
        injection = create_multimodal_injection(
            _tool_message(picture_and_recording.multimodal_content[0]), supports_vision=False, supports_audio=True)
        assert "does not support vision/multimodal input" in injection["content"]


_WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\0" * 20
_FLAC = b"fLaC\x00\x00\x00\x22" + b"\0" * 34


class TestAudioGoesOutAsWhatItIs:
    """The name decided: a WAV called .mp3 went out as "mp3", and FLAC that did not convert as "mp3" too."""

    def _format(self, path, data, mime="application/octet-stream"):
        path.write_bytes(data)
        injection = create_multimodal_injection(
            _tool_message({"type": "audio", "path": str(path), "mime_type": mime}),
            supports_vision=True, supports_audio=True)
        [spoken] = [block["input_audio"] for block in injection["content"] if block["type"] == "input_audio"]
        return spoken["format"], base64.b64decode(spoken["data"])

    @pytest.mark.parametrize("name, data, sent_as", [
        ("a.mp3", _WAV, "wav"), ("a.flac", b"ID3\x04 mp3", "mp3"), ("a.bin", _WAV, "wav")])
    def test_the_bytes_decide_not_the_name(self, tmp_path, conversions, name, data, sent_as):
        assert self._format(tmp_path / name, data) == (sent_as, data)
        assert conversions == [], "nothing to convert"

    @pytest.mark.parametrize("name, data, sent_as", [
        ("a.flac", _FLAC, "flac"), ("a.ogg", b"OggS" + b"\0" * 24, "ogg"),
        ("a.m4a", b"\x00\x00\x00\x20ftypM4A " + b"\0" * 20, "m4a"), ("a.webm", b"\x1a\x45\xdf\xa3" + b"\0" * 20, "webm")])
    @pytest.mark.usefixtures("no_ffmpeg")
    def test_what_does_not_convert_keeps_its_own_name(self, tmp_path, name, data, sent_as):
        assert self._format(tmp_path / name, data) == (sent_as, data)

    @pytest.mark.parametrize("name, mime", [("a.bin", "audio/mpeg"), ("a.mp3", "application/octet-stream")])
    def test_where_the_bytes_say_nothing_the_tools_type_counts_then_the_name(self, tmp_path, conversions, name, mime):
        data = b"no header of any format"
        assert self._format(tmp_path / name, data, mime) == ("mp3", data)
        assert conversions == [], "nothing to convert"

    def test_what_converts_goes_as_mp3(self, tmp_path, conversions):
        assert self._format(tmp_path / "a.flac", _FLAC) == ("mp3", b"ID3 converted")
        assert conversions == ["flac"]


class TestAFileIsReadAndConvertedForAReason:
    """Every request converted every recording of the history again, also for a route that sends only a note about it."""

    @pytest.fixture
    def flac(self, tmp_path):
        path = tmp_path / "a.flac"
        path.write_bytes(_FLAC)
        return {"type": "audio", "path": str(path), "mime_type": "audio/flac",
                "sha256": hashlib.sha256(_FLAC).hexdigest()}

    def test_one_conversion_for_all_requests(self, flac, conversions):
        sent = [create_multimodal_injection(_tool_message(flac), supports_vision=True, supports_audio=True)
                for _ in range(3)]
        assert conversions == ["flac"]
        assert sent[0] == sent[1] == sent[2]

    def test_another_recording_is_converted_itself(self, flac, tmp_path, conversions):
        other = tmp_path / "b.flac"
        other.write_bytes(_FLAC + b"other")
        for item in (flac, {"type": "audio", "path": str(other), "mime_type": "audio/flac"}):
            create_multimodal_injection(_tool_message(item), supports_vision=True, supports_audio=True)
        assert conversions == ["flac", "flac"]

    def test_the_first_file_is_kept_beside_what_was_made_of_it(self, flac, conversions):
        """The file may be gone in the next request, and the next provider may take it as it is."""
        create_multimodal_injection(_tool_message(flac), supports_vision=True, supports_audio=True)
        Path(flac["path"]).unlink()
        from agent_system.utils.multimodal_media import MediaLimits, encode_media
        encoded = encode_media(flac, MediaLimits(audio_formats=frozenset({"flac"})))
        assert (encoded.mime_type, base64.b64decode(encoded.data)) == ("audio/flac", _FLAC)
        assert conversions == ["flac"]

    @pytest.mark.parametrize("kind, name", [("audio", "a.flac"), ("video", "a.mp4")])
    @pytest.mark.parametrize("build", [create_multimodal_injection, create_anthropic_multimodal_injection],
                             ids=["openai", "anthropic"])
    def test_a_file_the_model_does_not_take_is_named_without_a_look_at_it(
            self, tmp_path, conversions, touched, build, kind, name):
        path = tmp_path / name
        path.write_bytes(_FLAC)
        touched.clear()
        monologue = _tool_message({"type": kind, "path": str(path), "mime_type": f"{kind}/x", "description": "the talk"})

        note = _text_of(build(monologue, supports_vision=True))

        assert f"the talk - {kind} input not supported" in note
        assert str(path) not in touched
        assert conversions == []


def _noise(mode: str, size) -> "object":
    return Image.frombytes(mode, size, os.urandom(size[0] * size[1] * len(mode)))


def _saved(img, fmt="PNG", **options) -> bytes:
    out = io.BytesIO()
    img.save(out, fmt, **options)
    return out.getvalue()


def _cut_jpeg() -> bytes:
    """Its header is whole: it opens, and fails only where it is decoded."""
    whole = _saved(_noise("RGB", (600, 400)), "JPEG", quality=95)
    return whole[:len(whole) // 2]


def _opened(data: str):
    img = Image.open(io.BytesIO(base64.b64decode(data)))
    img.load()
    return img


@pytest.mark.usefixtures("no_frozen_media")
class TestAnImageIsMadeToFitTheProvider:
    """An image above the provider's limit is refused with the whole request, and as part of the history it ends every
    later call of the session."""

    LIMITS = MediaLimits(image_chars=40_000, image_side=500)

    def _item(self, path, data, frozen=True):
        path.write_bytes(data)
        return {"type": "image", "path": str(path), "mime_type": "image/png",
                **({"sha256": hashlib.sha256(data).hexdigest()} if frozen else {})}

    def test_too_many_bytes(self, tmp_path):
        item = self._item(tmp_path / "shot.png", _saved(_noise("RGB", (400, 200))))
        assert len(encode_media(item).data) > self.LIMITS.image_chars, "fixture: it fits as it is"

        encoded = encode_media(item, self.LIMITS)

        assert len(encoded.data) <= self.LIMITS.image_chars
        width, height = _opened(encoded.data).size
        assert abs(width / height - 2) < 0.05, "distorted"
        assert "400x200" in encoded.note and f"{width}x{height}" in encoded.note
        assert encoded.mime_type == "image/jpeg"

    def test_too_many_pixels_on_one_side(self, tmp_path):
        from PIL import Image
        item = self._item(tmp_path / "strip.png", _saved(Image.new("RGB", (900, 30), (9, 9, 9))))
        assert len(encode_media(item).data) < self.LIMITS.image_chars, "fixture: the bytes alone are over the limit"
        assert _opened(encode_media(item, self.LIMITS).data).size == (500, 17)

    def test_what_fits_goes_byte_for_byte(self, tmp_path):
        data = _saved(_noise("RGB", (60, 60)))
        encoded = encode_media(self._item(tmp_path / "small.png", data), self.LIMITS)
        assert base64.b64decode(encoded.data) == data and encoded.note is None

    def test_bytes_frozen_by_another_route_are_held_to_the_limit(self, tmp_path):
        """A model switch: the image is kept as the first provider took it, its file is gone."""
        item = self._item(tmp_path / "shot.png", _saved(_noise("RGB", (400, 200))))
        encode_media(item)
        Path(item["path"]).unlink()
        assert len(encode_media(item, self.LIMITS).data) <= self.LIMITS.image_chars

    def test_what_was_made_for_one_provider_is_not_sent_to_a_stricter_one(self, tmp_path):
        from PIL import Image
        item = self._item(tmp_path / "strip.png", _saved(Image.new("RGB", (900, 30), (9, 9, 9))))
        sides = [max(_opened(encode_media(item, MediaLimits(image_side=side)).data).size) for side in (500, 200)]
        assert sides == [500, 200]

    def test_every_request_sends_the_same_bytes(self, tmp_path, no_frozen_media, monkeypatch):
        """Also after a restart: the prompt cache is read up to the first byte that differs."""
        item = self._item(tmp_path / "shot.png", _saved(_noise("RGB", (400, 200))))
        first = encode_media(item, self.LIMITS)
        monkeypatch.setattr(no_frozen_media, "_shrunk", lambda *a: pytest.fail("made smaller for a second time"))
        assert encode_media(item, self.LIMITS) == first
        monkeypatch.undo()
        no_frozen_media._FROZEN.clear()
        assert encode_media(item, self.LIMITS) == first

    def test_transparency_stays(self, tmp_path):
        encoded = encode_media(self._item(tmp_path / "logo.png", _saved(_noise("RGBA", (300, 300)))), self.LIMITS)
        assert _opened(encoded.data).mode == "RGBA" and encoded.mime_type == "image/webp"

    def test_a_photo_stays_upright(self, tmp_path):
        from PIL import Image
        exif = Image.Exif()
        exif[0x0112] = 6  # turned by a quarter: shown 100 wide, 900 high
        item = self._item(tmp_path / "photo.jpg", _saved(Image.new("RGB", (900, 100)), "JPEG", exif=exif))
        width, height = _opened(encode_media(item, self.LIMITS).data).size
        assert height == 500 and width < height

    @pytest.mark.parametrize("build", [create_multimodal_injection, create_anthropic_multimodal_injection],
                             ids=["openai", "anthropic"])
    def test_what_cannot_be_made_to_fit_is_named(self, tmp_path, monkeypatch, build):
        item = self._item(tmp_path / "cut.jpg", _cut_jpeg())
        monkeypatch.setattr(multimodal_tool_content, "CLAUDE_IMAGES", self.LIMITS)
        limits = {"limits": self.LIMITS} if build is create_multimodal_injection else {}
        injection = build(_tool_message(item), supports_vision=True, **limits)
        assert _types_of(injection) == ["text"]
        assert "larger than this provider takes" in _text_of(injection) and item["path"] in _text_of(injection)

    def test_the_model_reads_that_it_sees_a_smaller_one(self, tmp_path):
        item = self._item(tmp_path / "shot.png", _saved(_noise("RGB", (400, 200))))
        injection = create_multimodal_injection(_tool_message(item), supports_vision=True, limits=self.LIMITS)
        assert _types_of(injection) == ["text", "image_url", "text"]
        assert "400x200 pixels sent as" in injection["content"][2]["text"]


@pytest.mark.usefixtures("no_frozen_media")
class TestAPartOfAMessageIsMadeToFitToo:
    """fit_part: what a user attached, or a tool put inline, carries its data itself."""

    def test_a_large_image_becomes_smaller_and_the_model_is_told(self):
        data = _saved(_noise("RGB", (400, 200)))
        part, note = fit_part(ContentPart("image", data=base64.b64encode(data).decode(), mime="image/png", name="a.png"),
                              MediaLimits(image_chars=40_000))
        assert len(part.data) <= 40_000 and (part.mime, part.name) == ("image/jpeg", "a.png")
        assert _opened(part.data).size[0] < 400 and "400x200" in note

    def test_one_that_cannot_be_made_smaller_gives_the_reason(self):
        part, reason = fit_part(_inline(_cut_jpeg()), MediaLimits(image_chars=100))
        assert part is None and "larger than this provider takes" in reason

    @pytest.mark.parametrize("scheme", ["file:///C:/pictures/a.png", "/media/a.png"])
    def test_an_address_only_this_machine_knows_is_not_sent(self, scheme):
        part, reason = fit_part(ContentPart("image", url=scheme), MediaLimits())
        assert part is None and "its address" in reason

    def test_audio_is_converted_like_a_tools(self, conversions):
        part, _ = fit_part(ContentPart("audio", data=base64.b64encode(_FLAC).decode(), mime="audio/x-flac"), MediaLimits())
        assert (base64.b64decode(part.data), part.mime) == (b"ID3 converted", "audio/mpeg")

    @pytest.mark.usefixtures("no_ffmpeg")
    def test_a_recording_keeps_the_name_it_came_under_if_the_bytes_agree(self):
        """audio/mp3 and audio/mpeg are one format, and a provider may know only one of the names."""
        for mime, data, sent_as in (("audio/mp3", b"ID3" + b"\0" * 9, "audio/mp3"), ("audio/mp3", b"RIFFxxxxWAVE", "audio/wav")):
            part = ContentPart("audio", data=base64.b64encode(data).decode(), mime=mime)
            assert fit_part(part, MediaLimits()) == (replace(part, mime=sent_as), None)

    def test_audio_that_does_not_convert_gets_its_true_type(self):
        part, _ = fit_part(ContentPart("audio", data=base64.b64encode(_FLAC).decode(), mime="audio/mpeg"), MediaLimits())
        assert (base64.b64decode(part.data), part.mime) == (_FLAC, "audio/flac")

    @pytest.mark.parametrize("part", [
        ContentPart("text", text="words"), ContentPart("image", url="HTTPS://h.example/a.png"),
        ContentPart("video", data="QUJD")])
    def test_everything_else_comes_back_as_it_is(self, part):
        assert fit_part(part, MediaLimits(image_chars=4, image_side=1)) == (part, None)

    @pytest.mark.parametrize("kind", ["image", "audio"])
    def test_data_that_is_no_base64_is_not_sent(self, kind):
        assert fit_part(ContentPart(kind, data="abcde"), MediaLimits()) == (None, "its data is no base64")

    @pytest.mark.usefixtures("no_ffmpeg")
    @pytest.mark.parametrize("ffmpeg, why", [(None, "ffmpeg is missing"), ("/bin/ffmpeg", "ffmpeg cannot read it")])
    def test_a_provider_that_takes_no_other_audio_gets_the_reason(self, tmp_path, monkeypatch, ffmpeg, why):
        monkeypatch.setattr("shutil.which", lambda name: ffmpeg)
        path = tmp_path / "talk.flac"
        path.write_bytes(_FLAC)
        strict = MediaLimits(other_audio=False)

        part, reason = fit_part(ContentPart("audio", data=base64.b64encode(_FLAC).decode(), mime="audio/flac"), strict)
        of_a_tool = encode_media({"type": "audio", "path": str(path), "mime_type": "audio/flac"}, strict).error

        assert part is None and reason == of_a_tool and "it is flac" in reason and why in reason


def _inline(data: bytes, mime: str = "image/png") -> ContentPart:
    return ContentPart("image", data=base64.b64encode(data).decode(), mime=mime)


NO_IMAGE = "its content is no image a model can view"


def _chunk(kind: bytes, content: bytes, damaged: bool = False) -> bytes:
    checksum = zlib.crc32(kind + content) ^ damaged
    return len(content).to_bytes(4, "big") + kind + content + checksum.to_bytes(4, "big")


def _png_with(*chunks: bytes) -> bytes:
    """A PNG of 200 x 100 pixels with *chunks* right behind its header."""
    data = _saved(Image.new("RGB", (200, 100), "navy"))
    return data[:33] + b"".join(chunks) + data[33:]


_LARGE = zlib.compress(b"x" * 1_200_000)  # above what Pillow unpacks of a text


@pytest.mark.usefixtures("no_frozen_media")
class TestEveryImagePassesOneGate:
    """What no provider can read is refused with the whole request, and as part of the history with every later one."""

    @pytest.mark.parametrize("data", [
        b"<html><body>Not Found</body></html>", b"\x89PNG\r\n\x1a\n", _image_bytes("PNG")[:-20], _image_bytes("WEBP")[:-20],
        _image_bytes("BMP")[:-20], _IFF_ILBM], ids=["html", "signature", "png cut off", "webp cut off", "bmp cut off", "iff"])
    def test_what_is_no_image_leaves_the_reason(self, tmp_path, data):
        path = tmp_path / "shot.png"
        path.write_bytes(data)

        assert fit_part(_inline(data), MediaLimits()) == (None, NO_IMAGE)
        assert encode_media({"type": "image", "path": str(path), "mime_type": "image/png"}).error == NO_IMAGE
        assert NO_IMAGE in attach_problem(path, "image"), "a tool would answer that it is attached"

    @pytest.mark.parametrize("fmt, sent_as", [("JPEG", "image/jpeg"), ("WEBP", "image/webp"), ("BMP", "image/png"),
                                              ("GIF", "image/png")])
    def test_the_bytes_decide_the_type(self, fmt, sent_as):
        data = _image_bytes(fmt)
        part, note = fit_part(_inline(data, "image/png"), MediaLimits())
        assert (part.mime, _opened(part.data).format, note) == (sent_as, sent_as.split("/")[1].upper(), None)
        assert (base64.b64decode(part.data) == data) == (fmt in ("JPEG", "WEBP"))

    @pytest.mark.filterwarnings("ignore::PIL.Image.DecompressionBombWarning")  # as in the server: no error there
    @pytest.mark.parametrize("fmt", ["PNG", "WEBP", "BMP"])
    @pytest.mark.parametrize("over_pillows_limit", [1.5, 3], ids=["it warns", "it raises"])
    def test_a_picture_with_too_many_pixels_is_not_decoded(self, monkeypatch, no_frozen_media, fmt, over_pillows_limit):
        """A few kilobytes that unpack to gigabytes."""
        pixels = int(400 * 200 / over_pillows_limit)
        monkeypatch.setattr(no_frozen_media, "_MAX_PIXELS", pixels)
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", pixels)
        monkeypatch.setattr(no_frozen_media, "_eight_bit", lambda *a: pytest.fail("decoded"))
        data = _saved(Image.new("RGB", (400, 200)), fmt)
        for limits in (MediaLimits(), MediaLimits(image_side=100)):
            part, reason = fit_part(_inline(data), limits)
            assert part is None and "megapixels" in reason

    def test_a_phones_jpeg_has_more_and_is_made_smaller(self, monkeypatch, no_frozen_media):
        """It decodes at a fraction of its size."""
        monkeypatch.setattr(no_frozen_media, "_MAX_PIXELS", 10_000)
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10_000)
        decoded, eight_bit = [], no_frozen_media._eight_bit
        monkeypatch.setattr(no_frozen_media, "_eight_bit", lambda img, *a: decoded.append(img.size) or eight_bit(img, *a))

        part, note = fit_part(_inline(_saved(Image.new("RGB", (800, 400), "navy"), "JPEG")), MediaLimits(image_side=100))

        assert _opened(part.data).size == (100, 50) and "800x400" in note
        assert decoded == [(100, 50)]

    @pytest.mark.parametrize("fmt, options", [("WEBP", {}), ("JPEG", {"progressive": True})])
    def test_a_decoder_that_needs_several_times_the_picture_gets_smaller_ones(self, monkeypatch, no_frozen_media, fmt, options):
        data = _saved(Image.new("RGB", (400, 200)), fmt, **options)
        assert fit_part(_inline(data), MediaLimits(image_side=100))[0], "fixture: it does not scale at all"
        no_frozen_media._FROZEN.clear()
        monkeypatch.setattr(no_frozen_media, "_MAX_DECODER_BYTES", 400 * 200 * 7)
        assert fit_part(_inline(data), MediaLimits(image_side=100)) == (None, no_frozen_media._TOO_LARGE)

    def test_a_mode_png_does_not_keep_is_copied_at_half_the_size_when_very_large(self, monkeypatch, no_frozen_media):
        monkeypatch.setattr(no_frozen_media, "_MAX_DECODER_BYTES", 100 * 100 * 8)
        sizes = [_opened(fit_part(_inline(_saved(Image.new("CMYK", (side, side)), "TIFF")), MediaLimits())[0].data).size
                 for side in (100, 102)]
        assert sizes == [(100, 100), (51, 51)]

    @pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
    def test_a_line_of_one_pixel_stays_a_picture(self, fmt):
        part, _ = fit_part(_inline(_saved(Image.new("RGB", (1, 2000), "navy"), fmt)), MediaLimits(image_side=100))
        assert _opened(part.data).size == (1, 100)

    def test_the_range_of_a_deep_picture_is_that_of_all_its_strips(self):
        fields = (array.array("H", [value] * 200 * 300) for value in (500, 100, 900))  # paste() fills I;16 wrongly
        img = Image.frombytes("I;16", (200, 900), b"".join(field.tobytes() for field in fields))

        part, _ = fit_part(_inline(_saved(img)), MediaLimits(image_side=450))

        shown = _opened(part.data).convert("L")
        assert [shown.getpixel((50, y)) for y in (50, 220, 400)] == pytest.approx([127, 0, 255], abs=3)

    @pytest.mark.parametrize("side", [300, 1000], ids=["a fifth", "two thirds"])
    @pytest.mark.parametrize("mode", ["RGB", "RGBA", "LA", "L", "P", "1", "I;16"])
    def test_a_large_picture_keeps_what_it_shows(self, mode, side):
        """It is made smaller strip by strip."""
        def light(x, y):
            return ((x // 700) + (y // 500)) % 2

        size = (1400, 1500)  # several strips, a checkerboard of 2 x 3 fields, one field to a strip and a half
        img = Image.new("L", size)
        for x in range(2):
            for y in range(3):
                img.paste(255 * light(x * 700, y * 500), (x * 700, y * 500, x * 700 + 700, y * 500 + 500))
        if mode in ("RGBA", "LA"):
            img = img.convert(mode)
            img.putalpha(128)
        elif mode == "I;16":
            img = Image.merge("L", [img]).point(lambda v: v * 10, "I").convert("I;16")
        else:
            img = img.convert(mode)

        part, _ = fit_part(_inline(_saved(img)), MediaLimits(image_side=side))

        small = _opened(part.data)
        assert small.size == (round(1400 * side / 1500), side)
        assert (small.mode == "RGBA") == (mode in ("RGBA", "LA"))
        for x in (350, 1050):
            for y in (250, 750, 1250):
                shown = small.convert("RGBA").getpixel((x * side // 1500, y * side // 1500))
                assert abs(shown[0] - 255 * light(x, y)) < 25, (x, y, shown)

    @pytest.mark.parametrize("chunk", [
        _chunk(b"zTXt", b"workflow\0\0" + _LARGE), _chunk(b"iCCP", b"printer\0\0" + _LARGE), _chunk(b"tEXt", b"a\0b", damaged=True),
        _chunk(b"eXIf", b"no tags")], ids=["large text", "large profile", "damaged text", "no tags"])
    def test_what_a_png_holds_beside_its_picture_does_not_matter(self, chunk):
        data = _png_with(chunk)

        part, note = fit_part(_inline(data), MediaLimits())
        assert (part and base64.b64decode(part.data), note) == (data, None)
        part, note = fit_part(_inline(data), MediaLimits(image_side=50))
        assert part and _opened(part.data).size == (50, 25), note

    @pytest.mark.parametrize("damage", [
        lambda data: data.replace(b"IEND", b"IENX"), lambda data: data.replace(b"IDAT", b"tEXt"),
        lambda data: data[:33 + 12] + b"\xff" + data[33 + 13:]], ids=["no end", "no pixels", "damaged pixels"])
    def test_a_png_without_an_intact_picture_is_none(self, damage):
        assert fit_part(_inline(damage(_png_with())), MediaLimits()) == (None, NO_IMAGE)

    def test_a_png_made_smaller_stays_turned_and_transparent(self):
        tags = Image.Exif()
        tags[ExifTags.Base.Orientation] = 6
        turned = _saved(Image.new("RGB", (200, 100), "navy"), exif=tags)
        clear = _saved(Image.new("P", (200, 100)), transparency=0)

        shown = [_opened(fit_part(_inline(data), MediaLimits(image_side=50))[0].data) for data in (turned, clear)]

        assert shown[0].size == (25, 50)
        assert shown[1].convert("RGBA").getpixel((5, 5))[3] == 0

    @pytest.mark.parametrize("data, reason", [
        (b"<html><body>Not Found</body></html>", NO_IMAGE), (_image_bytes("PNG")[:-20], NO_IMAGE),
        (_image_bytes("BMP")[:-20], NO_IMAGE), (_saved(Image.new("RGB", (200, 100))), "megapixels")],
        ids=["html", "png cut off", "bmp cut off", "too many pixels"])
    def test_the_reason_stays_when_the_file_is_gone(self, tmp_path, monkeypatch, no_frozen_media, data, reason):
        """It stands in an older turn of the history: another one would break the prompt cache there."""
        monkeypatch.setattr(no_frozen_media, "_MAX_PIXELS", 10_000)
        path = tmp_path / "shot.png"
        path.write_bytes(data)
        item = {"type": "image", "path": str(path), "sha256": content_sha256(path)}
        before = encode_media(item)
        path.unlink()

        assert reason in before.error
        assert encode_media(item) == before

    @pytest.mark.parametrize("kind", ["image", "audio", "video"])
    def test_base64_in_lines_leaves_in_one(self, kind):
        """As mail wraps it, and as some clients send it: an API refuses that."""
        data = {"image": _saved(_noise("RGB", (20, 20))), "audio": _WAV * 4, "video": b"film" * 40}[kind]
        lines = base64.encodebytes(data).decode()
        assert lines.count("\n") > 1, "fixture: one line"

        part, _ = fit_part(ContentPart(kind, data=lines), MediaLimits())

        assert part.data == base64.b64encode(data).decode()

    def test_an_image_type_of_the_route_goes_out_by_its_bytes(self):
        heic = b"\0\0\0\x18ftypheic\0\0\0\0mif1heic" + b"\0" * 40

        part, note = fit_part(_inline(heic, "image/jpeg"), MediaLimits(image_types=frozenset({"image/heic"}), image_side=10))

        assert (base64.b64decode(part.data), part.mime, note) == (heic, "image/heic", None)
        assert fit_part(_inline(heic, "image/heic"), MediaLimits()) == (None, NO_IMAGE)

    @pytest.mark.parametrize("fault", [MemoryError(), OSError(28, "No space left on device")], ids=["memory", "disk"])
    @pytest.mark.parametrize("work, data, limits", [
        ("_converted", _image_bytes("BMP"), MediaLimits()), ("_shrunk", _image_bytes("PNG"), MediaLimits(image_side=2)),
        ("_to_mp3", _FLAC, MediaLimits(other_audio=False))])
    def test_what_the_machine_lacked_is_there_for_the_next_request(self, monkeypatch, no_frozen_media, work, data, limits, fault):
        def failing(*args):
            raise fault
        part = ContentPart("audio" if data is _FLAC else "image", data=base64.b64encode(data).decode())
        with monkeypatch.context() as patch:
            patch.setattr(no_frozen_media, work, failing)
            assert fit_part(part, limits)[0] is None
        monkeypatch.setattr(no_frozen_media, "_to_mp3", lambda *a: b"ID3 converted")

        assert fit_part(part, limits)[0] is not None

    def test_memory_that_ran_out_on_opening_a_picture_is_not_its_fault(self, monkeypatch, no_frozen_media):
        part, limits = _inline(_image_bytes("PNG")), MediaLimits(image_side=2)
        read, opened = no_frozen_media._png_picture, []

        def third_fails(data):
            opened.append(data)
            if len(opened) == 3:
                raise MemoryError
            return read(data)
        monkeypatch.setattr(no_frozen_media, "_png_picture", third_fails)

        assert (fit_part(part, limits)[0], len(opened)) == (None, 3)
        assert fit_part(part, limits)[0] is not None

    def test_a_picture_that_does_not_decode_is_tried_once(self, monkeypatch, no_frozen_media):
        tries, cut = [], _inline(_cut_jpeg())
        for name in ("_converted", "_shrunk"):
            work = getattr(no_frozen_media, name)
            monkeypatch.setattr(no_frozen_media, name, lambda *a, work=work, name=name: tries.append(name) or work(*a))
        for _ in range(3):
            assert fit_part(_inline(_image_bytes("BMP")[:-20]), MediaLimits()) == (None, NO_IMAGE)
            assert fit_part(cut, MediaLimits(image_side=100))[0] is None
        assert tries == ["_converted", "_shrunk"]

    def test_a_recording_that_does_not_convert_is_tried_once(self, monkeypatch, no_frozen_media):
        tries = []
        monkeypatch.setattr(no_frozen_media, "_to_mp3", lambda *a: tries.append(a) or b"")
        for _ in range(3):
            fit_part(ContentPart("audio", data=base64.b64encode(_FLAC).decode(), mime="audio/flac"), MediaLimits())
        assert len(tries) == 1


class TestTheFrozenCopiesFromSeveralThreads:
    """The clients build their requests in worker threads. Each test lets a second thread in at the worst moment: with
    the lock it has to wait there, without it the first one trips."""

    class _Interrupted(OrderedDict):
        """Runs ``intruder`` in a second thread in the middle of the first ``at`` call."""

        def arm(self, at, intruder):
            self._at, self._intruder, self.thread = at, intruder, None
            return self

        def _interrupt(self, call):
            if getattr(self, "_at", None) == call and self.thread is None:
                self.thread = threading.Thread(target=self._intruder)
                self.thread.start()
                self.thread.join(0.5)

        def get(self, key, default=None):
            found = super().get(key, default)
            self._interrupt("get")
            return found

        def __contains__(self, key):
            found = super().__contains__(key)
            self._interrupt("contains")
            return found

    def test_an_eviction_between_finding_and_using_a_copy(self, tmp_path, no_frozen_media, monkeypatch):
        data = _image_bytes("PNG")
        image = tmp_path / "a.png"
        image.write_bytes(data)
        item = {"type": "image", "path": str(image), "sha256": hashlib.sha256(data).hexdigest()}
        assert encode_media(item).data
        monkeypatch.setattr(no_frozen_media, "_FROZEN_MAX_BYTES", len(data) + 10)
        frozen = self._Interrupted(no_frozen_media._FROZEN).arm(
            "get", lambda: no_frozen_media._freeze(("other", "x"), b"x" * len(data)))
        monkeypatch.setattr(no_frozen_media, "_FROZEN", frozen)

        encoded = encode_media(item)

        frozen.thread.join()
        assert base64.b64decode(encoded.data) == data

    def test_two_threads_keeping_the_same_copy_count_it_once(self, no_frozen_media, monkeypatch):
        """Counted twice the store ends up full while it is empty, and refuses every further image."""
        frozen = self._Interrupted().arm("contains", lambda: no_frozen_media._freeze(("a", "1"), b"12345"))
        monkeypatch.setattr(no_frozen_media, "_FROZEN", frozen)
        no_frozen_media._freeze(("a", "1"), b"12345")
        frozen.thread.join()
        assert no_frozen_media._frozen_size == sum(map(len, frozen.values())) == 5
