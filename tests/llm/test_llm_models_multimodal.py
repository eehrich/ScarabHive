"""Tests for multimodal message support."""

import pytest

from agent_system.llm.models import (
    ChatMessage,
    ContentPart,
    ImageDetail,
    ImageSource,
    ImageContent,
    TextContent,
    TextFileContent,
    AudioContent,
    VideoContent,
    content_as_text,
    leave_out,
    read_part,
)


class TestContentTypes:
    """Test content type definitions."""
    
    def test_image_detail_enum(self):
        """Test ImageDetail enum values."""
        assert ImageDetail.AUTO == "auto"
        assert ImageDetail.LOW == "low"
        assert ImageDetail.HIGH == "high"


class TestImageSource:
    """Test ImageSource model."""
    
    def test_base64_image_source(self):
        """Test base64 image source."""
        source = ImageSource(
            type="base64",
            media_type="image/jpeg",
            data="base64encodeddata"
        )
        assert source.type == "base64"
        assert source.media_type == "image/jpeg"
        assert source.data == "base64encodeddata"
        assert source.url is None
    
    def test_url_image_source(self):
        """Test URL image source."""
        source = ImageSource(
            type="url",
            url="https://example.com/image.jpg"
        )
        assert source.type == "url"
        assert source.url == "https://example.com/image.jpg"
        assert source.data is None


class TestContentModels:
    """Test content model classes."""
    
    def test_text_content(self):
        """Test TextContent model."""
        text = TextContent(type="text", text="Hello world")
        assert text.type == "text"
        assert text.text == "Hello world"
    
    def test_image_content_anthropic_format(self):
        """Test ImageContent with Anthropic format."""
        image = ImageContent(
            type="image",
            source=ImageSource(
                type="base64",
                media_type="image/jpeg",
                data="base64data"
            )
        )
        assert image.type == "image"
        assert image.source is not None
        assert image.source.type == "base64"
        assert image.source.media_type == "image/jpeg"
    
    def test_image_content_openai_format(self):
        """Test ImageContent with OpenAI format."""
        image = ImageContent(
            type="image_url",
            image_url="https://example.com/image.jpg",
            detail=ImageDetail.HIGH
        )
        assert image.type == "image_url"
        assert image.image_url == "https://example.com/image.jpg"
        assert image.detail == ImageDetail.HIGH
    
    def test_audio_content(self):
        """Test AudioContent model."""
        audio = AudioContent(
            type="audio",
            source=ImageSource(
                type="base64",
                media_type="audio/wav",
                data="base64audio"
            )
        )
        assert audio.type == "audio"
        assert audio.source.media_type == "audio/wav"
    
    def test_video_content(self):
        """Test VideoContent model."""
        video = VideoContent(
            type="video",
            source=ImageSource(
                type="base64",
                media_type="video/mp4",
                data="base64video"
            )
        )
        assert video.type == "video"
        assert video.source.media_type == "video/mp4"


class TestChatMessageBackwardCompatibility:
    """Test backward compatibility of ChatMessage."""
    
    def test_text_only_message(self):
        """Test traditional text-only message."""
        msg = ChatMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"
        assert msg.get_text_content() == "Hello"
    
    def test_tool_call_message(self):
        """Test message with tool calls."""
        msg = ChatMessage(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"}
                }
            ]
        )
        assert msg.role == "assistant"
        assert msg.tool_calls is not None
        assert len(msg.tool_calls) == 1
    
    def test_tool_response_message(self):
        """Test message with tool call response."""
        msg = ChatMessage(
            role="tool",
            content="Weather: 72F",
            tool_call_id="call_123"
        )
        assert msg.role == "tool"
        assert msg.tool_call_id == "call_123"
        assert msg.content == "Weather: 72F"


class TestMultimodalMessages:
    """Test multimodal message support."""
    
    def test_text_and_image_message(self):
        """Test message with text and image."""
        msg = ChatMessage(
            role="user",
            content=[
                {"type": "text", "text": "What's in this image?"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": "base64imagedata"
                    }
                }
            ]
        )
        assert msg.role == "user"
        assert msg.get_text_content() == "What's in this image?"
    
    def test_anthropic_format_image(self):
        """Test Anthropic format image message."""
        msg = ChatMessage(
            role="user",
            content=[
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "iVBORw0KGgo..."
                    }
                },
                {"type": "text", "text": "What animal is this?"}
            ]
        )
        assert msg.get_text_content() == "What animal is this?"
    
class TestMessageUtilityMethods:
    """Test utility methods on ChatMessage."""
    
    def test_get_text_content_from_string(self):
        """Test get_text_content with string content."""
        msg = ChatMessage(role="user", content="Hello world")
        assert msg.get_text_content() == "Hello world"
    
    def test_get_text_content_from_list(self):
        """Test get_text_content with list content."""
        msg = ChatMessage(
            role="user",
            content=[
                {"type": "text", "text": "First part"},
                {"type": "image_url", "image_url": "url"},
                {"type": "text", "text": "Second part"}
            ]
        )
        assert msg.get_text_content() == "First part Second part"
    
    def test_get_text_content_empty(self):
        """Test get_text_content with no content."""
        msg = ChatMessage(role="assistant", content=None)
        assert msg.get_text_content() == ""
    
class TestMessageSerialization:
    """Test message serialization/deserialization."""
    
    def test_serialize_text_message(self):
        """Test serializing text-only message."""
        msg = ChatMessage(role="user", content="Hello")
        data = msg.model_dump()
        assert data["role"] == "user"
        assert data["content"] == "Hello"
    
    def test_serialize_multimodal_message(self):
        """Test serializing multimodal message."""
        msg = ChatMessage(
            role="user",
            content=[
                {"type": "text", "text": "Question"},
                {"type": "image_url", "image_url": "url"}
            ]
        )
        data = msg.model_dump()
        assert data["role"] == "user"
        assert isinstance(data["content"], list)
        assert len(data["content"]) == 2
    
    def test_deserialize_text_message(self):
        """Test deserializing text-only message."""
        data = {"role": "user", "content": "Hello"}
        msg = ChatMessage(**data)
        assert msg.role == "user"
        assert msg.content == "Hello"
    
    def test_deserialize_multimodal_message(self):
        """Test deserializing multimodal message."""
        data = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Question"},
                {"type": "image_url", "image_url": "https://example.com/img.jpg"}
            ]
        }
        msg = ChatMessage(**data)
        assert msg.role == "user"
        assert isinstance(msg.content, list)


PNG = "data:image/png;base64,QUJD"
WAV = "data:audio/wav;base64,QUJD"


class TestReadPart:
    """Every shape a part arrives in, as model and as dict, reads as the same neutral part."""

    @pytest.mark.parametrize("model, plain, part", [
        (TextContent(text="hi"), {"type": "text", "text": "hi"}, ContentPart("text", text="hi")),
        (TextFileContent(name="n.md", content="hi"), {"type": "text_file", "name": "n.md", "content": "hi"},
         ContentPart("text_file", text="hi", name="n.md")),
        (ImageContent(type="image_url", image_url={"url": PNG}, name="p.png"),
         {"type": "image_url", "image_url": {"url": PNG}, "name": "p.png"},
         ContentPart("image", data="QUJD", mime="image/png", name="p.png")),
        (ImageContent(type="image_url", image_url=PNG), {"type": "image_url", "image_url": PNG},
         ContentPart("image", data="QUJD", mime="image/png")),
        (ImageContent(source=ImageSource(media_type="image/png", data="QUJD")),
         {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}},
         ContentPart("image", data="QUJD", mime="image/png")),
        (ImageContent(source=ImageSource(type="url", url="https://h.example/i.png")),
         {"type": "image", "source": {"type": "url", "url": "https://h.example/i.png"}},
         ContentPart("image", url="https://h.example/i.png")),
        (ImageContent(type="image_url", image_url="https://h.example/i.png"),
         {"type": "image_url", "image_url": {"url": "https://h.example/i.png"}},
         ContentPart("image", url="https://h.example/i.png")),
        (ImageContent(type="image_url", image_url=PNG, detail="low"),
         {"type": "image_url", "image_url": {"url": PNG, "detail": "low"}},
         ContentPart("image", data="QUJD", mime="image/png", detail="low")),
        (AudioContent(audio_url=WAV, name="a.wav"), {"type": "audio", "audio_url": WAV, "name": "a.wav"},
         ContentPart("audio", data="QUJD", mime="audio/wav", name="a.wav")),
        (AudioContent(source=ImageSource(media_type="audio/wav", data="QUJD")),
         {"type": "audio", "source": {"type": "base64", "media_type": "audio/wav", "data": "QUJD"}},
         ContentPart("audio", data="QUJD", mime="audio/wav")),
        (VideoContent(video_url="data:video/mp4;base64,QUJD"), {"type": "video", "video_url": "data:video/mp4;base64,QUJD"},
         ContentPart("video", data="QUJD", mime="video/mp4")),
        (ImageContent(), {"type": "image"}, ContentPart("image")),
    ])
    def test_a_model_and_its_dict_read_alike(self, model, plain, part):
        assert read_part(model) == read_part(plain) == part

    @pytest.mark.parametrize("item, part", [
        ("hi", ContentPart("text", text="hi")),
        ({"type": "input_audio", "input_audio": {"data": "QUJD", "format": "mp3"}},
         ContentPart("audio", data="QUJD", mime="audio/mpeg")),
        ({"inline_data": {"mime_type": "image/png", "data": b"ABC"}}, ContentPart("image", data="QUJD", mime="image/png")),
        ({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,QUJD"}},
         ContentPart("video", data="QUJD", mime="video/mp4")),
        ({"type": "audio", "audio_url": "data:audio/webm;codecs=opus;base64,QUJD"},
         ContentPart("audio", data="QUJD", mime="audio/webm")),
        ({"type": "image", "data": "QUJD", "mime_type": "image/png"}, ContentPart("image", data="QUJD", mime="image/png")),
        ({"type": "image_url", "image_url": {"url": "data:image/png;base64,"}}, ContentPart("image")),
        ({"type": "hologram", "beam": 1}, ContentPart("")),
        ({"type": "hologram", "text": "hi"}, ContentPart("", text="hi")),
        ({"text": "hi"}, ContentPart("text", text="hi")),  # Gemini's parts have no type
        # another type where a text belongs counts as missing: the request would not build
        ({"type": "image", "source": {"data": 7, "media_type": 5}, "name": 3, "detail": 1}, ContentPart("image")),
        ({"type": "input_audio", "input_audio": {"data": "QUJD", "format": 5}}, ContentPart("audio", data="QUJD", mime="audio/wav")),
        ({"type": "image_url", "image_url": {"url": 5}, "data": ["QUJD"]}, ContentPart("image")),
        ({"type": "text", "text": 5}, ContentPart("text")),
        (object(), ContentPart("")),
    ])
    def test_a_shape_only_a_wire_knows(self, item, part):
        assert read_part(item) == part

    def test_a_dict_set_behind_the_validation_is_text_as_well(self):
        """A hook that assigns ``content`` leaves dicts in it: their text is the message's text."""
        message = ChatMessage(role="user", content=[TextContent(text="a")])
        message.content = [{"type": "text", "text": "b"}, {"type": "text_file", "name": "n.md", "content": "c"}]
        assert not any(isinstance(item, TextContent) for item in message.content), "models: the test proves nothing"

        assert message.get_text_content() == "b [File: n.md]\nc"

    def test_content_as_text_keeps_attached_files_and_names_media(self):
        content = [TextContent(text="look"), {"type": "text_file", "name": "n.md", "content": "hi"}, "", {"type": "text", "text": ""},
                   ImageContent(type="image_url", image_url=PNG), {"type": "hologram", "beam": 1}]

        assert content_as_text(content) == "look\n[File: n.md]\nhi\n[image]\n[part]"
        assert content_as_text("plain") == "plain"
        assert content_as_text(None) == ""

    def test_a_part_left_out_is_named_to_the_model_and_in_the_log(self, caplog):
        note = leave_out(ContentPart("audio", name="call.ogg"), "no audio input")

        assert note == "[audio input omitted: no audio input (call.ogg)]"
        assert [record.levelname for record in caplog.records] == ["WARNING"]
        assert "call.ogg" in caplog.text

    @pytest.mark.parametrize("name, shown", [(None, ""), ("  ", ""), ("two\nlines\t.png", " (two lines .png)"),
                                             ("x" * 100, f" ({'x' * 100})"), ("x" * 101, f" ({'x' * 99}…)")])
    def test_the_name_of_an_attachment_is_one_short_line_in_a_note(self, name, shown):
        """A user gave it: it must not write lines of its own into the request."""
        assert leave_out(ContentPart("image", name=name), "why") == f"[image input omitted: why{shown}]"
