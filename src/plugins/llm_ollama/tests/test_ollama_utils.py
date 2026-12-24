"""Tests for ollama_utils content normalization."""
from plugins.llm_ollama import ollama_utils


#: A picture of one pixel.
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"


class TestExtractImagesFromContent:
    """Test extract_images_from_content function."""

    def test_string_content(self):
        """String content returns text and empty images."""
        text, images = ollama_utils.extract_images_from_content("Hello world")
        assert text == "Hello world"
        assert images == []

    def test_text_item(self):
        """Text item extracts text."""
        content = [{"type": "text", "text": "Hello"}]
        text, images = ollama_utils.extract_images_from_content(content)
        assert text == "Hello"
        assert images == []

    def test_multiple_text_items(self):
        """Multiple text items are joined."""
        content = [
            {"type": "text", "text": "Hello"},
            {"type": "text", "text": "World"}
        ]
        text, images = ollama_utils.extract_images_from_content(content)
        assert text == "Hello\nWorld"
        assert images == []

    def test_text_file_converted(self):
        """text_file items are converted to text with header."""
        content = [{"type": "text_file", "name": "test.py", "content": "print('hi')"}]
        text, images = ollama_utils.extract_images_from_content(content)
        assert "[File: test.py]" in text
        assert "print('hi')" in text
        assert images == []

    def test_image_url_data_url(self):
        """image_url with data URL extracts base64."""
        content = [{
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{PNG}"}
        }]
        text, images = ollama_utils.extract_images_from_content(content)
        assert text == ""
        assert images == [PNG]

    def test_an_image_that_is_only_an_address_leaves_a_note(self):
        """Ollama takes the data only."""
        content = [{
            "type": "image_url",
            "image_url": {"url": "https://example.com/img.jpg"}
        }]
        text, images = ollama_utils.extract_images_from_content(content)
        assert "image input omitted" in text
        assert images == []

    def test_anthropic_style_image(self):
        """Anthropic-style base64 image is extracted."""
        content = [{
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": PNG
            }
        }]
        text, images = ollama_utils.extract_images_from_content(content)
        assert text == ""
        assert images == [PNG]

    def test_what_is_no_image_leaves_a_note(self):
        text, images = ollama_utils.extract_images_from_content([
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}])
        assert "image input omitted: its content is no image" in text
        assert images == []

    def test_audio_leaves_a_note(self):
        content = [
            {"type": "text", "text": "Hello"},
            {"type": "audio", "source": {"data": "base64"}}
        ]
        text, images = ollama_utils.extract_images_from_content(content)
        assert text.startswith("Hello\n[audio input omitted") and "base64" not in text
        assert images == []

    def test_video_leaves_a_note(self):
        content = [
            {"type": "text", "text": "Hello"},
            {"type": "video", "video": {}}
        ]
        text, images = ollama_utils.extract_images_from_content(content)
        assert text.startswith("Hello\n[video input omitted")
        assert images == []

    def test_mixed_content(self):
        """Mixed text and images are properly extracted."""
        content = [
            {"type": "text", "text": "Describe this:"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}},
            {"type": "text", "text": "And this:"},
            {"type": "image_url", "image_url": {"url": "data:image/webp;base64,UklGRjAAAABXRUJQVlA4ICQAAABwAQCdASoBAAEADMDOJaACdAFAAAD+2iYRho1+LuxHGSQAAAA="}}
        ]
        text, images = ollama_utils.extract_images_from_content(content)
        assert "Describe this:" in text
        assert "And this:" in text
        assert images == [PNG, "UklGRjAAAABXRUJQVlA4ICQAAABwAQCdASoBAAEADMDOJaACdAFAAAD+2iYRho1+LuxHGSQAAAA="]

    def test_image_url_as_string(self):
        """image_url can be a plain string."""
        content = [{
            "type": "image_url",
            "image_url": f"data:image/png;base64,{PNG}"
        }]
        text, images = ollama_utils.extract_images_from_content(content)
        assert images == [PNG]


class TestNormalizeMessage:
    """Test normalize_message function."""

    def test_simple_text_message(self):
        """Simple text message."""
        msg = {"role": "user", "content": "Hello"}
        result = ollama_utils.normalize_message(msg)
        
        assert result["role"] == "user"
        assert result["content"] == "Hello"
        assert "images" not in result

    def test_message_with_images(self):
        """Message with images extracts them to images field."""
        msg = {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}
            ]
        }
        result = ollama_utils.normalize_message(msg)
        
        assert result["role"] == "user"
        assert result["content"] == "What is this?"
        assert result["images"] == [PNG]

    def test_message_preserves_tool_calls(self):
        """Message preserves tool_calls."""
        msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "123", "function": {"name": "test"}}]
        }
        result = ollama_utils.normalize_message(msg)
        
        assert result["tool_calls"] == [{"id": "123", "function": {"name": "test"}}]

    def test_message_preserves_tool_call_id(self):
        """Message preserves tool_call_id for tool responses."""
        msg = {
            "role": "tool",
            "content": "Result",
            "tool_call_id": "call_123"
        }
        result = ollama_utils.normalize_message(msg)
        
        assert result["tool_call_id"] == "call_123"

    def test_message_preserves_name(self):
        """Message preserves name field."""
        msg = {
            "role": "user",
            "content": "Hello",
            "name": "John"
        }
        result = ollama_utils.normalize_message(msg)
        
        assert result["name"] == "John"


class TestNormalizeMessages:
    """Test normalize_messages function."""

    def test_normalizes_all_messages(self):
        """All messages are normalized."""
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look at this"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}
                ]
            }
        ]
        result = ollama_utils.normalize_messages(messages)
        
        assert len(result) == 3
        assert result[0]["content"] == "Hello"
        assert result[1]["content"] == "Hi there"
        assert result[2]["content"] == "Look at this"
        assert result[2]["images"] == [PNG]
