"""Tests for openai_utils content normalization."""
import pytest

from plugins.llm_common import openai_utils


#: A picture of one pixel.
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"


class TestNormalizeContentItem:
    """Test normalize_content_item function."""

    def test_text_item_passthrough(self):
        """Text items pass through unchanged."""
        item = {"type": "text", "text": "Hello world"}
        result = openai_utils.normalize_content_item(item)
        assert result == item

    def test_text_file_converted_to_text(self):
        """text_file items are converted to text with filename header."""
        item = {
            "type": "text_file",
            "name": "example.py",
            "content": "print('hello')"
        }
        result = openai_utils.normalize_content_item(item)
        
        assert result["type"] == "text"
        assert "[File: example.py]" in result["text"]
        assert "print('hello')" in result["text"]

    def test_text_file_without_name(self):
        """text_file without name uses default 'file'."""
        item = {
            "type": "text_file",
            "content": "some content"
        }
        result = openai_utils.normalize_content_item(item)
        
        assert result["type"] == "text"
        assert "[File: file]" in result["text"]

    def test_image_url_only_keeps_url_and_detail(self):
        """image_url items only keep url and optional detail keys."""
        item = {
            "type": "image_url",
            "image_url": {
                "url": "https://example.com/img.png",
                "detail": "high",
                "name": "extra_field",
                "other": "ignored"
            }
        }
        result = openai_utils.normalize_content_item(item)
        
        assert result["type"] == "image_url"
        assert result["image_url"]["url"] == "https://example.com/img.png"
        assert result["image_url"]["detail"] == "high"
        assert "name" not in result["image_url"]
        assert "other" not in result["image_url"]

    def test_image_url_without_detail(self):
        """image_url without detail key."""
        item = {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{PNG}"}
        }
        result = openai_utils.normalize_content_item(item)
        
        assert result["type"] == "image_url"
        assert result["image_url"] == {"url": f"data:image/png;base64,{PNG}"}

    @pytest.mark.parametrize("item", [
        {"type": "audio", "source": {"data": "base64data"}},
        {"type": "input_audio", "input_audio": {"data": "base64data", "format": "mp3"}},
        {"type": "video", "video_url": "data:video/mp4;base64,base64data"},
    ])
    def test_what_the_model_does_not_take_leaves_a_note(self, item, caplog):
        """The model is told that something was attached; so is the log. The payload never travels as text."""
        result = openai_utils.normalize_content_item(item)
        assert result["type"] == "text"
        assert "input omitted" in result["text"] and "base64data" not in result["text"]
        assert "left out of the request" in caplog.text

    def test_an_image_given_as_source_becomes_a_data_url(self):
        item = {"type": "image", "source": {"type": "base64", "media_type": "image/webp", "data": PNG}, "name": "x.webp"}
        assert openai_utils.normalize_content_item(item) == {
            "type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}

    def test_audio_without_data_leaves_a_note_instead_of_an_unknown_part(self):
        result = openai_utils.normalize_content_item({"type": "audio", "audio_url": "https://h.example/a.mp3"}, allow_audio=True)
        assert result["type"] == "text" and "audio input omitted" in result["text"]

    @pytest.mark.parametrize("mime, short", [("audio/mp4", "m4a"), ("audio/x-flac", "flac"), ("audio/ogg", "ogg")])
    def test_the_wire_gets_the_short_name_of_the_format(self, mime, short):
        """The part after the slash is no format name: an API knows m4a and flac, not mp4 or x-flac."""
        item = {"type": "audio", "source": {"type": "base64", "media_type": mime, "data": "QUJD"}}
        result = openai_utils.normalize_content_item(item, allow_audio=True)
        assert result == {"type": "input_audio", "input_audio": {"data": "QUJD", "format": short}}

    def test_audio_allowed_when_flag_set(self):
        """Audio items are converted to input_audio format when allow_audio=True."""
        item = {"type": "audio", "audio_url": "data:audio/mp3;base64,QUJD"}
        result = openai_utils.normalize_content_item(item, allow_audio=True)
        # Should be converted to input_audio format
        assert result["type"] == "input_audio"
        assert result["input_audio"]["data"] == "QUJD"
        assert result["input_audio"]["format"] == "mp3"

    def test_video_allowed_when_flag_set(self):
        """Whatever shape it came in, it goes out in the one routers document."""
        item = {"type": "video", "video": {"url": "http://example.com/v.mp4"}}
        result = openai_utils.normalize_content_item(item, allow_video=True)
        assert result == {"type": "video_url", "video_url": {"url": "http://example.com/v.mp4"}}

    def test_input_audio_allowed_when_flag_set(self):
        """input_audio type is also kept when allow_audio=True (already correct format)."""
        item = {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "mp3"}}
        result = openai_utils.normalize_content_item(item, allow_audio=True)
        assert result == item

    def test_audio_conversion_wav_format(self):
        """Audio items with wav format are converted correctly."""
        item = {"type": "audio", "audio_url": "data:audio/wav;base64,QUJD"}
        result = openai_utils.normalize_content_item(item, allow_audio=True)
        assert result["type"] == "input_audio"
        assert result["input_audio"]["data"] == "QUJD"
        assert result["input_audio"]["format"] == "wav"

    def test_audio_conversion_mpeg_to_mp3(self):
        """Audio mpeg format is normalized to mp3."""
        item = {"type": "audio", "audio_url": "data:audio/mpeg;base64,mpegdata"}
        result = openai_utils.normalize_content_item(item, allow_audio=True)
        assert result["type"] == "input_audio"
        assert result["input_audio"]["format"] == "mp3"

    def test_an_unknown_type_leaves_a_note(self):
        """The API refuses the whole request over it."""
        result = openai_utils.normalize_content_item({"type": "custom", "data": "value"})
        assert result["type"] == "text" and "unknown kind of content" in result["text"] and "value" not in result["text"]


class TestNormalizeContentList:
    """Test normalize_content_list function."""

    def test_audio_and_video_leave_notes_in_their_place(self):
        content = [
            {"type": "text", "text": "Hello"},
            {"type": "audio", "audio": {"data": "base64"}},
            {"type": "text", "text": "World"},
            {"type": "video", "video": {"url": "http://v.mp4"}}
        ]
        result = openai_utils.normalize_content_list(content)
        
        assert [part["text"].split(":")[0] for part in result] == [
            "Hello", "[audio input omitted", "World", "[video input omitted"]

    def test_keeps_audio_when_allowed(self):
        """Audio items are converted to input_audio format when allow_audio=True."""
        content = [
            {"type": "text", "text": "Hello"},
            {"type": "audio", "audio_url": "data:audio/mp3;base64,QUJD"},
            {"type": "text", "text": "World"},
        ]
        result = openai_utils.normalize_content_list(content, allow_audio=True)
        
        assert len(result) == 3
        # Audio should be converted to input_audio format
        assert result[1]["type"] == "input_audio"
        assert result[1]["input_audio"]["data"] == "QUJD"
        assert result[1]["input_audio"]["format"] == "mp3"

    def test_keeps_video_when_allowed(self):
        """Video items are kept when allow_video=True."""
        content = [
            {"type": "text", "text": "Hello"},
            {"type": "video", "video": {"url": "http://v.mp4"}},
        ]
        result = openai_utils.normalize_content_list(content, allow_video=True)
        
        assert len(result) == 2
        assert result[0]["type"] == "text"
        assert result[0]["text"] == "Hello"
        assert result[1]["type"] == "video_url"

    def test_converts_text_files(self):
        """text_file items are converted."""
        content = [
            {"type": "text_file", "name": "test.txt", "content": "contents"}
        ]
        result = openai_utils.normalize_content_list(content)
        
        assert len(result) == 1
        assert result[0]["type"] == "text"
        assert "[File: test.txt]" in result[0]["text"]

    def test_normalizes_images(self):
        """Image items are normalized to remove extra keys."""
        content = [
            {
                "type": "image_url",
                "image_url": {
                    "url": "https://img.jpg",
                    "name": "should_be_removed"
                }
            }
        ]
        result = openai_utils.normalize_content_list(content)
        
        assert len(result) == 1
        assert "name" not in result[0]["image_url"]


class TestNormalizeMessageContent:
    """Test normalize_message_content function."""

    def test_string_content_unchanged(self):
        """String content passes through unchanged."""
        result = openai_utils.normalize_message_content("Hello")
        assert result == "Hello"

    def test_list_content_single_text_simplified_to_string(self):
        """List with single text item is simplified to string."""
        content = [
            {"type": "text", "text": "Hello"}
        ]
        result = openai_utils.normalize_message_content(content)
        # Single text item gets simplified to string
        assert result == "Hello"

    def test_a_note_stays_beside_the_text(self):
        """Not simplified to the text alone: the note would be lost."""
        content = [
            {"type": "text", "text": "Hello"},
            {"type": "audio", "audio": {"data": "base64"}}
        ]
        result = openai_utils.normalize_message_content(content)
        assert result[0] == {"type": "text", "text": "Hello"}
        assert "audio input omitted" in result[1]["text"]

    def test_list_content_multiple_items_stays_list(self):
        """List with multiple non-audio items stays as list."""
        content = [
            {"type": "text", "text": "Hello"},
            {"type": "image_url", "image_url": {"url": "https://img.jpg"}}
        ]
        result = openai_utils.normalize_message_content(content)
        assert isinstance(result, list)
        assert len(result) == 2

    def test_none_content_becomes_empty_string(self):
        """None content becomes empty string."""
        result = openai_utils.normalize_message_content(None)
        assert result == ""

    def test_empty_list_becomes_empty_string(self):
        """Empty list becomes empty string."""
        result = openai_utils.normalize_message_content([])
        assert result == ""
