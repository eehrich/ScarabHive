"""What tools answer and the images of a message in Gemini's shape: a functionResponse holds an object."""
import base64
import io

import pytest
from PIL import Image

from agent_system.config.models import LLMModelConfig
from agent_system.llm.models import ChatMessage
from plugins.llm_gemini.gemini_sdk_convert import sdk_request
from plugins.llm_gemini.gemini_utils import function_response_body
from plugins.llm_gemini.provider import build_gemini_sdk


@pytest.mark.parametrize("content,expected", [
    ('{"a": 1}', {"a": 1}),
    ('[{"id": 1}]', {"result": [{"id": 1}]}),
    ('"a\\nb"', {"result": "a\nb"}),
    ("true", {"result": True}),
    # a number is a guess: a version, a commit
    ("3.10", {"result": "3.10"}),
    ("6021e97", {"result": "6021e97"}),
    ('{"error": true, "message": null, "exit_code": 1}', {"error": True, "message": None, "exit_code": 1}),
    ("[Tool:x ref:y]", {"result": "[Tool:x ref:y]"}),
    ([{"type": "text", "text": "hi"}], {"result": "hi"}),
    (None, {}),
    # what Python reads and no request can carry
    ('{"loss": NaN}', {"result": '{"loss": NaN}'}),
    ('{"text": "\\ud83d"}', {"result": '{"text": "\\ud83d"}'}),
    pytest.param("[" * 30_000, {"result": "[" * 30_000}, id="nested too deeply"),
])
def test_function_response_body_is_always_an_object(content, expected):
    assert function_response_body(content) == expected


def _contents(messages):
    client = build_gemini_sdk(LLMModelConfig(provider="gemini_sdk", model="gemini-x", api_key="k"))
    tools = [{"type": "function", "function": {"name": name, "parameters": {}}} for name in ("f", "g", "t")]
    contents, _ = sdk_request(client.request_body([ChatMessage.model_validate(message) for message in messages], tools))
    return contents


def test_a_tools_list_is_wrapped():
    contents = _contents([
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
        {"role": "tool", "name": "t", "tool_call_id": "c", "content": "[1, 2]"}])
    assert contents[2].parts[0].function_response.response == {"result": [1, 2]}


def _picture(kind: str) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (2, 2)).save(out, kind)
    return out.getvalue()


def test_an_image_given_as_its_source_is_sent():
    picture = _picture("PNG")
    contents = _contents([{"role": "user", "content": [
        {"type": "text", "text": "look"},
        {"type": "image", "image_url": None,
         "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(picture).decode()}},
    ]}])
    blob = contents[0].parts[1].inline_data
    assert blob.mime_type == "image/png" and blob.data == picture


def test_an_image_given_as_a_data_url_is_sent():
    picture = base64.b64encode(_picture("JPEG")).decode()
    contents = _contents([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{picture}"}}]}])
    assert contents[0].parts[0].inline_data.mime_type == "image/jpeg"


def test_media_that_cannot_be_read_is_named_in_the_answer(tmp_path):
    _, _, answer = _contents([
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
        {"role": "tool", "name": "t", "tool_call_id": "c", "content": "shot taken", "multimodal_content": [
            {"type": "image", "path": str(tmp_path / "gone.png"), "mime_type": "image/png"}]}])
    [part] = answer.parts
    response = part.function_response.response
    assert response["result"] == "shot taken" and "gone.png" in str(response["media_not_shown"])


def test_the_answers_of_parallel_calls_share_one_block():
    contents = _contents([
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [{"type": "text", "text": "calling"}], "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
            {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}}]},
        {"role": "tool", "name": "f", "tool_call_id": "a", "content": "1"},
        {"role": "tool", "name": "g", "tool_call_id": "b", "content": "2"},
    ])
    assert [c.role for c in contents] == ["user", "model", "tool"]
    tool_block = contents[-1]
    assert [p.function_response.name for p in tool_block.parts] == ["f", "g"]
    assert contents[1].parts[0].text == "calling"
