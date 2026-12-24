"""What the SDK client sends: the bodies and headers a local server got."""
import json

import pytest
from PIL import Image

from agent_system.config.models import LLMModelConfig, ModelCapabilitiesConfig
from agent_system.llm.cache_key import CACHE_BP_SENTINEL
from agent_system.llm.models import ChatMessage, MultimodalToolContent
from plugins.llm_common.tests.llm_upstream import Upstream, ask, status
from plugins.llm_openai.openai_client import OpenAIAsyncClient
from plugins.llm_openai.provider import build_openai

ANSWER = status(200, json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
    {"index": 0, "message": {"role": "assistant", "content": "da"}, "finish_reason": "stop"}]}))
HI = [ChatMessage(role="user", content="hi")]
PIXEL = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSu"
         "QmCC")


async def sent(messages, tools=(), streaming=False, **options) -> dict:
    """The body of one request."""
    async with Upstream(ANSWER) as upstream:
        client = OpenAIAsyncClient(model="m", api_key="k", base_url=f"{upstream.url}/v1", max_attempts=1, **options)
        await ask(client, streaming, messages, tools)
    [body] = upstream.bodies
    return body


# ------------------------------------------------------------------ messages

async def test_a_turn_with_tools_goes_out_with_the_api_s_fields_only():
    call = {"id": "c1", "type": "function", "function": {"name": "read", "arguments": '{"a": 1}'},
            "extra_content": {"google": {"thought_signature": "another model's"}}}
    history = [
        ChatMessage(role="system", content="Be brief."),
        ChatMessage(role="user", content="read it", injected_by="a_plugin"),
        ChatMessage(role="assistant", content="", tool_calls=[call], reasoning_content="hm", reasoning_model="other",
                    reasoning_details=[{"type": "reasoning.text", "text": "hm"}]),
        ChatMessage(role="tool", name="read", tool_call_id="c1", content="text"),
    ]

    assert (await sent(history))["messages"] == [
        {"role": "system", "content": "Be brief."}, {"role": "user", "content": "read it"},
        {"role": "assistant", "content": "", "tool_calls": [
            {key: value for key, value in call.items() if key != "extra_content"}]},
        {"role": "tool", "name": "read", "tool_call_id": "c1", "content": "text"}]
    assert "extra_content" in history[2].tool_calls[0], "the stored call was changed"


@pytest.mark.parametrize("content, expected", [
    (f"rules{CACHE_BP_SENTINEL}today", "rulestoday"),
    ([{"type": "text", "text": f"rules{CACHE_BP_SENTINEL}today"}], [{"type": "text", "text": "rulestoday"}]),
], ids=["text", "parts"])
async def test_the_mark_of_a_cache_breakpoint_is_not_sent(content, expected):
    [system, _] = (await sent([ChatMessage(role="system", content=content), *HI]))["messages"]

    assert system["content"] == expected


async def test_images_go_and_a_note_stands_for_what_the_api_does_not_take():
    content = [{"type": "text", "text": "What is it?"}, {"type": "image_url", "image_url": {"url": PIXEL}},
               {"type": "video", "video_url": "data:video/mp4;base64,AAAA"}]
    [message] = (await sent([ChatMessage(role="user", content=content)]))["messages"]

    *shown, note = message["content"]
    assert shown == content[:2]
    assert note["type"] == "text" and "video input omitted" in note["text"] and "AAAA" not in note["text"]


async def test_a_message_without_parts_is_an_empty_text():
    """The API refuses an empty list of parts."""
    [message, _] = (await sent([ChatMessage(role="user", content=[]), *HI]))["messages"]

    assert message["content"] == ""


@pytest.mark.parametrize("hears", [True, False], ids=["hears", "does not hear"])
async def test_a_recording_goes_to_a_model_that_hears(hears):
    recording = {"type": "audio", "audio_url": "data:audio/mpeg;base64,SUQz", "media_type": "audio/mpeg"}
    [message] = (await sent([ChatMessage(role="user", content=[recording])],
                            capabilities=ModelCapabilitiesConfig(audio_input=hears)))["messages"]

    [part] = message["content"]
    if hears:
        assert part == {"type": "input_audio", "input_audio": {"data": "SUQz", "format": "mp3"}}
    else:
        assert part["type"] == "text" and "audio input omitted" in part["text"]


async def test_an_image_in_a_tool_s_answer_follows_it_as_a_user_message():
    calls = [{"id": "a", "type": "function", "function": {"name": "render", "arguments": "{}"}}]
    answer = [{"type": "text", "text": "done"}, {"type": "image_url", "image_url": {"url": PIXEL}}]
    messages = (await sent([*HI, ChatMessage(role="assistant", content="", tool_calls=calls),
                            ChatMessage(role="tool", name="render", tool_call_id="a", content=answer)],
                           capabilities=ModelCapabilitiesConfig(image_input=True)))["messages"]

    assert [message["role"] for message in messages] == ["user", "assistant", "tool", "user"]
    assert isinstance(messages[2]["content"], str) and "done" in messages[2]["content"]
    assert {"type": "image_url", "image_url": {"url": PIXEL}} in messages[3]["content"]


async def test_the_name_of_a_speaker_goes_out():
    [message] = (await sent([ChatMessage(role="user", name="Ada", content="hi")]))["messages"]

    assert message == {"role": "user", "name": "Ada", "content": "hi"}


@pytest.mark.parametrize("sees", [True, False], ids=["sees", "does not see"])
async def test_what_tools_return_beside_their_text_follows_the_last_of_them(sees, tmp_path):
    image = tmp_path / "render.png"
    Image.new("RGB", (4, 4), (255, 0, 0)).save(image)
    calls = [{"id": name, "type": "function", "function": {"name": "render", "arguments": "{}"}} for name in "ab"]
    media = [MultimodalToolContent(type="image", path=str(image), mime_type="image/png")]
    history = [*HI, ChatMessage(role="assistant", content="", tool_calls=calls),
               ChatMessage(role="tool", name="render", tool_call_id="a", content="done", multimodal_content=media),
               ChatMessage(role="tool", name="render", tool_call_id="b", content="done")]
    messages = (await sent(history, capabilities=ModelCapabilitiesConfig(image_input=sees)))["messages"]

    assert [message["role"] for message in messages] == ["user", "assistant", "tool", "tool", "user"]
    assert not any("multimodal_content" in message for message in messages)
    shown = [part["image_url"]["url"] for part in messages[-1]["content"] if isinstance(part, dict)
             and part["type"] == "image_url"]
    assert [url.split(",")[0] for url in shown] == (["data:image/png;base64"] if sees else [])
    if not sees:
        assert "render" in messages[-1]["content"], "the model is not told that there was an image"


# ------------------------------------------------------------------ the rest of the body

@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "whole"])
async def test_the_fields_of_a_request(streaming):
    tool = {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {}}}}
    body = await sent(HI, [tool], streaming, max_tokens=100, default_extra={"temperature": 0.3})

    assert body == {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": [tool],
                    "tool_choice": "auto", "temperature": 0.3, "max_tokens": 100,
                    **({"stream": True, "stream_options": {"include_usage": True}} if streaming else {})}


async def test_a_request_without_tools_says_nothing_of_them():
    assert (await sent(HI)) == {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


async def test_a_flat_tool_is_put_in_the_api_s_form_and_one_without_a_name_left_out():
    flat = {"type": "function", "name": "read", "description": "Reads.", "parameters": {"type": "object"}}
    body = await sent(HI, [flat, {"type": "function", "function": {"name": ""}}, {"type": "function"}, "read"])

    assert body["tools"] == [{"type": "function", "function": {
        "name": "read", "description": "Reads.", "parameters": {"type": "object"}}}]


@pytest.mark.parametrize("base_url, name", [
    (None, "max_completion_tokens"), ("https://api.openai.com/v1", "max_completion_tokens"),
    ("http://localhost:1/v1", "max_tokens")])
async def test_the_output_cap_has_the_name_the_endpoint_knows(base_url, name):
    client = OpenAIAsyncClient(model="m", api_key="k", base_url=base_url, max_tokens=100)
    body = await client._request_body(HI, [], None, False)

    assert {key: value for key, value in body.items() if key.startswith("max")} == {name: 100}


# ------------------------------------------------------------------ the entry

async def test_the_organisation_of_the_environment_goes_to_openai_only(monkeypatch):
    monkeypatch.setenv("OPENAI_ORG_ID", "org-1")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-1")
    async with Upstream(ANSWER) as upstream:
        await OpenAIAsyncClient(model="m", api_key="k", base_url=upstream.url).chat(HI)
    [headers] = upstream.headers
    assert headers["authorization"] == "Bearer k"
    assert "openai-organization" not in headers and "openai-project" not in headers

    own = OpenAIAsyncClient(model="m", api_key="k")._client
    assert own.default_headers["OpenAI-Organization"] == "org-1" and own.default_headers["OpenAI-Project"] == "proj-1"


async def test_a_model_entry_reaches_the_request():
    async with Upstream(ANSWER) as upstream:
        client = build_openai(LLMModelConfig(provider="openai", model="m", api_key="k", base_url=upstream.url,
                                             temperature=0.2, max_tokens=50, request_timeout=33))
        await client.chat(HI)
        await client.close()
    [body] = upstream.bodies
    assert (body["temperature"], body["max_tokens"]) == (0.2, 50) and client._client.timeout == 33.0
    assert client._read_timeout == 33.0


async def test_the_tls_setting_of_the_app_reaches_the_connection():
    import ssl

    client = build_openai(LLMModelConfig(provider="openai", model="m", api_key="k"), ssl_verify=False)

    assert client._client._client._transport._pool._ssl_context.verify_mode == ssl.CERT_NONE


def test_an_entry_for_the_assistants_api_is_refused():
    client = OpenAIAsyncClient(model="m", api_key="k",
                               capabilities=ModelCapabilitiesConfig(default_api_type="assistants"))
    with pytest.raises(NotImplementedError, match="Assistants API"):
        client.get_api_type()
