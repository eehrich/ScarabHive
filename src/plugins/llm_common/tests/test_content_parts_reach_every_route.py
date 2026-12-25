"""Every form of a content part through every chat route: it arrives, or a note stands in its place.

A part dropped without a word lets the model answer as if nothing had been attached. The clients are built from a
model entry by their own factories, and the request is built by their own converters; nothing is sent.
"""
from __future__ import annotations

import asyncio
import base64
import functools
import importlib
import io
import json
import os
import re
import sys
import wave
from types import SimpleNamespace

import pytest
from PIL import Image

from agent_system.config.models import LLMModelConfig
from agent_system.llm.models import (
    AudioContent,
    ChatMessage,
    ImageContent,
    ImageSource,
    MultimodalToolContent,
    TextContent,
    TextFileContent,
    VideoContent,
)
from agent_system.utils.multimodal_processor import create_multimodal_message_extended


@functools.cache
def _client(factory: str, provider: str, **keys):
    """One client per route: building it loads certificates."""
    module, _, build = factory.rpartition(".")
    keys = {"model": "some/model", "base_url": "https://api.example.com/v1", **keys}
    config = LLMModelConfig(provider=provider, api_key="test-key", **keys,
                            capabilities={"image_input": True, "audio_input": True, "video_input": True, "tools": True})
    return getattr(importlib.import_module(module), build)(config)


def _openai(messages, **keys):
    client = _client("plugins.llm_openai.provider.build_openai", "openai", **keys)
    return asyncio.run(client._request_body(messages, [], None, False))["messages"]


def _realtime(messages):
    from plugins.llm_openai import realtime_adapter
    client = _client("plugins.llm_openai.provider.build_openai", "openai")
    return realtime_adapter.to_request_input(
        messages, attachment=lambda msg: client._create_multimodal_injection(msg, supports_audio=False))


def _httpx(messages, **keys):
    client = _client("plugins.llm_openai_compat.provider.build_openai_httpx", "openai_httpx", **keys)
    return client._serialize_messages(messages)


def _responses(messages, **keys):
    client = _client("plugins.llm_openai_compat.provider.build_openai_responses", "openai_responses", **keys)
    return client._build_payload(messages, None)["input"]


def _anthropic(messages):
    return _client("plugins.llm_anthropic.provider.build_anthropic", "anthropic", max_tokens=1000).request_body(messages, [])


def _gemini(messages):
    from plugins.llm_gemini.gemini_utils import prepare_messages_for_gemini
    # The tool of _tool_turn is offered: the calls of one that is not are taken out of the history.
    return prepare_messages_for_gemini(messages, [{"type": "function", "function": {"name": "render", "parameters": {}}}])


def _ollama(messages):
    return _client("plugins.llm_ollama.provider.build_ollama", "ollama", ollama_mode="native")._map_messages(messages)


def _coding_cli(messages):
    """What the client hands to the instance, as that one gives it to its CLI."""
    from plugins.coding_cli.media import _prepare_media
    from plugins.llm_coding_cli.conversation import render_with_media
    task, media = render_with_media(messages, allow_images=True, allow_audio=True)
    task, files, _ = _prepare_media(task, media, agy=True, media_id="m1")
    return [task, [(name, base64.b64encode(data).decode()) for name, data in files]]


#: Route -> (its converter, what it carries with a model that sees, hears and watches). The rest leaves a note.
ROUTES = {
    "openai": (_openai, {"image", "image address", "audio"}),
    "openai realtime": (_realtime, {"image", "image address"}),
    "openai_httpx": (_httpx, {"image", "image address", "audio", "video"}),
    "openai_responses": (_responses, {"image", "image address", "audio"}),
    "anthropic": (_anthropic, {"image", "image address"}),
    "gemini": (_gemini, {"image", "audio", "video"}),
    "ollama": (_ollama, {"image"}),
    "coding_cli": (_coding_cli, {"image", "audio"}),
}

def _picture(fmt: str = "PNG") -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (3, 2), "teal").save(out, fmt)
    return out.getvalue()


IMAGE = base64.b64encode(_picture()).decode()
DATA = "QUJD"  # a recording or a film: their bytes say nothing, the name they came under counts
ADDRESS = "https://h.example/file"


def _source(mime: str) -> ImageSource:
    return ImageSource(type="base64", media_type=mime, data=IMAGE if mime.startswith("image/") else DATA)


#: Form -> (what it is, the part as model and as dict).
FORMS = {
    "text": ("text", TextContent(text="WORDS"), {"type": "text", "text": "WORDS"}),
    "input_text": ("text", None, {"type": "input_text", "text": "WORDS"}),
    "output_text": ("text", None, {"type": "output_text", "text": "WORDS"}),
    "text file": ("text", TextFileContent(name="n.txt", content="WORDS"),
                  {"type": "text_file", "name": "n.txt", "content": "WORDS"}),
    "image_url": ("image", ImageContent(type="image_url", image_url={"url": f"data:image/png;base64,{IMAGE}"}),
                  {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{IMAGE}"}}),
    "image source": ("image", ImageContent(source=_source("image/png")),
                     {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": IMAGE}}),
    "image_url address": ("image address", ImageContent(type="image_url", image_url=ADDRESS),
                          {"type": "image_url", "image_url": ADDRESS}),
    "image source address": ("image address", ImageContent(source=ImageSource(type="url", url=ADDRESS)),
                             {"type": "image", "source": {"type": "url", "url": ADDRESS}}),
    "image empty": ("nothing", ImageContent(), {"type": "image"}),
    "image that is none": ("nothing", ImageContent(image_url=f"data:image/png;base64,{DATA}"),
                           {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": DATA}}),
    "image of this machine": ("nothing", ImageContent(image_url="file:///C:/a.png"),
                              {"type": "image_url", "image_url": {"url": "file:///C:/a.png"}}),
    "fields of another type": ("nothing", None, {"type": "image", "media_type": 5, "source": {"data": 7, "media_type": []}}),
    "audio_url": ("audio", AudioContent(audio_url=f"data:audio/mpeg;base64,{DATA}"),
                  {"type": "audio", "audio_url": f"data:audio/mpeg;base64,{DATA}"}),
    "audio source": ("audio", AudioContent(source=_source("audio/mpeg")),
                     {"type": "audio", "source": {"type": "base64", "media_type": "audio/mpeg", "data": DATA}}),
    "input_audio": ("audio", None, {"type": "input_audio", "input_audio": {"data": DATA, "format": "mp3"}}),
    "audio address": ("audio address", AudioContent(audio_url=ADDRESS), {"type": "audio", "audio_url": ADDRESS}),
    "video_url": ("video", VideoContent(video_url=f"data:video/mp4;base64,{DATA}"),
                  {"type": "video", "video_url": f"data:video/mp4;base64,{DATA}"}),
    "video_url of a wire": ("video", None, {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{DATA}"}}),
    "video source": ("video", VideoContent(source=_source("video/mp4")),
                     {"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": DATA}}),
    "hologram": ("nothing", None, {"type": "hologram", "beam": 1}),
    "hologram with data": ("nothing", None, {"type": "hologram", "data": DATA}),
}


def _body(route: str, content: list) -> str:
    message = ChatMessage(role="user", content=[TextContent(text="lead")])
    message.content = content  # behind the validation, as a hook sets it: a dict stays a dict
    return json.dumps(ROUTES[route][0]([message]))


def _has_note(body: str) -> bool:
    return "input omitted" in body or "not passed on" in body


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("form, as_dict", [
    pytest.param(form, as_dict, id=f"{form} {'dict' if as_dict else 'model'}")
    for form, parts in FORMS.items() for as_dict in (False, True) if parts[1 + as_dict] is not None])
def test_a_part_arrives_or_leaves_a_note(route, form, as_dict):
    what, *parts = FORMS[form]

    body = _body(route, [TextContent(text="lead"), parts[as_dict]])

    assert "lead" in body
    if what == "text" or what in ROUTES[route][1]:
        assert (ADDRESS if "address" in what else {"text": "WORDS", "image": IMAGE}.get(what, DATA)) in body
        assert not _has_note(body)
    else:
        assert _has_note(body), "dropped without a word"
        assert not any(sent in body for sent in (DATA, IMAGE, '"hologram"', "file:///")), "it travels all the same"


@pytest.mark.parametrize("route", ROUTES)
def test_of_two_attachments_the_note_names_the_one_that_is_missing(route):
    body = _body(route, [ImageContent(image_url=f"data:image/png;base64,{IMAGE}", name="whole.png"),
                         ImageContent(image_url=f"data:image/png;base64,{DATA}", name="broken.png")])

    assert re.search(r"(input omitted|not passed on)[^]]*broken\.png", body), body
    assert not re.search(r"(input omitted|not passed on)[^]]*whole\.png", body)


@pytest.mark.parametrize("route, blank", [("anthropic", ""), ("anthropic", " \n"), ("gemini", "")])
def test_a_text_without_words_is_no_part(route, blank):
    """The APIs refuse the whole request over an empty one, Anthropic over one of white space too."""
    body = _body(route, [TextContent(text="lead"), TextContent(text=blank)])

    assert "lead" in body and json.dumps({"text": blank})[1:-1] not in body


NATIVE = {
    "file": ({"openai", "openai_httpx"}, {"type": "file", "file": {"file_id": "NATIVE"}}),
    "refusal": ({"openai", "openai_httpx"}, {"type": "refusal", "refusal": "NATIVE"}),
    "input_file": ({"openai_responses"}, {"type": "input_file", "file_id": "NATIVE"}),
    "document": ({"anthropic"}, {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "NATIVE"}}),
    "pdf": ({"anthropic"}, {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": DATA}}),
    "search_result": ({"anthropic"}, {"type": "search_result", "title": "NATIVE", "source": "s", "content": []}),
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("part", NATIVE)
def test_a_part_of_one_wire_goes_out_on_that_one_only(route, part):
    """Elsewhere the whole request would be refused over a type the API does not know."""
    routes, item = NATIVE[part]

    body = _body(route, [TextContent(text="lead"), item])

    assert (json.dumps(item) in body) == (route in routes)
    taken = route in routes or (part, route) == ("pdf", "gemini")  # inline data, as every file goes there
    assert _has_note(body) != taken and (taken or not any(sent in body for sent in ("NATIVE", DATA)))


#: The routes that mark what the provider caches, as an entry asks for it.
MARKED = {"prompt_cache_marker_style": "anthropic", "prompt_cache_mode": "multi_turn", "prompt_cache_ttl": "long"}
MARKING_ROUTES = {
    "anthropic": lambda messages: _client(
        "plugins.llm_anthropic.provider.build_anthropic", "anthropic", max_tokens=1000, prompt_cache_mode="multi_turn",
        prompt_cache_ttl="long").request_body(messages, []),
    "openai_httpx": lambda messages: asyncio.run(_client(
        "plugins.llm_openai_compat.provider.build_openai_httpx", "openai_httpx", **MARKED)._request_body(
            messages, None, None, False)),
    "openai_responses": lambda messages: _client(
        "plugins.llm_openai_compat.provider.build_openai_responses", "openai_responses", **MARKED)._build_payload(messages, None),
}


@pytest.mark.parametrize("block", [
    {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "D"}},
    {"type": "tool_result", "tool_use_id": "t", "content": "r"}, {"type": "file", "file": {"file_id": "f"}},
    {"type": "input_file", "file_id": "f"}], ids=lambda block: block["type"])
@pytest.mark.parametrize("marked", [True, False], ids=["marked", "plain"])
@pytest.mark.parametrize("route", MARKING_ROUTES)
def test_a_request_leaves_the_session_as_it_was(route, block, marked):
    """Its cache markers belong to one request; in the session they would pile up, and the caller's own get lost."""
    own = {"cache_control": {"type": "ephemeral"}} if marked else {}
    messages = [ChatMessage(role="system", content="S"),
                ChatMessage(role="user", content=[{**block, **own} for _ in range(6)])]
    before = [message.model_dump() for message in messages]

    body = json.dumps(MARKING_ROUTES[route](messages))

    assert '"cache_control"' in body, "fixture: nothing is marked"
    assert [message.model_dump() for message in messages] == before
    # Four are the most Anthropic takes. A gateway's Responses API reads the one at the top of the body alone.
    assert body.count('"cache_control"') <= 4 or route == "openai_responses"


def test_a_video_goes_to_a_router_in_the_form_routers_document():
    message = ChatMessage(role="user", content=[VideoContent(source=_source("video/mp4")), VideoContent(video_url=ADDRESS)])

    [sent] = _httpx([message])

    assert sent["content"] == [{"type": "video_url", "video_url": {"url": url}}
                               for url in (f"data:video/mp4;base64,{DATA}", ADDRESS)]


@pytest.mark.parametrize("route", ROUTES)
def test_the_files_of_an_upload_reach_the_wire(route, tmp_path):
    """The message as the attachment code builds it."""
    image, recording, notes = tmp_path / "i.png", tmp_path / "r.wav", tmp_path / "notes.txt"
    Image.new("RGB", (8, 8), "red").save(image)
    with wave.open(str(recording), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes(b"\0\0" * 80)
    notes.write_text("THE FILE'S WORDS", encoding="utf-8")
    message = create_multimodal_message_extended("THE QUESTION", [image], [recording], [notes])
    convert, carries = ROUTES[route]

    body = json.dumps(convert([message]))

    assert "THE QUESTION" in body and "THE FILE'S WORDS" in body
    assert "iVBORw0KGgo" in body, "the image is missing"
    assert ("UklGR" in body) == ("audio" in carries)
    assert _has_note(body) == ("audio" not in carries)


@pytest.mark.parametrize("route", ROUTES)
def test_a_system_message_given_as_parts_keeps_its_text(route):
    system = ChatMessage(role="system", content=[{"type": "text", "text": "THE RULES"}])

    assert "THE RULES" in json.dumps(ROUTES[route][0]([system, ChatMessage(role="user", content="hi")]))


def _tool_turn(*files) -> list:
    """A call and its result, which hands back the files."""
    return [ChatMessage(role="user", content="render it"),
            ChatMessage(role="assistant", content="", tool_calls=[
                {"id": "c1", "type": "function", "function": {"name": "render", "arguments": "{}"}}]),
            ChatMessage(role="tool", name="render", tool_call_id="c1", content='{"status": "rendered"}',
                        multimodal_content=list(files))]


@pytest.mark.parametrize("route", ROUTES)
def test_a_tool_result_given_as_parts_keeps_its_words_and_its_picture(route):
    """Where a tool result is text on the wire, the picture is at least named."""
    call = _tool_turn()
    call[-1].content = [TextContent(text="THE RESULT"),
                        ImageContent(type="image_url", image_url={"url": f"data:image/png;base64,{IMAGE}"})]

    body = json.dumps(ROUTES[route][0](call))

    assert "THE RESULT" in body and "text='THE RESULT'" not in body, "the words, not the repr of the part"
    assert IMAGE in body or "[image]" in body


@pytest.mark.parametrize("as_dict", [False, True], ids=["models", "dicts"])
@pytest.mark.parametrize("convert", [_openai, _httpx], ids=["openai", "openai_httpx"])
def test_chat_completions_shows_the_media_of_a_tool_result_behind_all_results(convert, as_dict):
    """A tool message of that wire is text, and between two results of parallel calls no other message may stand."""
    if as_dict and convert is _openai:
        pytest.skip("this client takes messages only")
    results = [ChatMessage(role="tool", name=name, tool_call_id=name, content=content) for name, content in (
        ("draw", [TextContent(text="DRAWN"), ImageContent(image_url=f"data:image/png;base64,{IMAGE}")]),
        ("count", [TextContent(text="1"), TextContent(text="2")]))]
    messages = [ChatMessage(role="user", content="go"), ChatMessage(role="assistant", content="", tool_calls=[
        {"id": name, "type": "function", "function": {"name": name, "arguments": "{}"}} for name in ("draw", "count")]), *results]

    sent = convert([message.model_dump() for message in messages] if as_dict else messages)

    assert [message["role"] for message in sent] == ["user", "assistant", "tool", "tool", "user"]
    assert (sent[2]["content"], sent[3]["content"]) == ("DRAWN\n[image]", "1\n2")
    assert "draw" in sent[4]["content"][0]["text"]
    assert sent[4]["content"][1:] == [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{IMAGE}"}}]


@pytest.mark.parametrize("route", ROUTES)
def test_the_model_reads_why_a_tools_picture_is_missing(route, tmp_path):
    """The tool said "rendered": without the reason the model describes a picture it never saw."""
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"FORM\x00\x00JFILBMBMHD" + b"\x00" * 64)

    body = json.dumps(ROUTES[route][0](_tool_turn(
        MultimodalToolContent(type="image", path=str(broken), mime_type="image/png"))))

    assert "rendered" in body
    assert "broken.png" in body and "no image a model can view" in body


FLAC = b"fLaC\x00\x00\x00\x22" + b"\0" * 34


@pytest.fixture
def conversions(monkeypatch):
    """pydub as it is with ffmpeg installed; every conversion is written down."""
    runs: list = []

    class AudioSegment:
        @classmethod
        def from_file(cls, file, format=None):
            runs.append(format)
            return cls()

        def export(self, out, format, bitrate=None):
            out.write(b"ID3 converted")

    from collections import OrderedDict
    monkeypatch.setitem(sys.modules, "pydub", SimpleNamespace(AudioSegment=AudioSegment))
    monkeypatch.setattr("agent_system.utils.multimodal_media._FROZEN", OrderedDict())
    monkeypatch.setattr("agent_system.utils.multimodal_media._frozen_size", 0)
    return runs


@pytest.mark.parametrize("from_a_tool", [True, False], ids=["tool", "upload"])
@pytest.mark.parametrize("route, converted", [
    ("openai", True), ("openai_httpx", True), ("openai_responses", True), ("gemini", False), ("anthropic", None),
    ("ollama", None), ("openai realtime", None)])
def test_a_recording_is_converted_only_for_a_route_that_needs_it(route, converted, from_a_tool, tmp_path, conversions):
    """Gemini takes FLAC as it is; where only a note goes out (None) there is nothing to convert either."""
    recording = tmp_path / "talk.flac"
    recording.write_bytes(FLAC)
    messages = (_tool_turn(MultimodalToolContent(type="audio", path=str(recording), mime_type="audio/flac"))
                if from_a_tool else
                [ChatMessage(role="user", content=[AudioContent(
                    audio_url=f"data:audio/flac;base64,{base64.b64encode(FLAC).decode()}")])])

    body = json.dumps(ROUTES[route][0](messages))

    assert conversions == (["flac"] if converted else [])
    assert (base64.b64encode(b"ID3 converted").decode() in body) == bool(converted)
    assert (base64.b64encode(FLAC).decode() in body) == (converted is False)
    if converted is False:
        assert '"audio/flac"' in body


@pytest.mark.parametrize("from_a_tool", [True, False], ids=["tool", "upload"])
@pytest.mark.parametrize("base_url, arrives", [
    ("https://api.openai.com/v1", False), (None, False), ("https://router.example/v1", True)])
@pytest.mark.parametrize("convert", [_openai, _httpx, _responses], ids=["openai", "openai_httpx", "openai_responses"])
def test_audio_that_does_not_convert_goes_to_routers_only(convert, base_url, arrives, from_a_tool, tmp_path, conversions, monkeypatch):
    """OpenAI refuses the whole request over anything but WAV and MP3; a router may know more formats."""
    if base_url is None and convert is _responses:
        pytest.skip("without an address this route goes to a router")
    monkeypatch.setitem(sys.modules, "pydub", SimpleNamespace())  # as without ffmpeg: nothing converts
    recording = tmp_path / "talk.flac"
    recording.write_bytes(FLAC)
    encoded = base64.b64encode(FLAC).decode()
    messages = (_tool_turn(MultimodalToolContent(type="audio", path=str(recording), mime_type="audio/flac"))
                if from_a_tool else
                [ChatMessage(role="user", content=[AudioContent(audio_url=f"data:audio/flac;base64,{encoded}")])])

    body = json.dumps(convert(messages, base_url=base_url))

    assert (encoded in body, "could not be converted" in body) == (arrives, not arrives)


CLAUDE_LIMIT = 5 * 1024 * 1024
BY_NAME = {"model": "anthropic/claude-some-1"}
CLAUDE_ROUTES = {
    "anthropic": _anthropic,
    "openai_httpx": functools.partial(_httpx, prompt_cache_marker_style="anthropic"),
    "openai_responses": functools.partial(_responses, prompt_cache_marker_style="anthropic"),
    "openai by name": functools.partial(_openai, **BY_NAME),
    "openai_httpx by name": functools.partial(_httpx, **BY_NAME),
    "openai_responses by name": functools.partial(_responses, **BY_NAME),
}


@pytest.fixture(scope="module")
def six_megabytes(tmp_path_factory):
    path = tmp_path_factory.mktemp("shots") / "shot.png"
    Image.frombytes("RGB", (1250, 1250), os.urandom(1250 * 1250 * 3)).save(path)
    assert path.stat().st_size * 4 / 3 > CLAUDE_LIMIT, "fixture: the image is within the limit"
    return path


@pytest.mark.parametrize("from_a_tool", [True, False], ids=["tool", "upload"])
@pytest.mark.parametrize("route", CLAUDE_ROUTES)
def test_no_image_over_claudes_limit_goes_out(route, from_a_tool, six_megabytes):
    """Refused, it would end the session: it is in the history of every later request."""
    messages = (_tool_turn(MultimodalToolContent(type="image", path=str(six_megabytes), mime_type="image/png"))
                if from_a_tool else [create_multimodal_message_extended("look", [six_megabytes])])

    body = json.dumps(CLAUDE_ROUTES[route](messages))

    [payload] = [found for found in re.findall(r"[A-Za-z0-9+/=]{1000,}", body)]
    assert len(payload) <= CLAUDE_LIMIT
    assert Image.open(io.BytesIO(base64.b64decode(payload))).format == "JPEG"
    assert "1250x1250 pixels sent as" in body


@pytest.mark.parametrize("from_a_tool", [True, False], ids=["tool", "message"])
@pytest.mark.parametrize("route", ["gemini", "openai_httpx", "anthropic"])
def test_a_phones_picture_goes_to_the_route_that_takes_it(route, from_a_tool, tmp_path):
    """Under the type of its bytes, whatever name it came with."""
    heic = b"\0\0\0\x18ftypheic\0\0\0\0mif1heic" + b"\0" * 40
    payload = base64.b64encode(heic).decode()
    (tmp_path / "shot.bin").write_bytes(heic)

    body = (json.dumps(ROUTES[route][0](_tool_turn(
                MultimodalToolContent(type="image", path=str(tmp_path / "shot.bin"), mime_type="image/jpeg"))))
            if from_a_tool else _body(route, [ImageContent(image_url=f"data:image/jpeg;base64,{payload}")]))

    assert (payload in body) == ('"image/heic"' in body) == (route == "gemini")
    assert ("no image a model can view" in body) == (route != "gemini")


@pytest.mark.parametrize("from_a_tool", [True, False], ids=["tool", "upload"])
@pytest.mark.parametrize("route", CLAUDE_ROUTES)
def test_a_wide_screenshot_goes_out_as_claude_takes_it_among_many(route, from_a_tool, tmp_path):
    """Behind more than 20 images each of them may have 3000 pixels a side: a longer session would be refused."""
    shot = tmp_path / "shot.png"
    Image.new("RGB", (4000, 400), "navy").save(shot)
    messages = (_tool_turn(MultimodalToolContent(type="image", path=str(shot), mime_type="image/png"))
                if from_a_tool else [create_multimodal_message_extended("look", [shot])])

    body = json.dumps(CLAUDE_ROUTES[route](messages))

    [payload] = re.findall(r"[A-Za-z0-9+/=]{1000,}", body)
    assert Image.open(io.BytesIO(base64.b64decode(payload))).size == (3000, 300)
    assert "4000x400 pixels sent as 3000x300" in body


def test_a_model_without_that_limit_gets_the_image_as_it_is(six_megabytes):
    body = json.dumps(_httpx([create_multimodal_message_extended("look", [six_megabytes])]))
    assert base64.b64encode(six_megabytes.read_bytes()).decode() in body


@pytest.mark.parametrize("factory,provider,convert", [
    ("plugins.llm_openai.provider.build_openai", "openai",
     lambda c, m: asyncio.run(c._request_body(m, [], None, False))["messages"]),
    ("plugins.llm_openai_compat.provider.build_openai_httpx", "openai_httpx",
     lambda c, m: c._serialize_messages(m)),
    ("plugins.llm_openai_compat.provider.build_openai_responses", "openai_responses",
     lambda c, m: c._build_payload(m, None)["input"]),
    ("plugins.llm_anthropic.provider.build_anthropic", "anthropic",
     lambda c, m: c.request_body(m, [])),
    ("plugins.llm_ollama.provider.build_ollama", "ollama",
     lambda c, m: c._map_messages(m)),
], ids=["openai", "openai_httpx", "openai_responses", "anthropic", "ollama"])
def test_text_only_model_omits_message_images_with_note(factory, provider, convert):
    module, _, build = factory.rpartition(".")
    extra = {"max_tokens": 1000} if provider == "anthropic" else ({"ollama_mode": "native"} if provider == "ollama" else {})
    config = LLMModelConfig(
        provider=provider, api_key="test-key", model="text-only",
        base_url="https://api.example.com/v1",
        capabilities={"image_input": False, "audio_input": False, "video_input": False, "tools": True},
        **extra,
    )
    client = getattr(importlib.import_module(module), build)(config)
    img_b64 = base64.b64encode(_picture("PNG")).decode()
    msg = ChatMessage(role="user", content=[
        TextContent(text="describe"),
        ImageContent(source=ImageSource(type="base64", media_type="image/png", data=img_b64)),
    ])
    body = json.dumps(convert(client, [msg]))
    assert img_b64 not in body and "image" in body.lower() and ("no image" in body.lower() or "image_input" in body.lower())


def test_chat_completions_answer_preserves_empty_dict_arguments():
    from plugins.llm_common.chat_completions import ChatCompletionsAnswer

    ans = ChatCompletionsAnswer("openai", "m")
    ans.take({"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "ping", "arguments": {}}},
    ]}, "finish_reason": "tool_calls"}]})
    out = ans.result()
    assert out["assistant"]["tool_calls"][0]["function"]["arguments"] == "{}"


async def test_request_report_masks_password_in_url():
    from plugins.llm_common.request_end import RequestReport

    seen = []

    class DummyClient:
        model = "m"

        async def _notify_pre_request(self, info):
            seen.append(info["url"])

        async def _notify_post_response(self, info):
            seen.append(info["url"])

    async with RequestReport(DummyClient(), "ollama", is_streaming=False) as report:
        await report.start("https://alice:topsecret@ollama.internal:11434/api/chat", {})
    assert seen and all("topsecret" not in u and "ollama.internal" in u for u in seen)


@pytest.mark.parametrize("reason, arguments", [("tool_calls", "{}"), ("stop", "{}"), ("length", ""), (None, "")])
def test_a_call_without_arguments_is_whole_only_where_the_answer_ended(reason, arguments):
    """Some servers send no arguments for a tool without parameters; cut off, the same text is half a call."""
    from plugins.llm_common.chat_completions import ChatCompletionsAnswer

    answer = ChatCompletionsAnswer("openai", "m")
    answer.take({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "c1", "type": "function", "function": {"name": "ping", "arguments": ""}}]}}]})
    answer.take({"choices": [{"delta": {}, "finish_reason": reason}]})
    assert answer.result()["assistant"]["tool_calls"][0]["function"]["arguments"] == arguments


@pytest.mark.parametrize("factory, extra", [
    ("plugins.llm_openai_compat.provider.build_openai_httpx", {"provider": "openai_httpx"}),
    ("plugins.llm_ollama.provider.build_ollama", {"provider": "ollama", "ollama_mode": "openai_compat"}),
], ids=["httpx", "ollama"])
def test_a_model_that_declares_nothing_is_sent_the_image(factory, extra):
    module, _, build = factory.rpartition(".")
    client = getattr(importlib.import_module(module), build)(LLMModelConfig(
        api_key="test-key", model="undeclared", base_url="https://api.example.com/v1", **extra))
    data = base64.b64encode(_picture("PNG")).decode()
    message = ChatMessage(role="user", content=[
        ImageContent(source=ImageSource(type="base64", media_type="image/png", data=data))])
    body = (client._serialize_messages([message]) if hasattr(client, "_serialize_messages")
            else asyncio.run(client._request_body([message], [], None, False)))
    assert data in json.dumps(body)
