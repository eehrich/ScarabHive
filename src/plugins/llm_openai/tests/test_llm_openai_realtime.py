"""The realtime path against a WebSocket server on 127.0.0.1 that plays the events of the GA API."""
from __future__ import annotations

import asyncio
import json
import ssl
import threading
import wave

import httpx
import pytest
import websockets
from PIL import Image
from websockets.datastructures import Headers
from websockets.http11 import Response

from agent_system.config.models import ModelCapabilitiesConfig
from agent_system.core.cancellation import CancellationToken
from agent_system.llm.models import (
    ChatMessage, LLMConnectionError, LLMRateLimitError, LLMServerError, MultimodalToolContent,
)
from plugins.llm_common.tests.llm_upstream import Hooks, ask
from plugins.llm_openai import openai_realtime, realtime_adapter
from plugins.llm_openai.openai_client import OpenAIAsyncClient
from plugins.llm_openai.realtime_session import realtime_url

HI = [ChatMessage(role="user", content="hi")]
STREAMING = pytest.mark.parametrize("streaming", [True, False], ids=["stream", "whole"])
USAGE = {"total_tokens": 80, "input_tokens": 60, "output_tokens": 20,
         "input_token_details": {"text_tokens": 60, "audio_tokens": 0, "image_tokens": 0, "cached_tokens": 32},
         "output_token_details": {"text_tokens": 20, "audio_tokens": 0}}
CHAT_USAGE = {"prompt_tokens": 60, "completion_tokens": 20, "total_tokens": 80,
              "prompt_tokens_details": {"cached_tokens": 32}}


def message(*content) -> dict:
    return {"id": "i1", "type": "message", "role": "assistant", "content": list(content)}


def text(value: str) -> dict:
    return {"type": "output_text", "text": value}


def done(*output, status="completed", **details) -> dict:
    return {"type": "response.done", "response": {"status": status, "usage": USAGE, "output": list(output),
                                                  **({"status_details": details} if details else {})}}


def error(**fields) -> dict:
    return {"type": "error", "error": fields}


HEL_LO = [{"type": "response.created"},
          {"type": "response.output_text.delta", "delta": "Hel"}, {"type": "response.output_text.delta", "delta": "lo"}]
TEXT_ANSWER = [*HEL_LO, done(message(text("Hello")))]

ARGUMENTS = '{"city": "Paris"}'
CALL = {"id": "i2", "type": "function_call", "name": "get_weather", "call_id": "call_1"}
TOOL_CALL = [
    {"type": "response.output_item.added", "item": {**CALL, "arguments": ""}},
    {"type": "response.function_call_arguments.delta", "call_id": "call_1", "delta": ARGUMENTS[:8]},
    {"type": "response.function_call_arguments.delta", "call_id": "call_1", "delta": ARGUMENTS[8:]},
    done({**CALL, "arguments": ARGUMENTS}),
]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {
    "type": "object", "additionalProperties": False, "properties": {"city": {"type": "string"}}}}}]


class Server:
    """Plays one script per connection, the last one repeated: a list of events after the request, or a refusal.

    *then* the connection is "close"d or left to "hang"; *greeting* is the first event.
    """

    def __init__(self, *scripts, then="hang", greeting=None) -> None:
        self.scripts = list(scripts)
        self.then = then
        self.greeting = greeting or {"type": "session.created", "session": {"type": "realtime"}}
        self.hits = 0
        self.paths: list[str] = []
        self.headers: list = []
        self.got: list[dict] = []
        self.client_closed = asyncio.Event()

    async def __aenter__(self) -> "Server":
        self._server = await websockets.serve(self._play, "127.0.0.1", 0, process_request=self._handshake)
        self.url = f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}/v1"
        return self

    async def __aexit__(self, *exc) -> None:
        self._server.close()

    @property
    def request(self) -> dict:
        [event] = [event for event in self.got if event["type"] == "response.create"]
        return event["response"]

    def _handshake(self, connection, request):
        self.script = self.scripts[min(self.hits, len(self.scripts) - 1)]
        self.hits += 1
        self.paths.append(request.path)
        self.headers.append(request.headers)
        return self.script if isinstance(self.script, Response) else None

    async def _play(self, connection) -> None:
        script = self.script
        try:
            await connection.send(json.dumps(self.greeting))
            while self.greeting["type"] == "session.created":
                self.got.append(json.loads(await connection.recv()))
                if self.got[-1]["type"] == "response.create":
                    break
            for event in script:
                await connection.send(event if isinstance(event, str) else json.dumps(event))
            if self.then == "hang":
                await connection.wait_closed()
        except websockets.ConnectionClosed:
            pass
        finally:
            if connection.close_code is not None:
                self.client_closed.set()


def refused(status: int, body: str, **headers) -> Response:
    return Response(status, "No", Headers({name.replace("_", "-"): value for name, value in headers.items()}),
                    body.encode())


def client_for(server: Server, *, attempts: int = 1, timeout: float = 5.0, **options) -> OpenAIAsyncClient:
    return OpenAIAsyncClient(
        model="gpt-realtime-mini", api_key="sk-test", base_url=server.url, timeout=timeout, max_attempts=attempts,
        base_backoff=0, min_backoff=0, capabilities=ModelCapabilitiesConfig(
            default_api_type="realtime", tools=True, image_input=True, audio_input=True), **options)


# ------------------------------------------------------------------ the request

async def test_the_request_is_one_response_with_the_whole_history():
    history = [
        ChatMessage(role="system", content="Be terse."),
        ChatMessage(role="user", content="weather?"),
        ChatMessage(role="assistant", content="Checking.", tool_calls=[
            {"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]),
        ChatMessage(role="tool", tool_call_id="call_0", content="sunny"),
        ChatMessage(role="system", content="Answer in German."),
    ]
    async with Server(TEXT_ANSWER) as server:
        client = client_for(server, max_tokens=10_000, default_extra={"temperature": 0.3})
        await client.chat_tools(history, TOOLS)

    assert server.paths == ["/v1/realtime?model=gpt-realtime-mini"]
    assert server.headers[0]["Authorization"] == "Bearer sk-test" and "OpenAI-Beta" not in server.headers[0]
    assert server.got[0] == {"type": "session.update", "session": {"type": "realtime", "output_modalities": ["text"]}}
    assert [event["type"] for event in server.got] == ["session.update", "response.create"]
    assert server.request == {
        "conversation": "none", "instructions": "Be terse.", "max_output_tokens": 10_000, "tool_choice": "auto",
        "tools": [{"type": "function", "name": "get_weather", "description": "Weather",
                   "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}],
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "weather?"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Checking."}]},
            {"type": "function_call", "call_id": "call_0", "name": "get_weather", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_0", "output": "sunny"},
            {"type": "message", "role": "system", "content": [{"type": "input_text", "text": "Answer in German."}]}]}


async def test_the_tls_setting_of_the_app_reaches_the_connection(monkeypatch):
    given = []

    class Connect:
        def __init__(self, url, **options):
            given.append(options.get("ssl"))

        def __await__(self):
            raise OSError("not today")

    monkeypatch.setattr(websockets, "connect", Connect)
    for verify in (False, None):
        client = OpenAIAsyncClient(model="m", api_key="k", verify=verify, max_attempts=1,
                                   capabilities=ModelCapabilitiesConfig(default_api_type="realtime"))
        with pytest.raises(LLMConnectionError, match="not today"):
            await client.chat_tools(HI, [])

    assert given[0].verify_mode == ssl.CERT_NONE and given[1] is None, "without the setting the default checks apply"


async def test_an_image_a_tool_returned_is_sent_after_its_output(tmp_path):
    image = tmp_path / "render.png"
    Image.new("RGB", (4, 4), (255, 0, 0)).save(image)
    async with Server(TEXT_ANSWER) as server:
        await client_for(server).chat_tools(_tool_turn("image", image, "image/png"), [])

    *_, output, shown = server.request["input"]
    assert output == {"type": "function_call_output", "call_id": "c1", "output": "done"} and shown["role"] == "user"
    assert any(part["type"] == "input_image" and part["image_url"].startswith("data:image/png;base64,")
               for part in shown["content"])


async def test_audio_a_tool_returned_is_named_since_this_path_sends_none(tmp_path):
    take = tmp_path / "take.wav"
    with wave.open(str(take), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(8000)
        file.writeframes(bytes(2) * 80)
    async with Server(TEXT_ANSWER) as server:
        await client_for(server).chat_tools(_tool_turn("audio", take, "audio/wav"), [])

    note = " ".join(part.get("text", "") for part in server.request["input"][-1]["content"])
    assert "Audio file: the take - audio input not supported" in note


def _tool_turn(kind, path, mime_type):
    return [*HI, ChatMessage(role="assistant", content="", tool_calls=[
                {"id": "c1", "type": "function", "function": {"name": "make", "arguments": "{}"}}]),
            ChatMessage(role="tool", tool_call_id="c1", name="make", content="done", multimodal_content=[
                MultimodalToolContent(type=kind, path=str(path), mime_type=mime_type, description="the take")])]


async def test_attachments_are_encoded_off_the_event_loop(monkeypatch):
    threads = []
    convert = realtime_adapter.to_request_input

    def spy(*args, **kwargs):
        threads.append(threading.get_ident())
        return convert(*args, **kwargs)

    monkeypatch.setattr(realtime_adapter, "to_request_input", spy)
    async with Server(TEXT_ANSWER) as server:
        await client_for(server).chat_tools(HI, [])

    assert threads and threads[0] != threading.get_ident()


#: A picture of one pixel.
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"


def test_what_a_user_attaches():
    _, [item] = realtime_adapter.to_request_input([ChatMessage(role="user", content=[
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + PNG}},
        {"type": "audio", "source": {"type": "base64", "media_type": "audio/wav", "data": "AAAA"}}])])

    *shown, note = item["content"]
    assert (item["type"], item["role"]) == ("message", "user")
    assert shown == [{"type": "input_text", "text": "What is this?"},
                     {"type": "input_image", "image_url": "data:image/png;base64," + PNG}]
    assert note["type"] == "input_text" and "audio input omitted" in note["text"] and "AAAA" not in note["text"]



def test_an_image_in_an_assistant_message_becomes_a_note():
    """The API takes images from the user only."""
    _, items = realtime_adapter.to_request_input([ChatMessage(role="assistant", content=[
        {"type": "text", "text": "here"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}},
    ])])

    [message] = items
    assert [part["type"] for part in message["content"]] == ["output_text", "output_text"]
    assert "image input omitted" in message["content"][1]["text"]

def test_the_text_parts_of_a_tool_result_stay_apart():
    _, items = realtime_adapter.to_request_input([ChatMessage(role="tool", tool_call_id="c1", content=[
        {"type": "text", "text": "first result"}, {"type": "text", "text": "second result"}])])

    assert items == [{"type": "function_call_output", "call_id": "c1", "output": "first result\nsecond result"}]


def test_the_websocket_url_follows_the_base_url():
    assert realtime_url(None) == "wss://api.openai.com/v1/realtime"
    assert realtime_url("https://gateway.example/v1/") == "wss://gateway.example/v1/realtime"
    assert realtime_url("http://localhost:8080/v1") == "ws://localhost:8080/v1/realtime"


# ------------------------------------------------------------------ answers

@STREAMING
async def test_a_text_and_its_usage(streaming):
    async with Server(TEXT_ANSWER) as server:
        client = client_for(server)
        hooks = Hooks(client)
        result = await ask(client, streaming, HI)
        await asyncio.wait_for(server.client_closed.wait(), 2)

    assert result["assistant"] == {"role": "assistant", "content": "Hello"}
    assert result["usage"] == CHAT_USAGE and result["finish_reason"] == "stop"
    [end] = hooks.post
    assert (end["usage"], end["finish_reason"], end["is_streaming"]) == (CHAT_USAGE, "stop", streaming)


async def test_chat_is_the_text_and_raises_when_there_is_none():
    async with Server(TEXT_ANSWER, [error(type="invalid_request_error", message="bad item")]) as server:
        client = client_for(server)
        assert await client.chat(HI) == "Hello"
        with pytest.raises(LLMServerError, match="bad item"):
            await client.chat(HI)


async def test_a_stream_brings_the_text_in_pieces():
    async with Server(TEXT_ANSWER) as server:
        events = [event async for event in client_for(server).chat_tools_streaming(HI, [])]

    assert [(event["type"], event.get("delta"), event.get("accumulated")) for event in events[:-1]] == [
        ("content_delta", "Hel", "Hel"), ("content_delta", "lo", "Hello")]


async def test_a_call_is_named_before_its_arguments_come():
    async with Server(TOOL_CALL) as server:
        events = [event async for event in client_for(server).chat_tools_streaming(HI, TOOLS)]

    *deltas, final = events
    assert deltas[0]["delta"] == {"id": "call_1", "function": {"name": "get_weather", "arguments": ""}}
    assert {event["delta"]["id"] for event in deltas[1:]} == {None}, "a later piece reads as a new call"
    assert "".join(event["delta"]["function"]["arguments"] for event in deltas) == ARGUMENTS
    assert {event["index"] for event in deltas} == {0}
    call = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": ARGUMENTS}}
    assert deltas[-1]["accumulated"] == call and final["assistant"]["tool_calls"] == [call]
    assert final["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("event, expected, reason, refusal", [
    (done(message(text("a long ans")), status="incomplete", reason="max_output_tokens"), "a long ans", "length", None),
    (done(message(text("partial")), status="incomplete", reason="content_filter"), "partial", "content_filter", None),
    (done(message({"type": "refusal", "refusal": "I can't help."})), "", "content_filter", "I can't help."),
    (done(message(text("Hello"))), "Hello", "stop", None),
], ids=["cut at the cap", "cut by the filter", "refused", "no delta before"])
async def test_how_an_answer_ended(event, expected, reason, refusal):
    async with Server([event]) as server:
        result = await client_for(server).chat_tools(HI, [])

    assert result["assistant"] == {"role": "assistant", "content": expected}
    assert (result["finish_reason"], result.get("refusal"), result["usage"]) == (reason, refusal, CHAT_USAGE)


def test_reasoning_tokens_are_kept():
    usage = realtime_adapter.to_openai_usage({**USAGE, "output_token_details": {"text_tokens": 20,
                                                                               "reasoning_tokens": 15}})

    assert usage["completion_tokens_details"] == {"reasoning_tokens": 15}


# ------------------------------------------------------------------ answers that are none

@pytest.mark.parametrize("event, said", [
    (error(type="invalid_request_error", message="bad item"),
     {"type": "upstream_error_invalid_request_error", "message": "bad item"}),
    (done(status="failed", error={"type": "invalid_request_error", "code": "odd", "message": "bad item"}),
     {"type": "upstream_error_odd", "message": "realtime response failed: bad item"}),
], ids=["error event", "failed response"])
async def test_an_error_of_the_request_is_the_answer(event, said):
    async with Server([event]) as server:
        client = client_for(server, attempts=2)
        hooks = Hooks(client)
        result = await client.chat_tools(HI, [])
        assert server.hits == 1

    assert result["assistant"] == {"role": "assistant", "content": "", "error": said}
    assert [info["error"] for info in hooks.post] == [said["message"]]
    assert result.get("usage") == (CHAT_USAGE if event["type"] == "response.done" else None)


async def test_a_session_the_server_does_not_open_is_its_error():
    greeting = error(type="invalid_request_error", message="invalid model")
    async with Server([], greeting=greeting) as server:
        result = await client_for(server).chat_tools(HI, [])
        await asyncio.wait_for(server.client_closed.wait(), 2)

    assert result["assistant"]["error"]["message"] == "invalid model" and server.got == []


@STREAMING
async def test_a_failure_that_may_pass_is_asked_again_on_a_new_connection(streaming):
    busy = done(status="failed", error={"type": "server_error", "code": "overloaded", "message": "busy"})
    async with Server([*HEL_LO, busy], TEXT_ANSWER) as server:
        client = client_for(server, attempts=2)
        hooks = Hooks(client)
        result = await ask(client, streaming, HI)
        assert server.hits == 2

    assert result["assistant"]["content"] == "Hello"
    assert [info["finish_reason"] for info in hooks.post] == ["retry", "stop"] and "busy" in hooks.post[0]["error"]


@pytest.mark.parametrize("kind", ["agent_role_gate", "foreign_session", "session_locked"])
async def test_a_server_error_type_never_passes_for_one_of_the_frameworks_own(kind):
    from agent_system.servers.agent.server import REFUSED_BEFORE_THE_RUN

    async with Server([error(type=kind, message="odd")]) as server:
        result = await client_for(server).chat_tools(HI, [])

    assert kind in REFUSED_BEFORE_THE_RUN, "fixture: no type of the framework"
    assert result["assistant"]["error"]["type"] not in REFUSED_BEFORE_THE_RUN


@pytest.mark.parametrize("then, said, attempts", [("close", "closed", 2), ("hang", "no event", 1)])
async def test_a_connection_that_ends_is_asked_again_a_silent_one_is_not_waited_out_twice(then, said, attempts):
    async with Server(HEL_LO, then=then) as server:
        client = client_for(server, attempts=2, timeout=0.4)
        hooks = Hooks(client)
        with pytest.raises(LLMConnectionError, match=said):
            await asyncio.wait_for(client.chat_tools(HI, []), 10)
        assert server.hits == attempts
    assert [info.get("finish_reason") for info in hooks.post] == [*["retry"] * (attempts - 1), None]


async def test_only_the_greeting_has_to_come_fast(monkeypatch):
    monkeypatch.setattr(openai_realtime, "_GREETING_SECONDS", 0.3)

    class Slow(Server):
        async def _play(self, connection):
            await connection.send(json.dumps(self.greeting))
            await asyncio.sleep(1)
            await connection.send(json.dumps(TEXT_ANSWER[-1]))

    async with Slow([]) as server:
        assert (await client_for(server).chat_tools(HI, []))["assistant"]["content"] == "Hello"

    async with Server([], greeting={"type": "rate_limits.updated"}) as server:
        with pytest.raises(LLMConnectionError, match="no event"):
            await asyncio.wait_for(client_for(server).chat_tools(HI, []), 3)


@pytest.mark.parametrize("event", ["no json", "[1]", '{"type": "response.done", "response": 5}'])
async def test_an_event_nobody_can_read_lets_the_next_profile_answer(event):
    async with Server([event]) as server:
        with pytest.raises((LLMServerError, LLMConnectionError)):
            await client_for(server).chat_tools(HI, [])


# ------------------------------------------------------------------ the handshake

@pytest.mark.parametrize("status", [401, 404])
async def test_a_refused_handshake_is_the_status_the_fallback_chain_blocks_on(status):
    async with Server(refused(status, "invalid_api_key")) as server:
        client = client_for(server, attempts=3)
        hooks = Hooks(client)
        with pytest.raises(httpx.HTTPStatusError) as failed:
            await client.chat_tools(HI, [])
        assert server.hits == 1

    assert failed.value.response.status_code == status
    assert [info["error"] for info in hooks.post] == [f"HTTP {status}: invalid_api_key"]


async def test_a_handshake_refused_for_the_rate_names_the_wait():
    async with Server(refused(429, "slow down", Retry_After="400")) as server:
        with pytest.raises(LLMRateLimitError) as limited:
            await client_for(server, attempts=3).chat_tools(HI, [])
        assert server.hits == 1

    assert limited.value.retry_after == 400


async def test_a_busy_server_is_asked_again():
    async with Server(refused(503, "busy"), TEXT_ANSWER) as server:
        assert await client_for(server, attempts=2).chat(HI) == "Hello"


async def test_a_redirect_is_not_followed_with_the_key():
    async with Server(TEXT_ANSWER) as other, Server(refused(302, "", Location=other.url.replace("http", "ws"))) as server:
        with pytest.raises(httpx.HTTPStatusError, match="HTTP 302"):
            await client_for(server).chat_tools(HI, [])
        assert other.hits == 0


# ------------------------------------------------------------------ cancel

async def test_a_token_that_was_cancelled_before_opens_nothing():
    token = CancellationToken("run")
    token.cancel()
    async with Server(TEXT_ANSWER) as server:
        with pytest.raises(asyncio.CancelledError):
            await client_for(server).chat_tools(HI, [], token)
        assert server.hits == 0


async def test_a_cancel_before_the_greeting_sends_nothing():
    class Late(Server):
        async def _play(self, connection):
            token.cancel()
            await asyncio.sleep(0.2)
            await super()._play(connection)

    token = CancellationToken("run")
    async with Late(TEXT_ANSWER) as server:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(client_for(server).chat_tools(HI, [], token), 5)
        await asyncio.wait_for(server.client_closed.wait(), 2)
        assert server.hits == 1 and server.got == []


@STREAMING
@pytest.mark.parametrize("by", ["token", "task"])
async def test_a_cancel_ends_a_silent_wait_and_the_connection(streaming, by):
    async with Server(HEL_LO) as server:
        client = client_for(server, timeout=30)
        hooks = Hooks(client)
        token = CancellationToken("run")
        task = asyncio.create_task(ask(client, streaming, HI, cancellation_token=token))
        while not any(event["type"] == "response.create" for event in server.got):
            await asyncio.sleep(0.02)
        (token if by == "token" else task).cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        await asyncio.wait_for(server.client_closed.wait(), 2)

    assert [info["error"] for info in hooks.post] == ["Request cancelled by user" if by == "token" else "cancelled"]


async def test_a_stream_the_caller_abandons_is_reported_and_closed_at_once():
    async with Server(HEL_LO) as server:
        client = client_for(server, timeout=30)
        hooks = Hooks(client)
        stream = client.chat_tools_streaming(HI, [])
        assert (await stream.__anext__())["type"] == "content_delta"
        await stream.aclose()
        assert [info["error"] for info in hooks.post] == ["stream abandoned by the caller"]
        await asyncio.wait_for(server.client_closed.wait(), 2)
