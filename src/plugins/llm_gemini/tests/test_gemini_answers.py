"""What becomes of each way a Gemini answer ends, and which of them are asked for again.

The client runs against a scripted server on 127.0.0.1.
"""
import asyncio
import gc
import json
import ssl
import threading

import httpx
import pytest

from agent_system.llm.models import (
    ChatMessage, LLMConnectionError, LLMQuotaExhaustedError, LLMRateLimitError, LLMServerError,
)
from plugins.llm_common.tests.llm_upstream import Hooks, Upstream, ask, silent, sse, status
from plugins.llm_gemini.gemini_answer import GeminiAnswer
from plugins.llm_gemini.gemini_sdk_client import GeminiSDKClient

# google-genai subclasses aiohttp.ClientSession, which aiohttp warns about.
pytestmark = pytest.mark.filterwarnings("ignore:Inheritance class AiohttpClientSession")

MESSAGES = [ChatMessage(role="user", content="hi")]
TOOLS = [{"type": "function", "function": {
    "name": "lookup", "description": "Look up", "parameters": {"type": "object", "properties": {}}}}]
STREAMING = pytest.mark.parametrize("streaming", [True, False], ids=["stream", "no stream"])


def _candidate(*parts, end="STOP"):
    content = {"content": {"role": "model", "parts": list(parts)}} if parts else {}
    return {"candidates": [{**content, **({"finishReason": end} if end else {})}]}


def _event(data: dict) -> bytes:
    return f"data: {json.dumps(data)}\r\n\r\n".encode()


def _script(answer: dict, streaming: bool, **kwargs):
    return sse(_event(answer), **kwargs) if streaming else status(200, json.dumps(answer))


def _error(code: int, message: str, **more) -> str:
    return json.dumps({"error": {"code": code, "message": message, "status": "X", **more}})


@pytest.fixture
def client_of(monkeypatch):
    """Builds the client of an upstream; its waits are recorded instead of slept."""
    def build(upstream=None, **kwargs):
        client = GeminiSDKClient(model="m", api_key="k", **{
            "base_url": f"{upstream.url}/v1beta" if upstream else None,
            "request_timeout": 5, "max_retries": 0, "rate_limit_max_retries": 0, **kwargs})
        client.waits = []

        async def wait(seconds, token):
            client.waits.append(seconds)
        monkeypatch.setattr(client, "_cancellable_sleep", wait)
        return client
    return build


TEXT = {"text": "da"}
CALL = {"functionCall": {"name": "lookup", "args": {}}}


@STREAMING
@pytest.mark.parametrize("answer, expected", [
    (_candidate(TEXT), {"finish_reason": "stop"}),
    (_candidate(CALL), {"finish_reason": "tool_calls"}),
    (_candidate(TEXT, end="MAX_TOKENS"), {"finish_reason": "length"}),
    (_candidate(CALL, end="MAX_TOKENS"), {"finish_reason": "length"}),
    (_candidate(TEXT, end="SAFETY"), {"finish_reason": "content_filter", "refusal": "SAFETY"}),
    (_candidate(TEXT, end="IMAGE_RECITATION"), {"finish_reason": "content_filter", "refusal": "IMAGE_RECITATION"}),
    ({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
     {"finish_reason": "content_filter", "refusal": "prompt PROHIBITED_CONTENT"}),
    (_candidate(TEXT, end="OTHER"), {"finish_reason": "stop"}),  # what came is an answer
], ids=lambda value: "" if "finish_reason" in value else None)
async def test_the_end_of_an_answer_is_named(client_of, streaming, answer, expected):
    async with Upstream(_script(answer, streaming)) as upstream:
        client = client_of(upstream, max_retries=2, thinking_budget=8000)
        result = await ask(client, streaming, MESSAGES, TOOLS)
        assert upstream.hits == 1
    assert {name: result.get(name) for name in expected} == expected
    assert "error" not in result["assistant"]


@STREAMING
async def test_an_end_without_an_answer_is_an_error_the_agent_loop_reads(client_of, streaming):
    answer = _candidate(end="OTHER")
    async with Upstream(_script(answer, streaming)) as upstream:
        client = client_of(upstream)
        hooks = Hooks(client)
        result = await ask(client, streaming, MESSAGES)
    assert result["assistant"]["error"] == {
        "message": "Gemini ended the answer with OTHER", "type": "gemini_other", "retried": False}
    assert [info["error"] for info in hooks.post] == ["Gemini ended the answer with OTHER"]


async def test_a_stream_that_stops_without_an_end_is_incomplete(client_of):
    async with Upstream(_script(_candidate(TEXT, end=None), True)) as upstream:
        result = await ask(client_of(upstream), True, MESSAGES)
    assert result["finish_reason"] == "incomplete_stream" and result["assistant"]["content"] == "da"


@pytest.mark.parametrize("script", [
    sse(_event(_candidate(TEXT)), then="drop"),
    sse(_event(_candidate(TEXT)), b'data: {"usageMeta\r\n\r\n'),
    sse(_event(_candidate(TEXT)), _event({"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}})),
], ids=["dropped", "cut", "error"])
async def test_an_answer_that_was_complete_stays_one_whatever_follows(client_of, script):
    async with Upstream(script) as upstream:
        result = await ask(client_of(upstream, max_retries=2), True, MESSAGES)
        assert upstream.hits == 1
    assert result["finish_reason"] == "stop" and result["assistant"]["content"] == "da"


@pytest.mark.parametrize("error", [{"code": 200, "message": "odd"}, {"code": 0, "message": "odd"}, {"message": "odd"}])
async def test_an_error_event_without_a_status_moves_on_after_the_retries(client_of, error):
    async with Upstream(sse(_event({"error": error}))) as upstream:
        with pytest.raises(LLMServerError):
            await ask(client_of(upstream, max_retries=1), True, MESSAGES)
        assert upstream.hits == 2


@STREAMING
@pytest.mark.parametrize("written", [{"text": "print(lookup())"}, CALL], ids=["as text", "without arguments"])
async def test_a_malformed_call_is_asked_for_again_as_a_call(client_of, streaming, written):
    malformed = _candidate(written, end="MALFORMED_FUNCTION_CALL")
    async with Upstream(_script(malformed, streaming), _script(_candidate(CALL), streaming)) as upstream:
        client = client_of(upstream, max_retries=1)
        hooks = Hooks(client)
        result = await ask(client, streaming, MESSAGES, TOOLS)
    assert result["assistant"]["content"] == "" and len(result["assistant"]["tool_calls"]) == 1
    assert [body.get("toolConfig") for body in upstream.bodies] == [None, {"functionCallingConfig": {"mode": "ANY"}}]
    assert [info["finish_reason"] for info in hooks.post] == ["retry", "STOP"]


@STREAMING
async def test_calls_that_stay_malformed_are_an_error_that_was_retried(client_of, streaming):
    malformed = _script(_candidate({"text": "print(lookup())"}, end="MALFORMED_FUNCTION_CALL"), streaming)
    async with Upstream(malformed) as upstream:
        result = await ask(client_of(upstream, max_retries=1), streaming, MESSAGES, TOOLS)
        assert upstream.hits == 2
    error = result["assistant"]["error"]
    assert error["type"] == "gemini_malformed_function_call" and error["retried"] is True


@pytest.mark.parametrize("args, hits", [({}, 2), ({"q": "x"}, 1)], ids=["no arguments", "arguments"])
async def test_a_call_that_came_is_handed_on_in_the_end(client_of, args, hits):
    """A tool without parameters takes no arguments, and one with them tells the model what is missing."""
    call = {"functionCall": {"name": "lookup", "args": args}}
    async with Upstream(_script(_candidate(call, end="MALFORMED_FUNCTION_CALL"), True)) as upstream:
        result = await ask(client_of(upstream, max_retries=1), True, MESSAGES, TOOLS)
        assert upstream.hits == hits
    assert result["finish_reason"] == "tool_calls" and "error" not in result["assistant"]


@pytest.mark.parametrize("code, message, raised, waits", [
    (503, "The model is overloaded.", LLMServerError, [1.0]),
    (429, "Requests per minute. Please retry in 10s.", LLMRateLimitError, [12.0]),
    (403, "Permission denied.", httpx.HTTPStatusError, []),
])
async def test_an_error_inside_a_stream_counts_like_the_status_it_names(client_of, monkeypatch, code, message, raised, waits):
    monkeypatch.setattr("plugins.llm_gemini.gemini_attempts.random.uniform", lambda low, high: low)
    script = sse(_event(_candidate(TEXT, end=None)), _error(code, message).join(("data: ", "\r\n\r\n")).encode())
    async with Upstream(script) as upstream:
        client = client_of(upstream, max_retries=1, rate_limit_max_retries=1)
        with pytest.raises(raised) as refused:
            await ask(client, True, MESSAGES)
    assert client.waits == waits
    if raised is httpx.HTTPStatusError:
        assert refused.value.response.status_code == code


@pytest.fixture
def no_garbage_collector():
    gc.collect()
    gc.disable()
    yield
    gc.enable()


@pytest.mark.usefixtures("no_garbage_collector")
@pytest.mark.parametrize("unread", [0, 3])
async def test_a_stream_the_caller_leaves_hangs_up(client_of, unread):
    more = [_event(_candidate(TEXT, end=None))] * unread
    async with Upstream(sse(_event(_candidate(TEXT, end=None)) + b"".join(more), then="hang")) as upstream:
        stream = client_of(upstream).chat_tools_streaming(MESSAGES, [])
        assert (await anext(stream))["type"] == "content_delta"
        await stream.aclose()
        await asyncio.wait_for(upstream.client_closed.wait(), 5)


@pytest.mark.usefixtures("no_garbage_collector")
async def test_an_attempt_given_up_hangs_up_before_the_next(client_of):
    endless = _event(_candidate({"text": "I should check the file again. " * 4, "thought": True}, end=None))
    async with Upstream(sse(*[endless] * 60, then="hang"), _script(_candidate(TEXT), True)) as upstream:
        result = await ask(client_of(upstream, max_retries=1), True, MESSAGES)
        assert upstream.hits == 2 and result["assistant"]["content"] == "da"
        await asyncio.wait_for(upstream.client_closed.wait(), 5)


async def test_a_url_without_a_scheme_fails_at_once(client_of):
    client = client_of(base_url="gateway.example/v1beta", max_retries=2)
    with pytest.raises(LLMConnectionError):
        await ask(client, False, MESSAGES)
    assert client.waits == []


async def test_a_failed_certificate_is_a_connection_error(client_of, monkeypatch):
    aiohttp = pytest.importorskip("aiohttp")
    key = aiohttp.client_reqrep.ConnectionKey("gateway.example", 443, True, True, None, None, None)
    client = client_of(base_url="https://gateway.example/v1beta", max_retries=2)

    async def refuse(call, token):
        call.close()
        raise aiohttp.ClientConnectorCertificateError(key, ssl.SSLCertVerificationError("self-signed certificate"))
    monkeypatch.setattr(client, "_cancellable_request", refuse)
    with pytest.raises(LLMConnectionError, match="self-signed"):
        await ask(client, False, MESSAGES)
    assert client.waits == []


@pytest.mark.parametrize("params, sent", [
    ({"thinking_budget": 1000}, {"thinking_budget"}), ({"thinking_level": "low"}, {"thinking_level"}),
    ({"include_thoughts": True}, {"include_thoughts"}),
])
def test_only_the_thinking_settings_the_entry_has_are_named(params, sent):
    client = GeminiSDKClient(model="m", api_key="k", **params)
    config = client._build_generation_config(None, None, (params.get("thinking_budget"), params.get("thinking_level")))
    assert sent <= config.thinking_config.model_fields_set and None not in config.thinking_config.model_dump(
        include=config.thinking_config.model_fields_set).values()


@STREAMING
@pytest.mark.parametrize("budget, hits", [(8000, 2), (None, 1)], ids=["budget", "no budget"])
async def test_a_limit_spent_on_thinking_is_met_with_less_thinking(client_of, streaming, budget, hits):
    """Without a budget to lower, the same request would only end the same way."""
    thought = _script(_candidate({"text": "hm", "thought": True}, end="MAX_TOKENS"), streaming)
    async with Upstream(thought, _script(_candidate(TEXT), streaming)) as upstream:
        result = await ask(client_of(upstream, max_retries=3, thinking_budget=budget), streaming, MESSAGES)
        assert upstream.hits == hits
    if budget:
        sent = [body["generationConfig"]["thinkingConfig"]["thinking_budget"] for body in upstream.bodies]
        assert sent == [8000, 4000] and result["assistant"]["content"] == "da"
    else:
        assert result["finish_reason"] == "length" and result["assistant"]["reasoning_content"] == "hm"


@STREAMING
async def test_a_dead_key_blocks_the_model_like_a_401(client_of, streaming):
    """Google answers 400 to a key it does not know."""
    dead = _error(400, "API key not valid.", details=[{"reason": "API_KEY_INVALID"}])
    async with Upstream(status(400, dead)) as upstream:
        with pytest.raises(httpx.HTTPStatusError) as refused:
            await ask(client_of(upstream, max_retries=3), streaming, MESSAGES)
        assert upstream.hits == 1
    assert refused.value.response.status_code == 401


@STREAMING
@pytest.mark.parametrize("message, raised, retry_after", [
    ("You exceeded your current quota. Quota: GenerateRequestsPerDayPerModel. Please retry in 17s.",
     LLMQuotaExhaustedError, 17.0),
    ("Resource has been exhausted. Please retry in 300s.", LLMRateLimitError, 300.0),
], ids=["a day's quota", "a long wait"])
async def test_a_limit_no_wait_helps_is_handed_on_at_once(client_of, streaming, message, raised, retry_after):
    async with Upstream(status(429, _error(429, message))) as upstream:
        client = client_of(upstream, rate_limit_max_retries=2)
        with pytest.raises(LLMRateLimitError) as limited:
            await ask(client, streaming, MESSAGES)
        assert upstream.hits == 1 and client.waits == []
    assert type(limited.value) is raised
    assert (limited.value.retry_after, limited.value.retried) == (retry_after, False)


@STREAMING
async def test_a_short_limit_is_waited_out_for_as_long_as_google_asks(client_of, streaming):
    refused = status(429, _error(429, "Resource has been exhausted. Please retry in 10s."))
    async with Upstream(refused, _script(_candidate(TEXT), streaming)) as upstream:
        client = client_of(upstream, rate_limit_max_retries=1)
        assert (await ask(client, streaming, MESSAGES))["assistant"]["content"] == "da"
    [wait] = client.waits
    assert 12.0 <= wait <= 18.0


async def test_a_success_that_is_no_answer_is_a_server_error(client_of):
    async with Upstream(status(200, "<html>proxy</html>")) as upstream:
        client = client_of(upstream, max_retries=1)
        with pytest.raises(LLMServerError, match="unreadable answer"):
            await ask(client, False, MESSAGES)
        assert upstream.hits == 2


@pytest.mark.parametrize("path, target", [("/v1beta", "/v1beta/models/m:"), ("/proxy/v1", "/proxy/v1/models/m:")])
@STREAMING
async def test_the_entry_s_base_url_is_the_one_asked(monkeypatch, streaming, path, target):
    async with Upstream(_script(_candidate(TEXT), streaming)) as upstream:
        client = GeminiSDKClient(model="m", api_key="k", base_url=upstream.url + path, request_timeout=5)
        await ask(client, streaming, MESSAGES)
    assert upstream.targets[0].startswith(f"POST {target}")


def test_vertex_mode_keeps_its_own_host(monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    for name in ("GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION"):
        monkeypatch.delenv(name, raising=False)
    options = GeminiSDKClient(model="m", api_key="k")._client._api_client._http_options
    assert "aiplatform.googleapis.com" in options.base_url and options.api_version == "v1beta1"


@pytest.mark.parametrize("ssl_verify, mode", [(True, ssl.CERT_REQUIRED), (False, ssl.CERT_NONE)])
def test_the_tls_setting_reaches_the_transport_the_sdk_picks(ssl_verify, mode):
    """The SDK runs on aiohttp (``ssl``) where that is installed, on httpx (``verify``) otherwise."""
    options = GeminiSDKClient(model="m", api_key="k", ssl_verify=ssl_verify)._client._api_client._http_options
    assert options.client_args["verify"].verify_mode == mode
    assert {options.async_client_args[name].verify_mode for name in ("ssl", "verify")} == {mode}


@pytest.mark.parametrize("data", [
    {}, {"candidates": None}, {"candidates": []}, {"candidates": [None]}, {"candidates": [{"content": None}]},
    {"candidates": [{"content": {"parts": None}}]}, {"candidates": [{"content": {"parts": [{}]}}]},
])
def test_an_answer_with_nothing_in_it_is_read(data):
    answer = GeminiAnswer(streamed=True)
    assert answer.feed(data) == []
    assert answer.result(retried=False)["assistant"] == {"role": "assistant", "content": ""}


def test_what_google_says_about_the_end_is_in_the_error():
    """Only the REST client gets to see it: the SDK leaves ``finishMessage`` out."""
    answer = GeminiAnswer(streamed=False)
    answer.feed({"candidates": [{"finishReason": "OTHER", "finishMessage": "something broke"}]})
    assert answer.result(retried=False)["assistant"]["error"]["message"].endswith("OTHER: something broke")


async def test_a_wait_for_the_answer_that_is_cancelled_ends_the_request(client_of):
    async with Upstream(silent()) as upstream:
        running = asyncio.ensure_future(ask(client_of(upstream), False, MESSAGES))
        while not upstream.hits:
            await asyncio.sleep(0.01)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        await asyncio.wait_for(upstream.client_closed.wait(), 5)


async def test_attachments_are_encoded_off_the_event_loop(client_of, monkeypatch):
    convert, threads = GeminiSDKClient._convert_messages_to_sdk, []

    def spy(self, messages):
        threads.append(threading.current_thread())
        return convert(self, messages)
    monkeypatch.setattr(GeminiSDKClient, "_convert_messages_to_sdk", spy)
    async with Upstream(_script(_candidate({"text": "hi"}), False)) as upstream:
        await ask(client_of(upstream), False, MESSAGES)
    assert len(threads) == 1 and threads[0] is not threading.main_thread()
