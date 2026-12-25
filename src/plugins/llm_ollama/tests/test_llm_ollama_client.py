"""The native Ollama client against a scripted server: what it asks, and what it makes of the answer."""
import asyncio
import json
import ssl
import time

import httpx
import pytest

from agent_system.config.models import LLMModelConfig, ModelCapabilitiesConfig
from agent_system.core.cancellation import CancellationToken
from agent_system.llm.cache_key import CACHE_BP_SENTINEL
from agent_system.llm.models import (
    ChatMessage, LLMConnectionError, LLMQuotaExhaustedError, LLMRateLimitError, LLMServerError,
)
from plugins.llm_common.tests.llm_upstream import Hooks, Upstream, ask, drain, silent, sse, status
from plugins.llm_ollama.ollama_client import OllamaNativeAsyncClient
from plugins.llm_ollama.provider import build_ollama

MESSAGES = [ChatMessage(role="user", content="hi")]
END = {"done": True, "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 3}
CALL = {"function": {"name": "lookup", "arguments": {"q": "x"}}}
STREAMING = pytest.mark.parametrize("streaming", [True, False], ids=["stream", "no stream"])


def _client(upstream=None, **kwargs):
    client = OllamaNativeAsyncClient(model="m", base_url=upstream.url if upstream else None, **{"timeout": 5.0, **kwargs})
    client.max_retries, client.retry_backoff = 1, 0
    return client


def _message(**fields):
    return {"message": {"role": "assistant", **fields}}


def _script(streaming, *objects):
    """The objects as the lines of a stream, or the last one as the whole answer."""
    if streaming:
        return sse(*(json.dumps(line).encode() + b"\n" for line in objects), content_type="application/x-ndjson")
    return status(200, json.dumps(objects[-1]))


# ------------------------------------------------------------------- requests

async def test_the_request_is_the_entry_s():
    async with Upstream(_script(False, {**_message(content="ok"), **END})) as upstream:
        client = build_ollama(LLMModelConfig(
            provider="ollama", model="m", ollama_mode="native", base_url=upstream.url + "/", context_window=4096,
            temperature=0.5, max_tokens=99))
        assert await client.chat(MESSAGES) == "ok"
    assert upstream.targets == ["POST /api/chat HTTP/1.1"]
    assert upstream.bodies == [{"model": "m", "messages": [{"role": "user", "content": "hi"}], "stream": False,
                                "options": {"num_ctx": 4096, "temperature": 0.5, "num_predict": 99}}]


def test_a_local_server_is_the_default():
    assert _client().base_url == "http://127.0.0.1:11434"


@pytest.mark.parametrize("message, sent", [
    ({"role": "system", "content": "Be kind."}, {"role": "system", "content": "Be kind."}),
    ({"role": "assistant", "content": None}, {"role": "assistant", "content": ""}),
    ({"role": "tool", "content": "42", "name": "f", "tool_call_id": "c"},
     {"role": "tool", "content": "42", "name": "f", "tool_name": "f", "tool_call_id": "c"}),
    ({"role": "user", "content": f"a{CACHE_BP_SENTINEL}b"}, {"role": "user", "content": "ab"}),
])
def test_a_message_goes_out_in_ollama_s_form(message, sent):
    assert _client()._map_messages([ChatMessage(**message)]) == [sent]


@pytest.mark.parametrize("stored, sent", [('{"a": 1}', {"a": 1}), ({"a": 1}, {"a": 1}), ('{"a": 1', {}), ("[1]", {}), ("", {})])
def test_the_arguments_of_a_call_go_back_as_an_object(stored, sent):
    call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": stored}}
    [mapped] = _client()._map_messages([ChatMessage(role="assistant", content=None, tool_calls=[call])])
    assert mapped["tool_calls"][0]["function"]["arguments"] == sent


def test_another_api_is_refused():
    with pytest.raises(NotImplementedError, match="realtime"):
        _client(capabilities=ModelCapabilitiesConfig(default_api_type="realtime"))


# -------------------------------------------------------------------- answers

@STREAMING
@pytest.mark.parametrize("fields, expected", [
    ({"content": "the end"}, {"content": "the end"}),
    ({"thinking": "hm", "content": "a"}, {"content": "a", "reasoning_content": "hm"}),
    ({"content": ""}, {"content": None}),
])
async def test_what_the_last_line_carries_belongs_to_the_answer(streaming, fields, expected):
    async with Upstream(_script(streaming, {**_message(**fields), **END})) as upstream:
        result = await ask(_client(upstream), streaming, MESSAGES)
    assert result["assistant"] == {"role": "assistant", **expected}
    assert result["finish_reason"] == "stop"
    assert result["usage"] == {"cost": 0.0, "prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}


@STREAMING
async def test_a_call_is_whole_and_typed(streaming):
    """Without its type the call, once in the history, is refused by the next provider."""
    async with Upstream(_script(streaming, {**_message(tool_calls=[CALL, CALL]), **END})) as upstream:
        result = await ask(_client(upstream), streaming, MESSAGES)
    calls = result["assistant"]["tool_calls"]
    assert [(call["type"], call["function"]) for call in calls] == [("function", CALL["function"])] * 2
    assert len({call["id"] for call in calls}) == 2


async def test_a_stream_brings_its_pieces_as_they_come():
    lines = [_message(thinking="h"), _message(thinking="m"), _message(content="a"), _message(tool_calls=[CALL]), END]
    async with Upstream(_script(True, *lines)) as upstream:
        chunks = [chunk async for chunk in _client(upstream).chat_tools_streaming(MESSAGES, [])]
    assert [(c["type"], c.get("delta")) for c in chunks] == [
        ("thinking_delta", "h"), ("thinking_delta", "m"), ("content_delta", "a"), ("tool_call_delta", CALL), ("final", None)]


async def test_an_answer_without_counts_has_no_usage():
    async with Upstream(_script(True, _message(content="a"), {"done": True})) as upstream:
        assert "usage" not in await ask(_client(upstream), True, MESSAGES)


# --------------------------------------------------------------------- failures

@STREAMING
async def test_a_runner_that_died_is_an_error_answer(streaming):
    """HTTP 200, then an error: the agent loop asks once more before it falls back."""
    async with Upstream(_script(streaming, {"error": "runner terminated"})) as upstream:
        client = _client(upstream)
        hooks = Hooks(client)
        result = await ask(client, streaming, MESSAGES)
        with pytest.raises(LLMServerError, match="runner terminated"):
            await client.chat(MESSAGES)
    assert result["assistant"]["error"] == {"type": "ollama_api_error", "message": "Ollama: runner terminated"}
    assert hooks.post[0]["error"] == "Ollama: runner terminated"


@pytest.mark.parametrize("body", ["{}", "null", "[]", '"text"', "<html>log in</html>", ""])
async def test_a_whole_answer_that_holds_none_is_no_success(body):
    async with Upstream(status(200, body)) as upstream:
        client = _client(upstream)
        with pytest.raises(LLMConnectionError) as refused:
            await client.chat_tools(MESSAGES, [])
    assert (refused.value.provider, refused.value.model) == ("ollama", "m")


@STREAMING
@pytest.mark.parametrize("line", [{"message": "text", "done": True}, {"message": {"content": 5}, "done": True}])
async def test_a_line_in_another_shape_lets_the_next_profile_answer(streaming, line):
    """An error of another type would end the agent's run."""
    async with Upstream(_script(streaming, line)) as upstream:
        with pytest.raises(LLMServerError):
            await ask(_client(upstream), streaming, MESSAGES)


@STREAMING
async def test_a_count_that_is_missing_costs_the_answer_nothing(streaming):
    end = {**_message(content="ok"), "done": True, "prompt_eval_count": None, "eval_count": 3}
    async with Upstream(_script(streaming, end)) as upstream:
        result = await ask(_client(upstream), streaming, MESSAGES)
    assert result["assistant"]["content"] == "ok" and result["usage"] == {"cost": 0.0, "completion_tokens": 3}


@STREAMING
@pytest.mark.parametrize("first", [status(503, '{"error": "busy"}'), sse(then="drop")], ids=["5xx", "dropped"])
async def test_what_may_pass_is_asked_again(streaming, first):
    async with Upstream(first, _script(streaming, {**_message(content="ok"), **END})) as upstream:
        client = _client(upstream)
        hooks = Hooks(client)
        assert (await ask(client, streaming, MESSAGES))["assistant"]["content"] == "ok"
    assert [info["finish_reason"] for info in hooks.post] == ["retry", "stop"]


@STREAMING
async def test_a_timeout_is_not_asked_again(streaming):
    async with Upstream(silent()) as upstream:
        started = time.monotonic()
        with pytest.raises(LLMConnectionError):
            await ask(_client(upstream, timeout=0.3), streaming, MESSAGES)
        assert upstream.hits == 1 and time.monotonic() - started < 3, "the entry's timeout did not hold"


@pytest.mark.parametrize("entry, ssl_verify, timeout, checked", [
    ({"request_timeout": 30}, None, 30.0, True), ({"request_timeout": 600}, False, 600.0, False)])
async def test_the_entry_s_timeout_and_the_tls_setting_reach_the_connection(monkeypatch, entry, ssl_verify, timeout,
                                                                            checked):
    built = []

    class Recorded(httpx.AsyncClient):
        def __init__(self, **options):
            built.append(options)
            super().__init__(**options)

    monkeypatch.setattr(httpx, "AsyncClient", Recorded)
    async with Upstream(_script(False, {**_message(content="ok"), **END})) as upstream:
        client = build_ollama(LLMModelConfig(provider="ollama", model="m", ollama_mode="native",
                                             base_url=upstream.url, **entry), ssl_verify=ssl_verify)
        await client.chat_tools(MESSAGES, [])
    [options] = built
    assert options["timeout"] == httpx.Timeout(timeout)
    assert options["verify"].verify_mode == (ssl.CERT_REQUIRED if checked else ssl.CERT_NONE)


@pytest.mark.parametrize("text, wait, raised", [
    ("slow down", 7, LLMRateLimitError), ("You have reached your monthly usage limit", 120, LLMQuotaExhaustedError)])
async def test_a_429_says_how_long_and_whether_the_quota_is_spent(text, wait, raised):
    async with Upstream(status(429, json.dumps({"error": text}), {"Retry-After": str(wait)})) as upstream:
        with pytest.raises(LLMRateLimitError) as refused:
            await ask(_client(upstream), True, MESSAGES)
        assert upstream.hits == 1
    assert type(refused.value) is raised and refused.value.retry_after == wait


# ---------------------------------------------------------------------- cancel

@pytest.mark.parametrize("script", [silent(), sse(json.dumps(_message(content="a")).encode() + b"\n", then="hang")],
                         ids=["before the answer", "between two lines"])
async def test_a_stop_does_not_wait_for_the_next_line(script):
    """A model that is being loaded, or thinks unseen, sends nothing for minutes."""
    async with Upstream(script) as upstream:
        token = CancellationToken("r")
        running = asyncio.ensure_future(drain(_client(upstream, timeout=60.0).chat_tools_streaming(
            MESSAGES, [], cancellation_token=token)))
        while not upstream.hits:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)
        token.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, 3)
        await asyncio.wait_for(upstream.client_closed.wait(), 3)


async def test_a_stop_does_not_wait_for_what_the_model_can():
    """The question whether the model thinks goes ahead of the request."""
    async with Upstream(silent()) as upstream:
        client = _client(upstream, timeout=60.0)
        client._think = "low"
        token = CancellationToken("r")
        running = asyncio.ensure_future(client.chat_tools(MESSAGES, [], cancellation_token=token))
        while not upstream.hits:
            await asyncio.sleep(0.01)
        token.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(running, 3)
    assert "/api/show" in upstream.targets[0]


# ----------------------------------------------------------------- openai_compat

@pytest.mark.parametrize("declared, sent", [(None, "system"), ("user", "user")])
async def test_openai_compat_sends_no_role_a_template_may_drop(declared, sent):
    capabilities = ModelCapabilitiesConfig(streaming=False, **({"developer_role": declared} if declared else {}))
    turns = [ChatMessage(role=role, content=text)
             for role, text in (("user", "a"), ("developer", "3 steps left"), ("user", "b"))]
    answer = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]})
    async with Upstream(status(200, answer)) as upstream:
        client = build_ollama(LLMModelConfig(provider="ollama", model="m", base_url=f"{upstream.url}/v1",
                                             capabilities=capabilities))
        await client.chat(turns)
    [body] = upstream.bodies
    assert [turn["role"] for turn in body["messages"]] == ["user", sent, "user"]
