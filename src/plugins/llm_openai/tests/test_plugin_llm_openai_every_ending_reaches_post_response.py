"""Every way a request ends reaches its caller and post_llm_response, exactly once: the real SDK, a local server."""
import asyncio
import json

import httpx
import pytest

from agent_system.core.cancellation import CancellationToken
from agent_system.llm.models import (
    ChatMessage, LLMConnectionError, LLMQuotaExhaustedError, LLMRateLimitError, LLMServerError,
)
from plugins.llm_common.tests.llm_upstream import Hooks, Upstream, ask, silent, sse, status
from plugins.llm_openai.openai_client import OpenAIAsyncClient

MESSAGES = [ChatMessage(role="user", content="hi")]
USAGE = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
STREAMING = pytest.mark.parametrize("streaming", [True, False], ids=["stream", "whole"])


def event(data) -> bytes:
    return f"data: {data if isinstance(data, str) else json.dumps(data)}\n\n".encode()


def piece(finish_reason=None, **delta) -> bytes:
    return event({"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                  "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]})


USAGE_EVENT = event({"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices": [],
                     "usage": USAGE})


def answer(streaming: bool, text: str = "da", finish_reason: str = "stop"):
    if streaming:
        return sse(piece(content=text), piece(finish_reason), USAGE_EVENT, event("[DONE]"))
    return status(200, json.dumps({
        "id": "x", "object": "chat.completion", "created": 0, "model": "m", "usage": USAGE,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}]}))


def client_for(upstream: Upstream, *, attempts: int = 1, timeout: float = 5.0) -> OpenAIAsyncClient:
    return OpenAIAsyncClient(model="m", api_key="k", base_url=f"{upstream.url}/v1", timeout=timeout,
                             max_attempts=attempts, base_backoff=0, min_backoff=0)


def refusal(message: str, **fields) -> str:
    return json.dumps({"error": {"message": message, **fields}})


# ------------------------------------------------------------------ answers

@STREAMING
async def test_an_answer_and_its_end(streaming):
    async with Upstream(answer(streaming, "Hal", "length")) as upstream:
        client = client_for(upstream)
        hooks = Hooks(client)
        result = await ask(client, streaming, MESSAGES)
        await client.close()

    assert result["assistant"] == {"role": "assistant", "content": "Hal"}
    assert result["usage"] == USAGE and result["finish_reason"] == "length"
    [end] = hooks.post
    assert len(hooks.pre) == 1 and hooks.pre[0]["payload"] == upstream.bodies[0]
    assert (end.get("error"), end["usage"], end["finish_reason"], end["is_streaming"]) == (
        None, USAGE, "length", streaming)


async def test_chat_is_the_text_of_the_answer_and_reports_like_the_others():
    async with Upstream(answer(False)) as upstream:
        client = client_for(upstream)
        hooks = Hooks(client)
        assert await client.chat(MESSAGES) == "da"
    assert len(hooks.pre) == 1 and [info["usage"] for info in hooks.post] == [USAGE]


async def test_chat_raises_when_the_answer_is_an_error():
    async with Upstream(status(200, refusal("too long", code=400))) as upstream:
        with pytest.raises(LLMServerError, match="too long"):
            await client_for(upstream).chat(MESSAGES)


@STREAMING
async def test_an_error_in_a_200_that_may_pass_is_asked_again_and_another_is_the_answer(streaming):
    async with Upstream(status(200, refusal("busy", code=503)), status(200, refusal("too long", code=400))) as upstream:
        client = client_for(upstream, attempts=3)
        hooks = Hooks(client)
        result = await ask(client, streaming, MESSAGES)

    assert result["assistant"]["error"] == {"message": "too long", "type": "upstream_error_400", "retried": True}
    assert [info["error"] for info in hooks.post] == ["[RETRY 1/3] Server error (503): busy", "too long"]


async def test_a_200_without_an_answer_is_asked_again_and_then_the_server_s_error():
    async with Upstream(status(200, "{}")) as upstream:
        client = client_for(upstream, attempts=2)
        hooks = Hooks(client)
        with pytest.raises(LLMServerError, match="without choices"):
            await client.chat_tools(MESSAGES, [])
        assert upstream.hits == 2
    assert [info["finish_reason"] for info in hooks.post[:-1]] == ["retry"] and "without choices" in hooks.post[-1]["error"]


BUSY, FILTERED = {"code": 429, "message": "busy"}, {"code": 400, "message": "content filter"}


def failed_choice(streaming: bool, error: dict, **more):
    """An answer whose choice carries the error of the upstream, as a gateway that had begun it writes it."""
    message = {"role": "assistant", "content": "Hal", **more}
    choice = {"index": 0, "delta" if streaming else "message": message, "finish_reason": "error", "error": error}
    return sse(event({"choices": [choice]})) if streaming else status(200, json.dumps({"choices": [choice]}))


@STREAMING
@pytest.mark.parametrize("attempts", [1, 2])
@pytest.mark.parametrize("script", [
    lambda streaming: sse(event({"error": BUSY})) if streaming else status(200, json.dumps({"error": BUSY})),
    lambda streaming: status(200, refusal("busy", code="rate_limit_exceeded")),  # one body for a stream, too
    lambda streaming: failed_choice(streaming, BUSY),
], ids=["error", "named code", "on the choice"])
async def test_a_429_inside_a_200_is_the_same_rate_limit(streaming, script, attempts):
    """Only the typed error blocks the model for every agent, for as long as the limit lasts."""
    async with Upstream(script(streaming)) as upstream:
        client = client_for(upstream, attempts=attempts)
        hooks = Hooks(client)
        with pytest.raises(LLMRateLimitError) as limited:
            await asyncio.wait_for(ask(client, streaming, MESSAGES), 10)
        assert upstream.hits == attempts
    assert type(limited.value) is LLMRateLimitError and limited.value.retried is (attempts > 1)
    assert [info.get("finish_reason") == "retry" for info in hooks.post] == [True] * (attempts - 1) + [False]


@STREAMING
@pytest.mark.parametrize("error", [
    {"code": 429, "message": "You exceeded your current quota"},
    {"code": "insufficient_quota", "message": "Check your plan."},
    {"code": 429, "message": "Provider returned error", "metadata": {"raw": '{"code": "insufficient_quota"}'}},
], ids=["429", "named", "the upstream's own text"])
async def test_a_spent_quota_in_a_200_body_is_not_waited_on(streaming, error):
    body = {"error": error}
    async with Upstream(sse(event(body)) if streaming else status(200, json.dumps(body))) as upstream:
        with pytest.raises(LLMQuotaExhaustedError):
            await ask(client_for(upstream, attempts=2), streaming, MESSAGES)
        assert upstream.hits == 1


@STREAMING
async def test_the_answer_of_a_choice_that_failed_is_its_error(streaming):
    """Half a text beside an error is no answer."""
    async with Upstream(failed_choice(streaming, FILTERED)) as upstream:
        result = await ask(client_for(upstream, attempts=2), streaming, MESSAGES)
        assert upstream.hits == 1
    assert result["assistant"]["error"]["message"] == "content filter" and result["assistant"]["content"] == ""


async def test_the_calls_of_a_choice_that_failed_are_kept():
    """Gemini marks a malformed call beside usable ones as a failed choice."""
    made = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    async with Upstream(failed_choice(False, FILTERED, tool_calls=[made])) as upstream:
        result = await ask(client_for(upstream), False, MESSAGES)
    assert result["assistant"]["tool_calls"] == [made] and "error" not in result["assistant"]


# ------------------------------------------------------------------ refused after the retries

@STREAMING
@pytest.mark.parametrize("script, raised, error, hits", [
    (status(404, refusal("no such model")), httpx.HTTPStatusError, "HTTP 404: ", 1),
    (status(400, refusal("context_length_exceeded")), httpx.HTTPStatusError, "HTTP 400: ", 1),
    (status(500), LLMServerError, "HTTP 500", 2), (status(429), LLMRateLimitError, "Rate limit exceeded", 2),
    (silent(), LLMConnectionError, "", 2),
], ids=["404", "400", "5xx", "429", "timeout"])
async def test_a_refusal_raises_what_the_fallback_chain_reads_and_is_reported_once(streaming, script, raised, error,
                                                                                   hits):
    async with Upstream(script) as upstream:
        client = client_for(upstream, attempts=2, timeout=0.5)
        hooks = Hooks(client)
        with pytest.raises(raised) as refused:
            await ask(client, streaming, MESSAGES)
        assert upstream.hits == hits, "the SDK's own retries multiply the client's"
    *retries, end = hooks.post
    assert len(retries) == hits - 1 and all(info["finish_reason"] == "retry" for info in retries)
    assert end["error"].startswith(error) and end["error"] == str(refused.value) and end["is_streaming"] is streaming
    if raised is httpx.HTTPStatusError:
        assert "no such model" in end["error"] or "context_length_exceeded" in end["error"]


@STREAMING
@pytest.mark.parametrize("headers, body, raised, asked", [
    ({"x-ratelimit-reset-tokens": "6m0s", "x-ratelimit-remaining-tokens": "0"}, refusal("slow down"),
     LLMRateLimitError, 360.0),
    ({}, refusal("You exceeded your current quota", type="insufficient_quota"), LLMQuotaExhaustedError, None),
], ids=["a wait over the cap", "a spent quota"])
async def test_a_429_that_does_not_pass_soon_is_not_waited_on(streaming, headers, body, raised, asked):
    async with Upstream(status(429, body, headers)) as upstream:
        client = client_for(upstream, attempts=3)
        with pytest.raises(LLMRateLimitError) as limited:
            await asyncio.wait_for(ask(client, streaming, MESSAGES), 10)
        assert upstream.hits == 1
    assert type(limited.value) is raised
    assert limited.value.retry_after == asked and limited.value.retried is False


@STREAMING
async def test_the_timeout_of_a_stream_is_the_wait_for_its_next_piece(streaming):
    script = sse(piece(content="Hal"), then="hang") if streaming else silent()
    async with Upstream(script) as upstream:
        with pytest.raises(LLMConnectionError):
            await asyncio.wait_for(ask(client_for(upstream, timeout=0.4), streaming, MESSAGES), 5)


# ------------------------------------------------------------------ the stream's deltas

async def test_a_retry_after_deltas_tells_the_caller_to_start_over_once():
    async with Upstream(sse(piece(content="Hal"), then="drop"), status(500), answer(True, "ganz")) as upstream:
        client = client_for(upstream, attempts=3)
        events = [event async for event in client.chat_tools_streaming(MESSAGES, [])]

    assert [event["type"] for event in events] == ["content_delta", "stream_restart", "content_delta", "final"]
    assert events[-1]["assistant"]["content"] == "ganz"


# ------------------------------------------------------------------ cancel

@STREAMING
async def test_a_token_that_was_cancelled_before_sends_nothing_and_is_reported(streaming):
    async with Upstream(silent()) as upstream:
        client = client_for(upstream)
        hooks = Hooks(client)
        token = CancellationToken("req")
        token.cancel()
        with pytest.raises(asyncio.CancelledError):
            await ask(client, streaming, MESSAGES, cancellation_token=token)
        assert upstream.hits == 0
    assert [info["error"] for info in hooks.post] == ["Request cancelled by user"]


@STREAMING
@pytest.mark.parametrize("script", [silent(), sse(piece(content="Hal"), USAGE_EVENT, then="hang")],
                         ids=["before the answer", "in the answer"])
@pytest.mark.parametrize("by", ["token", "task"])
async def test_a_cancel_ends_the_request_and_its_connection(streaming, script, by):
    async with Upstream(script) as upstream:
        client = client_for(upstream, timeout=30)
        hooks = Hooks(client)
        token = CancellationToken("req")
        task = asyncio.create_task(ask(client, streaming, MESSAGES, cancellation_token=token))
        while not upstream.hits:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.2)
        (token if by == "token" else task).cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        await asyncio.wait_for(upstream.client_closed.wait(), 2)
    assert [info["error"] for info in hooks.post] == ["Request cancelled by user" if by == "token" else "cancelled"]


@STREAMING
async def test_a_cancel_that_comes_with_the_answer_closes_its_connection_too(streaming):
    async with Upstream(sse(piece(content="Hal"), then="hang")) as upstream:
        client = client_for(upstream)
        token = CancellationToken("req")

        async def cancel(response):
            token.cancel()

        client._client._client.event_hooks["response"].append(cancel)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(ask(client, streaming, MESSAGES, cancellation_token=token), 5)
        assert upstream.hits == 1
        await asyncio.wait_for(upstream.client_closed.wait(), 2)


async def test_a_cancelled_stream_is_reported_with_the_usage_that_came():
    async with Upstream(sse(USAGE_EVENT, piece(content="Hal"), then="hang")) as upstream:
        client = client_for(upstream)
        hooks = Hooks(client)
        token = CancellationToken("req")
        with pytest.raises(asyncio.CancelledError):
            async for _ in client.chat_tools_streaming(MESSAGES, [], cancellation_token=token):
                token.cancel()
    assert [info["usage"] for info in hooks.post] == [USAGE]


@STREAMING
async def test_a_cancel_ends_the_wait_for_a_retry(streaming):
    async with Upstream(status(500)) as upstream:
        client = OpenAIAsyncClient(model="m", api_key="k", base_url=f"{upstream.url}/v1", max_attempts=2,
                                   min_backoff=30)
        token = CancellationToken("req")
        hooks = Hooks(client, on_post=lambda info: token.cancel())
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(ask(client, streaming, MESSAGES, cancellation_token=token), 10)
    assert [info.get("finish_reason") for info in hooks.post] == ["retry", None]


@STREAMING
async def test_a_cancel_while_the_answer_is_reported_does_not_report_it_twice(streaming):
    def cancel(info):
        raise asyncio.CancelledError()

    async with Upstream(answer(streaming)) as upstream:
        client = client_for(upstream)
        hooks = Hooks(client, on_post=cancel)
        with pytest.raises(asyncio.CancelledError):
            await ask(client, streaming, MESSAGES)
    assert [info.get("error") for info in hooks.post] == [None]


async def test_a_stream_the_caller_abandons_is_reported_and_closed_at_once():
    async with Upstream(sse(piece(content="Hal"), then="hang")) as upstream:
        client = client_for(upstream)
        hooks = Hooks(client)
        stream = client.chat_tools_streaming(MESSAGES, [])
        assert (await stream.__anext__())["type"] == "content_delta"
        await stream.aclose()
        assert [info["error"] for info in hooks.post] == ["stream abandoned by the caller"]
        await asyncio.wait_for(upstream.client_closed.wait(), 2)


async def test_a_connection_the_server_keeps_open_after_the_answer_is_closed():
    events = piece(content="Hal"), piece("stop"), event("[DONE]")
    async with Upstream(sse(*events, then="hang")) as upstream:
        client = client_for(upstream)
        assert (await ask(client, True, MESSAGES))["assistant"]["content"] == "Hal"
        await asyncio.wait_for(upstream.client_closed.wait(), 2)
