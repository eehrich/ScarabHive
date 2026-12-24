"""Each way a request can end is reported to post_llm_response exactly once, on both routes.

The debugger and the cost records see only that report. The server is a real one on 127.0.0.1.
"""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from agent_system.config.models import LLMModelConfig
from agent_system.core.cancellation import CancellationToken
from agent_system.llm.models import LLMConnectionError, LLMRateLimitError, LLMServerError
from plugins.llm_common.tests.llm_upstream import Hooks, Upstream, ask, drain, silent, sse, status
from plugins.llm_openai_compat.httpx_client import HTTPXTimeoutConfig
from plugins.llm_openai_compat.provider import timeout_config
from plugins.llm_openai_compat.tests.compat_wire import USAGE, Route

MESSAGES = [{"role": "user", "content": "hi"}]
LIMITED = {"error": {"code": 429, "message": "too many requests"}}

both = pytest.mark.parametrize("streaming", [False, True], ids=["whole", "streamed"])


def _event(data: dict | str) -> bytes:
    return f"data: {data if isinstance(data, str) else json.dumps(data)}\n\n".encode()


def _answers(route: Route, streaming: bool, text: str = "ok"):
    said = route.ok(streaming, text)
    return sse(*map(_event, said)) if streaming else status(200, json.dumps(said))


def _client(route: Route, upstream: Upstream, streaming: bool, read: float = 5.0, **fields):
    limits = {"rate_limit_max_retries": fields.get("max_retries", 0), "rate_limit_backoff": 0.0} if route.chats else {}
    return route.client(streaming, base_url=upstream.url,
                        timeout_config=HTTPXTimeoutConfig(connect=2.0, read=read, write=2.0, pool=2.0),
                        **{"max_retries": 0, "retry_backoff": 0.0, **limits, **fields})


class TestACancel:
    async def test_of_a_running_stream(self, route):
        async with Upstream(sse(_event(route.piece("Hal")), then="hang")) as upstream:
            client, token = _client(route, upstream, True), CancellationToken("run")
            hooks = Hooks(client)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(drain(client.chat_tools_streaming(MESSAGES, [], cancellation_token=token),
                                             lambda chunk: token.cancel()), 10)
        [end] = hooks.post
        assert "cancelled" in end["error"] and end["is_streaming"] and len(hooks.pre) == 1

    async def test_the_tokens_it_had_cost_until_then_are_reported(self):
        usage, route = _event({"choices": [], "usage": USAGE}), Route("chat")
        async with Upstream(sse(usage, _event(route.piece("Hal")), then="hang")) as upstream:
            client, token = _client(route, upstream, True), CancellationToken("run")
            hooks = Hooks(client)
            with pytest.raises(asyncio.CancelledError):
                await drain(client.chat_tools_streaming(MESSAGES, [], cancellation_token=token),
                            lambda chunk: token.cancel())
        assert hooks.post[0]["usage"] == USAGE

    @both
    @pytest.mark.parametrize("by, said", [("task", "cancelled"), ("token", "Request cancelled by user")])
    async def test_while_the_server_is_silent(self, route, streaming, by, said):
        async with Upstream(silent()) as upstream:
            client, token = _client(route, upstream, streaming, read=30.0), CancellationToken("run")
            hooks = Hooks(client)
            task = asyncio.create_task(ask(client, streaming, MESSAGES, cancellation_token=token))
            while not upstream.hits:
                await asyncio.sleep(0.01)
            (task if by == "task" else token).cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
        assert [(end["error"], end["is_streaming"]) for end in hooks.post] == [(said, streaming)]

    @both
    async def test_before_the_request_left(self, route, streaming):
        token = CancellationToken("run")
        token.cancel()
        async with Upstream(silent()) as upstream:
            client = _client(route, upstream, streaming)
            hooks = Hooks(client)
            with pytest.raises(asyncio.CancelledError):
                await ask(client, streaming, MESSAGES, cancellation_token=token)
            assert not upstream.hits
        assert len(hooks.pre) == len(hooks.post) == 1

    @both
    async def test_while_the_answer_is_reported(self, route, streaming):
        """It is no second, failed end."""
        def cancel(end):
            raise asyncio.CancelledError

        async with Upstream(_answers(route, streaming)) as upstream:
            client = _client(route, upstream, streaming)
            hooks = Hooks(client, on_post=cancel)
            with pytest.raises(asyncio.CancelledError):
                await ask(client, streaming, MESSAGES)
        [end] = hooks.post
        assert not end.get("error") and end["usage"] == USAGE

    @both
    async def test_during_the_wait_for_another_attempt(self, route, streaming):
        async with Upstream(status(503)) as upstream:
            client, token = _client(route, upstream, streaming, max_retries=1, retry_backoff=30.0), CancellationToken("run")
            hooks = Hooks(client, on_post=lambda end: token.cancel())
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(ask(client, streaming, MESSAGES, cancellation_token=token), 10)
        retry, end = hooks.post
        assert retry["finish_reason"] == "retry" and "cancelled" in end["error"]


class TestAStreamItsCallerLeaves:
    async def test_before_the_answer(self, route):
        async with Upstream(sse(_event(route.piece("Hal")), then="hang")) as upstream:
            client = _client(route, upstream, True)
            hooks = Hooks(client)
            chunks = client.chat_tools_streaming(MESSAGES, [])
            assert (await anext(chunks))["type"] == "content_delta"
            await chunks.aclose()
            await asyncio.wait_for(upstream.client_closed.wait(), 5)
        assert [end["error"] for end in hooks.post] == ["stream abandoned by the caller"]

    @pytest.mark.parametrize("complete", [True, False])
    async def test_behind_it(self, route, complete):
        async with Upstream(_answers(route, True) if complete else sse(_event(route.piece("ok")))) as upstream:
            client = _client(route, upstream, True)
            hooks = Hooks(client)
            chunks = client.chat_tools_streaming(MESSAGES, [])
            while (await anext(chunks))["type"] != "final":
                pass
            await chunks.aclose()
        [end] = hooks.post
        assert not end.get("error")


class TestAFailure:
    @both
    @pytest.mark.parametrize("script,raised,said", [
        (status(400, '{"error": "bad tools"}'), httpx.HTTPStatusError, "bad tools"),
        (status(500, "boom"), LLMServerError, "boom"), (status(429, "slow down"), LLMRateLimitError, "slow down"),
        (status(200, json.dumps(LIMITED)), LLMRateLimitError, "too many requests"),
        (sse(_event(LIMITED).rstrip()), LLMRateLimitError, "too many requests"),
        (silent(), LLMConnectionError, "ReadTimeout"), (sse(then="drop"), LLMConnectionError, "RemoteProtocolError")],
        ids=["400", "500", "429", "429 in a 200", "429 as an event", "timeout", "dropped"])
    async def test_is_the_end_of_the_request(self, route, streaming, script, raised, said):
        async with Upstream(script) as upstream:
            client = _client(route, upstream, streaming, read=0.5)
            hooks = Hooks(client)
            with pytest.raises(raised):
                await ask(client, streaming, MESSAGES)
        [end] = hooks.post
        assert said in end["error"] and end["is_streaming"] is streaming and len(hooks.pre) == 1

    @both
    @pytest.mark.parametrize("first,then,waited", [
        (status(200, json.dumps(LIMITED)), status(200, json.dumps(LIMITED)), True),
        (status(200, json.dumps(LIMITED)), status(429, "slow down"), True), (status(503), status(429, "slow down"), False)],
        ids=["twice", "a 429 behind one in a 200", "a 429 behind an outage"])
    async def test_a_rate_limit_says_whether_the_client_waited_for_one(self, route, streaming, first, then, waited):
        """If it did, the agent loop does not begin that wait once more."""
        async with Upstream(first, then) as upstream:
            client = _client(route, upstream, streaming, max_retries=1)
            hooks = Hooks(client)
            with pytest.raises(LLMRateLimitError) as limited:
                await ask(client, streaming, MESSAGES)
            assert upstream.hits == 2, "fixture: the first one was not retried"
        assert limited.value.retried is waited
        assert [end.get("finish_reason") for end in hooks.post] == ["retry", None]


class TestAnotherAttempt:
    async def test_tells_the_caller_once_to_drop_what_it_had(self, route):
        """The first brought a delta, the second fails before any."""
        async with Upstream(sse(_event(route.piece("Hal")), then="drop"), status(500), _answers(route, True)) as upstream:
            chunks = [chunk["type"] async for chunk in _client(route, upstream, True, max_retries=2)
                      .chat_tools_streaming(MESSAGES, [])]
        assert chunks == ["content_delta", "stream_restart", "content_delta", "final"]

    async def test_says_nothing_where_nothing_came(self, route):
        async with Upstream(status(500), _answers(route, True)) as upstream:
            chunks = [chunk["type"] async for chunk in _client(route, upstream, True, max_retries=1)
                      .chat_tools_streaming(MESSAGES, [])]
        assert chunks == ["content_delta", "final"]


@pytest.mark.parametrize("entry,expected", [
    ({"request_timeout": 500, "httpx_timeouts": {"connect": 3.0}}, (3.0, 500.0, 30.0, 5.0)),
    ({"request_timeout": 500, "httpx_timeouts": {"connect": 1.0, "read": 60.0, "write": 2.0, "pool": 4.0}},
     (1.0, 60.0, 2.0, 4.0)),
    ({}, (10.0, 600.0, 30.0, 5.0)), ({"httpx_timeouts": {"connect": 3.0}}, (3.0, 600.0, 30.0, 5.0))])
def test_the_timeouts_an_entry_leaves_open_are_the_routes(entry, expected):
    """request_timeout has a default in the config model: only one the entry sets counts."""
    timeouts = timeout_config(LLMModelConfig(provider="openai_responses", model="m", **entry),
                              default_read=600.0, default_write=30.0)
    assert (timeouts.connect, timeouts.read, timeouts.write, timeouts.pool) == expected
