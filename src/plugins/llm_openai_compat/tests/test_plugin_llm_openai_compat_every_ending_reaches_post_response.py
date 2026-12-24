"""Every way a request ends reaches post_llm_response exactly once.

The message debugger, the otel chat span and the cost readers only see what
the client reports there. A request cancelled mid-stream (tokens billed), or
refused after its retries, used to end with a pre_llm_request and no response
at all. Driven against a scripted HTTP server on 127.0.0.1 -- the real httpx
path, no mocks of the client.
"""
import asyncio
import json

import httpx
import pytest

from agent_system.config.models import LLMModelConfig
from agent_system.core.cancellation import CancellationToken
from agent_system.llm.models import LLMConnectionError, LLMQuotaExhaustedError, LLMRateLimitError, LLMServerError
from plugins.llm_openai_compat.httpx_client import HTTPXOpenAIClient, HTTPXTimeoutConfig
from plugins.llm_openai_compat.openai_responses_client import OpenAIResponsesClient
from plugins.llm_openai_compat.provider import _timeout_config

MESSAGES = [{"role": "user", "content": "hi"}]
USAGE = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}


def _chunk(event: dict | str) -> bytes:
    data = event if isinstance(event, str) else json.dumps(event)
    return f"data: {data}\n\n".encode()


def _content(text: str) -> bytes:
    return _chunk({"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]})


def status(code: int, body: str = "{}"):
    async def script(writer):
        raw = body.encode()
        writer.write(f"HTTP/1.1 {code} X\r\nContent-Type: application/json\r\n"
                     f"Content-Length: {len(raw)}\r\nConnection: close\r\n\r\n".encode() + raw)
        await writer.drain()
    return script


def sse(*events: bytes, then: str = "end", content_type: str = "text/event-stream"):
    """A chunked event stream; after the events: end it, hang, or drop the connection."""
    async def script(writer):
        writer.write(f"HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\n"
                     "Transfer-Encoding: chunked\r\n\r\n".encode())
        for event in events:
            writer.write(f"{len(event):X}\r\n".encode() + event + b"\r\n")
            await writer.drain()
        if then == "hang":
            await asyncio.sleep(3600)
        elif then == "end":
            writer.write(b"0\r\n\r\n")
            await writer.drain()
    return script


def silent():
    async def script(writer):
        await asyncio.sleep(3600)
    return script


class Upstream:
    """One script per connection, the last one repeated."""

    def __init__(self, *scripts):
        self.scripts = list(scripts)
        self.hits = 0
        self._tasks: set = set()

    async def __aenter__(self):
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        port = self._server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}/v1"
        return self

    async def __aexit__(self, *exc):
        for task in self._tasks:
            task.cancel()
        self._server.close()

    async def _serve(self, reader, writer):
        self._tasks.add(asyncio.current_task())
        head = await reader.readuntil(b"\r\n\r\n")
        length = next((int(line.split(b":")[1]) for line in head.split(b"\r\n")
                       if line.lower().startswith(b"content-length:")), 0)
        await reader.readexactly(length)
        script = self.scripts[min(self.hits, len(self.scripts) - 1)]
        self.hits += 1
        try:
            await script(writer)
        finally:
            writer.close()


class Hooks:
    def __init__(self, client, on_post=None):
        self.pre: list = []
        self.post: list = []

        async def pre(info):
            self.pre.append(info)

        async def post(info):
            self.post.append(info)
            if on_post:
                on_post(info)

        client.set_llm_hooks(on_pre_request=pre, on_post_response=post)


def chat_client(url: str, *, streaming: bool = True, read: float = 5.0, **kw) -> HTTPXOpenAIClient:
    kw.setdefault("max_retries", 0)
    kw.setdefault("rate_limit_max_retries", 0)
    return HTTPXOpenAIClient(
        model="m", api_key="k", base_url=url, retry_backoff=0,
        timeout_config=HTTPXTimeoutConfig(connect=2.0, read=read, write=2.0, pool=2.0),
        capabilities={"streaming": streaming}, **kw)


async def _drain(gen, on_chunk=None):
    async for chunk in gen:
        if on_chunk:
            on_chunk(chunk)


# ------------------------------------------------------------- cancellation

@pytest.mark.parametrize("with_usage", [False, True], ids=["no usage yet", "usage came"])
async def test_a_stream_cancelled_by_its_token_is_reported_once(with_usage):
    # the usage chunk first, so it has certainly been read when the text arrives
    events = ([_chunk({"choices": [], "usage": USAGE})] if with_usage else []) + [_content("Hal")]
    async with Upstream(sse(*events, then="hang")) as upstream:
        client = chat_client(upstream.url)
        hooks = Hooks(client)
        token = CancellationToken("req")
        gen = client.chat_tools_streaming(MESSAGES, [], cancellation_token=token)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(_drain(gen, lambda chunk: token.cancel()), 10)

    assert len(hooks.pre) == 1
    assert len(hooks.post) == 1, hooks.post
    info = hooks.post[0]
    assert "cancelled" in info["error"] and info["is_streaming"] is True
    assert info["usage"] == (USAGE if with_usage else None)


async def test_a_stream_whose_task_is_cancelled_is_reported_and_stays_cancelled():
    async with Upstream(sse(_content("Hal"), then="hang")) as upstream:
        client = chat_client(upstream.url)
        hooks = Hooks(client)
        started = asyncio.Event()
        task = asyncio.create_task(_drain(client.chat_tools_streaming(MESSAGES, []),
                                          lambda chunk: started.set()))
        await asyncio.wait_for(started.wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert task.cancelled()
    assert [info["error"] for info in hooks.post] == ["cancelled"]


async def test_a_non_streaming_request_whose_task_is_cancelled_is_reported():
    async with Upstream(silent()) as upstream:
        client = chat_client(upstream.url, streaming=False)
        hooks = Hooks(client)
        task = asyncio.create_task(client.chat_tools(MESSAGES, []))
        while upstream.hits == 0:
            await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert [(info["error"], info["is_streaming"]) for info in hooks.post] == [("cancelled", False)]


@pytest.mark.parametrize("make", [
    lambda url: chat_client(url, streaming=False, read=30.0),
    lambda url: _responses_client(url, streaming=False, read=30.0),
], ids=["chat completions", "responses"])
async def test_a_stop_ends_a_call_the_provider_has_not_answered(make):
    """A Stop only turns the token: a call nobody watches with it waits out the provider's silence."""
    async with Upstream(silent()) as upstream:
        client = make(upstream.url)
        hooks = Hooks(client)
        token = CancellationToken("req")
        call = asyncio.create_task(client.chat_tools(MESSAGES, [], cancellation_token=token))
        while upstream.hits == 0:
            await asyncio.sleep(0.02)
        token.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(call, 5)
    assert [(info["error"], info["is_streaming"]) for info in hooks.post] == [("Request cancelled by user", False)]


@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "no stream"])
async def test_a_token_cancelled_before_the_request_left_is_reported(streaming):
    async with Upstream(silent()) as upstream:
        client = chat_client(upstream.url, streaming=streaming)
        hooks = Hooks(client)
        token = CancellationToken("req")
        token.cancel()
        with pytest.raises(asyncio.CancelledError):
            await client.chat_tools(MESSAGES, [], cancellation_token=token)
        assert upstream.hits == 0
    assert len(hooks.pre) == 1
    assert [info["error"] for info in hooks.post] == ["Request cancelled by user"]


@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "no stream"])
async def test_a_cancel_while_the_answer_is_reported_does_not_report_it_twice(streaming):
    """The answer's own report is where the cancel lands: it must not turn into a second, failed one."""
    answer = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "da"},
                           "finish_reason": "stop"}], "usage": USAGE}
    script = (sse(_content("da"), _chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                         "usage": USAGE}), _chunk("[DONE]"))
              if streaming else status(200, json.dumps(answer)))

    def cancel_on_answer(info):
        if not info.get("error"):
            raise asyncio.CancelledError()

    async with Upstream(script) as upstream:
        client = chat_client(upstream.url, streaming=streaming)
        hooks = Hooks(client, on_post=cancel_on_answer)
        with pytest.raises(asyncio.CancelledError):
            await client.chat_tools(MESSAGES, [])
    assert len(hooks.post) == 1
    assert hooks.post[0].get("error") is None and hooks.post[0]["usage"] == USAGE


@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "no stream"])
async def test_a_cancel_during_the_retry_wait_is_reported(streaming):
    """The wait sits in an except branch, where the attempt's own handlers no longer catch."""
    script = sse(_content("Hal"), then="drop") if streaming else silent()
    async with Upstream(script) as upstream:
        client = chat_client(upstream.url, streaming=streaming, read=0.3, max_retries=1)
        client.retry_backoff = 30.0
        hooks = Hooks(client, on_post=lambda info: token.cancel())
        token = CancellationToken("req")
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(client.chat_tools(MESSAGES, [], cancellation_token=token), 10)
    assert len(hooks.post) == 2, hooks.post
    assert hooks.post[0]["finish_reason"] == "retry"
    assert hooks.post[1]["error"] == "Request cancelled during retry wait"


async def test_a_stream_the_caller_abandons_is_reported():
    async with Upstream(sse(_content("Hal"), then="hang")) as upstream:
        client = chat_client(upstream.url)
        hooks = Hooks(client)
        gen = client.chat_tools_streaming(MESSAGES, [])
        assert (await gen.__anext__())["type"] == "content_delta"
        await gen.aclose()
    assert [info["error"] for info in hooks.post] == ["stream abandoned by the caller"]


async def test_a_responses_stream_the_caller_abandons_is_reported():
    delta = _chunk({"type": "response.output_text.delta", "delta": "Hal"})
    async with Upstream(sse(delta, then="hang")) as upstream:
        client = _responses_client(upstream.url, streaming=True)
        hooks = Hooks(client)
        gen = client.chat_tools_streaming(MESSAGES, [])
        assert (await gen.__anext__())["type"] == "content_delta"
        await gen.aclose()
    assert [info["error"] for info in hooks.post] == ["stream abandoned by the caller"]


_UPSTREAM_ERROR = _chunk({"error": {"code": 502, "message": "Provider disconnected"},
                          "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "error"}]})
_FINISH_ERROR = _chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "error"}]})


@pytest.mark.parametrize("event, detail", [(_UPSTREAM_ERROR, "Provider disconnected"),
                                           (_FINISH_ERROR, "finish_reason error")],
                         ids=["error chunk", "finish_reason only"])
async def test_an_upstream_error_mid_stream_is_no_answer(event, detail):
    async with Upstream(sse(_content("Hal"), event, _chunk("[DONE]"))) as upstream:
        client = chat_client(upstream.url)
        hooks = Hooks(client)
        with pytest.raises(LLMConnectionError):
            await client.chat_tools(MESSAGES, [])
    assert len(hooks.post) == 1
    assert hooks.post[0]["error"] == f"Network/protocol error: Upstream error in stream: {detail}"


async def test_an_upstream_error_mid_stream_is_retried_from_scratch():
    good = sse(_content("ganz"), _chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
               _chunk("[DONE]"))
    async with Upstream(sse(_content("Hal"), _UPSTREAM_ERROR, _chunk("[DONE]")), good) as upstream:
        client = chat_client(upstream.url, max_retries=1)
        result = await client.chat_tools(MESSAGES, [])
    assert result["assistant"]["content"] == "ganz" and result["finish_reason"] == "stop"


# -------------------------------------------------- refused after the retries

def _body_error(code: int, message: str) -> bytes:
    return _chunk({"error": {"code": code, "message": message}})


@pytest.mark.parametrize("script, raised, error", [
    (status(400, '{"error": "bad"}'), httpx.HTTPStatusError, "HTTP 400"),
    (status(500, "boom"), LLMServerError, "HTTP 500"),
    (status(429, "slow down"), LLMRateLimitError, "Rate limit: slow down"),
    (sse(_body_error(429, "too many requests"), then="end"), LLMRateLimitError, "Upstream 429 body-error"),
    (sse(_body_error(400, "Provider returned error"), then="end"), httpx.HTTPStatusError, "Unrecoverable body-400"),
    (silent(), LLMConnectionError, "Request timed out"),
    (sse(_content("Hal"), then="drop"), LLMConnectionError, "Network/protocol error"),
], ids=["4xx", "5xx", "429", "body-429", "body-400", "timeout", "dropped"])
async def test_a_stream_refused_after_its_retries_is_reported(script, raised, error):
    async with Upstream(script) as upstream:
        client = chat_client(upstream.url, read=0.5)
        hooks = Hooks(client)
        with pytest.raises(raised):
            await client.chat_tools(MESSAGES, [])
    assert len(hooks.post) == 1, hooks.post
    assert hooks.post[0]["error"].startswith(error), hooks.post[0]["error"]
    assert hooks.post[0]["is_streaming"] is True


@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "no stream"])
@pytest.mark.parametrize("own_retries", [0, 1])
async def test_a_429_says_whether_the_client_already_waited_and_asked_again(streaming, own_retries):
    """The agent loop's short wait (rate_limit_retry_seconds) is for a 429 nobody waited on yet:
    after this client's own 429 retries it would only start that cycle over."""
    async with Upstream(status(429, "slow down")) as upstream:
        client = chat_client(upstream.url, streaming=streaming, rate_limit_max_retries=own_retries,
                             rate_limit_backoff=0)
        with pytest.raises(LLMRateLimitError) as limited:
            await client.chat_tools(MESSAGES, [])
        hits = upstream.hits
    assert hits == own_retries + 1, "fixture: the client did not retry as configured"
    assert limited.value.retried is bool(own_retries)


def _client_of(route: str, url: str, own_retries: int):
    """The Chat Completions or the Responses client, streaming or not, that asks again *own_retries* times."""
    streaming = route.endswith("stream")
    if route.startswith("responses"):
        return _responses_client(url, streaming=streaming, max_retries=own_retries)
    return chat_client(url, streaming=streaming, rate_limit_max_retries=own_retries, rate_limit_backoff=0)


@pytest.mark.parametrize("own_retries", [0, 1])
@pytest.mark.parametrize("error", [
    {"code": 429, "message": "too many requests"}, {"code": 429},
    {"code": "rate_limit_exceeded", "message": "slow down"}, {"code": "upstream", "message": "Rate limit reached"},
], ids=["both", "code only", "named code", "text only"])
@pytest.mark.parametrize("route", ["chat stream", "chat", "responses stream", "responses"])
async def test_a_body_429_says_whether_the_client_already_waited_and_asked_again(route, error, own_retries):
    """A gateway wraps its upstream's rate limit into a 200. As an error of the answer it only moved this run to
    another model for good; as the typed error it blocks the model for every agent, for as long as it lasts."""
    body = {"error": error}
    refusal = sse(_chunk(body)) if route.endswith("stream") else status(200, json.dumps(body))
    async with Upstream(refusal) as upstream:
        client = _client_of(route, upstream.url, own_retries)
        hooks = Hooks(client)
        with pytest.raises(LLMRateLimitError) as limited:
            if route.endswith("stream"):
                await _drain(client.chat_tools_streaming(MESSAGES, []))
            else:
                await client.chat_tools(MESSAGES, [])
        hits = upstream.hits
    assert hits == own_retries + 1, "fixture: the client did not retry as configured"
    assert limited.value.retried is bool(own_retries)
    assert len([info for info in hooks.post if info.get("finish_reason") != "retry"]) == 1


async def _ask(client, route: str) -> dict:
    """The final result of one question over *route*."""
    if not route.endswith("stream"):
        return await client.chat_tools(MESSAGES, [])
    return [chunk async for chunk in client.chat_tools_streaming(MESSAGES, [])][-1]


ROUTES = pytest.mark.parametrize("route", ["chat stream", "chat", "responses stream", "responses"])


@ROUTES
@pytest.mark.parametrize("error", [
    {"code": 429, "message": "You exceeded your current quota, please check your plan and billing details."},
    {"code": "insufficient_quota", "message": "Check your plan."},
    {"code": 429, "message": "Provider returned error",
     "metadata": {"raw": '{"error": {"code": "insufficient_quota"}}'}},
], ids=["429", "named", "upstream's own text"])
async def test_a_spent_quota_in_a_200_body_is_not_waited_on(route, error):
    """No wait helps it, as for the status 429: at once to the fallback chain."""
    body = {"error": error}
    refusal = sse(_chunk(body)) if route.endswith("stream") else status(200, json.dumps(body))
    async with Upstream(refusal) as upstream:
        with pytest.raises(LLMQuotaExhaustedError):
            await _ask(_client_of(route, upstream.url, 1), route)
        assert upstream.hits == 1


LIMITED = {"error": {"code": 429, "message": "busy"}}
CHOICE = {"index": 0, "finish_reason": "error", **LIMITED}


@pytest.mark.parametrize("route, refusal", [
    ("chat stream", status(200, json.dumps(LIMITED))), ("responses stream", status(200, json.dumps(LIMITED))),
    ("chat stream", status(200, "\n  \n" + json.dumps(LIMITED, indent=2))),
    ("chat stream", sse(_chunk(LIMITED).rstrip())), ("responses stream", sse(_chunk(LIMITED).rstrip())),
    ("chat stream", sse(_chunk(LIMITED).replace(b"data: ", b"data:"))),
    ("chat stream", sse(_chunk({"choices": [{**CHOICE, "delta": {"content": ""}}]}))),
    ("chat", status(200, json.dumps({"choices": [{**CHOICE, "message": {"role": "assistant", "content": ""}}]}))),
], ids=["one body, chat", "one body, responses", "one body, indented", "no last line end, chat",
        "no last line end, responses", "no blank after data:", "on the choice, stream", "on the choice"])
async def test_a_rate_limit_is_found_in_every_shape_a_200_gives_it(route, refusal):
    """Missed, it was an empty answer: the run went on with nothing, or ended."""
    async with Upstream(refusal) as upstream:
        client = _client_of(route, upstream.url, 1)
        hooks = Hooks(client)
        with pytest.raises(LLMRateLimitError):
            await _ask(client, route)
        assert upstream.hits == 2
    assert len([info for info in hooks.post if info.get("finish_reason") != "retry"]) == 1


async def test_another_error_in_the_last_unfinished_line_is_no_answer_either():
    async with Upstream(sse(_content("Hal"), _UPSTREAM_ERROR.rstrip())) as upstream:
        with pytest.raises(LLMConnectionError, match="Provider disconnected"):
            await chat_client(upstream.url).chat_tools(MESSAGES, [])


async def test_an_endpoint_that_does_not_stream_still_answers():
    """It ignores ``stream`` and sends the whole answer as one body, which was read as an empty stream."""
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    answer = {"choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": "da", "tool_calls": [call, {**call, "id": "c2"}]}}], "usage": USAGE}
    async with Upstream(status(200, json.dumps(answer, indent=1))) as upstream:
        client = chat_client(upstream.url)
        hooks = Hooks(client)
        result = await client.chat_tools(MESSAGES, [])
    assert result["assistant"]["content"] == "da" and result["usage"] == USAGE
    assert [made["id"] for made in result["assistant"]["tool_calls"]] == ["c1", "c2"]
    assert [(info.get("error"), info["finish_reason"], info["usage"]) for info in hooks.post] == [
        (None, "tool_calls", USAGE)]


async def test_the_last_event_counts_without_its_line_end():
    """The finish and the text of it: without the finish the answer counted as cut off."""
    last = _chunk({"choices": [{"index": 0, "delta": {"content": "llo"}, "finish_reason": "stop"}], "usage": USAGE})
    async with Upstream(sse(_content("Ha"), last.rstrip())) as upstream:
        result = await chat_client(upstream.url).chat_tools(MESSAGES, [])
    assert result["assistant"]["content"] == "Hallo"
    assert result["finish_reason"] == "stop" and result["usage"] == USAGE


async def test_a_stream_that_ends_after_a_long_silence_has_ended():
    """Its text is there: asked again only while it still sends keep-alives."""
    async def script(writer):
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n" + _content("Hal"))
        await writer.drain()
        await asyncio.sleep(0.4)

    async with Upstream(script) as upstream:
        result = await chat_client(upstream.url, stream_silence_timeout=0.1).chat_tools(MESSAGES, [])
    assert result["assistant"]["content"] == "Hal" and result["finish_reason"] == "incomplete_stream"


@pytest.mark.parametrize("extra, error", [
    ({"error": {"code": 502, "message": "Provider disconnected"}, "finish_reason": "error"},
     {"message": "Provider disconnected", "type": "upstream_error_502"}),
    ({"finish_reason": "stop"}, None),
], ids=["the choice failed", "error: null beside an answer"])
async def test_the_answer_of_a_choice_that_failed_is_its_error(extra, error):
    body = {"error": None, "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hal"}, **extra}]}
    async with Upstream(status(200, json.dumps(body))) as upstream:
        result = await chat_client(upstream.url, streaming=False).chat_tools(MESSAGES, [])
    assert result["assistant"].get("error") == error
    assert result["assistant"]["content"] == ("" if error else "Hal")


@pytest.mark.parametrize("streaming, refusal", [
    (True, status(429, "slow down")), (False, status(429, "slow down")),
    (True, sse(_body_error(429, "too many requests"), then="end")),
], ids=["stream", "no stream", "body-429"])
async def test_a_429_after_a_5xx_retry_was_not_waited_on(streaming, refusal):
    """A 5xx retry before the 429 is no 429 wait: the agent loop's short retry is still due."""
    async with Upstream(status(503, "busy"), refusal) as upstream:
        client = chat_client(upstream.url, streaming=streaming, max_retries=1,
                             rate_limit_max_retries=0, rate_limit_backoff=0)
        with pytest.raises(LLMRateLimitError) as limited:
            await client.chat_tools(MESSAGES, [])
        hits = upstream.hits
    assert hits == 2, "fixture: the 5xx was not retried"
    assert limited.value.retried is False


@pytest.mark.parametrize("route", ["chat", "responses"])
async def test_a_429_after_a_body_429_wait_was_waited_on(route):
    """The non-streaming body-429 retry sleeps too: the 429 after it is one the client waited on."""
    body = json.dumps({"error": {"code": 429, "message": "too many requests"}})
    async with Upstream(status(200, body), status(429, "slow down")) as upstream:
        client = _client_of(route, upstream.url, 1)
        with pytest.raises(LLMRateLimitError) as limited:
            await client.chat_tools(MESSAGES, [])
        hits = upstream.hits
    assert hits == 2, "fixture: the body-429 was not retried"
    assert limited.value.retried is True


@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "no stream"])
async def test_a_refusal_reaches_the_caller_as_the_status_error(streaming):
    """The agent server falls back to the next profile (and blocks a dead key or model) on
    httpx.HTTPStatusError; the streaming path used to hand over a plain Exception instead."""
    async with Upstream(status(404, '{"error": "no such model"}')) as upstream:
        client = chat_client(upstream.url, streaming=streaming)
        with pytest.raises(httpx.HTTPStatusError) as refused:
            await client.chat_tools(MESSAGES, [])
    assert refused.value.response.status_code == 404


async def test_a_non_streaming_request_that_never_got_through_is_reported():
    async with Upstream(silent()) as upstream:
        client = chat_client(upstream.url, streaming=False, read=0.5)
        hooks = Hooks(client)
        with pytest.raises(LLMConnectionError):
            await client.chat_tools(MESSAGES, [])
    assert [info["error"] for info in hooks.post] == ["Request failed after 1 attempts (ReadTimeout)"]


# ---------------------------------------------------------- Responses route

def _responses_client(url: str, streaming: bool, max_retries: int = 1, read: float = 5.0) -> OpenAIResponsesClient:
    return OpenAIResponsesClient(
        model="m", api_key="k", base_url=url, max_retries=max_retries, retry_backoff=0,
        capabilities={"streaming": streaming},
        timeout_config=HTTPXTimeoutConfig(connect=2.0, read=read, write=2.0, pool=2.0))


async def test_a_responses_stream_cancelled_by_its_token_is_reported_once():
    delta = _chunk({"type": "response.output_text.delta", "delta": "Hal"})
    async with Upstream(sse(delta, then="hang")) as upstream:
        client = _responses_client(upstream.url, streaming=True)
        hooks = Hooks(client)
        token = CancellationToken("req")
        gen = client.chat_tools_streaming(MESSAGES, [], cancellation_token=token)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(_drain(gen, lambda chunk: token.cancel()), 10)
    assert len(hooks.pre) == 1
    assert len(hooks.post) == 1 and "cancelled" in hooks.post[0]["error"]


async def test_a_responses_body_that_is_no_json_is_reported_as_a_retry():
    answer = {"output": [{"type": "message", "content": [{"type": "output_text", "text": "da"}]}],
              "usage": {"input_tokens": 7, "output_tokens": 3}}
    async with Upstream(status(200, "not json"), status(200, json.dumps(answer))) as upstream:
        client = _responses_client(upstream.url, streaming=False)
        hooks = Hooks(client)
        result = await client.chat_tools(MESSAGES, [])
    assert result["assistant"]["content"] == "da"
    assert len(hooks.pre) == 2
    assert [info.get("finish_reason") for info in hooks.post] == ["retry", None]


# ------------------------------------------------------------------ timeouts

def test_a_timeout_the_entry_does_not_set_falls_back_to_the_route_default():
    cfg = LLMModelConfig(provider="openai_responses", model="m", request_timeout=500,
                         httpx_timeouts={"connect": 3.0})
    timeouts = _timeout_config(cfg, default_read=600.0, default_write=30.0)
    assert (timeouts.connect, timeouts.read, timeouts.write, timeouts.pool) == (3.0, 500.0, 30.0, 5.0)


def test_a_timeout_the_entry_sets_wins():
    cfg = LLMModelConfig(provider="openai_httpx", model="m", request_timeout=500,
                         httpx_timeouts={"connect": 1.0, "read": 60.0, "write": 2.0, "pool": 4.0})
    timeouts = _timeout_config(cfg, default_read=180.0, default_write=10.0)
    assert (timeouts.connect, timeouts.read, timeouts.write, timeouts.pool) == (1.0, 60.0, 2.0, 4.0)


@pytest.mark.parametrize("timeouts", [None, {"connect": 3.0}], ids=["no httpx_timeouts", "partial"])
def test_without_a_request_timeout_the_route_default_applies(timeouts):
    """request_timeout has a model default (120): only one the entry sets may replace the route's own."""
    cfg = LLMModelConfig(provider="openai_responses", model="m", httpx_timeouts=timeouts)
    assert _timeout_config(cfg, default_read=600.0, default_write=30.0).read == 600.0


# ------------------------------------------------------------ stream restart

_STOP = _chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
_THINK = _chunk({"choices": [{"index": 0, "delta": {"reasoning": "hm"}, "finish_reason": None}]})


def _types(chunks):
    return [chunk["type"] for chunk in chunks]


async def _stream_of(client):
    return [chunk async for chunk in client.chat_tools_streaming(MESSAGES, [])]


_TOOL = _chunk({"choices": [{"index": 0, "delta": {"tool_calls": [
    {"index": 0, "id": "c1", "function": {"name": "read", "arguments": "{"}}]}, "finish_reason": None}]})


@pytest.mark.parametrize("first", [_content("Hal"), _THINK, _TOOL], ids=["content", "thinking", "tool call"])
async def test_a_retry_after_deltas_tells_the_caller_to_start_over_once(first):
    """Attempt one sends a delta and drops, attempt two fails before any, attempt three answers."""
    async with Upstream(sse(first, then="drop"), status(500),
                        sse(_content("ganz"), _STOP, _chunk("[DONE]"))) as upstream:
        client = chat_client(upstream.url, max_retries=2)
        chunks = await _stream_of(client)
    kinds = _types(chunks)
    assert kinds.count("stream_restart") == 1
    assert kinds[kinds.index("stream_restart") + 1:] == ["content_delta", "final"]
    assert chunks[-1]["assistant"]["content"] == "ganz"


async def test_a_retry_before_any_delta_sends_no_restart():
    async with Upstream(status(500), sse(_content("ganz"), _STOP, _chunk("[DONE]"))) as upstream:
        client = chat_client(upstream.url, max_retries=1)
        chunks = await _stream_of(client)
    assert _types(chunks) == ["content_delta", "final"]


def _completed(text: str) -> bytes:
    return _chunk({"type": "response.completed", "response": {
        "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}]}})


async def test_a_responses_retry_after_deltas_tells_the_caller_to_start_over_once():
    delta = _chunk({"type": "response.output_text.delta", "delta": "Hal"})
    good = sse(_chunk({"type": "response.output_text.delta", "delta": "ganz"}), _completed("ganz"),
               _chunk("[DONE]"))
    async with Upstream(sse(delta, then="drop"), status(500), good) as upstream:
        client = _responses_client(upstream.url, streaming=True)
        client.max_retries = 2
        chunks = await _stream_of(client)
    kinds = _types(chunks)
    assert kinds.count("stream_restart") == 1
    assert kinds[kinds.index("stream_restart") + 1:] == ["content_delta", "final"]


async def test_a_responses_retry_before_any_delta_sends_no_restart():
    good = sse(_chunk({"type": "response.output_text.delta", "delta": "ganz"}), _completed("ganz"),
               _chunk("[DONE]"))
    async with Upstream(status(500), good) as upstream:
        client = _responses_client(upstream.url, streaming=True)
        chunks = await _stream_of(client)
    assert _types(chunks) == ["content_delta", "final"]


# --------------------------------------------- Responses: one end per request

async def test_a_responses_cancel_during_the_retry_wait_is_reported():
    async with Upstream(status(500)) as upstream:
        client = _responses_client(upstream.url, streaming=False)
        client.retry_backoff = 30.0
        token = CancellationToken("req")
        hooks = Hooks(client, on_post=lambda info: token.cancel())
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(client.chat_tools(MESSAGES, [], cancellation_token=token), 10)
    assert [info.get("finish_reason") for info in hooks.post] == ["retry", None]
    assert hooks.post[1]["error"] == "Request cancelled during retry wait"


async def test_a_responses_failure_nobody_expected_is_reported_once():
    def broken(body_text):
        raise RuntimeError("detector broke")

    async with Upstream(status(400, "nope")) as upstream:
        client = _responses_client(upstream.url, streaming=False)
        client._is_reasoning_artifact_rejection = broken
        hooks = Hooks(client)
        with pytest.raises(RuntimeError):
            await client.chat_tools(MESSAGES, [])
    assert [info["error"] for info in hooks.post] == ["detector broke"]


async def test_a_responses_request_never_sent_reports_nothing():
    async with Upstream(silent()) as upstream:
        client = _responses_client(upstream.url, streaming=False)
        hooks = Hooks(client)
        token = CancellationToken("req")
        token.cancel()
        with pytest.raises(asyncio.CancelledError):
            await client.chat_tools(MESSAGES, [], cancellation_token=token)
    assert hooks.pre == [] and hooks.post == []


@pytest.mark.parametrize("script", [
    sse(_chunk({"type": "response.output_text.delta", "delta": "da"}), _completed("da"), _chunk("[DONE]")),
    sse(_chunk({"type": "response.output_text.delta", "delta": "da"})),
], ids=["answer", "no terminal event"])
async def test_a_responses_stream_closed_after_its_answer_reports_nothing_more(script):
    async with Upstream(script) as upstream:
        client = _responses_client(upstream.url, streaming=True)
        client.max_retries = 0
        hooks = Hooks(client)
        gen = client.chat_tools_streaming(MESSAGES, [])
        while (await gen.__anext__())["type"] != "final":
            pass
        await gen.aclose()
    assert len(hooks.post) == 1 and hooks.post[0].get("error") is None


@pytest.mark.parametrize("script, raised, error", [
    (status(400, "nope"), httpx.HTTPStatusError, "HTTP 400: nope"),
    (status(429, "slow down"), LLMRateLimitError, "HTTP 429: slow down"),
], ids=["4xx", "429"])
async def test_a_responses_refusal_is_reported_once(script, raised, error):
    async with Upstream(script) as upstream:
        client = _responses_client(upstream.url, streaming=False)
        hooks = Hooks(client)
        with pytest.raises(raised):
            await client.chat_tools(MESSAGES, [])
    assert [info["error"] for info in hooks.post] == [error]


GOOGLE_PER_MINUTE = json.dumps({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message":
    "Resource has been exhausted (e.g. check quota). quotaId: GenerateRequestsPerMinutePerProjectPerModel"}})
CAP_PAST_200 = json.dumps({"error": {"message": "x" * 250, "code": "insufficient_quota"}})


@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "no stream"])
@pytest.mark.parametrize("body, raised", [
    (GOOGLE_PER_MINUTE, LLMRateLimitError),       # "exhausted" and "quota", yet a short wait helps
    (CAP_PAST_200, LLMQuotaExhaustedError),       # the account cap is named after the first 200 characters
], ids=["per-minute throttle", "cap late in the body"])
async def test_a_429_is_a_quota_only_when_its_whole_body_names_an_account_cap(streaming, body, raised):
    """A quota blocks the model for everyone; a throttle only waits. The old check read 200 characters for both words."""
    async with Upstream(status(429, body)) as upstream:
        client = chat_client(upstream.url, streaming=streaming)
        with pytest.raises(LLMRateLimitError) as limited:
            await client.chat_tools(MESSAGES, [])
    assert type(limited.value) is raised, limited.value


@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "no stream"])
async def test_a_spent_quota_goes_to_the_fallback_without_the_rate_limit_waits(streaming):
    """Every call on a spent account waited out its 429 retries first, minutes with the default backoff."""
    async with Upstream(status(429, CAP_PAST_200)) as upstream:
        client = chat_client(upstream.url, streaming=streaming, rate_limit_max_retries=2, rate_limit_backoff=0)
        with pytest.raises(LLMQuotaExhaustedError) as spent:
            await client.chat_tools(MESSAGES, [])
        hits = upstream.hits
    assert hits == 1 and spent.value.retried is False, hits


def _answer_script(streaming: bool):
    answer = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "da"},
                           "finish_reason": "stop"}], "usage": USAGE}
    return (sse(_content("da"), _chunk({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                        "usage": USAGE}), _chunk("[DONE]"))
            if streaming else status(200, json.dumps(answer)))


@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "no stream"])
async def test_a_pinned_backends_cap_is_asked_once_more_without_the_pin(streaming, monkeypatch):
    """A cap behind a pin is often that one backend's: the model was blocked for everyone instead."""
    from plugins.llm_openai_compat import openrouter_routing as module

    async def pinned(*args, **kwargs):
        return {"order": ["One Backend"], "allow_fallbacks": False}

    monkeypatch.setattr(module, "routing_pinned_to_last_backend", pinned)
    async with Upstream(status(429, CAP_PAST_200), _answer_script(streaming)) as upstream:
        client = chat_client(upstream.url, streaming=streaming, rate_limit_max_retries=2, rate_limit_backoff=0)
        client._is_openrouter = True
        result = await client.chat_tools(MESSAGES, [])
        hits = upstream.hits
    assert hits == 2 and result["assistant"]["content"] == "da", (hits, result)


@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "no stream"])
async def test_a_cap_worded_429_with_a_short_retry_after_is_waited_out(streaming):
    """Google words its per-minute limit like a cap; a short Retry-After says it is a throttle."""
    body = json.dumps({"error": {"message": "You exceeded your current quota, please check your plan and billing"}})
    async def with_retry_after(writer):
        raw = body.encode()
        writer.write(f"HTTP/1.1 429 X\r\nContent-Type: application/json\r\nRetry-After: 0\r\n"
                     f"Content-Length: {len(raw)}\r\nConnection: close\r\n\r\n".encode() + raw)
        await writer.drain()

    async with Upstream(with_retry_after, _answer_script(streaming)) as upstream:
        client = chat_client(upstream.url, streaming=streaming, rate_limit_max_retries=2, rate_limit_backoff=0)
        result = await client.chat_tools(MESSAGES, [])
        hits = upstream.hits
    assert hits == 2 and result["assistant"]["content"] == "da", (hits, result)
