"""One request as the hooks see it: started once, ended once however it ends, each retry in between."""
from __future__ import annotations

import asyncio

import pytest

from agent_system.core.cancellation import CancellationToken
from agent_system.llm.models import LLMClient
from plugins.llm_common.request_end import RequestReport


class _Client(LLMClient):
    model = "m"

    def __init__(self):
        self.pre: list = []
        self.post: list = []

        async def pre(info):
            self.pre.append(info)

        async def post(info):
            self.post.append(info)

        self.set_llm_hooks(on_pre_request=pre, on_post_response=post)


class _Scope:
    def __init__(self, fails: bool = False):
        self.shown: list = []
        self.fails = fails

    async def progress(self, message):
        if self.fails:
            raise RuntimeError("status line gone")
        self.shown.append(message)


def _report(client, **kwargs):
    return RequestReport(client, "p", is_streaming=True, **kwargs)


async def test_an_answer_is_reported_once_with_what_the_client_says_about_it():
    client = _Client()
    async with _report(client) as request:
        await request.start("http://u/", {"model": "m"})
        request.usage = {"prompt_tokens": 1}
        await request.end(usage={"prompt_tokens": 2}, finish_reason="stop")
    [pre], [post] = client.pre, client.post
    assert pre["payload"] == {"model": "m"}
    for info in (pre, post):
        assert (info["provider"], info["model"], info["url"], info["is_streaming"]) == ("p", "m", "http://u/", True)
        assert info["timestamp_ms"] > 0
    assert (post["usage"], post["finish_reason"]) == ({"prompt_tokens": 2}, "stop")
    assert "error" not in post and post["duration_ms"] >= 0


@pytest.mark.parametrize("error, text", [
    (asyncio.CancelledError(), "cancelled"),
    (asyncio.CancelledError("Request cancelled by user"), "Request cancelled by user"),
    (KeyError(), "KeyError"),
    (ValueError("no choices"), "no choices"),
])
async def test_whatever_ends_the_request_is_reported_once_with_the_usage_so_far_and_travels_on(error, text):
    client = _Client()
    with pytest.raises(type(error)) as raised:
        async with _report(client) as request:
            await request.start("http://u/", {})
            request.usage = {"prompt_tokens": 7}
            raise error
    assert raised.value is error
    assert [(info["error"], info["usage"]) for info in client.post] == [(text, {"prompt_tokens": 7})]


async def test_a_stream_the_caller_leaves_is_reported():
    client = _Client()

    async def stream():
        async with _report(client) as request:
            await request.start("http://u/", {})
            yield 1

    chunks = stream()
    assert await anext(chunks) == 1
    await chunks.aclose()
    assert [info["error"] for info in client.post] == ["stream abandoned by the caller"]


async def test_an_end_already_reported_is_not_reported_again():
    client = _Client()
    with pytest.raises(ValueError):
        async with _report(client) as request:
            await request.start("http://u/", {})
            await request.end(error="HTTP 400: no")
            raise ValueError("the same, raised")
    assert [info["error"] for info in client.post] == ["HTTP 400: no"]


async def test_a_cancel_that_lands_in_the_hook_does_not_report_twice():
    client = _Client()
    calls = []

    async def post(info):
        calls.append(info)
        raise asyncio.CancelledError()

    client.set_llm_hooks(on_post_response=post)
    with pytest.raises(asyncio.CancelledError):
        async with _report(client) as request:
            await request.start("http://u/", {})
            await request.end(finish_reason="stop")
    assert len(calls) == 1


async def test_a_request_never_sent_reports_nothing_and_one_left_unreported_is_closed():
    client = _Client()
    with pytest.raises(ValueError):
        async with _report(client):
            raise ValueError("before the first byte")
    assert client.pre == client.post == []
    async with _report(client) as request:
        await request.start("http://u/", {})
        request.usage = {"prompt_tokens": 3}
    assert [info["usage"] for info in client.post] == [{"prompt_tokens": 3}]
    assert not client.post[0].get("error")


async def test_extra_fields_are_read_when_the_report_is_sent():
    client = _Client()
    pinned = True
    async with _report(client, extra=lambda: {"provider_pinned": pinned}) as request:
        await request.start("http://u/", {})
        pinned = False
        await request.end()
    assert (client.pre[0]["provider_pinned"], client.post[0]["provider_pinned"]) == (True, False)


async def test_a_retry_is_shown_logged_reported_and_waited_for(caplog, monkeypatch):
    client, scope = _Client(), _Scope()
    waits = []

    async def sleep(duration, token):
        waits.append((duration, token))

    monkeypatch.setattr(client, "_cancellable_sleep", sleep)
    token = CancellationToken("request")
    async with _report(client, status_scope=scope) as request:
        await request.start("http://u/", {})
        await request.retry("Server error (503)", 4.0, 1, 3, token, detail="upstream busy",
                            response_data={"error": 1})
        await request.end()
    assert scope.shown == ["Server error (503), retry 2/3 in 4s: m"]
    retry, end = client.post
    assert retry["error"] == "[RETRY 2/4] Server error (503): upstream busy"
    assert (retry["finish_reason"], retry["response_data"], retry["url"]) == ("retry", {"error": 1}, "http://u/")
    assert waits == [(4.0, token)]
    assert "upstream busy" in caplog.text
    assert "error" not in end


async def test_a_repair_repeats_the_request_without_a_wait(monkeypatch):
    client, scope = _Client(), _Scope()

    async def sleep(duration, token):
        raise AssertionError("nothing to wait for")

    monkeypatch.setattr(client, "_cancellable_sleep", sleep)
    async with _report(client, status_scope=scope) as request:
        await request.start("http://u/", {})
        await request.retry("Provider pin released", 0.0, 0, 3)
        await request.end()
    assert scope.shown == ["Provider pin released, retry 1/3: m"]


async def test_a_cancel_during_the_wait_ends_the_request():
    client, token = _Client(), CancellationToken("request")
    token.cancel()
    with pytest.raises(asyncio.CancelledError):
        async with _report(client) as request:
            await request.start("http://u/", {})
            await request.retry("Rate limit", 60.0, 0, 3, token)
    assert [info["finish_reason"] if "finish_reason" in info else info["error"] for info in client.post] == [
        "retry", "Request cancelled during retry wait"]


async def test_a_status_line_that_fails_does_not_end_the_request():
    client = _Client()
    async with _report(client, status_scope=_Scope(fails=True)) as request:
        await request.status("working")
    async with _report(client) as request:
        await request.status("nobody watches")
