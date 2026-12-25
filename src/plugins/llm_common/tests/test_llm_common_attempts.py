"""The shared attempt loop: which failure is asked again, after what wait, and what reaches the caller."""
import asyncio
import ssl

import httpx
import pytest

from agent_system.core.cancellation import CancellationToken
from agent_system.llm.models import (
    LLMClient, LLMConnectionError, LLMQuotaExhaustedError, LLMRateLimitError, LLMServerError,
)
from plugins.llm_common.answers import AnswerFailed
from plugins.llm_common.attempts import Attempts
from plugins.llm_common.request_end import RequestReport
from plugins.llm_common.tests.llm_upstream import Hooks


class Client(LLMClient):
    """The hooks and the wait of a real client, the wait only noted."""

    def __init__(self):
        self.model = "m"
        self.waits = []

    async def _cancellable_sleep(self, seconds, cancellation_token=None):
        self.waits.append(seconds)

    async def chat(self, *args, **kwargs):
        raise NotImplementedError

    async def chat_tools(self, *args, **kwargs):
        raise NotImplementedError


class Answer:
    def __init__(self):
        self.usage = None
        self.finish_reason = None
        self.text = ""

    def result(self, retried):
        return {"assistant": {"role": "assistant", "content": self.text}, "usage": self.usage, "retried": retried}


def status_error(status, headers=None, body="busy"):
    request = httpx.Request("POST", "http://test/v1")
    return httpx.HTTPStatusError(body, request=request,
                                 response=httpx.Response(status, headers=headers or {}, request=request))


async def run(*script, streaming=True, client=None, token=None, attempts=Attempts, **options):
    """Play one item of *script* per attempt: what is read before the answer or the exception that ends it."""
    client = client or Client()
    plays = iter(script)

    async def read(answer):
        for step in next(plays):
            if isinstance(step, BaseException):
                raise step
            if isinstance(step, dict):
                answer.usage = step
            else:
                answer.text += step
                yield {"type": "content_delta", "delta": step, "accumulated": answer.text}
        answer.finish_reason = "stop"

    options = {"retries": 3, "backoff": lambda number: 2.0 ** number, **options}
    async with RequestReport(client, "p", is_streaming=streaming) as report:
        await report.start("http://test", {})
        return [event async for event in attempts(report, token, **options).run(Answer, read)]


async def test_a_retry_after_deltas_tells_the_caller_to_start_over_once():
    events = await run(["Hal", httpx.ReadError("gone")], [httpx.ReadError("gone")], ["ganz"])

    assert [event["type"] for event in events] == ["content_delta", "stream_restart", "content_delta", "final"]
    assert events[-1]["assistant"]["content"] == "ganz" and events[-1]["retried"] is True


async def test_a_request_that_is_not_streamed_gives_its_final_alone():
    [final] = await run(["Hal", httpx.ReadError("gone")], ["ganz"], streaming=False)

    assert final["type"] == "final" and final["assistant"]["content"] == "ganz"


@pytest.mark.parametrize("error, raised", [
    (status_error(500), LLMServerError), (status_error(503), LLMServerError), (status_error(408), httpx.HTTPStatusError),
    (AnswerFailed("empty"), LLMServerError), (httpx.ReadTimeout("slow"), LLMConnectionError),
    (ssl.SSLError(1, "bad record mac"), LLMConnectionError),
], ids=["500", "503", "408", "no answer", "timeout", "tls record"])
async def test_what_passes_is_asked_again_and_then_raised_typed(error, raised):
    client = Client()
    with pytest.raises(raised):
        await run([error], [error], [error], client=client, retries=2)

    assert client.waits == [1.0, 2.0]


async def test_a_timeout_that_was_as_long_as_allowed_is_not_waited_out_again():
    client = Client()
    with pytest.raises(LLMConnectionError):
        await run([httpx.ReadTimeout("slow")], ["never asked"], client=client, repeat_timeouts=False)
    events = await run([httpx.ReadError("gone")], ["da"], client=client, repeat_timeouts=False)

    assert len(client.waits) == 1 and events[-1]["assistant"]["content"] == "da"


@pytest.mark.parametrize("error, raised", [
    (status_error(400), httpx.HTTPStatusError), (status_error(401), httpx.HTTPStatusError),
    (httpx.UnsupportedProtocol("no scheme"), LLMConnectionError), (KeyError("choices"), LLMServerError),
    (LLMConnectionError("a web page"), LLMConnectionError), (httpx.InvalidURL("port"), LLMServerError),
    (LLMServerError("nothing was sent"), LLMServerError),
], ids=["400", "401", "no scheme", "a bug", "typed already", "no URL", "never sent"])
async def test_what_does_not_pass_is_raised_at_once(error, raised):
    client = Client()
    with pytest.raises(raised):
        await run([error], ["never asked"], client=client)

    assert client.waits == []


async def test_a_failed_certificate_inside_an_sdk_s_error_is_not_asked_again():
    class SdkConnectionError(Exception):
        pass

    error = SdkConnectionError("Connection error.")
    error.__cause__ = ssl.SSLCertVerificationError(1, "certificate verify failed")
    client = Client()
    with pytest.raises(LLMConnectionError, match="certificate verify failed"):
        await run([error], ["never asked"], client=client, connection_errors=(SdkConnectionError,))

    assert client.waits == []


async def test_an_sdk_s_lost_connection_is_asked_again():
    class SdkConnectionError(Exception):
        pass

    events = await run([SdkConnectionError("Connection error.")], ["da"], connection_errors=(SdkConnectionError,))

    assert events[-1]["assistant"]["content"] == "da"


@pytest.mark.parametrize("headers, least", [({"retry-after": "7"}, 7.0), ({}, 5.0)], ids=["as asked", "none asked"])
async def test_a_rate_limit_waits_what_it_asks_for_and_a_little_more(headers, least):
    client = Client()
    await run([status_error(429, headers)], ["da"], client=client, rate_limit_wait=5.0)

    [wait] = client.waits
    assert least <= wait <= least * 1.25


async def test_a_margin_is_added_only_to_a_wait_that_was_named():
    for headers, least in (({"retry-after": "7"}, 9.0), ({}, 5.0)):
        client = Client()
        await run([status_error(429, headers)], ["da"], client=client, rate_limit_wait=5.0, rate_limit_margin=2.0)
        assert least <= client.waits[0] <= least * 1.25


async def test_a_wait_that_is_too_long_is_left_to_the_agent_loop():
    client = Client()
    with pytest.raises(LLMRateLimitError) as limited:
        await run([status_error(429, {"retry-after": "120"})], ["never asked"], client=client)

    assert client.waits == [] and limited.value.retry_after == 120 and limited.value.retried is False


async def test_a_rate_limit_has_its_own_number_of_retries():
    client = Client()
    hooks = Hooks(client)
    with pytest.raises(LLMRateLimitError) as limited:
        await run([status_error(429)], [status_error(429)], ["never asked"], client=client, rate_limit_retries=1)

    assert len(client.waits) == 1 and limited.value.retried is True
    assert hooks.post[0]["error"].startswith("[RETRY 1/2] Rate limited (429)")


async def test_a_rate_limit_after_another_failure_was_not_waited_out():
    """The agent loop may still wait for it once."""
    with pytest.raises(LLMRateLimitError) as limited:
        await run([status_error(503)], [status_error(429)], ["never asked"], rate_limit_retries=1)

    assert limited.value.retried is False


async def test_a_spent_quota_is_not_waited_on():
    client = Client()
    with pytest.raises(LLMQuotaExhaustedError):
        await run([status_error(429, body="You exceeded your current quota, insufficient_quota")], ["never asked"],
                  client=client)

    assert client.waits == []


@pytest.mark.parametrize("headers", [{"retry-after": "0"}, {"x-ratelimit-reset-tokens": "6ms"}, {}],
                         ids=["Retry-After 0", "another limit's reset", "none"])
async def test_a_spent_quota_is_one_whatever_limit_resets_soon(headers):
    client = Client()
    with pytest.raises(LLMQuotaExhaustedError):
        await run([status_error(429, headers, body="You exceeded your current quota")], ["never asked"], client=client)
    assert client.waits == []


async def test_a_quota_message_with_a_short_wait_of_its_own_is_a_throttle():
    client = Client()
    events = await run([status_error(429, {"retry-after": "3"}, body="You exceeded your current quota")], ["da"],
                       client=client)
    assert events[-1]["assistant"]["content"] == "da" and len(client.waits) == 1


async def test_an_error_that_is_already_typed_keeps_its_type_and_its_cause():
    typed, cause = LLMRateLimitError("slow down", provider="p", model="m", retry_after=9.0), ValueError("why")
    typed.__cause__ = cause
    with pytest.raises(LLMRateLimitError) as raised:
        await run([typed])
    assert raised.value is typed and typed.__cause__ is cause


async def test_every_retry_and_the_end_reach_the_hooks_and_only_the_end_has_the_usage():
    client = Client()
    hooks = Hooks(client)
    await run([{"total_tokens": 3}, "Hal", httpx.ReadError("gone")], ["da"], client=client)

    retry, end = hooks.post
    assert retry["finish_reason"] == "retry" and retry["error"] == "[RETRY 1/4] Connection lost: gone"
    assert not retry.get("usage")
    assert end["finish_reason"] == "stop" and end["usage"] is None, "the usage of a failed attempt was booked"


async def test_a_retry_shows_the_answer_that_was_none():
    class Showing(Attempts):
        def reported(self, answer):
            return {"response_data": {"text": answer.text}}

    client = Client()
    hooks = Hooks(client)
    await run(["Hal", httpx.ReadError("gone")], ["da"], client=client, attempts=Showing)
    assert [info["response_data"] for info in hooks.post] == [{"text": "Hal"}, {"text": "da"}]


async def test_an_api_s_own_words_stand_in_the_report_and_not_in_the_answer():
    class Verbose(Attempts):
        def reported(self, answer):
            return {"finish_reason": "END_OF_TURN", "response_data": {"id": 1}}

    client = Client()
    hooks = Hooks(client)
    events = await run([{"total_tokens": 3}, "da"], client=client, attempts=Verbose)
    [end] = hooks.post
    assert (end["finish_reason"], end["response_data"], end["usage"]) == ("END_OF_TURN", {"id": 1}, {"total_tokens": 3})
    assert "response_data" not in events[-1] and events[-1].get("finish_reason") != "END_OF_TURN"


class Picky(Attempts):
    """Asks again after an answer without text."""

    async def after_answer(self, answer):
        if answer.text == "":
            await self.again("Empty answer", 0)
            return True
        return False


@pytest.mark.parametrize("first", [[{"total_tokens": 3}, httpx.ReadError("gone")], [{"total_tokens": 3}]],
                         ids=["failed", "refused"])
async def test_a_cancel_in_the_next_attempt_does_not_report_the_usage_of_the_last(first):
    client = Client()
    hooks = Hooks(client)

    class Cancelled(Picky):
        async def again(self, *args, **kwargs):
            await super().again(*args, **kwargs)
            self.token.cancel()

    with pytest.raises(asyncio.CancelledError):
        await run(first, ["never asked"], client=client, token=CancellationToken("run"), attempts=Cancelled)

    assert [info["finish_reason"] for info in hooks.post[:-1]] == ["retry"]
    assert hooks.post[-1]["error"] and hooks.post[-1]["usage"] is None


async def test_a_cancel_after_the_usage_came_is_reported_with_it():
    client = Client()
    hooks = Hooks(client)
    with pytest.raises(asyncio.CancelledError):
        await run([{"total_tokens": 3}, asyncio.CancelledError()], client=client)

    [end] = hooks.post
    assert end["usage"] == {"total_tokens": 3}


async def test_a_failure_after_the_usage_came_is_reported_with_it():
    client = Client()
    hooks = Hooks(client)
    with pytest.raises(LLMConnectionError):
        await run([{"total_tokens": 3}, httpx.ReadError("gone")], client=client, retries=0)

    [end] = hooks.post
    assert end["usage"] == {"total_tokens": 3}


async def test_a_token_that_was_cancelled_before_asks_nothing():
    token = CancellationToken("run")
    token.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run(["never asked"], token=token)


async def test_an_answer_can_be_refused_after_it_came():
    client = Client()
    hooks = Hooks(client)
    events = await run([{"total_tokens": 3}], ["da"], client=client, attempts=Picky)

    assert events[-1]["assistant"]["content"] == "da"
    assert [info["finish_reason"] for info in hooks.post] == ["retry", "stop"]


async def test_a_caller_that_stops_reading_ends_the_attempt():
    closed = []
    client = Client()

    async def read(answer):
        try:
            yield {"type": "content_delta", "delta": "a"}
            await asyncio.sleep(3600)
        finally:
            closed.append(True)

    async with RequestReport(client, "p", is_streaming=True) as report:
        await report.start("http://test", {})
        events = Attempts(report, None, retries=0, backoff=lambda number: 0.0).run(Answer, read)
        await events.__anext__()
        await events.aclose()

    assert closed == [True]
