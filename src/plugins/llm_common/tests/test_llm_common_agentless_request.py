"""One request without an agent: what is repeated, how long it waits, and what the hooks hear of its end."""
from __future__ import annotations

import asyncio
import ssl

import httpx
import pytest

from agent_system.core.cancellation import CancellationToken
from plugins.llm_common import agentless
from plugins.llm_common.agentless import AgentlessRequest


class _Provider:
    """Answers from a list; an exception in it is raised instead."""

    def __init__(self, monkeypatch, *answers):
        self.answers, self.seen, self.waits, self.requests, self.responses = list(answers), [], [], [], []
        client = httpx.AsyncClient
        monkeypatch.setattr(agentless.httpx, "AsyncClient",
                            lambda **kwargs: client(transport=httpx.MockTransport(self._answer), **kwargs))

    def _answer(self, request):
        self.seen.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def no_waiting(self, monkeypatch):
        sleep = asyncio.sleep
        monkeypatch.setattr(asyncio, "sleep", lambda delay: (self.waits.append(delay), sleep(0))[1])

    def request(self):
        async def on_request(**info):
            self.requests.append(info)

        async def on_response(**info):
            self.responses.append(info)
        return AgentlessRequest("speech", "m", "http://provider.test/speak", {"model": "m"}, on_request, on_response)


async def _post(provider, **kwargs):
    options = {"headers": {"x-key": "k"}, "timeout": 5, "ssl_verify": True, "retries": 2, **kwargs}
    async with provider.request() as request:
        response = await request.post(json={"text": "hi"}, **options)
        await request.end(finish_reason="stop")
    return response


@pytest.fixture
def provider(monkeypatch):
    def build(*answers):
        provider = _Provider(monkeypatch, *answers)
        provider.no_waiting(monkeypatch)
        return provider
    return build


async def test_a_transient_failure_is_repeated_and_the_hooks_hear_every_attempt(provider):
    lost = httpx.ReadError("connection reset")
    provider = provider(lost, httpx.Response(529, text="overloaded"), httpx.Response(200, text="audio"))
    response = await _post(provider)

    assert response.text == "audio" and [r.headers["x-key"] for r in provider.seen] == ["k"] * 3
    assert provider.waits == [2.0, 4.0]
    assert provider.requests == [{"provider": "speech", "model": "m", "url": "http://provider.test/speak",
                                  "payload": {"model": "m"}}]
    retries, end = provider.responses[:-1], provider.responses[-1]
    assert [r["error"] for r in retries] == ["[RETRY 1/3] ReadError: connection reset",
                                             "[RETRY 2/3] HTTP 529: overloaded"]
    assert {r["finish_reason"] for r in retries} == {"retry"}
    assert end["finish_reason"] == "stop" and "error" not in end


@pytest.mark.parametrize("asked, waited", [("7", [7.0]), ("0", [2.0]), ("0.4", [1.0]), ("61", [])])
async def test_the_wait_is_the_providers_and_one_too_long_ends_the_retries(provider, asked, waited):
    provider = provider(httpx.Response(429, text="slow down", headers={"retry-after": asked}),
                        httpx.Response(200, text="audio"))
    response = await _post(provider)
    assert provider.waits == waited
    assert response.status_code == (200 if waited else 429)


async def test_the_last_answer_is_handed_on_whatever_its_status(provider):
    provider = provider(*[httpx.Response(503, text=f"down {n}") for n in range(3)])
    response = await _post(provider)
    assert response.text == "down 2" and len(provider.waits) == 2


async def test_a_refusal_is_not_repeated(provider):
    provider = provider(httpx.Response(400, text="bad voice"))
    assert (await _post(provider)).status_code == 400
    assert provider.waits == []


def _certificate_failure():
    error = httpx.ConnectError("certificate verify failed")
    error.__cause__ = ssl.SSLCertVerificationError(1, "certificate verify failed")
    return error


@pytest.mark.parametrize("error, repeated", [
    (_certificate_failure(), agentless.NETWORK_ERRORS),
    (httpx.ReadTimeout("too slow"), (httpx.ConnectError,)),
])
async def test_an_error_no_attempt_may_repeat_ends_the_request(provider, error, repeated):
    provider = provider(error)
    with pytest.raises(type(error)):
        await _post(provider, errors=repeated)
    assert len(provider.seen) == 1
    [end] = provider.responses
    assert end["error"] == f"{type(error).__name__}: {error}" and end["finish_reason"] == "error"


async def test_an_error_after_the_answer_is_reported_with_what_was_billed(provider):
    class Unusable(RuntimeError):
        usage = {"cost": 0.5}

    provider = provider()
    with pytest.raises(Unusable):
        async with provider.request():
            raise Unusable("no image in it")
    [end] = provider.responses
    assert end["error"] == "Unusable: no image in it" and end["usage"] == {"cost": 0.5}


async def test_a_cancel_landing_in_the_hook_reports_the_end_once():
    ends = []

    async def silent(**info):
        pass

    async def cancelled(**info):
        ends.append(info)
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        async with AgentlessRequest("speech", "m", "http://provider.test/", {}, silent, cancelled) as request:
            await request.end()
    assert len(ends) == 1


async def test_a_cancelled_run_sends_nothing(provider):
    provider, token = provider(httpx.Response(200)), CancellationToken("run")
    token.cancel()
    with pytest.raises(asyncio.CancelledError):
        await _post(provider, cancellation_token=token)
    assert provider.seen == [] and len(provider.responses) == 1


async def test_a_cancel_ends_the_wait_for_the_next_attempt(monkeypatch):
    provider = _Provider(monkeypatch, httpx.Response(503, text="down", headers={"retry-after": "30"}))
    token = CancellationToken("run")
    running = asyncio.ensure_future(_post(provider, cancellation_token=token))
    while not provider.responses:
        await asyncio.sleep(0.01)
    token.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(running, timeout=5)
    assert [r.get("finish_reason") for r in provider.responses] == ["retry", "error"]


@pytest.mark.parametrize("body, waited", [
    ('{"error": {"details": [{"retryDelay": "17s"}]}}', [17.0]),
    ('{"error": {"message": "You exceeded your current quota", "details": [{"retryDelay": "17s"}]}}', [17.0]),
    ('{"error": {"message": "You exceeded your current quota. Quota: GenerateRequestsPerDayPerModel"}}', []),
])
async def test_a_wait_in_the_body_counts_and_a_spent_quota_ends_the_retries(provider, body, waited):
    provider = provider(httpx.Response(429, text=body), httpx.Response(200, text="audio"))
    response = await _post(provider)
    assert provider.waits == waited and response.status_code == (200 if waited else 429)


async def test_a_password_in_the_address_is_not_shown(monkeypatch):
    provider = _Provider(monkeypatch, httpx.Response(200))
    request = provider.request()
    request = AgentlessRequest("speech", "m", "http://user:secret@provider.test/speak", {},
                               request._notify_request, request._notify_response)
    async with request:
        await request.post(json={}, headers={}, timeout=5, ssl_verify=True, retries=0)
        await request.end()
    assert {info["url"] for info in provider.requests + provider.responses} == {"http://provider.test/speak"}
    assert provider.seen[0].headers["authorization"].startswith("Basic ")
