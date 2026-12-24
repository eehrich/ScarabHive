"""What the end of a failed request is raised as -- the types the agent loop's fallback chain reads."""
from __future__ import annotations

import ssl
from types import SimpleNamespace

import httpx
import pytest

from agent_system.llm.models import (
    LLMConnectionError, LLMQuotaExhaustedError, LLMRateLimitError, LLMServerError,
)
from plugins.llm_common.errors import asked_wait, status_of, typed_error


def _status_error(status: int, body: str = "no") -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "http://provider.test/")
    return httpx.HTTPStatusError(f"HTTP {status}: {body}", request=request,
                                 response=httpx.Response(status, text=body, request=request))


class _SdkError(Exception):
    """An SDK's status error: its own attribute, no httpx response."""

    def __init__(self, message: str, **attributes):
        super().__init__(message)
        self.__dict__.update(attributes)


def _typed(error, **kwargs):
    return typed_error(error, provider="p", model="m", **kwargs)


@pytest.mark.parametrize("error, status", [
    (_status_error(503), 503),
    (_SdkError("x", status_code=429), 429),
    (_SdkError("x", code=404), 404),
    (_SdkError("x", response=SimpleNamespace(status_code=500), status_code=200), 500),
    (_SdkError("x", code="insufficient_quota"), None),
    (_SdkError("x", code=1006), None),
    (_SdkError("x", status_code=True), None),
    (ValueError("429"), None),
])
def test_the_status_is_read_where_the_error_carries_one(error, status):
    assert status_of(error) == status


def test_a_429_blocks_the_model_and_carries_the_wait():
    typed = _typed(_status_error(429, "slow down"), retry_after=7.0, retried=True)
    assert type(typed) is LLMRateLimitError
    assert (typed.provider, typed.model, typed.retry_after, typed.retried) == ("p", "m", 7.0, True)
    assert "slow down" in str(typed)


def test_an_account_cap_is_told_from_a_throttle_by_the_words_or_by_the_caller():
    cap = "You have insufficient credits"
    assert type(_typed(_status_error(429, cap))) is LLMQuotaExhaustedError
    assert type(_typed(_status_error(429, cap), quota=False)) is LLMRateLimitError
    assert type(_typed(_status_error(429, cap), retry_after=20.0)) is LLMRateLimitError
    assert type(_typed(_status_error(429, "slow down"), quota=True)) is LLMQuotaExhaustedError
    assert type(_typed(_SdkError("x", code=429), message=cap)) is LLMQuotaExhaustedError


def test_a_5xx_carries_its_status_and_the_callers_status_wins():
    typed = _typed(_SdkError("overloaded", status_code=200), status=529)
    assert (type(typed), typed.status_code, typed.provider, typed.model) == (LLMServerError, 529, "p", "m")
    assert _typed(_status_error(502)).status_code == 502


def test_any_other_status_is_an_httpx_status_error():
    error = _status_error(404)
    assert _typed(error) is error
    typed = _typed(_SdkError("no such model", code=404))
    assert type(typed) is httpx.HTTPStatusError and typed.response.status_code == 404
    assert "no such model" in str(typed)
    answered = _status_error(401, "bad key").response
    typed = _typed(_SdkError("bad key", response=answered, status_code=401))
    assert typed.response is answered


@pytest.mark.parametrize("error", [
    httpx.ReadTimeout(""), httpx.ConnectError("refused"), ssl.SSLError(1, "bad record mac"), TimeoutError()])
def test_a_lost_connection_moves_on(error):
    typed = _typed(error)
    assert type(typed) is LLMConnectionError and type(error).__name__ in str(typed)
    assert (typed.provider, typed.model) == ("p", "m")


def test_an_sdks_own_connection_error_is_named_by_the_caller():
    class Lost(Exception):
        pass

    error = Lost("Connection error.")
    assert _typed(error) is error
    assert type(_typed(error, connection_errors=(Lost,))) is LLMConnectionError


def test_what_is_no_provider_failure_stays_as_it_is():
    error = KeyError("choices")
    assert _typed(error) is error


@pytest.mark.parametrize("headers, body, seconds", [
    ({"retry-after": "20", "x-ratelimit-reset-tokens": "6m0s"}, "", 20.0),
    ({"x-ratelimit-reset-tokens": "6m0s", "x-ratelimit-reset-requests": "8h"}, "", 360.0),
    ({"x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "8h", "x-ratelimit-reset-tokens": "1s"},
     "", 28800.0),
    ({}, "Please retry in 12.5s.", 12.5),
    ({}, "slow down", None),
], ids=["Retry-After", "the tokens' reset", "the requests' reset", "the text", "nothing"])
def test_the_wait_a_refusal_asks_for(headers, body, seconds):
    request = httpx.Request("POST", "http://provider.test/")
    error = httpx.HTTPStatusError(body or "HTTP 429", request=request,
                                  response=httpx.Response(429, headers=headers, request=request))
    assert asked_wait(error) == seconds
