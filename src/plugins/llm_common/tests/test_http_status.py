"""Which statuses are worth another attempt, and how long to wait for it."""
import time

import pytest

from plugins.llm_common.http_status import RETRYABLE_STATUS, body_error, body_rate_limit, retry_after_seconds


def test_a_header_of_digits_is_read_in_one_pass():
    """A search that tries every digit as the beginning of the number takes seconds for these, on the event loop."""
    start = time.process_time()
    assert retry_after_seconds("1" * 15_000 + "x") is None
    assert time.process_time() - start < 3
    assert retry_after_seconds("6m0.5s") == 360.5


def test_the_transient_cloudflare_codes_are_in_it():
    """520-524 are Cloudflare's, not the origin's: always worth another try."""
    assert {520, 521, 522, 523, 524} <= RETRYABLE_STATUS
    assert 400 not in RETRYABLE_STATUS and 401 not in RETRYABLE_STATUS, (
        "a refusal repeated is only time burned")


@pytest.mark.parametrize("error, says", [
    ({"code": 429, "message": "busy"}, "busy"),
    ({"code": 429, "message": ""}, "429"),
    ({"code": "429", "message": "busy"}, "busy"),
    ({"code": 429, "message": "Provider returned error", "metadata": {"raw": "insufficient_quota"}},
     "Provider returned error: insufficient_quota"),
    ({"code": 429, "message": "busy", "metadata": None}, "busy"),
    ({"code": "rate_limit_exceeded", "message": "busy"}, "rate_limit_exceeded: busy"),
    ({"code": "insufficient_quota", "message": "Check your plan."}, "insufficient_quota: Check your plan."),
    ({"code": "upstream_error", "message": "Too many requests"}, "upstream_error: Too many requests"),
    ({"code": "too_many_requests", "message": ""}, "too_many_requests"),
    ({"code": 1302, "message": "rate limit reached"}, "rate limit reached"),
    ({"code": 502, "message": "upstream: Too Many Requests"}, "upstream: Too Many Requests"),
    ({"code": None, "message": "model is temporarily rate-limited"}, "model is temporarily rate-limited"),
    ("Rate limit reached", "Rate limit reached"),
])
def test_a_rate_limit_inside_a_body_is_known_by_its_code_or_its_words(error, says):
    assert body_rate_limit(error) == says


@pytest.mark.parametrize("error", [
    None,
    {},
    {"code": 502, "message": "request req_84291 failed"},
    {"code": 400, "message": "at most 4290 tokens"},
    # A refusal by its number, whatever it quotes: asked again it says the same.
    {"code": 400, "message": "Tool 'get_rate_limit' has an invalid schema"},
    {"code": "403", "message": "flagged: how do I get around a rate limit"},
    {"code": 14290, "message": "backend unavailable"},
    {"code": "content_filter", "message": "blocked"},
    {"code": "9" * 5_000, "message": "no number a status can have"},
    {"code": "\u00b2", "message": "a digit that is no number"},
    {"code": 400, "message": "cannot generate, the prompt is moderated"},
    "backend unavailable",
], ids=lambda error: str(error)[:60].encode("ascii", "replace").decode())
def test_another_error_is_no_rate_limit(error):
    """A wrong yes costs minutes of waiting in front of an error that no wait helps."""
    assert body_rate_limit(error) is None


@pytest.mark.parametrize("body, error", [
    ({"error": {"code": 429}}, {"code": 429}),
    ({"error": "down", "choices": []}, "down"),
    ({"choices": [{"error": {"code": 429}, "message": {"content": ""}}]}, {"code": 429}),
    ({"choices": [{"error": {"code": 429}, "delta": {}}], "error": None}, {"code": 429}),
    # A malformed call beside usable ones is no reason to throw those away.
    ({"choices": [{"error": {"code": 502}, "message": {"tool_calls": [{"id": "c1"}]}}]}, None),
    ({"choices": [{"message": {"content": "hi"}}]}, None),
    ({"choices": None}, None),
    ({}, None),
])
def test_the_error_of_a_body_is_its_own_or_its_choice_s(body, error):
    """A gateway that has begun the choice when its upstream fails puts the error there."""
    assert body_error(body) == error
