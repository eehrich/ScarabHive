"""What a client's ``chat()`` hands on as the model's words, and what it raises."""
import pytest

from agent_system.llm.models import LLMServerError
from plugins.llm_common.answers import answer_text, error_answer, passing_failure


@pytest.mark.parametrize("result, text", [
    ({"assistant": {"content": "a"}}, "a"), ({"assistant": {"content": None}, "finish_reason": "stop"}, ""),
    ({"assistant": {"content": "cut"}, "finish_reason": "length"}, "cut"),
    ({"assistant": {"content": "cut"}, "finish_reason": "incomplete_stream"}, "cut"),
])
def test_a_text_is_handed_on(result, text):
    assert answer_text(result) == text


@pytest.mark.parametrize("result, said", [
    ({"assistant": {"content": "", "error": {"message": "HTTP 500"}}}, "HTTP 500"),
    ({"assistant": {"content": "", "error": {"type": "realtime_api_error"}}}, "realtime_api_error"),
    ({"assistant": {"error": "refused"}}, "refused"),
    ({"assistant": {"error": {"message": ""}}}, "the answer is an error"),
    ({"assistant": {"content": "half"}, "finish_reason": "content_filter", "refusal": "cyber"}, "filter: cyber"),
    ({"assistant": {"content": ""}, "finish_reason": "length"}, "length"),
    ({"assistant": {}, "finish_reason": "incomplete_stream"}, "incomplete_stream"),
])
def test_what_is_no_answer_raises(result, said):
    with pytest.raises(LLMServerError, match=said) as raised:
        answer_text(result, provider="p", model="m")
    assert (raised.value.provider, raised.value.model) == ("p", "m")


@pytest.mark.parametrize("error, status", [
    ({"code": 429, "message": "m"}, 429), ({"code": 500, "message": "m"}, 500), ({"code": "server_error"}, 0),
    ({"code": "x", "type": "server_error"}, 0), ("upstream timeout", 0), ({}, 0), ({"code": 408, "message": "m"}, 408),
])
def test_an_upstream_error_that_passes(error, status):
    failure = passing_failure(error, provider="p", model="m")
    assert (failure.status_code, failure.provider, failure.model) == (status, "p", "m") and str(failure)


def test_what_the_upstream_said_stands_beside_the_words_of_the_gateway():
    error = {"code": 502, "message": "Provider returned error", "metadata": {"raw": "no " + "x" * 10_000}}
    for said in (str(passing_failure(error)), error_answer(error)["error"]["message"]):
        assert said.startswith("Provider returned error: no xxx") and len(said) == 2000


@pytest.mark.parametrize("error", [
    {"code": 400, "message": "server error in your schema"}, {"code": "context_length_exceeded", "message": "m"},
    {"type": "invalid_request_error", "message": "the server says no"}, {"code": "content_filter"},
    {"code": 10054, "message": "m"},
])
def test_an_upstream_error_that_every_attempt_would_get(error):
    assert passing_failure(error) is None
