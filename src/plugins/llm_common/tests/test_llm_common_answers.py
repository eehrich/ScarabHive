"""What a client's ``chat()`` hands on as the model's words, and what it raises."""
import pytest

from agent_system.llm.models import LLMServerError
from plugins.llm_common.answers import answer_text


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
