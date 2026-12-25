"""What a Chat Completions answer is read as, in the shapes servers send it."""
import json

import httpx
import pytest

from agent_system.llm.models import LLMServerError
from plugins.llm_common.answers import AnswerFailed
from plugins.llm_common.chat_completions import ChatCompletionsAnswer


def delta(finish_reason=None, choice=None, **fields):
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": finish_reason, **(choice or {})}]}


def whole(finish_reason="stop", choice=None, **fields):
    return {"choices": [{"index": 0, "message": {"role": "assistant", **fields}, "finish_reason": finish_reason,
                         **(choice or {})}]}


def call(index, name=None, arguments=None, id=None):
    function = {key: value for key, value in (("name", name), ("arguments", arguments)) if value is not None}
    return {key: value for key, value in (("index", index), ("id", id), ("function", function)) if value is not None}


async def read(*objects, then=None, streamed=True):
    """The answer and the deltas a server's *objects* give; *then* is raised where the body would go on."""
    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            for data in objects:
                text = data if isinstance(data, str) else json.dumps(data)
                yield (f"data: {text}\n\n" if streamed else text).encode()
            if then:
                raise then

    answer = ChatCompletionsAnswer("p", "m")
    transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=Body()))
    async with httpx.AsyncClient(transport=transport) as http, http.stream("POST", "http://test/") as response:
        deltas = [event async for event in answer.read(response, None, 5.0)]
    return answer, deltas


STOP = delta("stop")


# ------------------------------------------------------------------ text and thinking

async def test_a_stream_and_a_whole_body_give_the_same_answer():
    usage = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
    streamed, deltas = await read(delta(reasoning_content="hm"), delta(content="Hal"), delta(content="lo"), STOP,
                                  {"choices": [], "usage": usage}, "[DONE]")
    body, _ = await read({**whole(content="Hallo", reasoning_content="hm"), "usage": usage}, streamed=False)

    assert streamed.result() == body.result() == {
        "assistant": {"role": "assistant", "content": "Hallo", "reasoning_content": "hm"}, "usage": usage,
        "finish_reason": "stop"}
    assert [(event["type"], event["delta"]) for event in deltas] == [
        ("thinking_delta", "hm"), ("content_delta", "Hal"), ("content_delta", "lo")]
    assert deltas[-1]["accumulated"] == "Hallo"


async def test_a_text_sent_as_parts_is_a_text():
    parts = [{"type": "text", "text": "Hal"}, {"type": "thinking", "thinking": []}, {"type": "text", "text": "lo"}]
    answer, _ = await read(delta(content=parts), delta("stop", content=[{"type": "text", "text": "!"}]))

    assert answer.result()["assistant"]["content"] == "Hallo!"


@pytest.mark.parametrize("beside", [None, {"content": "Hallo", "tool_calls": [call(0, "read", "{}", "c9")]}],
                         ids=["null", "the message so far"])
async def test_a_message_beside_the_deltas_is_not_read_again(beside):
    pieces = [delta(content="Hal", tool_calls=[call(0, "read", '{"a":', "c1")]),
              delta(content="lo", tool_calls=[call(0, arguments="1}")]), delta()]
    answer, _ = await read(*({"choices": [{**piece["choices"][0], "message": beside}]} for piece in pieces))

    assert answer.result()["assistant"]["content"] == "Hallo" and functions(answer) == [("c1", "read", '{"a":1}')]
    assert answer.result()["finish_reason"] == "incomplete_stream"


async def test_a_text_under_two_names_is_thought_once():
    answer, deltas = await read(delta(reasoning="hm", reasoning_content="hm"), delta("stop", content="a"))

    assert answer.result()["assistant"]["reasoning_content"] == "hm"
    assert [event["type"] for event in deltas] == ["thinking_delta", "content_delta"]


async def test_the_pieces_of_a_reasoning_block_are_put_together():
    answer, _ = await read(
        delta(reasoning="a", reasoning_details=[{"type": "reasoning.text", "index": 0, "text": "a"}]),
        delta(reasoning="b", reasoning_details=[{"type": "reasoning.text", "index": 0, "text": "b"}]),
        delta(reasoning_details=[{"type": "reasoning.text", "index": 0, "signature": "S"}]),
        delta(reasoning_details=[{"type": "reasoning.encrypted", "index": 1, "data": "X"}]), delta("stop", content="c"))

    assistant = answer.result()["assistant"]
    assert assistant["reasoning_details"] == [
        {"type": "reasoning.text", "index": 0, "text": "ab", "signature": "S"},
        {"type": "reasoning.encrypted", "index": 1, "data": "X"}]
    assert "reasoning_content" not in assistant, "the same text twice"


async def test_a_block_without_an_index_ends_at_its_signature():
    def piece(**fields):
        return delta(reasoning_details=[{"type": "reasoning.text", **fields}])

    answer, _ = await read(piece(text="a"), piece(text="b"), piece(signature="S1"), piece(text="c"),
                           piece(signature="S2"), STOP)

    assert [(block["text"], block["signature"]) for block in answer.result()["assistant"]["reasoning_details"]] == [
        ("ab", "S1"), ("c", "S2")]


async def test_the_blocks_of_a_whole_answer_stay_apart():
    blocks = [{"type": "reasoning.text", "index": 0, "text": "a"}, {"type": "reasoning.text", "index": 0, "text": "b"}]
    answer, _ = await read(whole(content="c", reasoning_details=blocks), streamed=False)

    assert answer.result()["assistant"]["reasoning_details"] == blocks


# ------------------------------------------------------------------ tool calls

def functions(answer):
    return [(one["id"], one["function"]["name"], one["function"]["arguments"])
            for one in answer.result()["assistant"]["tool_calls"]]


@pytest.mark.parametrize("pieces", [
    [call(0, "read", "", "c1"), call(0, arguments='{"a":'), call(0, arguments="1}"), call(1, "list", "{}", "c2")],
    [call(0, "read", '{"a":1}', "c1"), call(0, "list", "{}", "c2")],
    [call(None, "read", '{"a":', "c1"), call(None, arguments="1}"), call(None, "list", "{}", "c2")],
    [call(1, "read", '{"a":1}', "c1"), call(2, "list", "{}", "c2")],
    [call(0, "re", "", "c1"), call(0, "ad", '{"a":1}', "c1"), call(1, "list", "{}", "c2")],
    [call(0, "read", '{"a":', "c1"), call(0, "read", "1}", "c1"), call(1, "list", "{}", "c2")],
    [call(0, "read", '{"a":', "c1"), call(0, "", "1}", "other"), call(1, "list", "{}", "c2")],
], ids=["as documented", "all at 0", "no index", "from 1", "name in pieces", "name again", "id changes"])
async def test_two_calls_are_two_calls(pieces):
    answer, deltas = await read(*(delta(tool_calls=[piece]) for piece in pieces), delta("tool_calls"))

    assert functions(answer) == [("c1", "read", '{"a":1}'), ("c2", "list", "{}")]
    assert {event["index"] for event in deltas} == {0, 1}


async def test_the_calls_of_a_whole_answer_need_no_index():
    calls = [{"id": "c1", "function": {"name": "read", "arguments": {"a": 1}}},
             {"id": "c2", "function": {"name": "read", "arguments": None}}]
    answer, _ = await read(whole("tool_calls", content=None, tool_calls=calls), streamed=False)

    assert functions(answer) == [("c1", "read", '{"a": 1}'), ("c2", "read", "{}")]


async def test_a_call_without_an_id_gets_one_of_its_own():
    answer, _ = await read(delta(tool_calls=[call(0, "read", "{}"), call(1, "read", "{}")]), delta("tool_calls"))

    ids = [one[0] for one in functions(answer)]
    assert all(ids) and len(set(ids)) == 2


async def test_a_thought_signature_stays_on_its_call():
    signed = {**call(0, "read", "{}", "c1"), "extra_content": {"google": {"thought_signature": "S"}}}
    answer, _ = await read(delta(tool_calls=[signed]), delta("tool_calls"))

    assert answer.result()["assistant"]["tool_calls"][0]["extra_content"] == signed["extra_content"]


# ------------------------------------------------------------------ how it ended

@pytest.mark.parametrize("objects, reason", [
    ([delta(content="a"), delta("length")], "length"), ([delta(content="a")], "incomplete_stream"),
    ([delta("stop", content="a")], "stop"), ([delta(content="a"), "[DONE]"], None),
], ids=["length", "none", "stop", "only [DONE]"])
async def test_the_reason_of_the_end(objects, reason):
    answer, _ = await read(*objects)

    assert answer.result().get("finish_reason") == reason


@pytest.mark.parametrize("objects, why", [
    ([delta(refusal="I can't "), delta(refusal="help."), STOP], "I can't help."),
    ([delta(content="a", choice={"native_finish_reason": "SAFETY"}), delta("content_filter")], "SAFETY"),
    ([delta("content_filter", choice={"native_finish_reason": "content_filter"})], None),
], ids=["refusal with stop", "the upstream's word", "nothing said"])
async def test_a_refusal_is_a_content_filter_s_end_and_says_why(objects, why):
    result = (await read(*objects))[0].result()

    assert result["finish_reason"] == "content_filter" and result.get("refusal") == why


@pytest.mark.parametrize("complete", [True, False], ids=["behind the end", "before it"])
async def test_a_connection_that_drops_behind_a_complete_answer_takes_nothing_from_it(complete):
    objects = [delta(content="a"), *([STOP] if complete else [])]
    if complete:
        answer, _ = await read(*objects, then=httpx.ReadError("gone"))
        assert answer.result()["assistant"]["content"] == "a"
    else:
        with pytest.raises(httpx.ReadError):
            await read(*objects, then=httpx.ReadError("gone"))


# ------------------------------------------------------------------ answers that are none

@pytest.mark.parametrize("body, said", [
    ({}, "without choices"), ({"choices": []}, "without choices"), ("<html>Bad gateway</html>", "Bad gateway"),
    ({"choices": 1}, "unreadable"), ({"choices": [{"message": "text"}]}, "unreadable"),
])
async def test_a_body_that_holds_no_answer_is_worth_another_attempt(body, said):
    with pytest.raises(AnswerFailed, match=said) as failed:
        await read(body, streamed=False)
    assert failed.value.status_code == 0 and (failed.value.provider, failed.value.model) == ("p", "m")


async def test_a_stream_without_an_event_is_no_answer():
    with pytest.raises(AnswerFailed, match="without choices"):
        await read()


@pytest.mark.parametrize("error, status", [
    ({"code": 429, "message": "slow down"}, 429), ({"code": "rate_limit_exceeded", "message": "slow down"}, 429),
    ({"code": 502, "message": "bad gateway"}, 502), ({"code": "server_error", "message": "oops"}, 0),
    ({"code": None, "type": "overloaded_error", "message": "busy"}, 0),
    ({"code": "engine", "type": "server_error", "message": "oops"}, 0), ("upstream timeout", 0),
])
@pytest.mark.parametrize("place", ["body", "choice", "stream"])
async def test_an_upstream_error_that_passes_is_worth_another_attempt(error, status, place):
    objects = {"body": [{"error": error}], "choice": [whole("error", choice={"error": error}, content="Hal")],
               "stream": [delta(content="Hal"), {"error": error}]}[place]
    with pytest.raises(AnswerFailed) as failed:
        await read(*objects, streamed=place == "stream")
    assert failed.value.status_code == status and isinstance(failed.value, LLMServerError)


@pytest.mark.parametrize("error, kind", [
    ({"code": 400, "message": "too long"}, "upstream_error_400"),
    ({"code": "context_length_exceeded", "message": "too long"}, "upstream_error_context_length_exceeded"),
    ({"code": "content_filter", "message": "too long"}, "content_filter"),
])
async def test_an_error_of_the_request_itself_is_the_answer(error, kind):
    answer, _ = await read({"error": error}, streamed=False)

    assert answer.result()["assistant"] == {"role": "assistant", "content": "",
                                            "error": {"message": "too long", "type": kind}}
    assert answer.result(retried=True)["assistant"]["error"]["retried"] is True


async def test_an_end_with_error_and_no_word_why_names_the_upstream_s_own():
    with pytest.raises(AnswerFailed, match="MALFORMED_FUNCTION_CALL"):
        await read(delta("error", choice={"native_finish_reason": "MALFORMED_FUNCTION_CALL"}))


async def test_a_malformed_call_beside_a_good_one_does_not_cost_the_good_one():
    answer, _ = await read(whole("error", choice={"error": {"code": 502, "message": "malformed call"}},
                                 tool_calls=[{"id": "c1", "function": {"name": "read", "arguments": "{}"}}]),
                           streamed=False)

    assert functions(answer) == [("c1", "read", "{}")]


async def test_a_call_cut_by_an_error_is_no_answer():
    with pytest.raises(AnswerFailed):
        await read(delta(tool_calls=[call(0, "read", '{"a":', "c1")]), {"error": {"code": 502, "message": "gone"}})


LATE = {"code": 502, "message": "late"}


@pytest.mark.parametrize("event", [{"error": LATE}, delta(choice={"error": LATE})], ids=["body", "choice"])
async def test_an_error_behind_a_complete_stream_takes_nothing_from_it(event):
    answer, _ = await read(delta(content="a"), STOP, event)

    assert answer.result()["assistant"]["content"] == "a"


async def test_an_error_behind_an_end_without_an_answer_counts():
    with pytest.raises(AnswerFailed, match="late"):
        await read(STOP, {"error": LATE})


async def test_the_error_behind_an_end_with_error_is_the_one_that_counts():
    with pytest.raises(AnswerFailed) as failed:
        await read(delta("error", content="Hal"), {"error": {"code": 429, "message": "slow down"}})
    assert failed.value.status_code == 429


class Unread(Exception):
    """What a test raises where the reader has to have stopped."""


@pytest.mark.parametrize("before", [[delta(content="Hal")], [delta(content="Hal"), STOP]], ids=["half", "complete"])
async def test_nothing_is_awaited_behind_an_error(before):
    """Not every server closes the connection: the wait would be the whole read timeout, for each attempt."""
    try:
        await read(*before, {"error": LATE}, then=Unread())
    except AnswerFailed as failed:
        assert failed.status_code == 502 and len(before) == 1
    else:
        assert len(before) == 2


async def test_a_connection_dropped_behind_a_choices_error_leaves_that_error():
    with pytest.raises(AnswerFailed, match="late"):
        await read(delta(content="Hal", choice={"error": LATE}), then=httpx.ReadError("gone"))


@pytest.mark.parametrize("arguments", ["", '{"a":1}'], ids=["not begun", "whole"])
@pytest.mark.parametrize("code", [429, 502])
async def test_a_call_before_an_error_is_no_answer(arguments, code):
    """The next one may not have come, and a call without arguments would run as it is."""
    with pytest.raises(AnswerFailed) as failed:
        await read(delta(tool_calls=[call(0, "delete_all", arguments, "c1")]), {"error": {"code": code, "message": "no"}})
    assert failed.value.status_code == code


async def test_a_body_with_an_error_of_its_own_is_none_whatever_else_it_holds():
    body = whole("tool_calls", tool_calls=[{"id": "c1", "function": {"name": "read", "arguments": "{}"}}])
    with pytest.raises(AnswerFailed):
        await read({**body, "error": LATE}, streamed=False)


async def test_a_choice_that_stops_with_an_error_is_none():
    with pytest.raises(AnswerFailed):
        await read(delta("stop", choice={"error": LATE}))


async def test_a_call_without_arguments_beside_an_error_is_no_usable_one():
    with pytest.raises(AnswerFailed):
        await read(delta("error", tool_calls=[call(0, "delete_all", "", "c1")], choice={"error": LATE}))


async def test_what_a_gateway_says_beside_the_choices_is_kept():
    answer, _ = await read({**delta(content="a"), "provider": "one"}, {**STOP, "provider": None, "id": "x"})

    assert answer.envelope == {"provider": "one", "id": "x"}
