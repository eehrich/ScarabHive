"""A tool the request does not offer: its calls in the history are told as text, and their answers as a user's."""
import pytest

from agent_system.llm.models import ChatMessage
from plugins.llm_gemini.gemini_tool_filter import extract_available_tool_names, filter_unavailable_tool_calls


def _call(call_id, name, arguments="{}"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _answer(call_id, content):
    return {"role": "tool", "tool_call_id": call_id, "name": "x", "content": content}


@pytest.fixture(params=["dicts", "messages"])
def filtered(request):
    """The filter on dicts, as batch requests hold them, and on ``ChatMessage``."""
    def run(history, available):
        messages = history if request.param == "dicts" else [ChatMessage(**message) for message in history]
        kept = filter_unavailable_tool_calls(messages, available)
        return kept if request.param == "dicts" else [message.model_dump(exclude_none=True) for message in kept]
    return run


ASKED = {"role": "user", "content": "go"}


def test_a_history_whose_tools_are_offered_stays_as_it_is(filtered):
    history = [ASKED, {"role": "assistant", "content": "", "tool_calls": [_call("1", "read")]}, _answer("1", "42")]
    assert [m["role"] for m in filtered(history, {"read"})] == ["user", "assistant", "tool"]
    assert filter_unavailable_tool_calls(history, {"read"}) is history


@pytest.mark.parametrize("content, before", [
    ("I look.", "I look.\n"), (None, ""), ([{"type": "text", "text": "I look."}], "I look.\n")])
def test_a_call_is_told_by_the_model_and_its_answer_by_a_user(filtered, content, before):
    history = [ASKED, {"role": "assistant", "content": content, "tool_calls": [_call("1", "read", '{"key": "port"}')]},
               _answer("1", "port is 8000")]
    _, told, answer = filtered(history, set())
    assert told["role"] == "assistant" and not told.get("tool_calls")
    assert told["content"] == before + '[Previously called read with args: {"key": "port"}]'
    assert answer["role"] == "user" and answer["injected_by"] == "llm_gemini"
    assert answer["content"] == "[Answer of the tool read]\nport is 8000"
    assert not answer.get("tool_call_id") and not answer.get("name")


@pytest.mark.parametrize("then", [[], [{"role": "assistant", "content": "ok"}]])
def test_the_calls_of_offered_tools_stay_beside_their_answers(filtered, then):
    history = [ASKED, {"role": "assistant", "content": None, "tool_calls": [_call("1", "gone"), _call("2", "read")]},
               _answer("1", "a"), _answer("2", "b"), *then]
    _, told, kept, answer, *rest = filtered(history, {"read"})
    assert [call["id"] for call in told["tool_calls"]] == ["2"] and "Previously called gone" in told["content"]
    assert (kept["role"], kept["tool_call_id"]) == ("tool", "2")
    assert (answer["role"], answer["content"]) == ("user", "[Answer of the tool gone]\na")
    assert len(rest) == len(then)


def test_an_id_used_again_by_another_tool_leaves_the_offered_one_alone(filtered):
    history = [ASKED, {"role": "assistant", "content": None, "tool_calls": [_call("call_0", "read")]}, _answer("call_0", "1")]
    ghost = [{"role": "assistant", "content": None, "tool_calls": [_call("call_0", "ghost")]}, _answer("call_0", "none")]
    before, after = filtered(history, {"read"}), filtered(history + ghost, {"read"})
    assert after[:len(before)] == before, "the request is no continuation of the one before"
    assert [message["role"] for message in after[len(before):]] == ["assistant", "user"]


@pytest.mark.parametrize("call_id", [None, ""])
def test_calls_without_an_id_are_told_apart_by_the_tool(filtered, call_id):
    calls = [{**_call("", name), "id": call_id} for name in ("read", "gone")]
    history = [{"role": "assistant", "content": None, "tool_calls": calls},
               {"role": "tool", "name": "read", "content": "a"}, {"role": "tool", "name": "gone", "content": "b"}]
    told, kept, answer = filtered(history, {"read"})
    assert [call["function"]["name"] for call in told["tool_calls"]] == ["read"]
    assert (kept["role"], kept["content"]) == ("tool", "a")
    assert answer["content"] == "[Answer of the tool gone]\nb"


def test_a_call_without_an_answer_is_told_alone(filtered):
    [told] = filtered([{"role": "assistant", "content": None, "tool_calls": [_call("1", "read")]}], set())
    assert told["content"] == "[Previously called read with args: {}]"


@pytest.mark.parametrize("tools", [None, [], [{"type": "retrieval"}, {"type": "function"}]])
def test_no_function_is_no_name(tools):
    assert extract_available_tool_names(tools) == set()


def test_media_that_came_with_an_answer_is_named(filtered):
    media = [{"type": "image", "path": "a.png", "mime_type": "image/png", "description": "The login page"},
             {"type": "audio", "path": "a.wav", "mime_type": "audio/wav"}]
    history = [ASKED, {"role": "assistant", "content": None, "tool_calls": [_call("1", "shot")]},
               {**_answer("1", "done"), "multimodal_content": media}]
    *_, answer = filtered(history, set())
    assert answer["content"] == ("[Answer of the tool shot]\ndone\n"
                                 "[Not shown, it came with this answer: The login page, audio]")
    assert not answer.get("multimodal_content")
