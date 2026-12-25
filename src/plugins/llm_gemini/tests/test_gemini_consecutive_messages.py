"""Gemini takes no two turns of one role in a row: what a history has side by side becomes one turn."""
import pytest

from agent_system.llm.models import ChatMessage
from plugins.llm_gemini.gemini_utils import convert_openai_messages_to_gemini

PNG = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC")
IMAGE = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}
SENT_IMAGE = {"inlineData": {"mimeType": "image/png", "data": PNG}}
FALLBACK = [("user", ["Continue with the task."])]


def _user(content) -> ChatMessage:
    return ChatMessage(role="user", content=content)


def _call(name: str) -> dict:
    return {"id": f"id_{name}", "type": "function", "function": {"name": name, "arguments": "{}"}}


def _turns(*messages: ChatMessage) -> list:
    _, contents = convert_openai_messages_to_gemini([ChatMessage(role="system", content="Be brief."), *messages])
    return [(content["role"], [part.get("text", part) for part in content["parts"]]) for content in contents]


@pytest.mark.parametrize("contents, parts", [
    (["one", "two", "three"], ["one\n\ntwo\n\nthree"]),
    (["one", "", "two"], ["one\n\ntwo"]),
    ([[{"type": "text", "text": "Look:"}, IMAGE], "What is it?"], ["Look:", SENT_IMAGE, "What is it?"]),
    ([[IMAGE, {"type": "text", "text": "Look."}], "What is it?"], [SENT_IMAGE, "Look.\n\nWhat is it?"]),
    ([[{"type": "text", "text": "a"}, IMAGE, {"type": "text", "text": "b"}, IMAGE]], ["a", SENT_IMAGE, "b", SENT_IMAGE]),
], ids=["texts", "an empty one", "text behind an image", "text behind text", "one message stays as it is"])
def test_user_messages_in_a_row_are_one_turn(contents, parts):
    turns = _turns(_user("hi"), ChatMessage(role="assistant", content="Hello."), *map(_user, contents))
    assert turns == [("user", ["hi"]), ("model", ["Hello."]), ("user", parts)]


def test_the_results_of_one_round_are_one_turn():
    results = [ChatMessage(role="tool", content="r", tool_call_id=f"id_{name}", name=name) for name in ("a", "b")]
    turns = _turns(_user("hi"), ChatMessage(role="assistant", content=None, tool_calls=[_call("a"), _call("b")]), *results)
    assert [len(parts) for _, parts in turns] == [1, 2, 2]
    assert [part["functionResponse"]["name"] for part in turns[2][1]] == ["a", "b"]


@pytest.mark.parametrize("messages", [[], [_user("")], [_user(""), ChatMessage(role="assistant", content="")]],
                         ids=["system only", "an empty message", "empty turns"])
def test_a_request_without_a_turn_gets_one(messages):
    assert _turns(*messages) == FALLBACK
