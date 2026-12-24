"""A model's thinking under each name that a provider gives it, read back and sent on (reading an answer of Chat
Completions: ``llm_common``)."""
from __future__ import annotations

import pytest

from agent_system.llm.models import ChatMessage
from agent_system.utils.reasoning_artifacts import thinking_text
from plugins.llm_openai_compat.tests.compat_wire import Route, chat_answer, message_item, responses_answer

QUESTION = ChatMessage(role="user", content="hi")


@pytest.mark.parametrize("item,said", [
    ({"summary": [], "content": [{"type": "reasoning_text", "text": "hm"}]}, "hm"),
    ({"summary": [{"type": "summary_text", "text": "hm"}]}, "hm"),
    ({"summary": [], "encrypted_content": "BLOB"}, "")], ids=["content", "summary", "encrypted"])
async def test_the_items_of_a_responses_answer_hold_it(wire, item, said):
    """Once: a copy on the message would store the same text again."""
    wire.answers = [responses_answer({"type": "reasoning", "id": "rs_1", **item}, message_item())]
    assistant = (await Route("responses").client().chat_tools([QUESTION], []))["assistant"]
    assert thinking_text(assistant) == said and "reasoning_content" not in assistant


@pytest.mark.parametrize("turn,echoed", [
    ({"reasoning_content": "hm"}, "hm"),
    ({"reasoning_details": [{"type": "reasoning.text", "text": "hm"}]}, "hm"),
    ({"reasoning_details": [{"type": "reasoning.summary", "summary": "hm"}]}, "hm"),
    ({}, "")])
async def test_the_declared_field_brings_it_back_from_wherever_it_lies(wire, turn, echoed):
    """DeepSeek refuses a turn without the field; an empty one costs it the chain of thought."""
    wire.answers = [chat_answer()]
    await Route("chat").client(assistant_reasoning_field="reasoning_content").chat(
        [QUESTION, ChatMessage(role="assistant", content="a", **turn), QUESTION])
    assert wire.sent["messages"][1]["reasoning_content"] == echoed


async def test_without_the_declaration_no_model_name_brings_it(wire):
    wire.answers = [chat_answer()]
    await Route("chat").client(model="deepseek-v4-pro", base_url="https://api.deepseek.com/v1").chat(
        [QUESTION, ChatMessage(role="assistant", content="a", reasoning_content="hm"), QUESTION])
    assert "reasoning_content" not in wire.sent["messages"][1]
