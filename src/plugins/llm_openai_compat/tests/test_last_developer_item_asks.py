"""Developer notes on the two routes (``llm_common.developer_notes`` holds the rule)."""
from __future__ import annotations

import pytest

from agent_system.config.models.llm import ModelCapabilitiesConfig
from agent_system.llm.message_roles import NOTE_CLOSE, NOTE_OPEN
from agent_system.llm.models import ChatMessage
from plugins.llm_openai_compat.tests.compat_wire import Route


def _tagged(text: str) -> str:
    return f"{NOTE_OPEN}\n{text}\n{NOTE_CLOSE}"


STEP = [ChatMessage(role="system", content="You help."), ChatMessage(role="user", content="Read notes.txt."),
        ChatMessage(role="developer", content="first note"),
        ChatMessage(role="assistant", content="", tool_calls=[
            {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]),
        ChatMessage(role="tool", tool_call_id="c1", content="milk"),
        ChatMessage(role="developer", content="second note")]
NEXT_STEP = [*STEP, ChatMessage(role="assistant", content="It says milk."), ChatMessage(role="user", content="And now?")]


async def _sent(wire, route: Route, messages: list, **fields) -> list[dict]:
    wire.answers = [route.ok()]
    wire.bodies.clear()
    await route.client(**fields).chat(messages)
    return wire.sent["messages" if route.chats else "input"]


async def test_each_route_has_its_rung_and_a_request_never_ends_on_a_note(wire, route):
    """Chat Completions is spoken by servers that do not know the role: there a note is a system message."""
    behind_a_result = [*STEP[:2], *STEP[3:5], STEP[2], ChatMessage(role="user", content="go on"), STEP[5]]
    rows = await _sent(wire, route, behind_a_result)
    assert [(row["role"], row["content"]) for row in (rows[-3], rows[-1])] == [
        ("system" if route.chats else "developer", "first note"), ("user", _tagged("second note"))]


async def test_the_entry_can_lower_it(wire, route):
    rows = await _sent(wire, route, [*STEP[:3], ChatMessage(role="user", content="go on")],
                       capabilities=ModelCapabilitiesConfig(streaming=False, developer_role="user"))
    assert (rows[2]["role"], rows[2]["content"]) == ("user", _tagged("first note"))


@pytest.mark.parametrize("style", [None, "anthropic"])
async def test_the_next_request_begins_with_this_one(wire, route, style):
    this = await _sent(wire, route, STEP, prompt_cache_marker_style=style)
    following = await _sent(wire, route, NEXT_STEP, prompt_cache_marker_style=style)

    def unmarked(rows: list[dict]) -> list:
        """A marker is no part of the prompt: it moves with the conversation's tail."""
        return [{**row, "content": "".join(part["text"] for part in row["content"])}
                if isinstance(row.get("content"), list) else row for row in rows]

    assert unmarked(following)[:len(this)] == unmarked(this)


async def test_a_note_does_not_take_the_system_prompts_marker(wire):
    """As the last system message it would, and it changes with every step."""
    rows = await _sent(wire, Route("chat"), [*STEP[:3], ChatMessage(role="user", content="go on")],
                       prompt_cache_marker_style="anthropic", prompt_cache_mode="one_shot")
    assert rows[0]["content"][0]["cache_control"] and rows[2] == {"role": "system", "content": "first note"}
