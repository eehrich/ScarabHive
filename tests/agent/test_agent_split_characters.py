"""A gateway that cuts the model's text at UTF-16 units sends an emoji as two deltas, half of it in each. Nothing that
writes UTF-8 takes a half: the session was not saved any more, no later request went out, the event stream broke."""

import json
from unittest.mock import AsyncMock

import pytest

from agent_system.config.models import (
    AgentConfig, AgentSystemConfig, LLMModelConfig, LLMProfile, LLMSystemConfig, ToolServerConfig,
)
from agent_system.llm import text_sanitizer
from agent_system.llm.text_sanitizer import WholeCharacterStream, whole_characters
from agent_system.servers.agent.server import Agent
from agent_system.tools.base import ToolServerRegistry

EMOJI = "\U0001f600"
FIRST, SECOND = "\ud83d", "\ude00"
ALONE = "\ufffd"


def _agent(**config):
    llm_system = LLMSystemConfig(
        models={"m": LLMModelConfig(provider="openai", model="m", api_key="fake-key")},
        profiles={"normal": LLMProfile(model_ref="m")}, default_profile="normal")
    server = ToolServerConfig(type="agent", enabled=True, agent_config=AgentConfig(max_steps=1, **config))
    return Agent("test_agent", AgentSystemConfig(llm_system=llm_system), server, ToolServerRegistry())


def _llm(thinking, answer, asked):
    async def stream(messages, tools, cancellation_token=None, status_scope=None):
        asked.append([m.content if hasattr(m, "content") else m["content"] for m in messages])
        for delta in thinking:
            yield {"type": "thinking_delta", "delta": delta}
        text = ""
        for delta in answer:
            text += delta
            yield {"type": "content_delta", "delta": delta, "accumulated": text}
        yield {"type": "final", "finish_reason": "stop", "usage": {},
               "assistant": {"role": "assistant", "content": text, "reasoning_content": "".join(thinking)}}

    llm = AsyncMock()
    llm.supports_streaming = lambda: True
    llm.chat_tools_streaming = stream
    return llm


@pytest.mark.parametrize("suggests", [False, True])     # with the filter of the suggested reply behind it
async def test_an_emoji_cut_in_half_reaches_everybody_whole(suggests):
    agent, asked = _agent(reply_suggestion=suggests), []
    agent.llm = _llm(["hm ", FIRST, SECOND + " so"], ["All green " + FIRST, SECOND, " -- done."], asked)

    events = [e async for e in agent.run_events("first", session_id="s1")]
    json.dumps(events, ensure_ascii=False, default=str).encode("utf-8")
    deltas = [e for e in events if e.get("type") == "thinking_delta"]
    assert "".join(e["delta"] for e in deltas) == f"All green {EMOJI} -- done."
    assert [e["accumulated"] for e in deltas] == ["All green ", f"All green {EMOJI}", f"All green {EMOJI} -- done."]
    assert "".join(e["delta"] for e in events if e.get("type") == "reasoning_delta") == f"hm {EMOJI} so"

    [e async for e in agent.run_events("second", session_id="s1")]
    assert f"All green {EMOJI} -- done." in asked[1], "fixture: the second call did not carry the first answer"
    json.dumps(asked[1], ensure_ascii=False).encode("utf-8")


def _through(events):
    stream = WholeCharacterStream()
    return [out for out in map(stream.event, events) if out is not None]


def test_a_half_that_stays_alone_is_replaced():
    events = _through([
        {"type": "thinking_delta", "delta": "a" + SECOND + "b", "accumulated": "a" + SECOND + "b"},
        {"type": "thinking_delta", "delta": FIRST, "accumulated": "a" + SECOND + "b" + FIRST},
        {"type": "thinking_complete", "assistant": {
            "content": "a" + SECOND + "b" + FIRST,
            "tool_calls": [{"function": {"name": "t", "arguments": '{"x": "' + FIRST + SECOND + '"}'}}]}}])

    assert [(e.get("delta"), e.get("accumulated")) for e in events[:-1]] == [(f"a{ALONE}b", f"a{ALONE}b")]
    assert events[-1]["assistant"] == {
        "content": f"a{ALONE}b{ALONE}",
        "tool_calls": [{"function": {"name": "t", "arguments": '{"x": "' + EMOJI + '"}'}}]}


def test_a_half_of_the_attempt_before_does_not_go_into_the_next():
    events = _through([
        {"type": "thinking_delta", "delta": "one" + FIRST, "accumulated": "one" + FIRST},
        {"type": "reasoning_reset"},
        {"type": "thinking_delta", "delta": "two", "accumulated": "two"}])
    assert events[-1] == {"type": "thinking_delta", "delta": "two", "accumulated": "two"}


@pytest.mark.parametrize("start", ["", FIRST + SECOND])
def test_a_delta_costs_its_own_length(monkeypatch, start):
    """The answer so far comes along with every delta: converted each time, a long answer costs its square."""
    converted = []
    monkeypatch.setattr(text_sanitizer, "whole_characters",
                        lambda value: converted.append(len(value)) or whole_characters(value))
    stream, text = WholeCharacterStream(), ""
    for delta in [start, *["word "] * 500]:
        text += delta
        event = stream.event({"type": "thinking_delta", "delta": delta, "accumulated": text})
    assert event["accumulated"] == whole_characters(text)
    assert sum(converted) <= len(text)
