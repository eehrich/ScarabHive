"""A client that retries from scratch after deltas went out says so with
`stream_restart`: the call's buffers start over and the chat is told to empty
the step's thinking -- else the retried reasoning was shown twice and fed the
loop detectors and llm_progress hooks twice."""

from itertools import groupby
from unittest.mock import AsyncMock

import pytest

from agent_system.config.models import (
    AgentConfig, AgentSystemConfig, LLMModelConfig, LLMProfile, LLMSystemConfig, ToolServerConfig,
)
from agent_system.llm.models import LLMServerError
from agent_system.servers.agent.server import Agent
from agent_system.tools.base import ToolServerRegistry
from test_reasoning_loop_wiring import LOOP_LINE, thinking


def _agent():
    llm_system = LLMSystemConfig(
        models={"m": LLMModelConfig(provider="openai", model="m", api_key="fake-key")},
        profiles={"normal": LLMProfile(model_ref="m"), "other": LLMProfile(model_ref="m")}, default_profile="normal")
    config = ToolServerConfig(type="agent", enabled=True,
                              agent_config=AgentConfig(max_steps=1, llm_profile=["normal", "other"]))
    return Agent("test_agent", AgentSystemConfig(llm_system=llm_system), config, ToolServerRegistry())


def _llm():
    async def stream(messages, tools, cancellation_token=None, status_scope=None):
        yield {"type": "thinking_delta", "delta": "first try"}
        yield {"type": "content_delta", "delta": "hel", "accumulated": "hel"}
        yield {"type": "stream_restart"}
        yield {"type": "thinking_delta", "delta": "second try"}
        yield {"type": "content_delta", "delta": "hello", "accumulated": "hello"}
        yield {"type": "final", "finish_reason": "stop", "usage": {},
               "assistant": {"role": "assistant", "content": "hello"}}

    llm = AsyncMock()
    llm.supports_streaming = lambda: True
    llm.chat_tools_streaming = stream
    return llm


async def test_a_restart_empties_the_steps_thinking_and_the_call_starts_over():
    agent = _agent()
    agent.llm = _llm()
    events = [e async for e in agent.run_events("do it", session_id="s1")]
    kinds = [e.get("type") for e in events if e.get("type") in ("reasoning_delta", "reasoning_reset")]
    assert kinds == ["reasoning_delta", "reasoning_reset", "reasoning_delta"]
    reset = next(e for e in events if e.get("type") == "reasoning_reset")
    assert reset["step"] == 1


ANSWER = {"type": "final", "assistant": {"role": "assistant", "content": "hello"}}
BODY_ERROR = {"type": "final", "assistant": {"error": {"message": "upstream hiccup", "type": "server_error"}}}


STARTS_OVER = ["reasoning_delta", "reasoning_reset", "reasoning_delta"]


@pytest.mark.parametrize("first_try, expected", [
    ([*thinking("first try"), BODY_ERROR], STARTS_OVER),
    ([*thinking("first try"), LLMServerError("504", status_code=504)], STARTS_OVER),
    ([*thinking(LOOP_LINE * 900), ANSWER], STARTS_OVER),
    ([BODY_ERROR], ["reasoning_delta"]),
], ids=["error in the body", "half a stream, then the fallback", "reasoning loop", "nothing thought yet"])
async def test_when_the_run_asks_again_the_steps_thinking_starts_over(first_try, expected):
    """The page adds every reasoning delta of a step to the last: without a reset the failed attempt's stay."""
    tries = [first_try, [*thinking("second try"), ANSWER]]

    async def stream(messages, tools, cancellation_token=None, status_scope=None):
        for chunk in tries.pop(0):
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    def client():
        llm = AsyncMock()
        llm.supports_streaming = lambda: True
        llm.chat_tools_streaming = stream
        return llm

    agent = _agent()
    agent.llm = client()
    agent._create_fallback_llm = lambda profile: client()
    events = [e async for e in agent.run_events("do it", session_id="s1")]

    assert next(e for e in events if e["type"] == "final")["summary"] == "hello" and not tries
    kinds = [e["type"] for e in events if e["type"] in ("reasoning_delta", "reasoning_reset")]
    assert [kind for kind, _ in groupby(kinds)] == expected


async def test_the_loop_windows_and_progress_buffers_start_over():
    """Driven through the streaming call itself: what the call keeps of its
    thinking after a restart is the second attempt's only."""
    agent = _agent()
    ticks = []

    async def on_progress(text, chars, previous):
        ticks.append(text)

    import agent_system.servers.agent.mixins.llm_loop.llm_call as llm_call
    old_tick = llm_call._REASONING_PROGRESS_TICK
    llm_call._REASONING_PROGRESS_TICK = 1
    try:
        events = [e async for e in agent._call_llm_with_streaming(
            _llm(), [], [], cancellation_token=None, step=0,
            yield_pending_status_fn=lambda: [], on_reasoning_progress=on_progress)]
    finally:
        llm_call._REASONING_PROGRESS_TICK = old_tick
    assert ticks[-1] == "second try"
    assert any(e.get("type") == "thinking_complete" for e in events)
