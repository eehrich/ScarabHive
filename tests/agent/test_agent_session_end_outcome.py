"""session_end: the hooks are told how the run ended.

A hook sees none of the run's events -- telemetry needs the outcome from the
hook itself: ``metadata["cancelled"]``, ``metadata["errors"]`` and
``metadata["completed"]`` next to ``persisted``. Real path: Agent.run_events,
the hook manager and the global registry; only the LLM is scripted.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

import pytest

from agent_system.config.models import (
    AgentConfig,
    AgentSystemConfig,
    LLMModelConfig,
    LLMProfile,
    LLMSystemConfig,
    ToolConfig,
    ToolServerConfig,
)
from agent_system.core.cancellation import get_cancellation_manager
from agent_system.hooks import HookResult, HookType, PluginHook
from agent_system.hooks.registry import get_hook_registry
from agent_system.servers.agent.server import Agent
from agent_system.tools.base import ToolServerRegistry
from agent_system.tools.status import current_request_id, status_bus


class _Model:
    model = "test/model"

    def __init__(self, cancel: bool = False):
        self._cancel = cancel

    def supports_streaming(self):
        return True

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        if self._cancel:
            # Cancelled while the model answers with a call: the loop notices
            # before the next step.
            self._cancel = False
            get_cancellation_manager().cancel_request(current_request_id.get())
            yield {"type": "final", "assistant": {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "nothing", "arguments": "{}"}}]}}
            return
        yield {"type": "final", "assistant": {"role": "assistant", "content": "done"}}


class _Recorder(PluginHook):
    def __init__(self):
        super().__init__("recorder")
        self.metadata: list[dict[str, Any]] = []

    async def on_session_end(self, context):
        self.metadata.append(dict(context.metadata))
        return HookResult(success=True)


@pytest.fixture
async def recorder():
    registry = get_hook_registry()
    hook = _Recorder()
    await registry.register_hook(HookType.SESSION_END, "outcome.recorder", hook)
    yield hook
    await registry.unregister_hook(HookType.SESSION_END, "outcome.recorder")


def _agent() -> Agent:
    llm_system = LLMSystemConfig(
        models={"gpt-4": LLMModelConfig(provider="openai", model="gpt-4", api_key="fake-key")},
        profiles={"normal": LLMProfile(model_ref="gpt-4")}, default_profile="normal")
    agent_config = AgentConfig(max_steps=3, llm_profile="normal", tools=ToolConfig(allowed=[]))
    return Agent("test_agent", AgentSystemConfig(llm_system=llm_system),
                 ToolServerConfig(type="agent", enabled=True, agent_config=agent_config),
                 ToolServerRegistry())


async def _run(agent: Agent, model: _Model) -> list[dict[str, Any]]:
    return [event async for event in agent.run_events("go", session_id="outcome-1", llm_override=model)]


async def test_a_completed_run(recorder):
    await _run(_agent(), _Model())

    [metadata] = recorder.metadata
    assert metadata["completed"] is True
    assert metadata["cancelled"] is False
    assert metadata["errors"] == []
    assert "persisted" in metadata


async def test_a_run_that_crashed_names_its_error(recorder):
    agent = _agent()
    tokens = []

    async def broken_setup():
        tokens.append(get_cancellation_manager().get_token(current_request_id.get()))
        raise ValueError("setup broke")

    agent._tool_integration_manager.setup_tool_integration = broken_setup
    events = await _run(agent, _Model())

    assert any(e.get("type") == "error" for e in events), "fixture: the run did not crash"
    [metadata] = recorder.metadata
    assert metadata["completed"] is False
    assert len(metadata["errors"]) == 1 and "setup broke" in metadata["errors"][0], \
        "the crash never reached the run's errors"
    # The crash cancels the run's token after the error (its tools and
    # background work stop on it) -- read on to the end here, so it did; the
    # hooks must still not be told the run was cancelled.
    [token] = tokens
    assert token is not None and token.is_cancelled, "fixture: the crash did not cancel the run's token"
    assert metadata["cancelled"] is False


async def test_a_cancelled_run(recorder):
    events = await _run(_agent(), _Model(cancel=True))

    assert any(e.get("type") == "cancelled" for e in events), "fixture: the run was not cancelled"
    [metadata] = recorder.metadata
    assert metadata["cancelled"] is True
    assert metadata["errors"] == []


class _BrokenModel(_Model):
    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        raise ValueError("the model is down")
        yield  # pragma: no cover - makes this an async generator


class _EndlessModel(_Model):
    """Asks for a tool call on every step: the loop ends at max_steps with an
    error event of its own."""

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        yield {"type": "final", "assistant": {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{len(messages)}", "type": "function",
             "function": {"name": "nothing", "arguments": "{}"}}]}}


@pytest.mark.parametrize("model", [_BrokenModel, _EndlessModel], ids=["crash", "loop-error-event"])
async def test_an_error_the_consumer_stopped_at_still_counts(recorder, model):
    """sub_agent_manager and stategraph stop reading at the first error event:
    the error must be on record before it is handed out, not after."""
    agent = _agent()
    stream = agent.run_events("go", session_id="outcome-2", llm_override=model())
    seen = []
    async for event in stream:
        seen.append(event)
        if event.get("type") == "error":
            break
    await stream.aclose()
    # run_events leaves its inner generator to the loop's async-generator
    # finalizer: the run's finalize (and its session_end) follows shortly.
    for _ in range(200):
        if recorder.metadata:
            break
        await asyncio.sleep(0.01)

    assert seen[-1].get("type") == "error", "fixture: the run reported no error"
    [metadata] = recorder.metadata
    assert metadata["errors"] == [seen[-1]["message"]]
    assert metadata["completed"] is False
    assert metadata["cancelled"] is False


class _CrashesWithASubAgentOut(_Model):
    """A sub-agent works in the background (its token is named after the run's request) when the call crashes."""

    def __init__(self):
        super().__init__()
        self.sub_agent = None

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        self.sub_agent = get_cancellation_manager().create_token(f"{current_request_id.get()}_sub_x")
        raise ValueError("the model is down")
        yield  # pragma: no cover - makes this an async generator


async def test_a_crashed_run_stops_its_sub_agents_also_for_a_consumer_that_stops_at_the_error():
    model = _CrashesWithASubAgentOut()
    async with contextlib.aclosing(_agent().run_events("go", session_id="outcome-4", llm_override=model)) as events:
        async for event in events:
            if event.get("type") == "error":
                break
    assert model.sub_agent is not None, "fixture: the model was not called"
    try:
        assert model.sub_agent.is_cancelled, "the sub-agent works on for a run that is gone"
    finally:
        get_cancellation_manager().unregister_request(model.sub_agent.request_id)


@pytest.mark.parametrize("setup_fails", [False, True], ids=["set up", "its setup fails"])
async def test_a_run_stopped_at_its_first_event_counts_as_cancelled(recorder, setup_fails):
    """Before the setup made the run's cancellation token, a stop is on the request's own entry only."""
    agent = _agent()
    if setup_fails:
        async def broken_setup():
            raise ValueError("setup broke")
        agent._tool_integration_manager.setup_tool_integration = broken_setup
    seen = []
    async for event in agent.run_events("go", request_id="outcome-5", session_id="outcome-5", llm_override=_Model()):
        seen.append(event.get("type"))
        if event.get("type") == "start":
            assert await agent.cancel_request("outcome-5"), "fixture: the stop found no run"

    assert ("error" if setup_fails else "cancelled") in seen, f"fixture: {seen}"
    [metadata] = recorder.metadata
    assert metadata["cancelled"] is True


async def test_a_run_its_reader_left_does_not_end_as_completed():
    """It has neither answer nor error; the session end hooks are told ``completed=False`` of the same run."""
    ends: list[str] = []

    class _EndLines:
        async def process(self, event):
            if event.server.startswith("test_agent_") and str(getattr(event.phase, "value", event.phase)) == "end":
                ends.append(event.message)

    handler = _EndLines()
    status_bus.add_handler(handler)
    try:
        async with contextlib.aclosing(_agent().run_events("go", session_id="outcome-6",
                                                           llm_override=_Model())) as events:
            async for event in events:
                if event.get("type") == "thinking":
                    break
    finally:
        status_bus.remove_handler(handler)

    assert len(ends) == 2, f"fixture: the end lines of the run and its worker: {ends}"
    assert not [line for line in ends if "completed" in line], ends


async def test_a_run_without_an_llm_names_its_error(recorder):
    agent = _agent()
    agent.llm = None

    events = [event async for event in agent.run_events("go", session_id="outcome-3")]

    [error] = [e for e in events if e.get("type") == "error"]
    [metadata] = recorder.metadata
    assert metadata["errors"] == [error["message"]]
