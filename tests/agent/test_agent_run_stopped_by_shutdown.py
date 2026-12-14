"""A run the process stop cancelled says so in its answer; a person's cancel does not.

The stop of the server cancels every token with the reason SHUTDOWN (app.py, _stop_runs_at). Whoever posted the
run -- a job queue's worker -- reads that reason in the run's answer and resumes the run once the server is back,
instead of booking it cancelled. Real path: Agent.run_events through collect_final_result, the body POST /run
answers with -- a tool server through the registry where a tool runs; only the LLM is scripted.
"""
from __future__ import annotations

import asyncio
import json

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
from agent_system.core.cancellation import SHUTDOWN, CancellationManager, get_cancellation_manager, shutdown_window
from agent_system.servers.agent.result_utils import collect_final_result
from agent_system.servers.agent.server import Agent
from agent_system.tools.base import ToolServer, ToolServerRegistry
from agent_system.tools.status import current_request_id


class _StoppedWhileItAnswers:
    """Answers with a tool call; while it does, the run is cancelled -- the loop notices before the next step."""

    model = "test/model"

    def __init__(self, stop):
        self._stop = stop

    def supports_streaming(self):
        return True

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        self._stop(current_request_id.get())
        yield {"type": "final", "assistant": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "nothing", "arguments": "{}"}}]}}


def _agent(*servers: ToolServer) -> Agent:
    llm_system = LLMSystemConfig(
        models={"gpt-4": LLMModelConfig(provider="openai", model="gpt-4", api_key="fake-key")},
        profiles={"normal": LLMProfile(model_ref="gpt-4")}, default_profile="normal")
    registry = ToolServerRegistry()
    for server in servers:
        registry.register(server.name, server)
    agent_config = AgentConfig(max_steps=3, llm_profile="normal",
                               tools=ToolConfig(allowed=[f"{server.name}/*" for server in servers]))
    return Agent("test_agent", AgentSystemConfig(llm_system=llm_system),
                 ToolServerConfig(type="agent", enabled=True, agent_config=agent_config), registry)


@pytest.mark.parametrize("stop, reason", [
    (lambda _rid: get_cancellation_manager().cancel_all(SHUTDOWN), SHUTDOWN),
    (lambda rid: get_cancellation_manager().cancel_request(rid), None),
])
async def test_the_answer_of_a_cancelled_run_names_why_only_for_a_shutdown(stop, reason):
    result = await collect_final_result(_agent(), "go", session_id="stopped-1",
                                        llm_override=_StoppedWhileItAnswers(stop))

    assert result.get("cancelled") is True, f"fixture: the run was not cancelled: {result}"
    assert result.get("cancel_reason") == reason, result


async def test_cancel_all_reaches_every_token_and_keeps_the_first_reason():
    manager = CancellationManager()
    stopped, kept = manager.create_token("r1"), manager.create_token("r2")
    manager.protect("r2")   # cleanup work no cascade cancels -- the process stop does
    earlier = manager.create_token("r3")
    earlier.cancel()        # a person stopped it before the stop came: it stays a plain cancel

    assert manager.cancel_all(SHUTDOWN) == 2
    assert (stopped.reason, kept.reason, earlier.reason) == (SHUTDOWN, SHUTDOWN, None)
    child = manager.create_token("r4").child("r4_001")
    manager.cancel_all(SHUTDOWN)
    assert child.is_cancelled and child.reason == SHUTDOWN, "a tool's child token lost the reason"
    await manager.shutdown()


async def test_a_session_listener_does_not_take_the_reason_from_a_token_still_to_come():
    # The sub-agent manager's stop runs as a session listener of its caller's run and stops the sub-agent with a
    # plain cancel_request. Reached before the sub-agent's own token, it left that run without the reason.
    manager = CancellationManager()
    caller = manager.create_token("caller-1", session_id="caller-session")
    sub_agent = manager.create_token("job-sub-1")
    manager.on_session_cancel("caller-session", "sam:inst-1", lambda: manager.cancel_request("job-sub-1"))

    manager.cancel_all(SHUTDOWN)

    assert (caller.reason, sub_agent.reason) == (SHUTDOWN, SHUTDOWN)
    await manager.shutdown()


class _Slow(ToolServer):
    """A real tool server whose one tool works on without looking at its token (a long download, a blocking call)."""

    def __init__(self):
        super().__init__("slow", AgentSystemConfig(), ToolServerConfig(type="slow", enabled=True))
        self.started = asyncio.Event()
        self.cut = asyncio.Event()

    def get_tools(self):
        return [{"type": "function", "function": {
            "name": "slow_work", "description": "Work for a long time.",
            "parameters": {"type": "object", "properties": {}}}}]

    async def slow_work(self, params):
        self.started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            self.cut.set()
            raise
        return {"status": "ok"}


class _CallsTheSlowTool:
    model = "test/model"

    def supports_streaming(self):
        return True

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        yield {"type": "final", "assistant": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "slow_work", "arguments": json.dumps({})}}]}}


async def test_the_stop_ends_a_run_whose_tool_ignores_its_token_within_the_servers_wait():
    """uvicorn waits shutdown_window for the open requests after the stop signal. A run in a tool that never looks at
    its token used to end only when the cleanup timeout forced it (10 s for the run, 30 s for the tool): its /run
    lost its answer to uvicorn's cancel, and the reason with it."""
    from agent_system.app import _stop_runs_at

    slow = _Slow()
    task = asyncio.ensure_future(collect_final_result(_agent(slow), "go", session_id="stopped-2",
                                                      llm_override=_CallsTheSlowTool()))
    manager = get_cancellation_manager()
    try:
        await asyncio.wait_for(slow.started.wait(), 5)
        stop = asyncio.Event()
        stop.set()
        await _stop_runs_at(stop)   # what the stop signal sets off
        result = await asyncio.wait_for(task, shutdown_window(manager.monitor_interval))
    finally:
        manager.cancel_new(None)
        task.cancel()

    assert slow.cut.is_set(), "fixture: the tool ended by itself"
    assert result.get("cancelled") is True and result.get("cancel_reason") == SHUTDOWN, result


class _StoppedThenBreaks:
    """The process stops while the model answers; the call then breaks (a client already shut down under it)."""

    model = "test/model"

    def supports_streaming(self):
        return True

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        get_cancellation_manager().cancel_all(SHUTDOWN)
        raise RuntimeError("the connection pool is closed")
        yield {}  # pragma: no cover -- an async generator


async def test_a_run_that_crashes_on_its_way_out_of_a_stop_names_the_reason():
    result = await collect_final_result(_agent(), "go", session_id="stopped-3", llm_override=_StoppedThenBreaks())

    assert any("Agent execution failed" in error for error in result.get("errors", [])), \
        f"fixture: the run did not crash: {result}"
    assert result.get("cancel_reason") == SHUTDOWN, result
