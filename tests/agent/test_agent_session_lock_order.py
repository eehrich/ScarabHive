"""The agent's session lock around a run's end (Agent._finalize_request) and its refusal (Agent.run_events).

A request of this process that finds the session's lock free reads the session from disk
(SessionService.open_for_run). The run let go of the lock before its last save: a web chat opening in that gap read
the session without the run's last exchange, and its own run saved over it. The lock goes once the conversation is
on disk now -- also when that save is cut short -- and a run refused at the lock says so in a way its caller can
tell (``error_type``), so the caller saves nothing either.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent_system.config.settings import load_settings
from agent_system.servers.agent.server import SESSION_LOCKED, Agent
from agent_system.services.session_manager import SessionManager
from agent_system.services.session_service import SessionService
from agent_system.tools.base import ToolServerRegistry

CONFIG = Path(__file__).resolve().parents[2] / "config" / "config.yaml"

pytestmark = pytest.mark.usefixtures("integration")


class AnswersAtOnce:
    """An LLM override that answers without tools and does not stream."""

    def supports_streaming(self) -> bool:
        return False

    async def chat(self, messages, tools_schema=None):
        return {"assistant": {"content": "planner response", "tool_calls": []}, "usage": {"total_tokens": 10}}

    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
        return {"assistant": {"content": "the answer"}, "usage": {"total_tokens": 5}}


@pytest.fixture
def agent(tmp_path) -> Agent:
    from agent_system.config.models import AgentConfig, ToolServerConfig

    system_config = load_settings(str(CONFIG))
    server_config = ToolServerConfig(type="agent", enabled=True,
                                     agent_config=getattr(system_config, "agent_config", None) or AgentConfig())
    agent = Agent("lock_order_agent", system_config, server_config, ToolServerRegistry())
    agent._session_service = SessionService(SessionManager(str(tmp_path)), checkpoint_interval_seconds=0)
    agent._session_tracker.set_session_metadata("s1", {"user_id": "u1", "agent_name": agent.name,
                                                       "llm_profile": "normal"})
    return agent


async def test_the_last_save_happens_while_the_run_holds_its_session_lock(agent):
    tracker, service = agent._session_tracker, agent._session_service
    seen, save = [], service.save_session

    async def watched(*args, **kwargs):
        seen.append(tracker.check_session_locked("s1"))
        return await save(*args, **kwargs)

    service.save_session = watched
    async for _ in agent.run_events("hello", request_id="r1", session_id="s1", llm_override=AnswersAtOnce()):
        pass

    assert seen, "fixture: the run saved nothing"
    assert seen[-1] == (True, "r1"), "the last save came after the run let go of the session lock"
    assert tracker.check_session_locked("s1") == (False, None), "the run kept the lock"


async def test_a_run_cancelled_in_its_last_save_lets_go_of_the_lock(agent):
    """Cancelled there (a client that left), the run must not keep the session locked for the life of the process:
    every later run of it would be refused."""
    tracker, service = agent._session_tracker, agent._session_service
    saving, save = asyncio.Event(), service.save_session

    async def hangs(*args, **kwargs):
        saving.set()
        await asyncio.Event().wait()
        return await save(*args, **kwargs)

    service.save_session = hangs

    async def run() -> None:
        async for _ in agent.run_events("hello", request_id="r1", session_id="s1", llm_override=AnswersAtOnce()):
            pass

    task = asyncio.ensure_future(run())
    await asyncio.wait_for(saving.wait(), 30)
    assert tracker.check_session_locked("s1") == (True, "r1"), "fixture: the save ran without the lock"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert tracker.check_session_locked("s1") == (False, None), "a cancelled save left the session locked"


async def test_a_run_refused_at_the_lock_says_so(agent):
    tracker = agent._session_tracker
    assert await tracker.acquire_session_lock("s1", "another_run"), "fixture: the lock was not taken"
    try:
        events = [event async for event in agent.run_events("hello", request_id="r2", session_id="s1",
                                                            llm_override=AnswersAtOnce())]
    finally:
        await tracker.release_session_lock("s1", "another_run")

    errors = [event for event in events if event.get("type") == "error"]
    assert [event.get("error_type") for event in errors] == [SESSION_LOCKED], events
    assert events[-1]["type"] == "end"


class AnswersWhenTold(AnswersAtOnce):
    """One whose answer waits for ``may``; ``asked`` says that the run is at its model."""

    def __init__(self):
        self.asked, self.may = asyncio.Event(), asyncio.Event()

    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
        self.asked.set()
        await self.may.wait()
        return {"assistant": {"content": "the first answer"}, "usage": {"total_tokens": 5}}


async def test_a_session_another_agent_runs_is_refused_until_that_run_ends(agent):
    """Each agent has a tracker of its own, so a lock of its own: both ran the session from the stored
    conversation, and the one that saved last erased the other's turn."""
    service = agent._session_service
    other = Agent("another_agent", agent.system_config, agent.server_config, ToolServerRegistry())
    other._session_service = service

    async def turn(runner, task, request_id, llm):
        await service.open_for_run(runner, "u1", "s1", "normal")
        return [event async for event in runner.run_events(task, request_id=request_id, session_id="s1",
                                                           llm_override=llm)]

    first_model = AnswersWhenTold()
    first = asyncio.ensure_future(turn(agent, "question one", "r1", first_model))
    await asyncio.wait_for(first_model.asked.wait(), 30)
    refused = await turn(other, "question two", "r2", AnswersAtOnce())
    first_model.may.set()
    await first

    [error] = [event for event in refused if event.get("type") == "error"]
    assert error["error_type"] == SESSION_LOCKED and "r1" in error["message"], error
    later = await turn(other, "question three", "r3", AnswersAtOnce())
    assert any(event.get("type") == "final" for event in later), later
    record = await service.session_manager.load_session("u1", "s1")
    assert [message["content"] for message in record["messages"] if message["role"] != "system"] == [
        "question one", "the first answer", "question three", "the answer"]


async def test_a_run_cancelled_while_it_waits_for_the_lock_leaves_no_request_behind(agent):
    """Registered before it asks for the lock: cancelled while it waits (a client that left), the request
    must not stay registered as active, nor mapped to the session, for the life of the process."""
    tracker = agent._session_tracker
    # A writer's lock is waited for, not refused: the run sits in acquire_session_lock.
    assert await tracker.acquire_session_lock("s1", "a_write", writer=True), "fixture: the lock was not taken"

    async def run() -> None:
        async for _ in agent.run_events("hello", request_id="r3", session_id="s1", llm_override=AnswersAtOnce()):
            pass

    task = asyncio.ensure_future(run())
    try:
        for _ in range(200):
            if tracker.get_session_for_request("r3") == "s1":
                break
            await asyncio.sleep(0.01)
        assert tracker.get_session_for_request("r3") == "s1", "fixture: the run never registered"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        await tracker.release_session_lock("s1", "a_write")

    assert "r3" not in agent._request_manager._active_requests, "the cancelled request stayed active"
    assert tracker.get_session_for_request("r3") is None, "the cancelled request stayed mapped to its session"
