"""A run its caller waits for (Agent.run_events(pauses_for=<the caller's call id>)) pauses at its next step once the
person wrote to the caller's conversation: it ends with an answer starting "Paused:", and the caller reads the message
now instead of when the run is done.

Real are the agent, its loop and the session trackers the message waits in; the model is a stand-in that counts its
calls.
"""
import asyncio

import pytest

from agent_system.config.models import AgentConfig, ToolServerConfig
from agent_system.config.settings import load_settings
from agent_system.servers.agent.components.session_tracking import SessionTracker
from agent_system.servers.agent.components import session_tree
from agent_system.servers.agent.components.session_tree import (pauses_for_caller, runs_above, stops_pausing,
                                                                 written_above)
from agent_system.servers.agent.server import Agent
from agent_system.tools.base import ToolServerRegistry


class CountingLLM:
    def __init__(self):
        self.calls = 0

    def supports_streaming(self):
        return False

    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
        self.calls += 1
        return {"assistant": {"content": "the whole job, done"}, "usage": {"total_tokens": 5}}


def _agent() -> Agent:
    config = load_settings("config/config.yaml")
    server_config = ToolServerConfig(type="agent", enabled=True, agent_config=AgentConfig())
    agent = Agent("worker", config, server_config, ToolServerRegistry())
    agent.llm = CountingLLM()
    return agent


async def _written_to(run_id: str) -> SessionTracker:
    """The person wrote into the active run ``run_id``: the message waits for its next step. Kept by the caller --
    the trackers are looked up weakly."""
    tracker = SessionTracker({run_id: {"message_event": asyncio.Event(), "appended": []}})
    assert await tracker.append_user_message(run_id, "stop, look at this first")
    return tracker


async def _finals(agent: Agent, **kwargs) -> list:
    return [event async for event in agent.run_events("build the level", **kwargs) if event.get("type") == "final"]


def test_the_runs_above_a_call_nearest_first():
    assert runs_above("main_004") == ["main"]
    # a call of a sub-agent's run, which a call of the main run started
    assert runs_above("main_004_sub_x7_012")[:2] == ["main_004_sub_x7", "main_004_sub"]
    assert "main" in runs_above("main_004_sub_x7_012")
    assert runs_above("main") == []


async def test_written_above_sees_the_callers_run_and_the_runs_that_wait_for_it():
    assert not written_above("main_004") and not written_above(None)
    kept = await _written_to("main")
    assert written_above("main_004")
    assert not written_above("other_004")
    # A call of a sub-agent's run: the message is above it only while main waits for that run -- one that does
    # not (a background job, a machine's step) is not freed by stopping below it.
    assert not written_above("main_004_sub_x7_012")
    pauses_for_caller("main_004_sub_x7", "main_004")
    try:
        assert written_above("main_004_sub_x7_012")
    finally:
        stops_pausing("main_004_sub_x7")
    assert not written_above("main_004_sub_x7_012")
    del kept


@pytest.mark.parametrize("middle_waits", [True, False])
async def test_a_run_two_levels_down_pauses_only_when_the_run_between_waits_too(middle_waits):
    """main -> x7 -> y8, each started by a call: y8 pauses for a message to main only when x7 is waited for by
    main as well. A background x7 does not pause, so y8 stopping for it would only be continued and stop again."""
    agent = _agent()
    kept = await _written_to("main")
    if middle_waits:
        pauses_for_caller("main_004_sub_x7", "main_004")
    try:
        finals = await _finals(agent, request_id="main_004_sub_x7_003_sub_y8", pauses_for="main_004_sub_x7_003")
    finally:
        stops_pausing("main_004_sub_x7")
    assert bool(finals[0].get("paused")) is middle_waits, finals[0]
    assert agent.llm.calls == (0 if middle_waits else 1)
    assert "main_004_sub_x7_003_sub_y8" not in session_tree._pausing    # forgotten once the run ended
    del kept


async def test_a_run_its_caller_waits_for_pauses_when_the_person_wrote_above():
    agent = _agent()
    kept = await _written_to("main")
    finals = await _finals(agent, request_id="main_004_sub_x7", pauses_for="main_004")
    assert len(finals) == 1 and finals[0].get("paused") is True
    assert finals[0]["summary"].startswith("Paused:"), finals[0]
    assert agent.llm.calls == 0          # paused before its model worked on
    del kept


async def test_a_run_nobody_waits_for_goes_on():
    agent = _agent()
    kept = await _written_to("main")
    finals = await _finals(agent, request_id="main_004_async_x7")
    assert [event["summary"] for event in finals] == ["the whole job, done"] and agent.llm.calls == 1
    del kept


async def test_a_waited_for_run_without_a_message_above_goes_on():
    agent = _agent()
    finals = await _finals(agent, request_id="main_004_sub_x7", pauses_for="main_004")
    assert [event["summary"] for event in finals] == ["the whole job, done"]
    assert "paused" not in finals[0]


async def test_a_run_started_inside_a_waited_for_run_does_not_take_over_its_pause():
    """A background job a waited-for run starts from one of its tool calls runs in a copy of that run's context:
    nobody waits for it, and the person writing above must not stop it."""
    from agent_system.core.request_context import current_run_pauses_for

    agent = _agent()
    kept = await _written_to("main")
    token = current_run_pauses_for.set("main_004")     # inside the tool call of a run main_004 waits for
    try:
        finals = await _finals(agent, request_id="main_004_sub_x7_003_async_y8")
    finally:
        current_run_pauses_for.reset(token)
    assert [event["summary"] for event in finals] == ["the whole job, done"]
    del kept


@pytest.mark.parametrize("paused", [True, False])
async def test_the_live_view_shows_the_messages_waiting_for_the_next_step(paused):
    """A chat loaded while the message waits shows it (session_live.serve_live_state -> pending_messages)."""
    from agent_system.api.session_live import serve_live_state

    tracker = await _written_to("run_1") if paused else SessionTracker({"run_1": {"message_event": asyncio.Event()}})
    tracker.check_session_locked = lambda session_id: (True, "run_1")
    tracker.get_session_template_vars = lambda session_id: None

    class Running:
        _session_tracker = tracker

        @staticmethod
        def get_live_conversation(session_id):
            return None

    session: dict = {}
    await serve_live_state(session, "s1", Running())
    if paused:
        assert [m["content"] for m in session["pending_messages"]] == ["stop, look at this first"]
    else:
        assert "pending_messages" not in session


async def test_a_waited_for_run_is_a_waiting_link_while_it_runs():
    """While a run its caller waits for works, a call of it sees a message to the caller's run: a sub-agent
    that call waits for pauses for it (run_events records the link, written_above follows it)."""
    seen = []

    class WritingLLM(CountingLLM):
        async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
            kept.append(await _written_to("main"))       # the person writes while the run's model works
            seen.append(written_above("main_004_sub_x7_003"))
            return await super().chat_tools(messages, tools, cancellation_token, status_scope)

    kept: list = []
    agent = _agent()
    agent.llm = WritingLLM()
    await _finals(agent, request_id="main_004_sub_x7", pauses_for="main_004")
    assert seen == [True]
    assert not written_above("main_004_sub_x7_003")      # the run ended: no link left


@pytest.mark.parametrize("first_step", ["tool call", "answer"])
async def test_a_message_the_step_took_is_in_the_live_copy_while_the_model_works(first_step):
    """Out of the waiting list (pending_messages), the message is in the live copy a session load serves -- also
    during the model call of the step that took it, which can take minutes. Taken at the next step's start after
    a tool call, or right behind an answer, which it turns into another step (answer.py)."""
    from agent_system.core.request_context import current_run_session

    agent = _agent()
    live_seen = []

    class TwoStepLLM(CountingLLM):
        async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
            self.calls += 1
            if self.calls == 1:
                # the person writes while the first step's model works; a call of a tool nobody has ends the step
                assert await agent._session_tracker.append_user_message("main", "look at this first")
                if first_step == "answer":
                    return {"assistant": {"content": "an answer"}, "usage": {"total_tokens": 5}}
                return {"assistant": {"content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "no_such_tool", "arguments": "{}"}}]},
                    "usage": {"total_tokens": 5}}
            live = agent.get_live_conversation(current_run_session.get()) or []
            live_seen.append(any(getattr(m, "content", None) == "look at this first" for m in live))
            return {"assistant": {"content": "done"}, "usage": {"total_tokens": 5}}

    agent.llm = TwoStepLLM()
    await _finals(agent, request_id="main")
    assert live_seen == [True]
