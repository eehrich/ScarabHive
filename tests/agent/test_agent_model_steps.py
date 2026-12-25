"""A model that is a run of its own (a coding CLI) makes the run's tool calls itself: the loop takes them into the
history, before its answer (request_context.current_model_steps) -- in that one model call, nowhere else.
"""
from __future__ import annotations

import asyncio
from typing import Any

from agent_system.config.models import (AgentConfig, AgentSystemConfig, LLMModelConfig, LLMProfile, LLMSystemConfig,
                                        ToolServerConfig)
from agent_system.core.request_context import current_model_steps
from agent_system.llm.models import ChatMessage
from agent_system.servers.agent.server import Agent
from agent_system.tools.base import ToolServerRegistry


def _pair(call_id: str) -> list[ChatMessage]:
    return [ChatMessage(role="assistant", content=None, tool_calls=[
                {"id": call_id, "type": "function", "function": {"name": "probe_read", "arguments": "{}"}}]),
            ChatMessage(role="tool", tool_call_id=call_id, name="probe_read", content="x = 1")]


class _Cli:
    """Hands its tool steps to whoever takes them in its call, then answers."""

    model = "test/cli"

    def __init__(self):
        self.took: list[Any] = []

    def supports_streaming(self):
        return False

    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None, **_):
        take = current_model_steps.get()
        self.took.append(take)
        if take is not None:
            assert take(_pair("cli_1")) is True, "steps in time are told as not taken"
        return {"assistant": {"role": "assistant", "content": "done"}}


def _agent() -> Agent:
    llm = LLMSystemConfig(models={"m": LLMModelConfig(provider="openai", model="m", api_key="fake")},
                          profiles={"normal": LLMProfile(model_ref="m")}, default_profile="normal")
    return Agent("model_steps_agent", AgentSystemConfig(llm_system=llm), ToolServerConfig(
        type="agent", enabled=True, agent_config=AgentConfig(max_steps=2, llm_profile="normal")), ToolServerRegistry())


async def test_the_models_own_steps_stand_before_its_answer_in_the_step_it_made_them():
    agent = _agent()
    agent.llm = cli = _Cli()
    seen: list[list[ChatMessage]] = []
    agent._set_live_messages = lambda session_id, messages: seen.append(messages)
    [event async for event in agent.run_events("go", session_id="sess-steps")]
    assert cli.took and cli.took[0] is not None, "the model call was given nothing to hand its steps to"
    history = seen[-1]
    at = next(i for i, m in enumerate(history) if m.tool_calls)
    assert [(m.role, m.content) for m in history[at:]] == [("assistant", None), ("tool", "x = 1"),
                                                         ("assistant", "done")]
    assert history[at].step == history[at + 1].step == history[-1].step, "the steps belong to the answer's step"
    assert any(copy[-1].role == "tool" for copy in seen), "the live copy got them as they came, not with the answer"
    assert current_model_steps.get() is None, "the run left the taker in the caller's context"


async def test_a_history_one_of_the_models_calls_replaced_keeps_the_steps_and_the_answer():
    """context_engineer's compact, called by a coding CLI: the tool only stages the new history, and a text answer
    is no tool step that would take it in."""
    agent = _agent()

    class _Compacts(_Cli):
        async def chat_tools(self, messages, tools, **kwargs):
            agent._session_tracker.set_compacted_messages("sess-staged", [
                ChatMessage(role="user", content="[compacted]")])
            return await super().chat_tools(messages, tools, **kwargs)

    agent.llm = _Compacts()
    [event async for event in agent.run_events("go", session_id="sess-staged")]
    stored = agent._session_tracker.get_session_messages("sess-staged")
    assert [(m.role, m.content) for m in stored] == [
        ("user", "[compacted]"), ("assistant", None), ("tool", "x = 1"), ("assistant", "done")]


async def test_the_session_holds_the_steps_as_soon_as_they_are_handed_over():
    """What the checkpoint writes: a fallback may work on for hours before the step ends."""
    agent, held = _agent(), []

    class _Looks(_Cli):
        async def chat_tools(self, messages, tools, **kwargs):
            answer = await super().chat_tools(messages, tools, **kwargs)
            held.extend(m.role for m in agent._session_tracker.get_session_messages("sess-held"))
            return answer

    agent.llm = _Looks()
    [event async for event in agent.run_events("go", session_id="sess-held")]
    assert held == ["user", "assistant", "tool"]


async def test_a_polled_call_hands_the_taker_to_its_own_call_only():
    from agent_system.servers.agent.mixins.llm_loop.llm_call import _polled_call

    cli, took = _Cli(), []
    events = [e async for e in _polled_call(cli, [], [], None, 0, lambda: [], None, {}, None, 30.0,
                                            on_steps=took.extend)]
    assert events and [m.role for m in took] == ["assistant", "tool"]
    assert current_model_steps.get() is None
    await asyncio.sleep(0)


async def test_a_polled_call_cancelled_from_outside_lets_the_model_hand_its_steps_over_first():
    """A run's history is saved once the call has ended: steps the model hands over in its cleanup after would not
    be in it (a coding CLI stops its run first)."""
    from agent_system.servers.agent.mixins.llm_loop.llm_call import _polled_call

    class _Stopping(_Cli):
        async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None, **_):
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0.3)        # stopping its run
                current_model_steps.get()(_pair("cli_1"))
            return {}

    took: list = []

    async def consume():
        async for _ in _polled_call(_Stopping(), [], [], None, 0, lambda: [], None, {}, None, 30.0,
                                    on_steps=took.extend):
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.2)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    assert [m.role for m in took] == ["assistant", "tool"], "the call ended before the model handed its steps over"


async def test_steps_handed_over_after_the_call_ended_are_not_kept(monkeypatch):
    """A cleanup longer than the wait: the run has saved its history and may be over, a later run of the session
    may be live -- the steps must not land in either."""
    from agent_system.servers.agent.mixins.llm_loop import llm_call

    monkeypatch.setattr(llm_call, "CLEANUP_WAIT_S", 0.05)
    handed, told = asyncio.Event(), []

    class _Slow(_Cli):
        async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None, **_):
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0.3)
                told.append(current_model_steps.get()(_pair("cli_1")))
                handed.set()
            return {}

    took: list = []

    async def consume():
        async for _ in llm_call._polled_call(_Slow(), [], [], None, 0, lambda: [], None, {}, None, 30.0,
                                             on_steps=took.extend):
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.1)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    await asyncio.wait_for(handed.wait(), 5)
    assert took == [], "steps handed over after the call ended were taken in"
    assert told == [False], "the model takes them for part of the history"


async def test_model_steps_retry_stops_when_pre_llm_hook_ends_step(monkeypatch):
    """When a model fails after recording tool steps and a pre-LLM hook ends the retry step (st.end),
    _call_step_llm must return immediately instead of calling the fallback LLM."""
    from agent_system.llm.models import LLMServerError
    from agent_system.servers.agent.mixins.llm_loop.state import StepEnd

    agent = _agent()
    fallback_calls: list[Any] = []

    class _FailingCli(_Cli):
        async def chat_tools(self, messages, tools, **kwargs):
            take = current_model_steps.get()
            if take is not None:
                take(_pair("cli_fail"))
            raise LLMServerError("upstream failed", provider="test", model="cli")

    class _FallbackLlm:
        model = "test/fallback"

        def supports_streaming(self):
            return False

        async def chat_tools(self, messages, tools, **kwargs):
            fallback_calls.append(messages)
            return {"assistant": {"role": "assistant", "content": "should not run"}}

    agent.llm = _FailingCli()
    monkeypatch.setattr(agent, "_take_fallback", lambda run, st: ("fb", _FallbackLlm()))
    monkeypatch.setattr(agent, "_switch_to_fallback",
                        lambda run, st, profile, client, swap_base=False: setattr(st, "current_llm", client))

    hook_runs = []
    real_pre_hooks = agent._run_pre_llm_hooks

    async def stop_on_retry(run, st):
        hook_runs.append(st.current_llm.model)
        if st.current_llm.model == "test/fallback":
            st.end = StepEnd.RUN
            yield {"type": "error", "message": "stopped by hook"}
            return
        async for ev in real_pre_hooks(run, st):
            yield ev

    monkeypatch.setattr(agent, "_run_pre_llm_hooks", stop_on_retry)
    events = [ev async for ev in agent.run_events("go", session_id="sess-stop-retry")]
    assert "test/fallback" in hook_runs
    assert fallback_calls == [], "fallback LLM ran even though _run_pre_llm_hooks ended the step"
    assert any(ev.get("type") == "error" and ev.get("message") == "stopped by hook" for ev in events)
