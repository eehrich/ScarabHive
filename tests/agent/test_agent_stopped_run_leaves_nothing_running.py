"""A run stopped while it waits on work of its own leaves none of it running.

The step loop waits on tasks it started -- the pre/post-LLM hooks, the model
call, the tool calls -- while it streams status events. Closed or cancelled at
such a wait (the run was stopped), the task used to run on unowned: a context
summarizer kept billing and could stage messages after the run's final save, a
sub-agent ran on for hours. Plus the small rules beside it: a wait ends with
what it waits for, status lines go out while it lasts, a heartbeat interval
under one poll, and a cancel of the task that collects a run's result.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent_system.config.models import (
    AgentConfig, AgentSystemConfig, LLMModelConfig, LLMProfile, LLMSystemConfig, ToolServerConfig,
)
from agent_system.core.request_context import current_model_steps, in_request_tree
from agent_system.hooks import HookRegistry, HookResult, HookType, PluginHook
from agent_system.llm.message_roles import conversation_messages, is_compaction_system_message
from agent_system.llm.models import ChatMessage, TextContent, task_text
from agent_system.servers.agent.components.tool_execution import ToolExecutionManager, _StepCalls
from agent_system.servers.agent.mixins.llm_loop import llm_call
from agent_system.servers.agent.mixins.llm_loop.llm_call import _polled_call
from agent_system.servers.agent.server import Agent
from agent_system.tools.base import ToolServerRegistry


async def _close_after_first_poll(gen) -> None:
    """Start the generator, let it poll once, then close it as a stopped run does."""
    first = asyncio.ensure_future(gen.__anext__())
    await asyncio.sleep(0.25)
    first.cancel()
    with pytest.raises((asyncio.CancelledError, StopAsyncIteration)):
        await first
    await gen.aclose()


@pytest.mark.parametrize("phase, manager_call", [
    ("_run_pre_llm_hooks", "execute_pre_llm_hooks"),
    ("_run_post_llm_hooks", "execute_post_llm_hooks"),
])
async def test_a_hook_task_does_not_outlive_its_step(phase, manager_call):
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def hooks(**_kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    agent = SimpleNamespace(_hook_manager=SimpleNamespace(**{manager_call: hooks}))
    run = SimpleNamespace(messages=[], request_id="r1", session_id="s1", main_token=None, max_steps=3,
                          max_steps_note=None, pending_status_events=lambda: [], llm_out=None,
                          consecutive_broken_streams=0, max_broken_stream_retries=1)
    st = SimpleNamespace(step=0, current_llm=None, final_call=False, assistant_msg=SimpleNamespace(), llm_out=None,
                         finish_reason="stop", content="", tool_calls=[])

    await _close_after_first_poll(getattr(Agent, phase)(agent, run, st))
    assert started.is_set(), "fixture: the hooks never ran"
    await asyncio.wait_for(cancelled.wait(), 2)


async def test_tool_calls_do_not_outlive_their_step():
    cancelled = asyncio.Event()

    async def runs_for_hours():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    task = asyncio.ensure_future(runs_for_hours())
    calls = _StepCalls(step=0, request_id="r1", session_id="s1", user_id=None, status_forwarder=None)
    manager = ToolExecutionManager(registry=None)

    await _close_after_first_poll(manager._stream_until_done(calls, [task]))
    await asyncio.wait_for(cancelled.wait(), 2)


class _SilentModel:
    """Says one thing, then nothing until it may ``speak`` -- and never looks at the token it is handed."""

    model = "m"

    def __init__(self, streams: bool):
        self.supports_streaming = lambda: streams
        self.silent, self.speak, self.ended = asyncio.Event(), asyncio.Event(), False
        self.tasks: set = set()

    async def _silence(self, status_scope) -> None:
        await status_scope.progress("asking again in 60 s")
        self.silent.set()
        try:
            await self.speak.wait()
        finally:
            await asyncio.sleep(0.05)       # a client gives its request back
            self.ended = True

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        self.tasks.add(asyncio.current_task())
        try:
            yield {"type": "content_delta", "delta": "Hal", "accumulated": "Hal"}
            self.tasks.add(asyncio.current_task())
            await self._silence(status_scope)
            yield {"type": "final", "assistant": {"role": "assistant", "content": "Hallo"}}
        finally:
            self.tasks.add(asyncio.current_task())

    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
        await self._silence(status_scope)
        return {"assistant": {"role": "assistant", "content": "Hallo"}}


def _agent(llm) -> Agent:
    llm_system = LLMSystemConfig(models={"m": LLMModelConfig(provider="openai", model="m", api_key="fake-key")},
                                 profiles={"normal": LLMProfile(model_ref="m")}, default_profile="normal")
    agent = Agent("test_agent", AgentSystemConfig(llm_system=llm_system),
                  ToolServerConfig(type="agent", enabled=True, agent_config=AgentConfig(max_steps=1)),
                  ToolServerRegistry())
    agent.llm = llm
    return agent


async def _ends_by_itself(run: asyncio.Task) -> bool:
    """Not wait_for: it cancels a run that is late, and a cancelled run ends like any other."""
    done, late = await asyncio.wait({run}, timeout=10)
    if late:
        run.cancel()
        await asyncio.wait({run})
    return bool(done)


STREAMS_OR_NOT = pytest.mark.parametrize("streams", [True, False], ids=["stream", "no stream"])


@STREAMS_OR_NOT
async def test_a_stop_ends_a_model_call_that_does_not_look_at_its_token(streams, monkeypatch):
    """A Stop turns the run's token and nothing else: the wait for the provider's next bytes would outlast it."""
    monkeypatch.setattr(llm_call, "STREAM_GRACE_S" if streams else "BLOCKING_GRACE_S", 0.3)
    llm = _SilentModel(streams)
    agent = _agent(llm)
    seen = []

    async def read():
        async for event in agent.run_events("go", request_id="r1", session_id="s1"):
            seen.append((event["type"], llm.ended))

    run = asyncio.create_task(read())
    await asyncio.wait_for(llm.silent.wait(), 30)
    await agent.cancel_request("r1")

    assert await _ends_by_itself(run), "the run waits for a provider that says nothing"
    assert ("cancelled", True) in seen, "the run says cancelled while its model call works on"


class _EndsOnItsToken:
    """A streaming client that looks at its token: between two reads of the network, each with many deltas in it, or,
    *silent*, while it waits for the next. It books the call before it raises, which takes a moment."""

    model = "m"

    def __init__(self, silent: bool):
        self.supports_streaming = lambda: True
        self.silent, self.under_way = silent, asyncio.Event()
        self.booked: list = []

    async def _book(self, error: str, usage) -> None:
        await asyncio.sleep(0.3)
        self.booked.append((error, usage))

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        try:
            while not cancellation_token.is_cancelled:
                for n in range(50):
                    if n == 5 and not self.silent:
                        self.under_way.set()
                    yield {"type": "content_delta", "delta": "x", "accumulated": "x"}
                if self.silent:
                    self.under_way.set()
                    await cancellation_token.wait_for_cancellation()
            raise asyncio.CancelledError("ended on its token")
        except asyncio.CancelledError as error:
            await self._book(str(error), {"completion_tokens": 50})
            raise
        except GeneratorExit:
            await self._book("abandoned", None)
            raise


@pytest.mark.parametrize("silent", [True, False], ids=["silent", "flowing"])
async def test_a_client_that_ends_its_call_on_a_stop_books_it_as_it_saw_it(silent):
    """Only the client knows what the call has cost by then: a run that leaves first cuts its booking, or leaves it at
    a delta, where it has no usage to book."""
    llm = _EndsOnItsToken(silent)
    agent = _agent(llm)

    async def read():
        async for _ in agent.run_events("go", request_id="r1", session_id="s1"):
            pass

    run = asyncio.create_task(read())
    await asyncio.wait_for(llm.under_way.wait(), 30)
    await agent.cancel_request("r1")

    assert await _ends_by_itself(run)
    assert llm.booked == [("ended on its token", {"completion_tokens": 50})]


async def test_a_stop_while_a_hook_waits_for_its_own_model_call_ends_the_run_as_cancelled():
    """A summary before the step: its call raises CancelledError on the run's token, which is no fault of the hook."""
    asking, later = asyncio.Event(), []

    class Summarizes(PluginHook):
        async def on_pre_llm_call(self, context):
            asking.set()
            await context.cancellation_token.wait_for_cancellation()
            raise asyncio.CancelledError("Request cancelled by user")

    class Later(PluginHook):
        async def on_pre_llm_call(self, context):
            later.append(context)
            return HookResult(success=True)

    llm = _SilentModel(streams=True)
    agent = _agent(llm)
    registry = agent._hook_manager.registry = HookRegistry(default_timeout=30.0)
    await registry.register_hook(HookType.PRE_LLM_CALL, "a.summarizes", Summarizes("summarizes"))
    await registry.register_hook(HookType.PRE_LLM_CALL, "b.later", Later("later"))

    async def read():
        return [event["type"] async for event in agent.run_events("go", request_id="r1", session_id="s1")]

    run = asyncio.create_task(read())
    await asyncio.wait_for(asking.wait(), 30)
    await agent.cancel_request("r1")

    assert await _ends_by_itself(run)
    assert [kind for kind in run.result() if kind in ("cancelled", "error", "end")] == ["cancelled", "end"]
    assert not later and not llm.silent.is_set(), "the run went on after the stop"
    assert registry.get_stats("a.summarizes") == {}, "booked as a failure of the hook"


async def test_a_stop_after_the_answer_has_come_keeps_it():
    answered = asyncio.Event()

    async def answers_then_closes(messages, tools, cancellation_token=None, status_scope=None):
        yield {"type": "final", "assistant": {"role": "assistant", "content": "Hallo"}}
        answered.set()
        await asyncio.sleep(0.3)        # the connection is given back

    agent = _agent(SimpleNamespace(model="m", supports_streaming=lambda: True,
                                   chat_tools_streaming=answers_then_closes))

    async def read():
        async for _ in agent.run_events("go", request_id="r1", session_id="s1"):
            pass

    run = asyncio.create_task(read())
    await asyncio.wait_for(answered.wait(), 30)
    await agent.cancel_request("r1")

    assert await _ends_by_itself(run)
    assert [m.content for m in agent._session_tracker.get_session_messages("s1")] == ["go", "Hallo"]


async def test_a_model_that_is_a_run_of_its_own_is_given_the_time_to_stop(monkeypatch):
    """A coding CLI stops its run on the token, longer than the other two waits: a cancel into that would cost the
    steps it hands over last."""
    monkeypatch.setattr(llm_call, "CLEANUP_WAIT_S", 0.1)
    monkeypatch.setattr(llm_call, "STREAM_GRACE_S", 0.1)
    called = asyncio.Event()

    async def stops_its_own_run(messages, tools, cancellation_token=None, status_scope=None):
        called.set()
        await cancellation_token.wait_for_cancellation()
        await asyncio.sleep(0.6)
        current_model_steps.get()([
            ChatMessage(role="assistant", content="", tool_calls=[
                {"id": "cli_1", "type": "function", "function": {"name": "look", "arguments": "{}"}}]),
            ChatMessage(role="tool", content="seen", tool_call_id="cli_1")])
        raise asyncio.CancelledError("Request cancelled by user")

    agent = _agent(SimpleNamespace(model="m", supports_streaming=lambda: False, chat_tools=stops_its_own_run))

    async def read():
        async for _ in agent.run_events("go", request_id="r1", session_id="s1"):
            pass

    run = asyncio.create_task(read())
    await asyncio.wait_for(called.wait(), 30)
    await agent.cancel_request("r1")

    assert await _ends_by_itself(run)
    assert [m.role for m in agent._session_tracker.get_session_messages("s1")] == ["user", "assistant", "tool"]


@STREAMS_OR_NOT
async def test_a_model_call_that_outlasts_its_cancel_is_named_in_the_log(streams, monkeypatch, caplog):
    monkeypatch.setattr(llm_call, "CLEANUP_WAIT_S", 0.01)   # less than _SilentModel takes to give its request back
    llm = _SilentModel(streams)
    agent = _agent(llm)

    async def read():
        async for _ in agent.run_events("go", request_id="r1", session_id="s1"):
            pass

    run = asyncio.create_task(read())
    await asyncio.wait_for(llm.silent.wait(), 30)
    run.cancel()

    assert await _ends_by_itself(run)
    assert "may go on and be billed" in caplog.text


@STREAMS_OR_NOT
async def test_a_run_cancelled_while_its_model_is_silent_has_ended_the_call_first(streams):
    llm = _SilentModel(streams)
    agent = _agent(llm)

    async def read():
        async for _ in agent.run_events("go", request_id="r1", session_id="s1"):
            pass

    run = asyncio.create_task(read())
    await asyncio.wait_for(llm.silent.wait(), 30)
    run.cancel()

    assert await _ends_by_itself(run) and llm.ended


@STREAMS_OR_NOT
async def test_a_status_line_does_not_wait_for_the_model_to_speak(streams):
    """What a client says before a wait of its own ("asking again in 60 s") is told while it waits."""
    llm = _SilentModel(streams)
    agent = _agent(llm)
    agent.system_config.status.llm_heartbeat_interval = 0       # any event of the call takes a waiting line along

    async def read():
        async for event in agent.run_events("go", session_id="s1"):
            if "asking again" in str(event.get("message")):
                llm.speak.set()

    assert await _ends_by_itself(asyncio.create_task(read())), "the line came after the wait it announces"


@STREAMS_OR_NOT
async def test_a_heartbeat_goes_out_while_the_model_says_nothing(streams):
    """On the run's own stream: an inline run's reader gets no other byte for as long as the call takes."""
    llm = _SilentModel(streams)
    agent = _agent(llm)
    agent.system_config.status.llm_heartbeat_interval = 0.1

    async def read():
        async for event in agent.run_events("go", session_id="s1"):
            if event["type"] == "heartbeat" and llm.silent.is_set():
                llm.speak.set()

    assert await _ends_by_itself(asyncio.create_task(read())), "no heartbeat while the model was silent"


async def test_a_stream_is_opened_read_and_closed_in_one_task():
    """A timeout or a cancel scope the client holds across its yields has to end in the task that entered it --
    whichever task reads the run, and whichever closes it."""
    llm = _SilentModel(streams=True)
    run = _agent(llm).run_events("go", session_id="s1")

    async def read_up_to_the_first_delta():
        async for event in run:
            if event["type"] == "thinking_delta":
                return

    await asyncio.create_task(read_up_to_the_first_delta())
    await run.aclose()

    assert len(llm.tasks) == 1


async def test_the_hook_phases_end_with_their_hooks():
    """Not at the next look at them: with nothing to do they take a few turns of the loop, not a tick of the clock,
    which every step of every run would wait out twice."""
    llm = _SilentModel(streams=False)
    llm.speak.set()
    agent = _agent(llm)
    turns: dict[str, int] = {}

    def counted(name):
        phase = getattr(agent, name)

        async def run_phase(run, st):
            turned = 0

            async def turn():
                nonlocal turned
                while True:
                    await asyncio.sleep(0)
                    turned += 1

            turning = asyncio.create_task(turn())
            try:
                async for event in phase(run, st):
                    yield event
            finally:
                turns[name] = turned
                turning.cancel()

        return run_phase

    for name in ("_run_pre_llm_hooks", "_run_post_llm_hooks"):
        setattr(agent, name, counted(name))
    events = [event async for event in agent.run_events("go", session_id="s1")]

    assert events[-1]["type"] == "end" and set(turns) == {"_run_pre_llm_hooks", "_run_post_llm_hooks"}
    assert max(turns.values()) < 50, turns


@pytest.mark.parametrize("seconds, expected", [(0, 0), (0.05, 3), (0.1, 3)])
async def test_a_heartbeat_interval_under_one_poll_does_not_divide_by_zero(seconds, expected):
    async def answers_after_three_polls(*_args, **_kwargs):
        await asyncio.sleep(0.25)
        return {"assistant": {"content": "done"}}

    llm = SimpleNamespace(chat_tools=answers_after_three_polls)
    events = [event async for event in _polled_call(
        llm, [], [], cancellation_token=None, step=0, yield_pending_status_fn=lambda: [], status_scope=None,
        wire_format={}, timeouts=None, heartbeat_interval_seconds=seconds)]

    assert events[-1]["type"] == "thinking_complete"
    # 0 turns heartbeats off; under one poll (0.1s) there is one every poll.
    assert len([e for e in events if e["type"] == "heartbeat"]) == expected


async def test_collecting_a_result_lets_a_cancel_through():
    from agent_system.servers.agent.result_utils import collect_final_result

    class Waits:
        name = "waits"

        async def run_events(self, *_args, **_kwargs):
            await asyncio.Event().wait()
            yield {}

    task = asyncio.ensure_future(collect_final_result(Waits(), "do it", session_id="s1"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_a_request_tree_is_its_root_and_the_ids_under_it():
    assert in_request_tree("r1", "r1")
    assert in_request_tree("r1_003", "r1")
    assert in_request_tree("r1_003_sub_x", "r1")
    assert not in_request_tree("r10", "r1")
    assert not in_request_tree("r1", "r1_003")
    assert not in_request_tree("r1", "")


def test_the_task_text_of_a_message():
    assert task_text("plain") == "plain"
    assert task_text(ChatMessage(role="user", content="hi")) == "hi"
    assert task_text(ChatMessage(role="user", content=[TextContent(text="a"), TextContent(text="b")])) == "a b"
    assert task_text(ChatMessage(role="user", content=[])) == "[multimodal input]"


def test_conversation_keeps_compacted_system_messages_only():
    breadcrumb = ChatMessage(role="system", content='{"type": "pruned_notice", "count": 3}')
    assert is_compaction_system_message(breadcrumb)
    kept = conversation_messages([ChatMessage(role="system", content="prompt"), breadcrumb,
                                  {"role": "user", "content": "hi"}])
    assert kept == [breadcrumb, {"role": "user", "content": "hi"}]
