"""A message handed to a run stays in the session, however the run ends.

The run has its session -- from then on an append goes to it (append_user_message) -- and builds its conversation
after that. When that fails, _finalize_request has no conversation to take late messages into, and the message went
with the request entry: answered "appended", and gone. A request refused its session takes no message at all. A tool
that replaces the history (compact) puts a second list beside the run's own until its step is over: what is saved is
that one, so late messages belong into it.
"""
from __future__ import annotations

import asyncio
import contextlib

import pytest

from agent_system.hooks import HookContext, HookRegistry, HookResult, HookType, PluginHook
from agent_system.llm.models import ChatMessage
from agent_system.servers.agent.components.status_forwarding import StatusEventForwarder
from test_reasoning_loop_wiring import _real_agent


@pytest.mark.parametrize("error", [RuntimeError("No LLM available"), KeyError("a bug in the setup")],
                         ids=["RuntimeError", "KeyError"])
async def test_a_message_handed_to_a_run_that_failed_to_start_stays(error):
    """With the question the run was started on, in front of it: alone it would answer nothing anybody asked."""
    agent = _real_agent()
    tracker = agent._session_tracker

    async def fails_on_its_way_in(*, request_id, session_id, **kwargs):
        assert await tracker.append_user_message(request_id, "sent while it started"), \
            "fixture: the run's request was not registered yet"
        raise error

    agent._initialize_request_and_conversation = fails_on_its_way_in
    at_the_end = None
    events = []
    async for event in agent.run_events("hello", request_id="r1", session_id="s1"):
        events.append(event)
        if event.get("type") == "end":
            at_the_end = (agent._request_manager.get_active_requests(), tracker.check_session_locked("s1")[0])

    assert any(event.get("type") == "error" for event in events), "fixture: the run did not fail"
    assert [(m.content, m.request_id) for m in tracker.get_session_messages("s1")] == [
        ("hello", "r1"), ("sent while it started", None)]
    assert at_the_end == ([], False), "`end` went out while the session was still held: the next message is refused"


class _Answers:
    model = "test/model"

    def supports_streaming(self) -> bool:
        return False

    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
        return {"assistant": {"role": "assistant", "content": "Hallo"}}


class _CallsCompact:
    """Asks for one tool call; no second call is reached here."""

    model = "test/model"

    def supports_streaming(self) -> bool:
        return False

    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
        return {"assistant": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "compact", "arguments": "{}"}}]}}


class _KeepsWhatItWasHanded(PluginHook):
    def __init__(self):
        super().__init__("keeps_messages", {})
        self.contents: list = []

    async def on_session_end(self, context: HookContext) -> HookResult:
        self.contents = [m.content for m in context.messages or []]
        return HookResult(success=True)


@pytest.mark.parametrize("ending", ["the reader closes the run", "the run is cancelled hard", "the tool step raises"])
async def test_a_message_typed_after_a_tool_replaced_the_history_stays(ending):
    agent = _real_agent()
    agent.llm = _CallsCompact()
    tracker = agent._session_tracker
    tracker.set_session_messages("s1", [ChatMessage(role="user", content="an old turn")])
    registry, at_session_end = HookRegistry(default_timeout=5.0), _KeepsWhatItWasHanded()
    await registry.register_hook(HookType.SESSION_END, "test.keeps_messages", at_session_end)
    agent._hook_manager.registry = registry
    typed = asyncio.Event()

    async def compact_and_a_call_that_works_on(**kwargs):
        tracker.set_compacted_messages("s1", [ChatMessage(role="user", content="SUMMARY")])
        yield {"type": "status", "event": {"type": "status", "message": "the other call works"}}
        if ending == "the tool step raises":
            raise ValueError("boom")
        await asyncio.Event().wait()

    agent._tool_execution_manager.execute_tools_streaming = compact_and_a_call_that_works_on

    async def run():
        async with contextlib.aclosing(agent.run_events("go", request_id="r1", session_id="s1")) as events:
            async for event in events:
                if event.get("message") == "the other call works":
                    assert await agent.append_user_message("r1", "typed while it worked")
                    typed.set()
                    if ending == "the reader closes the run":
                        return

    task = asyncio.create_task(run())
    await asyncio.wait_for(typed.wait(), timeout=30)
    if ending == "the run is cancelled hard":
        await asyncio.sleep(0)  # the run waits in its tool step again
        task.cancel()
    await asyncio.wait({task}, timeout=30)

    assert [m.content for m in tracker.get_session_messages("s1")] == ["SUMMARY", "typed while it worked"]
    assert at_session_end.contents == ["SUMMARY", "typed while it worked"], "the hooks were handed another list"


@pytest.mark.parametrize("broken", ["get_compacted_messages", "drain_appended_messages", "stamp",
                                    "clear_compacted_messages"])
async def test_an_error_on_the_way_to_the_last_save_does_not_cost_it(broken, monkeypatch, caplog):
    agent = _real_agent()
    agent.llm = _Answers()
    tracker = agent._session_tracker
    saved = []

    async def to_disk(session_id):
        saved.append([m.content for m in tracker.get_session_messages(session_id)])
        return True

    def fails(*_args):
        raise RuntimeError("not to be had")

    agent._save_session_to_disk = to_disk
    events = []
    async for event in agent.run_events("go", request_id="r1", session_id="s1"):
        events.append(event["type"])
        if event["type"] == "final":        # the steps are over: from here on only the end of the run asks
            monkeypatch.setattr(StatusEventForwarder if broken == "stamp" else tracker, broken, fails)

    assert "final" in events, "fixture: the run did not get to its answer"
    assert events[-1] == "end" and saved[-1] == ["go", "Hallo"]
    assert "not to be had" in caplog.text


async def test_a_request_that_waits_for_its_session_takes_no_message():
    """Refused the session, it ends; whoever writes to it must hear that nobody took the message."""
    agent = _real_agent()
    agent.agent_config.timeouts.session_lock_timeout = 0.2
    tracker = agent._session_tracker
    assert await tracker.acquire_session_lock("s1", "write_1", writer=True), "fixture: an append being saved"

    async def run():
        return [event async for event in agent.run_events("hello", session_id="s1", request_id="run_1")]

    task = asyncio.ensure_future(run())
    await asyncio.sleep(0.05)
    assert await tracker.is_request_active("run_1"), "fixture: the request is not waiting yet"
    taken = await agent.append_user_message("run_1", "and this")
    events = await task

    assert any(event.get("error_type") == "session_locked" for event in events), f"fixture: not refused: {events}"
    assert taken is False


async def test_a_run_takes_messages_from_its_first_event_on():
    agent = _real_agent()
    async for event in agent.run_events("hello", session_id="s1", request_id="run_1"):
        assert event["type"] == "start"
        assert await agent.append_user_message("run_1", "and this")
        break
