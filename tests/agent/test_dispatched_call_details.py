"""A call made in process (Agent.dispatch_tool_call: a script's call) reports what it was asked and answered.

Its status line reached the chat over the status bus, its arguments and result went nowhere: the line of a
script's call opened nothing, live or read back. The real dispatch, the real forwarder, the real status bus.
"""
from __future__ import annotations

import asyncio

import pytest

from agent_system.llm.models import ChatMessage
from agent_system.servers.agent.components import status_forwarding
from agent_system.servers.agent.components.status_forwarding import StatusEventForwarder
from agent_system.tools.status import status_bus, status_scope
from test_dispatch_tool_call import make_agent
from test_reasoning_loop_wiring import _real_agent


class _ScopedServer:
    """A server whose call says a status line under the call's id, as SchemaBasedToolServer.call_with_status does."""

    def __init__(self, result):
        self.result = result

    async def call_with_status(self, tool_name, params):
        async with status_scope(status_bus, f"{tool_name}()", params["request_id"]) as scope:
            await scope.end("done")
        return self.result


@pytest.fixture
async def run():
    forwarder = StatusEventForwarder()
    await forwarder.start_forwarding("r1")
    yield forwarder
    await forwarder.stop_forwarding()


async def _dispatch(run, result, hook_source="tool_script", **kw):
    messages = [ChatMessage(role="user", content="go")]
    run.begin_step(1, messages)
    message = ChatMessage(role="assistant", content="", step=1)
    messages.append(message)
    run.stamp(messages)
    agent = make_agent({"app": _ScopedServer(result)}, allowed=["app/*"])
    await agent.dispatch_tool_call("app_find", {"q": 1}, request_id="r1_005_ts01", hook_source=hook_source, **kw)
    return message


async def test_a_dispatched_call_tells_the_run_what_it_was_asked_and_answered(run):
    message = await _dispatch(run, {"status": "ok", "hits": [1, 2], "_multimodal_content": [{"path": "x.png"}]},
                              injected_params={"token": "secret"})

    events = run.get_pending_events()
    kinds = [e["type"] for e in events]
    assert kinds.index("status") < kinds.index("dispatched_call"), (
        "said before its line: the page has no row to hang it on and makes a loose one")
    assert "tool_call" not in kinds and "tool_result" not in kinds, (
        "reported as the model's own call: result['calls'] and an eval's count would count the script's calls")
    call = next(e for e in events if e["type"] == "dispatched_call")
    assert call["request_id"] == "r1_005_ts01" and call["action"] == "app_find"
    assert call["params"] == {"q": 1}, "an injected value reached the page"
    assert call["result"] == {"status": "ok", "hits": [1, 2]}
    line = next(line for line in message.status_lines if line["request_id"] == "r1_005_ts01")
    assert line["call"] == {"arguments": {"q": 1}, "result": {"status": "ok", "hits": [1, 2]}}, (
        "read back, the call's line opens on nothing")


async def test_a_call_made_while_the_model_is_at_work_is_told_before_it_answers():
    """A coding CLI as the model makes the run's calls through its gateway, for hours: the page follows them."""
    told = asyncio.Event()

    class _CallsAsItWorks:
        model = "m"

        def supports_streaming(self):
            return False

        async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
            gateway = make_agent({"app": _ScopedServer({"status": "ok"})}, allowed=["app/*"])
            await gateway.dispatch_tool_call("app_find", {"q": 1}, request_id="r2_001_ts01", hook_source="tool_script")
            await asyncio.wait({asyncio.ensure_future(told.wait())}, timeout=10)
            return {"assistant": {"role": "assistant", "content": "told" if told.is_set() else "not told"}}

    agent = _real_agent()
    agent.llm = _CallsAsItWorks()
    events = []
    async for event in agent.run_events("go", request_id="r2", session_id="s2"):
        events.append(event)
        if event["type"] == "dispatched_call":
            told.set()

    assert [e["params"] for e in events if e["type"] == "dispatched_call"] == [{"q": 1}]
    assert next(e for e in events if e["type"] == "final")["summary"] == "told"


async def test_a_long_answer_is_kept_cut_and_says_how_much_is_missing(run, monkeypatch):
    monkeypatch.setattr(status_forwarding, "MAX_CALL_CHARS", 50)
    message = await _dispatch(run, {"text": "x" * 200})

    kept = next(line for line in message.status_lines if line["request_id"] == "r1_005_ts01")["call"]
    assert kept["arguments"] == {"q": 1}
    assert isinstance(kept["result"], str) and len(kept["result"]) < 120 and "more characters" in kept["result"]
    assert next(e for e in run.get_pending_events() if e["type"] == "dispatched_call")["result"] == {"text": "x" * 200}, (
        "the live page gets the whole answer, as for the model's own calls")


async def test_a_call_no_run_streams_reports_to_nobody():
    agent = make_agent({"app": _ScopedServer({"status": "ok"})}, allowed=["app/*"])
    assert await agent.dispatch_tool_call("app_find", {}, request_id="nobody_ts01",
                                          hook_source="tool_script") == {"status": "ok"}


async def test_a_callers_own_call_reports_nothing(run):
    """A state machine hands its secrets in among the arguments and redacts the result only after the call: its
    calls (no hook_source) must not show them."""
    message = await _dispatch(run, {"api_key": "secret"}, hook_source=None)

    assert not [e for e in run.get_pending_events() if e["type"] == "dispatched_call"]
    assert all("call" not in line for line in message.status_lines)


async def test_a_report_that_fails_leaves_the_call_as_it_ran(run, monkeypatch):
    def broken(*_args):
        raise ValueError("Circular reference detected")
    monkeypatch.setattr(status_forwarding, "report_dispatched_call", broken)

    agent = make_agent({"app": _ScopedServer({"status": "ok"})}, allowed=["app/*"])
    assert await agent.dispatch_tool_call("app_find", {}, request_id="r1_005_ts01",
                                          hook_source="tool_script") == {"status": "ok"}
