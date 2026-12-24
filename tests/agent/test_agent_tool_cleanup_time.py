"""A cancelled run gives each of its tool calls the cleanup time of ``timeouts.tool_cleanup_timeout``.

The run's own cleanup time (``logging.cancellation.cleanup_timeout``) is the shorter one by default. A tool that kills
a process tree or writes what it has so far finishes that; one that does not look at its token is cut at the tool's
deadline; and the run is over only once its tools are. Real path: Agent.run_events, the tool step, the cancellation
monitor; only the LLM is scripted.
"""
from __future__ import annotations

import asyncio

import pytest

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from agent_system.core import cancellation
from agent_system.tools.base import ToolServer, ToolServerRegistry
from test_agent_blocked_tools import _agent, _Model

pytestmark = pytest.mark.usefixtures("integration")


class _Build(ToolServer):
    """Its tool runs until the cancel and then cleans up for *needs* seconds."""

    def __init__(self, needs: float):
        super().__init__("build", AgentSystemConfig(), ToolServerConfig(type="build", enabled=True))
        self.needs = needs
        self.started = asyncio.Event()
        self.ended = ""

    def get_tools(self):
        return [{"type": "function", "function": {
            "name": "build_run", "parameters": {"type": "object", "properties": {}}}}]

    async def build_run(self, params):
        self.started.set()
        await params["_cancellation_token"].wait_for_cancellation()
        try:
            await asyncio.sleep(self.needs)
        except asyncio.CancelledError:
            self.ended = "cut"
            raise
        self.ended = "cleaned up"
        return {"status": "ok"}


@pytest.fixture
async def run_time(monkeypatch):
    """The run's cleanup time: 0.2 s, looked at every 0.05 s."""
    manager = cancellation.CancellationManager(default_cleanup_timeout=0.2, monitor_interval=0.05)
    monkeypatch.setattr(cancellation, "_cancellation_manager", manager)
    yield manager
    await manager.shutdown()


@pytest.mark.parametrize("tool_time,needs,ended,after", [
    (5.0, 0.7, "cleaned up", 0.7),
    (0.8, 5.0, "cut", 0.8),
    (0.1, 5.0, "cut", 0.1),
])
async def test_a_tool_call_has_its_own_time_to_clean_up(run_time, tool_time, needs, ended, after):
    build, registry = _Build(needs), ToolServerRegistry()
    registry.register("build", build)
    agent = _agent("boss", registry, _Model("build_run"), ["build/*"], [])
    agent.agent_config.timeouts.tool_cleanup_timeout = tool_time

    async def run():
        return [(event["type"], build.ended) async for event in
                agent.run_events("go", session_id="s1", request_id="run1")]

    task = asyncio.ensure_future(run())
    await asyncio.wait_for(build.started.wait(), 10)
    since = asyncio.get_running_loop().time()
    run_time.cancel_request("run1")
    events = await asyncio.wait_for(task, 10)

    assert build.ended == ended
    assert after - 0.05 <= asyncio.get_running_loop().time() - since < after + 1.0
    assert [at for kind, at in events if kind in ("cancelled", "end")] == [ended] * 2, "over before its tool was"
