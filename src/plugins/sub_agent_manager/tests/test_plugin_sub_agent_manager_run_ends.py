"""only_run_ends: the hook appends a sub-agent only when its background run ended unread.

A spawn or a continue is the agent's own doing and appends nothing, and so does an
ending the agent already read (wait, poll) or brought about itself (cancel). An
ending nobody read yet is news, announced once. The injector is built anew for
every call; what is unread and announced lives in the server's job table.
"""
from unittest.mock import AsyncMock, MagicMock, patch

from agent_system.config.models import ToolServerConfig
from agent_system.hooks.plugin_hook import HookContext, HookType
from agent_system.llm.models import ChatMessage
from plugins.sub_agent_manager.server import SubAgentManagerServer


def _sub_agent(n):
    return {"instance_id": f"sub_worker_{n:04d}", "agent_type": "worker", "status": "active",
            "created_at": f"2026-12-09T09:00:0{n}Z", "task_summary": f"task {n}"}


class _Coordinator:
    """The server's hook path, called the way the registry calls it: the agent's
    override arrives as hook_config, one HookContext per LLM call."""

    def __init__(self, sub_agents):
        self.server = SubAgentManagerServer("work_sam", MagicMock(), ToolServerConfig(enabled=True))
        self.manager = MagicMock()
        self.manager.list_sub_sessions = AsyncMock(return_value=sub_agents)
        self.status = {}
        self.messages = [ChatMessage(role="user", content="go")]

    def run(self, n):
        """A background run in flight, as lifecycle files it."""
        self.server._async_jobs[f"sub_worker_{n:04d}"] = {"status": "running"}
        self.status[f"sub_worker_{n:04d}"] = "running"

    def end(self, n, status="idle", **fields):
        """Its ending, as async_jobs marks it: kept until somebody reads it."""
        self.server._async_jobs[f"sub_worker_{n:04d}"].update(_awaiting_poll=True, **fields)
        self.status[f"sub_worker_{n:04d}"] = status

    async def call(self):
        async def shown(metadata, user_id, **_):
            return self.status.get(metadata["instance_id"], "idle")

        context = HookContext(hook_type=HookType.PRE_LLM_CALL, request_id="req", session_id="parent",
                              agent=MagicMock(), agent_name="coordinator", messages=self.messages,
                              step=1, hook_config={"only_run_ends": True})
        with patch.object(self.server, "_get_manager", return_value=self.manager), \
                patch.object(self.server, "_shown_status", side_effect=shown):
            result = await self.server.on_pre_llm_call(context)
        self.messages = context.messages
        return result

    def blocks(self):
        return [m.content for m in self.messages if m.injected_by == "sub_agent_manager:work_sam"]


async def test_a_spawn_appends_nothing_and_its_end_appends_it_once():
    coordinator = _Coordinator([_sub_agent(1), _sub_agent(2)])
    coordinator.run(1)
    coordinator.run(2)
    await coordinator.call()
    assert coordinator.blocks() == [], "a spawn is the agent's own doing"

    coordinator.end(1)
    result = await coordinator.call()
    assert result.modified is True
    [block] = coordinator.blocks()
    assert "## Sub-Agent Runs Ended" in block
    assert "sub_worker_0001" in block and "sub_worker_0002" not in block, block

    await coordinator.call()
    assert len(coordinator.blocks()) == 1, "an ended run is announced once"


async def test_a_failed_or_cancelled_run_is_announced_too():
    coordinator = _Coordinator([_sub_agent(1), _sub_agent(2)])
    coordinator.run(1)
    coordinator.run(2)
    coordinator.end(1, "failed")
    coordinator.end(2, "cancelled")
    await coordinator.call()
    [block] = coordinator.blocks()
    assert "| failed |" in block and "| cancelled |" in block, block


async def test_a_run_that_ended_before_the_next_call_is_announced():
    coordinator = _Coordinator([_sub_agent(1)])
    coordinator.run(1)
    coordinator.end(1)
    await coordinator.call()
    assert len(coordinator.blocks()) == 1, "never seen running, still unread news"


async def test_what_the_agent_read_waited_for_or_ended_itself_appends_nothing():
    coordinator = _Coordinator([_sub_agent(1), _sub_agent(2), _sub_agent(3)])
    coordinator.status = {"sub_worker_0001": "idle"}  # blocking: no job was ever filed
    coordinator.run(2)
    coordinator.end(2)
    del coordinator.server._async_jobs["sub_worker_0002"]  # a wait or poll took the job
    coordinator.run(3)
    coordinator.end(3, "cancelled", _ended_by_caller=True)
    await coordinator.call()
    assert coordinator.blocks() == []
