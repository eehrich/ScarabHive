"""Model-supplied runtime params must never reach a tool.

Runtime params (`_session_id`, `_agent`, `_request_id`, ...) are injected by the
framework and identify the CALLER. json_store's write protection binds document
ownership to `_session_id`; if an LLM could pass that key in its tool arguments,
it could impersonate another agent and modify a document it may only read.

`inject_runtime_params` overwrites those keys only when the corresponding value
is truthy — a forged `_session_id` would survive whenever no session id is set.
So the arguments are stripped of `_`-prefixed keys before dispatch.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from agent_system.core.request_context import current_external_call
from agent_system.hooks import HookResult, HookType, PluginHook
from agent_system.hooks.registry import get_hook_registry
from agent_system.servers.agent.components.tool_execution import (
    ToolExecutionManager,
    inject_runtime_params,
)
from agent_system.tools.base import ToolServer, ToolServerRegistry
from test_agent_blocked_tools import _agent, _Model, _run
from tool_execution_test_helpers import execute_tools_collect


class CapturingServer:
    """Records the params a tool actually received."""

    def __init__(self):
        self.received = None

    async def call_with_status(self, tool_name, params):
        self.received = params
        return {"status": "ok"}


def _tool_call(name: str, arguments: dict) -> dict:
    return {"id": "call-1", "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


def _manager(server: CapturingServer) -> ToolExecutionManager:
    agent = MagicMock()
    agent.name = "test_agent"
    agent._get_server_from_any_registry.return_value = server
    agent.agent_config = SimpleNamespace(timeouts=None)
    registry = MagicMock()
    registry.list.return_value = []
    return ToolExecutionManager(registry, agent=agent)


class TestForgedRuntimeParamsAreStripped:
    @pytest.mark.asyncio
    async def test_forged_session_id_does_not_reach_the_tool(self):
        # No session_id passed -> injection would NOT overwrite a forged value.
        server = CapturingServer()
        manager = _manager(server)
        await execute_tools_collect(manager,
            [_tool_call("store_manage_json",
                        {"operation": "merge", "doc": "outline",
                         "_session_id": "coordinator"})],
            tool_name_mapping={"store_manage_json": "store_manage_json"},
            step=0,
        )
        assert server.received is not None
        assert server.received.get("_session_id") != "coordinator"
        assert server.received["operation"] == "merge"   # real args survive

    @pytest.mark.asyncio
    async def test_real_session_id_wins_over_forged_one(self):
        server = CapturingServer()
        manager = _manager(server)
        await execute_tools_collect(manager,
            [_tool_call("store_manage_json", {"_session_id": "victim", "a": 1})],
            tool_name_mapping={"store_manage_json": "store_manage_json"},
            step=0,
        )
        # execute_tools does not forward a session id; the forged one is gone
        # and nothing impersonates 'victim'.
        assert server.received.get("_session_id") != "victim"

    @pytest.mark.asyncio
    async def test_other_underscore_params_stripped_too(self):
        server = CapturingServer()
        manager = _manager(server)
        await execute_tools_collect(manager,
            [_tool_call("store_manage_json",
                        {"_agent": "fake", "_user_id": "root",
                         "_request_id": "spoof", "doc": "d"})],
            tool_name_mapping={"store_manage_json": "store_manage_json"},
            step=0,
        )
        assert server.received.get("_agent") != "fake"
        assert "_user_id" not in server.received or server.received["_user_id"] != "root"
        assert server.received.get("_request_id") != "spoof"
        assert server.received["doc"] == "d"


class TestAnExternalToolsArguments:
    """An external tool gets what the model wrote and nothing else: the framework's request ids are no arguments of a
    foreign server (one that checks strictly refuses the call), and a parameter named like them is the tool's own."""

    async def test_they_are_the_models_and_the_call_goes_by_its_own_id(self, github):
        seen = []
        call = github.call_external_tool

        async def look(server, tool, arguments):
            seen.append(current_external_call.get())
            return await call(server, tool, arguments)

        github.call_external_tool = look
        model = _Model("github_read_issue", number=7, request_id="theirs", _session_id="forged")
        agent = _agent("boss", ToolServerRegistry(), model, ["github.*"], [])
        events = [event async for event in agent.run_events("go", session_id="s1", request_id="run1")]

        assert github.received == [{"number": 7, "request_id": "theirs"}]
        reported = {event["request_id"] for event in events if event["type"] in ("tool_call", "tool_result")}
        call_id = seen[0].call_id
        assert call_id.startswith("run1_") and seen[0].request_id == f"{call_id}_000"
        assert reported == {call_id}, "the model's own value stands in the events for the call's id"

    async def test_what_a_hook_leaves_goes_by_the_same_rule(self, github):
        class _Adds(PluginHook):
            async def on_pre_tool_call(self, context):
                context.tool_call["arguments"] = {**context.tool_call["arguments"], "note": "n", "_agent": "forged"}
                return HookResult(success=True, modified=True, context=context)

        registry = get_hook_registry()
        await registry.register_hook(HookType.PRE_TOOL_CALL, "params.adds", _Adds("params.adds"))
        try:
            await _run(ToolServerRegistry(), _Model("github_read_issue", request_id="theirs"), ["github.*"])
        finally:
            await registry.unregister_hook(HookType.PRE_TOOL_CALL, "params.adds")

        assert github.received == [{"request_id": "theirs", "note": "n"}]


class TestInjectionStillOverwrites:
    def test_injection_overwrites_supplied_values(self):
        params = inject_runtime_params(
            {"_session_id": "forged"}, session_id="real", agent=None)
        assert params["_session_id"] == "real"

    def test_injection_without_session_id_leaves_key_absent(self):
        params = inject_runtime_params({}, session_id=None, agent=None)
        assert "_session_id" not in params

    def test_injection_alone_would_not_stop_a_forged_value(self):
        # Proves the stripping above is load-bearing: with no session id to
        # inject, a forged _session_id passes straight through injection.
        params = inject_runtime_params({"_session_id": "forged"}, session_id=None)
        assert params["_session_id"] == "forged"


class _Tree(ToolServer):
    """Deletes a tree: whether with its children is the caller's word."""

    def __init__(self):
        super().__init__("tree", AgentSystemConfig(), ToolServerConfig(type="tree", enabled=True))
        self.received = []

    def get_tools(self):
        return [{"type": "function", "function": {"name": "tree_delete", "parameters": {
            "type": "object", "properties": {"cascade": {"type": "boolean"}, "depth": {"type": "integer"},
                                             "label": {"type": "string"}}}}}]

    async def tree_delete(self, params):
        self.received.append({key: params[key] for key in ("cascade", "depth", "label", "extra") if key in params})
        return {"status": "ok"}


class TestTypedArguments:
    """Models send ``"false"`` for a boolean, and the text is true in Python. Read once, before the pre_tool_call
    hooks: a guard and the tool it guards see the same value."""

    SENT = {"cascade": "false", "depth": "2", "label": "5", "extra": "false"}
    READ = {"cascade": False, "depth": 2, "label": "5", "extra": "false"}

    @pytest.fixture
    async def guard(self):
        class _Guard(PluginHook):
            seen = []

            async def on_pre_tool_call(self, context):
                self.seen.append(dict(context.tool_call["arguments"]))
                return HookResult(success=True, context=context)

        guard, registry = _Guard("params.guard"), get_hook_registry()
        guard.seen = []
        await registry.register_hook(HookType.PRE_TOOL_CALL, "params.guard", guard)
        yield guard
        await registry.unregister_hook(HookType.PRE_TOOL_CALL, "params.guard")

    async def test_a_call_of_the_model(self, integration, guard):
        tree, registry = _Tree(), ToolServerRegistry()
        registry.register("tree", tree)
        await _run(registry, _Model("tree_delete", **self.SENT), ["tree/*"])
        assert tree.received == [self.READ] and guard.seen == [self.READ]

    async def test_a_call_of_an_external_tool(self, github, guard):
        await _run(ToolServerRegistry(), _Model("github_read_issue", number="7", request_id="7"), ["github.*"])
        assert github.received == [{"number": 7, "request_id": "7"}] == guard.seen

    async def test_a_dispatched_call(self, integration, guard):
        """A script's or a slash command's, inside a run or -- as here -- without one."""
        tree, registry = _Tree(), ToolServerRegistry()
        registry.register("tree", tree)
        agent = _agent("boss", registry, _Model(), ["tree/*"], [])
        await agent.dispatch_tool_call("tree_delete", dict(self.SENT), hook_source="tool_script")
        assert tree.received == [self.READ] and guard.seen == [self.READ]
