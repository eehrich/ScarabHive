"""Tests for Agent.dispatch_tool_call (programmatic tool dispatch) and its
parity with schema-build tool filtering.

The security invariant of scripted tool chains (tool_script plugin): a tool the
LLM cannot see (allowed/blocked filtering at schema build) must not be
dispatchable programmatically — and a tool the LLM CAN see must be. Both paths
share ONE matcher (tool_matches_patterns); these tests pin that parity and the
dispatch behavior itself.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict

from unittest.mock import AsyncMock

import pytest

from agent_system.config.models import AgentConfig, ToolConfig
from agent_system.core.request_context import current_tool_bindings, current_tool_scope
from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from agent_system.servers.agent.server import Agent
from agent_system.servers.agent.tool_discovery import ToolDiscoveryService
from agent_system.servers.agent.tool_schema_builder import (
    ToolSchemaBuilder,
    server_matches_patterns,
    tool_matches_patterns,
)
from agent_system.servers.agent.components.tool_execution import (
    ToolDispatchError,
    inject_runtime_params,
)
from agent_system.tools.base import ToolDef
from agent_system.tools.base import ToolServerRegistry
from test_agent_blocked_tools import _agent as real_agent, _Model
from agent_system.tools.schema_based import SchemaBasedToolServer


# ---------------------------------------------------------------------------
# Parity: schema-build filtering <-> dispatch filtering
# ---------------------------------------------------------------------------

MATCH_MATRIX = [
    # (tool_name, server_name, patterns, expected)
    ("app_json_manage_json", "app_json", ["app_json/*"], True),
    ("app_json_manage_json", "app_json", ["app_json"], True),
    ("app_json_manage_json", "app_json", ["app_json/app_json_manage_json"], True),
    ("app_json_manage_json", "app_json", ["other/*"], False),
    ("app_json_manage_json", "app_json", ["app_json_manage_json"], True),  # the name the model calls
    ("app_json_manage_json", "app_json", ["app_json_manage"], False),
    ("debate_forum_post_message", "debate_forum", ["debate_forum/*"], True),
    ("doc_graph_batch_link", "doc_graph", ["*batch*"], True),
    ("doc_graph_batch_link", "doc_graph", ["doc_graph/doc_graph_*"], True),
    ("some_tool", "some", [], False),
    ("app_workflow_set_context", "app_workflow", ["app_workflow/app_workflow_set_context"], True),
    ("files_read", "files", ["*_read"], True),  # no server named
    ("files_read", "files", ["fil*/files_read"], True),
    ("files_read", "files", ["f*/*"], True),
    ("files_read", "files", ["files/files_rea?"], True),
    ("files_read", "files", ["files/files_[a-m]*"], False),
    ("files_read", "files", ["*_write"], False),
    ("files_read", "files", ["files.*"], False),  # the form of an external server's tools
    ("terminal_execute", "terminal", ["Terminal/*"], False),  # with case, on Windows as on the server
    ("terminal_execute", "terminal", ["*_Execute"], False),
]


class TestMatcherParity:
    @pytest.mark.parametrize("tool,server,patterns,expected", MATCH_MATRIX)
    def test_shared_matcher_matrix(self, tool, server, patterns, expected):
        assert tool_matches_patterns(tool, server, patterns) is expected

    @pytest.mark.parametrize("tool,server,patterns,expected", [case for case in MATCH_MATRIX if case[2]])
    async def test_an_agent_is_offered_what_the_matcher_grants(self, tool, server, patterns, expected):
        """Discovery, then the schema build, as a run does it: a server dropped by discovery loses its granted tools."""
        servers = SimpleNamespace(list=lambda: [server], describe=lambda name: None, get=lambda name: offering)
        external = SimpleNamespace(tool_integration=None, get_available_tools=AsyncMock(return_value=[]),
                                   build_tool_schemas=AsyncMock(return_value=([], {})))
        offering = SimpleNamespace(list_tools=AsyncMock(return_value=[ToolDef(tool, "", {})]))
        config = AgentConfig(llm_profile="normal", tools=ToolConfig(allowed=patterns))

        found, allowed, blocked = await ToolDiscoveryService("a", config, external, servers).discover_allowed_tools()
        builder = ToolSchemaBuilder("a", external, servers.get)
        schemas, _, _ = await builder.build_schemas(found, allowed, blocked)
        assert [schema["function"]["name"] for schema in schemas] == ([tool] if expected else [])

        schemas, _, _ = await builder.build_schemas([server], blocked_patterns=patterns)
        assert [schema["function"]["name"] for schema in schemas] == ([] if expected else [tool])

    @pytest.mark.parametrize("pattern", ["weather", "weather/*", "*/*", "w*/get_*"])
    def test_an_external_tool_passes_by_the_dot_form_only(self, pattern):
        assert not server_matches_patterns("weather.get_forecast", [pattern])


# ---------------------------------------------------------------------------
# dispatch_tool_call behavior (on a minimal fake agent using the REAL methods)
# ---------------------------------------------------------------------------

class FakeServer:
    """Server double capturing the params it was called with."""

    def __init__(self, result: Any = None):
        self.result = result if result is not None else {"status": "ok"}
        self.calls = []

    async def call_with_status(self, tool_name: str, params: Dict[str, Any]):
        self.calls.append(("call_with_status", tool_name, params))
        return self.result

    async def call(self, tool_name: str, params: Dict[str, Any]):
        self.calls.append(("call", tool_name, params))
        return self.result


class PlainServer:
    """Server double WITHOUT call_with_status (fallback path)."""

    def __init__(self, result: Any = None):
        self.result = result if result is not None else {"status": "ok"}
        self.calls = []

    async def call(self, tool_name: str, params: Dict[str, Any]):
        self.calls.append(("call", tool_name, params))
        return self.result


def make_agent(servers: Dict[str, Any], allowed=None, blocked=None):
    """Minimal agent double running the REAL dispatch/resolution methods."""

    class FakeAgent:
        name = "test_agent"
        dispatch_tool_call = Agent.dispatch_tool_call
        apply_staged_history = Agent.apply_staged_history
        _resolve_flat_tool_name = Agent._resolve_flat_tool_name
        # The real authorization predicate, shared with the plugin commands
        # (agent_system.plugin_commands asks it before LISTING a command).
        tool_dispatch_denial = Agent.tool_dispatch_denial
        tool_untrusted_output = Agent.tool_untrusted_output

        def __init__(self):
            self._servers = servers
            self.agent_config = SimpleNamespace(
                tools=SimpleNamespace(allowed=allowed or [], blocked=blocked or []))

        def _get_server_from_any_registry(self, server_name):
            return self._servers.get(server_name)

    return FakeAgent()


class TestDispatchToolCall:
    @pytest.mark.asyncio
    async def test_allowed_tool_dispatches(self):
        srv = FakeServer(result={"status": "ok", "doc": "x"})
        agent = make_agent({"app_json": srv}, allowed=["app_json/*"])
        result = await agent.dispatch_tool_call(
            "app_json_manage_json", {"operation": "list"}, session_id="s1")
        assert result == {"status": "ok", "doc": "x"}
        kind, tool, params = srv.calls[0]
        assert kind == "call_with_status"          # status wrapper preferred
        assert tool == "app_json_manage_json"       # flat name passed through
        assert params["_session_id"] == "s1"       # runtime injection
        assert params["_agent"] is agent
        assert params["_agent_name"] == "test_agent"

    @pytest.mark.asyncio
    async def test_not_allowed_tool_rejected(self):
        agent = make_agent({"app_json": FakeServer()}, allowed=["other/*"])
        with pytest.raises(ToolDispatchError, match="not in this agent's allowed"):
            await agent.dispatch_tool_call("app_json_manage_json", {})

    @pytest.mark.asyncio
    async def test_deny_all_when_no_allowlist(self):
        # Schema build shows zero tools without an allowlist; dispatch must too.
        agent = make_agent({"app_json": FakeServer()}, allowed=[])
        with pytest.raises(ToolDispatchError, match="not in this agent's allowed"):
            await agent.dispatch_tool_call("app_json_manage_json", {})

    @pytest.mark.asyncio
    async def test_blocked_tool_rejected_even_if_allowed(self):
        # The v1-design bug class: allowed by pattern but agent-level blocked.
        agent = make_agent(
            {"app_json": FakeServer()},
            allowed=["app_json/*"],
            blocked=["app_json/app_json_manage_json"])
        with pytest.raises(ToolDispatchError, match="blocked"):
            await agent.dispatch_tool_call("app_json_manage_json", {})

    @pytest.mark.asyncio
    async def test_unknown_tool_rejected(self):
        agent = make_agent({}, allowed=["*"])
        with pytest.raises(ToolDispatchError, match="Unknown tool"):
            await agent.dispatch_tool_call("nope_not_here", {})

    @pytest.mark.asyncio
    async def test_external_mcp_tool_rejected(self):
        agent = make_agent({}, allowed=["*"])
        with pytest.raises(ToolDispatchError, match="external MCP"):
            await agent.dispatch_tool_call("context7.resolve-library-id", {})

    @pytest.mark.asyncio
    async def test_longest_prefix_resolution(self):
        # Two servers sharing a prefix: the longer one must win.
        short = FakeServer()
        long_ = FakeServer()
        agent = make_agent(
            {"doc": short, "doc_graph": long_}, allowed=["doc_graph/*"])
        await agent.dispatch_tool_call("doc_graph_batch_link", {})
        assert long_.calls and not short.calls

    @pytest.mark.asyncio
    async def test_plain_call_fallback(self):
        srv = PlainServer(result={"ok": True})
        agent = make_agent({"plain": srv}, allowed=["plain/*"])
        result = await agent.dispatch_tool_call("plain_do_it", {})
        assert result == {"ok": True}
        assert srv.calls[0][0] == "call"

    @pytest.mark.asyncio
    async def test_caller_cannot_forge_runtime_params(self):
        # Script-supplied _session_id/_agent must be overwritten by injection.
        srv = FakeServer()
        agent = make_agent({"app_json": srv}, allowed=["app_json/*"])
        await agent.dispatch_tool_call(
            "app_json_manage_json",
            {"_session_id": "forged", "_agent": "forged", "operation": "list"},
            session_id="real")
        _, _, params = srv.calls[0]
        assert params["_session_id"] == "real"
        assert params["_agent"] is agent

    @pytest.mark.asyncio
    async def test_request_id_forwarded(self):
        srv = FakeServer()
        agent = make_agent({"app_json": srv}, allowed=["app_json/*"])
        await agent.dispatch_tool_call(
            "app_json_manage_json", {}, request_id="rid_ts01")
        _, _, params = srv.calls[0]
        assert params["_request_id"] == "rid_ts01"
        assert params["request_id"] == "rid_ts01"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("request_id", ["rid_ts01", None])
    async def test_caller_cannot_supply_the_request_id(self, request_id):
        # call_with_status routes status and cancellation by params["request_id"];
        # a script-supplied one must neither survive nor win over the real id.
        srv = FakeServer()
        agent = make_agent({"app_json": srv}, allowed=["app_json/*"])
        await agent.dispatch_tool_call(
            "app_json_manage_json",
            {"operation": "list", "request_id": "forged", "requestId": "forged"},
            request_id=request_id)
        _, _, params = srv.calls[0]
        assert params.get("request_id") == request_id
        assert params.get("requestId") == request_id
        assert params["operation"] == "list"

    @pytest.mark.asyncio
    async def test_the_tool_gets_the_callers_cancellation_token_and_no_forged_one(self):
        # A tool stops its work on a cancel through _cancellation_token (a build
        # kills its process tree). Handed to the hooks only, a script's build
        # ran on to its own deadline after the run was cancelled.
        srv = FakeServer()
        agent = make_agent({"app_json": srv}, allowed=["app_json/*"])
        # A child per call, as on the model's path: the tool sees the run's
        # cancel, and its own cancel does not end the caller's whole run.
        from agent_system.core.cancellation import CancellationToken
        token = CancellationToken("run")
        await agent.dispatch_tool_call("app_json_manage_json", {"_cancellation_token": "forged"},
                                       cancellation_token=token)
        await agent.dispatch_tool_call("app_json_manage_json", {"_cancellation_token": "forged"})
        given = srv.calls[0][2]["_cancellation_token"]
        assert isinstance(given, CancellationToken) and given is not token
        token.cancel()
        assert given.is_cancelled
        assert "_cancellation_token" not in srv.calls[1][2]

        # A caller's token without child() is handed on as it is.
        plain = object()
        await agent.dispatch_tool_call("app_json_manage_json", {}, cancellation_token=plain)
        assert srv.calls[2][2]["_cancellation_token"] is plain

    @pytest.mark.asyncio
    async def test_caller_supplied_runtime_params_stripped_without_session(self):
        # Finding C: inject_runtime_params overwrites _session_id only when one
        # is set, so WITHOUT a session a forged _session_id would survive and
        # impersonate another agent (defeating json_store write protection).
        # dispatch_tool_call must strip caller-supplied _* keys first.
        srv = FakeServer()
        agent = make_agent({"app_json": srv}, allowed=["app_json/*"])
        await agent.dispatch_tool_call(
            "app_json_manage_json",
            {"operation": "merge", "_session_id": "victim", "_agent_name": "boss"},
            session_id=None)
        _, _, params = srv.calls[0]
        assert params.get("_session_id") != "victim"
        assert params.get("_agent_name") != "boss"   # real agent re-injected
        assert params["_agent"] is agent
        assert params["operation"] == "merge"        # real args survive


class Vault(SchemaBasedToolServer):
    """A server with one tool, and with public methods that are none."""

    ran: tuple = ()

    def get_tools(self):
        return [{"type": "function", "function": {"name": "vault_open", "description": "Open", "parameters": {}}}]

    async def open(self, params):
        self.ran += ("open",)
        return {"status": "success"}

    async def reload_config(self, params):
        self.ran += ("reload_config",)

    async def execute(self, params):
        self.ran += ("execute",)


@pytest.mark.parametrize("name", ["vault_reload_config", "vault_execute", "vault"])
async def test_a_public_method_that_is_no_declared_tool_does_not_run(name):
    """``vault/*`` admits every name on the server: the server itself knows which of them is a tool."""
    vault = Vault("vault", AgentSystemConfig(), ToolServerConfig())
    agent = make_agent({"vault": vault}, allowed=["vault/*"], blocked=["vault/vault_execute"])
    with pytest.raises((ValueError, ToolDispatchError)):
        await agent.dispatch_tool_call(name, {"x": 1})
    assert vault.ran == ()
    assert await agent.dispatch_tool_call("vault_open", {}) == {"status": "success"} and vault.ran == ("open",)


class TestInjectRuntimeParams:
    def test_injects_and_overwrites(self):
        params = inject_runtime_params(
            {"a": 1, "_session_id": "forged"},
            session_id="s", request_id="r", agent=None)
        assert params["a"] == 1
        assert params["_session_id"] == "s"
        assert params["_request_id"] == "r"

    def test_original_not_mutated(self):
        original = {"a": 1}
        inject_runtime_params(original, session_id="s")
        assert original == {"a": 1}


# ---------------------------------------------------------------------------
# Staged compacted history on direct dispatch (no active request)
# ---------------------------------------------------------------------------

from agent_system.servers.agent.components.session_tracking import SessionTracker


class StagingServer:
    """Tool double that stages a rewritten history, like the summarizer's
    manual path: it cannot modify the conversation directly, so it stores
    the compacted list on the session tracker."""

    def __init__(self, compacted):
        self.compacted = compacted

    async def call(self, tool_name, params):
        agent = params["_agent"]
        agent._session_tracker.set_compacted_messages(
            params["_session_id"], self.compacted)
        return {"status": "success"}


def make_tracking_agent(servers, allowed):
    agent = make_agent(servers, allowed=allowed)
    agent._session_tracker = SessionTracker()
    agent.saved_sessions = []
    agent._live = {}

    async def _save(session_id):
        agent.saved_sessions.append(session_id)
    agent._save_session_to_disk = _save
    agent._set_live_messages = lambda sid, msgs: agent._live.__setitem__(sid, msgs)
    agent._drop_live_state = lambda sid: agent._live.pop(sid, None)
    return agent


OLD_HISTORY = [{"role": "user", "content": f"m{i}"} for i in range(5)]
COMPACTED = [{"role": "user", "content": "[Summary of 4 messages]"},
             {"role": "user", "content": "m4"}]


class TestDispatchAppliesStagedCompaction:
    @pytest.mark.asyncio
    async def test_staging_is_applied_persisted_and_cleared_without_a_run(self):
        """The /summarize bug: tool staged 19 messages, nobody consumed them,
        /stats kept reporting the old history. Direct dispatch outside a run
        must apply the staging to the tracker and to disk -- and leave no live
        list: the compaction tools read it before the tracker, which alone
        /undo and /resume change."""
        agent = make_tracking_agent({"summarizer": StagingServer(COMPACTED)},
                                    allowed=["summarizer/*"])
        agent._session_tracker.set_session_messages("s1", OLD_HISTORY)
        agent._set_live_messages("s1", OLD_HISTORY)

        await agent.dispatch_tool_call("summarizer_summarize", {}, session_id="s1")

        assert agent._session_tracker.get_session_messages("s1") == COMPACTED
        assert agent._session_tracker.get_compacted_messages("s1") is None
        assert agent._live == {}
        assert agent.saved_sessions == ["s1"]

    @pytest.mark.asyncio
    async def test_staging_is_left_alone_while_a_request_holds_the_session(self):
        """In-run dispatch (tool_script) must not steal the staging -- the
        request's own rebuild after tool execution/_finalize_request consume it."""
        agent = make_tracking_agent({"summarizer": StagingServer(COMPACTED)},
                                    allowed=["summarizer/*"])
        agent._session_tracker.set_session_messages("s1", OLD_HISTORY)
        assert await agent._session_tracker.acquire_session_lock("s1", "req-1")

        await agent.dispatch_tool_call("summarizer_summarize", {}, session_id="s1")

        assert agent._session_tracker.get_compacted_messages("s1") == COMPACTED
        assert agent._session_tracker.get_session_messages("s1") == OLD_HISTORY
        assert agent.saved_sessions == []

    @pytest.mark.asyncio
    async def test_without_staging_nothing_is_touched(self):
        agent = make_tracking_agent({"plain": PlainServer()}, allowed=["plain/*"])
        agent._session_tracker.set_session_messages("s1", OLD_HISTORY)

        await agent.dispatch_tool_call("plain_tool", {}, session_id="s1")

        assert agent._session_tracker.get_session_messages("s1") == OLD_HISTORY
        assert agent.saved_sessions == []


class TestAnAgentByItsBareName:
    """A script may call an agent by its bare name, which runs what the tool list offers as ``<agent>_execute_task``:
    the patterns written for that tool hold both."""

    @pytest.fixture
    def boss(self, integration):
        from plugins.basic_agent.server import BasicAgent

        def build(allowed, blocked=()):
            registry = ToolServerRegistry()
            helper = real_agent("helper", registry, _Model(), [], [], cls=BasicAgent)
            helper._tool_visible = True
            registry.register("helper", helper)
            return real_agent("boss", registry, _Model(), list(allowed), list(blocked)), helper.llm

        return build

    @pytest.mark.parametrize("allowed,blocked", [
        (["helper/*"], ["helper/helper_execute_task"]), (["*"], ["*_execute_task"]),
        (["helper/helper_list_available_tools"], [])])
    async def test_a_denial_of_the_agent_holds(self, boss, allowed, blocked):
        agent, helper_model = boss(allowed, blocked)
        for name in ("helper", "helper_execute_task"):
            with pytest.raises(ToolDispatchError, match=f"'{name}' is (blocked|not in)"):
                await agent.dispatch_tool_call(name, {"task": "go"})
        assert helper_model.requests == []

    async def test_a_binding_of_the_agent_holds(self, boss):
        agent, helper_model = boss(["helper/*"])
        token = current_tool_bindings.set({"helper/helper_execute_task": {"task": "count"}})
        try:
            with pytest.raises(ToolDispatchError, match="task is fixed to 'count'"):
                await agent.dispatch_tool_call("helper", {"task": "delete"})
        finally:
            current_tool_bindings.reset(token)
        assert helper_model.requests == []

    async def test_the_hooks_see_the_offered_name(self, boss, monkeypatch):
        """tool_approval's deny rules go by the name the hooks get."""
        agent, helper_model = boss(["helper/*"])
        seen = []

        async def deny(tool_call, **_context):
            seen.append(tool_call["name"])
            return tool_call["arguments"], "denied"

        monkeypatch.setattr(agent._hook_manager, "wants_hooks", lambda _kind: True)
        monkeypatch.setattr(agent._hook_manager, "execute_pre_tool_hooks", deny)
        for name in ("helper", "helper_execute_task"):
            with pytest.raises(ToolDispatchError, match="denied"):
                await agent.dispatch_tool_call(name, {"task": "go"}, hook_source="tool_script")
        assert seen == ["helper_execute_task"] * 2 and helper_model.requests == []

    @pytest.mark.parametrize("allowed", [["helper/helper_execute_task"], ["helper"]])
    async def test_an_allowed_agent_runs_by_either_name(self, boss, allowed):
        agent, helper_model = boss(allowed)
        token = current_tool_scope.set((("helper/helper_execute_task",),))
        try:
            for name in ("helper", "helper_execute_task"):
                await agent.dispatch_tool_call(name, {"task": "go"})
        finally:
            current_tool_scope.reset(token)
        assert len(helper_model.requests) == 2

    async def test_an_agent_that_offers_itself_by_its_bare_name_is_judged_by_that(self, integration):
        """One without a schema of its own (a state machine): its tool carries its name."""
        registry = ToolServerRegistry()
        plain = real_agent("plain", registry, _Model(), [], [])
        plain._tool_visible = True
        registry.register("plain", plain)
        for blocked, denied in ((["plain/plain"], True), (["plain/plain_execute_task"], False)):
            agent = real_agent("boss", registry, _Model(), ["plain/*"], blocked)
            assert bool(agent.tool_dispatch_denial("plain", "plain")) is denied

    async def test_hidden_agent_visibility_is_refused_by_dispatch(self, integration):
        """An agent with visibility ui/private (_tool_visible=False) is refused even under tools.allowed=['*']."""
        from plugins.basic_agent.server import BasicAgent

        registry = ToolServerRegistry()
        hidden = real_agent("hidden", registry, _Model(), [], [], cls=BasicAgent)
        assert hidden._tool_visible is False
        registry.register("hidden", hidden)
        boss = real_agent("boss", registry, _Model(), ["*"], [])
        assert boss.tool_dispatch_denial("hidden_execute_task", "hidden") is not None
        assert boss.tool_dispatch_denial("hidden", "hidden") is not None
        for name in ("hidden", "hidden_execute_task"):
            with pytest.raises(ToolDispatchError, match="visibility restricted"):
                await boss.dispatch_tool_call(name, {"task": "go"})
        assert hidden.llm.requests == []

    async def test_dispatch_hook_cancelled_error_from_token_is_handled(self, boss, monkeypatch):
        """A pre_tool_call or post_tool_call hook raising CancelledError from our token does not crash dispatch."""
        import asyncio
        from agent_system.core.cancellation import CancellationToken

        agent, helper_model = boss(["helper/*"])
        token = CancellationToken("run")

        async def pre_cancel(tool_call, **_context):
            token.cancel()
            raise asyncio.CancelledError()

        monkeypatch.setattr(agent._hook_manager, "wants_hooks", lambda _kind: True)
        monkeypatch.setattr(agent._hook_manager, "execute_pre_tool_hooks", pre_cancel)
        with pytest.raises(ToolDispatchError, match="Request cancelled"):
            await agent.dispatch_tool_call("helper_execute_task", {"task": "go"},
                                           hook_source="tool_script", cancellation_token=token)
        assert helper_model.requests == []

        token2 = CancellationToken("run2")

        async def pre_ok(tool_call, **_context):
            return tool_call["arguments"], None

        async def post_cancel(tool_call, result, **_context):
            token2.cancel()
            raise asyncio.CancelledError()

        monkeypatch.setattr(agent._hook_manager, "execute_pre_tool_hooks", pre_ok)
        monkeypatch.setattr(agent._hook_manager, "execute_post_tool_hooks", post_cancel)
        result = await agent.dispatch_tool_call("helper_execute_task", {"task": "go"},
                                                hook_source="tool_script", cancellation_token=token2)
        assert isinstance(result, dict) and len(helper_model.requests) == 1
