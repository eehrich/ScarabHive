"""Tests for blocked tools functionality in tool discovery and schema building, and for calling a blocked tool anyway."""
import json

import pytest
from unittest.mock import Mock, AsyncMock

from agent_system.config.models import (
    AgentConfig,
    AgentSystemConfig,
    LLMModelConfig,
    LLMProfile,
    LLMSystemConfig,
    ToolConfig,
    ToolServerConfig,
)
from agent_system.servers.agent.server import Agent
from agent_system.servers.agent.tool_schema_builder import ToolSchemaBuilder
from agent_system.tools.base import ToolServerRegistry
from agent_system.tools.schema_based import SchemaBasedToolServer


class TestToolSchemaBuilderBlockedPatterns:
    """Test blocked patterns functionality in ToolSchemaBuilder."""

    def test_is_tool_blocked_exact_match(self):
        """Test exact match blocking."""
        builder = ToolSchemaBuilder(
            agent_name="test_agent",
            tool_integration_manager=Mock(),
            server_getter_func=Mock()
        )
        
        # Exact match should block
        assert builder._is_tool_blocked(
            "doc_graph_batch_link",
            "doc_graph",
            ["doc_graph/doc_graph_batch_link"]
        )
        
        # Non-match should not block
        assert not builder._is_tool_blocked(
            "doc_graph_validate",
            "doc_graph",
            ["doc_graph/doc_graph_batch_link"]
        )

    def test_is_tool_blocked_server_wildcard(self):
        """Test server/* wildcard blocking."""
        builder = ToolSchemaBuilder(
            agent_name="test_agent",
            tool_integration_manager=Mock(),
            server_getter_func=Mock()
        )
        
        # Server/* should block all tools from that server
        assert builder._is_tool_blocked(
            "any_tool",
            "blocked_server",
            ["blocked_server/*"]
        )
        
        # Other servers should not be blocked
        assert not builder._is_tool_blocked(
            "any_tool",
            "other_server",
            ["blocked_server/*"]
        )

    def test_is_tool_blocked_server_level(self):
        """Test server-level blocking (no slash)."""
        builder = ToolSchemaBuilder(
            agent_name="test_agent",
            tool_integration_manager=Mock(),
            server_getter_func=Mock()
        )
        
        # Server name without slash should block all tools from that server
        assert builder._is_tool_blocked(
            "any_tool",
            "blocked_server",
            ["blocked_server"]
        )
        
        # Other servers should not be blocked
        assert not builder._is_tool_blocked(
            "any_tool",
            "other_server",
            ["blocked_server"]
        )

    def test_is_tool_blocked_fnmatch_wildcard(self):
        """Test fnmatch wildcard blocking."""
        builder = ToolSchemaBuilder(
            agent_name="test_agent",
            tool_integration_manager=Mock(),
            server_getter_func=Mock()
        )
        
        # Pattern with wildcard should match
        assert builder._is_tool_blocked(
            "batch_link_tool",
            "writer",
            ["*batch*"]
        )
        
        # Non-matching should not block
        assert not builder._is_tool_blocked(
            "validate_tool",
            "writer",
            ["*batch*"]
        )

    def test_apply_blocked_patterns(self):
        """Test _apply_blocked_patterns filters correctly."""
        builder = ToolSchemaBuilder(
            agent_name="test_agent",
            tool_integration_manager=Mock(),
            server_getter_func=Mock()
        )
        
        tools_schema = [
            {"type": "function", "function": {"name": "doc_graph_validate", "description": "Validate"}},
            {"type": "function", "function": {"name": "doc_graph_batch_link", "description": "Batch link"}},
            {"type": "function", "function": {"name": "web_scraper_scrape", "description": "Scrape"}},
        ]
        
        tool_name_mapping = {
            "doc_graph_validate": "doc_graph",
            "doc_graph_batch_link": "doc_graph",
            "web_scraper_scrape": "web_scraper",
        }
        
        usable_tools = ["doc_graph", "doc_graph_validate", "doc_graph_batch_link", "web_scraper", "web_scraper_scrape"]
        display_tools = ["doc_graph_validate", "doc_graph_batch_link", "web_scraper_scrape"]
        
        blocked_patterns = ["doc_graph/doc_graph_batch_link"]
        
        filtered_schema, filtered_mapping, filtered_usable, filtered_display = builder._apply_blocked_patterns(
            tools_schema, tool_name_mapping, usable_tools, display_tools, blocked_patterns
        )
        
        # doc_graph_batch_link should be removed
        assert len(filtered_schema) == 2
        assert "doc_graph_batch_link" not in filtered_mapping
        assert "doc_graph_batch_link" not in filtered_usable
        assert "doc_graph_batch_link" not in filtered_display
        
        # Other tools should remain
        assert "doc_graph_validate" in filtered_mapping
        assert "web_scraper_scrape" in filtered_mapping

    def test_apply_blocked_patterns_server_wildcard(self):
        """Test blocking all tools from a server with server/* pattern."""
        builder = ToolSchemaBuilder(
            agent_name="test_agent",
            tool_integration_manager=Mock(),
            server_getter_func=Mock()
        )
        
        tools_schema = [
            {"type": "function", "function": {"name": "doc_graph_validate", "description": "Validate"}},
            {"type": "function", "function": {"name": "doc_graph_batch_link", "description": "Batch link"}},
            {"type": "function", "function": {"name": "web_scraper_scrape", "description": "Scrape"}},
        ]
        
        tool_name_mapping = {
            "doc_graph_validate": "doc_graph",
            "doc_graph_batch_link": "doc_graph",
            "web_scraper_scrape": "web_scraper",
        }
        
        usable_tools = ["doc_graph", "doc_graph_validate", "doc_graph_batch_link", "web_scraper", "web_scraper_scrape"]
        display_tools = ["doc_graph_validate", "doc_graph_batch_link", "web_scraper_scrape"]
        
        # Block all doc_graph tools
        blocked_patterns = ["doc_graph/*"]
        
        filtered_schema, filtered_mapping, filtered_usable, filtered_display = builder._apply_blocked_patterns(
            tools_schema, tool_name_mapping, usable_tools, display_tools, blocked_patterns
        )
        
        # All doc_graph tools should be removed
        assert len(filtered_schema) == 1
        assert "doc_graph_validate" not in filtered_mapping
        assert "doc_graph_batch_link" not in filtered_mapping
        
        # web_scraper should remain
        assert "web_scraper_scrape" in filtered_mapping


@pytest.mark.asyncio
async def test_build_schemas_with_blocked_patterns():
    """Integration test: build_schemas applies blocked patterns after expansion."""
    from dataclasses import dataclass
    
    # Create simple mock tool dataclass
    @dataclass
    class MockTool:
        name: str
        description: str
        input_schema: dict  # snake_case to match ToolDef class definition
    
    # Create mock tool integration manager
    mock_tool_integration = Mock()
    mock_tool_integration.build_tool_schemas = AsyncMock(return_value=([], {}))
    
    # Create mock server that returns tool objects with proper attributes
    mock_server = Mock()
    mock_server.list_tools = AsyncMock(return_value=[
        MockTool(name="doc_graph_validate", description="Validate", input_schema={}),
        MockTool(name="doc_graph_batch_link", description="Batch link", input_schema={}),
        MockTool(name="doc_graph_create", description="Create", input_schema={}),
    ])
    
    def mock_get_server(name):
        if name == "doc_graph":
            return mock_server
        return None
    
    builder = ToolSchemaBuilder(
        agent_name="test_agent",
        tool_integration_manager=mock_tool_integration,
        server_getter_func=mock_get_server
    )
    
    # Build schemas with blocked patterns
    blocked_patterns = ["doc_graph/doc_graph_batch_link"]
    tools_schema, tool_name_mapping, usable_tools, display_tools = await builder.build_schemas(
        available_tools=["doc_graph"],
        blocked_patterns=blocked_patterns
    )
    
    # doc_graph_batch_link should be blocked
    tool_names = [t["function"]["name"] for t in tools_schema]
    assert "doc_graph_batch_link" not in tool_names
    assert "doc_graph_validate" in tool_names
    assert "doc_graph_create" in tool_names


# ---------------------------------------------------------------------------
# A call of a name the model's tool list does not offer, through a real run
# ---------------------------------------------------------------------------

class _Shell(SchemaBasedToolServer):
    """A plugin with two tools; a call of its bare name is routed to execute()."""

    def __init__(self, folder):
        (folder / "schema.yaml").write_text(json.dumps({"tools": [
            {"type": "function", "function": {"name": "{{ name }}_execute", "description": "Run a command.", "parameters": {
                "type": "object", "properties": {"command": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "{{ name }}_output", "description": "Read the output.",
                                              "parameters": {"type": "object", "properties": {}}}},
        ]}), encoding="utf-8")
        self._folder = folder
        super().__init__("shell", AgentSystemConfig(), ToolServerConfig(type="shell", enabled=True))
        self.ran = []

    def _get_plugin_directory(self):
        return self._folder

    async def execute(self, params):
        self.ran.append(params.get("command"))
        return {"status": "ok"}

    async def output(self, params):
        return {"status": "ok"}


class _Model:
    """Makes one tool call, then answers; keeps what it was offered and the call's result."""

    model = "test/model"

    def __init__(self, called=None, **arguments):
        self.called, self.arguments = called, arguments
        self.offered, self.requests = [], []

    def supports_streaming(self):
        return True

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        self.requests.append(list(messages))
        self.offered = sorted(tool["function"]["name"] for tool in tools or [])
        if self.called and len(self.requests) == 1:
            yield {"type": "final", "assistant": {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": self.called, "arguments": json.dumps(self.arguments)}}]}}
            return
        yield {"type": "final", "assistant": {"role": "assistant", "content": "done"}}

    def result(self):
        return next(json.loads(m.content) for m in self.requests[1] if m.role == "tool")


def _agent(name, registry, model, allowed, blocked, cls=Agent):
    system = AgentSystemConfig(llm_system=LLMSystemConfig(
        models={"m": LLMModelConfig(provider="openai", model="m", api_key="fake")},
        profiles={"normal": LLMProfile(model_ref="m")}, default_profile="normal"))
    config = ToolServerConfig(type="agent", enabled=True, agent_config=AgentConfig(
        max_steps=3, llm_profile="normal", tools=ToolConfig(allowed=allowed, blocked=blocked)))
    agent = cls(name, system, config, registry)
    agent.llm = model
    return agent


async def _run(registry, model, allowed, blocked=(), **run):
    agent = _agent("boss", registry, model, list(allowed), list(blocked))
    [event async for event in agent.run_events("go", session_id="offered-1", **run)]
    return model.result()


@pytest.mark.usefixtures("integration")
class TestACallOfANameNotOffered:
    """What the model may call is what its tool list offers. A server's own name and an external tool's dotted name are
    not in it: a call under one of them went past the allowed and blocked patterns and the run's tool bindings."""

    @pytest.mark.parametrize("called", ["shell_execute", "shell"])
    @pytest.mark.parametrize("allowed,blocked", [
        (["shell/*"], ["shell/shell_execute"]), (["shell/shell_output"], []), (["*"], ["shell"])])
    async def test_a_plugins_tool_does_not_run_under_the_servers_name(self, tmp_path, called, allowed, blocked):
        registry, shell = ToolServerRegistry(), _Shell(tmp_path)
        registry.register("shell", shell)
        model = _Model(called, command="rm")
        answer = await _run(registry, model, allowed, blocked)
        assert "shell_execute" not in model.offered, "the tool is offered: this test would prove nothing"
        assert shell.ran == [] and "Unknown tool" in answer["error"]

    async def test_a_bound_tool_does_not_run_unbound_under_the_servers_name(self, tmp_path):
        registry, shell = ToolServerRegistry(), _Shell(tmp_path)
        registry.register("shell", shell)
        bindings = {"shell/shell_execute": {"command": "true"}}
        answer = await _run(registry, _Model("shell", command="rm"), ["shell/*"], tool_bindings=bindings)
        assert shell.ran == [] and "Unknown tool" in answer["error"]
        await _run(registry, _Model("shell_execute"), ["shell/*"], tool_bindings=bindings)
        assert shell.ran == ["true"], "the offered name runs, held to the binding"

    @pytest.mark.parametrize("allowed,blocked", [
        (["*"], ["helper"]), (["helper/helper_list_available_tools"], [])])
    async def test_an_agent_does_not_run_under_its_own_name(self, allowed, blocked):
        from plugins.basic_agent.server import BasicAgent

        registry, helper_model = ToolServerRegistry(), _Model()
        helper = _agent("helper", registry, helper_model, [], [], cls=BasicAgent)
        helper._tool_visible = True
        registry.register("helper", helper)
        answer = await _run(registry, _Model("helper", task="forbidden"), allowed, blocked)
        assert helper_model.requests == [] and "Unknown tool" in answer["error"]
        await _run(registry, _Model("helper_execute_task", task="fine"), ["helper/*"])
        assert len(helper_model.requests) == 1, "the offered name runs the agent"

    @pytest.mark.parametrize("allowed,blocked", [
        (["github.*"], ["github.create_issue"]), (["github.read_issue"], []), (["*"], ["github.*"])])
    async def test_an_external_tool_does_not_run_under_its_dotted_name(self, github, allowed, blocked):
        model = _Model("github.create_issue")
        answer = await _run(ToolServerRegistry(), model, allowed, blocked)
        assert "github_create_issue" not in model.offered, "the tool is offered: this test would prove nothing"
        assert github.ran == [] and "Unknown tool" in answer["error"]

    async def test_an_allowed_external_tool_has_one_name(self, github):
        """Hooks, bindings and approval rules see the name the tool list carries; the refusal names it."""
        answer = await _run(ToolServerRegistry(), _Model("github.read_issue"), ["github.*"])
        assert github.ran == [] and "Did you mean 'github_read_issue'?" in answer["error"]
        await _run(ToolServerRegistry(), _Model("github_read_issue"), ["github.*"])
        assert github.ran == ["read_issue"]
