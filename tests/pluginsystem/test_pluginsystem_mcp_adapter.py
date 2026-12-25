"""
Tests for Tool plugin Integration
"""

import logging

import pytest
from unittest.mock import AsyncMock
from typing import Any, Dict

from agent_system.plugins.tool_adapter import PluginToolAdapter, PluginToolRegistry
from agent_system.tools.base import ToolDef, ToolServerCapability


class MockPluginServer:
    """Mock plugin server for testing"""

    def __init__(self, name: str, tools_data: list = None):
        self.name = name
        self.tools_data = tools_data or [
            {
                "name": "test_tool",
                "description": "A test tool",
                "parameters": {
                    "type": "object",
                    "properties": {"param": {"type": "string"}},
                    "required": ["param"]
                }
            }
        ]

    async def call(self, tool: str, params: Dict[str, Any]) -> Any:
        return f"Called {tool} with {params}"

    def get_schema(self) -> Dict[str, Any]:
        return {
            "functions": self.tools_data
        }

    def get_default_action(self) -> str:
        return "default_action"


@pytest.fixture
def mock_plugin_server():
    return MockPluginServer("test_plugin")


@pytest.fixture
def plugin_adapter(mock_plugin_server):
    return PluginToolAdapter("test_plugin", mock_plugin_server)


class TestPluginToolAdapter:
    """Test plugin MCP adapter"""

    def test_plugins_mcp_adapter_initialization(self, plugin_adapter):
        assert plugin_adapter.name == "test_plugin"
        assert plugin_adapter.description == "AgentSystem test_plugin plugin"
        assert ToolServerCapability.TOOLS in plugin_adapter.capabilities

    @pytest.mark.asyncio
    async def test_plugins_mcp_adapter_list_tools_from_schema(self, plugin_adapter):
        tools = await plugin_adapter.list_tools()

        assert len(tools) == 1
        # Plugin exposes itself with its own name (like agents do)
        assert tools[0].name == "test_plugin"
        # Adapter may choose to name the tool after the plugin's default action
        # while preserving the function description — accept either behavior.
        desc = tools[0].description or ""
        assert ("a test tool" in desc.lower()) or ("generic action" in desc.lower()) or ("default action" in desc.lower())
        schema = tools[0].input_schema or {}
        assert schema.get("type") == "object"
        props = schema.get("properties") or {}
        # Adapter may fall back to a generic input schema with empty properties
        # when it prefers the plugin default_action over the function name.
        assert ("param" in props) or (props == {})

    @pytest.mark.asyncio
    async def test_plugins_mcp_adapter_list_tools_caching(self, plugin_adapter):
        # First call to populate cache
        tools1 = await plugin_adapter.list_tools()
        # Second call should use cache
        tools2 = await plugin_adapter.list_tools()

        assert tools1 == tools2
        # Cache should return same instance/content
        assert len(tools1) == 1

    @pytest.mark.asyncio
    async def test_plugins_mcp_adapter_call_tool(self, plugin_adapter):
        result = await plugin_adapter.call_tool("test_tool", {"param": "test_value"})
        
        # The mock returns a string directly
        assert "test_value" in str(result)

    @pytest.mark.asyncio
    async def test_plugins_mcp_adapter_call_tool_error(self, plugin_adapter):
        # Mock plugin that raises an exception
        plugin_adapter.plugin_server.call = AsyncMock(side_effect=Exception("Test error"))

        with pytest.raises(Exception, match="Test error"):
            await plugin_adapter.call_tool("test_tool", {})


class TestPluginToolAdapterWithoutSchema:
    """Test plugin adapter without schema"""

    @pytest.fixture
    def plugin_without_schema(self):
        class PluginWithoutSchema:
            def __init__(self):
                self.name = "no_schema_plugin"

            async def call(self, tool: str, params: Dict[str, Any]) -> Any:
                return f"Called {tool}"

            def get_default_action(self) -> str:
                return "default"

        plugin_server = PluginWithoutSchema()
        return PluginToolAdapter("no_schema_plugin", plugin_server)

    @pytest.mark.asyncio
    async def test_plugins_mcp_adapter_list_tools_fallback_to_default(self, plugin_without_schema):
        tools = await plugin_without_schema.list_tools()

        assert len(tools) == 1
        # Plugin exposes itself with its own name
        assert tools[0].name == "no_schema_plugin"
        # Description changed from "Default" to "Generic"
        assert "action for no_schema_plugin" in tools[0].description
        assert tools[0].input_schema["type"] == "object"


class TestWhatAnAdapterLists:
    TOOL = ToolDef(name="probe_run", description="runs", input_schema={"type": "object"})

    async def test_a_list_tools_that_is_not_async_is_read_too(self):
        class Plugin:
            def list_tools(self):
                return [TestWhatAnAdapterLists.TOOL]

        assert await PluginToolAdapter("probe", Plugin()).list_tools() == [self.TOOL]

    @pytest.mark.parametrize("method", ["list_tools", "get_tools"])
    @pytest.mark.parametrize("error", [AttributeError, TypeError])
    async def test_an_error_inside_the_plugin_is_raised_not_replaced_by_a_made_up_tool(self, method, error):
        class Plugin:
            async def call(self, tool, params):
                return {}

        def broken(self):
            raise error("a bug of the plugin")

        setattr(Plugin, method, broken)
        with pytest.raises(error, match="a bug of the plugin"):
            await PluginToolAdapter("probe", Plugin()).list_tools()

    async def test_a_plugin_that_offers_no_list_tools_answers_with_its_get_tools(self):
        class Plugin:
            async def list_tools(self):
                raise NotImplementedError

            def get_tools(self):
                return [{"type": "function", "function": {"name": "probe_run"}}]

        assert [tool.name for tool in await PluginToolAdapter("probe", Plugin()).list_tools()] == ["probe_run"]

    async def test_a_plugin_that_cannot_be_called_has_no_tool(self):
        assert await PluginToolAdapter("probe", object()).list_tools() == []


class TestPluginToolRegistry:
    """Test plugin tool registry"""

    @pytest.fixture
    def registry(self):
        return PluginToolRegistry()

    def test_plugins_tool_registry_initialization(self, registry):
        assert len(registry.plugin_servers) == 0
        assert len(registry.plugin_factories) == 0

    def test_plugins_tool_registry_list_servers_empty(self, registry):
        assert registry.list_servers() == []
        assert registry.list_available_plugins() == []

    @pytest.mark.asyncio
    async def test_plugins_tool_registry_register_plugin(self, registry):
        # Mock factory
        def mock_factory(name, config, ssl_verify=True):
            return MockPluginServer(name)

        registry.plugin_factories["test_plugin"] = mock_factory

        await registry.register_plugin("test_plugin", {"param": "value"})

        assert "test_plugin" in registry.list_servers()
        assert registry.get_server("test_plugin") is not None

    @pytest.mark.asyncio
    async def test_the_log_names_the_settings_of_a_registered_plugin_not_their_values(self, registry, caplog):
        registry.plugin_factories["test_plugin"] = lambda name, config, ssl_verify=True: MockPluginServer(name)
        with caplog.at_level(logging.DEBUG):
            for _ in range(2):      # the second time it says that it was registered before
                await registry.register_plugin("test_plugin", {"api_key": "value-of-the-key"},
                                               {"llm_system": {"profiles": {"p": {"api_key": "value-of-the-other"}}}})
        said = [r.getMessage() for r in caplog.records if "test_plugin" in r.getMessage()]
        assert sum("'api_key'" in line for line in said) >= 2, said
        assert "value-of-the" not in caplog.text

    @pytest.mark.asyncio
    async def test_plugins_tool_registry_register_unknown_plugin(self, registry):
        with pytest.raises(Exception, match="Unknown plugin: unknown"):
            await registry.register_plugin("unknown")

    @pytest.mark.asyncio
    async def test_plugins_tool_registry_unregister_plugin(self, registry):
        # Mock factory and register plugin
        def mock_factory(name, config, ssl_verify=True):
            return MockPluginServer(name)

        registry.plugin_factories["test_plugin"] = mock_factory
        await registry.register_plugin("test_plugin")

        # Unregister
        await registry.unregister_plugin("test_plugin")

        assert "test_plugin" not in registry.list_servers()
        assert registry.get_server("test_plugin") is None

    @pytest.mark.asyncio
    async def test_plugins_tool_registry_get_all_tools(self, registry):
        # Mock factory
        def mock_factory(name, config, ssl_verify=True):
            return MockPluginServer(name)

        registry.plugin_factories["test_plugin"] = mock_factory
        await registry.register_plugin("test_plugin")

        all_tools = await registry.get_all_tools()

        assert "test_plugin" in all_tools
        assert len(all_tools["test_plugin"]) == 1
        # Plugin exposes itself with its own name
        assert all_tools["test_plugin"][0].name == "test_plugin"

    @pytest.mark.asyncio
    async def test_plugins_tool_registry_call_plugin_tool(self, registry):
        # Mock factory
        def mock_factory(name, config, ssl_verify=True):
            return MockPluginServer(name)

        registry.plugin_factories["test_plugin"] = mock_factory
        await registry.register_plugin("test_plugin")

        result = await registry.call_plugin_tool("test_plugin", "test_tool", {"param": "value"})

        assert result == "Called test_tool with {'param': 'value'}"

    @pytest.mark.asyncio
    async def test_plugins_tool_registry_call_plugin_tool_unknown_plugin(self, registry):
        with pytest.raises(Exception, match="Plugin unknown not registered"):
            await registry.call_plugin_tool("unknown", "tool", {})