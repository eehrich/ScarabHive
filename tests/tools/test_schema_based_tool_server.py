"""Comprehensive tests for SchemaBasedToolServer.

Tests the schema-based tool server implementation that automatically
loads tool definitions from schema.yaml files.
"""

from __future__ import annotations

import pytest
from pathlib import Path
from unittest.mock import Mock, patch

from agent_system.tools.schema_based import SchemaBasedToolServer
from agent_system.config.models import AgentSystemConfig, ToolServerConfig


@pytest.fixture
def system_config():
    """Create a mock system config."""
    config = Mock(spec=AgentSystemConfig)
    config.network = Mock()
    config.network.ssl_verify = True
    return config


@pytest.fixture
def server_config():
    """Create a mock tool server config."""
    config = Mock(spec=ToolServerConfig)
    config.timeout = 30
    config.custom_setting = "test_value"
    return config


class TestSchemaBasedToolServerConstructor:
    """Test SchemaBasedToolServer constructor."""

    def test_constructor_signature(self, system_config, server_config):
        """Test that constructor has modern signature."""
        # Create a concrete implementation for testing
        class TestServer(SchemaBasedToolServer):
            def get_tools(self):
                return []
        
        server = TestServer("test", system_config, server_config)
        
        assert server.name == "test"
        assert server.system_config is system_config
        assert server.server_config is server_config

    def test_cache_initialization(self, system_config, server_config):
        """Test that caches are initialized to None."""
        class TestServer(SchemaBasedToolServer):
            def get_tools(self):
                return []
        
        server = TestServer("test", system_config, server_config)
        
        assert server._tools_cache is None
        assert server._schema_cache is None

    def test_inherits_from_mcpserver(self, system_config, server_config):
        """Test that SchemaBasedToolServer inherits from ToolServer."""
        from agent_system.tools.base import ToolServer
        
        class TestServer(SchemaBasedToolServer):
            def get_tools(self):
                return []
        
        server = TestServer("test", system_config, server_config)
        assert isinstance(server, ToolServer)
        assert isinstance(server, SchemaBasedToolServer)


class TestPluginDirectoryDiscovery:
    """Test plugin directory discovery logic."""

    def test_it_is_the_folder_of_the_module_that_defines_the_class(self, system_config, server_config, monkeypatch):
        """Not that of a base class, nor one looked for below the working directory."""
        from plugins.datetime.server import DateTimeServer
        import plugins.datetime.server as plugin_module

        class Derived(DateTimeServer):
            pass

        monkeypatch.chdir(Path(__file__).anchor)
        plugin = DateTimeServer.__new__(DateTimeServer)
        assert plugin._get_plugin_directory() == Path(plugin_module.__file__).parent
        assert Derived.__new__(Derived)._get_plugin_directory() == Path(__file__).parent


class TestTemplateVariables:
    """Test template variable handling for schema rendering."""

    def test_get_template_vars_default(self, system_config, server_config):
        """Test default template variables include plugin name."""
        class TestServer(SchemaBasedToolServer):
            def get_tools(self):
                return []
        
        server = TestServer("example", system_config, server_config)
        template_vars = server.get_template_vars()
        
        assert "name" in template_vars
        assert template_vars["name"] == "example"

    def test_get_template_vars_override(self, system_config, server_config):
        """Test overriding get_template_vars in subclass."""
        class CustomServer(SchemaBasedToolServer):
            def get_template_vars(self):
                return {
                    "name": self.name,
                    "version": "1.0.0",
                    "custom_var": "custom_value"
                }
            
            def get_tools(self):
                return []
        
        server = CustomServer("test", system_config, server_config)
        template_vars = server.get_template_vars()
        
        assert template_vars["name"] == "test"
        assert template_vars["version"] == "1.0.0"
        assert template_vars["custom_var"] == "custom_value"


class TestSchemaLoading:
    """Test schema.yaml loading and caching."""

    def test_load_schema_success(self, system_config, server_config):
        """Test successful schema loading."""
        class TestServer(SchemaBasedToolServer):
            def get_tools(self):
                return []
        
        server = TestServer("test", system_config, server_config)
        
        mock_schema = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "test_tool",
                        "description": "A test tool"
                    }
                }
            ]
        }
        
        with patch.object(server, '_get_plugin_directory') as mock_dir:
            mock_dir.return_value = Path("/fake/path")
            
            with patch('agent_system.core.schema_loader.load_schema_from_dir') as mock_loader:
                mock_loader.return_value = mock_schema
                
                schema = server._load_schema()
                
                assert schema == mock_schema
                mock_loader.assert_called_once()

    def test_load_schema_caching(self, system_config, server_config):
        """Test that schema is cached after first load."""
        class TestServer(SchemaBasedToolServer):
            def get_tools(self):
                return []
        
        server = TestServer("test", system_config, server_config)
        
        mock_schema = {"tools": []}
        
        with patch.object(server, '_get_plugin_directory') as mock_dir:
            mock_dir.return_value = Path("/fake/path")
            
            with patch('agent_system.core.schema_loader.load_schema_from_dir') as mock_loader:
                mock_loader.return_value = mock_schema
                
                # First call
                schema1 = server._load_schema()
                # Second call should use cache
                schema2 = server._load_schema()
                
                assert schema1 is schema2
                # Should only be called once due to caching
                assert mock_loader.call_count == 1

    def test_load_schema_missing(self, system_config, server_config):
        """Test error when schema.yaml is missing."""
        class TestServer(SchemaBasedToolServer):
            def get_tools(self):
                return []
        
        server = TestServer("test", system_config, server_config)
        
        with patch.object(server, '_get_plugin_directory') as mock_dir:
            mock_dir.return_value = Path("/fake/path")
            
            with patch('agent_system.core.schema_loader.load_schema_from_dir') as mock_loader:
                mock_loader.return_value = None
                
                with pytest.raises(RuntimeError, match="Missing or invalid schema.yaml"):
                    server._load_schema()

    def test_load_schema_error_handling(self, system_config, server_config):
        """Test error handling during schema loading."""
        class TestServer(SchemaBasedToolServer):
            def get_tools(self):
                return []
        
        server = TestServer("test", system_config, server_config)
        
        with patch.object(server, '_get_plugin_directory') as mock_dir:
            mock_dir.side_effect = Exception("Directory error")
            
            with pytest.raises(RuntimeError, match="Failed to load schema"):
                server._load_schema()


class TestGetTools:
    """Test get_tools() method for loading tools from schema."""

    def test_get_tools_multi_tool_format(self, system_config, server_config):
        """Test loading tools in multi-tool format."""
        class TestServer(SchemaBasedToolServer):
            pass
        
        server = TestServer("test", system_config, server_config)
        
        mock_schema = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "tool1",
                        "description": "First tool"
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "tool2",
                        "description": "Second tool"
                    }
                }
            ]
        }
        
        with patch.object(server, '_load_schema') as mock_load:
            mock_load.return_value = mock_schema
            
            tools = server.get_tools()
            
            assert len(tools) == 2
            assert tools[0]["function"]["name"] == "tool1"
            assert tools[1]["function"]["name"] == "tool2"

    def test_get_tools_caching(self, system_config, server_config):
        """Test that tools are cached after first load."""
        class TestServer(SchemaBasedToolServer):
            pass
        
        server = TestServer("test", system_config, server_config)
        
        mock_schema = {"tools": [{"type": "function", "function": {"name": "tool1"}}]}
        
        with patch.object(server, '_load_schema') as mock_load:
            mock_load.return_value = mock_schema
            
            tools1 = server.get_tools()
            tools2 = server.get_tools()
            
            assert tools1 is tools2
            assert mock_load.call_count == 1

    def test_get_tools_invalid_format(self, system_config, server_config):
        """Test error when schema has invalid format."""
        class TestServer(SchemaBasedToolServer):
            pass
        
        server = TestServer("test", system_config, server_config)
        
        mock_schema = {
            "invalid_key": "no tools"
        }
        
        with patch.object(server, '_load_schema') as mock_load:
            mock_load.return_value = mock_schema
            
            with pytest.raises(RuntimeError, match="must contain 'tools' array"):
                server.get_tools()

    @pytest.mark.parametrize("entry", [{"name": "greet"}, {"type": "function", "function": {"description": "x"}}, "greet"])
    def test_an_entry_without_a_function_name_is_an_error_at_load(self, system_config, server_config, entry):
        """It would be offered to no model, and nobody would hear of it."""
        class TestServer(SchemaBasedToolServer):
            pass

        server = TestServer("test", system_config, server_config)
        named = {"type": "function", "function": {"name": "test_a"}}
        with patch.object(server, '_load_schema', return_value={"tools": [named, entry]}):
            with pytest.raises(RuntimeError, match="tool 2 has no function.name"):
                server.get_tools()

    def test_get_tools_not_a_list(self, system_config, server_config):
        """Test error when tools is not a list."""
        class TestServer(SchemaBasedToolServer):
            pass
        
        server = TestServer("test", system_config, server_config)
        
        mock_schema = {
            "tools": "not a list"
        }
        
        with patch.object(server, '_load_schema') as mock_load:
            mock_load.return_value = mock_schema
            
            with pytest.raises(RuntimeError, match="'tools' must be a list"):
                server.get_tools()


class TestSchemaDataAccess:
    """Test get_schema_data() method."""

    def test_get_schema_data(self, system_config, server_config):
        """Test getting full schema data."""
        class TestServer(SchemaBasedToolServer):
            def get_tools(self):
                return []
        
        server = TestServer("test", system_config, server_config)
        
        mock_schema = {
            "tools": [],
            "metadata": {
                "version": "1.0.0",
                "author": "test"
            }
        }
        
        with patch.object(server, '_load_schema') as mock_load:
            mock_load.return_value = mock_schema
            
            schema_data = server.get_schema_data()
            
            assert schema_data == mock_schema
            assert "metadata" in schema_data


class TestCacheClear:
    """Test cache clearing functionality."""

    def test_clear_schema_cache(self, system_config, server_config):
        """Test clearing cached schema and tools."""
        class TestServer(SchemaBasedToolServer):
            pass
        
        server = TestServer("test", system_config, server_config)
        
        mock_schema = {"tools": [{"type": "function", "function": {"name": "tool1"}}]}
        
        with patch.object(server, '_load_schema', wraps=server._load_schema):
            # Mock the actual loading
            with patch.object(server, '_get_plugin_directory'):
                with patch('agent_system.core.schema_loader.load_schema_from_dir') as mock_loader:
                    mock_loader.return_value = mock_schema
                    
                    # Load once
                    _ = server.get_tools()
                    assert server._tools_cache is not None
                    assert server._schema_cache is not None
                    
                    # Clear cache
                    server.clear_schema_cache()
                    assert server._tools_cache is None
                    assert server._schema_cache is None


class TestIntegrationWithToolServer:
    """Test integration with ToolServer generic dispatcher."""

    def test_inherits_call_dispatcher(self, system_config, server_config):
        """Test that SchemaBasedToolServer inherits call() from ToolServer."""
        class TestServer(SchemaBasedToolServer):
            def get_tools(self):
                return [{
                    "type": "function",
                    "function": {
                        "name": "test_tool",
                        "description": "Test"
                    }
                }]
            
            async def test_tool(self, params):
                return {"result": "success"}
        
        server = TestServer("test", system_config, server_config)
        
        # Should have call method from ToolServer
        assert hasattr(server, 'call')
        assert callable(server.call)

    @pytest.mark.asyncio
    async def test_automatic_tool_routing(self, system_config, server_config):
        """Test that tools are automatically routed to methods."""
        class TestServer(SchemaBasedToolServer):
            def get_tools(self):
                return [{
                    "type": "function",
                    "function": {
                        "name": "test_greet",
                        "description": "Greet someone"
                    }
                }]
            
            async def greet(self, params):
                """Method name is 'greet' - the 'test_' prefix is stripped."""
                name = params.get("name", "World")
                return {"message": f"Hello, {name}!"}
        
        server = TestServer("test", system_config, server_config)
        
        result = await server.call("test_greet", {"name": "Alice"})
        assert result == {"message": "Hello, Alice!"}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("tool", ["test__helper", "_helper"])
    async def test_a_private_method_is_no_tool(self, system_config, server_config, tool):
        """No schema names a private method, and reached by name it would skip what the public entry
        checks before it calls the helper ("test__helper" strips to "_helper")."""
        helped = []

        class TestServer(SchemaBasedToolServer):
            def get_tools(self):
                return [{"type": "function", "function": {"name": "test_greet", "description": "Greet"}}]

            async def greet(self, params):
                return await self._helper(params)

            async def _helper(self, params):
                helped.append(params)
                return {"message": "hi"}

        server = TestServer("test", system_config, server_config)

        with pytest.raises(ValueError, match="not found"):
            await server.call(tool, {})
        assert helped == [], "the private method ran"
        assert await server.call("test_greet", {}) == {"message": "hi"}

    @pytest.mark.asyncio
    async def test_only_a_declared_tool_runs_by_its_name_or_without_the_prefix(self, system_config, server_config):
        ran = []

        class TestServer(SchemaBasedToolServer):
            def get_tools(self):
                return [{"type": "function", "function": {"name": "test_greet", "description": "Greet"}}]

            async def greet(self, params):
                ran.append("greet")

            async def execute(self, params):
                ran.append("execute")

            async def reload_config(self, params):
                ran.append("reload_config")

        server = TestServer("test", system_config, server_config)
        for tool in ("test", "test_execute", "execute", "test_reload_config", "reload_config"):
            with pytest.raises(ValueError, match="not found in test.*test_greet"):
                await server.call(tool, {})
        assert ran == []
        await server.call("test_greet", {})
        await server.call("greet", {})
        assert ran == ["greet", "greet"]

    @pytest.mark.asyncio
    async def test_a_server_that_declares_no_tool_answers_for_itself(self, system_config, server_config):
        """A search without its key lists nothing, and says so when a script calls it."""
        class TestServer(SchemaBasedToolServer):
            def get_tools(self):
                return []

            async def search(self, params):
                return {"status": "error", "error": "no key"}

        server = TestServer("test", system_config, server_config)
        assert await server.call("test_search", {}) == {"status": "error", "error": "no key"}

    @pytest.mark.asyncio
    async def test_a_server_whose_schema_does_not_load_runs_nothing(self, system_config, server_config):
        ran = []

        class TestServer(SchemaBasedToolServer):
            def get_tools(self):
                raise RuntimeError("schema.yaml: broken")

            async def greet(self, params):
                ran.append(params)

        server = TestServer("test", system_config, server_config)
        with pytest.raises(RuntimeError, match="broken"):
            await server.call("test_greet", {})
        assert ran == []

    @pytest.mark.asyncio
    async def test_list_tools_integration(self, system_config, server_config):
        """Test list_tools() integration with get_tools()."""
        class TestServer(SchemaBasedToolServer):
            pass
        
        server = TestServer("test", system_config, server_config)
        
        mock_schema = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "tool1",
                        "description": "First tool",
                        "parameters": {"type": "object"}
                    }
                }
            ]
        }
        
        with patch.object(server, '_load_schema') as mock_load:
            mock_load.return_value = mock_schema
            
            tools = await server.list_tools()
            
            assert len(tools) == 1
            assert tools[0].name == "tool1"
            assert tools[0].description == "First tool"


class TestRealWorldScenarios:
    """Test real-world usage scenarios."""

    @pytest.mark.asyncio
    async def test_calculator_plugin_pattern(self, system_config, server_config):
        """Test a calculator plugin following the modern pattern."""
        class CalculatorServer(SchemaBasedToolServer):
            def get_tools(self):
                return [{
                    "type": "function",
                    "function": {
                        "name": f"{self.name}_calculate",
                        "description": "Perform calculation",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "operation": {"type": "string"},
                                "a": {"type": "number"},
                                "b": {"type": "number"}
                            }
                        }
                    }
                }]
            
            async def calculate(self, params):
                """Method name is 'calculate' - the 'calculator_' prefix is stripped."""
                op = params["operation"]
                a, b = params["a"], params["b"]
                
                if op == "add":
                    return {"result": a + b}
                elif op == "multiply":
                    return {"result": a * b}
        
        server = CalculatorServer("calculator", system_config, server_config)
        
        # Test addition
        result = await server.call("calculator_calculate", {
            "operation": "add",
            "a": 5,
            "b": 3
        })
        assert result["result"] == 8

    def test_no_manual_call_override(self, system_config, server_config):
        """Test that plugins don't need to override call()."""
        class SimpleServer(SchemaBasedToolServer):
            def get_tools(self):
                return []
        
        _ = SimpleServer("simple", system_config, server_config)
        
        # Should not have call() in its own __dict__ (inherits from SchemaBasedToolMixin)
        assert 'call' not in SimpleServer.__dict__


class _AsyncCallableGreet:
    """A tool that is an object with an async __call__: no coroutine-function
    check recognises it, so the dispatcher must await what the call returns."""

    async def __call__(self, params):
        return {"message": f"Hello, {params['name']}!"}


async def test_a_schema_tool_whose_call_is_async_is_awaited(system_config, server_config):
    class TestServer(SchemaBasedToolServer):
        greet = _AsyncCallableGreet()

        def get_tools(self):
            return [{"type": "function", "function": {"name": "test_greet", "description": "Greet"}}]

    server = TestServer("test", system_config, server_config)
    assert await server.call("test_greet", {"name": "Ada"}) == {"message": "Hello, Ada!"}


def test_a_status_query_is_known_to_the_server_and_its_key_never_reaches_the_entry(system_config, server_config):
    """`status_query: true` beside `type: function` goes to the loop detection, not to the provider: the entry is
    sent as it is, and an unknown key there can be refused. The loaded schema stays as it was read."""
    schema = {"tools": [
        {"type": "function", "status_query": True,
         "function": {"name": "test_get_run", "description": "x", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "test_run", "description": "y", "parameters": {"type": "object"}}},
        {"type": "function", "status_query": {"ignore": ["running_s"]},
         "function": {"name": "test_job", "description": "z", "parameters": {"type": "object"}}},
    ]}

    class TestServer(SchemaBasedToolServer):
        def _load_schema(self):
            return schema

    server = TestServer("test", system_config, server_config)

    assert server.status_query_tools == {"test_get_run": frozenset(), "test_job": frozenset({"running_s"})}
    assert all("status_query" not in tool for tool in server.get_tools())
    assert schema["tools"][0]["status_query"] is True, "the loaded schema was changed"


def test_untrusted_output_is_known_to_the_server_and_its_key_never_reaches_the_entry(system_config, server_config):
    """`untrusted_output: true` beside `type: function` goes to the data notice, not to the provider."""
    schema = {"tools": [
        {"type": "function", "untrusted_output": True,
         "function": {"name": "test_fetch", "description": "x", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "test_write", "description": "y", "parameters": {"type": "object"}}},
    ]}

    class TestServer(SchemaBasedToolServer):
        def _load_schema(self):
            return schema

    server = TestServer("test", system_config, server_config)

    assert server.untrusted_output_tools == frozenset({"test_fetch"})
    assert all("untrusted_output" not in tool for tool in server.get_tools())
    assert schema["tools"][0]["untrusted_output"] is True, "the loaded schema was changed"
