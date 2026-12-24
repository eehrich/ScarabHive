"""
Tests for ToolServerService

Comprehensive test suite for tool server management service.
"""
import asyncio
import contextlib
import socket

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agent_system.services.tool_server_service import ToolServerService
from agent_system.config.models import AgentSystemConfig, PluginsConfig, RemoteMCPConfig


@pytest.fixture
def mock_config():
    """Fixture providing a mock AgentSystemConfig with tool servers."""
    return AgentSystemConfig(
        plugins=PluginsConfig(
            servers={},
            plugin_dirs=[]
        )
    )


@pytest.fixture
def mock_tool_integration():
    """Fixture providing a mock ToolServerIntegration."""
    mcp = MagicMock()
    mcp.initialized = True
    mcp.configured_external_servers = {
        "test_server": RemoteMCPConfig(
            enabled=True,
            transport="http",
            url="http://localhost:8000",
            description="Test Tool Server"
        ),
        "disabled_server": RemoteMCPConfig(
            enabled=False,
            transport="http",
            url="http://localhost:8001",
            description="Disabled Server"
        )
    }
    # The external half is a plugin now: the integration looks the provider up
    # through the capability registry and reads its pool. A MagicMock would
    # answer every attribute, so the double has to be shaped like the real one.
    mcp.external_provider = MagicMock()
    mcp.external_provider.pool = MagicMock()
    mcp.external_provider.pool.get = MagicMock(return_value=None)
    mcp.list_external_clients = MagicMock(return_value=[])
    mcp.retry_connect_server = AsyncMock(return_value=True)
    mcp.remove_external_server = AsyncMock()
    return mcp


@pytest.fixture
def tool_server_service(mock_tool_integration, mock_config):
    """Fixture providing a ToolServerService instance."""
    return ToolServerService(mock_tool_integration, mock_config)


class TestToolServerServiceInit:
    """Test ToolServerService initialization."""

    def test_init(self, mock_tool_integration, mock_config):
        """Test ToolServerService initialization."""
        service = ToolServerService(mock_tool_integration, mock_config)
        
        assert service._mcp == mock_tool_integration
        assert service._config == mock_config


class TestListServers:
    """Test server listing functionality."""

    @pytest.mark.asyncio
    async def test_list_all_servers(self, tool_server_service):
        """Test listing all servers."""
        # Mock _get_client_safe to return None (not connected)
        with patch.object(tool_server_service, '_get_client_safe', new=AsyncMock(return_value=None)):
            servers = await tool_server_service.list_servers()
        
        assert len(servers) == 2
        assert any(s["name"] == "test_server" for s in servers)
        assert any(s["name"] == "disabled_server" for s in servers)

    @pytest.mark.asyncio
    async def test_list_enabled_servers_only(self, tool_server_service):
        """Test listing only enabled servers."""
        with patch.object(tool_server_service, '_get_client_safe', new=AsyncMock(return_value=None)):
            servers = await tool_server_service.list_servers(enabled_only=True)
        
        assert len(servers) == 1
        assert servers[0]["name"] == "test_server"
        assert servers[0]["enabled"] is True

    @pytest.mark.asyncio
    async def test_list_servers_with_tools(self, tool_server_service):
        """Test listing servers with tool information."""
        # Mock client with tools
        mock_client = AsyncMock()
        mock_tool = MagicMock()
        mock_tool.name = "test_tool"
        mock_client.list_tools = AsyncMock(return_value=[mock_tool])
        
        with patch.object(tool_server_service, '_get_client_safe', new=AsyncMock(return_value=mock_client)):
            servers = await tool_server_service.list_servers(include_tools=True)
        
        # Find test_server in results
        test_server = next((s for s in servers if s["name"] == "test_server"), None)
        assert test_server is not None
        assert "tools" in test_server
        assert test_server["tool_count"] == 1
        assert "test_tool" in test_server["tools"]

    @pytest.mark.asyncio
    async def test_list_servers_connection_status(self, tool_server_service):
        """Test that connection status is correctly reflected."""
        # Mock one connected, one not
        async def mock_get_client(name):
            if name == "test_server":
                return AsyncMock()  # Connected
            return None  # Not connected
        
        with patch.object(tool_server_service, '_get_client_safe', new=mock_get_client):
            servers = await tool_server_service.list_servers()
        
        test_server = next((s for s in servers if s["name"] == "test_server"), None)
        disabled_server = next((s for s in servers if s["name"] == "disabled_server"), None)
        
        assert test_server["connected"] is True
        assert disabled_server["connected"] is False


class TestGetServerStatus:
    """Test server status functionality."""

    @pytest.mark.asyncio
    async def test_get_status_existing_server(self, tool_server_service):
        """Test getting status for an existing server."""
        with patch.object(tool_server_service, '_get_client_safe', new=AsyncMock(return_value=None)):
            status = await tool_server_service.get_server_status("test_server")
        
        assert status is not None
        assert status["name"] == "test_server"
        assert status["enabled"] is True
        assert "url" in status

    @pytest.mark.asyncio
    async def test_get_status_nonexistent_server(self, tool_server_service):
        """Test getting status for non-existent server."""
        status = await tool_server_service.get_server_status("nonexistent")
        
        assert status is None

    @pytest.mark.asyncio
    async def test_get_status_with_tools(self, tool_server_service):
        """Test getting status with tool information."""
        mock_client = AsyncMock()
        mock_tool = MagicMock()
        mock_tool.name = "test_tool"
        mock_client.list_tools = AsyncMock(return_value=[mock_tool])
        
        with patch.object(tool_server_service, '_get_client_safe', new=AsyncMock(return_value=mock_client)):
            status = await tool_server_service.get_server_status("test_server", include_tools=True)
        
        assert status["connected"] is True
        assert "tools" in status
        assert status["tool_count"] == 1

    @pytest.mark.asyncio
    async def test_get_status_connection_error(self, tool_server_service):
        """Test getting status when connection fails."""
        async def mock_get_client_error(name):
            raise ConnectionError("Connection failed")
        
        with patch.object(tool_server_service, '_get_client_safe', new=mock_get_client_error):
            status = await tool_server_service.get_server_status("test_server")
        
        assert status["connected"] is False
        assert "error" in status


class TestTestServer:
    """Test server testing functionality."""

    @pytest.mark.asyncio
    async def test_test_nonexistent_server(self, tool_server_service):
        """Test testing non-existent server."""
        result = await tool_server_service.test_server("nonexistent")
        
        assert result["success"] is False
        assert "not found" in result["error"]

    @pytest.mark.asyncio
    async def test_test_disabled_server(self, tool_server_service):
        """Test testing disabled server."""
        result = await tool_server_service.test_server("disabled_server")
        
        assert result["success"] is False
        assert "disabled" in result["error"]

    @pytest.mark.asyncio
    async def test_test_success(self, tool_server_service):
        """Test successful server test."""
        mock_client = AsyncMock()
        mock_tool = MagicMock()
        mock_tool.name = "test_tool"
        mock_client.list_tools = AsyncMock(return_value=[mock_tool])
        
        with patch.object(tool_server_service, '_get_client_safe', new=AsyncMock(return_value=mock_client)):
            result = await tool_server_service.test_server("test_server")
        
        assert result["success"] is True
        assert result["connected"] is True
        assert result["tools_available"] == 1
        assert "response_time_ms" in result

    @pytest.mark.asyncio
    async def test_test_connection_failure(self, tool_server_service):
        """Test server test with connection failure."""
        with patch.object(tool_server_service, '_get_client_safe', new=AsyncMock(return_value=None)):
            result = await tool_server_service.test_server("test_server")
        
        assert result["success"] is False
        assert result["connected"] is False


class TestListAllTools:
    """Test tool listing functionality."""

    @pytest.mark.asyncio
    async def test_list_all_tools(self, tool_server_service):
        """Test listing all tools."""
        tool_server_service._mcp.list_all_tools = AsyncMock(return_value={
            "external_servers": {
                "test_server": [{"name": "tool1"}, {"name": "tool2"}]
            },
            "plugins": {
                "plugin1": [{"name": "tool3"}]
            }
        })
        
        tools = await tool_server_service.list_all_tools()
        
        assert "test_server" in tools
        assert "plugin1" in tools
        assert len(tools["test_server"]) == 2

    @pytest.mark.asyncio
    async def test_list_tools_for_specific_server(self, tool_server_service):
        """Test listing tools for specific server."""
        tool_server_service._mcp.list_all_tools = AsyncMock(return_value={
            "external_servers": {
                "test_server": [{"name": "tool1"}]
            },
            "plugins": {}
        })
        
        tools = await tool_server_service.list_all_tools(server_name="test_server")
        
        assert "test_server" in tools
        assert len(tools) == 1

    @pytest.mark.asyncio
    async def test_list_tools_filter_blocked(self, tool_server_service):
        """Test filtering blocked tools with include_blocked=False."""
        tool_server_service._mcp.list_all_tools = AsyncMock(return_value={
            "external_servers": {
                "test_server": [
                    {"name": "tool1", "blocked": False},
                    {"name": "tool2", "blocked": True},
                    {"name": "tool3", "blocked": False}
                ]
            },
            "plugins": {
                "plugin1": [
                    {"name": "tool4", "blocked": True},
                    {"name": "tool5", "blocked": False}
                ]
            }
        })
        
        # With include_blocked=False, should filter out blocked tools
        tools = await tool_server_service.list_all_tools(include_blocked=False)
        
        assert "test_server" in tools
        assert "plugin1" in tools
        assert len(tools["test_server"]) == 2  # tool1, tool3 (tool2 blocked)
        assert len(tools["plugin1"]) == 1  # tool5 (tool4 blocked)
        
        # Verify blocked tools are actually filtered
        test_tool_names = [t["name"] for t in tools["test_server"]]
        assert "tool1" in test_tool_names
        assert "tool2" not in test_tool_names  # Blocked, should be filtered
        assert "tool3" in test_tool_names

    @pytest.mark.asyncio
    async def test_list_tools_include_blocked(self, tool_server_service):
        """Test including blocked tools with include_blocked=True."""
        tool_server_service._mcp.list_all_tools = AsyncMock(return_value={
            "external_servers": {
                "test_server": [
                    {"name": "tool1", "blocked": False},
                    {"name": "tool2", "blocked": True}
                ]
            },
            "plugins": {}
        })
        
        # With include_blocked=True (default), should include all tools
        tools = await tool_server_service.list_all_tools(include_blocked=True)
        
        assert "test_server" in tools
        assert len(tools["test_server"]) == 2  # Both tools included

    @pytest.mark.asyncio
    async def test_list_tools_specific_server_filter_blocked(self, tool_server_service):
        """Test filtering blocked tools for specific server."""
        tool_server_service._mcp.list_all_tools = AsyncMock(return_value={
            "external_servers": {
                "test_server": [
                    {"name": "tool1", "blocked": False},
                    {"name": "tool2", "blocked": True}
                ]
            },
            "plugins": {}
        })
        
        # Filter blocked for specific server
        tools = await tool_server_service.list_all_tools(server_name="test_server", include_blocked=False)
        
        assert "test_server" in tools
        assert len(tools["test_server"]) == 1  # Only tool1

    @pytest.mark.asyncio
    async def test_list_tools_error(self, tool_server_service):
        """Test tool listing with error."""
        tool_server_service._mcp.list_all_tools = AsyncMock(side_effect=RuntimeError("List failed"))
        
        tools = await tool_server_service.list_all_tools()
        
        assert tools == {}


class TestGetClientSafe:
    """Test safe client retrieval."""

    @pytest.mark.asyncio
    async def test_get_client_safe_success(self, tool_server_service):
        """Test successful client retrieval."""
        mock_client = AsyncMock()
        tool_server_service._mcp.external_provider.pool.get = MagicMock(return_value=mock_client)
        
        client = await tool_server_service._get_client_safe("test_server")
        
        assert client == mock_client

    @pytest.mark.asyncio
    async def test_get_client_safe_none(self, tool_server_service):
        """Test client retrieval returning None."""
        tool_server_service._mcp.external_provider.pool.get = MagicMock(return_value=None)
        
        client = await tool_server_service._get_client_safe("test_server")
        
        assert client is None

    @pytest.mark.asyncio
    async def test_get_client_safe_exception(self, tool_server_service):
        """Test client retrieval with exception."""
        tool_server_service._mcp.external_provider.pool.get = MagicMock(side_effect=RuntimeError("Failed"))
        
        client = await tool_server_service._get_client_safe("test_server")
        
        assert client is None


class TestGetComprehensiveStatus:
    """Test comprehensive MCP status retrieval."""

    @pytest.mark.asyncio
    async def test_comprehensive_status_with_external_servers(self, tool_server_service):
        """Test comprehensive status with external servers."""
        # Mock external servers
        tool_server_service._mcp.list_external_clients = MagicMock(return_value=["test_server"])
        tool_server_service._mcp.list_all_tools = AsyncMock(return_value={
            "external_servers": {
                "test_server": [
                    {
                        "name": "test_tool",
                        "description": "Test Tool",
                        "parameters": {},
                        "blocked": False
                    }
                ]
            },
            "plugins": {}
        })
        
        status = await tool_server_service.get_comprehensive_status(registry=None)
        
        assert "plugins" in status
        assert "external_servers" in status
        assert "test_server" in status["external_servers"]
        assert status["external_servers"]["test_server"]["tool_count"] == 1
        assert status["total_servers"] >= 1

    @pytest.mark.asyncio
    async def test_comprehensive_status_with_plugin_servers(self, tool_server_service):
        """Test comprehensive status with plugin servers from registry."""
        # Mock registry with plugin servers
        mock_registry = MagicMock()
        mock_server = MagicMock()
        mock_server._tool_public = True
        
        # Mock list_tools
        mock_tool = MagicMock()
        mock_tool.name = "plugin_tool"
        mock_tool.description = "Plugin Tool"
        mock_tool.input_schema = {}
        mock_server.list_tools = AsyncMock(return_value=[mock_tool])
        
        mock_registry._servers = {"plugin_server": mock_server}
        
        tool_server_service._mcp.list_external_clients = MagicMock(return_value=[])
        tool_server_service._mcp.list_all_tools = AsyncMock(return_value={
            "external_servers": {},
            "plugins": {}
        })
        
        status = await tool_server_service.get_comprehensive_status(registry=mock_registry)
        
        assert "plugins" in status
        assert "plugin_server" in status["plugins"]
        assert status["plugins"]["plugin_server"]["tool_count"] == 1
        assert status["plugins"]["plugin_server"]["connected"] is True

    @pytest.mark.asyncio
    async def test_comprehensive_status_hybrid_plugin_tools_via_adapter(self, tool_server_service):
        """A hybrid plugin (get_tools(), no list_tools()) must still report its tools.

        Deliberately built from a REAL class, not MagicMock: a MagicMock answers
        hasattr() for every name, so it cannot tell a plugin that carries
        list_tools() from one that does not -- which is precisely the shape
        difference under test. The registry holds the raw plugin server, so the
        service has to reach for the PluginToolAdapter to read the tools.
        """
        from agent_system.plugins.tool_adapter import PluginToolAdapter

        class HybridPlugin:
            """Web+plugin: no ToolServer base, therefore no list_tools()."""

            def get_tools(self):
                return [
                    {"type": "function", "function": {
                        "name": "hybrid_do", "description": "Do it",
                        "parameters": {"type": "object", "properties": {}}}},
                    {"type": "function", "function": {
                        "name": "hybrid_undo", "description": "Undo it",
                        "parameters": {"type": "object", "properties": {}}}},
                ]

        raw = HybridPlugin()
        assert not hasattr(raw, "list_tools")  # guards the premise of this test

        mock_registry = MagicMock()
        mock_registry._servers = {"hybrid": raw}

        plugin_registry = MagicMock()
        plugin_registry.get_server = MagicMock(return_value=PluginToolAdapter("hybrid", raw))
        tool_server_service._mcp.plugin_registry = plugin_registry

        tool_server_service._mcp.list_external_clients = MagicMock(return_value=[])
        tool_server_service._mcp.list_all_tools = AsyncMock(return_value={
            "external_servers": {},
            "plugins": {}
        })

        status = await tool_server_service.get_comprehensive_status(registry=mock_registry)

        assert status["plugins"]["hybrid"]["tool_count"] == 2
        assert status["plugins"]["hybrid"]["tools"] == ["hybrid_do", "hybrid_undo"]

    @pytest.mark.asyncio
    async def test_comprehensive_status_skips_private_servers(self, tool_server_service):
        """_tool_public=False stays hidden -- including via the adapter fallback.

        Agent servers default to private ("secure by default", see
        servers/bootstrap.py). The flag lives on the raw registry object; the
        adapter does not carry it, so reading tools through the adapter must
        not become a way around the filter.
        """
        from agent_system.plugins.tool_adapter import PluginToolAdapter

        class PrivateHybrid:
            _tool_public = False

            def get_tools(self):
                return [{"type": "function", "function": {
                    "name": "secret", "description": "", "parameters": {}}}]

        raw = PrivateHybrid()
        mock_registry = MagicMock()
        mock_registry._servers = {"private_agent": raw}

        plugin_registry = MagicMock()
        plugin_registry.get_server = MagicMock(
            return_value=PluginToolAdapter("private_agent", raw))
        tool_server_service._mcp.plugin_registry = plugin_registry

        tool_server_service._mcp.list_external_clients = MagicMock(return_value=[])
        tool_server_service._mcp.list_all_tools = AsyncMock(return_value={
            "external_servers": {},
            "plugins": {}
        })

        status = await tool_server_service.get_comprehensive_status(registry=mock_registry)

        assert "private_agent" not in status["plugins"]

    @pytest.mark.asyncio
    async def test_comprehensive_status_empty(self, tool_server_service):
        """Test comprehensive status with no servers."""
        tool_server_service._mcp.configured_external_servers = {}
        tool_server_service._mcp.list_external_clients = MagicMock(return_value=[])
        tool_server_service._mcp.list_all_tools = AsyncMock(return_value={
            "external_servers": {},
            "plugins": {}
        })
        
        status = await tool_server_service.get_comprehensive_status(registry=None)
        
        assert status["total_servers"] == 0
        assert status["total_tools"] == 0
        assert len(status["plugins"]) == 0
        assert len(status["external_servers"]) == 0

    @pytest.mark.asyncio
    async def test_comprehensive_status_filters_disabled_servers(self, tool_server_service):
        """Test that disabled servers are filtered out."""
        tool_server_service._mcp.list_external_clients = MagicMock(return_value=[])
        tool_server_service._mcp.list_all_tools = AsyncMock(return_value={
            "external_servers": {},
            "plugins": {}
        })
        
        status = await tool_server_service.get_comprehensive_status(registry=None)
        
        # disabled_server should not appear in status
        assert "disabled_server" not in status["external_servers"]
        # But test_server (enabled=True) might appear if connected
        # (depends on configured_external_servers in mock)

    @pytest.mark.asyncio
    async def test_comprehensive_status_with_connectivity_check_true(self, tool_server_service):
        """A connected server that answers."""
        from unittest.mock import patch
        from agent_system.config.models import RemoteMCPConfig
        
        # Mock external servers with proper config object
        config = RemoteMCPConfig(url="http://localhost:8080", enabled=True, description="Test Server")
        tool_server_service._mcp.configured_external_servers = {"test_server": config}
        tool_server_service._mcp.list_external_clients = MagicMock(return_value=["test_server"])
        tool_server_service._mcp.list_all_tools = AsyncMock(return_value={
            "external_servers": {
                "test_server": [{"name": "tool1"}]
            },
            "plugins": {}
        })
        
        # Patch the connectivity helper method to return True
        with patch.object(tool_server_service, '_check_external_connectivity', new=AsyncMock(return_value=True)) as mock_check:
            status = await tool_server_service.get_comprehensive_status(registry=None)
            
            # Verify connectivity check was called
            mock_check.assert_called_once_with("test_server", "http://localhost:8080")
            
            # Verify status reflects connectivity
            assert "test_server" in status["external_servers"]
            assert status["external_servers"]["test_server"]["connected"] is True

    @pytest.mark.asyncio
    async def test_comprehensive_status_connectivity_check_disconnected(self, tool_server_service):
        """Test comprehensive status when connectivity check returns False."""
        from unittest.mock import patch
        from agent_system.config.models import RemoteMCPConfig
        
        # Mock external server that appears disconnected
        config = RemoteMCPConfig(url="http://localhost:8080", enabled=True, description="Test Server")
        tool_server_service._mcp.configured_external_servers = {"test_server": config}
        tool_server_service._mcp.list_external_clients = MagicMock(return_value=["test_server"])
        tool_server_service._mcp.list_all_tools = AsyncMock(return_value={
            "external_servers": {
                "test_server": [{"name": "tool1"}]
            },
            "plugins": {}
        })
        
        # Patch connectivity check to return False (disconnected)
        with patch.object(tool_server_service, '_check_external_connectivity', new=AsyncMock(return_value=False)):
            status = await tool_server_service.get_comprehensive_status(registry=None)
            
            # Its client and its cached tools are still there: neither says that the server is
            assert "test_server" in status["external_servers"]
            assert status["external_servers"]["test_server"]["connected"] is False

    @pytest.mark.asyncio
    async def test_comprehensive_status_truly_disconnected(self, tool_server_service):
        """Test comprehensive status when server is truly disconnected (no tools, no connectivity)."""
        from unittest.mock import patch
        from agent_system.config.models import RemoteMCPConfig
        
        # Mock external server that is truly disconnected
        config = RemoteMCPConfig(url="http://localhost:8080", enabled=True, description="Test Server")
        tool_server_service._mcp.configured_external_servers = {"test_server": config}
        tool_server_service._mcp.list_external_clients = MagicMock(return_value=[])  # No active client
        tool_server_service._mcp.list_all_tools = AsyncMock(return_value={
            "external_servers": {
                "test_server": []  # No tools
            },
            "plugins": {}
        })
        
        # Patch connectivity check to return False (disconnected)
        with patch.object(tool_server_service, '_check_external_connectivity', new=AsyncMock(return_value=False)):
            status = await tool_server_service.get_comprehensive_status(registry=None)
            
            # Server should be marked as disconnected (no connectivity, no active client, no tools)
            assert "test_server" in status["external_servers"]
            assert status["external_servers"]["test_server"]["connected"] is False


class TestExternalServersAreAsked:
    """Whether an external server answers and whether it is connected are two things."""

    @staticmethod
    def _servers(service, urls, connected=(), tools=None):
        mcp = service._mcp
        mcp.configured_external_servers = {name: RemoteMCPConfig(url=url, enabled=True) for name, url in urls.items()}
        mcp.list_external_clients = MagicMock(return_value=list(connected))
        mcp.list_all_tools = AsyncMock(return_value={"external_servers": tools or {}, "plugins": {}})

    @staticmethod
    @contextlib.contextmanager
    def _listening(host, family=socket.AF_INET):
        with socket.socket(family, socket.SOCK_STREAM) as listener:
            listener.bind((host, 0))
            listener.listen()
            yield listener.getsockname()[1]

    @pytest.mark.asyncio
    async def test_an_open_port_is_no_connection(self, tool_server_service):
        """A server whose token ran out answers on its port and refuses the connection. The panel showed it up, with
        no tools."""
        with self._listening("127.0.0.1") as port:
            self._servers(tool_server_service, {"refusing": f"http://127.0.0.1:{port}/mcp"})
            tool_server_service._mcp.retry_connect_server = AsyncMock(return_value=False)
            status = await tool_server_service.get_comprehensive_status()
        (row,) = status["servers"]
        assert (row["reachable"], row["connected"]) == (True, False)

    @pytest.mark.asyncio
    async def test_a_server_that_listens_on_ipv6_only_answers(self, tool_server_service):
        try:
            with self._listening("::1", socket.AF_INET6) as port:
                assert await tool_server_service._check_external_connectivity("six", f"http://[::1]:{port}/mcp")
        except OSError:
            pytest.skip("no IPv6 here")

    @pytest.mark.asyncio
    async def test_all_servers_are_asked_at_once_and_each_once(self, tool_server_service):
        """One that does not answer costs seconds: asked one after the other, and twice, they add up."""
        names = ["a", "b", "c"]
        self._servers(tool_server_service, {name: f"http://{name}.invalid/mcp" for name in names})
        together = asyncio.Barrier(len(names))
        asked = []

        async def probe(name, url):
            asked.append(name)
            await asyncio.wait_for(together.wait(), 30)
            return False

        with patch.object(tool_server_service, "_check_external_connectivity", new=probe):
            status = await tool_server_service.get_comprehensive_status()
        assert sorted(asked) == names
        assert [row["id"] for row in status["servers"]] == names, "the rows are not in the order of the configuration"

    @pytest.mark.asyncio
    async def test_a_server_that_answers_again_is_connected(self, tool_server_service):
        self._servers(tool_server_service, {"back": "http://localhost:8080/mcp"})
        mcp = tool_server_service._mcp

        async def connect(name):
            mcp.list_external_clients.return_value = [name]
            mcp.list_all_tools.return_value = {"external_servers": {name: [{"name": "look", "input_schema": {"x": 1}}]}}
            return True

        mcp.retry_connect_server = connect
        with patch.object(tool_server_service, "_check_external_connectivity", new=AsyncMock(return_value=True)):
            status = await tool_server_service.get_comprehensive_status()
        row = status["external_servers"]["back"]
        assert (row["connected"], row["tools"]) == (True, ["look"])
        assert row["detailed_tools"][0]["parameters"] == {"x": 1}

    @pytest.mark.asyncio
    async def test_a_connected_server_without_a_url_is_connected(self, tool_server_service):
        """A stdio server: there is no port to ask, and one that offers no tools runs all the same."""
        self._servers(tool_server_service, {}, connected=["local"])
        status = await tool_server_service.get_comprehensive_status()
        (row,) = status["servers"]
        assert row["connected"] and row["reachable"]
