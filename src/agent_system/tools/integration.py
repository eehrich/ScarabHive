"""Starts the configured tool servers with their hooks and offers one interface to list and call their tools.

The connections to external MCP servers belong to the ``mcp_client`` plugin; it is found as the provider of the
``external_tools`` capability (``plugins/capabilities.py``).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from fastapi import FastAPI

from .. import app_state
from ..plugins import capabilities
from ..plugins.tool_adapter import plugin_tool_registry
from ..config.models import AgentSystemConfig, RemoteMCPConfig

logger = logging.getLogger(__name__)


class ToolServerIntegration:
    """Boots the plugins and finds whoever federates external tools."""

    def __init__(self, config: AgentSystemConfig):
        self.config = config

        self.plugin_registry = plugin_tool_registry
        self.initialized = False
        self.servers_bootstrapped = False

    @property
    def external_provider(self) -> Optional[Any]:
        """The plugin currently federating external tools, if any."""
        return capabilities.get_provider(capabilities.EXTERNAL_TOOLS)

    @property
    def configured_external_servers(self) -> Dict[str, RemoteMCPConfig]:
        """Enabled external servers, as known by the client plugin."""
        provider = self.external_provider
        if provider is None:
            return {}
        return getattr(getattr(provider, "pool", None), "configured_servers", {}) or {}

    async def initialize(self, config: AgentSystemConfig) -> None:
        """Initialize tool integration from configuration."""
        if self.initialized:
            return

        await self._bootstrap_servers(config)
        await self._register_plugin_hooks(config)
        # Sweep: the synchronous bootstrap path cannot await a lifecycle hook,
        # so anything it registered gets started here. Idempotent.
        await self.plugin_registry.start_all()

        self.initialized = True
        logger.info("tool integration initialized successfully")

    async def _bootstrap_servers(self, config: AgentSystemConfig) -> None:
        """Start the configured servers, unless a Runtime has started in this process already (InitializationService:
        the API, agent-cli run and chat, agent-run). Asked of the Runtime, not of the registry: an empty one also
        means that every server failed, and what a start left out stays out."""
        if self.servers_bootstrapped:
            return
        from ..runtime import Runtime
        from ..servers.bootstrap import bootstrap_servers
        from ..tools.base import ToolServerRegistry

        if Runtime.last_started is None:
            bootstrap_servers(config, ToolServerRegistry())
        self.servers_bootstrapped = True

    async def _register_plugin_hooks(self, config: AgentSystemConfig) -> None:
        """Register hooks from plugins, on the hook settings of *config*."""
        from ..hooks.plugin_registration import register_all_plugin_hooks

        await register_all_plugin_hooks(self.plugin_registry, config)

    async def shutdown(self) -> None:
        """Stop every registered plugin; the client plugin closes the external connections with it."""
        logging.getLogger(__name__).debug("ToolServerIntegration.shutdown() called")
        await self.plugin_registry.shutdown_all()
        # The agent's setup asks this flag whether to initialize again.
        self.initialized = False
        logging.getLogger(__name__).debug("ToolServerIntegration.shutdown() completed")
        logger.info("tool integration shut down")

    def list_external_clients(self) -> List[str]:
        """Names of the currently connected external servers."""
        provider = self.external_provider
        pool = getattr(provider, "pool", None) if provider else None
        return pool.list_connected() if pool else []

    async def retry_connect_server(self, server_name: str) -> bool:
        """Connect an external server that was unavailable earlier.

        Returns True if it is connected afterwards, False otherwise.
        """
        provider = self.external_provider
        pool = getattr(provider, "pool", None) if provider else None
        if pool is None:
            logger.warning("No external MCP client plugin is active; cannot connect '%s'", server_name)
            return False

        if server_name in pool.list_connected():
            logger.debug(f"Server {server_name} already has an active client")
            return True
        if server_name not in pool.configured_servers:
            logger.warning(f"Server {server_name} not found in configured external servers")
            return False

        try:
            await pool.connect(server_name)
            logger.info(f"Successfully reconnected to external MCP server: {server_name}")
            return True
        except Exception as e:
            logger.debug(f"Failed to reconnect to external MCP server {server_name}: {e}")
            return False

    async def list_all_tools(self) -> Dict[str, Dict[str, List[Any]]]:
        """The tools by server name, of the plugins (``plugins``) and of the external servers (``external_servers``).

        Not kept here: the client plugin keeps what its servers said, and knows when it no longer holds.
        """
        result: Dict[str, Dict[str, List[Any]]] = {
            "plugins": {},
            "external_servers": {}
        }

        plugin_tools = await self.plugin_registry.get_all_tools()
        for plugin_name, tools in plugin_tools.items():
            result["plugins"][plugin_name] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                    "blocked": False  # Plugins don't have blocking yet
                }
                for tool in tools
            ]

        # The client plugin has left the blocked ones out.
        provider = self.external_provider
        if provider is not None:
            try:
                result["external_servers"] = await provider.list_external_tools()
            except Exception as e:
                logger.warning(f"Could not list external tools: {e}")

        return result

    async def refresh_external_tools(self) -> None:
        """Ask the external servers for their tools and wait for the answers: the next listing holds what they say now."""
        provider = self.external_provider
        if provider is not None:
            await provider.list_external_tools(force_refresh=True)

    async def call_tool(self, server_name: str, tool_name: str, arguments: Dict[str, Any], server_type: str = "auto") -> Any:
        """Call a tool on a server (plugin or external)"""
        if server_type == "auto":
            # Try plugin first, then external
            if server_name in self.plugin_registry.list_servers():
                server_type = "plugin"
            elif server_name in self.list_external_clients():
                server_type = "external"
            else:
                raise Exception(f"Unknown server: {server_name}")

        if server_type == "plugin":
            return await self.plugin_registry.call_plugin_tool(server_name, tool_name, arguments)
        elif server_type == "external":
            provider = self.external_provider
            if provider is None:
                raise Exception(
                    f"Cannot call '{tool_name}' on '{server_name}': no external MCP client plugin is active"
                )
            # The connection pool refuses a blocked tool, whatever way the call came.
            return await provider.call_external_tool(server_name, tool_name, arguments)
        else:
            raise Exception(f"Invalid server type: {server_type}")

    def _require_pool(self) -> Any:
        provider = self.external_provider
        pool = getattr(provider, "pool", None) if provider else None
        if pool is None:
            raise RuntimeError("No external MCP client plugin is active")
        return pool

    async def add_external_server(self, name: str, config: RemoteMCPConfig) -> None:
        """Add an external MCP server at runtime and connect it."""
        pool = self._require_pool()
        pool.configured_servers[name] = config
        await pool.connect(name)

    async def remove_external_server(self, name: str) -> None:
        """Disconnect and forget an external MCP server."""
        pool = self._require_pool()
        await pool.disconnect(name)
        pool.configured_servers.pop(name, None)


# Global tool integration instance
tool_integration: Optional[ToolServerIntegration] = None


def get_tool_integration(app: Optional[FastAPI] = None, config: Optional[AgentSystemConfig] = None) -> ToolServerIntegration:
    """The process's tool integration: the API's once it is initialized, else the global one, created when a *config*
    is given. With an *app* and no instance yet, one of the app's own that does not become the global one: test apps
    must not share it."""
    global tool_integration
    api_integration = app_state.tool_integration
    if api_integration is not None and api_integration.initialized:
        return api_integration

    if tool_integration is not None:
        return tool_integration

    if config is None:
        raise ValueError("AgentSystemConfig is required when creating new ToolServerIntegration instance")

    if app is not None:
        return ToolServerIntegration(config)

    tool_integration = ToolServerIntegration(config)
    return tool_integration


async def initialize_tools(config: AgentSystemConfig, app: Optional[FastAPI] = None) -> ToolServerIntegration:
    """Initialize tool integration with configuration"""
    integration = get_tool_integration(app, config)
    await integration.initialize(config)
    return integration


async def shutdown_tools() -> None:
    """Shutdown tool integration"""
    global tool_integration
    if tool_integration:
        await tool_integration.shutdown()
        tool_integration = None