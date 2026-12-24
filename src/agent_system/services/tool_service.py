"""An external MCP server's tools and its blocked list (``agent-cli mcp tools``). The list is configuration: it is
edited in mcp_servers.yaml, not here."""
from __future__ import annotations

import logging
from typing import Any

from agent_system.tools.integration import ToolServerIntegration
from agent_system.config.models import AgentSystemConfig
from agent_system.services.tool_server_service import external_client_or_none


logger = logging.getLogger(__name__)


class ToolService:

    def __init__(self, tool_integration: ToolServerIntegration, config: AgentSystemConfig):
        self._mcp = tool_integration
        self._config = config
        logger.info("ToolService initialized")

    async def list_tools(
        self,
        server_name: str,
        include_filtering: bool = True
    ) -> dict[str, Any]:
        """The tools of one server, connecting it if it is not: ``available_tools`` (names), ``effective_tools`` (those
        not blocked -- what mcp_client will call) and, with *include_filtering*, ``filtering``. ``{"error": ...}`` for
        an unknown server or one that cannot list them.
        """
        if server_name not in self._mcp.configured_external_servers:
            return {"error": f"Server {server_name} not found in configuration"}
        
        server_config = self._mcp.configured_external_servers[server_name]
        
        # Only `blocked` is filtering for an external server: it is what
        # mcp_client's call_tool refuses. Its `tools.allowed` is enforced
        # nowhere -- which tools an agent may call is the agent's allowlist.
        blocked_tools: list[str] = (server_config.tools.blocked or []) if server_config.tools else []
        
        try:
            client = await self._get_client_safe(server_name)
            if not client and server_config.enabled:
                await self._mcp.retry_connect_server(server_name)
                client = await self._get_client_safe(server_name)

            available_tools = []
            if client:
                try:
                    tools = await client.list_tools()
                    available_tools = [tool.name for tool in tools] if tools else []
                except Exception as e:
                    logger.error(f"Failed to list tools for {server_name}: {e}")
                    return {"error": f"Failed to list tools: {str(e)}"}
            
            effective_tools = [t for t in available_tools if t not in blocked_tools]
            
            result: dict[str, Any] = {
                "server": server_name,
                "available_tools": available_tools,
                "effective_tools": effective_tools
            }
            
            if include_filtering:
                result["filtering"] = {"blocked_tools": blocked_tools}
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to list tools for {server_name}: {e}")
            return {"error": f"Failed to list tools: {str(e)}"}

    async def _get_client_safe(self, server_name: str):
        """The live connection to *server_name*, or None. Never raises: callers here degrade to "not connected"."""
        return await external_client_or_none(self._mcp, server_name)


