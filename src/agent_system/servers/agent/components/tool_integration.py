"""Which plugin servers and external (MCP) tools an agent can reach: the process's tool integration as one agent sees
it, and the schemas of its external tools.
"""
from __future__ import annotations

import logging
from typing import Dict, List, TYPE_CHECKING

if TYPE_CHECKING:
    from ....config.models import AgentSystemConfig, AgentConfig

from ....tools.integration import get_tool_integration

logger = logging.getLogger(__name__)


def model_tool_name(tool_name: str) -> str:
    """The name the model calls an external tool by: ``server.tool`` made to fit ``^[a-zA-Z0-9_-]+$``."""
    import re
    name = tool_name.replace(".", "_").replace("/", "__").replace(" ", "_")
    return re.sub(r'[^a-zA-Z0-9_-]', '', name)


class ToolIntegrationManager:
    """One agent's access to the process's tool integration (tools/integration.py)."""

    def __init__(self, system_config: AgentSystemConfig, agent_config: AgentConfig):
        self.system_config = system_config
        self.agent_config = agent_config
        self.tool_integration = None

    async def setup_tool_integration(self) -> None:
        """Take the process's tool integration, and initialize it if nobody has yet."""
        try:
            self.tool_integration = get_tool_integration(config=self.system_config)
            if not self.tool_integration.initialized:
                # Not this agent's to shut down: every agent of the process uses it from here on, and the entry
                # point (app lifespan, agent-cli, agent-run, chat) calls shutdown_tools() when the process is done.
                await self.tool_integration.initialize(self.system_config)
                logger.debug("Initialized tool integration for agent with full system configuration")
        except Exception as e:
            logger.warning("The agent runs without plugin and external tools: %s", e)

    async def connect_on_demand_servers(self) -> None:
        """Connect the ``connect: on_demand`` external servers this agent's allowlist names. Called from the run path
        only: a diagnostics view of the agent must not start a browser."""
        # getattr throughout: an optional connect must never be what fails a run.
        integration = self.tool_integration
        if not getattr(integration, "initialized", False):
            return
        connect = getattr(getattr(integration, "external_provider", None), "connect_for_patterns", None)
        allowed = self.agent_config.tools.allowed if self.agent_config.tools else None
        if connect is not None and allowed:
            await connect(allowed)

    async def get_available_tools(self, plugin_tools: List[str]) -> List[str]:
        """*plugin_tools* and the names of the plugin servers, then the external tools (``server.tool``)."""
        available_tools = plugin_tools.copy()

        # Also treat plugin tool server names themselves as callable namespaces so high-level
        # patterns like '*' or 'plugin' or 'plugin/*' can match even if no external tools expanded yet.
        try:
            if self.tool_integration and self.tool_integration.initialized:  # type: ignore[unreachable]
                for srv in self.tool_integration.plugin_registry.list_servers():  # type: ignore[unreachable]
                    if srv not in available_tools:
                        available_tools.append(srv)
        except Exception:
            pass

        if self.tool_integration and self.tool_integration.initialized:  # type: ignore[unreachable]
            try:  # type: ignore[unreachable]
                all_tools = await self.tool_integration.list_all_tools()
                for server_name, tools in all_tools.get("external_servers", {}).items():
                    for tool in tools:
                        tool_name = f"{server_name}.{tool['name']}"
                        available_tools.append(tool_name)
                        logger.debug("Added external tool: %s", tool_name)
            except Exception as e:
                logger.warning("The agent runs without external tools: %s", e)

        return available_tools

    async def build_tool_schemas(self, available_tools: List[str]) -> tuple[List[Dict], Dict[str, str]]:
        """The schemas of the external tools among *available_tools* (``server.tool``; the plugin tools are
        ToolSchemaBuilder's), and {the name the model calls one by: its own}."""
        tools_schema: List[Dict] = []
        tool_name_mapping: Dict[str, str] = {}
        external = [tool_name for tool_name in available_tools if "." in tool_name]
        if not external or not (self.tool_integration and self.tool_integration.initialized):
            return tools_schema, tool_name_mapping

        try:  # type: ignore[unreachable]
            servers = (await self.tool_integration.list_all_tools()).get("external_servers", {})
        except Exception as e:
            logger.warning("The agent runs without external tools: %s", e)
            return tools_schema, tool_name_mapping

        for tool_name in external:
            server_name, actual_tool_name = tool_name.split(".", 1)
            tool = next((tool for tool in servers.get(server_name, []) if tool["name"] == actual_tool_name), None)
            if tool is None:
                continue
            openai_tool_name = model_tool_name(tool_name)
            tools_schema.append({
                "type": "function",
                "function": {
                    "name": openai_tool_name,
                    "description": f"[{server_name}] {tool.get('description') or ''}",
                    "parameters": tool.get("input_schema", {})
                }
            })
            tool_name_mapping[openai_tool_name] = tool_name

        return tools_schema, tool_name_mapping