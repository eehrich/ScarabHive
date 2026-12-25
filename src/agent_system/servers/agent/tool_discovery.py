"""Which tool servers and external tools an agent's run considers: what the process has, as far as it is offered as a
tool at all (metadata.visibility), held to ``tools.allowed`` server by server. The single tools are filtered after the
servers are expanded (tool_schema_builder.py).
"""

from __future__ import annotations

from typing import Any, Callable, List, Optional, Tuple, TYPE_CHECKING
import logging

from .components.server_resolution import resolve_registry_server
from .tool_schema_builder import server_matches_patterns
# Not imported inside _is_tool_visible: its except answers "not visible", and an import that fails there would empty
# every agent's tool list in silence.
from ...runtime import ServerView

if TYPE_CHECKING:
    from agent_system.config.models import AgentConfig
    from agent_system.tools.base import ToolServerRegistry
    from agent_system.servers.agent.components.tool_integration import ToolIntegrationManager

logger = logging.getLogger(__name__)


class ToolDiscoveryService:
    """Discovery for one agent."""

    def __init__(
        self,
        agent_name: str,
        agent_config: AgentConfig,
        tool_integration_manager: ToolIntegrationManager,
        registry: Optional[ToolServerRegistry] = None
    ):
        self.agent_name = agent_name
        self.agent_config = agent_config
        self.tool_integration_manager = tool_integration_manager
        self.registry = registry

    async def discover_allowed_tools(self) -> Tuple[List[str], Optional[List[str]], Optional[List[str]]]:
        """(the servers and external tools ``tools.allowed`` lets through, the allowed patterns, the blocked patterns).

        The patterns are for the build of the tool schemas, which applies both to every single tool. Without an allowed
        list the agent has no tools.
        """
        tools = self.agent_config.tools
        if not (tools and tools.allowed):
            logger.debug("Agent %s: tools.allowed not configured or empty -> deny-all (0 tools)", self.agent_name)
            return [], None, None

        found = [name for name in await self._discover_all_tools() if server_matches_patterns(name, tools.allowed)]
        logger.debug("Agent %s: tools.allowed lets through %s", self.agent_name, found)
        if not found:
            logger.warning("Agent %s allow list patterns produced an empty tool set", self.agent_name)
        return found, tools.allowed, tools.blocked

    async def _discover_all_tools(self) -> List[str]:
        """The visible servers, then the external tools (``server.tool``)."""
        external = [name for name in await self.tool_integration_manager.get_available_tools([]) if "." in name]
        return [*self.visible_servers(), *external]

    def visible_servers(self) -> List[str]:
        """The servers of the plugin registry and of the agent's registry that are offered as a tool."""
        integration = getattr(self.tool_integration_manager, "tool_integration", None)
        plugins = integration.plugin_registry.list_servers() if integration and integration.initialized else []
        registered = self.registry.list() if self.registry else []
        return [name for name in dict.fromkeys([*plugins, *registered]) if self._is_tool_visible(name)]

    def _is_tool_visible(self, tool_name: str) -> bool:
        """Whether the server is offered as a tool; one that cannot be looked at is not."""
        return is_server_tool_visible(self.registry, self.tool_integration_manager, tool_name)


def is_server_tool_visible(
    registry: Any,
    tool_integration_manager: Any,
    tool_name: str,
    *,
    server_getter: Optional[Callable[[str], Any]] = None,
) -> bool:
    """Whether *tool_name* is offered as a tool to other agents (not metadata.visibility: ui/private)."""
    try:
        # describe(), not get(): this asks every server for every run, and get() would build a lazy one for it.
        # isinstance: a registry that is a Mock answers with a Mock, whose every attribute is true.
        describe = getattr(registry, "describe", None) if registry else None
        view = describe(tool_name) if callable(describe) else None
        if isinstance(view, ServerView):
            return bool(view.tool_visible)

        # A registry without a runtime: only the instance knows.
        server = (
            server_getter(tool_name)
            if server_getter is not None
            else resolve_registry_server(registry, tool_integration_manager, tool_name)
        )
        # Only an Agent carries the flag; a plain tool server is offered.
        return server is not None and bool(getattr(server, "_tool_visible", True))
    except Exception as e:
        logger.debug(f"Failed to check tool visibility for '{tool_name}': {e}")
        return False
