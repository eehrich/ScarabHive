"""
TODO Management Plugin Factory

Hybrid MCP+Hook+Web plugin:
- tools via TodoServer
- Hooks via TodoServer.on_pre_llm_call
- Web UI via TodoWebFactory

Exports PLUGIN_FACTORY for AgentSystem plugin discovery.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter

from agent_system.services.user_data import register_user_data_holder

from .server import TodoServer
from .web_endpoints import TodoWebFactory

if TYPE_CHECKING:
    from agent_system.config import AgentSystemConfig, ToolServerConfig
    from agent_system.hooks import HookContext, HookResult


class TodoManagementHybridPlugin:
    """
    Hybrid plugin combining tools, hooks, and web interface.
    
    - Delegates tools to TodoServer
    - Delegates hooks to server.on_pre_llm_call
    - Provides web router via TodoWebFactory
    """
    
    def __init__(
        self,
        name: str,
        system_config: "AgentSystemConfig",
        server_config: "ToolServerConfig"
    ):
        self.name = name
        self.system_config = system_config
        self.server_config = server_config
        
        # Create tool server instance (provides tools + hooks)
        self.server = TodoServer(name, system_config, server_config)
        
        # Create web factory (provides REST API + HTML)
        self.web_factory = TodoWebFactory(self.server)
        # the task lists of a deleted user's sessions go with the account (agent_system/services/user_data.py)
        register_user_data_holder(name, self)

    async def remove_user_data(self, username: str, session_ids: list[str]) -> int:
        """Delete the task lists of a deleted user's sessions (they are kept by session only)."""
        return await asyncio.to_thread(self.server.remove_sessions, session_ids)

    async def export_user_data(self, username: str, session_ids: list[str]) -> dict[str, bytes]:
        """The task lists of the user's sessions, for their export."""
        return await asyncio.to_thread(self.server.export_sessions, session_ids)
    
    # =========================================================================
    # Tool interface (delegate to server)
    # =========================================================================
    
    async def call(self, tool: str | None = None, params: dict | None = None, *args, **kwargs) -> Any:
        """
        Legacy tool call interface (delegate to server).
        
        Args:
            tool: Tool name
            params: Tool parameters
            
        Returns:
            Tool execution result
        """
        if tool is None and params is None:
            # Status call
            return {
                "status": "ok",
                "name": self.name,
                "description": "TODO Management Plugin",
                "active": True
            }
        
        # Delegate to server's call_with_status
        return await self.server.call_with_status(tool, params or {})
    
    def get_tools(self) -> list[dict[str, Any]]:
        """Expose tools from server"""
        return self.server.get_tools()
    
    async def call_tool(self, tool_name: str, arguments: dict) -> Any:
        """Delegate tool execution to server"""
        return await self.server.call_tool(tool_name, arguments)
    
    # =========================================================================
    # Hook Interface (delegate to server)
    # =========================================================================
    
    async def on_pre_llm_call(
        self,
        context: "HookContext"
    ) -> "HookResult":
        """Delegate hook execution to server"""
        return await self.server.on_pre_llm_call(context)
    
    # =========================================================================
    # Schema Interface (delegate to server)
    # =========================================================================
    
    def get_schema_data(self) -> dict[str, Any]:
        """Delegate schema loading to tool server (SchemaBasedToolServer)"""
        return self.server.get_schema_data()
    
    # =========================================================================
    # Web Interface
    # =========================================================================
    
    def get_web_router(self) -> APIRouter:
        """Return FastAPI router for web UI"""
        return self.web_factory.get_web_router()

    def get_static_assets(self) -> Path:
        """The panel's script and stylesheet, served under /plugins/<name>/static/."""
        return Path(__file__).parent / "static"

    def has_session_data(self, session_id: str, user_id: str) -> bool:
        """Whether the panel opened on ``session_id`` lists a task (TodoServer.has_tasks)."""
        return self.server.has_tasks(session_id)


def PLUGIN_FACTORY(
    name: str,
    system_config: "AgentSystemConfig",
    server_config: "ToolServerConfig"
) -> TodoManagementHybridPlugin:
    """
    Factory function for creating TodoManagementHybridPlugin instances.
    
    Args:
        name: Plugin name
        system_config: System-level configuration
        server_config: MCP client configuration
        
    Returns:
        TodoManagementHybridPlugin instance (MCP+Hook+Web)
    """
    return TodoManagementHybridPlugin(name, system_config, server_config)
