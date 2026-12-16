"""Context Engineer Plugin Factory.

Hybrid MCP+Hook+Web plugin:
- tools via ContextEngineerServer
- Hooks via ContextEngineerServer.on_pre_llm_call
- Web UI via ContextEngineerWebFactory

This module provides the PLUGIN_FACTORY function required by the plugin system.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter

from agent_system.services.user_data import register_user_data_holder

if TYPE_CHECKING:
    from agent_system.config import AgentSystemConfig, ToolServerConfig
    from agent_system.hooks import HookContext, HookResult

from plugins.context_engineer.server import ContextEngineerServer
from plugins.context_engineer.web_endpoints import ContextEngineerWebFactory


class ContextEngineerHybridPlugin:
    """Hybrid plugin combining tools, hooks, and web interface.
    
    - Delegates tools to ContextEngineerServer
    - Delegates hooks to server.on_pre_llm_call
    - Provides web router via ContextEngineerWebFactory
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
        self.server = ContextEngineerServer(name, system_config, server_config)
        
        # a deleted user's sessions' data goes with the account (agent_system/services/user_data.py)
        register_user_data_holder(name, self)

        # Create web factory (provides REST API + HTML panel)
        self.web_factory = ContextEngineerWebFactory(
            self.server,
            self.server.stats_history
        )
    
    # =========================================================================
    # Tool interface (delegate to server)
    # =========================================================================
    
    async def remove_user_data(self, username: str, session_ids: list[str]) -> int:
        """Delete what is kept for a deleted user's sessions (kept by session only)."""
        return await asyncio.to_thread(self.server._hooks_impl.remove_sessions, session_ids)

    async def call(
        self,
        tool: str | None = None,
        params: dict | None = None,
        *args,
        **kwargs
    ) -> Any:
        """Legacy tool call interface (delegate to server)."""
        return await self.server.call(tool, params, *args, **kwargs)
    
    async def call_with_status(self, tool: str, params: dict[str, Any]) -> Any:
        """Call with status context (delegate to server)."""
        return await self.server.call_with_status(tool, params)
    
    async def list_tools(self) -> list[dict]:
        """List available tools (delegate to server)."""
        return await self.server.list_tools()
    
    def get_schema_data(self) -> dict[str, Any]:
        """Get schema data (delegate to server)."""
        return self.server.get_schema_data()
    
    # =========================================================================
    # Hook Interface (delegate to server)
    # =========================================================================
    
    async def on_pre_llm_call(self, context: "HookContext") -> "HookResult":
        """Pre-LLM hook for automatic context engineering (delegate to server)."""
        return await self.server.on_pre_llm_call(context)
    
    # =========================================================================
    # Web Interface (delegate to web_factory)
    # =========================================================================
    
    def get_web_router(self) -> APIRouter | None:
        """Get FastAPI router for web endpoints."""
        return self.web_factory.get_web_router()

    def get_static_assets(self) -> Path:
        """The panel's script and stylesheet, served under /plugins/<name>/static/."""
        return Path(__file__).parent / "static"

    def has_session_data(self, session_id: str, user_id: str) -> bool:
        """Whether the panel opened on ``session_id`` shows anything (ContextEngineerWebFactory.has_session_data)."""
        return self.web_factory.has_session_data(session_id)


def PLUGIN_FACTORY(
    name: str,
    system_config: "AgentSystemConfig",
    server_config: "ToolServerConfig"
) -> ContextEngineerHybridPlugin:
    """Factory function for creating ContextEngineerHybridPlugin instances.
    
    Args:
        name: Plugin instance name
        system_config: System-wide configuration
        server_config: Plugin-specific tool server configuration
        
    Returns:
        ContextEngineerHybridPlugin: Configured hybrid plugin instance
    """
    return ContextEngineerHybridPlugin(name, system_config, server_config)
