"""The tool servers' status: GET /tools/status.

What ToolServerService reports, read from agent_system.app_state at call time.
Like the debug routes, it answers a failure with 200 and ``{"error": ...}``.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter

from agent_system import app_state
from agent_system.api.app_context import errors_as_200

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/tools/status")
@errors_as_200("get tool status")
async def tools_status(force_refresh: bool = False):
    """Get tool server status including plugins and external servers.

    Args:
        force_refresh: Ask the external servers for their tools again instead of answering with what they last said
    """
    # Use ToolServerService for comprehensive status
    if not app_state.tool_server_service:
        return {"error": "tool server service not initialized"}

    if not app_state.app_registry:
        return {"error": "Registry not initialized"}

    if force_refresh and app_state.tool_integration:
        try:
            await app_state.tool_integration.refresh_external_tools()
        except Exception as e:
            logger.warning(f"The external servers' tool lists stay as they are: {e}")

    # Delegate to ToolServerService
    return await app_state.tool_server_service.get_comprehensive_status(registry=app_state.app_registry)
