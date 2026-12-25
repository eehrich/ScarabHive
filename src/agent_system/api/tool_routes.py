"""The tool servers' status: GET /tools/status.

What ToolServerService reports, read from agent_system.app_state at call time.
A failure is answered with 200 and ``{"error": ...}``: the System panel, which polls it, shows the text in place of
the servers.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter

from agent_system import app_state

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/tools/status")
async def tools_status(force_refresh: bool = False):
    """Get tool server status including plugins and external servers.

    Args:
        force_refresh: Ask the external servers for their tools again instead of answering with what they last said
    """
    if app_state.tools_error or not app_state.tool_server_service:
        return {"error": app_state.tools_error or "tool server service not initialized"}

    if not app_state.app_registry:
        return {"error": "Registry not initialized"}

    if force_refresh and app_state.tool_integration:
        try:
            await app_state.tool_integration.refresh_external_tools()
        except Exception as e:
            logger.warning(f"The external servers' tool lists stay as they are: {e}")

    try:
        return await app_state.tool_server_service.get_comprehensive_status(registry=app_state.app_registry)
    except Exception as e:
        logger.exception("Failed to get tool status: %s", e)
        return {"error": f"Failed to get tool status: {e}"}
