"""What the app keeps on ``app.state``, for the routes that ask by ``Depends``."""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import HTTPException, Request

from agent_system.config.models import AgentSystemConfig

logger = logging.getLogger(__name__)


async def get_agent_optional(request: Request):
    """The entry agent, or None while the app has not set it."""
    return getattr(request.app.state, 'agent', None)


async def get_config_optional(request: Request) -> Optional[AgentSystemConfig]:
    """The configuration, or None while the app has not set it."""
    return getattr(request.app.state, 'config', None)


async def get_session_manager(request: Request):
    """The session manager; 503 while the app has not set it."""
    manager = getattr(request.app.state, 'session_manager', None)
    if not manager:
        logger.warning("Session manager not available in application state")
        raise HTTPException(status_code=503, detail="Session manager not initialized")
    return manager


async def get_tool_registry(request: Request):
    """The tool registry, or None while the app has not set it."""
    return getattr(request.app.state, 'tool_registry', None)
