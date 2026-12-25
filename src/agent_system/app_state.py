"""The API process's shared services: set by ``build_app`` and its lifespan.

This module imports nothing of the application, so every reader can import it at the top.

Read an attribute at the moment it is needed (``app_state.session_service``), never bind it at import time:
``build_app`` replaces the services, and tests swap them.

All of them belong to whichever ``build_app`` ran last in the process; the per-application state is ``app.state``.
The configuration is there, not here: a reload replaces it (``AppContext.live_config()``, api/app_context.py).
"""
from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from .services import ConfigService, ToolServerService
    from .services.initialization_service import InitializationService
    from .services.session_archive import SessionArchive
    from .services.session_manager import SessionManager
    from .services.session_service import SessionService
    from .tools.base import ToolServerRegistry

#: The registry the API's routes look agents and tool servers up in. Set only by the API: a plugin reads it as
#: the sign that it runs there (stategraph's schedules start then).
app_registry: Optional["ToolServerRegistry"] = None
#: The registry this process builds its agents in -- the API's, or a command line's (agent-run, agent-cli). For a
#: plugin that looks up a sibling server wherever it runs.
registry: Optional["ToolServerRegistry"] = None
#: The ToolServerIntegration the lifespan initialized (tools.integration prefers it).
tool_integration: Any = None
#: Why the start of the tools failed, or None. The API serves all the same; GET /tools/status tells it.
tools_error: Optional[str] = None
config_service: Optional["ConfigService"] = None
tool_server_service: Optional["ToolServerService"] = None
initialization_service: Optional["InitializationService"] = None
session_manager: Optional["SessionManager"] = None
session_service: Optional["SessionService"] = None
session_archive: Optional["SessionArchive"] = None
#: Set on shutdown so open streams end gracefully.
shutdown_event: Optional[asyncio.Event] = None
#: When the lifespan started (``/health`` reports the uptime).
app_start_time: Optional[float] = None
#: This start's id (a uuid4 hex), set as the lifespan starts: /health, a run's status and a detached /run's answer
#: carry it, so a caller tells a restart from the same process -- a restart that execs itself keeps its pid.
boot_id: Optional[str] = None

#: ``agent_system.app`` answers a read of these names (module ``__getattr__``), for plugins outside this
#: repository that import them from there.
LEGACY_APP_NAMES = {
    "_app_registry": "app_registry",
    "_tool_integration": "tool_integration",
    "_config_service": "config_service",
    "_tool_server_service": "tool_server_service",
    "_initialization_service": "initialization_service",
    "_session_manager": "session_manager",
    "_session_service": "session_service",
    "_session_archive": "session_archive",
    "_shutdown_event": "shutdown_event",
    "_app_start_time": "app_start_time",
}


def reset() -> None:
    """Forget every service (between tests: the next ``build_app`` sets them anew)."""
    for name in (*LEGACY_APP_NAMES.values(), "registry", "boot_id", "tools_error"):
        globals()[name] = None
