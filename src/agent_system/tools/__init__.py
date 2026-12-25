"""Tool servers: the internal plugin API and the layer that boots it.

This package holds two layers that only look like one:

* the **plugin base** (``base``, ``status``, ``schema_mixin``, ``schema_based``)
  -- the internal API every plugin is written against, and
* the **integration layer** (``integration``) -- which bootstraps plugins and
  looks up whoever federates external tools.

Nothing here speaks a protocol: talking to foreign MCP servers is the
``mcp_client`` plugin's job. The base must stay independent of the layer above it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..utils.lazy_exports import lazy_exports

# Imported at their first use: a plugin that imports the base must not pay for the integration layer, nor bind the two.
if TYPE_CHECKING:  # for type checkers and IDEs only -- never executed
    from .integration import ToolServerIntegration  # noqa: F401
    from .base import ToolDef, ToolServer, ToolServerCapability, ToolServerRegistry  # noqa: F401
    from .schema_based import SchemaBasedToolServer  # noqa: F401
    from .hook_tool_server import SchemaBasedHookToolServer  # noqa: F401

__getattr__, __dir__, __all__ = lazy_exports(__name__, {
    "ToolServerIntegration": "integration",
    "ToolDef": "base",
    "ToolServer": "base",
    "ToolServerCapability": "base",
    "ToolServerRegistry": "base",
    "SchemaBasedToolServer": "schema_based",
    "SchemaBasedHookToolServer": "hook_tool_server",
})
