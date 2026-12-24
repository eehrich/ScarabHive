"""Finding the server of a name.

A flat tool name (``notes_json_manage_json``) carries no separator between server and tool, so it takes a search for
the longest server name in front of it. ``Agent._get_server_from_any_registry``, ``Agent._resolve_flat_tool_name`` and
``ToolInvoker.invoke_tool`` are put together from the two functions here.

``ToolInvoker._plugin_server`` (the model's calls) is not, on purpose: it gets names the schema build has mapped to
their server, and a search by prefix could hand such a call to another one.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Optional, Tuple

logger = logging.getLogger(__name__)


def resolve_registry_server(registry: Any, tool_integration_manager: Any,
                            server_name: str) -> Optional[Any]:
    """The server of exactly that name, None for none: from the local registry (plugins and config agents), else the
    ``plugin_server`` of the plugin registry's adapter."""
    if registry is not None:
        try:
            server = registry.get(server_name)
            if server:
                return server
        except KeyError:
            pass  # no server of that name: what a prefix walk gets on most of its probes, not a failure
        except Exception as e:
            logger.debug(f"Failed to get server '{server_name}' from local registry: {e}")

    tool_integration = getattr(tool_integration_manager, "tool_integration", None)
    if tool_integration is not None and tool_integration.initialized:
        try:
            plugin_adapter = tool_integration.plugin_registry.get_server(server_name)
            if plugin_adapter and hasattr(plugin_adapter, 'plugin_server'):
                return plugin_adapter.plugin_server
        except Exception as e:
            logger.debug(f"Failed to get server '{server_name}' from plugin registry: {e}")

    return None


def resolve_longest_prefix(lookup: Callable[[str], Optional[Any]],
                           tool_name: str) -> Tuple[Optional[Any], Optional[str]]:
    """``lookup`` asked for every ``'_'``-joined prefix of ``tool_name``, longest first (``a_b_c_d`` → ``a_b_c``,
    ``a_b``, ``a``): ``(what it found, prefix)`` for the first hit, else ``(None, None)``.

    What ``lookup`` raises goes to the caller: skipped, a failing registry would hand the call to a shorter prefix,
    another server.
    """
    parts = tool_name.split("_")
    for i in range(len(parts) - 1, 0, -1):
        candidate = "_".join(parts[:i])
        resolved = lookup(candidate)
        if resolved:
            return resolved, candidate
    return None, None
