"""The plugin framework: discovery, the registry of running plugins, their web routes. The plugins are in src/plugins/.

The names below are imported at their first use: a light module such as ``plugin_manifest``, which the build scripts
import, must not pull in fastapi.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..utils.lazy_exports import lazy_exports

if TYPE_CHECKING:  # for type checkers and IDEs only -- never executed
    from .discovery import discover_plugins, discover_entrypoint_plugins, discover_all_plugins  # noqa: F401
    from .tool_adapter import PluginToolAdapter  # noqa: F401
    from .schema_loader import load_schema_from_dir  # noqa: F401
    from .web_adapter import PluginWebInterface, PluginWebRegistry, plugin_web_registry  # noqa: F401

__getattr__, __dir__, __all__ = lazy_exports(__name__, {
    "discover_plugins": "discovery",
    "discover_entrypoint_plugins": "discovery",
    "discover_all_plugins": "discovery",
    "PluginToolAdapter": "tool_adapter",
    "load_schema_from_dir": "schema_loader",
    "PluginWebInterface": "web_adapter",
    "PluginWebRegistry": "web_adapter",
    "plugin_web_registry": "web_adapter",
})
