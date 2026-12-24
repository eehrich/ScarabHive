"""Hooks: plugins step in at fixed points of an agent run, an LLM call and a tool call.

HookType lists the points, PluginHook has one method for each of them and says what a hook may change there. Order,
time limit and on/off come from the plugin's schema, the global ``hooks:`` section and the agent's own overrides.
docs/plugin_hooks.md is the guide for plugin authors.
"""

from .registry import HookRegistry, get_hook_registry
from .plugin_hook import (
    PluginHook,
    HookContext,
    HookType,
    HookResult,
)
from .schema_based import SchemaBasedPluginHook
from .config import (
    HooksConfig,
    agent_hook_config,
    load_hooks_config,
)
from .exceptions import CircularDependencyError

__all__ = [
    # Registry
    "HookRegistry",
    "get_hook_registry",
    # Base classes and types
    "PluginHook",
    "SchemaBasedPluginHook",
    "HookContext",
    "HookType",
    "HookResult",
    # Configuration
    "HooksConfig",
    "agent_hook_config",
    "load_hooks_config",
    # Exceptions
    "CircularDependencyError",
]
