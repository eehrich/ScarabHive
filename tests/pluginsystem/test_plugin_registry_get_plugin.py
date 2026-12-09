"""One plugin reaches another through the registry, by instance name, never by import.

Readers used to ask ``agent.system_config.tool_registry`` for a plugin -- an attribute no config carries, so
every lookup came back None and the reader fell back without a word. get_plugin answers with the instance the
runtime registered (runtime.py: register_existing_plugin_instance), and None for one that is not loaded.
"""
from __future__ import annotations

from types import SimpleNamespace

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from agent_system.plugins.tool_adapter import PluginToolRegistry


def test_the_instance_the_runtime_registered_is_found():
    registry = PluginToolRegistry()
    plugin = SimpleNamespace(tracker=object())
    registry.register_existing_plugin_instance("tracker", plugin, AgentSystemConfig(),
                                               ToolServerConfig(type="tracker", enabled=True))
    assert registry.get_plugin("tracker") is plugin


def test_a_plugin_that_is_not_loaded_is_none():
    assert PluginToolRegistry().get_plugin("tracker") is None
