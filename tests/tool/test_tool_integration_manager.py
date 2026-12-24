"""ToolIntegrationManager: how an agent gets its plugin and external tools, and that a failure is seen."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from agent_system import app_state
from agent_system.config.models import AgentConfig, AgentSystemConfig
from agent_system.servers.agent.components.tool_integration import ToolIntegrationManager
from agent_system.tools import integration as integration_module
from agent_system.tools.integration import ToolServerIntegration


class _External:
    """The federating plugin: two servers' tools, or a failure; counts how often it is asked."""

    pool = SimpleNamespace(configured_servers={}, list_connected=lambda: [], invalidate_cache=lambda: None)

    def __init__(self, error=None):
        self.asked, self.error = 0, error

    async def list_all_tools(self):
        self.asked += 1
        if self.error:
            raise self.error
        tool = {"description": "Read it.", "input_schema": {"type": "object", "properties": {"n": {}}}}
        return {"external_servers": {"wiki": [{"name": "read_page", **tool}, {"name": "search", **tool}],
                                     "git.hub": [], "mail": [{"name": "send", "input_schema": {}}]}}


def _manager(external: _External) -> ToolIntegrationManager:
    manager = ToolIntegrationManager(AgentSystemConfig(), AgentConfig())
    manager.tool_integration = SimpleNamespace(
        initialized=True, list_all_tools=external.list_all_tools,
        plugin_registry=SimpleNamespace(list_servers=lambda: ["terminal"]))
    return manager


async def test_the_external_tools_are_offered_under_names_a_model_can_call():
    external = _External()
    schemas, mapping = await _manager(external).build_tool_schemas(
        ["terminal", "wiki.read_page", "mail.send", "wiki.gone", "nobody.search"])

    assert mapping == {"wiki_read_page": "wiki.read_page", "mail_send": "mail.send"}
    assert [schema["function"] for schema in schemas] == [
        {"name": "wiki_read_page", "description": "[wiki] Read it.",
         "parameters": {"type": "object", "properties": {"n": {}}}},
        {"name": "mail_send", "description": "[mail] ", "parameters": {}}]
    assert external.asked == 1, "the listing is asked once per schema build, not once per tool"


async def test_an_integration_that_cannot_start_is_a_warning(monkeypatch, caplog):
    """The agent goes on with what its registry holds: the log is the only place that says why the rest is gone."""
    async def broken(self, *_args):
        raise RuntimeError("the plugin registry is broken")

    monkeypatch.setattr(app_state, "tool_integration", None)
    monkeypatch.setattr(integration_module, "tool_integration", None)
    monkeypatch.setattr(ToolServerIntegration, "initialize", broken)
    with caplog.at_level(logging.WARNING):
        await ToolIntegrationManager(AgentSystemConfig(), AgentConfig()).setup_tool_integration()
    assert "the plugin registry is broken" in caplog.text


@pytest.mark.parametrize("ask", [
    lambda manager: manager.get_available_tools([]),
    lambda manager: manager.build_tool_schemas(["wiki.search"])], ids=["listing", "schemas"])
async def test_external_tools_that_cannot_be_listed_are_a_warning(caplog, ask):
    with caplog.at_level(logging.WARNING):
        await ask(_manager(_External(RuntimeError("the pool is closed"))))
    assert "the pool is closed" in caplog.text
