"""A tool server that cannot say what its tools are: shown without tools, and named in the log -- it looked like one
that has none."""
import logging
from types import SimpleNamespace

import pytest

from agent_system.config.models import AgentSystemConfig, RemoteMCPConfig, ToolServerConfig
from agent_system.services.tool_server_service import ToolServerService
from agent_system.tools.base import ToolServer, ToolServerRegistry


class Broken(ToolServer):
    async def list_tools(self):
        raise RuntimeError("the schema does not load")


class HooksOnly(ToolServer):
    """list_tools() of the base class: NotImplementedError, it offers none."""


class BrokenClient:
    async def list_tools(self):
        raise RuntimeError("the server hangs")


@pytest.fixture
def service():
    pool = SimpleNamespace(get=lambda name: BrokenClient())
    integration = SimpleNamespace(
        initialized=False, plugin_registry=SimpleNamespace(get_server=lambda name: None),
        configured_external_servers={"far": RemoteMCPConfig(enabled=True, transport="http", url="http://localhost:1")},
        external_provider=SimpleNamespace(pool=pool))
    return ToolServerService(integration, AgentSystemConfig())


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


async def test_a_plugin_whose_listing_fails_is_named_in_the_log(service, caplog):
    registry = ToolServerRegistry()
    for name, kind in (("broken", Broken), ("hooks", HooksOnly)):
        registry.register(name, kind(name, AgentSystemConfig(), ToolServerConfig(type=name)))
    status = await service.get_comprehensive_status(registry=registry)
    assert {name: row["tool_count"] for name, row in status["plugins"].items()} == {"broken": 0, "hooks": 0}
    [warning] = _warnings(caplog)
    assert "broken" in warning and "the schema does not load" in warning


async def test_an_external_server_whose_listing_fails_is_named_in_the_log(service, caplog):
    [row] = await service.list_servers(include_tools=True)
    status = await service.get_server_status("far")
    assert row["tool_count"] == status["tool_count"] == 0
    assert [("far" in warning, "the server hangs" in warning) for warning in _warnings(caplog)] == [(True, True)] * 2
