from types import SimpleNamespace

import pytest

from agent_system import app_state
from agent_system.config.models import AgentSystemConfig
from agent_system.llm.model_health import model_health
from agent_system.plugins import capabilities
from agent_system.tools.integration import ToolServerIntegration


@pytest.fixture
def integration(monkeypatch):
    """An initialized tool integration: without one, a run discovers and starts every plugin first."""
    integration = ToolServerIntegration(config=AgentSystemConfig())
    integration.initialized = True
    monkeypatch.setattr(app_state, "tool_integration", integration)


class _GitHub:
    """An external MCP server's tools, as the federating plugin hands them over; keeps the calls it got."""

    pool = SimpleNamespace(configured_servers={}, list_connected=lambda: ["github"], invalidate_cache=lambda: None)

    def __init__(self):
        self.ran, self.received = [], []

    async def list_external_tools(self, *, force_refresh=False):
        return {"github": [{"name": name, "description": name, "blocked": False,
                            "input_schema": {"type": "object", "properties": {"number": {"type": "integer"},
                                                                              "request_id": {"type": "string"}}}}
                           for name in ("read_issue", "create_issue")]}

    async def call_external_tool(self, server, tool, arguments):
        self.ran.append(tool)
        self.received.append(dict(arguments))
        return {"status": "ok"}


@pytest.fixture
def github(integration):
    """Two external tools, github_read_issue and github_create_issue, for an agent that allows ``github.*``."""
    provider = _GitHub()
    capabilities.reset()
    capabilities.register_provider(capabilities.EXTERNAL_TOOLS, provider)
    yield provider
    capabilities.reset()


@pytest.fixture(autouse=True)
def _no_llm_blocks_across_tests():
    """The blocks belong to the process: a test that rate-limits a model name
    would otherwise route the next test using that name onto its fallback."""
    model_health.clear()
    yield
    model_health.clear()
