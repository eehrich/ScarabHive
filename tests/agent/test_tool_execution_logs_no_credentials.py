"""A tool call's credentials reach the tool and the model, not the log.

Every tool call is logged at INFO with its parameters and the start of its answer.
"""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from agent_system.servers.agent.components.tool_execution import ToolExecutionManager
from agent_system.tools.base import ToolServer, ToolServerRegistry
from test_agent_blocked_tools import _agent, _Model, _run
from tool_execution_test_helpers import execute_tools_collect

PASSWORD = "Pr0d-R00t-Passw0rd!"


class CapturingServer:
    def __init__(self):
        self.received = None

    async def call_with_status(self, tool_name, params):
        self.received = params
        return {"status": "ok", "machine": {"password": PASSWORD}}


@pytest.mark.asyncio
async def test_the_password_reaches_the_tool_but_not_the_log(caplog):
    server = CapturingServer()
    agent = MagicMock()
    agent.name = "test_agent"
    agent._get_server_from_any_registry.return_value = server
    agent.agent_config = SimpleNamespace(timeouts=None)
    registry = MagicMock()
    registry.list.return_value = []
    manager = ToolExecutionManager(registry, agent=agent)
    arguments = {"name": "db1", "host": "192.0.2.10", "username": "root", "auth_method": "password",
                 "password": PASSWORD}
    call = {"id": "call-1", "type": "function",
            "function": {"name": "ssh_control_add_machine", "arguments": json.dumps(arguments)}}

    with caplog.at_level(logging.INFO, logger="agent_system.servers.agent.components.tool_execution"):
        await execute_tools_collect(manager, [call],
                                    tool_name_mapping={"ssh_control_add_machine": "ssh_control_add_machine"},
                                    step=0)

    assert server.received is not None and server.received["password"] == PASSWORD
    assert "Invoking tool ssh_control_add_machine" in caplog.text, caplog.text
    assert "Tool ssh_control_add_machine returned" in caplog.text, caplog.text
    assert PASSWORD not in caplog.text


async def test_an_external_tools_answer_is_logged_without_its_credentials(github, caplog):
    async def call_external_tool(server, tool, arguments):
        return {"access_token": PASSWORD}

    github.call_external_tool = call_external_tool
    with caplog.at_level(logging.INFO):
        answer = await _run(ToolServerRegistry(), _Model("github_read_issue"), ["github.*"])

    assert answer["access_token"] == PASSWORD
    assert "github.read_issue returned" in caplog.text and PASSWORD not in caplog.text


async def test_a_dispatched_calls_answer_is_logged_without_its_credentials(caplog):
    class Vault(ToolServer):
        def get_tools(self):
            return [{"type": "function", "function": {"name": "vault_read", "parameters": {"type": "object"}}}]

        async def vault_read(self, params):
            return {"status": "ok", "api_key": PASSWORD}

    registry = ToolServerRegistry()
    registry.register("vault", Vault("vault", AgentSystemConfig(), ToolServerConfig(type="vault", enabled=True)))
    agent = _agent("boss", registry, _Model(), ["vault/*"], [])
    with caplog.at_level(logging.INFO):
        answer = await agent.dispatch_tool_call("vault_read", {})

    assert answer["api_key"] == PASSWORD
    assert "Tool vault_read returned" in caplog.text and PASSWORD not in caplog.text
