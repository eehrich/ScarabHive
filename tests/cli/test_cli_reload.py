"""`agent-cli reload` prints the server's report: what was taken over, what waits for a restart, what failed."""
from __future__ import annotations

import functools
from types import SimpleNamespace

import httpx
import pytest

from agent_system.cli_utils.commands.reload import run_reload_command
from agent_system.config.models import AgentSystemConfig

REPORT = {"refreshed": [], "unchanged": ["live"], "unsupported": [], "errors": [], "not_in_config": []}


@pytest.fixture
def printed(monkeypatch, capsys):
    """The command's text output for a server that answers with this report."""
    client = httpx.AsyncClient

    def run(**report) -> str:
        answer = httpx.MockTransport(lambda request: httpx.Response(200, json={"status": "ok", "report": REPORT | report}))
        monkeypatch.setattr(httpx, "AsyncClient", functools.partial(client, transport=answer))
        run_reload_command(SimpleNamespace(reload_url="http://server", reload_api_key="k", timeout=5, out_format="table"),
                           AgentSystemConfig())
        return capsys.readouterr().out

    return run


def test_what_waits_for_a_restart_is_printed(printed):
    out = printed(auth="changed on disk: takes effect on a restart", restart=["logging.level", "server added: new"],
                  not_in_config=["gone"])

    waiting = out[out.index("restart:"):]
    assert all(part in waiting for part in ("auth", "logging.level", "server added: new", "gone")), out


def test_a_reload_that_took_everything_over_names_no_restart(printed):
    assert "restart:" not in printed()
