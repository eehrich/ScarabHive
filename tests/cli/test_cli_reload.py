"""`agent-cli reload` prints the server's report -- what was taken over, what waits for a restart, what failed -- and
every other answer as an error a script can read."""
from __future__ import annotations

import functools
import json
from types import SimpleNamespace

import httpx
import pytest

from agent_system.cli_utils.commands.reload import run_reload_command
from agent_system.config.models import AgentSystemConfig

REPORT = {"refreshed": [], "unchanged": ["live"], "unsupported": [], "errors": [], "not_in_config": []}


@pytest.fixture
def ask(monkeypatch, capsys):
    """What the command prints for a server that gives this answer (or fails with it), and its exit code."""
    client = httpx.AsyncClient

    def run(answer, out_format="table"):
        def server(request):
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(httpx, "AsyncClient", functools.partial(client, transport=httpx.MockTransport(server)))
        args = SimpleNamespace(reload_url="http://server", reload_api_key="k", timeout=5, out_format=out_format)
        code = 0
        try:
            run_reload_command(args, AgentSystemConfig())
        except SystemExit as end:
            code = end.code
        return capsys.readouterr().out, code

    return run


@pytest.fixture
def printed(ask):
    """The command's text output for a server that answers with this report."""
    return lambda **report: ask(_report(**report))[0]


def _report(**report):
    return httpx.Response(200, json={"status": "ok", "report": REPORT | report})


def test_what_waits_for_a_restart_is_printed(printed):
    out = printed(auth="changed on disk: takes effect on a restart", restart=["logging.level", "server added: new"],
                  not_in_config=["gone"])

    waiting = out[out.index("restart:"):]
    assert all(part in waiting for part in ("auth", "logging.level", "server added: new", "gone")), out


def test_a_reload_that_took_everything_over_names_no_restart(printed):
    assert "restart:" not in printed()


def test_a_changed_setting_shows_its_values_and_a_changed_list_that_it_changed(printed):
    out = printed(refreshed=[{"server": "coder", "changes": {
        "max_steps": {"old": 5, "new": 9}, "budget": {"old": 5, "new": None}, "tools": {"changed": True}}}])

    assert "max_steps: 5 -> 9" in out and "budget: 5 -> None" in out
    assert "tools: changed" in out


@pytest.mark.parametrize("out_format", ["table", "json"])
def test_a_server_that_did_not_refresh_makes_it_a_failure(ask, out_format):
    out, code = ask(_report(errors=[{"server": "coder", "error": "no such profile"}]), out_format)

    assert code == 1 and "no such profile" in out


@pytest.mark.parametrize("answer", [
    httpx.Response(200, text="<html>Sign in</html>"),
    httpx.Response(200),
    httpx.Response(200, json=[1]),
    httpx.Response(200, json={"status": "ok"}),
    httpx.Response(200, json={"report": None}),
], ids=["a sign-in page", "nothing", "a list", "another service", "no report"])
def test_a_200_that_is_no_report_is_an_error(ask, answer):
    out, code = ask(answer)

    assert code == 1
    assert "no reload report" in json.loads(out)["error"]


@pytest.mark.parametrize("failure, said", [
    (httpx.ReadTimeout(""), "ReadTimeout"), (httpx.ReadError("reset by peer"), "reset by peer"),
    (httpx.ConnectError(""), "cannot connect to server"),
])
def test_a_request_that_fails_says_how(ask, failure, said):
    out, code = ask(failure)

    assert code == 1 and json.loads(out)["error"] == said


@pytest.mark.parametrize("status, said", [(403, "auth failed"), (500, "HTTP 500"), (302, "HTTP 302")])
def test_another_status_is_an_error(ask, status, said):
    out, code = ask(httpx.Response(status, text="what the server said"))

    assert code == 1 and said in json.loads(out)["error"]
