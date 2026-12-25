"""`agent-cli run`: the session-store commands need no runtime, and every other
way out shuts it down exactly once.

The listing and the archive commands need the session store alone: started for
them, the system took most of a minute, and a server that kept it from starting
hid the sessions.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent_system.cli_utils.cli_parser import main_parser
from agent_system.cli_utils.commands import run
from agent_system.config.models import AgentSystemConfig


@pytest.fixture
def steps(monkeypatch):
    """run_agent_command with its steps recorded instead of taken."""
    calls: list[str] = []

    def start(config):
        calls.append("start")
        return SimpleNamespace(session_manager=None, runtime=None), SimpleNamespace(list=lambda: []), None

    def step(name):
        async def taken(*args):
            calls.append(name)
        return taken

    monkeypatch.setattr(run, "setup_cli_logging", lambda config, verbose: None)
    monkeypatch.setattr(run, "start_system", start)
    monkeypatch.setattr(run, "initialize_tools", step("tools up"))
    monkeypatch.setattr(run, "init_batch_system", step("batch up"))
    monkeypatch.setattr(run, "shutdown_batch_system", step("batch down"))
    monkeypatch.setattr(run, "shutdown_tools", step("tools down"))
    return calls


UP_AND_DOWN = ["start", "tools up", "batch up", "batch down", "tools down"]


def _run(*argv):
    args = main_parser()[0].parse_args(["run", *argv])
    run.run_agent_command(args, AgentSystemConfig(default_agent="broken"), None, lambda line: None)


@pytest.mark.parametrize("argv, answer", [
    (["--list-sessions", "5"], "No sessions for user 'cli_user'"),
    (["--list-archived"], "No archived sessions for cli_user"),
    (["--archive-sessions", "9"], "Archived 0 conversation(s)"),
])
def test_a_store_command_starts_nothing(steps, monkeypatch, tmp_path, capsys, argv, answer):
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path / "sessions"))
    monkeypatch.setattr("agent_system.runtime.Runtime", lambda config: SimpleNamespace(describe=lambda name: None))

    _run(*argv)

    assert answer in capsys.readouterr().out
    assert steps == []


def test_without_a_default_agent_the_run_takes_the_server_basic_agent(steps, monkeypatch):
    def build(entry_name, *args):
        steps.append(entry_name)
        raise SystemExit(1)

    monkeypatch.setattr(run, "build_entry_agent", build)
    config = SimpleNamespace(default_agent=None, llm_system=None,
                             plugins=SimpleNamespace(servers={"basic_agent": SimpleNamespace(enabled=True)}))
    with pytest.raises(SystemExit):
        run.run_agent_command(main_parser()[0].parse_args(["run", "do it"]), config, None, lambda line: None)
    assert "basic_agent" in steps


def test_an_agent_that_cannot_be_built_still_shuts_the_runtime_down(steps, monkeypatch):
    def build(*args, **kwargs):
        raise SystemExit(1)

    monkeypatch.setattr(run, "build_entry_agent", build)
    with pytest.raises(SystemExit):
        _run("do it")
    assert steps == UP_AND_DOWN


def test_a_run_shuts_the_runtime_down_once(steps, monkeypatch):
    async def choice(*args, **kwargs):
        return run.LLMChoice()

    monkeypatch.setattr(run, "build_entry_agent", lambda *args: SimpleNamespace())
    monkeypatch.setattr(run, "choose_llm", choice)
    monkeypatch.setattr(run, "run_in_session", lambda *args: None)
    _run("do it")
    assert steps == UP_AND_DOWN
