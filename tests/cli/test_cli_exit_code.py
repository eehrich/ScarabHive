"""agent-cli run: a run that failed exits 1, a run that answered exits 0.

A cover batch read agent-cli's exit code and counted four runs that died on an
HTTP 413 ("Agent execution failed") as done: the CLI printed the error and
exited 0. Drives the real main() on a real Agent with the harness of
test_cli_ctrl_c_is_a_stop; only the LLM call is replaced.
"""
from __future__ import annotations

import sys

import pytest

import agent_system.agent_cli as agent_cli
import agent_system.agent_run as agent_run
from agent_system.cli_utils.commands import run as run_cmd
from agent_system.config.models import AgentConfig, ToolServerConfig
from agent_system.servers.agent.server import Agent
from agent_system.services.session_manager import SessionManager
from agent_system.services.session_service import SessionService
from agent_system.services.session_store import SessionStore
from agent_system.tools.base import ToolServerRegistry
from test_cli_ctrl_c_is_a_stop import USER, cli, entry, exit_code  # noqa: F401 - the harness


@pytest.mark.parametrize("raw", [False, True])
def test_a_run_whose_llm_call_fails_exits_1(cli, monkeypatch, raw):
    async def chat_tools(messages, tools, **kwargs):
        raise RuntimeError("HTTP 413: Request body exceeds the provider maximum size")

    cli.llm.chat_tools = chat_tools
    if raw:
        monkeypatch.setattr(sys, "argv", sys.argv[:1] + ["--raw"] + sys.argv[1:])

    with pytest.raises(SystemExit) as exited:
        agent_cli.main()

    assert exited.value.code == 1


@pytest.mark.parametrize("raw", [False, True])
def test_a_run_that_answers_exits_0(cli, monkeypatch, raw):
    async def chat_tools(messages, tools, **kwargs):
        return {"assistant": {"role": "assistant", "content": "done"}}

    cli.llm.chat_tools = chat_tools
    if raw:
        monkeypatch.setattr(sys, "argv", sys.argv[:1] + ["--raw"] + sys.argv[1:])

    try:
        agent_cli.main()
    except SystemExit as exited:
        assert exited.code in (0, None), f"a run that answered exited {exited.code}"


def test_agent_run_names_an_error_that_came_beside_the_answer(cli, monkeypatch, capsys):
    """Exit 1 after a printed answer: the reason has to be somewhere, and the run raised it past its events."""
    real = Agent.run_events

    async def chat_tools(messages, tools, **kwargs):
        return {"assistant": {"role": "assistant", "content": "the answer"}}

    async def fails_after_the_answer(self, *args, **kwargs):
        async for event in real(self, *args, **kwargs):
            yield event
        raise RuntimeError("the save of the result failed")

    cli.llm.chat_tools = chat_tools
    monkeypatch.setattr(Agent, "run_events", fails_after_the_answer)
    monkeypatch.setattr(sys, "argv", ["agent-run", "--no-status", "--session", "s1", "do it"])

    with pytest.raises(SystemExit) as exited:
        agent_run.main()

    assert exited.value.code == 1
    captured = capsys.readouterr()
    assert "the answer" in captured.out
    assert "the save of the result failed" in captured.err


@pytest.mark.parametrize("main, name", [(agent_cli.main, "agent-cli"), (agent_run.main, "agent-run")])
def test_sessions_that_cannot_be_read_exit_1(cli, monkeypatch, capsys, main, name):
    async def unreadable(self, user_id):
        raise OSError("the index is locked")

    monkeypatch.setattr(SessionManager, "list_root_sessions", unreadable)
    monkeypatch.setattr(sys, "argv", [name, "--list-sessions"])

    with pytest.raises(SystemExit) as exited:
        main()

    assert exited.value.code == 1
    assert "the index is locked" in capsys.readouterr().err


class _TopicPicker(Agent):
    """An agent that is no chat: its task is a parameter, and left empty it picks one itself."""

    async def run_events(self, task, request_id=None, session_id=None, **kwargs):
        yield {"type": "start", "task": task, "request_id": request_id, "session_id": session_id}
        yield {"type": "final", "summary": f"topic: {task.strip() or 'its own pick'}", "request_id": request_id}
        yield {"type": "end"}


@pytest.mark.parametrize("main, argv", [
    (agent_cli.main, ["agent-cli", "run", "--agent", "picker", ""]),
    (agent_cli.main, ["agent-cli", "run", "picker", ""]),
    (agent_run.main, ["agent-run", "--agent", "picker", " "]),
])
def test_a_named_agent_makes_what_it_will_of_an_empty_task(cli, monkeypatch, capsys, main, argv):
    server = ToolServerConfig(type="agent", enabled=True, agent_config=AgentConfig())
    cli.config.plugins.servers["picker"] = server
    picker = _TopicPicker("picker", cli.config, server, ToolServerRegistry(),
                          session_service=SessionService(cli.manager))

    async def create_agent(config, registry, name, session_service=None):
        return {"picker": picker}[name]

    monkeypatch.setattr(run_cmd, "entry_agent", lambda name, *args: {"picker": picker}[name])
    monkeypatch.setattr(agent_run, "create_agent", create_agent)
    monkeypatch.setattr(sys, "argv", argv)

    assert exit_code(main) == 0
    assert "topic: its own pick" in capsys.readouterr().out


def test_an_empty_request_to_no_agent_is_refused_by_agent_run(cli, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["agent-run", " "])

    assert exit_code(agent_run.main) == 2
    assert "'request'" in capsys.readouterr().err


def _answers_and_then(cli, step):
    """The model answers; *step* happens before the run and the entry point save."""
    async def chat_tools(messages, tools, **kwargs):
        await step()
        return {"assistant": {"role": "assistant", "content": "the answer"}}

    cli.llm.chat_tools = chat_tools


def test_a_session_that_cannot_be_saved_is_said_and_exits_1(cli, entry, monkeypatch, capsys):
    """The answer stands, but `--session` will not continue it."""
    async def disk_full(self, path, session_data, **kwargs):
        raise OSError(28, "No space left on device")

    async def fills_up():
        monkeypatch.setattr(SessionStore, "_write_session_file", disk_full)

    _answers_and_then(cli, fills_up)
    assert exit_code(entry) == 1

    captured = capsys.readouterr()
    assert "the answer" in captured.out
    assert "Failed to save session" in captured.err


def test_a_session_deleted_while_its_run_went_on_is_no_failed_save(cli, entry, capsys):
    async def deleted():
        await cli.manager.delete_session(USER, "s1")

    _answers_and_then(cli, deleted)

    assert exit_code(entry) == 0
    assert "Failed to save" not in capsys.readouterr().err
