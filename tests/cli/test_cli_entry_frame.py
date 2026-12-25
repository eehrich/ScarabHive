"""The frame agent-cli and agent-run share (cli_utils.agent_runner.run_as_local_operator).

What holds around every command, whichever it is: text reaches a pipe whole, a
reader that leaves early is no crash, the event loop ends before the
interpreter does, and a system that does not start says so in one line. Drives
both real main()s with the harness of test_cli_ctrl_c_is_a_stop.
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import os
import subprocess
import sys
from collections import deque

import pytest

import agent_system.agent_cli as agent_cli
import agent_system.agent_run as agent_run
from agent_system.auth.agent_access import agent_run_denial
from agent_system.cli_utils.commands import run as run_cmd
from agent_system.config import loader_log
from agent_system.config.models import AuthConfig
from agent_system.services.initialization_service import InitializationService
from test_cli_ctrl_c_is_a_stop import (  # noqa: F401 - the harness
    USER,
    _record,
    cli,
    ctrl_c_while_waiting,
    entry,
    exit_code,
)

ANSWER = "Fertig ✓ → 日本語"


def _answers(cli, text=ANSWER):
    async def chat_tools(messages, tools, **kwargs):
        return {"assistant": {"role": "assistant", "content": text}}

    cli.llm.chat_tools = chat_tools


def test_an_answer_outside_the_code_page_reaches_a_pipe(cli, entry, monkeypatch):
    """stdout as Windows opens it for `> out.txt`: cp1252, and strict."""
    pipe = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", pipe)
    _answers(cli)

    assert exit_code(entry) == 0
    assert ANSWER in pipe.buffer.getvalue().decode("utf-8")


@contextlib.contextmanager
def _reader_gone(monkeypatch):
    """stdout into a reader that is gone, as after `| head -1`. No fixture: capsys puts its own stdout back as the
    test begins."""
    read, write = os.pipe()
    os.close(read)
    stream = open(write, "w", encoding="utf-8")
    root = logging.getLogger()
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", stream)
        # A console handler that an earlier test left on its closed stream reports that on stderr.
        patch.setattr(root, "handlers", [handler for handler in root.handlers
                                         if not getattr(getattr(handler, "stream", None), "closed", False)])
        yield
    stream.close()   # the interpreter's own last flush: it must have somewhere to go


def test_a_run_whose_reader_left_ends_without_a_traceback(cli, entry, monkeypatch, capsys):
    _answers(cli)

    with _reader_gone(monkeypatch):
        assert exit_code(entry) == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err and "failed" not in err, err


@pytest.mark.parametrize("main, argv", [
    (agent_cli.main, ["agent-cli", "--raw", "run"]), (agent_run.main, ["agent-run", "--no-status"])])
def test_a_reader_that_left_does_not_cost_the_save(cli, monkeypatch, caplog, main, argv):
    _answers(cli, "word " * 20_000)   # more than stdout buffers: the print itself fails
    monkeypatch.setattr(sys, "argv", [*argv, "--session", "s1", "--session-title", "Named", "do it"])

    with _reader_gone(monkeypatch):
        assert exit_code(main) == 1
    assert _record(cli)["title"] == "Named"
    assert "Agent execution failed" not in caplog.text


@pytest.mark.parametrize("main, name", [(agent_cli.main, "agent-cli"), (agent_run.main, "agent-run")])
def test_a_listing_whose_reader_left_ends_quietly(cli, capsys, monkeypatch, main, name):
    """A short listing stays in the buffer: the pipe is found closed only as the command ends."""
    monkeypatch.setattr(sys, "argv", [name, "--list-sessions"])

    with _reader_gone(monkeypatch):
        assert exit_code(main) == 1
    assert capsys.readouterr().err == ""


def test_another_os_error_is_not_taken_for_a_reader_that_left(cli, monkeypatch, capsys):
    def broken(*args, **kwargs):
        raise OSError(22, "Invalid argument", "a?b")   # Windows' answer to a bad file name too

    monkeypatch.setattr(agent_cli, "load_settings", broken)

    with pytest.raises(OSError, match="Invalid argument"):
        agent_cli.main()
    assert capsys.readouterr().out == ""


def test_an_os_error_of_the_run_is_logged_as_its_failure(cli, monkeypatch, capsys, caplog):
    def locked(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(agent_run, "hold_session", locked)
    monkeypatch.setattr(sys, "argv", ["agent-run", "do it"])

    assert exit_code(agent_run.main) == 1
    assert "Agent execution failed" in caplog.text
    assert capsys.readouterr().out == ""


def test_a_background_job_can_still_save_when_the_run_is_over(cli, entry, tmp_path):
    """Cancelled at the interpreter's exit instead, no thread starts any more and the save fails."""
    saved, jobs, denials = tmp_path / "job.txt", [], []
    auth = AuthConfig(enabled=True, database_path=str(tmp_path / "users.db"))   # no account is the operator's

    async def job():
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.to_thread(saved.write_text, "the job's work", "utf-8")
            denials.append(agent_run_denial("admin", USER, auth))

    async def chat_tools(messages, tools, **kwargs):
        jobs.append(asyncio.create_task(job()))
        await asyncio.sleep(0)   # it works
        return {"assistant": {"role": "assistant", "content": "done"}}

    cli.llm.chat_tools = chat_tools
    assert exit_code(entry) == 0
    assert jobs, "fixture: no job was started"
    assert saved.exists(), "the job was left without a chance to save"
    assert denials == [None], "the job's user was not the local operator any more"


def test_a_ctrl_c_while_the_system_starts_ends_it_with_130(cli, entry, monkeypatch, capsys):
    def interrupted(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(InitializationService, "initialize_for_cli", interrupted)
    assert exit_code(entry) == 130
    assert "Traceback" not in capsys.readouterr().err


def test_a_ctrl_c_while_the_tools_connect_ends_that_before_it_shuts_them_down(cli, monkeypatch):
    """Left on the loop, the connecting would go on inside the shutdown and leave a server behind."""
    ended = []

    async def connecting(config):
        try:
            await ctrl_c_while_waiting()
        finally:
            ended.append("connecting")

    async def shutdown_tools():
        await asyncio.sleep(0)
        ended.append("shutdown")

    monkeypatch.setattr(run_cmd, "initialize_tools", connecting)
    monkeypatch.setattr(run_cmd, "shutdown_tools", shutdown_tools)
    assert exit_code(agent_cli.main) == 130
    assert ended == ["connecting", "shutdown"]


def test_a_system_that_does_not_start_is_one_line_and_exit_1(cli, entry, monkeypatch, capsys):
    """A run without tools and without its sessions would answer something else, with exit 0."""
    def broken(self):
        raise RuntimeError("plugin 'x' has no schema")

    async def chat_tools(messages, tools, **kwargs):
        raise AssertionError("the model was asked all the same")

    cli.llm.chat_tools = chat_tools
    monkeypatch.setattr(InitializationService, "initialize_for_cli", broken)

    assert exit_code(entry) == 1
    err = capsys.readouterr().err
    assert "plugin 'x' has no schema" in err and "Traceback" not in err, err


@pytest.fixture
def real_logging(cli, tmp_path, monkeypatch):
    """The CLI's own logging set-up with its file in the test's folder; every logger is put back after."""
    from agent_system.utils.logging import setup_role_logging

    root = logging.getLogger()
    handlers = root.handlers[:]
    levels = {name: logging.getLogger(name).level for name in (None, "uvicorn", "uvicorn.error", "uvicorn.access",
                                                              "httpcore", "httpx", "asyncio")}
    access = logging.getLogger("uvicorn.access")
    access_handlers, propagate = access.handlers[:], access.propagate
    cli.config.logging.file = str(tmp_path / "logs" / "agent.log")
    monkeypatch.setattr(run_cmd, "setup_role_logging", setup_role_logging)
    yield
    for handler in root.handlers[:]:
        if handler not in handlers:
            root.removeHandler(handler)
            if getattr(handler, "baseFilename", None):
                handler.close()
    root.handlers[:] = handlers
    access.handlers[:], access.propagate = access_handlers, propagate
    for name, level in levels.items():
        logging.getLogger(name).setLevel(level)


@pytest.mark.parametrize("flags", [["--raw"], ["--raw", "-v"]])
def test_raw_output_is_json_whatever_is_logged(cli, real_logging, monkeypatch, capsys, flags):
    async def chat_tools(messages, tools, **kwargs):
        logging.getLogger("agent_system.llm").warning("LLM fallback: normal -> fast")
        return {"assistant": {"role": "assistant", "content": "done"}}

    cli.llm.chat_tools = chat_tools
    # What the config loader reports is kept until the log is set up, and said in that moment.
    monkeypatch.setattr(loader_log, "_early", deque([loader_log.logger.makeRecord(
        loader_log.logger.name, logging.WARNING, __file__, 1, "a setting without effect", (), None)]))
    monkeypatch.setattr(sys, "argv", ["agent-cli", *flags, "--no-status", "run", "--session", "s1", "do it"])

    assert exit_code(agent_cli.main) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["summary"] == "done"
    assert "LLM fallback: normal -> fast" in captured.err and "a setting without effect" in captured.err


def test_a_command_that_runs_no_agent_does_not_load_the_agent_server():
    probe = ("import sys, agent_system.agent_cli; "
             "print('agent_system.servers.agent.server' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
