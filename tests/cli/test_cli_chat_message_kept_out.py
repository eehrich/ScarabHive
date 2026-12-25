"""agent-cli chat: a message that a Ctrl-C kept out of the session, and the /undo or /retry after it.

The last exchange of the session is then the one before: taken for the message's own it was cut, on disk too.
The real main() on a real Agent (the harness of test_cli_ctrl_c_is_a_stop), a stored session "s1".
"""
from __future__ import annotations

import json
import sys

import pytest

import agent_system.agent_cli as agent_cli
from agent_system.cli_utils import chat
from agent_system.cli_utils.commands import run as run_cmd
from agent_system.cli_utils.event_loop import get_cli_loop
from test_cli_ctrl_c_is_a_stop import USER, _input_comes_in, cli  # noqa: F401 - the harness fixture


def _ctrl_c():
    raise KeyboardInterrupt


def _drive(cli, monkeypatch, lines):  # noqa: F811
    """The chat on s1 over *lines* (a callable one is called for its line); what its model was asked."""
    asked = []

    async def chat_tools(messages, tools, **kwargs):
        asked.append(messages[-1].content)
        return {"assistant": {"role": "assistant", "content": f"answer to {asked[-1]}"}}

    def prompt(*args, **kwargs):
        if not lines:
            raise EOFError
        line = lines.pop(0)
        return line() if callable(line) else line

    cli.llm.chat_tools = chat_tools
    monkeypatch.setattr(chat.prompt_input, "_read_input", prompt)
    monkeypatch.setattr(sys, "argv", ["agent-cli", "--no-status", "chat", "--session", "s1"])
    agent_cli.main()
    return asked


def _stored(tmp_path):
    [path] = list(tmp_path.rglob("s1.json"))
    return [(m["role"], m["content"]) for m in json.loads(path.read_text(encoding="utf-8"))["messages"]]


def _while_the_turn_is_set_up(monkeypatch):
    """(the line that is cut short, the line after it)"""
    real = chat.typeahead._KeyReader

    def second():
        def cut(active):
            monkeypatch.setattr(chat.typeahead, "_KeyReader", real)
            raise KeyboardInterrupt

        monkeypatch.setattr(chat.typeahead, "_KeyReader", cut)
        return "second"

    return second, lambda line: line


def _while_the_run_waits_for_the_session(monkeypatch):
    """Another write holds it: an append from elsewhere, a compaction. Two Ctrl-C, the second forces."""
    tracker = run_cmd.entry_agent(None)._session_tracker

    def second():
        loop = get_cli_loop()
        assert loop.run_until_complete(tracker.acquire_session_lock("s1", "a-write", writer=True))
        loop.call_later(0.2, _ctrl_c)
        loop.call_later(0.4, _ctrl_c)
        return "second"

    def then(line):
        def released():
            get_cli_loop().run_until_complete(tracker.release_session_lock("s1", "a-write"))
            return line

        return released

    return second, then


@pytest.mark.parametrize("stopped", [_while_the_turn_is_set_up, _while_the_run_waits_for_the_session])
def test_undo_leaves_the_exchange_before_a_message_that_never_got_in(cli, tmp_path, monkeypatch, capsys, stopped):  # noqa: F811
    second, then = stopped(monkeypatch)

    assert _drive(cli, monkeypatch, ["first", second, then("/undo")]) == ["first"]

    out = capsys.readouterr()
    assert "Turn cancelled." in out.err, "fixture: the turn was not cut short"
    assert "never got into the session (second)" in out.out, out.out
    assert _stored(tmp_path) == [("user", "first"), ("assistant", "answer to first")]


@pytest.mark.parametrize("stopped", [_while_the_turn_is_set_up, _while_the_run_waits_for_the_session])
def test_retry_asks_the_message_that_never_got_in(cli, tmp_path, monkeypatch, stopped):  # noqa: F811
    second, then = stopped(monkeypatch)

    assert _drive(cli, monkeypatch, ["first", second, then("/retry")]) == ["first", "second"]

    assert _stored(tmp_path) == [("user", "first"), ("assistant", "answer to first"),
                                 ("user", "second"), ("assistant", "answer to second")]


def test_a_ctrl_c_while_the_turn_is_set_up_is_a_stop(cli, monkeypatch):  # noqa: F811
    """There is no run yet to note it for: input that came in meanwhile started the session again by itself."""
    pending = []

    def cut(active):
        _input_comes_in(cli)
        raise KeyboardInterrupt

    def then():
        pending.append(cli.presence.pending("s1", USER))
        return "/exit"

    monkeypatch.setattr(chat.typeahead, "_KeyReader", cut)
    _drive(cli, monkeypatch, ["first", then])

    assert pending == [False]
    assert cli.woken == []
    assert cli.presence.notify("s1", USER)[0] == "queued"
