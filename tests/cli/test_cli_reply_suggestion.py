"""agent-cli offers the reply the agent suggested (agent_config.reply_suggestion) at the next prompt.

The chat loop runs for real on a real Agent (the harness of test_cli_ctrl_c_is_a_stop); the editor is
stood in for at the REPL, and the real one is driven by keystrokes over a pipe for Tab.
"""
from __future__ import annotations

import builtins
import sys

import pytest

import agent_system.agent_cli as agent_cli
from agent_system.cli_utils.chat.prompt_input import _build_prompt_editor
from agent_system.cli_utils.commands import run as run_cmd
from agent_system.servers.agent.server import Agent
from test_cli_chat import pt_prompt  # noqa: F401 - the real prompt over a pipe
from test_cli_ctrl_c_is_a_stop import cli  # noqa: F401 - the harness fixture

TAGGED = "Done. Shall I push?\n<suggested_reply>yes, push</suggested_reply>"


class _Editor:
    """The REPL's editor, with the suggestion each prompt was asked with."""

    def __init__(self):
        self.suggestion = None
        self.offered = []

    def read(self, prompt):
        self.offered.append(self.suggestion)
        if len(self.offered) == 1:
            return "and then?"   # a second turn: the suggestion is answered
        raise EOFError

    def read_continuation(self, prompt):
        raise EOFError

    def remember(self, text):
        pass

    def remember_command(self, text):
        pass

    def app(self):
        return None

    def typed_text(self):
        return ""


def _end_of_input(prompt=""):
    raise EOFError


def _chat(cli, monkeypatch, answers, editor, suggests=True):
    """The real chat loop on *answers*, one per turn; *editor* None: not a terminal, no editor."""
    from agent_system.cli_utils import chat

    answers = iter(answers)

    async def chat_tools(messages, tools, **kwargs):
        return {"assistant": {"role": "assistant", "content": next(answers)}}

    cli.llm.chat_tools = chat_tools
    run_cmd.entry_agent().agent_config.reply_suggestion = suggests
    if editor is not None:
        monkeypatch.setattr(chat.prompt_input, "_build_prompt_editor", lambda *a, **k: editor)
        monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys, "argv", ["agent-cli", "--no-status", "chat", "--session", "s1", "do it"])
    agent_cli.main()


@pytest.mark.parametrize("suggests", [True, False])
def test_the_next_prompt_offers_the_reply_of_the_last_answer_only(cli, monkeypatch, suggests):
    editor = _Editor()
    _chat(cli, monkeypatch, [TAGGED, "Pushed."], editor, suggests)

    assert editor.offered == (["yes, push", None] if suggests else [None, None])


def test_a_cancelled_turn_leaves_no_suggestion_of_the_answer_before(cli, monkeypatch):
    """The turn took the suggestion up (it is what was sent): stopped, its prompt offers nothing, as in the web chat."""
    real, steps = Agent._presence_step, []

    def step(self, session_id, request_id):   # the second turn is stopped in its own frames
        steps.append(request_id)
        if len({*steps}) > 1:
            raise KeyboardInterrupt
        return real(self, session_id, request_id)

    monkeypatch.setattr(Agent, "_presence_step", step)
    editor = _Editor()
    _chat(cli, monkeypatch, [TAGGED, "never"], editor)

    assert editor.offered == ["yes, push", None]


def test_an_answer_is_not_reported_missing_without_an_editor(cli, monkeypatch, capsys):
    monkeypatch.setattr(builtins, "input", _end_of_input)
    _chat(cli, monkeypatch, [TAGGED], None)

    out = capsys.readouterr().out
    assert "Done. Shall I push?" in out, "fixture: no answer shown"
    assert "(no answer returned)" not in out


def test_an_empty_answer_is_still_reported_with_an_editor(cli, monkeypatch, capsys):
    from agent_system.cli_utils.chat import turn

    # A turn that ended without an answer and without an error (the agent asks an empty answer
    # again, so a real one ends with an error first).
    monkeypatch.setattr(turn, "_execute_turn", lambda *args: {"summary": "", "errors": [], "usage": {}})
    _chat(cli, monkeypatch, [], _Editor())

    assert "(no answer returned)" in capsys.readouterr().out


def test_tab_takes_the_suggestion_into_an_empty_line(pt_prompt):  # noqa: F811
    editor = _build_prompt_editor([])
    assert editor is not None, "no prompt_toolkit editor -- test is vacuous"
    editor.suggestion = "yes, push"

    pt_prompt.send_text("\t\n")
    assert editor.read("> ") == "yes, push"


def test_tab_leaves_a_typed_line_alone(pt_prompt):  # noqa: F811
    editor = _build_prompt_editor([])
    editor.suggestion = "yes, push"

    pt_prompt.send_text("no\t\n")
    assert "yes, push" not in editor.read("> ")


def test_the_suggestion_goes_with_its_session_and_leaves_no_placeholder(pt_prompt):  # noqa: F811
    editor = _build_prompt_editor([])
    editor.suggestion = "yes, push"
    pt_prompt.send_text("x\n")
    editor.read("> ")

    editor.suggestion = None
    pt_prompt.send_text("y\n")
    editor.read("> ")
    assert not editor._session.placeholder, "the old suggestion still stood in the line"

    editor.suggestion = "yes, push"
    editor.reseed([])
    assert editor.suggestion is None
