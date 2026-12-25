"""A Ctrl-C is the user stopping the run (core/session_presence/), in agent-cli and agent-run.

The session is let go marked, so input that came in meanwhile does not start it
again by itself; what the run had is saved; and the process ends with 130, not
with a traceback. Drives the real main() on a real Agent -- only the LLM, the
bootstrap and the start of a woken run are replaced -- through the ways a
Ctrl-C lands:

* inside the run's own frames: the run lets go of its hold before the CLI
  hears of the stop;
* out of the event loop, which is where it lands while the model answers: the
  run is still pending then and has to be unwound;
* in chat, where the session stays held after the turn and the prompt's wake
  watcher asks whether input waits.

Either way the stop is noted where the Ctrl-C is caught, and the order in which
the holds let go does not matter.
"""
from __future__ import annotations

import asyncio
import json
import signal
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import agent_system.agent_cli as agent_cli
import agent_system.agent_run as agent_run
from agent_system.cli_utils.commands import run as run_cmd
from agent_system.cli_utils.event_loop import close_cli_loop
from agent_system.config.models import (
    AgentConfig,
    AgentSystemConfig,
    LLMModelConfig,
    LLMProfile,
    LLMSystemConfig,
    PluginsConfig,
    SessionPresenceConfig,
    ToolServerConfig,
)
from agent_system.core import session_presence as sp
from agent_system.servers.agent.server import Agent
from agent_system.services.initialization_service import InitializationService
from agent_system.services.session_manager import SessionManager
from agent_system.services.session_service import SessionService
from agent_system.tools.base import ToolServerRegistry

USER = "cli_user"


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path))
    agent_server = ToolServerConfig(type="agent", enabled=True, agent_config=AgentConfig(max_steps=3))
    config = AgentSystemConfig(
        llm_system=LLMSystemConfig(
            models={"m": LLMModelConfig(provider="openai", model="m", api_key="fake-key")},
            profiles={"normal": LLMProfile(model_ref="m")},
            default_profile="normal"),
        session_presence=SessionPresenceConfig(enabled=True))
    config.plugins = PluginsConfig(servers={"test_agent": agent_server})
    config.default_agent = "test_agent"

    manager = SessionManager(storage_path=str(tmp_path))
    service = SessionService(manager)
    agent = Agent("test_agent", config, agent_server, ToolServerRegistry(), session_service=service)
    llm = AsyncMock()
    llm.supports_streaming = lambda: False
    agent.llm = llm

    registry = ToolServerRegistry()
    registry.register("test_agent", agent)   # agent-run takes it from here, agent-cli from entry_agent below

    def initialize_for_cli(self):
        return registry, service

    async def nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(agent_cli, "load_settings", lambda path=None: config)
    monkeypatch.setattr(run_cmd, "setup_role_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(InitializationService, "initialize_for_cli", initialize_for_cli)
    monkeypatch.setattr(InitializationService, "session_manager", property(lambda self: manager))
    for name in ("initialize_tools", "init_batch_system", "shutdown_tools", "shutdown_batch_system"):
        monkeypatch.setattr(run_cmd, name, nothing)
    monkeypatch.setattr(run_cmd, "entry_agent", lambda *args, **kwargs: agent)
    monkeypatch.setattr(agent_run, "load_settings", lambda path=None: config)
    for name in ("init_batch_system", "shutdown_tools", "shutdown_batch_system"):
        monkeypatch.setattr(agent_run, name, nothing)
    woken = []
    monkeypatch.setattr(sp.presence, "spawn_wake", lambda session_id, user_id, depth: woken.append(session_id) or (0, 0.0))
    monkeypatch.setattr(sys, "argv", ["agent-cli", "--no-status", "run", "--session", "s1", "do it"])

    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(manager.create_session(user_id=USER, session_id="s1", agent_name="test_agent"))
    finally:
        loop.close()
    monkeypatch.setattr(sp.presence, "_stops", set())
    yield SimpleNamespace(llm=llm, woken=woken, presence=sp.presence_for(config), manager=manager, config=config)
    close_cli_loop()


@pytest.fixture(params=["agent-cli", "agent-run"])
def entry(request, cli, monkeypatch):
    """Both entry points on the same agent and store: ``entry(*options)`` runs one task in session s1."""
    def run(*options):
        if request.param == "agent-cli":
            monkeypatch.setattr(sys, "argv", ["agent-cli", "--no-status", "run", *options, "--session", "s1", "do it"])
            agent_cli.main()
        else:
            monkeypatch.setattr(sys, "argv", ["agent-run", "--no-status", *options, "--session", "s1", "do it"])
            agent_run.main()

    return run


def exit_code(main, *args):
    """What the process would leave with; "KeyboardInterrupt" for a traceback on the terminal."""
    try:
        main(*args)
    except SystemExit as left:
        return left.code or 0
    except KeyboardInterrupt:
        return "KeyboardInterrupt"
    return 0


async def ctrl_c_while_waiting():
    """The signal while the loop waits: it lands in no frame of the run."""
    asyncio.get_running_loop().call_soon(signal.raise_signal, signal.SIGINT)
    await asyncio.sleep(60)


def _record(cli):
    return json.loads(next(cli.presence.root.rglob("s1.json")).read_text(encoding="utf-8"))


def _stored_messages(cli):
    return [message.get("content") for message in _record(cli).get("messages") or []]


def _input_comes_in(cli):
    assert cli.presence.notify("s1", USER)[0] == "delivered_next_step", "fixture: the run does not hold it"


@pytest.mark.parametrize("raw", [False, True])
def test_a_ctrl_c_inside_the_run_leaves_the_session_marked(cli, monkeypatch, raw):
    def step(self, session_id, request_id):   # the run's own frames, before its LLM call
        _input_comes_in(cli)
        raise KeyboardInterrupt

    monkeypatch.setattr(Agent, "_presence_step", step)
    if raw:
        monkeypatch.setattr(sys, "argv", sys.argv[:1] + ["--raw"] + sys.argv[1:])
    assert exit_code(agent_cli.main) == 130

    assert cli.woken == []
    assert cli.presence.notify("s1", USER)[0] == "queued"


def test_a_ctrl_c_while_the_model_answers_unwinds_the_run_and_saves_it(cli, entry):
    async def chat_tools(messages, tools, **kwargs):
        _input_comes_in(cli)
        await ctrl_c_while_waiting()

    cli.llm.chat_tools = chat_tools
    assert exit_code(entry) == 130

    assert "do it" in _stored_messages(cli), "what the stopped run had is lost"
    assert cli.woken == []
    assert cli.presence.notify("s1", USER)[0] == "queued"


def test_a_run_cut_off_after_a_step_is_continued_on_its_model(cli, entry, monkeypatch):
    """The checkpoint after a step names the model chosen for this run: a stopped or killed run gets no later save."""
    cli.config.llm_system.profiles["fast"] = LLMProfile(model_ref="m")
    monkeypatch.setattr("agent_system.llm.factory.create_llm_from_profile", lambda *args, **kwargs: cli.llm)
    records = []

    async def chat_tools(messages, tools, **kwargs):
        records.append(_record(cli))
        if len(records) == 1:
            return {"assistant": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "nothing__here", "arguments": "{}"}}]}}
        return {"assistant": {"role": "assistant", "content": "done"}}

    cli.llm.chat_tools = chat_tools
    assert exit_code(entry, "--llm", "fast") == 0

    assert len(records) == 2, "fixture: the run took no step"
    assert records[1].get("llm_profile_override") == "fast"


def test_a_stopped_run_with_raw_output_still_prints_its_result(cli, monkeypatch, capsys):
    async def chat_tools(messages, tools, **kwargs):
        await ctrl_c_while_waiting()

    cli.llm.chat_tools = chat_tools
    monkeypatch.setattr(sys, "argv", sys.argv[:1] + ["--raw"] + sys.argv[1:])
    assert exit_code(agent_cli.main) == 130

    assert json.loads(capsys.readouterr().out) == {"task": "do it", "calls": [], "cancelled": True}


def test_a_ctrl_c_between_the_runs_events_with_raw_output_leaves_the_session_marked(cli, monkeypatch):
    # The Ctrl-C lands in the frame that collects the events: the run is dropped
    # there and unwinds on the loop next, after the CLI's hold is gone.
    real = Agent.run_events
    asked = []

    async def chat_tools(messages, tools, **kwargs):
        _input_comes_in(cli)
        asked.append(True)
        return {"assistant": {"role": "assistant", "content": "done"}}

    async def collected_until_ctrl_c(self, *args, **kwargs):
        async for event in real(self, *args, **kwargs):
            yield event
            if asked:
                raise KeyboardInterrupt

    cli.llm.chat_tools = chat_tools
    monkeypatch.setattr(Agent, "run_events", collected_until_ctrl_c)
    monkeypatch.setattr(sys, "argv", sys.argv[:1] + ["--raw"] + sys.argv[1:])
    assert exit_code(agent_cli.main) == 130
    assert asked, "fixture: the run never asked its model"

    assert cli.woken == []
    assert cli.presence.notify("s1", USER)[0] == "queued"


def test_a_ctrl_c_in_a_chat_turn_leaves_the_session_marked(cli, monkeypatch):
    from agent_system.cli_utils import chat

    def step(self, session_id, request_id):   # the run's own frames: it lets go first
        _input_comes_in(cli)
        raise KeyboardInterrupt

    pending_at_the_prompt = []

    def prompt(*args, **kwargs):   # what the prompt's wake watcher would see, then leave
        pending_at_the_prompt.append(cli.presence.pending("s1", USER))
        raise EOFError

    monkeypatch.setattr(Agent, "_presence_step", step)
    monkeypatch.setattr(chat.prompt_input, "_read_input", prompt)
    monkeypatch.setattr(sys, "argv", ["agent-cli", "--no-status", "chat", "--session", "s1", "do it"])
    agent_cli.main()

    assert pending_at_the_prompt == [False]
    assert cli.woken == []
    assert cli.presence.notify("s1", USER)[0] == "queued"


def test_a_ctrl_c_while_the_session_loads_is_a_stop(cli, entry, monkeypatch):
    async def interrupted_load(self, agent, user_id, session_id):
        assert sp.SessionPresence(cli.presence.root).notify(session_id, user_id)[0] == "delivered_next_step"
        await ctrl_c_while_waiting()

    monkeypatch.setattr(SessionService, "load_and_restore_session", interrupted_load)
    assert exit_code(entry) == 130

    assert cli.woken == []
    assert cli.presence.notify("s1", USER)[0] == "queued"


def test_a_ctrl_c_before_the_turns_run_takes_the_session_is_a_stop(cli, monkeypatch):
    # The chat claims the turn before it starts: a stop before its run holds the
    # session is the turn's, not the business of the turn before.
    from agent_system.cli_utils import chat

    async def not_yet(self, task, **kwargs):
        _input_comes_in(cli)
        raise KeyboardInterrupt
        yield  # an async generator, as run_events is

    pending_at_the_prompt = []

    def prompt(*args, **kwargs):
        pending_at_the_prompt.append(cli.presence.pending("s1", USER))
        raise EOFError

    monkeypatch.setattr(Agent, "run_events", not_yet)
    monkeypatch.setattr(chat.prompt_input, "_read_input", prompt)
    monkeypatch.setattr(sys, "argv", ["agent-cli", "--no-status", "chat", "--session", "s1", "do it"])
    agent_cli.main()

    assert pending_at_the_prompt == [False]
    assert cli.woken == []
    assert cli.presence.notify("s1", USER)[0] == "queued"


def test_a_chat_turn_is_named_before_it_starts(cli, monkeypatch):
    # So that a Ctrl-C before its start event can stop it too.
    from agent_system.cli_utils import chat

    real, named = Agent.run_events, []

    async def recorded(self, task, request_id=None, **kwargs):
        named.append(request_id)
        async for event in real(self, task, request_id=request_id, **kwargs):
            yield event

    async def chat_tools(messages, tools, **kwargs):
        return {"assistant": {"role": "assistant", "content": "done"}}

    cli.llm.chat_tools = chat_tools
    monkeypatch.setattr(Agent, "run_events", recorded)
    monkeypatch.setattr(chat.prompt_input, "_read_input", lambda *args, **kwargs: (_ for _ in ()).throw(EOFError()))
    monkeypatch.setattr(sys, "argv", ["agent-cli", "--no-status", "chat", "--session", "s1", "do it"])
    agent_cli.main()

    assert len(named) == 1 and named[0], f"the turn started without a name: {named}"


def test_a_chat_that_ends_after_a_normal_turn_is_woken_by_input_that_came_meanwhile(cli, monkeypatch):
    from agent_system.cli_utils import chat

    async def chat_tools(messages, tools, **kwargs):
        _input_comes_in(cli)
        return {"assistant": {"role": "assistant", "content": "done"}}

    cli.llm.chat_tools = chat_tools
    monkeypatch.setattr(chat.prompt_input, "_read_input", lambda *args, **kwargs: (_ for _ in ()).throw(EOFError()))
    monkeypatch.setattr(sys, "argv", ["agent-cli", "--no-status", "chat", "--session", "s1", "do it"])
    agent_cli.main()

    assert cli.woken == ["s1"]


def test_a_run_that_ends_normally_is_woken_by_input_that_came_meanwhile(cli):
    async def chat_tools(messages, tools, **kwargs):
        _input_comes_in(cli)
        return {"assistant": {"role": "assistant", "content": "done"}}

    cli.llm.chat_tools = chat_tools
    agent_cli.main()

    assert cli.woken == ["s1"]


def test_a_second_ctrl_c_while_the_run_unwinds_is_no_error(cli, entry):
    tasks = set()

    async def chat_tools(messages, tools, **kwargs):
        tasks.update(asyncio.all_tasks())
        try:
            await ctrl_c_while_waiting()
        except asyncio.CancelledError:
            asyncio.get_running_loop().call_soon(signal.raise_signal, signal.SIGINT)
            await asyncio.sleep(0.2)
            raise

    cli.llm.chat_tools = chat_tools
    assert exit_code(entry) == 130

    # what asyncio prints with its traceback once the task goes: "Task exception was never retrieved"
    assert tasks and [task for task in tasks if task._log_traceback] == []
    assert "do it" in _stored_messages(cli)


@pytest.mark.parametrize("ctrl_c, code", [(False, 0), (True, 130)])
def test_the_tool_servers_are_shut_down_whatever_becomes_of_the_batch_system(cli, entry, monkeypatch, ctrl_c, code):
    """Or a terminal's processes and the stdio children outlive the command."""
    ended = []

    async def shutdown_batch_system():
        if ctrl_c:
            await ctrl_c_while_waiting()
        raise RuntimeError("the queue is gone")

    async def shutdown_tools():
        await asyncio.sleep(0)   # it works
        ended.append("tools")

    async def chat_tools(messages, tools, **kwargs):
        return {"assistant": {"role": "assistant", "content": "done"}}

    cli.llm.chat_tools = chat_tools
    for module in (run_cmd, agent_run):
        monkeypatch.setattr(module, "shutdown_batch_system", shutdown_batch_system)
        monkeypatch.setattr(module, "shutdown_tools", shutdown_tools)

    assert exit_code(entry) == code
    assert ended == ["tools"]


@pytest.mark.parametrize("main, argv", [
    (agent_cli.main, ["agent-cli", "--raw", "run", "--session", "s1", "do it"]),
    (agent_run.main, ["agent-run", "--no-status", "--session", "s1", "do it"]),
])
def test_a_ctrl_c_in_the_save_after_the_run_does_not_cost_the_answer(cli, monkeypatch, capsys, main, argv):
    real = SessionService.save_session

    async def interrupted(self, *args, **kwargs):
        if "title" in kwargs:   # the save after the run; the run's own name no title
            await ctrl_c_while_waiting()
        return await real(self, *args, **kwargs)

    async def chat_tools(messages, tools, **kwargs):
        return {"assistant": {"role": "assistant", "content": "the answer"}}

    cli.llm.chat_tools = chat_tools
    monkeypatch.setattr(SessionService, "save_session", interrupted)
    monkeypatch.setattr(sys, "argv", argv)

    assert exit_code(main) == 130
    assert "the answer" in capsys.readouterr().out
