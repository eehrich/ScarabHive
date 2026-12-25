"""status_lines: the status bus on a terminal while a run lasts -- the chat, agent-cli and agent-run."""
from __future__ import annotations

import asyncio
import sys

import pytest

import agent_system.agent_cli as agent_cli
import agent_system.agent_run as agent_run
from agent_system.cli_utils.common import status_lines
from agent_system.servers.agent.server import Agent
from agent_system.tools.status import StatusEvent, StatusPhase, status_bus
from test_cli_ctrl_c_is_a_stop import cli  # noqa: F401 - the harness fixture


def _event(message: str, phase: StatusPhase = StatusPhase.PROGRESS) -> StatusEvent:
    return StatusEvent(server="tool.x", request_id="r1", message=message, phase=phase)


async def test_the_last_event_is_written_and_the_bus_forgets_the_reader():
    written = []
    before = len(status_bus._queue_handlers)

    async with status_lines(True, lambda event: written.append(event.message)):
        assert len(status_bus._queue_handlers) == before + 1, "fixture: nothing reads the bus"
        await status_bus.publish(_event("first"))
        await asyncio.sleep(0)
        assert written == ["first"], "a line waits for the end of the run"
        await status_bus.publish(_event("second"))
        await status_bus.publish(_event("last", StatusPhase.END))   # queued, and the run is over

    assert written == ["first", "second", "last"]
    assert len(status_bus._queue_handlers) == before


async def test_a_run_that_fails_leaves_no_reader_behind():
    before = len(status_bus._queue_handlers)

    with pytest.raises(RuntimeError, match="the run"):
        async with status_lines(True, lambda event: None):
            raise RuntimeError("the run")

    assert len(status_bus._queue_handlers) == before


async def test_a_line_that_cannot_be_drawn_does_not_end_the_others():
    written = []

    def write(event):
        if event.message == "bad":
            raise ValueError("no such colour")
        written.append(event.message)

    async with status_lines(True, write):
        for message in ("bad", "good"):
            await status_bus.publish(_event(message))
            await asyncio.sleep(0)
        await status_bus.publish(_event("bad"))
        await status_bus.publish(_event("last"))

    assert written == ["good", "last"]


async def test_switched_off_it_reads_nothing():
    before = len(status_bus._queue_handlers)

    async with status_lines(False, lambda event: pytest.fail("a status line with --no-status")):
        assert len(status_bus._queue_handlers) == before
        await status_bus.publish(_event("unseen"))


@pytest.mark.parametrize("main, name", [(agent_cli.main, "agent-cli"), (agent_run.main, "agent-run")])
def test_a_runs_last_status_line_shows_and_its_reader_goes(cli, monkeypatch, capsys, main, name):
    real = Agent.run_events
    before = len(status_bus._queue_handlers)

    async def chat_tools(messages, tools, **kwargs):
        return {"assistant": {"role": "assistant", "content": "done"}}

    async def ends_with_a_status(self, *args, **kwargs):
        async for event in real(self, *args, **kwargs):
            yield event
        await status_bus.publish(_event("the last word", StatusPhase.END))

    cli.llm.chat_tools = chat_tools
    monkeypatch.setattr(Agent, "run_events", ends_with_a_status)
    monkeypatch.setattr(sys, "argv", [name, "--session", "s1", "do it"])
    main()

    captured = capsys.readouterr()
    assert "[end] tool.x: the last word" in captured.out + captured.err
    assert len(status_bus._queue_handlers) == before


@pytest.mark.parametrize("phase, level, colour", [
    (StatusPhase.ERROR, "info", "31"), (StatusPhase.PROGRESS, "error", "31"), (StatusPhase.END, "warning", "33")])
def test_an_error_or_a_warning_colours_its_whole_line(monkeypatch, phase, level, colour):
    from agent_system.cli_utils import common

    monkeypatch.setattr(common, "color_mode", "always")
    event = _event("disk full", phase)
    event.level = level
    assert common.format_status_event(event) == f"\x1b[{colour}m[{phase.value}] tool.x: disk full\x1b[0m"
