"""What agent-cli, agent-run and plugins' own commands start a run with.

* the frame of a local entry point (``run_as_local_operator``) and how a stopped one ends
* the agent a run goes to
* the task of a woken run
"""
from __future__ import annotations

import contextlib
import errno
import os
import sys
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, NoReturn, Sequence

from ..core.session_presence import wake_text
from ..llm.message_roles import DEVELOPER
from ..llm.models import ChatMessage
from ..paths import enter_project
from .common import colorize
from .event_loop import close_cli_loop

if TYPE_CHECKING:
    from ..config.models import AgentSystemConfig
    from ..servers.agent.server import Agent
    from ..tools.base import ToolServerRegistry

#: The exit code of a command its user stopped, as a shell reports one that SIGINT ended.
EXIT_STOPPED = 130


def run_as_local_operator(entry: Callable[[], None]) -> None:
    """Run a local entry point (agent-cli, agent-run): from the project directory, by whoever operates the
    installation -- the agent role gate takes its default user, cli_user, for that operator
    (auth/agent_access.local_operator_trusted), which the API process never does.

    Ends the process quietly with EXIT_STOPPED on a Ctrl-C, with 1 when stdout's reader left (``| head``).
    """
    from ..auth.agent_access import local_operator_trusted

    enter_project()
    _accept_any_text()
    try:
        with local_operator_trusted():
            try:
                entry()
            finally:
                # Not left to atexit: the interpreter starts no thread any more then, and a job cancelled there
                # could not save its session. It unwinds as what it ran as, the operator's.
                close_cli_loop()
                if sys.stdout is not None:
                    sys.stdout.flush()
    except KeyboardInterrupt:
        exit_stopped()
    except OSError as error:
        exit_if_reader_left(error)
        raise


def exit_stopped() -> NoReturn:
    """End a command its user stopped. The line goes to stderr: stdout carries the result, also of a stopped run
    (``--raw``)."""
    print(colorize("\n✋ Cancelled by user", "33", sys.stderr), file=sys.stderr)
    sys.exit(EXIT_STOPPED)


def exit_if_reader_left(error: Exception) -> None:
    """End the process quietly with 1 when *error* is stdout's, whose reader is gone (``| head``); any other error is
    the caller's.

    Windows reports a reader that left as EINVAL, like many another error: tried with an empty line. Stdout then leads
    nowhere, or the interpreter's last flush would fail on it once more."""
    if not isinstance(error, OSError) or error.errno not in (errno.EPIPE, errno.EINVAL) or error.filename is not None:
        return
    try:
        print(flush=True)
    except OSError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)


def _accept_any_text() -> None:
    """Console streams that replace what they cannot encode instead of raising: Windows opens them as cp1252.

    A pipe or a file gets UTF-8, so whoever reads it gets the text whole; a terminal keeps its encoding, as stdin
    does (pasted or piped input)."""
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        if not hasattr(stream, "reconfigure"):   # none (pythonw), or replaced by a program that embeds this
            continue
        with contextlib.suppress(ValueError):   # already read from, or closed: it stays as it is
            if stream is sys.stdin or stream.isatty():
                stream.reconfigure(errors="replace")
            else:
                stream.reconfigure(encoding="utf-8", errors="replace")


def wake_message(reasons: Sequence[str] = ()) -> ChatMessage:
    """The task of a woken run, as the RUN speaking rather than a person typing.

    ``developer``, not ``user``: the transcript and the model can then tell a woken turn from a typed one; that it
    opens a turn all the same is ``message_roles.opens_a_turn``'s to say. Not ``injected_by``:
    ``set_session_messages`` drops such messages, and this one is why the turn exists.
    """
    return ChatMessage(role=DEVELOPER, content=wake_text(reasons),
                       timestamp=datetime.now(timezone.utc))


async def create_and_register_agent(
    config: AgentSystemConfig,
    registry: ToolServerRegistry,
    agent_name: str,
    session_service: Any = None
) -> Agent:
    """The agent *agent_name*, for agent-run and plugins' own commands: the registered one, or built and registered
    by the factory the API uses too (servers/agent/entry.py). Raises NotAnAgent, a ValueError that lists the agents,
    for any other name."""
    from ..servers.agent.entry import entry_agent

    return entry_agent(agent_name, config, registry, session_service)
