"""The turns agents run, told as runs (docs/run_events.md, "Turns"): who works now, on which step, below whom.

A turn is a run under the id of the session it works in, with the session whose turn started it as its parent; a
session's next turn begins the same run again. Told are the turns a person started and whatever runs below a run that
is told: what a program sends the server has its own view, and the run events are one file every process writes.

A view, never the turn's master: whatever fails here is logged, and the turn goes on.
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import os
import threading
from typing import Any, Iterator, Optional

from agent_system.core.background_runs import run_who
from agent_system.run_events import TURN_SOURCES, RunReporter, in_store, reporter_for

logger = logging.getLogger(__name__)

#: The environment variable that overrides what the process said at its start: 0 tells nothing, 1 tells.
ENV = "AGENT_TURN_RUNS"
#: The ``source`` of a turn nobody's turn started, and of one a turn started (a sub-agent, an agent called as a tool).
CHAT, SUB_AGENT = "chat", "sub_agent"
#: Their ``task``: a short key every event carries (the title says what the turn is about).
TASK = "turn"
#: The step a turn is on while its model works on the next one.
THINKING = "Thinking"

_on = False
#: Every turn of this process is told, attended or not (report_turns).
_every = False
#: The turns of this process at work, by session id.
_TURNS: dict[str, "Turn"] = {}
#: The process's background jobs (services/background_job_manager.py), which a turn of the server runs as. Registered
#: by the manager as it is made -- this layer imports none above it; None where nothing runs as a job (agent-cli).
_jobs: Any = None
#: The end being written for a session's turn (RunReporter.end_detached): the session's next turn waits for it --
#: begun before that end was written, the end would end the new turn.
_ENDING: dict[str, threading.Thread] = {}
#: The session the turns started in this context are told below, whether or not a run above them is told now
#: (``telling_below``); "" for none.
_BELOW: contextvars.ContextVar[str] = contextvars.ContextVar("turn_runs_below", default="")


@contextlib.contextmanager
def telling_below(session_id: Optional[str], *, keep: bool = False) -> Iterator[None]:
    """The turns started in this context (and the tasks it starts) are told below ``session_id``, provided it was told
    once: for work a person started that goes on without the run that started it (a state machine resumed after a
    restart), which has no run at work above it. Nothing for an empty ``session_id``. ``keep``: a session named
    further out stays -- the work in between may never have been told itself."""
    if not session_id or (keep and _BELOW.get()):
        yield
        return
    mark = _BELOW.set(str(session_id))
    try:
        yield
    finally:
        _BELOW.reset(mark)


def keep_jobs(manager: Any) -> None:
    """Said by the background job manager as it is made (None as it is dropped): the jobs the turns run as."""
    global _jobs
    _jobs = manager


def report_turns(on: bool = True, *, every: bool = False) -> None:
    """Said once by a process a person may be at (the server, agent-cli): its turns are told as runs.

    ``every``: also the turns nobody at this process started -- for one that runs a single turn for a person who is
    not at it, a session woken as an agent-cli of its own."""
    global _on, _every
    _on, _every = on, every


def telling() -> str:
    """Which turns this process tells: ``""`` none, ``attended`` those a person started and what runs below a run
    that is told, ``all`` every one."""
    forced = os.environ.get(ENV, "").strip().lower()
    if forced in ("0", "off", "false", "no"):
        return ""
    if forced in ("1", "on", "true", "yes"):
        return "all"
    return "all" if _every else "attended" if _on else ""


def title_of(task: str) -> str:
    """What a turn is about, at a glance: the first line of what it was asked."""
    return next((line.strip() for line in str(task or "").splitlines() if line.strip()), "")


class Turn:
    """One turn at work: its reporter, and the steps still being written."""

    def __init__(self, reporter: RunReporter, attended: bool, request_id: str = "") -> None:
        self.reporter = reporter
        self.attended = attended
        self.request_id = request_id
        self._steps: set[asyncio.Task] = set()

    def step(self, label: str, labels: Optional[dict[str, str]] = None) -> None:
        """The turn goes on to a step. Not waited for: a tool does not start later because the run events are
        busy -- the reporter writes its events one after the other all the same."""
        if self.reporter.ended:
            return
        try:
            writing = asyncio.ensure_future(self.reporter.step(label, labels=labels))
        except RuntimeError:      # no loop running: nothing to say it with
            return
        self._steps.add(writing)
        writing.add_done_callback(self._steps.discard)

    def end(self, state: str, text: str = "", seen: bool = False) -> None:
        for writing in list(self._steps):
            writing.cancel()      # a step after the end is refused anyway; pending, it would outlive its loop
        thread = self.reporter.end_detached(*self.reporter.ended_payload(state, text), seen=seen)
        if thread is not None:
            for session_id in [key for key, ending in _ENDING.items() if not ending.is_alive()]:
                del _ENDING[session_id]
            _ENDING[self.reporter.run_id] = thread

    def watched(self) -> bool:
        """Whether its person has the turn in front of them now: started by them, and still read -- at the
        terminal, or by a stream of its job (a tab closed since, a session woken while nobody looked: not)."""
        if not self.attended:
            return False
        if _jobs is None:      # no job manager here (a CLI): read at its terminal
            return True
        unread = _jobs.unread_for(self.request_id)
        return not unread      # None: no job, read inline for as long as it runs; 0.0: a stream reads it


async def started(*, agent: str, system_config: Any, session_id: str, user_id: str, task: str, parent: str,
                  attended: bool, request_id: str = "") -> Optional[Turn]:
    """A turn begins in ``session_id``; ``parent``: the session whose turn started it, "" for a turn of its own.
    None where it is not told (``telling``), and for a session whose run is somebody else's to tell: a panel's
    task at work there, or one that waits for its person -- a result to check, a failure not seen yet. A chat in
    that session is not what they wait for."""
    which = telling()
    if not which or not session_id or session_id in _TURNS or reporter_for(session_id) is not None:
        return None
    if parent == session_id:
        parent = ""
    below = _BELOW.get()
    if below == session_id:
        below = ""
    above_told = (parent in _TURNS or reporter_for(parent) is not None) if parent else attended
    if which != "all" and not above_told and not below:
        return None
    reporter: Optional[RunReporter] = None
    try:
        if not above_told and below:
            # Told below the session its work names, if that one was told once: a program's never was.
            if which != "all" and await in_store(lambda store: store.run(below)) is None:
                return None
            parent = below
        before = _ENDING.get(session_id)
        if before is not None and before.is_alive():
            await asyncio.to_thread(before.join, 30.0)
        reporter = RunReporter(session_id, agent, who=run_who(system_config, user_id), title=title_of(task),
                               source=SUB_AGENT if parent else CHAT, task=TASK, parent=parent, listed=False)
        # The store asked for inside the thread: its first use opens it, and waits for its file
        row = await asyncio.to_thread(lambda: reporter.store.run(session_id))
        if row is not None and row["needs_you"] and row["source"] not in TURN_SOURCES:
            return None
        # Not cut off half way: cancelled while the start is being written, the run would stand at work with
        # nobody to end it. Written to its end, then ended.
        starting = asyncio.ensure_future(reporter.started())
        try:
            begun = await asyncio.shield(starting)
        except asyncio.CancelledError:
            def ended_at_once(_done: Any) -> None:
                thread = reporter.end_detached("run.cancelled")
                if thread is not None:
                    _ENDING[session_id] = thread      # the session's next turn waits for it, as for any end

            starting.add_done_callback(ended_at_once)
            raise
        if begun is None:
            return None
        reporter.keep_alive()
        turn = _TURNS[session_id] = Turn(reporter, attended, request_id)
        return turn
    except Exception:
        logger.exception("turn in %s: not told as a run", session_id)
        return None


def told(session_id: str) -> bool:
    """Whether the turn at work in ``session_id`` is told as a run: one a person may look for."""
    return (session_id or "") in _TURNS


def looked_for(session_id: str) -> bool:
    """Whether a person may look for the turn at work in ``session_id``: told as a run here, or a run somebody else
    tells -- a panel's task (agent_tasks), whose transcript and main chat read this session while it works. Such a
    turn may call a tool that works for hours (a state machine): its session is kept as it begins, not at its end."""
    return told(session_id) or reporter_for(session_id) is not None


def ending(session_id: str) -> bool:
    """Whether the turn that worked in ``session_id`` is writing its end: over, and not yet said so."""
    thread = _ENDING.get(session_id or "")
    return thread is not None and thread.is_alive()


def step(session_id: str, label: str, labels: Optional[dict[str, str]] = None) -> None:
    """The turn working in ``session_id`` goes on to a step; nothing where none is told."""
    turn = _TURNS.get(session_id or "")
    if turn is not None:
        turn.step(label, labels)


def tool_step(session_id: str, calls: list[tuple[str, str, Any]]) -> None:
    """The turn calls tools: ``calls`` as (server, tool, arguments). One step for all the calls of one answer of
    the model -- they run side by side -- named after the first."""
    if not calls or (session_id or "") not in _TURNS:
        return
    server, tool, arguments = calls[0]
    label = tool_label(server, tool, arguments)
    step(session_id, f"{label} (+{len(calls) - 1})" if len(calls) > 1 else label)


def tool_label(server: str, tool: str, arguments: Any) -> str:
    """A tool call in a line: its server, the tool without the server's prefix, and what it is called on -- the
    first short argument that says so (a path, a query, a command)."""
    name = str(tool or "")
    if server and name.startswith(f"{server}_"):
        name = name[len(server) + 1:]
    what = ""
    if isinstance(arguments, dict):
        for key, value in arguments.items():
            if isinstance(value, str) and value.strip() and not key.startswith("_"):
                what = " ".join(value.split())
                break
    line = f"{server}: {name}" if server and name and name != server else (name or str(server or "tool"))
    return f"{line} · {what}" if what else line


def ended(turn: Optional[Turn], session_id: str, results: dict[str, Any], cancelled: bool) -> None:
    """The turn ended -- as its results say: cancelled, done with its answer, or failed with its last error. A
    turn that ended without any of them was left by whoever read it (a client gone): cancelled.

    A failure needs its person (run_events.needs_you) only where nobody saw it: not one in a chat somebody
    watches as it ends, and not a sub-agent's -- the turn that called it is told, and says what comes of it."""
    if turn is None:
        return
    if _TURNS.get(session_id) is turn:
        del _TURNS[session_id]
    try:
        errors = list(results.get("errors") or [])
        if cancelled:
            turn.end("cancelled")
        elif "summary" in results:
            turn.end("done", str(results.get("summary") or ""))
        elif errors:
            turn.end("failed", str(errors[-1]), seen=bool(turn.reporter.parent) or turn.watched())
        else:
            turn.end("cancelled")
    except Exception:
        logger.exception("turn in %s: its end was not told", session_id)


def request_of(session_id: str) -> str:
    """The request of the turn of this process working in ``session_id`` -- what stops it, as the app stops any
    request (its sub-requests with it): a chat's turn, or one sub-agent below it, and the turn that called it goes
    on and is told. "" when no turn of this process works there."""
    turn = _TURNS.get(session_id or "")
    return turn.request_id if turn is not None else ""


def settle(timeout: float = 5.0) -> None:
    """Wait for the ends being written (tests)."""
    for thread in list(_ENDING.values()):
        thread.join(timeout)
