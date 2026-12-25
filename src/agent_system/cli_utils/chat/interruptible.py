"""Work on the REPL's loop that a Ctrl-C stops -- the work, not the chat.

``run_until_complete`` leaves a task pending when a KeyboardInterrupt lands in
it, and that task runs on inside the next ``run_until_complete`` -- after the
person was told it had stopped. So such work is run as a task and, on Ctrl-C,
cancelled and waited out (_run_interruptible, drain), or, where stopping
halfway would be a lie about the disk, waited for (_run_to_the_end). Every run
of the chat's loop goes through event_loop.run_on.
"""
from __future__ import annotations

import asyncio
import sys
from typing import Any

from ..event_loop import drain, run_on


def _through_before_the_interrupt(task: "asyncio.Task") -> bool:
    """Whether *task* finished with a result before the Ctrl-C landed.

    Then its result is read, not waited for again: the loop does not stop for a
    finished task. And work that is done must not be called cancelled.
    """
    return task.done() and not task.cancelled() and task.exception() is None


def _run_interruptible(loop: asyncio.AbstractEventLoop, coro: Any,
                       what: str) -> tuple[bool, Any]:
    """Run *coro* on the REPL's loop; Ctrl-C cancels it, not the chat. Returns (finished, result)."""
    task = loop.create_task(coro)
    try:
        return True, run_on(loop, task)
    except KeyboardInterrupt:
        if _through_before_the_interrupt(task):
            return True, task.result()   # a /resume that got through has already switched the session
        drain(loop, task, what)
        print(f"\n({what} cancelled)", file=sys.stderr)
        return False, None


def _run_to_the_end(loop: asyncio.AbstractEventLoop, task: "asyncio.Task", note: str) -> Any:
    """Wait for *task*; the first Ctrl-C does not end the wait, *note* says what goes on.

    For work that must not be reported as stopped while it goes on changing the disk: a save, a rewind. The second
    Ctrl-C, and one that ended the work itself, is the caller's.
    """
    try:
        return run_on(loop, task)
    except KeyboardInterrupt:
        if _through_before_the_interrupt(task):
            return task.result()
        if task.done():
            raise
    print(f"\n({note})", file=sys.stderr)
    return run_on(loop, task)
