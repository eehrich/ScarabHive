"""A process and everything it started, ended together and held to the memory limit.

Killing the process alone leaves what it started running, and whoever waits for its pipes waits for those too: a filter,
a hook, a credential helper. ``run_bounded`` is ``subprocess.run`` whose timeout ends all of it; ``popen`` with
``end_tree`` is the same for a caller that reads the output itself; ``ProcessTree`` holds a process somebody else
started (an asyncio one). ``kill_tree`` ends a process known by its pid alone, as a record names it.
``in_thread`` is ``asyncio.to_thread`` for such work: a cancelled call ends the processes its thread waits for.
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import os
import signal
import subprocess
import threading
import weakref
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence, Union

import psutil

from agent_system import process_limits
from agent_system.core.session_presence import alive

__all__ = ["SPAWN_OPTIONS", "ProcessTree", "ThreadCall", "contain", "end_tree", "in_thread", "kill_tree", "popen",
           "process_start", "run_bounded", "uninterrupted"]

#: For every start of a ProcessTree. POSIX: a session of its own makes the process's pid the group of all it starts. It
#: also takes it off the terminal this process runs in: no Ctrl+C from there reaches it, and it cannot read there.
SPAWN_OPTIONS: dict[str, Any] = {} if os.name == "nt" else {"start_new_session": True}


class ProcessTree:
    """A process just started and all it starts from now on: ended together, each held to the memory limit.

    Windows: a job object of its own, which every descendant joins. Neither a walk over the children nor ``taskkill /T``
    reaches one whose parent has ended, as in a chain or a pipeline of Git Bash. What the process starts in the moment
    before it is in the job escapes, and where Windows refuses the job all of it does.
    POSIX: its process group, so start it with SPAWN_OPTIONS. What takes a session of its own escapes.

    Args:
        pid: the process.
        own_session: it is a sandbox that gives the command a session of its own (ConfinedCommand.own_session).
    """

    def __init__(self, pid: int, *, own_session: bool = False) -> None:
        self.pid = pid
        self._own_session = own_session
        self._job: Optional[int] = None
        if os.name != "nt":
            process_limits.confine(pid)
            return
        self._job, _held = process_limits.own_job(pid)
        if self._job:
            self._close = weakref.finalize(self, process_limits.close_job, self._job)

    def signal(self, sig: int) -> None:
        """Send *sig* to all of it (POSIX), also when the process itself has ended: what it left in the background
        still holds the group.

        A signal that asks goes to the command of a sandbox, not to the sandbox: bwrap would end on it and take the
        command along with SIGKILL, before it could close anything.
        """
        groups = [self.pid]
        if sig == signal.SIGTERM and self._own_session:
            groups = [*process_limits.children(self.pid), self.pid]
        for group in groups:
            try:
                os.killpg(group, sig)
                return
            except (ProcessLookupError, PermissionError):
                pass  # the group is gone, or not made yet: nothing of the command runs

    def kill(self) -> None:
        """End all of it, without waiting. On POSIX only before the process is reaped: later its pid may be another's."""
        if self._job:
            process_limits.end_job(self._job)
        elif os.name != "nt":
            self.signal(signal.SIGKILL)

    def release(self) -> None:
        """Let go of the job of a process that has ended; what it left running goes on."""
        if self._job:
            self._job = None
            self._close()


#: By pid, the trees of the processes this one started, for as long as somebody keeps their Popen.
_trees: dict[int, ProcessTree] = {}


def _drop_tree(pid: int, tree: ProcessTree) -> None:
    if _trees.get(pid) is tree:
        _trees.pop(pid, None)


def contain(process: subprocess.Popen) -> None:
    """Make *process*, just started with SPAWN_OPTIONS, one that end_tree and kill_tree reach with all it starts."""
    tree = ProcessTree(process.pid)
    _trees[process.pid] = tree
    weakref.finalize(process, _drop_tree, process.pid, tree)


def popen(cmd: Union[str, Sequence[str]], **options: Any) -> subprocess.Popen:
    """``subprocess.Popen`` with SPAWN_OPTIONS, contained. Raises InterruptedError in a ThreadCall that has ended."""
    call = _thread_call()
    if call is not None:
        call.go_on()
        call.prune()
    process = subprocess.Popen(cmd, **{**SPAWN_OPTIONS, **options})
    contain(process)
    if call is not None:
        call.started(process)
    return process


_this_thread = threading.local()


def _thread_call() -> Optional[ThreadCall]:
    """The ThreadCall this thread works for; None elsewhere and inside uninterrupted()."""
    return getattr(_this_thread, "call", None)


class ThreadCall:
    """*func* in a worker thread, as ``asyncio.to_thread`` runs it, with an end: a thread cannot be cancelled, the
    processes it waits for can -- those it starts through popen and run_bounded.

    Attributes:
        future: done when the thread is, however the call ended. No task: a loop that closes, cancelling every task,
            leaves it alone.
    """

    def __init__(self, func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> None:
        self._ended = False
        self._processes: list[subprocess.Popen] = []
        self.future: asyncio.Future = asyncio.get_running_loop().run_in_executor(
            None, contextvars.copy_context().run, functools.partial(self._run, func, *args, **kwargs))

    def _run(self, func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        _this_thread.call = self
        try:
            self.go_on()
            return func(*args, **kwargs)
        finally:
            _this_thread.call = None

    def go_on(self) -> None:
        """Raises InterruptedError, an OSError, once the call has ended."""
        if self._ended:
            raise InterruptedError("the call was cancelled")

    def prune(self) -> None:
        """Drop references to already-exited processes so their ProcessTree entries can be released promptly."""
        self._processes = [p for p in self._processes if p.returncode is None]

    def started(self, process: subprocess.Popen) -> None:
        self._processes = [*(p for p in self._processes if p.returncode is None), process]
        if self._ended:  # while it started: end() did not see it
            end_tree(process)

    def finished(self, process: subprocess.Popen) -> None:
        self._processes = [p for p in self._processes if p is not process and p.returncode is None]

    def end(self) -> None:
        """End the processes of the call and let it start no more. Not waited for: this runs on the event loop."""
        self._ended = True
        for process in list(self._processes):
            end_tree(process, wait_s=0)

    async def result(self) -> Any:
        """What *func* returns. Cancelled, it ends the call and raises at once, not when the thread is done."""
        try:
            await asyncio.wait([self.future])  # not shield: it reports the error of a cancelled call as unhandled
        except asyncio.CancelledError:
            self.future.add_done_callback(lambda done: done.cancelled() or done.exception())
            self.end()
            raise
        return self.future.result()


async def in_thread(func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """``asyncio.to_thread`` for a *func* that waits for processes (ThreadCall). Without it a stopped call, or a Ctrl+C,
    which reaches no process in a session of its own, waits for them until their timeout."""
    return await ThreadCall(func, *args, **kwargs).result()


@contextlib.contextmanager
def uninterrupted() -> Iterator[None]:
    """What starts in here runs to its end, also when its ThreadCall has ended: a clean-up, or a step that does harm
    when it stops half way."""
    call, _this_thread.call = _thread_call(), None
    try:
        yield
    finally:
        _this_thread.call = call


def process_start(pid: int) -> float:
    """The start time of ``pid`` (0.0 if it is gone): with the pid, it names one process, not a reused pid."""
    try:
        return psutil.Process(pid).create_time()
    except psutil.Error:
        return 0.0


def _kill(pid: int) -> list[psutil.Process]:
    """Kill *pid* and all it started; those of them it could look up, to wait for."""
    found: list[psutil.Process] = []
    with contextlib.suppress(psutil.Error):
        found.append(psutil.Process(pid))
        # Before the first kill: a child is found through its parent only. Also what is outside the tree -- a
        # session of its own, a start before the job stood.
        found += found[0].children(recursive=True)
    if pid in _trees:
        _trees[pid].kill()
    elif os.name != "nt":  # started by an earlier process: its group, if it leads one, holds what lost its parent
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGKILL)
    for process in found:
        with contextlib.suppress(psutil.Error):
            process.kill()
    return found


def kill_tree(pid: Optional[int], started: Optional[float], wait_s: float = 10) -> None:
    """``pid`` and whatever it started, and back only once they are gone (on Windows a kill is asynchronous), at the
    latest after *wait_s*. ``started`` (``process_start``) keeps a reused pid from being taken for it. What has lost its
    parent is reached on Windows only by the process that started ``pid`` (contain)."""
    if pid and alive(pid, started):
        psutil.wait_procs(_kill(pid), timeout=wait_s)


def end_tree(process: subprocess.Popen, wait_s: float = 10) -> None:
    """kill_tree for a process of this one, reaped through its Popen. Nothing once that has happened: the pid may be
    another process's."""
    if process.returncode is not None:
        return
    below = [found for found in _kill(process.pid) if found.pid != process.pid]
    with contextlib.suppress(OSError):
        process.kill()
    # Not by psutil, which would reap it behind the Popen's back (POSIX) and leave returncode None.
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=wait_s)
    psutil.wait_procs(below, timeout=wait_s)


def run_bounded(cmd: Sequence[str], *, timeout: float, cwd: Union[str, Path, None] = None,
                env: Optional[Mapping[str, str]] = None, input: Optional[str] = None,
                ) -> subprocess.CompletedProcess:
    """``subprocess.run(cmd, capture_output=True, text=True)`` whose timeout ends the whole tree.

    Text is UTF-8 with replacement. stdin is ``input`` when given, else closed: nothing waits for a terminal. Raises
    ``subprocess.TimeoutExpired``, with the output so far, after the tree is gone, and ``OSError`` when the program
    cannot start or its ThreadCall has ended.
    """
    process = popen(
        list(cmd), cwd=cwd, env=dict(env) if env is not None else None,
        stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace")
    try:
        stdout, stderr = process.communicate(input, timeout=timeout)
    except subprocess.TimeoutExpired:
        end_tree(process)
        stdout = stderr = None
        with contextlib.suppress(subprocess.TimeoutExpired):  # what left the tree may still hold a pipe
            stdout, stderr = process.communicate(timeout=5)
        raise subprocess.TimeoutExpired(list(cmd), timeout, stdout, stderr) from None
    except BaseException:  # a Ctrl+C: it does not reach the process in its session of its own
        end_tree(process)
        raise
    finally:
        if (call := _thread_call()) is not None:
            call.finished(process)
    if (call := _thread_call()) is not None:
        call.go_on()
    return subprocess.CompletedProcess(list(cmd), process.returncode, stdout, stderr)
