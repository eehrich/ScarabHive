"""Stopping and restarting the server on an admin's request (POST /admin/server/stop and /restart).

Both end the server the way Ctrl+C does: SIGINT to uvicorn, which stops taking requests, lets the running ones
finish and runs the app's shutdown. A request that does not end -- a stream a browser keeps open, a run that
ignores its cancellation -- must not keep a button from working: after GRACE_SECONDS a second SIGINT hurries
uvicorn, and after as long again the process ends outright (uvicorn waits for an open connection even then, in
Server.wait_closed()).

A restart is the same stop followed by a new process, so new plugins, agents, skills and changed code are
loaded as on any start. On Windows the launcher that keeps the server on a console of its own
(own_console.relaunch_restarting) starts it again when it exits with RESTART_EXIT_CODE; elsewhere the process
replaces itself (execv), keeping its pid -- a container's main process stays the same. Only a server started
through agent_system.app.run() has that: one started as "uvicorn agent_system.app:build_app" can be stopped
here, and is restarted by whoever started it.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Callable

from agent_system import own_console
from agent_system.own_console import RESTART_EXIT_CODE

logger = logging.getLogger(__name__)

ACTIONS = ("stop", "restart")
#: Seconds the server gets to end by itself before it is hurried, and once more before it is ended outright.
GRACE_SECONDS = 10.0
#: Seconds after app shutdown finishes before remaining child processes are ended and the process exits outright.
EXIT_DEADLINE_SECONDS = 10.0
#: Seconds between the answer to the request and the signal: the answer has to reach the browser first.
ANSWER_SECONDS = 0.5

_lock = threading.Lock()
_pending: str | None = None
_managed = False
_exit_cancel: threading.Event | None = None


class AlreadyPending(RuntimeError):
    """The server is on its way down already."""


class RestartUnavailable(RuntimeError):
    """Nothing would start this server again."""


def mark_managed() -> None:
    """app.run() says so before it serves: what it started ends in finish(), which can start it again."""
    global _managed
    _managed = True


def can_restart() -> bool:
    """Whether a restart would come back: under the Windows launcher, or where the process can replace itself."""
    return _managed and (os.name != "nt" or own_console.serving())


def pending() -> str | None:
    """"stop" or "restart" once one was asked for, else None."""
    return _pending


def request(action: str, loop: asyncio.AbstractEventLoop) -> None:
    """Have the server stop (and for "restart" start again) once the caller's answer is out."""
    global _pending
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {', '.join(ACTIONS)}, got {action!r}")
    if action == "restart" and not can_restart():
        raise RestartUnavailable("This server was not started by agent-api, so nothing would start it again. "
                                 "Restart it the way it was started.")
    with _lock:
        if _pending is not None:
            raise AlreadyPending(f"The server is already about to {_pending}.")
        _pending = action
    loop.call_later(ANSWER_SECONDS, _begin)


def _begin() -> None:
    signal.raise_signal(signal.SIGINT)  # uvicorn's own handler: the graceful stop of a Ctrl+C
    threading.Thread(target=_insist, name="lifecycle-insist", daemon=True).start()


def _end_lingering_children(context: str) -> list[str]:
    """Terminate remaining non-outliving child processes and log their names."""
    from agent_system.utils import proctree
    from agent_system.utils.logging import flush_logs

    logged = False

    def _report(found: list[str]) -> None:
        nonlocal logged
        logged = True
        logger.warning("%s: ended %d remaining child process(es): %s", context, len(found), "; ".join(found))
        flush_logs(wait=0.2)

    ended = proctree.end_remaining_children(on_found=_report)
    if ended and not logged:
        _report(ended)
    return ended


def arm_exit_deadline(deadline_s: float | None = None) -> None:
    """Start a daemon deadline after shutdown completes: if worker threads or child processes keep Python
    from exiting (shutdown_default_executor / threading._shutdown), end remaining children, log them, and exit."""
    global _exit_cancel
    timeout = EXIT_DEADLINE_SECONDS if deadline_s is None else float(deadline_s)
    with _lock:
        if _exit_cancel is not None:
            _exit_cancel.set()
        cancel = threading.Event()
        _exit_cancel = cancel
    threading.Thread(target=_exit_after_shutdown, args=(cancel, timeout),
                     name="lifecycle-exit-deadline", daemon=True).start()


def disarm_exit_deadline() -> None:
    """Cancel any armed post-shutdown exit deadline (for tests or a fresh lifespan in the same process)."""
    global _exit_cancel
    with _lock:
        if _exit_cancel is not None:
            _exit_cancel.set()
            _exit_cancel = None


def _exit_after_shutdown(cancel: threading.Event, deadline_s: float) -> None:
    if cancel.wait(deadline_s):
        return
    ended = _end_lingering_children(f"Server still alive {deadline_s:.1f} s after shutdown")
    # Killing child processes often unblocks worker threads immediately so Python can exit cleanly.
    if ended and cancel.wait(min(2.0, max(0.2, deadline_s))):
        return
    if cancel.is_set():
        return
    more = _end_lingering_children("Server exit deadline reached")
    threads = [t.name for t in threading.enumerate()
               if t is not threading.current_thread() and t.is_alive()]
    logger.error("Server did not exit after shutdown (remaining threads: %s%s); ending the process",
                 ", ".join(threads) or "none",
                 f"; ended children: {'; '.join(more)}" if more else "")
    _leave(outright=True)


def _insist() -> None:
    """The server did not end within the grace: hurry it, then end it."""
    time.sleep(GRACE_SECONDS)
    with _lock:
        armed = _exit_cancel is not None
    if not armed:
        logger.warning("The server has not stopped after %.0f s: hurrying it", GRACE_SECONDS)
        signal.raise_signal(signal.SIGINT)  # uvicorn's second: no more waiting for open connections
    time.sleep(GRACE_SECONDS)
    _end_lingering_children(f"The server has not stopped after {2 * GRACE_SECONDS:.0f} s")
    logger.error("The server has not stopped after %.0f s: ending the process", 2 * GRACE_SECONDS)
    _leave(outright=True)


def finish() -> None:
    """After the server has stopped (uvicorn.run returned): for a restart, start anew."""
    if _pending == "restart":
        logger.info("Restarting the server")
        _leave(outright=False)


def _leave(outright: bool) -> None:
    from agent_system.utils.logging import flush_logs

    if outright or (_pending == "restart" and os.name != "nt"):
        _end_lingering_children("Before process exit")
    flush_logs()
    if _pending == "restart" and os.name != "nt":
        from agent_system.utils import proctree

        proctree.hand_on_outliving()
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])  # noqa: S606
    code = RESTART_EXIT_CODE if _pending == "restart" else 0
    if outright:
        os._exit(code)  # from a thread, with the main one stuck: sys.exit would only end this thread
    raise SystemExit(code)


#: The signals a server stops on, as uvicorn handles them (SIGBREAK: Ctrl+Break on Windows).
STOP_SIGNALS = tuple(sig for sig in (getattr(signal, name, None) for name in ("SIGINT", "SIGTERM", "SIGBREAK"))
                     if sig is not None)


def announce_stop(event: asyncio.Event) -> Callable[[], None]:
    """Set ``event`` the moment a stop signal arrives, before uvicorn waits for the open connections; returns the undo.

    uvicorn runs the app's shutdown only after that wait (Server.shutdown, up to timeout_graceful_shutdown): set
    there, the event comes too late for a stream that holds its connection open, and every stop waits the timeout out.
    Whatever handled the signal before still does; this one only goes first. Off the main thread Python allows no
    handler: nothing is installed, and the event comes with the shutdown.
    """
    if threading.current_thread() is not threading.main_thread():
        return lambda: None
    loop = asyncio.get_running_loop()
    installed: dict[int, tuple[Callable, Callable]] = {}
    for sig in STOP_SIGNALS:
        handler = signal.getsignal(sig)
        if not callable(handler):  # SIG_DFL, SIG_IGN, or set outside Python: no server's
            continue

        def first_announce(signum, frame, handler=handler):
            try:
                loop.call_soon_threadsafe(event.set)
            except RuntimeError:  # the loop is closed already: nothing left to tell
                pass
            return handler(signum, frame)

        signal.signal(sig, first_announce)
        installed[sig] = (first_announce, handler)

    def undo() -> None:
        for sig, (ours, handler) in installed.items():
            if signal.getsignal(sig) is ours:  # one set since (uvicorn restoring its own) stays
                signal.signal(sig, handler)

    return undo
