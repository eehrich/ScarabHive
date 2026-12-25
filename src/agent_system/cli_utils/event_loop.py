"""agent-cli's event loop: one for the whole process.

``agent-cli`` runs a sequence of coroutines with synchronous code between them; the chat REPL borrows the
same loop for its turns. (agent-run is one coroutine under ``asyncio.run``.) Its teardown -- cancel what is
left, close async generators, wait for the default executor, close -- is ``shut_down_loop``, shared with the
chat's own loop.
"""
from __future__ import annotations

import asyncio
import atexit
import logging
import threading
from typing import Any, Optional

logger = logging.getLogger(__name__)


#: One loop for all steps. ``asyncio.run`` per step closes the loop after each, and with it the tasks of the external
#: MCP servers the start connected: the agent would silently get none of their tools.
_cli_loop: Optional[asyncio.AbstractEventLoop] = None
#: The thread the shared loop belongs to; only that one may drive it.
_cli_loop_thread: Optional[int] = None


def get_cli_loop() -> asyncio.AbstractEventLoop:
    """The CLI's shared loop, created on first use.

    For a caller that drives the loop itself, as the chat does with ``run_until_complete`` per turn. On a loop of its
    own the MCP connections made here would look connected and answer nothing. Whoever borrows it does not close it
    (``close_cli_loop``).
    """
    global _cli_loop, _cli_loop_thread
    if _cli_loop is None or _cli_loop.is_closed():
        _cli_loop_thread = threading.get_ident()
        _cli_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(_cli_loop)
        # For a caller without the frame that closes it (agent_runner.run_as_local_operator).
        atexit.register(close_cli_loop)
    return _cli_loop


def run_async(coro: Any) -> Any:
    """Run one coroutine on the CLI's single, persistent event loop.

    Unlike with ``asyncio.run`` the loop stays open, so what the coroutine started is alive for the next call. Off the
    owning thread it is ``asyncio.run``: a loop may only be driven by its own thread.
    """
    if _cli_loop is not None and _cli_loop_thread != threading.get_ident():
        return asyncio.run(coro)
    loop = get_cli_loop()
    step = asyncio.ensure_future(coro, loop=loop)
    try:
        return run_on(loop, step)
    except (KeyboardInterrupt, SystemExit):
        drain(loop, step, "the step")   # or it runs on inside the next one, the shutdown of what it was starting
        raise


def run_on(loop: asyncio.AbstractEventLoop, awaitable: Any) -> Any:
    """``loop.run_until_complete``, and *loop* is fit for its next run also when a Ctrl-C ends this one.

    A task that finished in that moment has its stop() still queued: the next run would end at once ("Event loop
    stopped before Future completed"). So the loop runs empty before the Ctrl-C goes on, again when another one hits that.
    """
    try:
        return loop.run_until_complete(awaitable)
    except KeyboardInterrupt:
        while True:
            try:
                loop.call_soon(loop.stop)
                loop.run_forever()
                break
            except KeyboardInterrupt:
                logger.debug("another Ctrl-C while the loop ran empty")
        raise


def shut_down_loop(loop: asyncio.AbstractEventLoop) -> None:
    """``asyncio.run``'s teardown on *loop*, without closing it: what still runs is cancelled and awaited, the async
    generators are closed, and the executor's threads waited for -- they tear the subprocess transports down, whose
    ``__del__`` would land on a closed loop."""
    pending = [task for task in asyncio.all_tasks(loop) if not task.done()]
    for task in pending:
        task.cancel()
    if pending:
        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
    loop.run_until_complete(loop.shutdown_asyncgens())
    loop.run_until_complete(loop.shutdown_default_executor())


def drain(loop: asyncio.AbstractEventLoop, task: "asyncio.Task", what: str) -> bool:
    """Cancel *task* and wait it out; True when it ended with a result all the same.

    ``run_until_complete`` leaves its task pending when a Ctrl-C ends it, and a pending task runs on inside the next
    ``run_until_complete`` of the loop: a compaction would rewrite the messages the next turn is reading. Three waits,
    because every further Ctrl-C interrupts one.
    """
    task.cancel()
    for _ in range(3):
        if task.done():
            break
        try:
            run_on(loop, asyncio.gather(task, return_exceptions=True))
        except KeyboardInterrupt:
            logger.debug("another Ctrl-C while %s unwound", what)
    if not task.done():
        logger.warning("%s did not unwind and is still pending", what)
        return False
    if task.cancelled():
        return False
    error = task.exception()   # read here, or asyncio reports it long after the command it belonged to
    if error is not None:
        logger.debug("%s ended with %r", what, error)
    return error is None


def close_cli_loop() -> None:
    """Tear the CLI loop down and close it; nothing without one. The next get_cli_loop makes a new one."""
    global _cli_loop, _cli_loop_thread
    loop, _cli_loop = _cli_loop, None
    _cli_loop_thread = None
    if loop is None or loop.is_closed():
        return
    try:
        shut_down_loop(loop)
    except Exception as exc:  # pragma: no cover - best effort at exit
        logger.debug("CLI loop teardown: %s", exc)
    finally:
        loop.close()
        # As asyncio.run leaves it: a later get_event_loop() must not get this closed loop.
        asyncio.set_event_loop(None)
