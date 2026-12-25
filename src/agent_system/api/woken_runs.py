"""A session the API wakes runs its woken turn in the API, as a background job.

presence.notify() wakes a session nobody holds. Rung from the API, that used to start
``agent-cli run --woken``, a process of its own: its events never reach this one, so
the chat could not follow the turn, stop it or write to it -- the session said "being
worked on in another process" for as long as the turn ran, and the process outlived
the API that started it. Here the woken turn is a job like a detached POST /run: the
chat joins it, its Stop stops it, a message typed meanwhile goes into it, and the
API's end ends it.

``install`` hands notify() the waker as the app's lifespan starts -- before the
plugins, one of which rings as it starts (coding_cli's sweep) -- and a turn waits for
``ready`` before it runs. After the stop signal nobody is woken: the input waits for
the next run. ``close`` as the lifespan ends, however it ends: from then on the waker
refuses every ring, so the turns the end cancels, letting go of their sessions, start
no agent-cli that would outlive the API either.
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
from typing import Any, Optional

from fastapi import HTTPException

from agent_system import app_state
from agent_system.core.session_presence import SessionPresence, set_local_waker, woken_at

logger = logging.getLogger(__name__)

#: notify()'s note for a ring after the stop signal.
SHUTTING_DOWN = "the API is shutting down; the session reads the input on its next run"


class _Waker:
    """The waker of one app: takes a woken turn from notify() and runs it on the app's loop."""

    def __init__(self, app: Any, loop: asyncio.AbstractEventLoop) -> None:
        self.app = app
        self.loop = loop
        self.ready = asyncio.Event()
        self.turns: set[asyncio.Future] = set()   # held: the loop's weak reference is not all that keeps them
        self._active_runs: set[asyncio.Future] = set()  # turns that already started a BackgroundJob
        self._holds: dict[asyncio.Future, tuple[SessionPresence, str, str]] = {}
        self._closed = False
        #: The app's own context, a copy of which each turn starts in: what the ringer's carries (its run, its
        #: tool call, its caller's profile) is not the turn's.
        self.context = contextvars.copy_context()

    def __call__(self, presence: SessionPresence, session_id: str, user_id: str, depth: int) -> str:
        """From notify(), on whichever thread rang, with this process holding the session for the turn in
        ``presence``: "" when the turn is taken, else why not."""
        stop = app_state.shutdown_event
        if self._closed or (stop is not None and stop.is_set()):
            return SHUTTING_DOWN
        # Raises once the loop is closed; notify() then drops the hold and reports it.
        self.loop.call_soon_threadsafe(self._start, presence, session_id, user_id, depth,
                                       context=self.context.copy())
        return ""

    def _start(self, presence: SessionPresence, session_id: str, user_id: str, depth: int) -> None:
        if self._closed:
            presence.release(session_id, user_id)
            return
        turn = asyncio.ensure_future(self._turn(presence, session_id, user_id, depth))
        self.turns.add(turn)
        self._holds[turn] = (presence, session_id, user_id)
        turn.add_done_callback(self._done)

    def _done(self, turn: asyncio.Future) -> None:
        self.turns.discard(turn)
        self._active_runs.discard(turn)
        # If cancelled before _turn entered its try/finally, its finally never ran -- release the hold here.
        hold = self._holds.pop(turn, None)
        if hold is not None:
            hold[0].release(hold[1], hold[2])

    async def _turn(self, presence: SessionPresence, session_id: str, user_id: str, depth: int) -> None:
        task = asyncio.current_task()
        try:
            await self.ready.wait()
            woken_at(depth)   # this task's context: the turn's tool calls and their work inherit it
            await run_woken_turn(
                self.app, presence, session_id, user_id,
                on_run_started=(lambda: self._active_runs.add(task)) if task is not None else None,
            )
        except Exception:
            logger.exception("Woken turn of session %s failed", session_id)
            # Nobody is on the way for the input any more: without its marker, letting go below does not wake
            # the session again into the same failure. The input waits in its store for the next run.
            presence.take_pending(session_id, user_id)
        finally:
            if task is not None:
                self._holds.pop(task, None)
                self._active_runs.discard(task)
            presence.release(session_id, user_id)   # the hold notify() handed over


_waker: Optional[_Waker] = None


def install(app: Any) -> None:
    """Wake sessions inside this app from now on; their turns run once ``ready`` is called."""
    global _waker
    _waker = _Waker(app, asyncio.get_running_loop())
    set_local_waker(_waker)


def ready() -> None:
    """The app serves: the woken turns waiting for that start."""
    if _waker is not None:
        _waker.ready.set()


def _closed(presence: SessionPresence, session_id: str, user_id: str, depth: int) -> str:
    return SHUTTING_DOWN


_closed.refuses_all = True   # type: ignore[attr-defined]  # notify(): no session goes to agent-cli instead


def close() -> list[asyncio.Future]:
    """The app has ended: nobody is woken in this process any more, and none in a process of its own either.
    Cancels pre-job woken turns (waiting for ready / session lock) so they release their SessionPresence holds,
    while leaving already-started jobs to receive clean SHUTDOWN cancellation from stop_runs. Returns all
    in-flight turn tasks so shutdown can await them within the shutdown window."""
    global _waker
    set_local_waker(_closed)
    old, _waker = _waker, None
    if old is None:
        return []
    old._closed = True
    turns = list(old.turns)
    for turn in turns:
        if turn not in old._active_runs:
            turn.cancel()
    return turns


async def run_woken_turn(
    app: Any, presence: SessionPresence, session_id: str, user_id: str, *,
    on_run_started: Any = None,
) -> None:
    """The turn a wake starts, on the agent and model the session ran on -- the choice
    ``agent-cli run --woken`` makes (cli_utils/session_defaults) -- as a job of this process.

    Called with this process holding the session in ``presence`` (notify's hold, which
    the caller lets go of). The run is attended: a question goes to whoever follows it in the chat, and
    after ``tool_approval``'s grace nobody reading it is an unattended run.
    """
    from agent_system.api.run_start import ApiRun, get_agent_with_overrides
    from agent_system.cli_utils.agent_runner import wake_message
    from agent_system.cli_utils.session_defaults import (
        choose_agent_name,
        choose_llm_profile,
        load_session_llm_params,
        load_session_llm_tiers,
        load_session_settings,
        usable_session_defaults,
    )
    from agent_system.config.settings import default_agent_name
    from agent_system.utils.id import short_id

    ctx = app.state.context
    config = ctx.live_config()
    manager = app_state.session_service.session_manager
    stored_agent, stored_llm = await load_session_settings(manager, user_id, session_id)
    usable_agent, usable_llm = usable_session_defaults(stored_agent, stored_llm, config)
    agent_name = choose_agent_name(None, usable_agent, default_agent_name(config) or ctx.agent.name)
    llm_override: Any = None
    run: Any = None
    try:
        agent, _, _ = get_agent_with_overrides(ctx, agent_name, requester=user_id)
        llm_profile = choose_llm_profile(None, usable_llm, stored_agent, agent.name,
                                         agent.agent_config.default_llm_profile)
        llm_params = (await load_session_llm_params(manager, user_id, session_id)
                      if stored_agent == agent.name else None) or {}
        if llm_profile or llm_params:
            agent, llm_override, llm_profile_info = get_agent_with_overrides(
                ctx, agent.name, llm_profile, requester=user_id, llm_params=llm_params)
        else:
            llm_override, llm_profile_info = None, None
        llm_tiers = (await load_session_llm_tiers(manager, user_id, session_id, config)
                     if stored_agent == agent.name else None) or {}
        run = ApiRun(agent=agent, user_id=user_id, request_id=short_id(), session_id=session_id, task=None,
                     llm_choice={"profile": llm_profile, "params": llm_params, "tiers": llm_tiers},
                     llm_override=llm_override, llm_profile_info=llm_profile_info, attended=True)
        llm_override = None  # owned by run from here on
        await run.open()
    except HTTPException as refused:
        if llm_override is not None:
            from agent_system.llm.factory import close_client
            await close_client(llm_override)
        # The agent is gone or the user may not run it: the turn would be refused anyway.
        raise RuntimeError(f"agent '{agent_name}' cannot run it: {refused.detail}") from None
    except BaseException:
        if llm_override is not None:
            from agent_system.llm.factory import close_client
            await close_client(llm_override)
        raise

    tracker = agent._session_tracker
    await run.claim()
    try:
        # The agent's session lock before the marker, under the run's own id: the run takes it again (a re-entry),
        # and its end lets go. A run that was faster keeps the marker and reads the input, or its end rings again;
        # taken off first, the news went with a run refused at that lock.
        if not await tracker.acquire_session_lock(session_id, run.request_id):
            logger.info("Woken turn of %s: the session is in use here; its input stays for who has it", session_id)
            return
        if not presence.pending(session_id, user_id):
            # A run in between took the input with it (the user's, typed meanwhile): a turn
            # for nothing would cost an LLM call and say nothing.
            logger.info("Woken turn of %s: the input was taken already", session_id)
            return
        await run.begin()
        if on_run_started is not None:
            on_run_started()
        # The job has not run yet, nothing was awaited since. It is told that input waits: what rang for it is
        # delivered (take_for_wake).
        run.task = wake_message(presence.take_for_wake(session_id, user_id))
        logger.info("Woke %s in this process: request %s on agent %s", session_id, run.request_id, agent.name)
        await run.ended()
    finally:
        if tracker.check_session_locked(session_id) == (True, run.request_id):   # no run took it over
            await tracker.release_session_lock(session_id, run.request_id)
        if run.job is None:
            run.leave()
            await run.close_llm()
