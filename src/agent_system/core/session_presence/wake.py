"""Waking a session for work that outlived the turn which started it: the async layer over SessionPresence.notify()
(presence.py) that the plugins with background work call.

wake_blocked() says up front whether a wake is ruled out; wake_session() rings the session once the work is over,
until a turn was told or nobody waits for the news any more.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Any, Awaitable, Callable, Optional, Union

from .presence import STOPPED, presence_for, stopped_by_user
from .process import wake_depth

logger = logging.getLogger(__name__)

#: The one reason that is a setting rather than a fault: a wake blocked for it is not worth a warning.
PRESENCE_OFF = "session presence is off (config: session_presence.enabled)"

#: Whether this process ends with its run (process_ends_with_its_run): agent-run, a one-shot agent-cli run, a woken
#: run. Work it started in the background goes down with it, and nothing is left to wake anybody.
_ENDS_WITH_ITS_RUN = False


def process_ends_with_its_run(ends: bool = True) -> None:
    """Mark this process as one that ends with its run -- a one-shot entry point, before the run; ``False`` in its
    ``finally`` (a test process runs many)."""
    global _ENDS_WITH_ITS_RUN
    _ENDS_WITH_ITS_RUN = ends


def wake_blocked(system_config: Any, session_id: str, user_id: str, outlives_the_process: bool = False) -> str:
    """Why waking this session is ruled out already, or "" when it is not. Asked before long work starts, so whoever
    wants to be woken can be told to poll instead; the wording reaches the model that asked.

    "" is no promise, and polling stays the fallback: a process that is killed takes the work with it, and a
    sub-agent's session is never woken -- finding that out means parsing its whole conversation, so it is left to
    ``wake_session``. ``outlives_the_process``: the work does not live in this process (a watch stored on disk, work
    that has already ended) and is not refused because the process ends with its run.
    """
    blocked = _ruled_out(system_config, session_id, user_id)
    if blocked or outlives_the_process or not _ENDS_WITH_ITS_RUN:
        return blocked
    # Only up front: work that ends while this run still lasts rings as ever (wake_session), and the run's
    # release() wakes the session in a process of its own for it.
    return ("this process ends with its run (a one-shot agent-run or agent-cli run) and takes work it started "
            "in the background with it")


def _ruled_out(system_config: Any, session_id: str, user_id: str) -> str:
    """What rules a wake out whenever it is asked: up front (wake_blocked) and when the work ends (wake_session)."""
    presence = presence_for(system_config)
    if presence is None:
        return PRESENCE_OFF
    if not session_id or not user_id:
        # Both are injected per tool call (tool_call_contract.inject_runtime_params): missing means no session.
        return "this call belongs to no session, so there is nobody to wake"
    depth = wake_depth()
    if depth >= presence.max_wake_depth:
        if presence.max_wake_depth == 0:
            return "waking is switched off (config: session_presence.max_wake_depth is 0)"
        return (f"this run was itself woken, {depth} deep, and the wake chain stops at "
                f"max_wake_depth={presence.max_wake_depth}")
    return ""


#: Rung every WAKE_RETRY_SECONDS for the first WAKE_RETRIES rings, every WAKE_LATER_SECONDS after that.
#: A session that stays marked stopped is left alone after WAKE_RETRIES rings.
WAKE_RETRY_SECONDS = 10.0
WAKE_RETRIES = 30
WAKE_LATER_SECONDS = 60.0
#: How often a session is woken for one piece of news. A turn that never takes the input (its agent cannot run
#: any more) would be started for ever.
WAKE_TRIES = 3

#: notify()'s answers after which a turn should take the input, now or once the session is let go. None of them
#: says that one did: the ringing goes on until a turn was told.
RING_AGAIN = frozenset({"delivered_next_step", "woke_session", "being_woken"})


async def _asks_for_it(still_needed: Callable[[], Union[bool, Awaitable[bool]]],
                       session_id: str, what: str) -> bool:
    """``still_needed``'s answer, awaited where it is an awaitable. A guard that raises (a session file read
    half-written) counts as still needed: ringing on costs at most a woken run, stopping loses the news."""
    try:
        needed = still_needed()
        if inspect.isawaitable(needed):
            needed = await needed
        return bool(needed)
    except Exception as error:
        logger.warning("Could not ask whether %s still waits for %s, ringing on: %s",
                       session_id, what or "finished work", error)
        return True


async def wake_session(system_config: Any, session_id: str, user_id: str,
                       what: str = "",
                       still_needed: Optional[Callable[[], Union[bool, Awaitable[bool]]]] = None,
                       started_by: Optional[str] = None) -> str:
    """Tell a session that something it has been waiting for is over: a sub-agent, a background command.

    ``what`` names the work, to the woken turn and in the log. For news that lives in no store: input that a hook
    hands over at the session's next step needs a notify() only.

    Rings until a turn was told ``what`` (SessionPresence.woken_for): a session that is held takes the ring without
    being told, and may be held for hours. It ends without that when the run that started the work was stopped, when
    the session stays marked stopped (WAKE_RETRIES rings; its user's next run lifts the mark) or its files refuse for
    as long, when its turns never take the input (WAKE_TRIES wakes), and when notify() says that nobody can be woken.

    ``still_needed`` ends it too, once the caller has read the result by itself: asked before every ring after the
    first, it may answer with an awaitable. Pass it whenever the caller can tell, or a result that was read costs a
    woken turn.

    ``started_by``: the run that started the work, by default the one this task inherited
    (tools/status.current_request_id); a task that was started elsewhere or read another run's stream has to say.

    Returns notify()'s last status -- "queued" for a session given up -- or "" when nothing was done. Never raises but
    for a cancellation: the work is over, and a failed wake must not have it recorded as failed.
    """
    try:
        blocked = _ruled_out(system_config, session_id, user_id)
        if blocked:
            report = logger.debug if blocked == PRESENCE_OFF else logger.warning
            report("Not waking %s for %s: %s", session_id, what or "finished work", blocked)
            return ""
        presence = presence_for(system_config)
        if started_by is None:
            from ...tools.status import current_request_id
            started_by = current_request_id.get() or ""
        # In threads, here and below: presence reads and writes lock files and may start a process.
        reason = what or "finished work"
        state, note, told = "", "", False
        # Read before the first ring: what a turn was told before that is not this news.
        since = await asyncio.to_thread(presence.wake_stamp, session_id, user_id)
        rings = in_vain = wakes = 0
        task = asyncio.current_task()
        while not told:
            # Before every ring: a run the user starts meanwhile lifts the session's mark, but does not want this.
            if stopped_by_user(started_by):
                state, note = "queued", STOPPED
                break
            if wakes == WAKE_TRIES:
                state, note = "queued", "woken again and again, and no turn took the input"
                break
            refused = False
            try:
                state, note = await asyncio.to_thread(presence.notify, session_id, user_id, reason)
            except OSError as error:   # a file another program has open: nobody was told yet
                state, note, refused = "queued", str(error), True
            rings += 1
            # Neither may last for ever: a session that stays marked stopped, a file that keeps refusing.
            in_vain = in_vain + 1 if refused or note == STOPPED else 0
            if (state not in RING_AGAIN and not in_vain) or in_vain > WAKE_RETRIES:
                break
            # Held by a run: that one is not a turn that never takes the input, whatever came before it.
            wakes = 0 if state == "delivered_next_step" else wakes + (state == "woke_session")
            if rings > WAKE_RETRIES and task is not None and task.cancelling():
                # Called by a task on its way out (a job whose cancel is its ending): the loop's end waits for it.
                break
            await asyncio.sleep(WAKE_RETRY_SECONDS if rings <= WAKE_RETRIES else WAKE_LATER_SECONDS)
            # Before the next ring, never after it: rung for news that is read already, a session costs a whole turn.
            if still_needed is not None and not await _asks_for_it(still_needed, session_id, what):
                logger.debug("Stopped ringing %s for %s: nobody waits for it any more", session_id, reason)
                return state
            told = await asyncio.to_thread(presence.woken_for, session_id, user_id, reason, since)

        # The one line an operator has: a ring that was answered is no wake yet, only a turn that was told is.
        if told:
            logger.info("Woke %s for %s", session_id, reason)
        else:
            report = logger.info if note == STOPPED else logger.warning
            report("Did NOT wake %s for %s: %s%s", session_id, reason, state, f" ({note})" if note else "")
        return state
    except Exception as e:
        logger.warning("Could not wake %s for %s: %s", session_id,
                       what or "finished work", e)
        return ""
