"""What a session is doing right now, beside what its file says: GET /api/sessions/{id} served from a run in flight,
and the runs of other processes the ``/active`` poll cannot see.

Split from session_endpoints, which keeps the routes: what is here reads the
trackers, the background jobs and session presence, not the session store.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from agent_system.servers.agent.components.status_forwarding import said_by
from agent_system.services.background_job_manager import get_background_job_manager

logger = logging.getLogger(__name__)


async def _run_progress(request_id: Optional[str]) -> tuple[Optional[int], bool]:
    """How many events the run behind ``request_id`` has sent so far, and whether it has answered.

    (None, False) for a run nobody counts. A sub-agent's run has no job, but what it says is kept
    (status_forwarding.RunSaid) and followed from there (api/event_routes): the count is that record's, and whether
    it has answered is not told. Both read at one moment: the answer a client skips past is the one this says was sent.
    """
    if not request_id:
        return None, False
    try:
        job = await get_background_job_manager().get_job(request_id)
        if job is None:
            said = said_by(request_id)
            return (said.count, False) if said is not None else (None, False)
    except Exception as err:  # noqa: BLE001 -- a missing job manager is not a failed session load
        logger.debug("Could not read the event count for %s: %s", request_id, err)
        return None, False
    return job.events_emitted, job.answered


def merged_vars(stored: Any, tracker: Any, session_id: str) -> Dict[str, Any]:
    """A session's template variables as its next turn sees them: the stored ones, the running agent's on top."""
    merged = dict(stored) if isinstance(stored, dict) else {}
    try:
        merged.update(tracker.get_session_template_vars(session_id) or {})
    except Exception as e:  # noqa: BLE001 - no tracker, or one that cannot say: the stored ones are what there is
        logger.debug("Could not read the live template vars of %s: %s", session_id, e)
    return merged


async def _in_flight(tracker: Any, session_id: str) -> tuple[bool, Optional[str]]:
    """Whether a run of this session is under way, and its request id where that is known.

    The session lock says so until the run's final save. Its session-end hooks run after that, and what it says is
    still followed: a load in between without the count of what the run has sent would have the chat replay the
    whole run below the turn it just read. So a job of the session, or a sub-agent's run, counts until it is over.
    """
    try:
        is_running, request_id = tracker.check_session_locked(session_id)
        # An append or /undo holds it for a moment: no run, and whatever live state the
        # session has left is a finished run's -- a turn put back since came back with it.
        if is_running and not getattr(tracker, "held_by_a_writer", lambda _: False)(session_id):
            return True, request_id
        running = (await get_background_job_manager().active_sessions()).get(session_id) or {}
        if running.get("attachable") and tracker.get_session_for_request(running["request_id"]) == session_id:
            return True, running["request_id"]
        for request_id in tracker.requests_of_session(session_id):
            said = said_by(request_id)
            if said is not None and not said.ended:
                return True, request_id
    except Exception as e:
        logger.debug("Could not read the session lock for %s: %s", session_id, e)
    return False, None


async def serve_live_state(session: Dict[str, Any], session_id: str, session_agent: Any) -> None:
    """Put into *session* (a record as loaded) what the agent running it holds and the file does not yet.

    The stored messages end at the last finished turn, so a session with a run in flight is served from the run's
    live copy. Gated on the run and not on that copy being there: it outlives its run.
    """
    from agent_system.services.session_service import _add_estimated_tokens, _msg_to_dict

    tracker = session_agent._session_tracker
    is_running, request_id = await _in_flight(tracker, session_id)
    if is_running:
        try:
            live = session_agent.get_live_conversation(session_id)
        except Exception as e:
            logger.debug("Could not read live messages for %s: %s", session_id, e)
            live = None
        # What the person wrote into the run and its next step has yet to take. Read with the live copy, no await
        # between: that step refreshes the copy at once (_begin_step), so each message is in exactly one of the two.
        try:
            waiting = tracker.appended_waiting(request_id) if request_id else []
        except Exception as e:
            logger.debug("Could not read the waiting messages of %s: %s", request_id, e)
            waiting = []
        if live:
            messages = [_msg_to_dict(m) for m in live]
            # How much of the run's stream these messages account for, their answer included: a client that attaches
            # next skips just that much. Read right after them, before the await below: what the run sends meanwhile
            # would count as seen without being in them.
            session["live_events_seen"], session["live_run_answered"] = await _run_progress(request_id)
            # As the stored messages carry them, for the panel's sum. Off the loop: the estimator probes media files.
            await asyncio.to_thread(_add_estimated_tokens, messages)
            session["messages"] = messages
        if waiting:
            session["pending_messages"] = [_msg_to_dict(m) for m in waiting]

    # The variables are stored with the messages of a turn: before the first save only the tracker has them.
    live_vars = merged_vars(session.get("context_vars"), tracker, session_id)
    if live_vars:
        session["context_vars"] = live_vars


def _add_sessions_running_elsewhere(wanted: List[str], user_id: str, agent,
                                    answer: Dict[str, Any]) -> None:
    """The runs of other processes, which ``active_sessions()`` cannot see -- a terminal's, or one presence woke as
    ``agent-cli run --woken``. Read from the lock files, and told without a request id and not attachable: their
    events never reach this process, a client can only say so and read the session again once they are over.

    Asked of the directory, not of each id: a lock file exists only while somebody holds the session, so the usual
    answer costs one ``scandir``. Called off the loop all the same: the directory holds every sub-agent's session.
    Those are left out here; one run by this process is already in ``answer``. Presence looks in the asking user's
    own directory, so a session of somebody else is not found.
    """
    from agent_system.core.session_presence import presence_for

    # No guard on `agent` being None: presence_for(None) is None, which is the
    # same answer one line further down. A second check would read like it
    # caught something this one does not.
    presence = presence_for(getattr(agent, "system_config", None))
    if presence is None:      # off, or no agent registered: nothing holds anything
        return
    # No catch: list_for_user swallows the OSErrors it can meet (an unreadable
    # directory answers "nobody holds anything") -- one here would never run.
    # Asked before the listing as well as after: this runs off the loop, and the loop may take or let go of a hold
    # meanwhile. A hold of this process seen by the probe is one it had before or still has after; the gap left is one
    # taken and let go again within the listing, which then reads as elsewhere for one poll.
    here_before = {s for s in wanted if presence.held_here(s, user_id)}
    held = {s["session_id"]: s for s in presence.list_for_user(user_id)}
    for session_id in wanted:
        if session_id in answer:
            continue          # this process knows it better, and can be followed
        state = held.get(session_id)
        if state is None:
            continue
        # Held by THIS process, with no job or tracker entry for it: the gaps
        # between a run's tracker letting go and its presence hold doing so --
        # the save, the session-end hooks -- and an append being persisted. A
        # probe of the lock cannot tell that from another process, and reading
        # it as one refused a delete "because another process works on it".
        if session_id in here_before or presence.held_here(session_id, user_id):
            continue
        answer[session_id] = {"request_id": None,
                              "agent_name": state.get("agent") or None,
                              "attachable": False,
                              "answered": False,
                              "elsewhere": True}
