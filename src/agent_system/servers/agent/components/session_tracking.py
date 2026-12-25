"""What an agent holds of its sessions in memory: messages, metadata, template vars, which request runs which session,
and the messages a person sends into a run (SessionTracker).

The session lock is in session_locks.py (a mixin of SessionTracker), the queries over the sessions of every agent's
tracker in session_tree.py.
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from ....llm.message_roles import DEVELOPER
from ....llm.models import ChatMessage
from ....llm.text_sanitizer import sanitize_for_llm
from .session_locks import SessionLocks
from .session_tree import (  # noqa: F401 - public here as before: plugins and tests import them from this module
    _append_watches, _children, _parent_held, _trackers, a_run_has, callers_session, held_below,
    message_waits_for, session_chain, sessions_below, unwatch_appended_sessions, watch_appended_sessions,
)


#: Per-task active opening serials so concurrent open_for_run calls on the same session each read their own token.
_task_openings: contextvars.ContextVar[Optional[Dict[tuple[int, str], int]]] = contextvars.ContextVar(
    "_task_openings", default=None)


def is_volatile_note(msg: object) -> bool:
    """A developer note bound to the one call it was built for.

    Not ``message_roles.is_injected_note``, which also matches a marked ``user`` message: a hook's scripted
    follow-up is one, a turn somebody is meant to have said, and it must stay in the stored transcript.
    """
    return (getattr(msg, "role", None) == DEVELOPER
            and bool(getattr(msg, "injected_by", None)))


def answered_history(messages: List[ChatMessage]) -> List[ChatMessage]:
    """*messages* without the volatile notes no answer of the model follows.

    A note the model answered stays, byte for byte where it stood: the next request of the session then starts with
    the prefix the last one sent, and the provider's cache reads it back.

    A note after the last answer ("provide your final answer now", in front of a run that ended without one) would,
    resumed, be the last instruction the model reads before whatever the person asks next. It goes; it stood at the
    tail, so the cache loses nothing by it.
    """
    last_answer = max((i for i, msg in enumerate(messages) if getattr(msg, "role", None) == "assistant"),
                      default=-1)
    return [msg for i, msg in enumerate(messages) if i < last_answer or not is_volatile_note(msg)]


logger = logging.getLogger(__name__)


def new_user_message(text: str) -> ChatMessage:
    """A user turn from plain text, sanitized and stamped now: a run's task, or a
    message handed to a run or a session while it runs."""
    return ChatMessage(role="user", content=sanitize_for_llm(text), timestamp=datetime.now(timezone.utc))


class SessionTracker(SessionLocks):
    """One agent's sessions and the requests that run them.

    Concurrency: every method checks and acts without an await in between, so no other request comes between the
    two.
    """

    def __init__(self, active_requests: Optional[Dict[str, Dict[str, Any]]] = None):
        # request id -> its entry, the dict of the agent's AgentRequestManager: 'cancel' is that one's, the messages
        # under 'appended' are kept here.
        self._active_requests: Dict[str, Dict[str, Any]] = active_requests if active_requests is not None else {}

        # The agent this tracker belongs to (Agent.__init__): the sessions its runs call agents below name it
        # as their parent_agent, and only its own discard of a session takes them along (discard_session).
        self.agent_name: Optional[str] = None
        # Sessions below a session that was discarded while their run had them: they go once it lets go of
        # them (release_session_lock), unless their parent is back by then.
        self._orphans: set[str] = set()
        # Sessions discarded while a run had them (discard_session): they go once that run lets go.
        self._discard_on_release: set[str] = set()
        # Told of every session discard_session drops, once it is dropped: the agent's live state of it
        # goes along (Agent.__init__ sets it).
        self.on_discard: Optional[Callable[[str], None]] = None

        self._sessions: Dict[str, List[ChatMessage]] = {}
        self._session_metadata: Dict[str, Dict[str, Any]] = {}  # user_id, parent_session_id, ...

        # Titles the caller gave a session its run starts, until a save has written it. Not in the metadata: the API
        # sets that dict anew on every event of a new session's run.
        self._titles_to_write: Dict[str, str] = {}

        # What a session's prompts are rendered with (workflow_phase, ...): per session, because the agent is shared
        self._session_template_vars: Dict[str, Dict[str, Any]] = {}

        self._request_to_session: Dict[str, str] = {}

        # The session locks (session_locks.py): which request has which session
        self._session_lock_owners: Dict[str, str] = {}
        # The sessions whose lock a writer owns (acquire_session_lock(writer=True)): waited for, not refused
        self._session_lock_writers: set[str] = set()
        # Set when a session's writer is done: what waits for it asks again then
        self._session_lock_written: dict[str, asyncio.Event] = {}

        # A session's rewritten history until the run takes it over (set_compacted_messages)
        self._compacted_messages: Dict[str, List[ChatMessage]] = {}

        # Sessions whose start hooks have run: one taken back to no messages (/undo) is not new
        self._started: set[str] = set()
        # Sessions that held messages in this process: only such a one is empty on purpose
        self._held: set[str] = set()
        # Active openings per session (mark_opened): a set of serial tokens so overlapping openings and withdrawals
        # cannot orphan a session in memory.
        self._openings: Dict[str, set[int]] = {}
        self._last_opening: Dict[str, int] = {}
        self._opening_serial = 0
        # Who collects the messages appended to a session (watch_appends): one list per watcher
        self._append_watchers: dict[str, list[list[ChatMessage]]] = {}
        _trackers.add(self)

    async def is_request_active(self, request_id: str) -> bool:
        """Whether the request still runs."""
        return request_id in self._active_requests

    async def append_user_message(self, request_id: str, content: str) -> bool:
        """Hand a user message to an active request, which reads it before its next step. False for a request not
        found, or one still waiting for its session: refused the session, it would end with the message in its
        hands."""
        logger.debug("Append request received for request_id=%s: %s", request_id, content[:50])
        entry = self._active_requests.get(request_id)
        if entry is None or 'appended' not in entry:
            logger.debug("Request %s takes no messages", request_id)
            return False
        try:
            msg = new_user_message(content)
        except Exception as e:
            logger.debug("Failed to append message to request %s: %s", request_id, e)
            return False
        entry['appended'].append(msg)
        self._tell_watchers(self._request_to_session.get(request_id), msg)
        logger.debug("Message appended to active request %s", request_id)
        return True

    def active_sessions(self) -> Dict[str, str]:
        """Every session a request of this agent has right now, and which: ``check_session_locked`` for all of them
        at once (the sidebar)."""
        return dict(self._session_lock_owners)

    async def append_to_session(self, session_id: str, content: str) -> bool:
        """Append a user message to a session no run has. False when the tracker does not hold the session."""
        logger.debug("Session append request for session_id=%s: %s", session_id, content[:50])
        if session_id not in self._sessions:
            logger.debug("Session %s not found for append", session_id)
            return False
        try:
            msg = new_user_message(content)
        except Exception as e:
            logger.debug("Failed to append message to session %s: %s", session_id, e)
            return False
        self._sessions[session_id].append(msg)
        self._tell_watchers(session_id, msg)
        logger.debug("Message appended to session %s", session_id)
        return True

    async def drain_appended_messages(self, request_id: str, messages: List[ChatMessage]) -> List[ChatMessage]:
        """``messages`` with what was appended to the request added at its end; nothing waits afterwards."""
        appended = self.appended_waiting(request_id)
        if appended:
            messages.extend(appended)
            self._active_requests[request_id]['appended'] = []
            logger.debug("Drained %d appended messages for request %s", len(appended), request_id)
        return messages

    def has_appended(self, request_id: str) -> bool:
        """Whether a message appended to the active request waits for its next
        step (append_user_message, not yet drained): a person wrote into the
        run. A tool that waits for that person (ask_user) stops waiting then."""
        return bool(self.appended_waiting(request_id))

    def appended_waiting(self, request_id: str) -> List[ChatMessage]:
        """The messages appended to the active request that wait for its next step, oldest first -- a copy. A
        reader loading the session meanwhile shows them: they are in neither its file nor the live messages."""
        return list(self._active_requests.get(request_id, {}).get('appended') or [])

    def register_request(self, request_id: str, session_id: str, request_entry: Dict[str, Any]) -> None:
        """Say that the request runs the session. Its entry is in the shared dict already
        (AgentRequestManager.register_active_request)."""
        if request_id not in self._active_requests:
            self._active_requests[request_id] = request_entry
            logger.debug("Request entry added to shared dict for %s (unexpected)", request_id)

        self._sessions.setdefault(session_id, [])
        self._request_to_session[request_id] = session_id
        self._forget_ended_requests()

    #: How many ended requests keep their request -> session mapping. It outlives the request: an append to a run
    #: that ended a moment ago still finds its session (/events/{id}/append falls back to it), and the admin view
    #: and the job manager name a finished job's session.
    ENDED_REQUESTS_KEPT = 1000

    def _forget_ended_requests(self) -> None:
        """The oldest mappings of ended requests, past ENDED_REQUESTS_KEPT. An active request's never goes: a run
        and whatever waits on its lock (the sub-agent manager) look it up while it lasts."""
        excess = len(self._request_to_session) - self.ENDED_REQUESTS_KEPT
        if excess <= 0:
            return
        for request_id in list(self._request_to_session):
            if excess <= 0:
                break
            if request_id not in self._active_requests:
                del self._request_to_session[request_id]
                excess -= 1

    def unregister_request(self, request_id: str) -> None:
        """Forget the request; it lets go of the session it has."""
        self._active_requests.pop(request_id, None)
        session_id = self._request_to_session.pop(request_id, None)
        if session_id:
            self._let_go(session_id, request_id)

    def get_session_for_request(self, request_id: str) -> Optional[str]:
        """The session the request runs, or ran (ENDED_REQUESTS_KEPT); None for an unknown one."""
        return self._request_to_session.get(request_id)

    def requests_of_session(self, session_id: str) -> List[str]:
        """The requests this tracker has run (or runs) in ``session_id``, ended ones it still keeps among them."""
        return [request_id for request_id, sid in list(self._request_to_session.items()) if sid == session_id]

    def get_session_messages(self, session_id: str) -> List[ChatMessage]:
        """The session's history; an empty list for a session the tracker does not hold."""
        return self._sessions.get(session_id, [])

    def set_session_messages(self, session_id: str, messages: List[ChatMessage]) -> None:
        """Make ``messages`` the session's history.

        A volatile developer note (what the run told the model: a budget, a deadline; it carries ``injected_by``)
        goes in once the model answered it, and not before (``answered_history``); one without that marker is kept.
        The rule is here because every writer of session messages comes through here.
        """
        kept = answered_history(messages)
        self._sessions[session_id] = kept
        if kept:
            self._held.add(session_id)

    def set_compacted_messages(self, session_id: str, messages: List[ChatMessage] | None) -> None:
        """Stage a rewritten history of the session (a compaction, a summary); None clears it.

        A tool cannot change the message list of the run that called it. The run takes this one over at its next
        step, or saves it at its end; outside a run, whoever dispatched the tool does (Agent.dispatch_tool_call).
        """
        if messages is None:
            self._compacted_messages.pop(session_id, None)
            logger.debug(f"Cleared compacted messages for session {session_id}")
        else:
            self._compacted_messages[session_id] = messages
            logger.debug(f"Set {len(messages)} compacted messages for session {session_id}")

    def get_compacted_messages(self, session_id: str) -> Optional[List[ChatMessage]]:
        """The staged history (set_compacted_messages), None when there is none."""
        return self._compacted_messages.get(session_id)

    def clear_compacted_messages(self, session_id: str) -> None:
        """The staged history was taken over."""
        self._compacted_messages.pop(session_id, None)

    def discard_session(self, session_id: str) -> None:
        """Drop every trace of a session from memory, now or, while a run has it, once that run lets go: without its
        metadata its final save would find nothing to save."""
        if self.run_has(session_id):
            self._discard_on_release.add(session_id)
            return
        self._sessions.pop(session_id, None)
        self._session_metadata.pop(session_id, None)
        self._titles_to_write.pop(session_id, None)
        self._session_template_vars.pop(session_id, None)
        self._compacted_messages.pop(session_id, None)
        self._started.discard(session_id)
        self._held.discard(session_id)
        self._openings.pop(session_id, None)
        self._last_opening.pop(session_id, None)
        # The sessions of the agents this agent's runs on it called as tools (Agent.tool_session_id) go with it, from
        # whichever agent's tracker, and theirs in turn with them. One whose lock somebody holds goes once that is
        # over: a run that outlived its caller's, or a write that reads the session back to save it.
        self._orphans.discard(session_id)
        if self.on_discard is not None:
            self.on_discard(session_id)
        for tracker, child in _children(session_id, self.agent_name):
            if tracker.check_session_locked(child)[0]:
                tracker._orphans.add(child)
            else:
                tracker.discard_session(child)

    def mark_opened(self, session_id: str) -> int:
        """A request opened the session for a run of its own (SessionService.open_for_run) -- also one that left
        the tracker as it was, because a run of this agent had it: that request runs on what the tracker holds
        once its run gets the session lock, so nobody may drop the session from here meanwhile (last_opened)."""
        self._opening_serial += 1
        serial = self._opening_serial
        self._openings.setdefault(session_id, set()).add(serial)
        self._last_opening[session_id] = serial
        cur = dict(_task_openings.get() or {})
        cur[(id(self), session_id)] = serial
        _task_openings.set(cur)
        return serial

    def last_opened(self, session_id: str) -> Optional[int]:
        """The serial number of this task's active opening of *session_id*, or else the session's last opening
        (mark_opened), None when it was not opened since it came into the tracker."""
        own = (_task_openings.get() or {}).get((id(self), session_id))
        if own is not None and own in self._openings.get(session_id, ()):
            return own
        return self._last_opening.get(session_id)

    def close_opening(self, session_id: str, opening: Optional[int]) -> None:
        """*opening* is over; the session stays. For a run whose save failed: what the tracker holds is the only
        copy, and the next run that is saved may let it go."""
        active = self._openings.get(session_id)
        if opening is not None and active is not None:
            active.discard(opening)
            if not active:
                self._openings.pop(session_id, None)

    def forget_if_untouched(self, session_id: str, opening: Optional[int], holder: Optional[str] = None) -> bool:
        """Drop a stored session once its run is settled (discard_session); the next run reads it from disk. True
        when it went.

        Not one another request of this process still has open (mark_opened), even if that run has not begun: it
        will run on what the tracker holds (open_for_run), and on an empty one its save would replace the
        conversation. Nor one another run has right now (its lock; ``holder``: the caller's own request id, whose
        lock does not count)."""
        self.close_opening(session_id, opening)
        locked, owner = self.check_session_locked(session_id)
        if self._openings.get(session_id) or (locked and owner != holder):
            return False
        self.discard_session(session_id)
        return True

    def withdraw_opening(self, session_id: str, opening: Optional[int], before: Optional[int] = None) -> None:
        """The run of *opening* will not take place. Removes *opening* and discards the session if no other
        opening or lock remains."""
        if opening is None:
            return
        self.forget_if_untouched(session_id, opening)

    def watch_appends(self, session_id: str) -> list[ChatMessage]:
        """A list that collects every message appended to the session from now on until unwatch_appends: beside
        its runs (append_to_session) and handed to a run of it (append_user_message). A request that settles the
        session after its run -- openai_api's AgentTurn, which puts back a turn its client never got -- keeps
        them: they are the user's, not the turn's."""
        seen: list[ChatMessage] = []
        self._append_watchers.setdefault(session_id, []).append(seen)
        return seen

    def unwatch_appends(self, session_id: str, seen: list[ChatMessage]) -> None:
        watchers = self._append_watchers.get(session_id, [])
        self._append_watchers[session_id] = [other for other in watchers if other is not seen]
        if not self._append_watchers[session_id]:
            del self._append_watchers[session_id]

    def watches_appends(self, session_id: str) -> bool:
        """Whether somebody collects what is appended to the session: a request settling it after its run."""
        return bool(self._append_watchers.get(session_id))

    def _tell_watchers(self, session_id: str | None, message: ChatMessage) -> None:
        for seen in self._append_watchers.get(session_id or "", ()):
            seen.append(message)
        if session_id:
            for appended in _append_watches:
                appended.add(session_id)

    def start_session(self, session_id: str) -> bool:
        """Mark the session as started. True the first time: it has neither started before nor holds messages (a
        history loaded from the store is a started session too)."""
        new = session_id not in self._started and not self._sessions.get(session_id)
        self._started.add(session_id)
        return new

    def emptied(self, session_id: str) -> bool:
        """Whether the session holds no messages although it held some in this process (/undo)."""
        return session_id in self._held and not self._sessions.get(session_id)

    def carry_title(self, session_id: str, title: str) -> None:
        """A title for the next save of *session_id* to write -- then dropped
        (title_written), so a rename after it is not put back."""
        self._titles_to_write[session_id] = title

    def title_to_write(self, session_id: str) -> Optional[str]:
        return self._titles_to_write.get(session_id)

    def title_written(self, session_id: str, title: str) -> None:
        """*title* is on disk: dropped -- unless another was carried meanwhile."""
        if self._titles_to_write.get(session_id) == title:
            del self._titles_to_write[session_id]

    def set_session_metadata(self, session_id: str, metadata: Dict[str, Any]) -> None:
        """Make ``metadata`` (user_id, agent_name, ...) the session's, in place of what it had."""
        self._session_metadata[session_id] = metadata

    def get_session_metadata(self, session_id: str) -> Optional[Dict[str, Any]]:
        return self._session_metadata.get(session_id)

    def set_session_template_vars(self, session_id: str, template_vars: Dict[str, Any]) -> None:
        """Add to what the session's prompts are rendered with, over what is there."""
        if session_id not in self._session_template_vars:
            self._session_template_vars[session_id] = {}
        self._session_template_vars[session_id].update(template_vars)
        logger.debug(f"Set session template vars for {session_id}: {list(template_vars.keys())}")

    def get_session_template_vars(self, session_id: str) -> Dict[str, Any]:
        return self._session_template_vars.get(session_id, {})

    def clear_session_template_vars(self, session_id: str) -> None:
        self._session_template_vars.pop(session_id, None)

    def has_session(self, session_id: str) -> bool:
        """Whether the tracker holds the session; the store may have it all the same."""
        return session_id in self._sessions

    def get_all_session_ids(self) -> List[str]:
        return list(self._sessions.keys())

    def clear(self) -> None:
        """Forget every session, lock and request mapping (shutdown, reset)."""
        self._sessions.clear()
        self._request_to_session.clear()
        self._compacted_messages.clear()
        self._session_metadata.clear()
        self._titles_to_write.clear()
        self._session_template_vars.clear()
        self._started.clear()
        self._held.clear()
        self._openings.clear()
        self._orphans.clear()
        self._discard_on_release.clear()
        self._append_watchers.clear()
        self._session_lock_owners.clear()
        for session_id in list(self._session_lock_writers):
            self._written(session_id)
