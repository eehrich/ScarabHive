"""
Session and request tracking for agent execution.

This module handles:
- Request-to-session mapping
- Message appending to active requests
- Message appending to persisted sessions
- Draining appended messages during execution

The session lock protocol is in session_locks.py (a mixin of SessionTracker), the
queries over the sessions of every agent's tracker in session_tree.py.
"""
from __future__ import annotations

import asyncio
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


def is_volatile_note(msg: object) -> bool:
    """A developer note bound to the one call it was built for.

    Deliberately NOT ``message_roles.is_injected_note``, which also matches a
    marked ``user`` message. One of those is a hook's scripted follow-up -- a
    turn somebody is meant to have said, and a pipeline reads it back out of the STORED
    transcript by its configured text. Widening this predicate would delete it.
    """
    return (getattr(msg, "role", None) == DEVELOPER
            and bool(getattr(msg, "injected_by", None)))


def answered_history(messages: List[ChatMessage]) -> List[ChatMessage]:
    """*messages* without the volatile notes no answer of the model follows.

    A note the model answered stays, byte for byte where it stood: the next
    request of the session then starts with the prefix the last one sent, and
    the provider's cache reads it back. Dropping every note broke that prefix at
    the first one on every request (measured: 51 of 54 request boundaries of
    one agent, a sixth of its prompt tokens uncached). What the model answered
    is done; the loop's own requests also name their request ("this request
    has reached its maximum number of steps").

    A note after the last answer was never answered -- "provide your final
    answer NOW, do NOT use any tools" in front of a run that ended without one
    -- and resumed, it would be the last instruction the model reads before
    whatever the person asks next. It goes; it stood at the tail, so the cache
    loses nothing by it.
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
    """Manages request/session lifecycle and message appending.

    Responsibilities:
    - Track active requests and their associated sessions
    - Allow appending messages to active requests (for multi-turn conversations)
    - Allow appending messages directly to sessions
    - Drain pending appended messages during execution loops

    Concurrency: the append/drain/session-lock paths guard their check-then-act
    sequences with an asyncio.Lock; the remaining accessors are plain dict
    operations (atomic per event-loop step, no lock needed as long as callers
    don't await between check and act).

    Note: The _active_requests dict is shared with AgentRequestManager to ensure
    both components work with the same request entries.
    """

    def __init__(self, active_requests: Optional[Dict[str, Dict[str, Any]]] = None):
        """Initialize the session tracker.

        Args:
            active_requests: Shared active requests dict (from AgentRequestManager).
                           If None, creates its own dict (for testing).
        """
        # Active requests: request_id -> {'cancel': Event(), 'message_event': Event(), 'appended': List[ChatMessage]}
        # Note: We only manage the 'appended' list and 'message_event' here
        # The 'cancel' event is managed by AgentRequestManager
        # This dict is SHARED with AgentRequestManager for coordination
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

        # Persisted sessions: session_id -> List[ChatMessage]
        self._sessions: Dict[str, List[ChatMessage]] = {}

        # Session metadata: session_id -> Dict[str, Any] (user_id, etc.)
        self._session_metadata: Dict[str, Dict[str, Any]] = {}

        # Titles the caller gave a session its run starts: session_id -> title,
        # until a save has written it. Not in the metadata -- the API sets that
        # dict anew on every event of a new session's run.
        self._titles_to_write: Dict[str, str] = {}

        # Session template vars: session_id -> Dict[str, Any] (workflow_phase, book_id, etc.)
        # CRITICAL: These are SESSION-SCOPED, not shared across sessions using same agent
        self._session_template_vars: Dict[str, Dict[str, Any]] = {}

        # Request-to-session mapping: request_id -> session_id
        self._request_to_session: Dict[str, str] = {}

        # Session-level locks: session_id -> asyncio.Lock
        # Prevents multiple parallel requests from modifying the same session simultaneously
        self._session_locks: Dict[str, asyncio.Lock] = {}

        # Track which request owns which session lock: session_id -> request_id
        self._session_lock_owners: Dict[str, str] = {}
        # The sessions whose lock a writer owns (acquire_session_lock(writer=True)): waited for, not refused
        self._session_lock_writers: set[str] = set()
        # Set when a session's writer is done: what waits for it asks again then
        self._session_lock_written: dict[str, asyncio.Event] = {}

        # How many requests hold or wait on a session's lock: session_id -> count.
        # The lock goes with the last of them (_let_go_of_session_lock). Kept for
        # good, every session ever run -- each one-shot call's ephemeral session
        # included -- left its lock for the life of the process.
        self._session_lock_users: Dict[str, int] = {}

        # Compacted messages pending to be applied: session_id -> List[ChatMessage]
        # When a compaction tool runs mid-request, it stores the compacted messages here.
        # The agent will use these instead of the request's local messages when persisting.
        self._compacted_messages: Dict[str, List[ChatMessage]] = {}

        # Sessions whose start hooks have run: one taken back to no messages (/undo) is not new
        self._started: set[str] = set()
        # Sessions that held messages in this process: only such a one is empty on purpose
        self._held: set[str] = set()
        # When a request last opened a session for a run of its own (mark_opened): a serial number
        self._openings: Dict[str, int] = {}
        self._opening_serial = 0
        # Who collects the messages appended to a session (watch_appends): one list per watcher
        self._append_watchers: dict[str, list[list[ChatMessage]]] = {}

        # Lock for concurrent access (appends/drains/lock bookkeeping)
        self._lock = asyncio.Lock()
        _trackers.add(self)

    async def is_request_active(self, request_id: str) -> bool:
        """Check if a request is currently active (still running).
        
        Used by the status endpoint to determine if a request is still processing.
        
        Args:
            request_id: The request ID to check
            
        Returns:
            True if the request is active, False otherwise
        """
        async with self._lock:
            return request_id in self._active_requests

    async def append_user_message(self, request_id: str, content: str) -> bool:
        """
        Append a user message to an active request's conversation.

        Args:
            request_id: The request ID to append to
            content: The message content

        Returns:
            True if appended successfully, False if request not found
        """
        logger.debug("Append request received for request_id=%s: %s", request_id, content[:50])
        async with self._lock:
            if request_id in self._active_requests:
                entry = self._active_requests[request_id]
                if isinstance(entry, dict):
                    try:
                        msg = new_user_message(content)
                        entry.setdefault('appended', []).append(msg)
                        self._tell_watchers(self._request_to_session.get(request_id), msg)
                        # Notify run_events if it's waiting
                        try:
                            entry['message_event'].set()
                        except Exception as e:
                            logger.debug(f"Failed to set message event: {e}")
                        logger.debug("Message appended to active request %s", request_id)
                        return True
                    except Exception as e:
                        logger.debug("Failed to append message to request %s: %s", request_id, e)
                        return False
        logger.debug("Request %s not found for append", request_id)
        return False

    def active_sessions(self) -> Dict[str, str]:
        """Every session this server is running right now: session_id -> request_id.

        The same ownership ``check_session_locked`` answers for one session, for
        all of them at once -- the sidebar asks "which of these is busy", and
        asking per row would be one call per visible node.

        A plain snapshot, taken without the async lock on purpose: the caller is
        a UI poll, and a session that starts or ends between two polls is shown
        one tick later either way. Blocking the run loop's lock for that would
        buy nothing.
        """
        return dict(self._session_lock_owners)

    async def append_to_session(self, session_id: str, content: str) -> bool:
        """
        Append a user message directly to a persisted session.

        Args:
            session_id: The session ID to append to
            content: The message content

        Returns:
            True if appended successfully, False if session not found
        """
        logger.debug("Session append request for session_id=%s: %s", session_id, content[:50])
        async with self._lock:
            if session_id in self._sessions:
                try:
                    msg = new_user_message(content)
                    self._sessions[session_id].append(msg)
                    self._tell_watchers(session_id, msg)
                    logger.debug("Message appended to session %s", session_id)
                    return True
                except Exception as e:
                    logger.debug("Failed to append message to session %s: %s", session_id, e)
                    return False
        logger.debug("Session %s not found for append", session_id)
        return False

    async def drain_appended_messages(self, request_id: str, messages: List[ChatMessage]) -> List[ChatMessage]:
        """
        Drain any appended messages for a request and add them to the conversation.

        Args:
            request_id: The request ID to drain messages from
            messages: The current message list to extend

        Returns:
            The updated messages list with appended messages added
        """
        async with self._lock:
            entry = self._active_requests.get(request_id)
            if isinstance(entry, dict):
                appended = entry.get('appended', [])
                if appended:
                    messages.extend(appended)
                    entry['appended'] = []
                    logger.debug("Drained %d appended messages for request %s", len(appended), request_id)
                    # Clear message_event
                    try:
                        entry['message_event'].clear()
                    except Exception as e:
                        logger.debug(f"Failed to clear message event: {e}")
        return messages

    def has_appended(self, request_id: str) -> bool:
        """Whether a message appended to the active request waits for its next
        step (append_user_message, not yet drained): a person wrote into the
        run. A tool that waits for that person (ask_user) stops waiting then."""
        entry = self._active_requests.get(request_id)
        return isinstance(entry, dict) and bool(entry.get('appended'))

    def appended_waiting(self, request_id: str) -> List[ChatMessage]:
        """The messages appended to the active request that wait for its next step, oldest first -- a copy. A
        reader loading the session meanwhile shows them: they are in neither its file nor the live messages."""
        entry = self._active_requests.get(request_id)
        return list(entry.get('appended') or []) if isinstance(entry, dict) else []

    def register_request(self, request_id: str, session_id: str, request_entry: Dict[str, Any]) -> None:
        """
        Register a new active request's session mapping.

        Args:
            request_id: The request ID
            session_id: The associated session ID
            request_entry: The request entry dict (should already be in shared _active_requests)

        Note: The request_entry should already be registered in the shared _active_requests
        dict by AgentRequestManager. This method only sets up the session mapping.
        """
        # Verify the entry exists in shared dict (defensive check)
        if request_id not in self._active_requests:
            # If not already there, add it (shouldn't happen in normal flow)
            self._active_requests[request_id] = request_entry
            logger.debug("Request entry added to shared dict for %s (unexpected)", request_id)

        # Ensure session exists
        self._sessions.setdefault(session_id, [])
        # Map request to session
        self._request_to_session[request_id] = session_id
        self._forget_ended_requests()

    #: How many ended requests keep their request -> session mapping. It outlives the request on purpose -- an
    #: append to a run that ended a moment ago still finds its session (app: /events/{id}/append falls back to
    #: it), and the admin view and the job manager name a finished job's session -- but kept for every request,
    #: a one-shot call's included (hundreds per pipeline run), it grew for the life of the process.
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
        """
        Unregister an active request and release session lock if held.

        Args:
            request_id: The request ID to remove
        """
        # Release session lock if this request owns it
        session_id = self._request_to_session.get(request_id)
        if session_id:
            # Check if this request owns the lock and release it synchronously
            # (called during cleanup, async not needed here)
            if session_id in self._session_lock_owners and self._session_lock_owners[session_id] == request_id:
                del self._session_lock_owners[session_id]
                self._written(session_id)
                if session_id in self._session_locks:
                    lock = self._session_locks[session_id]
                    if lock.locked():
                        lock.release()
                        logger.info("Released session lock for %s during unregister of request %s", 
                                  session_id, request_id)
                self._let_go_of_session_lock(session_id)
        
        # Remove request tracking
        self._active_requests.pop(request_id, None)
        self._request_to_session.pop(request_id, None)
        if session_id:
            self._discard_once_let_go(session_id)

    def get_session_for_request(self, request_id: str) -> Optional[str]:
        """
        Get the session ID associated with a request.

        Args:
            request_id: The request ID

        Returns:
            The session ID, or None if not found
        """
        return self._request_to_session.get(request_id)

    def requests_of_session(self, session_id: str) -> List[str]:
        """The requests this tracker has run (or runs) in ``session_id``, ended ones it still keeps among them."""
        return [request_id for request_id, sid in list(self._request_to_session.items()) if sid == session_id]

    def get_session_messages(self, session_id: str) -> List[ChatMessage]:
        """
        Get the persisted messages for a session.

        Args:
            session_id: The session ID

        Returns:
            The session's message history (empty list if session not found)
        """
        return self._sessions.get(session_id, [])

    def set_session_messages(self, session_id: str, messages: List[ChatMessage]) -> None:
        """
        Set the persisted messages for a session.

        A volatile developer note (what the RUN told the model: a budget, a
        deadline, the state a job reached; it carries ``injected_by``) goes in
        once the model answered it, and not before (``answered_history``). A
        developer note WITHOUT that marker was placed deliberately and is kept.

        The rule sits HERE, in the one funnel, and not in the caller that
        filters system messages: five places write session messages, and only
        one of them filters anything.

        Args:
            session_id: The session ID
            messages: The messages to persist
        """
        kept = answered_history(messages)
        self._sessions[session_id] = kept
        if kept:
            self._held.add(session_id)

    def set_compacted_messages(self, session_id: str, messages: List[ChatMessage] | None) -> None:
        """
        Set compacted messages to be used instead of request messages when persisting.
        
        When a compaction/summarization tool runs mid-request, the local request
        messages list cannot be directly modified. This stores the compacted messages
        so the agent can use them when persisting the session at end of request.

        Args:
            session_id: The session ID
            messages: The compacted messages to use, or None to clear
        """
        if messages is None:
            # Clear by removing from dict
            self._compacted_messages.pop(session_id, None)
            logger.debug(f"Cleared compacted messages for session {session_id}")
        else:
            self._compacted_messages[session_id] = messages
            logger.debug(f"Set {len(messages)} compacted messages for session {session_id}")

    def get_compacted_messages(self, session_id: str) -> Optional[List[ChatMessage]]:
        """
        Get pending compacted messages for a session.

        Args:
            session_id: The session ID

        Returns:
            The compacted messages if any, None otherwise
        """
        return self._compacted_messages.get(session_id)

    def clear_compacted_messages(self, session_id: str) -> None:
        """
        Clear pending compacted messages for a session.
        Called after the compacted messages have been applied.

        Args:
            session_id: The session ID
        """
        self._compacted_messages.pop(session_id, None)

    def discard_session(self, session_id: str) -> None:
        """
        Drop every trace of a session.

        Used for the ephemeral sessions that stateless one-shot calls create:
        without this the tracker would keep one growing entry per call (a
        per-segment agent runs hundreds of times per pipeline run).

        Args:
            session_id: The session ID
        """
        if self.run_has(session_id):
            # A run has it: taken from under it, the run went on without its metadata, and its final save found
            # nothing to save. It goes once that run lets go (release_session_lock).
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
        # The sessions this agent's runs on it called agents below as tools (Agent.tool_session_id) go with it,
        # from whichever agent's tracker -- a throwaway caller leaves nothing in any agent's memory -- and
        # theirs in turn with them. Not one whose run still has it (the caller's run was cancelled, its tool
        # call runs on): taken from under it, its final save found no metadata. It goes once that run lets go.
        # Nor one a write has (an append: it reads the session back after it appended, to save it) -- any
        # holder of the lock, for a moment only.
        self._orphans.discard(session_id)
        if self.on_discard is not None:
            self.on_discard(session_id)
        for tracker, child in _children(session_id, self.agent_name):
            if tracker.check_session_locked(child)[0]:
                tracker._orphans.add(child)
            else:
                tracker.discard_session(child)

    def mark_opened(self, session_id: str) -> None:
        """A request opened the session for a run of its own (SessionService.open_for_run) -- also one that left
        the tracker as it was, because a run of this agent had it: that request runs on what the tracker holds
        once its run gets the session lock, so nobody may drop the session from here meanwhile (last_opened)."""
        self._opening_serial += 1
        self._openings[session_id] = self._opening_serial

    def last_opened(self, session_id: str) -> Optional[int]:
        """The serial number of the session's last opening (mark_opened), None when it was not opened since it
        came into the tracker. Another number than the one a request saw after its own opening: somebody opened
        it since."""
        return self._openings.get(session_id)

    def forget_if_untouched(self, session_id: str, opening: Optional[int], holder: Optional[str] = None) -> bool:
        """Drop a stored session once its run is settled (discard_session): the next run reads it from disk. Kept,
        every session a shared agent ran stayed in memory for the life of the process. True when it went.

        Not one another request of this process has opened since ``opening`` (what last_opened said after the
        caller's own opening, or before its run), even if that run has not begun: an opening while a run has the
        session leaves the tracker as it is (open_for_run, in use), and its run then runs on what the tracker
        holds -- dropped from under it, on nothing, and its save replaced the conversation. Nor one another run
        has right now (its lock; ``holder``: the caller's own request id, whose lock does not count)."""
        locked, owner = self.check_session_locked(session_id)
        if self.last_opened(session_id) != opening or (locked and owner != holder):
            return False
        self.discard_session(session_id)
        return True

    def watch_appends(self, session_id: str) -> list[ChatMessage]:
        """A list that collects every message appended to the session from now on until unwatch_appends: beside
        its runs (append_to_session) and handed to a run of it (append_user_message). A request that settles the
        session after its run -- openai_api's AgentTurn, which puts back a turn its client never got -- keeps
        them: they are the user's, not the turn's. Kept only while somebody watches, so nothing grows with the
        sessions of the process."""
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
        """
        Mark a session as started.

        Returns:
            True the first time: the session has neither started before nor holds
            messages (a history loaded from the store is a started session too).
        """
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
        """
        Set metadata for a session (e.g., user_id).

        Args:
            session_id: The session ID
            metadata: Metadata dict (user_id, agent_name, etc.)
        """
        self._session_metadata[session_id] = metadata

    def get_session_metadata(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Get metadata for a session.

        Args:
            session_id: The session ID

        Returns:
            Metadata dict or None if not found
        """
        return self._session_metadata.get(session_id)

    def set_session_template_vars(self, session_id: str, template_vars: Dict[str, Any]) -> None:
        """
        Set session-scoped template variables (e.g., workflow_phase, book_id).
        
        CRITICAL: These are isolated per session, not shared across sessions
        using the same agent singleton. This prevents cross-session contamination.

        Args:
            session_id: The session ID
            template_vars: Template variables dict
        """
        if session_id not in self._session_template_vars:
            self._session_template_vars[session_id] = {}
        self._session_template_vars[session_id].update(template_vars)
        logger.debug(f"Set session template vars for {session_id}: {list(template_vars.keys())}")

    def get_session_template_vars(self, session_id: str) -> Dict[str, Any]:
        """
        Get session-scoped template variables.

        Args:
            session_id: The session ID

        Returns:
            Template variables dict (empty dict if not found)
        """
        return self._session_template_vars.get(session_id, {})

    def clear_session_template_vars(self, session_id: str) -> None:
        """
        Clear session-scoped template variables.

        Args:
            session_id: The session ID
        """
        self._session_template_vars.pop(session_id, None)

    def has_session(self, session_id: str) -> bool:
        """
        Check if a session exists.

        Args:
            session_id: The session ID

        Returns:
            True if session exists, False otherwise
        """
        return session_id in self._sessions

    def get_all_session_ids(self) -> List[str]:
        """
        Get all session IDs.

        Returns:
            List of session IDs
        """
        return list(self._sessions.keys())

    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session completely.

        Args:
            session_id: The session ID to delete

        Returns:
            True if session was deleted, False if it didn't exist
        """
        deleted = False
        if session_id in self._sessions:
            del self._sessions[session_id]
            deleted = True
        
        # Also clear any pending compacted messages
        self._compacted_messages.pop(session_id, None)
        
        # Clear metadata to prevent memory leak
        self._session_metadata.pop(session_id, None)
        self._titles_to_write.pop(session_id, None)
        
        # Clear session template vars to prevent memory leak
        self._session_template_vars.pop(session_id, None)
        self._started.discard(session_id)
        self._held.discard(session_id)
        self._openings.pop(session_id, None)
        self._orphans.discard(session_id)  # gone already: nothing is left to drop once its run lets go
        self._discard_on_release.discard(session_id)
        
        # Clear session locks to prevent memory leak
        if session_id in self._session_lock_owners:
            del self._session_lock_owners[session_id]
        self._written(session_id)
        # And who counted on the lock: a run still holding it releases into an
        # owner that is gone and forgets nothing, so a count left here kept every
        # later lock of this session for good.
        self._session_lock_users.pop(session_id, None)
        if session_id in self._session_locks:
            lock = self._session_locks.pop(session_id)
            # Release lock if still held (defensive)
            if lock.locked():
                try:
                    lock.release()
                except RuntimeError:
                    pass  # Already released
        
        return deleted

    def clear(self) -> None:
        """
        Clear all sessions and request mappings.
        Used during shutdown or reset operations.
        """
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
        self._session_locks.clear()
        self._session_lock_owners.clear()
        for session_id in list(self._session_lock_writers):
            self._written(session_id)
        self._session_lock_users.clear()
