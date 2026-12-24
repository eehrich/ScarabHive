"""A request while it runs: cancelling it, messages appended to it, and the live state readers see.

The agent is one instance shared by every request of the process, so what a run holds while it runs
is kept per session: the message list and tool schemas of the current turn, read by compaction tools,
token-counting hooks and a viewer that joins a session mid-run. It goes once the session's last run
and background job have ended (_release_live_state).
See docs/mid_run_message_injection.md for appended messages, docs/cancellation_architecture.md for a
cancel.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ....llm.message_roles import conversation_messages
from ....llm.models import ChatMessage

if TYPE_CHECKING:
    from ..server import Agent

logger = logging.getLogger(__name__)


def _live_field(live_state: Dict[str, Dict[str, Any]], session_id: Optional[str], field: str) -> Any:
    """One field of a session's live state, or None when the session is not tracked or the field not set.

    A function of the state alone, not a method: callers bind get_live_messages and
    get_live_tools_schema to objects that carry only the state."""
    entry = live_state.get(session_id) if session_id else None
    return entry.get(field) if entry else None


class LiveStateMixin:
    """The requests in flight and their live state (see the module docstring).

    Relies on Agent.__init__ for ``_request_manager``, ``_session_tracker``,
    ``_live_state_by_session``, ``_live_state_max_sessions`` and the shared fields for a session that is
    not tracked, ``_current_tools_schema`` and ``_current_held_back_schemas``.
    """

    async def cancel_request(self: Agent, request_id: str) -> bool:
        """Cancel an active request: its run and, through the global CancellationManager, its tools. False when no
        such request is known. See docs/cancellation_architecture.md."""
        return await self._request_manager.cancel_request(request_id)

    def _is_cancelled(self: Agent, request_id: Optional[str]) -> bool:
        """Whether the request has been cancelled."""
        return self._request_manager.is_cancelled(request_id)
    
    async def append_user_message(self: Agent, request_id: str, content: str) -> bool:
        """Append a user message to a running request's conversation; False when no such request runs."""
        return await self._session_tracker.append_user_message(request_id, content)

    async def append_to_session(self: Agent, session_id: str, content: str) -> bool:
        """Append a user message to a persisted session; False when there is no such session."""
        return await self._session_tracker.append_to_session(session_id, content)

    async def _drain_appended_messages(self: Agent, request_id: str, messages: List[ChatMessage],
                                       session_id: Optional[str] = None) -> List[ChatMessage]:
        """Add the messages appended to a request to its conversation, and return that.

        With ``session_id`` the live copy is refreshed at once: a drained message is no longer in the waiting list
        a session load reads (pending_messages), and a load during the model call that follows would find it in
        neither.
        """
        held = len(messages)
        messages = await self._session_tracker.drain_appended_messages(request_id, messages)
        if session_id is not None and len(messages) > held:
            self._set_live_messages(session_id, messages.copy())
        return messages

    async def _take_in_late_messages(self: Agent, request_id: str, session_id: Optional[str],
                                     messages: List[ChatMessage]) -> List[ChatMessage]:
        """Messages appended too late for the run to act on, into its conversation.

        The live copy is refreshed with them: the session load serves it until the run's job has ended, and the chat
        would show the turn without a message its note says was kept.
        """
        held = len(messages)
        messages = await self._session_tracker.drain_appended_messages(request_id, messages)
        if len(messages) > held:
            self._set_live_messages(session_id, messages.copy())
        return messages


    def _set_live_messages(self: Agent, session_id: Optional[str], messages: List[ChatMessage]) -> None:
        """Record the live message list for a session (request-scoped)."""
        if not session_id:
            return
        entry = self._touch_live_state(session_id)
        entry["messages"] = messages
        self._evict_live_state(session_id)

    def _set_live_tools_schema(self: Agent, session_id: Optional[str], tools_schema: List[Dict[str, Any]],
                               held_back: Optional[List[Dict[str, Any]]] = None) -> None:
        """Record a session's live tool schemas, and those tools.deferred holds back from it (get_run_tool_schemas)."""
        self._current_tools_schema = tools_schema
        self._current_held_back_schemas = list(held_back or [])
        if not session_id:
            return
        entry = self._touch_live_state(session_id)
        entry["tools_schema"] = tools_schema
        entry["held_back_schemas"] = self._current_held_back_schemas
        self._evict_live_state(session_id)

    def get_run_tool_schemas(self: Agent, session_id: Optional[str]) -> List[Dict[str, Any]]:
        """Every schema the current run of *session_id* may call: the live list, then every deferred one (a loaded
        one comes twice; a lookup by name finds it either way).

        For a caller that dispatches by name without the model having loaded the tool (tool_script). The shared,
        racy fields answer only when the session is not tracked."""
        entry = self._live_state_by_session.get(session_id) if session_id else None
        if entry is None:
            return list(self._current_tools_schema) + list(self._current_held_back_schemas)
        return list(entry.get("tools_schema") or []) + list(entry.get("held_back_schemas") or [])

    def _touch_live_state(self: Agent, session_id: str) -> Dict[str, Any]:
        """The session's live-state entry, moved to the end: eviction takes the session written longest ago, not the
        one tracked first."""
        entry = self._live_state_by_session.pop(session_id, None) or {}
        self._live_state_by_session[session_id] = entry
        return entry

    def _drop_live_state(self: Agent, session_id: str) -> None:
        """A session dropped from the tracker takes its live state along (SessionTracker.discard_session, which waits
        for a run that has it)."""
        self._live_state_by_session.pop(session_id, None)

    def _a_request_has(self: Agent, session_id: str) -> bool:
        """Whether a request of this agent still has *session_id*: one registered for it (waiting for its lock
        included), or its lock owned by anyone but a write (an append, an /undo: no run)."""
        tracker = self._session_tracker
        locked, _owner = tracker.check_session_locked(session_id)
        if locked and not tracker.held_by_a_writer(session_id):
            return True
        return any(tracker.get_session_for_request(rid) == session_id
                   for rid in self._request_manager.get_active_requests())

    def _release_live_state(self: Agent, session_id: Optional[str]) -> None:
        """A run of *session_id* is over: its live state goes once the session's last run and job are.

        A background job runs on past the run it wraps, and until the job's task has ended the session load
        (api/session_live.py) counts the run as in flight and serves this state with the run's event count.
        With the state gone it would serve the turn off disk without a count, and the chat, joining the job,
        would replay it below: the turn twice. A newer run of the session keeps the state: it is that run's.
        """
        if not session_id or session_id not in self._live_state_by_session:
            return
        try:
            from ....services.background_job_manager import get_background_job_manager
            # A task cancelled before it started ran no wrapper to say it is over: waiting for it would never end.
            jobs = [job for job in get_background_job_manager().running_jobs_of(session_id)
                    if not job.task.done()]
            if jobs:
                for job in jobs:
                    job.task.add_done_callback(lambda _task: self._release_live_state(session_id))
                return
            if not self._a_request_has(session_id):
                self._drop_live_state(session_id)
        except Exception as e:  # a run's last cleanup must not fail on it; eviction bounds what is left
            logger.debug("Could not release the live state of %s: %s", session_id, e)

    def _evict_live_state(self: Agent, keep_session: str) -> None:
        """Bound the per-session live-state dict: least recently written first."""
        if len(self._live_state_by_session) <= self._live_state_max_sessions:
            return
        for sid in list(self._live_state_by_session.keys()):
            if len(self._live_state_by_session) <= self._live_state_max_sessions:
                break
            if sid != keep_session:
                self._live_state_by_session.pop(sid, None)

    def get_live_messages(self: Agent, session_id: Optional[str]) -> Optional[List[ChatMessage]]:
        """Live (current-turn) messages for a session, or None if not tracked.

        None for a tool invoked outside a running step loop, say: fall back to the session tracker then.
        """
        return _live_field(self._live_state_by_session, session_id, "messages")

    def get_live_conversation(self: Agent, session_id: Optional[str]) -> Optional[List[ChatMessage]]:
        """The in-flight messages of a session as a reader should see them.

        ``get_live_messages`` hands out the run's own working list, which opens with the rendered system
        prompt and carries notes of the run the model has not answered yet. Both are dropped here by the
        rules persistence uses (``conversation_messages``, ``answered_history``), so a system message that
        is conversation (an archived_ref, a prune breadcrumb) stays.
        """
        live = self.get_live_messages(session_id)
        if live is None:
            return None
        from ..components.session_tracking import answered_history
        return answered_history(conversation_messages(live))

    def get_live_tools_schema(self: Agent, session_id: Optional[str]) -> Optional[List[Dict[str, Any]]]:
        """Live tool schema for a session, or None if not tracked."""
        return _live_field(self._live_state_by_session, session_id, "tools_schema")
