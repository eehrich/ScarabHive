"""Saving the session a run has: into the tracker, to disk, and by checkpoints while it runs.

_persist_conversation is the one sequence that writes a run's conversation, at the start of the turn,
after an answer and a tool step, for a broken-off answer and at the end: drop what is rebuilt each
turn, set the tracker's messages, save the file. The checkpoint loop keeps the file of a long step
reload-safe.
"""
from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, List, Optional

from ....llm.message_roles import conversation_messages
from ....llm.models import ChatMessage

if TYPE_CHECKING:
    from ..server import Agent

logger = logging.getLogger(__name__)


class PersistenceMixin:
    """The session's saves (see the module docstring).

    Relies on Agent.__init__ for ``name``, ``agent_config``, ``_session_tracker`` and
    ``_session_service``.
    """

    async def _save_session_to_disk(self: Agent, session_id: str) -> bool:
        """Save a session through SessionService. True once the file is written: what a request carried only counts as
        delivered then. False without a service or the session's metadata."""
        if not self._session_service:
            logger.debug("No session_service available, skipping disk save")
            return False
        session_meta = self._session_tracker.get_session_metadata(session_id)
        if not session_meta:
            logger.warning(f"No session metadata found for {session_id}, skipping disk save")
            return False
        written = await self._session_service.save_session(
            agent=self,
            user_id=session_meta.get("user_id", "anonymous"),
            session_id=session_id,
            agent_name=session_meta.get("agent_name", self.name),
            llm_profile=session_meta.get("llm_profile", self.agent_config.default_llm_profile),
            was_new_session=False,  # Always update for intermediate/final saves
            # whoever opened the run named its choice (the API, the chat); one who did not leaves the record's
            llm_choice=session_meta.get("llm_choice"),
        )
        logger.debug(f"Saved session {session_id} to disk")
        return bool(written)

    async def _persist_conversation(self: Agent, session_id: str, messages: List[ChatMessage],
                                    *, to_disk: bool, note: str) -> bool:
        """Put the conversation into the tracker and, with *to_disk*, into the session file.

        Never raises: a save that fails must not end the run. Returns whether the file was written, for callers
        that must not promise what the disk did not take."""
        try:
            # System messages are rebuilt from config each turn, except those that are compacted conversation (archive
            # pointers, the prune breadcrumb): without them nothing in the session says that the content is in a
            # store. Unanswered notes of the run are dropped by set_session_messages, for every caller.
            conversation_msgs = conversation_messages(messages)
            self._session_tracker.set_session_messages(session_id, conversation_msgs.copy())
            logger.debug(f"Persisted session {session_id} ({note}) with {len(conversation_msgs)} messages")
            if to_disk:
                return await self._save_session_to_disk(session_id)
        except Exception as e:
            logger.warning(f"Failed to persist session {session_id} ({note}): {e}", exc_info=True)
        return False

    def _start_checkpoint_loop(self: Agent, session_id: str) -> Optional[asyncio.Task]:
        """Start the loop that saves the session while a long tool call runs, up to the last complete tool_call /
        tool_result pair, so that the file can be loaded at any time.

        Returns the loop this run started, or None when one runs for the session already (a nested run of it,
        say): _finalize_request stops this one and no other."""
        if not (self._session_service and session_id and self._session_tracker is not None):
            return None
        try:
            meta = self._session_tracker.get_session_metadata(session_id) or {}
            return self._session_service.start_checkpoint_loop(
                self, meta.get("user_id", "anonymous"), session_id)
        except Exception as e:
            logger.debug(f"Could not start checkpoint loop for session {session_id}: {e}")
            return None
