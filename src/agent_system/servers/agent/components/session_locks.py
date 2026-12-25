"""The session lock of a SessionTracker: one run, or one short write, per session at a time.

A mixin: its state lives on the tracker (SessionTracker.__init__), which reads it too -- which request has a session,
and what was discarded while a run had it and goes once that run lets go (discard_session).
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Optional

from .session_tree import _parent_held, run_holding, writer_holding

logger = logging.getLogger(__name__)


class SessionLocks:
    # Set by SessionTracker.__init__.
    _session_lock_owners: Dict[str, str]
    _session_lock_writers: set[str]
    _session_lock_written: dict[str, asyncio.Event]
    _request_to_session: Dict[str, str]
    _session_metadata: Dict[str, Dict[str, Any]]
    _discard_on_release: set[str]
    _orphans: set[str]

    def discard_session(self, session_id: str) -> None:  # SessionTracker's
        raise NotImplementedError

    async def acquire_session_lock(self, session_id: str, request_id: str, timeout: float = 5.0,
                                   writer: bool = False) -> bool:
        """Take the session for *request_id*; False when another request keeps it. The request that has it already
        gets it again.

        ``writer``: a write no run makes -- an opening, an append, /undo's cut -- held from before it reads the
        session until its save is done. Over in a moment, it is waited for, up to ``timeout`` seconds. A run is not:
        whoever meets one is refused at once. A run is also refused while another agent runs the session; a writer
        only meets this agent's run.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            # No await between this check and the take: two requests cannot both find the session free.
            owner = self._session_lock_owners.get(session_id)
            if owner == request_id:
                return True
            holder_tracker = self if owner is not None else None
            is_writer = session_id in self._session_lock_writers if owner is not None else False
            if owner is None:
                # Each agent has a tracker and with it a lock of its own. Two runs of one session each start from the
                # stored conversation, and the one that saves last erases the other's turn; a cross-agent write
                # (/compact, /undo, append) must also finish saving before another agent reads or runs the session.
                owner = None if writer else run_holding(session_id)
                if owner is None:
                    other_writer = writer_holding(session_id)
                    if other_writer is None:
                        self._session_lock_owners[session_id] = request_id
                        if writer:
                            self._session_lock_writers.add(session_id)
                        logger.info("Request %s acquired lock for session %s", request_id, session_id)
                        return True
                    holder_tracker = other_writer
                    owner = other_writer._session_lock_owners.get(session_id)
                    is_writer = True
            if not is_writer:
                logger.warning("Session %s is locked by request %s: request %s is refused",
                               session_id, owner, request_id)
                return False
            # Asked again once the writer is done, not queued behind it: a run may take the lock next, and whoever
            # meets a run is refused at once.
            assert holder_tracker is not None
            written = holder_tracker._session_lock_written.setdefault(session_id, asyncio.Event())
            try:
                await asyncio.wait_for(written.wait(), timeout=max(deadline - loop.time(), 0))
            except TimeoutError:
                logger.warning("Request %s timed out waiting for the write of session %s", request_id, session_id)
                return False

    async def release_session_lock(self, session_id: str, request_id: str) -> None:
        """Let go of the session, if *request_id* has it."""
        owner = self._session_lock_owners.get(session_id)
        if owner is not None and owner != request_id:
            logger.warning("Request %s tried to release lock owned by %s for session %s",
                           request_id, owner, session_id)
        self._let_go(session_id, request_id)

    def _let_go(self, session_id: str, request_id: str) -> None:
        """release_session_lock for a caller that cannot await (unregister_request): nothing for a request that does
        not have the session, a refused one among them."""
        if self._session_lock_owners.get(session_id) != request_id:
            return
        del self._session_lock_owners[session_id]
        self._written(session_id)
        logger.info("Request %s released lock for session %s", request_id, session_id)
        self._discard_once_let_go(session_id)

    def _discard_once_let_go(self, session_id: str) -> None:
        """What was discarded while a run had the session: the session itself (discard_session), or one below a
        session discarded meanwhile -- unless its parent is back in its agent's tracker."""
        if session_id in self._discard_on_release:
            self._discard_on_release.discard(session_id)
            self._orphans.discard(session_id)
            self.discard_session(session_id)
        elif session_id in self._orphans:
            self._orphans.discard(session_id)
            if not _parent_held(self._session_metadata.get(session_id) or {}):
                self.discard_session(session_id)

    def check_session_locked(self, session_id: str) -> tuple[bool, Optional[str]]:
        """Whether a request has the session in this agent's tracker, and which."""
        owner = self._session_lock_owners.get(session_id)
        return owner is not None, owner

    def _written(self, session_id: str) -> None:
        """The session's lock is no writer's any more: what waits for the writer asks again."""
        self._session_lock_writers.discard(session_id)
        written = self._session_lock_written.pop(session_id, None)
        if written is not None:
            written.set()

    def run_has(self, session_id: str) -> bool:
        """Whether a run has the session right now: its lock is owned by the request registered for the session
        (register_request) -- not by a write no run makes (held_by_a_writer), nor by an opening or by a request
        that holds the lock for a run not started yet. From the lock's taking to its release, also after the run
        let go of its entry in the active requests (its finalize, before the last save)."""
        owner = self._session_lock_owners.get(session_id)
        return (owner is not None and session_id not in self._session_lock_writers
                and self._request_to_session.get(owner) == session_id)

    def held_by_a_writer(self, session_id: str) -> bool:
        """Whether the session's lock is owned by a write no run makes (acquire_session_lock(writer=True)): no run
        has it, whatever check_session_locked says -- a moment from now, nobody does."""
        return session_id in self._session_lock_writers
