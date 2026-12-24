"""Session Manager for persistent agent conversation sessions.

Handles creation, loading, saving, and management of user sessions with
atomic file writes and automatic persistence. Its locks are asyncio locks:
safe for the tasks of one event loop, not for threads (another process is
held off by the index's file locks and the atomic writes only).

``SessionManager`` is the facade: every caller goes through it, and it alone
decides when a session file is written and under which lock. Two parts with
rules of their own are components it owns -- the per-user index of the
sessions (``services/session_index.py``) and the in-memory cache with what
this process has seen of each file (``services/session_cache.py``); the
rules that turn ids into paths are ``services/session_paths.py``.

The class itself is put together from parts that share one state: ``SessionStore``
(``session_store.py``: ids, paths, owners, tombstones, reading and writing one
file), ``SessionEdits`` (``session_edits.py``: read-change-write under the lock)
and ``SessionTree`` (``session_tree.py``: the index queries); this module keeps
the life cycle -- create, load, save, delete, reinstate.
"""

from __future__ import annotations

import logging
import shutil
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from uuid import uuid4

from ..core.session_presence import remove_session_files
from . import session_files
from .session_edits import SessionEdits
from .session_index import (
    INDEX_LOCK_TIMEOUT,  # noqa: F401 - importable from here, as before the split
    SessionIndex,
    extract_parent_id,
)
from .session_paths import session_files_anywhere
from .session_store import SessionNotFoundError, SessionPermissionError, _disk_mark
from .session_tree import SessionTree

logger = logging.getLogger(__name__)


class SessionManager(SessionEdits, SessionTree):
    """Manages persistent agent conversation sessions.
    
    Features:
    - Per-user session isolation via directory structure
    - Atomic file writes, serialized per session by asyncio locks (one event loop; not thread-safe)
    - Auto-save on every message
    - Session metadata management
    - A TTL cache of recently used sessions (``SessionCache``; oldest-cached first when full, not an LRU)
    
    Directory structure:
        data/sessions/{user_id}/{session_id}.json
    
    Each session file contains:
    - session_id, user_id, created_at, updated_at, title
    - agent_name, llm_profile
    - messages (conversation history)
    - metadata (message_count, token_count, tags, etc.)
    
    Locks, outermost first: a session's own lock, then ``_lock``, then the
    index's file lock of one partition (taken inside ``SessionIndex``)."""

    async def rebuild_index(
        self,
        user_id: str,
        parent_session_id: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Rebuild one index partition from the session files on disk (``SessionIndex.rebuild``).

        Here for the session archive, which repairs the partition of a tree it
        could not delete whole.
        """
        return await self._index.rebuild(user_id, parent_session_id)

    # The name this had while it was private; tests still call it.
    _rebuild_index = rebuild_index

    async def create_session(
        self,
        user_id: str,
        title: str = "New Conversation",
        agent_name: str = "basic_agent",
        llm_profile: str = "default",
        session_id: Optional[str] = None,
        parent_session_id: Optional[str] = None,
        depth: Optional[int] = None,
        depth_budget: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Create a new session.

        Args:
            user_id: User identifier (from JWT)
            title: Session title
            agent_name: Agent to use
            llm_profile: LLM profile to use
            session_id: Optional custom session ID (generated if not provided)
            parent_session_id: If set, the new session is a sub-agent of this
                parent. ``parent_session`` is filled into the session data
                immediately so the index entry lands in
                ``.subs.<parent>.index.json`` on first write — no migration
                cleanup, no main-index contention from parallel sub-spawns.
            depth, depth_budget: the session's place in a sub-agent tree (see
                the sub-agent manager), written with the record -- not by a
                second save that can fail on its own.

        Returns:
            Session data dictionary

        Raises:
            ValueError: If session_id already exists (after max retries)
        """
        async with self._lock:
            # Sanitize user_id before storing
            safe_user_id = self._sanitize_user_id(user_id)
            
            # Generate unique session ID with collision detection (global across all users)
            if session_id:
                sid = session_id
                # Check if this custom ID exists for ANY user (global check)
                if self.session_id_exists(sid):
                    raise ValueError(f"Session {sid} already exists")
            else:
                # Generate new ID with retry on collision
                max_retries = 10
                for attempt in range(max_retries):
                    sid = self._generate_session_id()
                    if not self.session_id_exists(sid):
                        break
                    logger.warning(
                        f"Session ID collision detected: {sid} (attempt {attempt + 1}/{max_retries})"
                    )
                else:
                    # Extremely unlikely - fallback to longer ID
                    sid = uuid4().hex
                    logger.error(f"Failed to generate unique session ID after {max_retries} attempts, using full UUID")
            
            path = self._get_session_path(safe_user_id, sid)
            
            now = datetime.now(timezone.utc).isoformat()
            
            session_data = {
                "session_id": sid,
                "user_id": safe_user_id,  # Store sanitized version
                "created_at": now,
                "updated_at": now,
                "title": title,
                "agent_name": agent_name,
                "llm_profile": llm_profile,
                "messages": [],
                "metadata": {
                    "message_count": 0,
                    "token_count": 0,
                    "last_agent_response": "",
                    "tags": []
                }
            }

            # Set parent link upfront so the first index write goes straight
            # to the per-parent sub-index. Avoids 12+ sub-agents racing on
            # main index.json during parallel spawn.
            if parent_session_id:
                safe_parent = self._validate_session_id(parent_session_id)
                session_data["parent_session"] = {
                    "session_id": safe_parent,
                    "created_at": now,
                }
            if depth is not None:
                session_data["depth"] = depth
            if depth_budget is not None:
                session_data["depth_budget"] = depth_budget

            stat = await self._write_session_file(path, session_data)

            # Cache the new session (with cleanup if needed)
            self._cache.cleanup()
            self._cache.wrote(sid, session_data, _disk_mark(stat))
            
            # Update index
            await self._index.update_entry(
                safe_user_id, sid, SessionIndex.row(session_data),
            )
            
            logger.info("Created session %s for user %s", sid, safe_user_id)
            return session_data

    def _mark_now(self, user_id: str, session_id: str) -> Optional[tuple[int, int, int]]:
        """The session file's mark as it lies now (``_disk_mark``); None where it cannot be read."""
        try:
            return _disk_mark(self._get_session_path(user_id, session_id).stat())
        except (OSError, ValueError):
            return None

    def changed_on_disk(self, user_id: str, session_id: str) -> Optional[bool]:
        """Whether the file holds something this process has not seen -- another
        process continued the session.

        Seen is what this manager wrote, and a load read into a tracker
        (SessionService.load_and_restore_session marks it): a caller that has
        newer messages in memory than on disk (between a run and its save)
        must not be sent back to the file for them. A load that only shows or
        asks the session (the web UI opening it) is not seen: counted, what
        another process wrote before it was hidden from the next claim, which
        ran on its stale copy and saved it over that turn. None where there is
        no stamp: it is bounded (SessionCache.SEEN_KEPT), and a load that could not
        tell which file it read (another process wrote meanwhile) leaves none -- a
        session missing from it is not an answer either way.
        """
        seen = self._cache.seen.get(session_id)
        if seen is None:
            return None
        now = self._mark_now(user_id, session_id)
        return now is not None and now != seen

    def mark_seen(self, session_id: str) -> None:
        """The session's last load went into a tracker: what it read counts as seen (changed_on_disk)."""
        self._cache.mark_seen(session_id)

    async def peek_session(self, user_id: str, session_id: str) -> dict[str, Any]:
        """The session as it lies on disk, read past the cache and without a trace in it.

        For a caller that only asks the record something (which agent it ran
        with) before it claims the session: nothing of the answer may count as
        seen (changed_on_disk), and none of it needs caching.

        Raises:
            SessionNotFoundError: If session doesn't exist
            SessionPermissionError: If user doesn't own the session
        """
        session_data = await self._read_session_file_async(self._session_file(user_id, session_id))
        if session_data["user_id"] != user_id:
            raise SessionPermissionError(f"User {user_id} doesn't own session {session_id}")
        return session_data

    async def load_session(self, user_id: str, session_id: str, bypass_cache: bool = False) -> Dict[str, Any]:
        """Load a session.
        
        Args:
            user_id: User identifier
            session_id: Session identifier
            bypass_cache: If True, always load from disk (for testing corrupt files)
        
        Returns:
            Session data dictionary
        
        Raises:
            SessionNotFoundError: If session doesn't exist
            SessionPermissionError: If user doesn't own the session
        """
        # Check cache first (unless bypassing)
        cached = None if bypass_cache else self._cache.fresh(session_id)
        if cached is not None:
            cached_data, _cached_time, cached_mark = cached
            # Another process may have written the file since -- a woken
            # agent-cli run continuing a session this API process has cached.
            now = self._mark_now(user_id, session_id)
            if now is None or now == cached_mark:
                # Verify ownership
                if cached_data["user_id"] != user_id:
                    raise SessionPermissionError(f"User {user_id} doesn't own session {session_id}")
                logger.debug("Session %s loaded from cache", session_id)
                return cached_data.copy()
        
        # Use per-session lock to prevent reading while another task is writing
        session_lock = await self._get_session_lock(session_id)
        async with session_lock:
            path = self._get_session_path(user_id, session_id)
            safe_user_id = self._sanitize_user_id(user_id)

            if not path.exists():
                # Before raising NotFoundError, check if session exists for ANOTHER user.
                # This prevents session ID conflicts across users.
                # IMPORTANT: skip the caller's own directory — otherwise a concurrent
                # create_session by the same user that completes between path.exists()
                # and this iterdir loop would be misreported as "belongs to another
                # user" (race condition: the file appears in cli_user/ during the loop,
                # we see it, and falsely flag it as cross-user).
                if any(session_files_anywhere(
                        self.storage_path, session_id,
                        skip_user=safe_user_id)):  # never compare against own directory
                    # Session exists but belongs to another user
                    raise SessionPermissionError(
                        f"Session {session_id} already exists and belongs to another user"
                    )
                # Re-check own path after the iterdir scan: a concurrent writer in
                # the same user-dir may have completed the atomic write between our
                # initial path.exists() and now. If the file is now there, fall
                # through and read it instead of raising NotFound.
                if not path.exists():
                    raise SessionNotFoundError(f"Session {session_id} not found")
            
            # The mark before and after the read: every replace brings a new file id, so the same mark both times
            # means the read had this file. Another process's write in between leaves no mark -- the next load
            # reads again, changed_on_disk has no answer -- not the older file's mark for the newer copy (a false
            # change) nor the newer file's for the older copy (its write hidden).
            before = self._mark_now(user_id, session_id)
            session_data = await self._read_session_file_async(path)
            after = self._mark_now(user_id, session_id)
            mark = before if before == after else None

            # Verify ownership (security check)
            if session_data["user_id"] != user_id:
                logger.warning(
                    "User %s attempted to access session %s owned by %s",
                    user_id, session_id, session_data["user_id"]
                )
                raise SessionPermissionError(f"User {user_id} doesn't own session {session_id}")
            
            # Update cache (with cleanup if needed)
            self._cache.cleanup()
            self._cache.put(session_id, session_data, mark)

            logger.debug("Session %s loaded from disk", session_id)
            return session_data.copy()

    async def save_session(self, session_data: Dict[str, Any]) -> None:
        """Save a session (update existing).

        Metadata already in the file wins over the caller's: it is written by
        ``update_session_metadata`` too, and a caller loaded its copy before this
        lock -- written back whole, that copy dropped what was merged meanwhile.
        A key the file does not have yet is taken from the caller; to change
        one, use ``update_session_metadata``.
        
        Args:
            session_data: Complete session data dictionary
        
        Raises:
            ValueError: If session data is invalid
            SessionNotFoundError: If session doesn't exist
        """
        self._validate_session_data(session_data)
        
        session_id = session_data["session_id"]
        
        # Use per-session lock to prevent concurrent writes to the same session
        session_lock = await self._get_session_lock(session_id)
        async with session_lock:
            user_id = session_data["user_id"]
            path = self._get_session_path(user_id, session_id)
            
            # Update timestamp
            session_data["updated_at"] = datetime.now(timezone.utc).isoformat()
            
            # What update_session_metadata merged since the caller loaded its copy (a
            # sub-agent linked during a checkpoint save) stays: the file's metadata wins. Read from the file
            # unless it is still the one this process wrote last: then its metadata is what was written into it
            # (every write of this manager goes through _write_session_file, which keeps it).
            on_disk = self._metadata_written(session_id, path)
            if on_disk is None:
                try:
                    on_disk = (await self._read_session_file_async(path)).get("metadata") or {}
                except (SessionNotFoundError, ValueError):
                    on_disk = {}  # nothing readable to keep: the caller's copy is all there is
            session_data["metadata"] = {**session_data["metadata"], **on_disk}

            # Update metadata
            session_data["metadata"]["message_count"] = len(session_data["messages"])
            if session_data["messages"]:
                last_msg = session_data["messages"][-1]
                if last_msg["role"] == "assistant":
                    content = last_msg["content"]
                    if isinstance(content, str):
                        session_data["metadata"]["last_agent_response"] = content[:200]
            
            stat = await self._write_session_file(path, session_data)

            # Update cache
            self._cache.wrote(session_id, session_data, _disk_mark(stat))
            
            # Update index (use global lock for index file)
            async with self._lock:
                await self._index.update_entry(
                    user_id, session_id, SessionIndex.row(session_data),
                )
            self._noted_index_write(session_id)
            
            logger.debug("Saved session %s", session_id)

    async def delete_session(self, user_id: str, session_id: str, create_backup: bool = True,
                             keep_files: bool = False) -> None:
        """Delete a session.
        
        Args:
            user_id: User identifier
            session_id: Session identifier
            create_backup: Create backup before deletion (default: True)
            keep_files: Leave what a restore brings back (the archive): the files its agents handed over, its stop
        
        Raises:
            SessionNotFoundError: If session doesn't exist
            SessionPermissionError: If user doesn't own the session
        """
        # the session's lock first, as save_session takes it: a save of this session waits until it is gone
        session_lock = await self._get_session_lock(session_id)
        async with session_lock, self._lock:
            path = self._get_session_path(user_id, session_id)

            # Check if session exists anywhere first (to distinguish NotFound vs PermissionDenied)
            # Try to find it in the actual owner's directory
            actual_owner_found = False
            for potential_path in session_files_anywhere(self.storage_path, session_id):
                try:
                    session_data = await self._read_session_file_async(potential_path)
                    if session_data["user_id"] != user_id:
                        # Session exists but belongs to different user
                        raise SessionPermissionError(f"User {user_id} doesn't own session {session_id}")
                    actual_owner_found = True
                    break
                except (SessionNotFoundError, ValueError, OSError):
                    # _read_session_file converts JSONDecodeError to
                    # ValueError and missing files to
                    # SessionNotFoundError -- the old clause caught
                    # exactly the two types that never arrive here.
                    continue
            
            if not actual_owner_found:
                if not path.exists():
                    raise SessionNotFoundError(f"Session {session_id} not found")
            
            # At this point, path exists and user owns it. Best-effort read:
            # the content is only needed for the index partition and the
            # backup -- a corrupt file must still be DELETABLE, otherwise the
            # API can never get rid of it.
            try:
                session_data = await self._read_session_file_async(path)
            except (SessionNotFoundError, ValueError, OSError) as e:
                logger.warning(
                    "Deleting session %s despite unreadable file (%s)",
                    session_id, e,
                )
                session_data = {}
            
            # Create backup if requested
            if create_backup:
                backup_path = path.parent / f".backup_{session_id}_{int(time.time())}.json"
                shutil.copy2(path, backup_path)
                logger.info("Created backup at %s", backup_path)
            
            # Delete file
            path.unlink()
            self._deleted.add(session_id)

            # Remove from cache
            self._cache.drop(session_id)
            self._written.pop(session_id, None)
            
            # Remove from index (target the right partition based on parent)
            await self._index.remove_entry(
                user_id, session_id, extract_parent_id(session_data),
            )
            # the archive keeps its user's stop: a restored session still waits for them to start it
            remove_session_files(path, keep_stop=keep_files)
            # the files its agents handed to the person go with it (services/session_files.py)
            if not keep_files:
                session_files.remove(session_files.root_beside(self.storage_path), user_id, session_id)

            logger.info("Deleted session %s for user %s", session_id, user_id)

    async def reinstate_session(self, session_data: Dict[str, Any]) -> None:
        """Put a session back on disk exactly as it was -- the inverse of ``delete_session``.

        Used by the session archive to restore a tree. What sets it apart from
        ``save_session``: it does NOT touch ``updated_at`` or recount the
        messages. A conversation that comes back out of the archive is the
        conversation it was, not one that was written today -- and its age is
        what decides whether the sweep takes it again.

        The tombstone in ``_deleted`` is deliberately NOT lifted here. It does
        not have to be: this writes through ``_atomic_write_async``, which does
        not consult it, and ``is_deleted`` drops the entry by itself as soon as
        the file is back. Lifting it before the write would open the hole the
        tombstone exists to close -- a save still in flight from the run that
        owned the session could recreate what was archived.

        Refuses to overwrite a session that is live again: two sessions under
        one id is corruption, and the caller has to see it rather than lose
        whichever copy loses the race. Live under ANOTHER user counts too --
        archiving freed the id, create_session checks every user for it, and
        the cache and every owner lookup here assume one owner per id.

        Raises:
            ValueError: If the session data is invalid or the session is live.
        """
        self._validate_session_data(session_data)
        session_id = session_data["session_id"]
        user_id = session_data["user_id"]

        session_lock = await self._get_session_lock(session_id)
        async with session_lock, self._lock:
            path = self._get_session_path(user_id, session_id)
            if path.exists():
                raise ValueError(f"Session {session_id} is live -- refusing to overwrite it")
            if self.session_id_exists(session_id):
                raise ValueError(f"Session {session_id} is live for another user -- refusing a second one")

            self._written.pop(session_id, None)
            stat = await self._atomic_write_async(path, session_data)
            self._cache.wrote(session_id, session_data, _disk_mark(stat))
            await self._index.update_entry(
                user_id, session_id, SessionIndex.row(session_data),
            )
            logger.info("Reinstated session %s for user %s", session_id, user_id)

    def clear_cache(self) -> None:
        """Clear the in-memory session cache."""
        self._cache.clear()
        logger.debug("Session cache cleared")

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics.
        
        Returns:
            Dictionary with cache stats (size, hit_rate, etc.)
        """
        return self._cache.stats()
