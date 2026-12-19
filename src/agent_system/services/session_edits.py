"""Changes to a stored session that read, change and write it under its lock: metadata, place, context variables, the title."""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from ..utils.deep_copy import deep_copy
from .session_index import SessionIndex
from .session_paths import session_files_anywhere
from .session_store import (
    SessionNotFoundError,
    SessionPermissionError,
    SessionStore,
    _disk_mark,
    _file_key,
)

logger = logging.getLogger(__name__)

#: The metadata fields SessionIndex.row carries: an update of one of them is written to the index too.
_INDEXED_METADATA = frozenset({"message_count", "last_agent_response", "tags", "folder", "category"})

#: How stale a session's index row may get through writes that change only the file's ``updated_at`` (a
#: sub-agent's status, a context variable removed). The row's time is what the session list sorts by and
#: what the archive ages a session by, so such a write does reach it -- but a parent whose sub-agents report
#: one after another would otherwise rewrite the main index (one row per session of the user) for each
#: report. At most once per this many seconds per session, then; the archive counts in days.
INDEX_TOUCH_SECONDS = 30.0


class SessionEdits(SessionStore):
    """Changes to a stored session that read, change and write it under its lock: metadata, place, context variables, the title."""

    def _metadata_written(self, session_id: str, path: Path) -> Optional[Dict[str, Any]]:
        """The metadata of the session's file when the file is the one this process wrote last -- a copy -- else
        None: another writer, another process, a delete, or a file system that gives files no id."""
        written = self._written.get(session_id)
        if written is None:
            return None
        try:
            now = _file_key(os.stat(path))
        except OSError:
            return None
        return deep_copy(written[1]) if now is not None and now == written[0] else None

    async def _read_to_change(self, path: Path, user_id: str, session_id: str) -> Dict[str, Any]:
        """The session's file as a change by its owner starts from -- the caller holds the session's lock.

        Raises:
            SessionNotFoundError: If session doesn't exist
            SessionPermissionError: If user doesn't own the session
        """
        if not path.exists():
            raise SessionNotFoundError(f"Session {session_id} not found")
        
        # Load current session
        session_data = await self._read_session_file_async(path)
        
        # Verify ownership
        if session_data["user_id"] != user_id:
            raise SessionPermissionError(f"User {user_id} doesn't own session {session_id}")
        return session_data

    async def _mutate(
        self,
        user_id: str,
        session_id: str,
        change: Callable[[Dict[str, Any]], Any],
        *,
        touch: bool = True,
        reindex: bool = False,
        missing_ok: bool = False,
    ) -> bool:
        """Read the session's file, let ``change`` work on it, write it back -- all under the session's lock.

        The one read-modify-write of a session by its owner: a write that landed since a caller loaded its copy
        is not written over, as it was by a caller that changed its copy and saved the whole record.

        Args:
            change: works on the record in place; ``False`` from it means nothing changed and nothing is written
            touch: set ``updated_at``
            reindex: write the index row too (a field it carries changed)
            missing_ok: no file yet answers False instead of raising SessionNotFoundError

        Returns:
            Whether the record was written.

        Raises:
            SessionNotFoundError: If session doesn't exist (and not ``missing_ok``)
            SessionPermissionError: If user doesn't own the session
        """
        session_lock = await self._get_session_lock(session_id)
        async with session_lock:
            path = self._get_session_path(user_id, session_id)
            if missing_ok and not path.exists():
                return False
            session_data = await self._read_to_change(path, user_id, session_id)
            if change(session_data) is False:
                return False
            if touch:
                session_data["updated_at"] = datetime.now(timezone.utc).isoformat()
            stat = await self._write_session_file(path, session_data)
            self._cache.wrote(session_id, session_data, _disk_mark(stat))
            if reindex:
                async with self._lock:
                    await self._index.update_entry(user_id, session_id, SessionIndex.row(session_data))
                self._noted_index_write(session_id)
            elif touch and self._index_touch_due(session_id):
                # The file is newer now; its row has to say so, or the list and the archive see an older session.
                # Best effort: the file is written, and the next save writes the row in full anyway.
                try:
                    async with self._lock:
                        await self._index.update_entry(user_id, session_id, SessionIndex.row(session_data))
                    self._noted_index_write(session_id)
                except Exception as e:
                    logger.warning("Index row of session %s not refreshed: %s", session_id, e)
            return True

    def _index_touch_due(self, session_id: str) -> bool:
        """Whether a touch-only write of ``session_id`` should refresh its index row (INDEX_TOUCH_SECONDS)."""
        last = self._index_written.get(session_id)
        return last is None or time.monotonic() - last >= INDEX_TOUCH_SECONDS

    def _noted_index_write(self, session_id: str) -> None:
        now = time.monotonic()
        if len(self._index_written) > 4096:
            self._index_written = {sid: at for sid, at in self._index_written.items()
                                   if now - at < INDEX_TOUCH_SECONDS}
        self._index_written[session_id] = now

    async def update_session_metadata(
        self, 
        user_id: str, 
        session_id: str, 
        metadata_updates: Dict[str, Any],
        *,
        touch: bool = True,
    ) -> None:
        """Atomically update only the metadata field of a session.
        
        This method is safe for concurrent access - it loads the current session,
        merges the metadata updates, and saves back, all under a per-session lock.
        This prevents "lost update" problems when multiple tasks need to update
        different metadata fields (e.g., sub_agents, activity).
        
        Args:
            user_id: User identifier
            session_id: Session identifier
            metadata_updates: Dict of metadata fields to update (merged with existing)
            touch: False keeps ``updated_at`` -- a session put into a folder is not one worked in

        Raises:
            SessionNotFoundError: If session doesn't exist
            SessionPermissionError: If user doesn't own the session
        """
        def merge(session_data: Dict[str, Any]) -> None:
            # Merge metadata updates (deep merge for nested dicts like sub_agents)
            if "metadata" not in session_data:
                session_data["metadata"] = {}

            for key, value in metadata_updates.items():
                if isinstance(value, dict) and key in session_data["metadata"] and isinstance(session_data["metadata"][key], dict):
                    # Deep merge for nested dicts
                    session_data["metadata"][key].update(value)
                else:
                    session_data["metadata"][key] = value

        # A field the index row carries (tags, folder) reaches the list now, not at the session's next save;
        # an update of fields it does not carry (sub_agents, activity) still moves the row's updated_at
        # when it touches -- spaced out by INDEX_TOUCH_SECONDS (_mutate).
        await self._mutate(user_id, session_id, merge, touch=touch,
                           reindex=not _INDEXED_METADATA.isdisjoint(metadata_updates))
        logger.debug("Updated metadata for session %s: keys=%s", session_id, list(metadata_updates.keys()))

    async def set_session_place(self, user_id: str, session_id: str, *, depth: Optional[int] = None,
                                depth_budget: Optional[int] = None) -> None:
        """Set a session's place in a sub-agent tree (``depth``, ``depth_budget``), atomically as
        update_session_metadata changes its metadata: read, changed and written back under the session's lock, so a
        write that landed since a caller loaded the record is not written over -- as it was by a caller that set
        the two on its copy and saved the whole record (save_session merges only the metadata on disk). The index
        row carries ``depth`` too.

        Raises:
            SessionNotFoundError: If session doesn't exist
            SessionPermissionError: If user doesn't own the session
        """
        def place(session_data: Dict[str, Any]) -> None:
            if depth is not None:
                session_data["depth"] = depth
            if depth_budget is not None:
                session_data["depth_budget"] = depth_budget

        await self._mutate(user_id, session_id, place, reindex=True)

    async def drop_session_metadata_entry(self, user_id: str, session_id: str, key: str, entry: str) -> bool:
        """Remove one entry of a dict in a session's metadata (``metadata[key][entry]``), atomically as
        ``update_session_metadata`` merges -- which can add and change entries, not remove one. False when
        there was nothing to remove. A save keeps the file's metadata (save_session), so it stays removed.

        Raises:
            SessionNotFoundError: If session doesn't exist
            SessionPermissionError: If user doesn't own the session
        """
        def drop(session_data: Dict[str, Any]) -> bool:
            entries = (session_data.get("metadata") or {}).get(key)
            return isinstance(entries, dict) and entries.pop(entry, None) is not None

        return await self._mutate(user_id, session_id, drop)

    async def replace_session_context_vars(
        self,
        user_id: str,
        session_id: str,
        context_vars: Dict[str, Any],
    ) -> bool:
        """Atomically REPLACE a session's persisted context_vars.

        Replace, not merge -- and that is the whole point. Everything else in
        this system only ever adds variables (agent defaults, ``--vars``,
        plugins), so ``save_session`` syncs the runtime set with ``update()``.
        The ``/vars`` command is the first writer that can REMOVE one, and a
        merge cannot express removal: the key stays on disk, the next
        ``load_and_restore_session`` merges it back into the tracker, and the
        variable the person just deleted is rendered into the prompt again.
        Persisting the resulting set here is what makes the removal stick.

        Returns False when the session has no file yet -- the common case for
        a conversation whose first turn has not been saved. Nothing is lost:
        the runtime set is written by the next ``save_session``, and with an
        empty file to merge into, merging and replacing are the same thing.

        Raises SessionPermissionError if *user_id* does not own the session.
        """
        def replace(session_data: Dict[str, Any]) -> None:
            session_data["context_vars"] = dict(context_vars)

        if not await self._mutate(user_id, session_id, replace, missing_ok=True):
            return False
        logger.debug("Replaced context_vars for session %s: keys=%s",
                     session_id, sorted(context_vars))
        return True

    async def rename_session(self, user_id: str, session_id: str, new_title: str) -> None:
        """Rename a session -- read, renamed and written back under the session's lock (``_mutate``), so a write
        that landed since is not written over with an older copy, as a load and a whole-record save could.

        Args:
            user_id: User identifier
            session_id: Session identifier
            new_title: New session title
        
        Raises:
            SessionNotFoundError: If session doesn't exist
            SessionPermissionError: If user doesn't own the session
        """
        def rename(session_data: Dict[str, Any]) -> None:
            session_data["title"] = new_title

        try:
            await self._mutate(user_id, session_id, rename, reindex=True)
        except SessionNotFoundError:
            # Another user's: refused as load_session refuses it, not answered "not there"
            if any(session_files_anywhere(self.storage_path, session_id,
                                          skip_user=self._sanitize_user_id(user_id))):
                raise SessionPermissionError(f"User {user_id} doesn't own session {session_id}") from None
            raise

        logger.info("Renamed session %s to '%s'", session_id, new_title)
