"""Changes to a stored session that read, change and write it under its lock: metadata, place, context vars, title."""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from ..utils.deep_copy import deep_copy
from .session_index import SessionIndex
from .session_store import (
    SessionChangedError,
    SessionNotFoundError,
    SessionStore,
    _check_record,
    _disk_mark,
    _file_key,
    _mark_of,
    _over,
)
from .session_paths import is_there

logger = logging.getLogger(__name__)

#: The metadata fields SessionIndex.row carries: an update of one of them is written to the index too.
_INDEXED_METADATA = frozenset({"message_count", "last_agent_response", "tags", "folder", "category"})
#: The metadata the server itself reads, each with a writer that knows its form: not a caller's to set freely.
RESERVED_METADATA = _INDEXED_METADATA | {"parent_session", "sub_agents"}

#: How stale a session's index row may get, in seconds, through writes that only touch the session (a sub-agent's
#: status). The list sorts and the archive ages by the row's time, so such a write must reach it, but not each
#: one: it rewrites the user's whole main index.
INDEX_TOUCH_SECONDS = 30.0

#: How often a change is made anew because another process has written the session's file meanwhile.
_REWRITE_TRIES = 8


def _note_conversation(session_data: Dict[str, Any]) -> None:
    """Write into the record's metadata what a listing shows of its messages."""
    messages, metadata = session_data["messages"], session_data.setdefault("metadata", {})
    metadata["message_count"] = len(messages)
    if messages and messages[-1]["role"] == "assistant" and isinstance(messages[-1]["content"], str):
        metadata["last_agent_response"] = messages[-1]["content"][:200]


class SessionEdits(SessionStore):
    """The part of ``SessionManager`` that changes a stored session under its lock."""

    def _metadata_written(self, session_id: str, path: Path) -> Optional[Dict[str, Any]]:
        """A copy of the metadata in the session's file while the file is the one this process wrote last; else None."""
        written = self._written.get(session_id)
        if written is None:
            return None
        try:
            now = _file_key(os.stat(path))
        except OSError:
            return None
        return deep_copy(written[1]) if now is not None and now == written[0] else None

    def _record_written(self, session_id: str, path: Path) -> Optional[Dict[str, Any]]:
        """The session's record without reading its file, while that is the one this process wrote last and the cache
        still has it; else None. Its nested values, the metadata aside, are the cached copy's own."""
        metadata, cached = self._metadata_written(session_id, path), self._cache.fresh(session_id)
        if metadata is None or cached is None or cached[2] != self._written[session_id][0]:
            return None
        return {**cached[0], "metadata": metadata}

    async def _read_to_change(self, path: Path, user_id: str, session_id: str) -> Dict[str, Any]:
        """The session's file as a change by its owner starts from -- the caller holds the session's lock.

        Raises:
            SessionNotFoundError: If session doesn't exist
            SessionPermissionError: If user doesn't own the session
        """
        try:
            session_data = await self._read_session_file_async(path)
        except SessionNotFoundError:
            self._file_gone(user_id, session_id)
            raise SessionNotFoundError(f"Session {session_id} not found") from None
        _check_record(session_data, user_id, session_id)
        return session_data

    async def _rewrite(self, path: Path,
                       make: Callable[[], Awaitable[Optional[Dict[str, Any]]]]) -> Optional[Dict[str, Any]]:
        """Write the record ``make`` returns over the session's file and answer it; None from it writes nothing.

        The caller holds the session's lock, which holds off this process only: when another one has replaced the
        file since ``make`` looked at it, the record is made anew from the file as it is then.
        """
        for _ in range(_REWRITE_TRIES):
            mark = _mark_of(path)
            session_data = await make()
            if session_data is None:
                return None
            try:
                stat = await self._write_session_file(path, session_data, replacing=_over(path, mark))
            except SessionChangedError:
                continue
            self._cache.wrote(session_data["session_id"], session_data, _disk_mark(stat))
            return session_data
        raise OSError(f"{path.name} not written: another process wrote it {_REWRITE_TRIES} times meanwhile")

    async def _mutate(
        self,
        user_id: str,
        session_id: str,
        change: Callable[[Dict[str, Any]], Any],
        *,
        touch: bool = True,
        reindex: bool = False,
        missing_ok: bool = False,
        reread: bool = True,
    ) -> bool:
        """Read the session's file, let ``change`` work on it and write it back, all under the session's lock, so that
        no write in between is lost.

        Args:
            change: works on the record in place; ``False`` from it means nothing changed and nothing is written
            touch: set ``updated_at``
            reindex: write the index row too (a field it carries changed)
            missing_ok: no file yet answers False instead of raising SessionNotFoundError
            reread: False takes this process's own last write from memory (``_record_written``); ``change`` then
                replaces nested values instead of changing them

        Returns:
            Whether the record was written.

        Raises:
            SessionNotFoundError: If session doesn't exist (and not ``missing_ok``)
            SessionPermissionError: If user doesn't own the session
        """
        session_lock = await self._get_session_lock(session_id)
        async with session_lock:
            path = self._session_file(user_id, session_id)
            if missing_ok and not is_there(path):
                return False

            async def changed() -> Optional[Dict[str, Any]]:
                record = None if reread else self._record_written(session_id, path)
                if record is None:
                    record = await self._read_to_change(path, user_id, session_id)
                if change(record) is False:
                    return None
                if touch:
                    record["updated_at"] = datetime.now(timezone.utc).isoformat()
                return record

            session_data = await self._rewrite(path, changed)
            if session_data is None:
                return False
            if reindex:
                async with self._lock:
                    await self._index.update_entry(user_id, session_id, SessionIndex.row(session_data))
                self._noted_index_write(session_id)
            elif touch and self._index_touch_due(session_id):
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

    async def change_session(self, user_id: str, session_id: str, change: Callable[[Dict[str, Any]], Any], *,
                             messages: Optional[List[Dict[str, Any]]] = None) -> None:
        """Change a stored session on the record as it is now, under its lock: what another task or process wrote
        since the caller last looked stays -- ``save_session`` writes the caller's whole copy over it.

        Args:
            change: works on the record in place; it replaces nested values instead of changing them
            messages: the conversation to store; None leaves the stored one

        Raises:
            SessionNotFoundError: If session doesn't exist
            SessionPermissionError: If user doesn't own the session
        """
        def whole(session_data: Dict[str, Any]) -> None:
            if messages is not None:
                session_data["messages"] = messages
            change(session_data)
            self._validate_session_data(session_data)
            _note_conversation(session_data)

        await self._mutate(user_id, session_id, whole, reindex=True, reread=messages is None)

    async def update_session_metadata(
        self, 
        user_id: str, 
        session_id: str, 
        metadata_updates: Dict[str, Any],
        *,
        touch: bool = True,
    ) -> None:
        """Merge ``metadata_updates`` into a session's metadata, one level deep: a dict there is updated, not replaced.

        Args:
            touch: False keeps ``updated_at``: a session put into a folder is not one worked in

        Raises:
            SessionNotFoundError: If session doesn't exist
            SessionPermissionError: If user doesn't own the session
        """
        def merge(session_data: Dict[str, Any]) -> None:
            if "metadata" not in session_data:
                session_data["metadata"] = {}

            for key, value in metadata_updates.items():
                if isinstance(value, dict) and key in session_data["metadata"] and isinstance(session_data["metadata"][key], dict):
                    session_data["metadata"][key].update(value)
                else:
                    session_data["metadata"][key] = value

        await self._mutate(user_id, session_id, merge, touch=touch,
                           reindex=not _INDEXED_METADATA.isdisjoint(metadata_updates))
        logger.debug("Updated metadata for session %s: keys=%s", session_id, list(metadata_updates.keys()))

    async def set_session_place(self, user_id: str, session_id: str, *, depth: Optional[int] = None,
                                depth_budget: Optional[int] = None) -> None:
        """Set a session's place in a sub-agent tree; None leaves the stored value.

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
        """Remove ``metadata[key][entry]``, which ``update_session_metadata`` cannot. False when it was not there.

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
        """Replace a session's stored ``context_vars``. Not a merge, which could not remove a variable: the next load
        would bring it back into the prompt.

        False when the session has no file yet; its first save writes the variables the tracker has.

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
        """Give a session a new title.

        Raises:
            SessionNotFoundError: If session doesn't exist
            SessionPermissionError: If user doesn't own the session
        """
        def rename(session_data: Dict[str, Any]) -> None:
            session_data["title"] = new_title

        try:
            await self._mutate(user_id, session_id, rename, reindex=True)
        except SessionNotFoundError:
            self._own_file(user_id, session_id)  # another user's: refused as load_session does, not "not there"
            raise

        logger.info("Renamed session %s to '%s'", session_id, new_title)
