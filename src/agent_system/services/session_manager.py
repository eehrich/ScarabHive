"""The store of agent conversations: create, load, save, delete and reinstate a session.

``SessionManager`` is the facade: every caller goes through it, and it alone
decides when a session file is written and under which lock. It is put together
from parts that share one state: ``SessionStore`` (session_store.py: ids, paths,
owners, tombstones, one file read or written), ``SessionEdits`` (session_edits.py:
read-change-write under the lock) and ``SessionTree`` (session_tree.py: the index
queries). It owns the index (session_index.py) and the cache (session_cache.py).

Its locks are asyncio locks: safe for the tasks of one event loop, not for
threads. Another process is held off by file locks: the index's, and the one under
which a session file is replaced only by a write that was made from it.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, Iterable, List, Optional, Set
from uuid import uuid4

from ..core.session_presence import remove_session_files
from . import session_files
from .session_edits import SessionEdits, _note_conversation
from .session_index import (
    INDEX_LOCK_TIMEOUT,  # noqa: F401 - for importers of this module
    SessionIndex,
    extract_parent_id,
)
from .session_paths import is_there, session_files_anywhere
from .session_store import (
    SessionChangedError,
    SessionDeletedError,
    SessionNotFoundError,
    _check_record,
    _disk_mark,
    _files_locked,
    _mark_of,
    _over,
)
from .session_tree import SessionTree

logger = logging.getLogger(__name__)

#: The title of a session made without one, until its first message gives it another (SessionService).
DEFAULT_TITLE = "New Conversation"


class SessionManager(SessionEdits, SessionTree):
    """The sessions of all users, one file each: ``<storage_path>/<user>/<session id>.json``.

    A record has session_id, user_id, created_at, updated_at, title, agent_name, llm_profile, messages, and
    metadata (message_count, tags, ...).

    Locks, outermost first: the archive's for a user (``ArchiveStore.moving``), a
    session's own (several only in ``at_rest``, by the order of their ids),
    ``_lock``, then one file lock, never two at once: that of the session files
    (``_files_locked``) or that of an index partition.
    """

    async def rebuild_index(
        self,
        user_id: str,
        parent_session_id: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Rebuild one index partition from the session files on disk (``SessionIndex.rebuild``)."""
        return await self._index.rebuild(user_id, parent_session_id)

    _rebuild_index = rebuild_index   # the name tests call

    async def drop_rows_of_gone(self, user_id: str, parent_session_id: Optional[str] = None) -> None:
        """Take the sessions that have no file any more out of one index partition (``SessionIndex.drop_gone``)."""
        await self._index.drop_gone(user_id, parent_session_id)

    async def restore_index_row(self, user_id: str, session_id: str) -> None:
        """Put a session's index row back, from its file: for a restore that was stopped between the two."""
        session_lock = await self._get_session_lock(session_id)
        async with session_lock, self._lock:
            session_data = await self._read_session_file_async(self._session_file(user_id, session_id))
            await self._index.update_entry(user_id, session_id, SessionIndex.row(session_data))

    async def create_session(
        self,
        user_id: str,
        title: str = DEFAULT_TITLE,
        agent_name: str = "basic_agent",
        llm_profile: str = "default",
        session_id: Optional[str] = None,
        parent_session_id: Optional[str] = None,
        depth: Optional[int] = None,
        depth_budget: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Create a new session and answer its record.

        Args:
            user_id: whose it is; the record names the user as the directory is named (sanitize_user_id)
            session_id: the id to use; without one it gets a free one
            parent_session_id: the session it hangs under (a sub-agent's). Set from the first write on, so that its
                row goes into the parent's partition and parallel spawns do not wait for the main index.
            depth, depth_budget: its place in a sub-agent tree (see the sub-agent manager)

        Raises:
            ValueError: somebody has a session with this id, or it is no session id
            SessionDeletedError: this process deleted or archived the session, or deleted the one it would hang under.
                Below an archived one it may go on: a run that waits for longer than the retention starts its next step
        """
        async with self._lock:
            safe_user_id = self._sanitize_user_id(user_id)
            
            if session_id:
                sid = self._validate_session_id(session_id)
                if self.session_id_exists(sid):
                    raise ValueError(f"Session {sid} already exists")
            else:
                max_retries = 10
                for attempt in range(max_retries):
                    sid = self._generate_session_id()
                    if not self.session_id_exists(sid):
                        break
                    logger.warning(
                        f"Session ID collision detected: {sid} (attempt {attempt + 1}/{max_retries})"
                    )
                else:
                    sid = uuid4().hex
                    logger.error(f"Failed to generate unique session ID after {max_retries} attempts, using full UUID")
            
            path = self._get_session_path(safe_user_id, sid)
            
            now = datetime.now(timezone.utc).isoformat()
            
            session_data = {
                "session_id": sid,
                "user_id": safe_user_id,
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

            if parent_session_id:
                safe_parent = self._validate_session_id(parent_session_id)
                if any(safe_parent in tree for tree in self._going) or (
                        self.is_deleted(safe_parent) and safe_parent not in self._archived):
                    raise SessionDeletedError(f"Session {safe_parent}, which {sid} would hang under, has been deleted")
                session_data["parent_session"] = {
                    "session_id": safe_parent,
                    "created_at": now,
                }
            if depth is not None:
                session_data["depth"] = depth
            if depth_budget is not None:
                session_data["depth_budget"] = depth_budget

            try:
                stat = await self._write_session_file(path, session_data, replacing=_over(path, None))
            except SessionChangedError:  # another process made it since the look above
                raise ValueError(f"Session {sid} already exists") from None

            self._cache.wrote(sid, session_data, _disk_mark(stat))
            
            await self._index.update_entry(
                safe_user_id, sid, SessionIndex.row(session_data),
            )
            
            logger.info("Created session %s for user %s", sid, safe_user_id)
            return session_data

    def _mark_now(self, user_id: str, session_id: str) -> Optional[tuple[int, int, int]]:
        """The session file's mark as it lies now (``_disk_mark``); None when there is none."""
        try:
            return _mark_of(self._session_file(user_id, session_id))
        except ValueError:
            return None

    def changed_on_disk(self, user_id: str, session_id: str) -> Optional[bool]:
        """Whether another process wrote the session's file since this one had it; None when that is not known.

        "Had it" is what this manager wrote, and a load that went into a tracker (``mark_seen``): between a run and
        its save the tracker is newer than the file, and must not be read back from it. A load that only shows the
        session does not count: the next claim would take another process's turn for known and save over it.
        """
        seen = self._cache.seen.get(session_id)
        if seen is None:
            return None
        try:
            now = self._mark_now(user_id, session_id)
        except OSError:
            return None
        return now is not None and now != seen

    def mark_seen(self, session_id: str) -> None:
        """The session's last load went into a tracker: what it read counts as seen (changed_on_disk)."""
        self._cache.mark_seen(session_id)

    async def peek_session(self, user_id: str, session_id: str) -> dict[str, Any]:
        """The session as it lies on disk, read past the cache and without a trace in it: for a caller that only asks
        the record something before it claims the session (``changed_on_disk``).

        Raises:
            SessionNotFoundError: If session doesn't exist
            SessionPermissionError: If user doesn't own the session
        """
        session_data = await self._read_session_file_async(self._own_file(user_id, session_id))
        _check_record(session_data, user_id, session_id)
        return session_data

    async def load_session(self, user_id: str, session_id: str, bypass_cache: bool = False) -> Dict[str, Any]:
        """The session's record, from the cache while the file is the one it was read from. A shallow copy.

        Args:
            bypass_cache: read the file in any case

        Raises:
            SessionNotFoundError: If session doesn't exist
            SessionPermissionError: If user doesn't own the session
            OSError, ValueError: it is there and cannot be read
        """
        cached = None if bypass_cache else self._cache.fresh(session_id)
        if cached is not None:
            cached_data, _cached_time, cached_mark = cached
            # Another process may have written the file since (a woken agent-cli run), or deleted it.
            now = self._mark_now(user_id, session_id)
            if now is not None and now == cached_mark:
                _check_record(cached_data, user_id, session_id)
                logger.debug("Session %s loaded from cache", session_id)
                return cached_data.copy()
        
        session_lock = await self._get_session_lock(session_id)
        async with session_lock:
            path = self._own_file(user_id, session_id)

            # The same mark before and after the read: it had this file. When another process wrote in between, which
            # file was read is not known: no mark, so the next load reads again and changed_on_disk has no answer.
            before = self._mark_now(user_id, session_id)
            session_data = await self._read_session_file_async(path)
            after = self._mark_now(user_id, session_id)
            mark = before if before == after else None

            _check_record(session_data, user_id, session_id)

            self._cache.put(session_id, session_data, mark)

            logger.debug("Session %s loaded from disk", session_id)
            return session_data.copy()

    async def save_session(self, session_data: Dict[str, Any]) -> None:
        """Save a whole record, over the stored one or as a new file.

        Metadata already in the file wins over the caller's, which may be older than the last
        ``update_session_metadata``; a key the file does not have is taken from the caller. Everything else is the
        caller's: to change some fields of a session others write too, use ``change_session``.

        Raises:
            ValueError: If session data is invalid
            SessionDeletedError: this process deleted or archived the session
        """
        self._validate_session_data(session_data)
        
        session_id = session_data["session_id"]
        
        session_lock = await self._get_session_lock(session_id)
        async with session_lock:
            user_id = session_data["user_id"]
            path = self._get_session_path(user_id, session_id)
            
            session_data["updated_at"] = datetime.now(timezone.utc).isoformat()
            
            given = session_data.get("metadata") or {}

            async def merged() -> Dict[str, Any]:
                on_disk = self._metadata_written(session_id, path)
                if on_disk is None:
                    try:
                        on_disk = (await self._read_session_file_async(path)).get("metadata") or {}
                    except (SessionNotFoundError, ValueError):
                        on_disk = {}  # nothing readable to keep: the caller's copy is all there is
                session_data["metadata"] = {**given, **on_disk}
                _note_conversation(session_data)
                return session_data

            await self._rewrite(path, merged)

            async with self._lock:
                await self._index.update_entry(
                    user_id, session_id, SessionIndex.row(session_data),
                )
            self._noted_index_write(session_id)
            
            logger.debug("Saved session %s", session_id)

    @asynccontextmanager
    async def deleting(self, user_id: str, session_id: str) -> AsyncIterator[List[str]]:
        """For the delete of a session with all below it: their ids (``subtree_ids``). While this is open nothing is
        created under one of them (``create_session``): a run that is still ending could file one more session, and it
        would stay behind."""
        going: Set[str] = {session_id}
        self._going.append(going)
        try:
            while True:
                async with self._lock:   # a create that had begun is through, and listed
                    pass
                tree = await self.subtree_ids(user_id, session_id)
                if going.issuperset(tree):
                    break
                going.update(tree)
            yield tree
        finally:
            self._going = [other for other in self._going if other is not going]

    @asynccontextmanager
    async def at_rest(self, session_ids: Callable[[], Iterable[str]], wait: float) -> AsyncIterator[bool]:
        """No save under way in these sessions, and no create at all: their own locks are held, then ``_lock``. For the
        removal of all a user has, which a save that is past its look at the tombstones would undo.

        ``session_ids`` is asked again under the locks: a session may have been created meanwhile. False, with no lock
        held, when somebody has not let go after ``wait`` seconds.
        """
        async with AsyncExitStack() as locks:
            free = True
            try:
                async with asyncio.timeout(wait):
                    known = set(session_ids())
                    while True:
                        for session_id in sorted(known):   # in one order: two of these must not wait for each other
                            await locks.enter_async_context(await self._get_session_lock(session_id))
                        await locks.enter_async_context(self._lock)
                        if known.issuperset(found := set(session_ids())):
                            break
                        known |= found
                        await locks.aclose()
            except TimeoutError:
                await locks.aclose()
                free = False
            yield free

    async def delete_session(self, user_id: str, session_id: str, create_backup: bool = True, *,
                             archived_mtime: Optional[float] = None, with_parent: bool = False) -> None:
        """Delete a session: its file, its index row, its presence files and the files its agents handed over.

        One whose file cannot be read goes too, and so does a row whose file is gone. The sessions below it are the
        caller's to delete first.

        Args:
            create_backup: leave a copy of the file beside the sessions (``.backup_<id>_<time>.json``)
            archived_mtime: For the session archive: it holds the file as of this time, and refuses a delete of a
                newer one. What a restore needs stays -- the handed-over files, the user's stop -- and a late save
                is told that the session is archived, not deleted.
            with_parent: The parent is deleted next. Its delete takes the rows of its children out in one edit, so
                this one leaves the index alone; that the file is gone already is no error then.

        Raises:
            SessionNotFoundError: If session doesn't exist
            SessionPermissionError: If user doesn't own the session
            SessionChangedError: The file was written after ``archived_mtime``
        """
        archived = archived_mtime is not None
        # the session's lock first, as save_session takes it: a save of this session waits until it is gone
        session_lock = await self._get_session_lock(session_id)
        async with session_lock:
            try:
                path, there = self._own_file(user_id, session_id), True
            except SessionNotFoundError:
                await self._index.drop_gone(user_id, session_id)   # its children, whose files went before
                # Not under _lock: it reads every partition of the user.
                if not with_parent and not await self._index.remove_wherever(user_id, session_id):
                    raise
                path, there = self._session_file(user_id, session_id), False
            async with self._lock:
                if there:
                    await self._delete_file(path, user_id, session_id, create_backup, archived_mtime, with_parent)
                elif not archived:
                    await self._remove_handed_over(user_id, session_id)
                remove_session_files(path, keep_stop=archived)
            logger.info("Deleted session %s for user %s", session_id, user_id)

    async def _remove_handed_over(self, user_id: str, session_id: str) -> None:
        await asyncio.to_thread(
            session_files.remove, session_files.root_beside(self.storage_path), user_id, session_id)

    async def _delete_file(self, path: Path, user_id: str, session_id: str, create_backup: bool,
                           archived_mtime: Optional[float], with_parent: bool) -> None:
        """The session's file, what this manager holds of it, and its index row (delete_session, under its locks)."""
        try:
            session_data: Optional[Dict[str, Any]] = await self._read_session_file_async(path)
        except (SessionNotFoundError, ValueError, OSError) as e:
            logger.warning("Deleting session %s despite unreadable file (%s)", session_id, e)
            session_data = None
        if session_data is not None:
            _check_record(session_data, user_id, session_id)

        if create_backup:
            backup_path = path.parent / f".backup_{session_id}_{int(time.time())}.json"
            await self._through(self._copy_whole, path, backup_path)
            logger.info("Created backup at %s", backup_path)

        archived = archived_mtime is not None
        if not archived:   # before the file: without it nobody would ask for them again
            await self._remove_handed_over(user_id, session_id)

        def remove() -> None:
            with _files_locked(path.parent):
                if archived and path.stat().st_mtime != archived_mtime:
                    raise SessionChangedError(f"{path.name} was written after it was archived")
                path.unlink()

        await self._index.drop_gone(user_id, session_id)
        try:
            await self._through(remove)
        finally:
            if not is_there(path):   # also when this was cancelled meanwhile
                self._note_deleted(session_id, archived=archived)

        if with_parent:
            return
        if session_data is not None:
            await self._index.remove_entry(user_id, session_id, extract_parent_id(session_data))
        else:   # nothing says which partition lists it
            await self._index.remove_wherever(user_id, session_id)

    @staticmethod
    def _copy_whole(path: Path, copy: Path) -> None:
        """Copy a file, or leave nothing (a full disk)."""
        try:
            shutil.copy2(path, copy)
        except BaseException:
            copy.unlink(missing_ok=True)
            raise

    async def reinstate_session(self, session_data: Dict[str, Any]) -> None:
        """Put a session back on disk exactly as it was, for the session archive: unlike ``save_session`` it leaves
        ``updated_at``, by which the next pass decides whether to take the session again.

        It does not lift the tombstone (``is_deleted`` drops it once the file is back): lifted before the write, a late
        save of the run that had the session could recreate it first.

        Raises:
            ValueError: the data is invalid, or the id is live, with this user or another (every look-up here assumes
                one owner per id)
        """
        self._validate_session_data(session_data)
        session_id = session_data["session_id"]
        user_id = session_data["user_id"]

        session_lock = await self._get_session_lock(session_id)
        async with session_lock, self._lock:
            path = self._get_session_path(user_id, session_id)
            if is_there(path):
                raise ValueError(f"Session {session_id} is live -- refusing to overwrite it")
            if any(session_files_anywhere(self.storage_path, session_id)):   # not by the cache: archived elsewhere
                raise ValueError(f"Session {session_id} is live for another user -- refusing a second one")

            self._written.pop(session_id, None)
            try:
                stat = await self._atomic_write_async(path, session_data, replacing=_over(path, None))
            except SessionChangedError:  # another process made it since the look above
                raise ValueError(f"Session {session_id} is live -- refusing to overwrite it") from None
            self._cache.wrote(session_id, session_data, _disk_mark(stat))
            await self._index.update_entry(
                user_id, session_id, SessionIndex.row(session_data),
            )
            logger.info("Reinstated session %s for user %s", session_id, user_id)

    def clear_cache(self) -> None:
        """Forget what is held of the sessions in memory; the files stay."""
        self._cache.clear()
        logger.debug("Session cache cleared")

    def get_cache_stats(self) -> Dict[str, Any]:
        """``SessionCache.stats``."""
        return self._cache.stats()
