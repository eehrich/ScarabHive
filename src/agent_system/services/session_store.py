"""Where sessions live on disk: ids and paths, owners, tombstones, and reading and writing one session file."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import weakref
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
from uuid import uuid4

from ..paths import data_path
from ..utils.deep_copy import deep_copy
from ..utils.io import atomic_write_json, read_json_retrying
from .session_cache import SessionCache
from .session_index import SessionIndex
from .session_paths import sanitize_user_id, session_files_anywhere, validate_session_id

logger = logging.getLogger(__name__)


class SessionNotFoundError(Exception):
    """Raised when a session cannot be found."""
    pass


class SessionPermissionError(Exception):
    """Raised when user doesn't have permission to access a session."""
    pass


class SessionDeletedError(Exception):
    """Raised when a write would bring back a session this manager has deleted."""


# How many sessions' last writes SessionManager._written keeps; the oldest goes first.
_WRITTEN_KEPT = 1024


def _file_key(stat: Optional[os.stat_result]) -> Optional[tuple[int, int, int]]:
    """What tells one write of a file from another: its id, mtime and size. None where the file system gives files
    no id (st_ino 0: FAT, some network shares) -- there every save reads the file, as before."""
    if stat is None or not stat.st_ino:
        return None
    return (stat.st_ino, stat.st_mtime_ns, stat.st_size)


def _disk_mark(stat: Optional[os.stat_result]) -> Optional[tuple[int, int, int]]:
    """What tells whether a session file changed since this process had it (changed_on_disk, the cache): its id,
    mtime and size. Not a clock: a file's time advances in steps (~16 ms on Windows) and lags time.time(), so a
    write by another process just after one of ours stamped older than ours and went unseen. An id of 0 (FAT) still
    leaves mtime and size; no stat, no mark."""
    return None if stat is None else (stat.st_ino, stat.st_mtime_ns, stat.st_size)


class SessionStore:
    """Where sessions live on disk: ids and paths, owners, tombstones, and reading and writing one session file."""

    def __init__(self, storage_path: Optional[str] = None):
        """Initialize the shared state of a SessionManager.

        Args:
            storage_path: Base directory for session storage (default:
                ``sessions`` in the data directory, agent_system/paths.py)
        """
        self.storage_path = Path(storage_path) if storage_path is not None else data_path("sessions")
        self.storage_path.mkdir(parents=True, exist_ok=True)

        # Recently used sessions, and what this process has seen of their files (changed_on_disk)
        self._cache = SessionCache()
        # The file this process wrote last for each session, as it stood then -- its id, mtime and size -- and the
        # metadata written into it (_write_session_file). save_session takes the file's metadata from here as long
        # as the file stats the same, instead of reading the whole conversation again before every save.
        self._written: Dict[str, tuple[tuple[int, int, int], Dict[str, Any]]] = {}
        self._lock = asyncio.Lock()

        # Per-session locks to prevent concurrent writes to the same session. Weak values, as
        # SessionService.save_lock keeps its own: a lock lives while somebody holds or waits on it (each
        # caller keeps it in a local across its ``async with``), and goes with the last of them -- a dict
        # kept one per session ever touched, for the life of the process.
        self._session_locks: "weakref.WeakValueDictionary[str, asyncio.Lock]" = weakref.WeakValueDictionary()

        # Sessions deleted in this process. A run that was still going -- or its request handler, or a checkpoint
        # -- saves its session after the delete; that save must not bring the session back.
        self._deleted: set[str] = set()

        # When this process last wrote a session's index row (time.monotonic()), for the touch-only
        # writes INDEX_TOUCH_SECONDS spaces out. Pruned to the window as it grows.
        self._index_written: Dict[str, float] = {}

        # The index partitions: read and written as the session files are.
        self._index = SessionIndex(
            self.storage_path,
            read_session=self._read_session_file_async,
            write=self._atomic_write,
        )

        logger.info("SessionManager initialized with storage_path=%s", self.storage_path)

    async def _get_session_lock(self, session_id: str) -> asyncio.Lock:
        """Get or create a lock for a specific session.
        
        Args:
            session_id: Session ID to get lock for
            
        Returns:
            asyncio.Lock for this session
        """
        # No await between the look-up and the insert: no other task gets between them.
        lock = self._session_locks.get(session_id)
        if lock is None:
            lock = self._session_locks[session_id] = asyncio.Lock()
        return lock

    def _sanitize_user_id(self, user_id: str) -> str:
        """Sanitize user_id to prevent directory traversal (``session_paths.sanitize_user_id``)."""
        return sanitize_user_id(user_id)

    def _validate_session_id(self, session_id: str) -> str:
        """Validate and sanitize session ID (``session_paths.validate_session_id``).

        The check callers outside make before they hand an id on: the app, the
        sub-agent manager, the tool approvals.

        Raises:
            ValueError: If session ID contains invalid characters
        """
        return validate_session_id(session_id)

    def belongs_to(self, user_id: str, session_id: str) -> bool:
        """Whether ``session_id`` is one of ``user_id``'s sessions.

        One stat call, for callers that must not answer about a session before
        knowing it is the asker's -- ``load_session`` decides the same thing, but
        reads and parses the whole file for it. Used by the poll behind the
        sessions pane, which asks about every row on screen, several times a minute.

        Goes through ``_session_file`` rather than ``_get_session_path``: the latter
        CREATES the user directory on its way to the path, and a question is not a
        reason to write to disk.

        Weaker than ``load_session``'s check in one way, and deliberately: that one
        also holds the file's own ``user_id`` against the asker, because a directory
        is not the last word on who owns a session. Two accounts can share a
        directory where the filesystem ignores case -- ``Alice`` and ``alice`` are
        two users to SQLite and one directory to Windows. Every listing in this class
        already answers from that shared directory, so this adds no exposure that a
        session list does not; it is the pre-existing case-folding gap, not a new one.

        False for a session that exists only in memory (one a run is creating right
        now, before its first save). Say "not yours" rather than "not there": the
        caller is deciding what to hand out.
        """
        try:
            return self._session_file(user_id, session_id).exists()
        except ValueError:  # a session id that cannot name a file cannot be anyone's
            return False

    def _get_session_path(self, user_id: str, session_id: str) -> Path:
        """Get the file path for a session.
        
        Args:
            user_id: User identifier
            session_id: Session identifier
        
        Returns:
            Path object for the session file
            
        Raises:
            ValueError: If session_id contains invalid characters
        """
        path = self._session_file(user_id, session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _session_file(self, user_id: str, session_id: str) -> Path:
        """Where a session's file would be -- without making anything.

        Split out of ``_get_session_path`` for the readers: that one creates the
        user directory, which is right for a save and wrong for a question. Same
        validation either way, so the two can never name different files.

        Raises:
            ValueError: If session_id contains invalid characters
        """
        # Sanitize user_id to prevent directory traversal
        safe_user_id = self._sanitize_user_id(user_id)
        # Validate session_id format
        safe_session_id = self._validate_session_id(session_id)

        return self.storage_path / safe_user_id / f"{safe_session_id}.json"

    def _generate_session_id(self) -> str:
        """Generate a unique session ID.
        
        Returns:
            Short alphanumeric session ID (10 characters)
        """
        return uuid4().hex[:10]

    def session_id_exists(self, session_id: str) -> bool:
        """Check if a session ID exists for ANY user (global collision check).
        
        Args:
            session_id: Session ID to check
        
        Returns:
            True if session exists for any user, False otherwise
        """
        # Check in-memory cache first (avoids filesystem race)
        if self._cache.fresh(session_id) is not None:
            return True

        # Check all user directories for this session ID
        return any(session_files_anywhere(self.storage_path, session_id))

    async def find_session_owner_async(self, session_id: str) -> Optional[str]:
        """Find the user_id that owns a session (async version).

        Args:
            session_id: Session ID to find

        Returns:
            user_id if session found, None otherwise
        """
        # Check in-memory cache first (avoids filesystem race when session
        # was just created by another coroutine in the same process).
        cached = self._cache.fresh(session_id)
        if cached is not None:
            return cached[0].get("user_id")

        for session_file in session_files_anywhere(self.storage_path, session_id):
            try:
                session_data = await self._read_session_file_async(session_file)
                return session_data.get("user_id")
            except Exception as e:
                return self._owner_by_directory(session_file, e)
        return None

    def find_session_owner(self, session_id: str) -> Optional[str]:
        """Find the user_id that owns a session (sync version - use find_session_owner_async in async contexts).

        Args:
            session_id: Session ID to find

        Returns:
            user_id if session found, None otherwise
        """
        # Check in-memory cache first
        cached = self._cache.fresh(session_id)
        if cached is not None:
            return cached[0].get("user_id")

        for session_file in session_files_anywhere(self.storage_path, session_id):
            try:
                session_data = self._read_session_file(session_file)
                return session_data.get("user_id")
            except Exception as e:
                return self._owner_by_directory(session_file, e)
        return None

    @staticmethod
    def _owner_by_directory(session_file: Path, error: Exception) -> str:
        """The owner of a session file that is there but cannot be read: the directory it is in."""
        # If file exists but can't be read (e.g., Windows file lock),
        # fall back to directory name as user_id to avoid false "not exists"
        logger.debug(
            f"Could not read session file {session_file} ({error}), "
            f"using directory name as owner: {session_file.parent.name}"
        )
        return session_file.parent.name

    def _validate_session_data(self, data: Dict[str, Any]) -> None:
        """Validate session data structure.
        
        Args:
            data: Session data dictionary
        
        Raises:
            ValueError: If required fields are missing or invalid
        """
        required_fields = ["session_id", "user_id", "created_at", "updated_at", 
                          "title", "agent_name", "llm_profile", "messages"]
        
        for field in required_fields:
            if field not in data:
                raise ValueError(f"Missing required field: {field}")
        
        if not isinstance(data["messages"], list):
            raise ValueError("messages must be a list")
        
        # Validate message structure
        for i, msg in enumerate(data["messages"]):
            if not isinstance(msg, dict):
                raise ValueError(f"Message {i} must be a dict")
            if "role" not in msg or "content" not in msg:
                raise ValueError(f"Message {i} missing role or content")

    def _atomic_write(self, path: Path, data: Dict[str, Any]) -> os.stat_result:
        """Write a session or index file atomically (``utils.io.atomic_write_json``); the file's stat as written.

        NOTE: This is a synchronous method. Use _atomic_write_async() in async contexts
        to avoid blocking the event loop.
        """
        written = atomic_write_json(path, data)
        logger.debug("Atomically wrote session to %s", path)
        return written

    def is_deleted(self, session_id: str) -> bool:
        """Whether this manager has deleted the session and its file is still gone: nothing here writes it again.

        Written again by another process -- agent-cli, a woken run -- it is a session again. With session presence
        on, that process could only take it once the runs of this one had let it go, so none of their saves is still
        to come. Without presence, or for a run started with force, a run of this process still going may save over
        it -- as two processes on one session overwrite each other's saves anyway.
        """
        if session_id not in self._deleted:
            return False
        if self.session_id_exists(session_id):
            self._deleted.discard(session_id)
            return False
        return True

    def forget_removed_sessions(self, session_ids: Iterable[str]) -> None:
        """Sessions whose files were removed with their user (services/user_data.py): out of the cache, and
        tombstoned -- a late save of a run still going must not bring one back."""
        for session_id in session_ids:
            self._cache.drop(session_id)
            self._written.pop(session_id, None)
            self._deleted.add(session_id)

    def lift_tombstone(self, session_id: str) -> None:
        """Let this manager write *session_id* again after it deleted it (is_deleted).

        For an id that comes back on purpose -- the session of an agent called as a tool has the same id for every
        call in one caller session (Agent.tool_session_id), and tombstoned, it was never stored again in this
        process (Agent._open_tool_session makes it afresh) -- by a caller that knows no run of this process still
        has it: the tombstone is what keeps such a run's late save from bringing it back.
        """
        self._deleted.discard(session_id)

    async def _write_session_file(self, path: Path, session_data: Dict[str, Any]) -> os.stat_result:
        """Write a session file -- never one of a deleted session (see ``is_deleted``). The file's stat as written.

        Every caller holds the session's lock or ``_lock``; delete_session holds both, so no write slips between
        the check and the delete.
        """
        session_id = session_data["session_id"]
        if self.is_deleted(session_id):
            raise SessionDeletedError(f"Session {session_id} has been deleted")
        self._written.pop(session_id, None)   # until this write is done, the file is nobody's known one
        stat = await self._atomic_write_async(path, session_data)
        key = _file_key(stat)
        if key is not None:
            self._written[session_id] = (key, deep_copy(session_data.get("metadata") or {}))
            if len(self._written) > _WRITTEN_KEPT:   # oldest write first: a session left out is read once again
                del self._written[next(iter(self._written))]
        return stat

    async def _atomic_write_async(self, path: Path, data: Dict[str, Any]) -> os.stat_result:
        """Async wrapper for atomic write to avoid blocking event loop.

        A cancel does not stop the thread, so it does not end the wait either: the write finishes first, then the
        cancel goes on. Ended at once, it let go of the caller's locks (the session's, SessionService.save_lock)
        while the thread still wrote -- and a checkpoint stopped before a run's final save, or a failed run's save
        cancelled before its turn is put back, landed after the save that followed it, older data over newer.
        """
        write = asyncio.ensure_future(asyncio.to_thread(self._atomic_write, path, data))
        try:
            return await asyncio.shield(write)
        except asyncio.CancelledError:
            while not write.done():
                try:
                    await asyncio.wait({write})
                except asyncio.CancelledError:
                    pass  # cancelled again; the thread still writes
            if not write.cancelled():
                write.exception()  # retrieved: _atomic_write logged its own failure, the cancel is what goes on
            raise

    def _read_session_file(self, path: Path) -> Dict[str, Any]:
        """Read and validate session file.
        
        NOTE: This is a synchronous method. Use _read_session_file_async() in async contexts
        to avoid blocking the event loop.
        
        Args:
            path: Session file path
        
        Returns:
            Session data dictionary
        
        Raises:
            SessionNotFoundError: If file doesn't exist
            ValueError: If JSON is invalid or data is corrupt
        """
        if not path.exists():
            raise SessionNotFoundError(f"Session file not found: {path}")
        
        try:
            data = read_json_retrying(path)
            self._validate_session_data(data)
            return data
            
        except json.JSONDecodeError as e:
            logger.error("Corrupt session file %s: %s", path, e)
            raise ValueError(f"Corrupt session file: {path.name}") from e
        except Exception as e:
            logger.error("Failed to read session %s: %s", path, e)
            raise

    async def _read_session_file_async(self, path: Path) -> Dict[str, Any]:
        """Async wrapper for reading session file to avoid blocking event loop."""
        return await asyncio.to_thread(self._read_session_file, path)

    # The names these had while they were private; plugins and tests still call them.
    _session_id_exists_globally = session_id_exists
    _find_session_owner_async = find_session_owner_async
    _find_session_owner = find_session_owner
