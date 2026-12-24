"""Where sessions live on disk: ids and paths, owners, tombstones, and reading and writing one session file."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, ContextManager, Dict, Iterable, Iterator, List, Optional, Set, TypeVar
from uuid import uuid4

from filelock import FileLock

from ..paths import data_path
from ..utils.deep_copy import deep_copy
from ..utils.io import atomic_write_json, read_json_retrying
from .session_cache import SessionCache
from .session_index import INDEX_LOCK_TIMEOUT, SessionIndex
from .session_paths import is_there, sanitize_user_id, session_files_anywhere, validate_session_id

logger = logging.getLogger(__name__)

T = TypeVar("T")


class SessionNotFoundError(Exception):
    """Raised when a session cannot be found."""
    pass


class SessionOfAnotherIdError(SessionNotFoundError):
    """There is no session of this id, but its file is taken: by one whose id differs in case, where the file system
    ignores case. A new session of this id has no place either."""


class SessionPermissionError(Exception):
    """Raised when user doesn't have permission to access a session."""
    pass


class SessionDeletedError(Exception):
    """Raised when a write would bring back a session this manager has deleted, or the session archive has taken."""


class SessionChangedError(Exception):
    """Raised instead of a write when the session's file is no longer the one the write was made from."""


#: How many sessions' last writes SessionStore._written keeps; the oldest goes first.
_WRITTEN_KEPT = 1024


def _file_key(stat: Optional[os.stat_result]) -> Optional[tuple[int, int, int]]:
    """What tells one write of a file from another: its id, mtime and size. None where the file system gives files
    no id (st_ino 0: FAT, some network shares): there every save reads the file."""
    if stat is None or not stat.st_ino:
        return None
    return (stat.st_ino, stat.st_mtime_ns, stat.st_size)


def _disk_mark(stat: Optional[os.stat_result]) -> Optional[tuple[int, int, int]]:
    """What tells whether a session file changed since this process had it: its id, mtime and size; no stat, no mark.

    Not a time alone: a file's time advances in steps and lags the clock, so another process's write right after ours
    can bear an older one. Where the file system gives no id (0), mtime and size are left.
    """
    return None if stat is None else (stat.st_ino, stat.st_mtime_ns, stat.st_size)


def _mark_of(path: Path) -> Optional[tuple[int, int, int]]:
    """The file's mark as it lies now (_disk_mark); None when there is none. OSError when that cannot be told."""
    try:
        return _disk_mark(path.stat())
    except FileNotFoundError:
        return None


@contextmanager
def _files_locked(user_dir: Path) -> Iterator[None]:
    """Held across processes for the moment in which one session file of the directory is looked at and then replaced or
    deleted. Blocks: in a worker thread."""
    # not *.lock: in a user directory those are session presence locks
    lock = FileLock(str(user_dir / ".sessions.mutex"), timeout=INDEX_LOCK_TIMEOUT)
    with lock.acquire(poll_interval=0.005):
        yield


def _over(path: Path, mark: Optional[tuple[int, int, int]]) -> Callable[[], ContextManager[None]]:
    """What a write holds while it replaces the file (atomic_write_json): it goes only over the file with ``mark``
    (None: there was none), else SessionChangedError."""
    @contextmanager
    def only_that_one() -> Iterator[None]:
        with _files_locked(path.parent):
            if _mark_of(path) != mark:
                raise SessionChangedError(f"{path.name} was written by another process")
            yield
    return only_that_one


def _check_record(session_data: Dict[str, Any], user_id: str, session_id: str) -> None:
    """Raise SessionPermissionError unless the record is ``user_id``'s, SessionOfAnotherIdError unless it is this
    session's. A record names its user as its directory is named (sanitize_user_id)."""
    if session_data["user_id"] != sanitize_user_id(user_id):
        raise SessionPermissionError(f"User {user_id} doesn't own session {session_id}")
    if session_data["session_id"] != session_id:
        raise SessionOfAnotherIdError(f"Session {session_id} not found: the file holds {session_data['session_id']}")


class SessionStore:
    """What ``SessionManager`` stands on: the state its parts share, and one session file read and written."""

    def __init__(self, storage_path: Optional[str] = None):
        """``storage_path``: the directory of all sessions; without it ``sessions`` in the data directory."""
        self.storage_path = Path(storage_path) if storage_path is not None else data_path("sessions")
        self.storage_path.mkdir(parents=True, exist_ok=True)

        # Recently used sessions, and what this process has seen of their files (changed_on_disk)
        self._cache = SessionCache()
        # The file this process wrote last for each session (_file_key) and the metadata in it: as long as the file
        # is that one, save_session takes its metadata from here instead of reading the whole conversation.
        self._written: Dict[str, tuple[tuple[int, int, int], Dict[str, Any]]] = {}
        self._lock = asyncio.Lock()

        # One lock per session, against concurrent writes. Weak values: a lock goes with the last one who holds or
        # waits on it, instead of staying for every session this process ever touched.
        self._session_locks: "weakref.WeakValueDictionary[str, asyncio.Lock]" = weakref.WeakValueDictionary()

        # Sessions deleted in this process: a run that was still going saves its session after the delete, and that
        # save must not bring it back.
        self._deleted: set[str] = set()
        # Those of them the session archive holds (why_gone).
        self._archived: set[str] = set()
        # The trees being deleted (SessionManager.deleting).
        self._going: List[Set[str]] = []

        # When this process last wrote a session's index row (time.monotonic()): INDEX_TOUCH_SECONDS spaces out
        # the writes that only touch it.
        self._index_written: Dict[str, float] = {}

        self._index = SessionIndex(
            self.storage_path,
            read_session=self._read_session_file_async,
            write=self._atomic_write,
        )

        logger.info("SessionManager initialized with storage_path=%s", self.storage_path)

    async def _get_session_lock(self, session_id: str) -> asyncio.Lock:
        """The session's lock, made when nobody has it. The caller keeps it in a local across its ``async with``: it
        lives only while somebody refers to it."""
        # No await between the look-up and the insert: no other task gets between them.
        lock = self._session_locks.get(session_id)
        if lock is None:
            lock = self._session_locks[session_id] = asyncio.Lock()
        return lock

    def _sanitize_user_id(self, user_id: str) -> str:
        """``session_paths.sanitize_user_id``."""
        return sanitize_user_id(user_id)

    def _validate_session_id(self, session_id: str) -> str:
        """``session_paths.validate_session_id``, for callers outside: ValueError if it is no session id."""
        return validate_session_id(session_id)

    def belongs_to(self, user_id: str, session_id: str) -> bool:
        """Whether ``session_id`` is one of ``user_id``'s sessions: one stat, nothing read, nothing made on disk. For
        callers that ask about many sessions at once.

        It goes by the directory, not by the record's own ``user_id``: where the file system ignores case, two accounts
        whose names differ in case share one, as they do in every listing. False for a session that has no file yet (its
        first run is going on).
        """
        try:
            return is_there(self._session_file(user_id, session_id))
        except ValueError:  # a session id that cannot name a file cannot be anyone's
            return False

    def _get_session_path(self, user_id: str, session_id: str) -> Path:
        """The path of a session's file, its directory made: for a write. ValueError for an id that is none."""
        path = self._session_file(user_id, session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _session_file(self, user_id: str, session_id: str) -> Path:
        """Where a session's file would be, nothing made: for a question. ValueError for an id that is none."""
        safe_user_id = self._sanitize_user_id(user_id)
        safe_session_id = self._validate_session_id(session_id)

        return self.storage_path / safe_user_id / f"{safe_session_id}.json"

    def _own_file(self, user_id: str, session_id: str) -> Path:
        """The file of ``user_id``'s session, which is there.

        Raises:
            SessionPermissionError: the session is another user's
            SessionNotFoundError: there is no such session
            ValueError: If session_id contains invalid characters
        """
        path = self._session_file(user_id, session_id)
        if is_there(path):
            return path
        if any(session_files_anywhere(self.storage_path, session_id, skip_user=path.parent.name)):
            raise SessionPermissionError(f"Session {session_id} belongs to another user")
        if is_there(path):  # made while the other directories were looked through
            return path
        self._file_gone(user_id, session_id)
        raise SessionNotFoundError(f"Session {session_id} not found")

    def _file_gone(self, user_id: str, session_id: str) -> None:
        """``user_id`` has no file of the session: a copy of theirs in the cache is one another process deleted, and
        answers for the session no longer."""
        cached = self._cache.entries.get(session_id)
        if cached is not None and cached[0]["user_id"] == sanitize_user_id(user_id):
            self._cache.drop(session_id)

    def _generate_session_id(self) -> str:
        """A new id: 10 hex digits."""
        return uuid4().hex[:10]

    def session_id_exists(self, session_id: str) -> bool:
        """Whether any user has a session with this id."""
        if self._cache.fresh(session_id) is not None:
            return True

        return any(session_files_anywhere(self.storage_path, session_id))

    async def find_session_owner_async(self, session_id: str) -> Optional[str]:
        """The user who has the session, or None when nobody does."""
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
        """``find_session_owner_async`` for callers without an event loop; on one it would block it."""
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
        """The owner of a session file that is there but cannot be read (another program holds it, say): the directory it
        is in. "Nobody's" would let somebody else take the id."""
        logger.debug(
            f"Could not read session file {session_file} ({error}), "
            f"using directory name as owner: {session_file.parent.name}"
        )
        return session_file.parent.name

    def _validate_session_data(self, data: Dict[str, Any]) -> None:
        """ValueError unless the record has every required field and its messages have a role and content."""
        required_fields = ["session_id", "user_id", "created_at", "updated_at", 
                          "title", "agent_name", "llm_profile", "messages"]
        
        for field in required_fields:
            if field not in data:
                raise ValueError(f"Missing required field: {field}")
        
        if not isinstance(data["messages"], list):
            raise ValueError("messages must be a list")
        
        for i, msg in enumerate(data["messages"]):
            if not isinstance(msg, dict):
                raise ValueError(f"Message {i} must be a dict")
            if "role" not in msg or "content" not in msg:
                raise ValueError(f"Message {i} missing role or content")

    def _atomic_write(self, path: Path, data: Dict[str, Any], *,
                      replacing: Optional[Callable[[], ContextManager[None]]] = None) -> os.stat_result:
        """Write a session or index file atomically (``utils.io.atomic_write_json``); the file's stat as written.

        Blocks: on the event loop use ``_atomic_write_async``.
        """
        written = atomic_write_json(path, data, replacing=replacing)
        logger.debug("Atomically wrote session to %s", path)
        return written

    def is_deleted(self, session_id: str) -> bool:
        """Whether this manager has deleted the session and its file is still gone: nothing here writes it again.

        Written again by another process (agent-cli, a woken run) it is a session again. With session presence on, that
        process could only take it after the runs of this one had let it go, so none of their saves is still to come;
        without it they may overwrite each other, as two processes on one session do anyway.
        """
        if session_id not in self._deleted:
            return False
        if self.session_id_exists(session_id):
            self._deleted.discard(session_id)
            return False
        return True

    def why_gone(self, session_id: str) -> Optional[str]:
        """How a refusal names it that nothing here writes the session again (``is_deleted``); None when it may be
        written: "Session x has been <this>"."""
        if not self.is_deleted(session_id):
            return None
        return "archived; restore it from the archive" if session_id in self._archived else "deleted"

    def _note_deleted(self, session_id: str, *, archived: bool = False) -> None:
        """The session's file was removed: out of the cache, and tombstoned."""
        self._cache.drop(session_id)
        self._written.pop(session_id, None)
        self._deleted.add(session_id)
        if archived:
            self._archived.add(session_id)
        else:
            self._archived.discard(session_id)

    def forget_removed_sessions(self, session_ids: Iterable[str]) -> None:
        """Sessions whose files were removed with their user (services/user_data.py): out of the cache, and tombstoned."""
        for session_id in session_ids:
            self._note_deleted(session_id)

    def lift_tombstone(self, session_id: str) -> None:
        """Let this manager write *session_id* again after it deleted it (is_deleted).

        For an id that comes back on purpose: an agent called as a tool has the same session id for every call in one
        caller session (Agent.tool_session_id). Only for a caller that knows no run of this process still has the
        session: its late save would bring the deleted one back.
        """
        self._deleted.discard(session_id)

    async def _write_session_file(self, path: Path, session_data: Dict[str, Any], *,
                                  replacing: Optional[Callable[[], ContextManager[None]]] = None) -> os.stat_result:
        """Write a session file, never one of a deleted session (``is_deleted``); the file's stat as written.
        ``replacing``: ``_over`` the file it was made from.

        Every caller holds the session's lock or ``_lock``; delete_session holds both, so no write slips between
        the check and the delete.
        """
        session_id = session_data["session_id"]
        gone = self.why_gone(session_id)
        if gone:
            raise SessionDeletedError(f"Session {session_id} has been {gone}")
        self._written.pop(session_id, None)   # until this write is done, the file is nobody's known one
        stat = await self._atomic_write_async(path, session_data, replacing=replacing)
        key = _file_key(stat)
        if key is not None:
            self._written[session_id] = (key, deep_copy(session_data.get("metadata") or {}))
            if len(self._written) > _WRITTEN_KEPT:   # oldest write first: a session left out is read once again
                del self._written[next(iter(self._written))]
        return stat

    async def _atomic_write_async(self, path: Path, data: Dict[str, Any], *,
                                  replacing: Optional[Callable[[], ContextManager[None]]] = None) -> os.stat_result:
        """``_atomic_write`` in a thread (``_through``)."""
        return await self._through(self._atomic_write, path, data, replacing=replacing)

    @staticmethod
    async def _through(change: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """``change`` to a session file, in a thread.

        A cancel does not stop the thread, so the change finishes first and the cancel goes on then. Otherwise the
        caller's locks would be free while the thread is still at it, and the save that comes next be overwritten with
        older data.
        """
        going_on = asyncio.ensure_future(asyncio.to_thread(change, *args, **kwargs))
        try:
            return await asyncio.shield(going_on)
        except asyncio.CancelledError:
            while not going_on.done():
                try:
                    await asyncio.wait({going_on})
                except asyncio.CancelledError:
                    pass  # cancelled again; the thread is still at it
            if not going_on.cancelled():
                going_on.exception()  # retrieved: the cancel is what goes on
            raise

    def _read_session_file(self, path: Path) -> Dict[str, Any]:
        """The record in a session file.

        Blocks: on the event loop use ``_read_session_file_async``.

        Raises:
            SessionNotFoundError: there is no such file
            ValueError: it holds no valid record
            OSError: it cannot be read
        """
        try:
            data = read_json_retrying(path)
            self._validate_session_data(data)
            return data

        except FileNotFoundError:
            raise SessionNotFoundError(f"Session file not found: {path}") from None
        except json.JSONDecodeError as e:
            logger.error("Corrupt session file %s: %s", path, e)
            raise ValueError(f"Corrupt session file: {path.name}") from e
        except Exception as e:
            logger.error("Failed to read session %s: %s", path, e)
            raise

    async def _read_session_file_async(self, path: Path) -> Dict[str, Any]:
        """``_read_session_file`` in a thread."""
        return await asyncio.to_thread(self._read_session_file, path)

    # The names plugins and tests call.
    _session_id_exists_globally = session_id_exists
    _find_session_owner_async = find_session_owner_async
    _find_session_owner = find_session_owner
