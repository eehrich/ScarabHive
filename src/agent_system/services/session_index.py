"""The index of a session store: which sessions a user has, without opening them.

Per user, ``index.json`` holds a row per top-level session, and every parent
with sub-agents has a partition of its own, ``.subs.<parent>.index.json``, so
that parallel processes spawning sub-agents write different files. The listings
read these rows, never the session files.

``SessionManager`` decides when the index changes (after a write or a delete,
under its own ``_lock``), this class how: under a file lock per partition that
spans processes. It reads a session file only to rebuild a lost index.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional

from filelock import FileLock
from filelock import Timeout as LockTimeout

from ..utils.io import read_json_retrying
from .session_paths import is_there, user_dir_of, validate_session_id

logger = logging.getLogger(__name__)

#: How long an index edit waits for another process holding the same index, in seconds. An edit is one read and
#: one write; whoever holds it this long hangs, and an error is better than hanging with it.
INDEX_LOCK_TIMEOUT = 30.0

#: How many sub-sessions SessionIndex._not_in_main holds before it starts again.
_NOT_IN_MAIN_KEPT = 10000

#: What an edit of an index file does after ``change`` has seen it.
_WRITE, _DELETE, _SKIP = "write", "delete", "skip"

#: The partitions by name: the main index, and ``<SUBS_PREFIX><parent><SUBS_SUFFIX>`` for the children of one
#: parent.
MAIN_INDEX = "index.json"
SUBS_PREFIX = ".subs."
SUBS_SUFFIX = ".index.json"

#: A file per user directory whose mtime says when the session list last changed as the list shows it. Every
#: process sets it; the run event stream looks at it and tells the web UI to read the list again. Its name is
#: neither ``*.lock`` (a presence lock) nor ``*.json`` (a session).
LIST_MARK = ".list_changed"

#: What of a root's row the list shows, besides ``updated_at`` (_as_listed).
_LISTED_FIELDS = ("title", "agent_name", "created_at", "folder", "category", "parent_session")


def _as_listed(rows: Dict[str, Any]) -> tuple:
    """The main index as the session list shows it: each root's shown fields, and the order by ``updated_at``.

    Of ``updated_at`` only the hour: a save that moves the time of the session already on top changes nothing, while
    the list groups by the viewer's local day, which is not known here.
    """
    rows = {sid: row for sid, row in rows.items() if isinstance(row, dict)}
    shown = {sid: (*(row.get(f) for f in _LISTED_FIELDS), str(row.get("updated_at") or "")[:13])
             for sid, row in rows.items()}
    order = sorted(rows, key=lambda sid: str(rows[sid].get("updated_at") or ""), reverse=True)
    return shown, order


def mark_list_changed(root: Path, user_id: str) -> None:
    """Say that ``user_id``'s session list changed. Never raises: the index write it follows stands.

    One process's marks only rise, whatever the clock does: at least a microsecond past the last one, two seconds on
    a file system that keeps no finer times (FAT). Two processes marking at the same instant may write one time.
    """
    try:
        mark = user_dir_of(root, user_id) / LIST_MARK
        try:
            last = mark.stat().st_mtime_ns
        except FileNotFoundError:
            last = 0
            mark.touch()
        for step in (1000, 2 * 10**9):
            now = max(time.time_ns(), last + step)
            os.utime(mark, ns=(now, now))
            if mark.stat().st_mtime_ns > last:
                break
    except Exception as e:
        logger.warning("Failed to mark the session list of %s as changed: %s", user_id, e)


def list_version(root: Path, user_id: str) -> str:
    """When ``user_id``'s session list last changed (the mark's mtime in ns), "0" if it never did. Never raises."""
    try:
        return str((user_dir_of(root, user_id) / LIST_MARK).stat().st_mtime_ns)
    except (OSError, ValueError):
        return "0"


def extract_parent_id(session_data_or_metadata: Dict[str, Any]) -> Optional[str]:
    """The parent's id from a session record or an index row; None for a top-level session."""
    parent = session_data_or_metadata.get("parent_session")
    if isinstance(parent, dict):
        pid = parent.get("session_id")
        if isinstance(pid, str) and pid:
            return pid
    return None


def _read_partition(path: Path, what: str) -> Optional[Dict[str, Dict[str, Any]]]:
    """One index file as it lies on disk; None when it cannot be read or holds no object. ``what`` names it in the
    warning: a broken index must not fail a listing."""
    try:
        data = read_json_retrying(path)
    except Exception as e:
        logger.warning("Failed to read %s %s: %s", what, path, e)
        return None
    return data if isinstance(data, dict) else None


class SessionIndex:
    """The index partitions of every user under one session store.

    ``read_session`` reads and validates one session file (for a rebuild),
    ``write`` writes one file atomically; both are the manager's.
    """

    def __init__(
        self,
        storage_path: Path,
        *,
        read_session: Callable[[Path], Awaitable[Dict[str, Any]]],
        write: Callable[[Path, Dict[str, Any]], None],
    ) -> None:
        self.storage_path = storage_path
        self._read_session = read_session
        self._write = write
        # Sub-sessions whose row this process knows to be out of the main index (update_entry).
        self._not_in_main: set[tuple[str, str]] = set()

    def path(self, user_id: str, parent_session_id: Optional[str] = None) -> Path:
        """The file of a partition: the main index, or with ``parent_session_id`` that parent's. ValueError for an id
        that is none."""
        user_dir = user_dir_of(self.storage_path, user_id)
        if parent_session_id:
            safe_parent = validate_session_id(parent_session_id)
            return user_dir / f"{SUBS_PREFIX}{safe_parent}{SUBS_SUFFIX}"
        return user_dir / MAIN_INDEX

    @staticmethod
    def lock_path(index_path: Path) -> Path:
        """The lock file of one index partition.

        Not ``*.lock``: in a user directory those are session presence locks, and it would be listed as a running
        session. Nor deleted with its partition: unlinking a lock file another process is opening breaks the
        exclusion on POSIX, so an empty one stays there per parent that ever had children.
        """
        return index_path.parent / f".{index_path.name}.mutex"

    def _edit_locked(
        self,
        user_id: str,
        parent_session_id: Optional[str],
        change: Callable[[Dict[str, Any]], str],
        missing: Optional[Dict[str, Any]],
        corrupt_is_missing: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Read one index partition, let ``change`` work on it, write it back: the one place an index is modified.

        Under an OS file lock, because several processes (the API, agent-cli runs) share the file; one that dies
        drops it. Blocks: runs in a worker thread.

        ``change`` returns ``_WRITE``, ``_DELETE`` (the partition goes: its last child left) or ``_SKIP``. A missing
        file is ``missing`` to start from; with ``missing`` None nothing is edited and None comes back, so that the
        caller rebuilds outside the lock -- a rebuild reads every session file.
        """
        path = self.path(user_id, parent_session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = FileLock(str(self.lock_path(path)), timeout=INDEX_LOCK_TIMEOUT)
        try:
            lock.acquire()
        except LockTimeout as exc:
            raise IOError(
                f"{path.name} of {user_id} is held by another process "
                f"(waited {INDEX_LOCK_TIMEOUT:.0f}s)") from exc
        existed, listed = True, False
        try:
            try:
                data = read_json_retrying(path)
                if not isinstance(data, dict):
                    raise ValueError(f"{path.name} is not an object")
            except FileNotFoundError:
                if missing is None:
                    return None
                data, existed = dict(missing), False
            except ValueError:
                # Only the rebuild may throw an unreadable index away: it is the repair.
                if not corrupt_is_missing or missing is None:
                    raise
                data, existed = dict(missing), False
            # a shallow copy: the changers replace or drop rows, none edits one in place
            before = dict(data) if parent_session_id is None else None
            action = change(data)
            if action == _WRITE:
                self._write(path, data)
            elif action == _DELETE:
                try:
                    path.unlink(missing_ok=True)
                except OSError as e:
                    logger.warning("Failed to remove emptied index %s: %s", path, e)
            if action != _SKIP:
                # Of a sub-index only whether its parent has children at all: the list shows that as an expand
                # toggle, and a mark per child would reload every list at each sub-agent's save.
                listed = (_as_listed(before) != _as_listed(data) if before is not None
                          else (action == _WRITE and not existed) or (action == _DELETE and existed))
        finally:
            lock.release()
        if listed:
            mark_list_changed(self.storage_path, user_id)
        return data

    async def _edit(
        self,
        user_id: str,
        parent_session_id: Optional[str],
        change: Callable[[Dict[str, Any]], str],
        missing: Optional[Dict[str, Any]] = None,
        corrupt_is_missing: bool = False,
    ) -> Optional[Dict[str, Any]]:
        return await asyncio.to_thread(
            self._edit_locked, user_id, parent_session_id, change, missing,
            corrupt_is_missing)

    async def rebuild(
        self,
        user_id: str,
        parent_session_id: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Rebuild one partition from the user's session files and answer it: the main index (sessions without a
        parent), or that of ``parent_session_id``."""
        user_dir = user_dir_of(self.storage_path, user_id)

        if not user_dir.exists():
            return {}

        index_data: Dict[str, Dict[str, Any]] = {}

        for session_file in user_dir.glob("*.json"):
            if session_file.name in (MAIN_INDEX, 'index.tmp') or session_file.name.startswith('.'):
                continue

            try:
                session_data = await self._read_session(session_file)
                pid = extract_parent_id(session_data)
                if pid != parent_session_id:
                    continue

                index_data[session_data["session_id"]] = self.row(session_data)
            except Exception as e:
                logger.warning("Failed to read session %s for index rebuild: %s", session_file, e)
                continue

        if index_data:
            rebuilt = index_data

            def merge(current: Dict[str, Any]) -> str:
                # What another process wrote during the scan is newer than what the scan read: it only fills in.
                for sid, row in rebuilt.items():
                    current.setdefault(sid, row)
                return _WRITE

            index_data = await self._edit(
                user_id, parent_session_id, merge, missing={},
                corrupt_is_missing=True) or rebuilt
            logger.info(
                "Rebuilt %s index for user %s with %d sessions",
                ("sub-index for parent " + parent_session_id) if parent_session_id else "main",
                user_id, len(index_data),
            )

        return index_data

    @staticmethod
    def row(session_data: Dict[str, Any]) -> Dict[str, Any]:
        """The row a session gets in its index partition, whoever writes it."""
        metadata = session_data.get("metadata", {})
        row = {
            "session_id": session_data["session_id"],
            "user_id": session_data["user_id"],
            "title": session_data["title"],
            "created_at": session_data["created_at"],
            "updated_at": session_data["updated_at"],
            "agent_name": session_data["agent_name"],
            "llm_profile": session_data["llm_profile"],
            "message_count": metadata.get("message_count", 0),
            "last_agent_response": metadata.get("last_agent_response", ""),
            "tags": metadata.get("tags", []),
            # the session list's folders (api/session_folders.py): the one the viewer put it in ("" for none), and
            # the group its starter named for it where its agent names none
            "folder": metadata.get("folder"),
            "category": metadata.get("category"),
            "parent_session": session_data.get("parent_session"),
            "depth": session_data.get("depth", 1),
        }
        if extract_parent_id(session_data):
            # The runs of a sub-session, by the id each opened with (ChatMessage.request_id): a session read back
            # hangs each under the call it started from. Nothing looks up a top-level session's runs, and
            # index.json would grow by one id per turn.
            row["runs"] = [m["request_id"] for m in session_data.get("messages") or []
                           if isinstance(m, dict) and m.get("request_id")]
        return row

    async def update_entry(
        self,
        user_id: str,
        session_id: str,
        metadata: Dict[str, Any],
        parent_session_id: Optional[str] = None,
    ) -> None:
        """Put a session's row into its partition: that of ``parent_session_id``, else of the parent the row names, else
        the main index."""
        if parent_session_id is None:
            parent_session_id = extract_parent_id(metadata)

        self.path(user_id, parent_session_id)   # raises for an invalid id, which below would look like a lost index

        def put(index_data: Dict[str, Any]) -> str:
            index_data[session_id] = metadata
            return _WRITE

        # A missing partition of a parent means "no children yet": every child is written into it and the last one
        # takes the file along, so a rebuild would read every session file of the user for nothing. A missing main
        # index is a lost one, and so is a corrupt one of either kind.
        try:
            written = await self._edit(
                user_id, parent_session_id, put,
                missing={} if parent_session_id is not None else None)
        except ValueError as e:
            logger.warning("Index of %s cannot be read, rebuilding it: %s", user_id, e)
            written = None
        if written is None:
            await self.rebuild(user_id, parent_session_id)
            await self._edit(user_id, parent_session_id, put, missing={})

        # A sub-session's row of before the partitions, or of before it had a parent, may still be in the main
        # index. Looked for once per session: every save of every sub-agent would wait for that one file.
        if parent_session_id is not None and (user_id, session_id) not in self._not_in_main:
            await self.remove_entry(user_id, session_id, None)
            if len(self._not_in_main) >= _NOT_IN_MAIN_KEPT:
                self._not_in_main.clear()
            self._not_in_main.add((user_id, session_id))

    async def remove_entry(
        self,
        user_id: str,
        session_id: str,
        parent_session_id: Optional[str],
    ) -> bool:
        """Remove a session's row from one partition (None: the main index); whether it was there. A caller that does
        not know the parent calls ``remove_wherever``."""
        found = False

        def drop(data: Dict[str, Any]) -> str:
            nonlocal found
            if data.pop(session_id, None) is None:
                return _SKIP
            found = True
            if not data and parent_session_id:
                return _DELETE
            return _WRITE

        try:
            await self._edit(user_id, parent_session_id, drop)
        except ValueError as e:   # unreadable: its rebuild, from the session files, leaves the entry out
            logger.warning("Index of %s cannot be read, nothing removed from it: %s", user_id, e)
        return found

    async def drop_gone(self, user_id: str, parent_session_id: Optional[str]) -> None:
        """Remove the rows of sessions that have no file any more from one partition (None: the main index), in one
        edit; an emptied one of a parent goes."""
        path = self.path(user_id, parent_session_id)
        if not is_there(path):   # else each session without children would get a lock file
            return

        def drop(data: Dict[str, Any]) -> str:
            gone = [sid for sid in data if not is_there(path.parent / f"{sid}.json")]
            for sid in gone:
                del data[sid]
            if not data and parent_session_id:
                return _DELETE
            return _WRITE if gone else _SKIP

        try:
            await self._edit(user_id, parent_session_id, drop)
        except ValueError as e:
            logger.warning("Index of %s cannot be read, nothing removed from it: %s", user_id, e)

    async def remove_wherever(self, user_id: str, session_id: str) -> bool:
        """Remove a session's entry without knowing its parent; whether there was one. For a session whose file is
        gone or cannot be read: it looks into every partition of the user."""
        user_dir = user_dir_of(self.storage_path, user_id)
        if not user_dir.is_dir():
            return False

        def partitions_naming_it() -> List[str]:
            needle = json.dumps(session_id).encode()
            named = []
            for path in user_dir.glob(f"{SUBS_PREFIX}*{SUBS_SUFFIX}"):
                try:
                    if needle not in path.read_bytes():
                        continue
                except FileNotFoundError:
                    continue
                except OSError:
                    pass   # being replaced: remove_entry looks, under its lock
                named.append(path.name[len(SUBS_PREFIX):-len(SUBS_SUFFIX)])
            return named

        found = await self.remove_entry(user_id, session_id, None)
        for parent in await asyncio.to_thread(partitions_naming_it):
            found = await self.remove_entry(user_id, session_id, parent) or found
        return found

    async def list_roots(self, user_id: str) -> List[Dict[str, Any]]:
        """Top-level sessions, newest first, flagged ``has_children``: ``SessionManager.list_root_sessions``."""
        user_dir = user_dir_of(self.storage_path, user_id)
        if not user_dir.exists():
            return []
        index_data = await self._read_main(user_id)
        if index_data is None:
            index_data = await self.rebuild(user_id)

        def shape() -> List[Dict[str, Any]]:
            # An older store may still have a sub-session's row here (update_entry drops it).
            roots = [meta for meta in index_data.values() if not extract_parent_id(meta)]
            roots.sort(key=lambda s: s.get("updated_at", ""), reverse=True)
            self._annotate_children_flag(user_id, roots)
            return roots

        # off the loop: the flag is one stat per session
        sessions = await asyncio.to_thread(shape)
        logger.debug("Listed %d root sessions for user %s", len(sessions), user_id)
        return sessions

    async def list_children(
        self, user_id: str, parent_session_id: str, annotate_children: bool = True
    ) -> List[Dict[str, Any]]:
        """Direct children of one parent, newest first: ``SessionManager.list_child_sessions``."""
        path = self.path(user_id, parent_session_id)  # validates the id
        if not path.exists():
            return []

        def read_and_shape() -> List[Dict[str, Any]]:
            index_data = _read_partition(path, "sub-index") or {}
            # A stale partition may still name a session that hangs elsewhere by now.
            children = [
                meta for meta in index_data.values()
                if extract_parent_id(meta) == parent_session_id
            ]
            children.sort(key=lambda s: s.get("updated_at", ""), reverse=True)
            if annotate_children:
                self._annotate_children_flag(user_id, children)
            return children

        # off the loop: the read, and one stat per child
        return await asyncio.to_thread(read_and_shape)

    def subtree_ids(self, user_id: str, session_id: str) -> List[str]:
        """``SessionManager.subtree_ids``. Blocks (a stat per session of the tree, a read per parent): for a worker
        thread."""
        found, seen, todo = [session_id], {session_id}, [session_id]
        while todo:
            parent = todo.pop()
            path = self.path(user_id, parent)  # validates the id
            if not is_there(path):
                continue
            for meta in (_read_partition(path, "sub-index") or {}).values():
                child_id = meta.get("session_id")
                if extract_parent_id(meta) == parent and child_id and child_id not in seen:
                    seen.add(child_id)
                    found.append(child_id)
                    todo.append(child_id)
        return found

    def has_children(self, user_id: str, session_id: str) -> bool:
        """Whether a session has sub-sessions: one stat of its partition. An empty one (``{}``) does not count."""
        try:
            st = self.path(user_id, session_id).stat()
        except (OSError, ValueError):
            return False
        return st.st_size > 4

    def _annotate_children_flag(self, user_id: str, sessions: List[Dict[str, Any]]) -> None:
        """Set ``has_children`` on each row: the list shows an expand toggle for it."""
        for s in sessions:
            sid = s.get("session_id")
            s["has_children"] = bool(sid) and self.has_children(user_id, sid)

    async def _read_main(self, user_id: str) -> Optional[Dict[str, Dict[str, Any]]]:
        """The main index; None when it is missing or unreadable and has to be rebuilt. An empty one is ``{}`` and right:
        deletes empty it."""
        path = self.path(user_id)
        if not path.exists():
            return None
        return await asyncio.to_thread(_read_partition, path, "main index")
