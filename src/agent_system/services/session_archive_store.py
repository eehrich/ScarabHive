"""The session archive on disk: a directory per user, a manifest, one zip per tree.

    <archive>/<user>/index.json          the manifest, one entry per archived tree
    <archive>/<user>/index.json.lock     lock for every change to the manifest
    <archive>/<user>/.sweep.lock         lock for a whole pass, and for a restore
    <archive>/<user>/<YYYY-MM>/<root>.zip

The format only: where each file is, how the manifest is changed, how a zip is
written, verified and read back. Nothing here touches the live store; which
trees go and when is ``services/session_archive.py``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import zipfile
import zlib
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, Iterator, List, Optional

from filelock import FileLock
from filelock import Timeout as LockTimeout

from ..utils.io import atomic_write_json, read_json_retrying
from .session_paths import is_there, user_dir_of

logger = logging.getLogger(__name__)

MANIFEST_NAME = "index.json"
ZIP_MANIFEST_MEMBER = "_manifest.json"
#: The folder in a zip of copies that are kept but not restored (_take_over).
OLDER_PREFIX = "_older/"
#: What an archive is called while it is being written; a pass that is killed leaves one behind.
TMP_SUFFIX = ".tmp"
#: How long a leftover has to lie still, in seconds, before a pass drops it.
TMP_MIN_AGE_SECONDS = 3600.0
#: The two cross-process locks, both per user: the first for whoever moves
#: sessions between the live store and the zips (a pass, a restore) while it
#: does, the second for one read-modify-write of the manifest.
SWEEP_LOCK_NAME = ".sweep.lock"
MANIFEST_LOCK_SUFFIX = ".lock"
#: How long a manifest edit waits for another process, in seconds: many times what an edit takes.
MANIFEST_LOCK_TIMEOUT = 20.0

#: What reading a damaged zip, or a member that is no JSON object, raises.
_UNREADABLE = (OSError, ValueError, AttributeError, zipfile.BadZipFile, zlib.error)


class ArchiveError(Exception):
    """An archive could not be written, read or restored."""


class ArchiveNotFound(ArchiveError):
    """No archive for that session. Apart from its parent so that the HTTP layer can tell 404 from 409."""


class ArchiveBusy(ArchiveError):
    """Somebody else holds a lock this needs: that of a pass or a restore, or the manifest's.

    Apart from its parent because it is about the user's archive, not about one tree: a pass that meets it for one
    tree would meet it for every tree after, each after the same timeout.
    """


def _read_manifest(path: Path) -> Dict[str, Any]:
    """The manifest, ``{}`` only when there is none yet.

    One that cannot be read is an ArchiveError: taken for empty, an edit would
    write it back without every other archived tree, and a listing or a
    restore would say that nothing is archived.
    """
    try:
        data = read_json_retrying(path)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise ArchiveError(f"the archive index {path} cannot be read ({exc})") from exc
    if not isinstance(data, dict):
        raise ArchiveError(f"the archive index {path} holds no JSON object")
    return data


def _write_json_atomic(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, data)


def session_of_member(member: str) -> Optional[str]:
    """The session whose record a zip member is (``<session id>.json``); None for what else a zip holds."""
    if member == ZIP_MANIFEST_MEMBER or "/" in member or not member.endswith(".json"):
        return None
    return member[:-len(".json")]


def _take_over(earlier: Path, archive: zipfile.ZipFile, files: Dict[str, Path], root: str) -> List[str]:
    """Copy into ``archive``, which has the live sessions already (from ``files``), what only ``earlier`` holds; the
    member names copied.

    A sub-session may have begun anew under its id (a tool session's is always the same): its older copy stays, in
    ``OLDER_PREFIX``. ArchiveError when ``earlier`` cannot be read, or holds another conversation under ``root``.
    """
    live = {f"{session_id}.json" for session_id in files}
    copied: List[str] = []
    try:
        with zipfile.ZipFile(earlier) as old:
            for info in old.infolist():
                session_id, name = session_of_member(info.filename), info.filename
                if name in live:
                    begun = json.loads(old.read(info)).get("created_at")
                    if begun == read_json_retrying(files[session_id]).get("created_at"):
                        continue
                    if session_id == root:
                        raise ArchiveError(f"{earlier.name} holds another conversation under the id {session_id}; "
                                           f"restore or delete one of the two first")
                    name = f"{OLDER_PREFIX}{session_id}.{re.sub('[^0-9]', '', str(begun))}"
                if name != ZIP_MANIFEST_MEMBER and name not in copied:
                    archive.writestr(name, old.read(info))
                    copied.append(name)
    except _UNREADABLE as exc:
        raise ArchiveError(f"the earlier archive {earlier.name} cannot be added to ({exc})") from exc
    return copied


class ArchiveStore:
    """The archives of every user under one archive directory."""

    def __init__(self, archive_path: Path) -> None:
        self.archive_path = archive_path
        # In front of the manifest's file lock, which makes the edit safe: tasks of this process queue here instead
        # of each blocking a worker thread.
        self._manifest_lock = asyncio.Lock()

    def user_dir(self, user_id: str) -> Path:
        return user_dir_of(self.archive_path, user_id)

    def manifest_path(self, user_id: str) -> Path:
        return self.user_dir(user_id) / MANIFEST_NAME

    def archive_file(self, user_id: str, relative: str) -> Path:
        """The zip a manifest entry names. ArchiveNotFound when that is not in the user's directory: the path is read
        from a file, and one of the things done with it is ``unlink``."""
        base = self.user_dir(user_id).resolve()
        path = (base / str(relative or "")).resolve()
        if path == base or base not in path.parents:
            raise ArchiveNotFound(f"Archive path {relative!r} is not in this archive")
        return path

    def _take_sweep_lock(self, user_id: str) -> FileLock:
        lock_path = self.user_dir(user_id) / SWEEP_LOCK_NAME
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock = FileLock(str(lock_path), timeout=0)
        try:
            lock.acquire()
        except LockTimeout as exc:
            raise ArchiveBusy(f"an archive pass or a restore for {user_id} is already running") from exc
        return lock

    @contextmanager
    def moving(self, user_id: str) -> Iterator[None]:
        """Held while sessions of this user move between the live store and the zips (``SWEEP_LOCK_NAME``).

        Raises ArchiveBusy at once when a pass or a restore has it, in this process or another. A process that dies
        lets go of it.
        """
        lock = self._take_sweep_lock(user_id)
        try:
            yield
        finally:
            lock.release()

    @asynccontextmanager
    async def moving_after(self, user_id: str, wait: float) -> AsyncIterator[None]:
        """``moving``, which gives whoever has it up to ``wait`` seconds to finish."""
        until = time.monotonic() + wait
        while True:
            try:
                lock = self._take_sweep_lock(user_id)
                break
            except ArchiveBusy:
                if time.monotonic() >= until:
                    raise
            await asyncio.sleep(0.1)
        try:
            yield
        finally:
            lock.release()

    def drop_leftovers(self, user_id: str) -> None:
        """Delete the half-written archives (``TMP_SUFFIX``) of this user that have gone cold."""
        cold = time.time() - TMP_MIN_AGE_SECONDS
        for stale in self.user_dir(user_id).glob(f"*/*{TMP_SUFFIX}"):
            try:
                if stale.stat().st_mtime > cold:
                    continue
                stale.unlink()
                logger.info("session archive: dropped a leftover %s", stale.name)
            except OSError as exc:
                logger.debug("session archive: leftover %s (%s)", stale.name, exc)

    async def manifest(self, user_id: str) -> Dict[str, Any]:
        """The user's manifest as it is on disk, ``{}`` when there is none; ArchiveError when it cannot be read. No lock
        needed: the file is only ever replaced whole."""
        return await asyncio.to_thread(_read_manifest, self.manifest_path(user_id))

    async def entry_of(self, user_id: str, root: str) -> Optional[Dict[str, Any]]:
        """What the manifest already holds for this tree, if anything."""
        manifest = await self.manifest(user_id)
        entry = manifest.get(root)
        return entry if isinstance(entry, dict) else None

    def _edit_manifest_locked(self, user_id: str, change: Callable[[Dict[str, Any]], Any]) -> Any:
        """Read the manifest, let ``change`` work on it, write it back: the one place it is modified.

        Under a file lock, because two processes share it (the API's timer, the CLI): an entry the other one overwrote
        would leave an archive nothing points at. Blocks: runs in a worker thread. When ``change`` raises, nothing is
        written.
        """
        path = self.manifest_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        lock = FileLock(str(path) + MANIFEST_LOCK_SUFFIX, timeout=MANIFEST_LOCK_TIMEOUT)
        try:
            lock.acquire()
        except LockTimeout as exc:
            raise ArchiveBusy(
                f"the archive index of {user_id} is held by another process "
                f"(waited {MANIFEST_LOCK_TIMEOUT:.0f}s)") from exc
        try:
            manifest = _read_manifest(path)
            result = change(manifest)
            _write_json_atomic(path, manifest)
            return result
        finally:
            lock.release()

    async def edit_manifest(self, user_id: str, change: Callable[[Dict[str, Any]], Any]) -> Any:
        """``_edit_manifest_locked`` in a worker thread; what ``change`` returned."""
        async with self._manifest_lock:
            return await asyncio.to_thread(self._edit_manifest_locked, user_id, change)

    async def remember(self, user_id: str, root: str, entry: Dict[str, Any]) -> None:
        """Put one tree into the user's manifest."""
        def change(manifest: Dict[str, Any]) -> None:
            manifest[root] = entry

        await self.edit_manifest(user_id, change)

    @staticmethod
    def write_zip(
        target: Path, sessions: List[str], files: Dict[str, Path], entry: Dict[str, Any],
    ) -> tuple[int, int]:
        """Write the tree (``sessions``, read from ``files``) to ``target`` atomically, read back before it counts.
        Returns the finished archive's size and how many sessions it holds.

        An archive that is there already may hold the only copy of a session: what is not live any more is taken over
        from it, and a live session is written from its file, the newer copy. The file decides whether there is an
        earlier archive, not the manifest, which may have been lost.

        Raises, with ``target`` as it was: ArchiveError when the earlier archive cannot be read, or holds another
        conversation under the root's id (``sessions[0]``); FileNotFoundError when a session's file is gone.
        """
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + TMP_SUFFIX)
        expected: List[str] = []
        try:
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for session_id in sessions:
                    archive.write(files[session_id], arcname=f"{session_id}.json")
                    expected.append(f"{session_id}.json")
                if is_there(target):
                    expected += _take_over(target, archive, files, sessions[0])
                # So that the manifest can be rebuilt from the zips. Without what the finished zip itself says.
                described = {key: value for key, value in entry.items()
                             if key not in ("bytes", "session_count")}
                order = [session_id for session_id in map(session_of_member, expected) if session_id is not None]
                archive.writestr(
                    ZIP_MANIFEST_MEMBER,
                    json.dumps({**described, "sessions": order}, ensure_ascii=False, indent=2))
            # Read back from disk: everything after this deletes the only other copy.
            with zipfile.ZipFile(tmp) as archive:
                missing = {*expected, ZIP_MANIFEST_MEMBER} - set(archive.namelist())
                damaged = archive.testzip()
            if missing:
                raise ArchiveError(f"archive {target.name} is missing {len(missing)} sessions")
            if damaged:
                raise ArchiveError(f"archive {target.name} came back damaged at {damaged}")
            size = tmp.stat().st_size
            os.replace(tmp, target)
            return size, len(order)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    @staticmethod
    def read_zip_sessions(zip_path: Path) -> List[Dict[str, Any]]:
        """The session documents of an archive, root first."""
        if not is_there(zip_path):
            raise ArchiveNotFound(f"Archive {zip_path} is gone")
        sessions: List[Dict[str, Any]] = []
        order: List[str] = []
        try:
            with zipfile.ZipFile(zip_path) as archive:
                names = set(archive.namelist())
                if ZIP_MANIFEST_MEMBER in names:
                    inner = json.loads(archive.read(ZIP_MANIFEST_MEMBER).decode("utf-8"))
                    order = [str(sid) for sid in inner.get("sessions", [])]
                ordered = [f"{sid}.json" for sid in order if f"{sid}.json" in names]
                ordered += sorted(name for name in names - set(ordered) if session_of_member(name) is not None)
                for member in ordered:
                    data = json.loads(archive.read(member).decode("utf-8"))
                    if isinstance(data, dict) and data.get("session_id"):
                        sessions.append(data)
        except _UNREADABLE as exc:
            raise ArchiveError(f"Archive {zip_path.name} is unreadable: {exc}") from exc
        return sessions
