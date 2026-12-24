"""Old conversations move out of the live session store into zip archives, one per conversation.

What moves is a whole tree: a root session together with every sub-agent session below it, and only when each
of them is older than the retention and none is running. An archive that is there already is extended
(``ArchiveStore.write_zip``); a restore takes its zip away. Always in this order: write the archive, verify it,
register it, and only then delete the live files. A crash in between costs a duplicate, never a conversation.

This module is the policy (which trees go, when, what must hold before a live file is deleted) and the walk over
the live store that finds the trees. The format on disk is ``services/session_archive_store.py``;
docs/session_archive.md explains the whole.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import zipfile
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, NamedTuple, Optional, Set

from . import session_files
from .session_archive_store import SWEEP_LOCK_NAME  # noqa: F401 - for importers of this module
from .session_archive_store import (
    ArchiveBusy, ArchiveError, ArchiveNotFound, ArchiveStore, session_of_member,
)
from .session_index import MAIN_INDEX, SUBS_PREFIX, SUBS_SUFFIX, SessionIndex, _read_partition, extract_parent_id
from .session_paths import is_there, sanitize_user_id, session_files_anywhere, user_dir_of
from ..file_rewind import forget_session_files
from ..utils.io import read_json_retrying
from ..utils.timeutil import parse_iso_utc

logger = logging.getLogger(__name__)

#: How often a delete that waits for a pass to end looks whether it has, in seconds.
_BUSY_WAIT = 0.2


@dataclass
class ArchiveReport:
    """What one sweep did for one user."""

    user_id: str
    dry_run: bool = False
    trees: int = 0
    sessions: int = 0
    bytes_live: int = 0
    bytes_archived: int = 0
    skipped_young: int = 0
    skipped_busy: int = 0
    capped: bool = False         # max_trees_per_sweep stopped this pass early
    remaining: int = 0           # old enough, still there: what the next pass finds
    roots: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "user_id": self.user_id,
            "dry_run": self.dry_run,
            "trees": self.trees,
            "sessions": self.sessions,
            "bytes_live": self.bytes_live,
            "bytes_archived": self.bytes_archived,
            "skipped_young": self.skipped_young,
            "skipped_busy": self.skipped_busy,
            "capped": self.capped,
            "remaining": self.remaining,
            "roots": self.roots,
            "errors": self.errors,
        }


class _File(NamedTuple):
    """A session file as the scan found it."""

    path: Path
    size: int
    mtime: float


@dataclass
class _Tree:
    """A root session and its descendants, as they lie on disk right now."""

    root: str
    sessions: List[str]          # shallow first, root included
    files: Dict[str, Path]
    newest: float                # epoch seconds of the most recently touched session
    size: int                    # bytes of the live files
    root_meta: Dict[str, Any]    # index metadata of the root, for the manifest
    mtimes: Dict[str, float]     # each file's mtime when the tree was read
    parents: Dict[str, str]      # each session's parent, for those that have one


class _TreeInUse(Exception):
    """A tree, or a session of it, was taken up again after it was found idle."""


def _scan(user_dir: Path) -> tuple[Dict[str, _File], List[Path]]:
    """The session files of one user by id, and the index files: the partitions first, the main index last."""
    files: Dict[str, _File] = {}
    indexes: List[Path] = []
    for entry in os.scandir(user_dir):
        name = entry.name
        if name == MAIN_INDEX or (name.startswith(SUBS_PREFIX) and name.endswith(SUBS_SUFFIX)):
            indexes.append(Path(entry.path))
        elif name.endswith(".json") and not name.startswith(".") and entry.is_file():  # hidden: .backup_* and the like
            try:
                stat = entry.stat()
                size, mtime = stat.st_size, stat.st_mtime
            except OSError:
                # As good as touched now: with an age nobody knows it must not look old, or it would be archived.
                size, mtime = 0, time.time()
            files[name[:-len(".json")]] = _File(Path(entry.path), size, mtime)
    indexes.sort(key=lambda path: path.name == MAIN_INDEX)
    return files, indexes


def _read_rows(files: Dict[str, _File], indexes: List[Path]) -> tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """The index row and the parent of each session, from the session's own file where no index knows it.

    A row of the main index can name a parent too, and a partition that cannot be read leaves its children without a
    row: taken for conversations of their own, either would be archived beside its parent instead of with it. A file
    that cannot be read now gets the present as its mtime in ``files``.
    """
    rows: Dict[str, Dict[str, Any]] = {}
    parents: Dict[str, str] = {}

    def take(session_id: str, row: Dict[str, Any], parent: Optional[str]) -> None:
        rows.setdefault(session_id, row)
        if parent and parent != session_id:   # its own parent: it would be in no tree at all
            parents.setdefault(session_id, parent)

    for path in indexes:
        partition = None if path.name == MAIN_INDEX else path.name[len(SUBS_PREFIX):-len(SUBS_SUFFIX)]
        for session_id, row in (_read_partition(path, "session index") or {}).items():
            if session_id in files and isinstance(row, dict):
                take(session_id, row, partition or extract_parent_id(row))

    for session_id in files.keys() - rows.keys():
        file = files[session_id]
        try:
            row = SessionIndex.row(read_json_retrying(file.path))
            del row["updated_at"]   # its age is the file's
        except OSError:
            files[session_id] = file._replace(mtime=time.time())
        except (ValueError, KeyError, TypeError, AttributeError):
            logger.debug("session archive: %s is no session record, a tree of its own", file.path)
        else:
            take(session_id, row, extract_parent_id(row))
    return rows, parents


def _trees(files: Dict[str, _File], rows: Dict[str, Dict[str, Any]], parents: Dict[str, str]) -> List[_Tree]:
    """Every session in exactly one tree; one whose parent file is gone is the root of its own."""
    children: Dict[str, List[str]] = {}
    for session_id, parent in parents.items():
        children.setdefault(parent, []).append(session_id)

    def touched(session_id: str) -> float:
        recorded = _parse_iso(rows.get(session_id, {}).get("updated_at"))
        return files[session_id].mtime if recorded is None else recorded

    trees: List[_Tree] = []
    claimed: Set[str] = set()
    roots = sorted(session_id for session_id in files if parents.get(session_id) not in files)
    for root in [*roots, *sorted(files)]:   # then what no root reaches: sessions that name each other as parent
        if root in claimed:
            continue
        ordered: List[str] = []
        queue = deque([root])
        while queue:
            current = queue.popleft()
            if current in claimed:
                continue
            claimed.add(current)
            ordered.append(current)
            queue.extend(children.get(current, []))
        trees.append(_Tree(
            root=root,
            sessions=ordered,
            files={session_id: files[session_id].path for session_id in ordered},
            newest=max(touched(session_id) for session_id in ordered),
            size=sum(files[session_id].size for session_id in ordered),
            root_meta=rows.get(root, {}),
            mtimes={session_id: files[session_id].mtime for session_id in ordered},
            parents={session_id: parents[session_id] for session_id in ordered if session_id in parents},
        ))
    return trees


def _parse_iso(value: Any) -> Optional[float]:
    """Epoch seconds of an ISO timestamp, or None if it is not one."""
    parsed = parse_iso_utc(value) if isinstance(value, str) else None
    return parsed.timestamp() if parsed is not None else None


class SessionArchive:
    """Archives whole session trees and puts them back.

    The heavy work (walking a user directory, zipping, unzipping) runs in a worker thread. Every change to the live
    store goes through ``SessionManager``, so that its index, cache and tombstones stay right; the archive's files
    and their locks are ``ArchiveStore``'s.
    """

    def __init__(
        self,
        session_manager: Any,
        *,
        archive_path: Optional[str | Path] = None,
        retention_days: int = 30,
        sweep_interval_hours: float = 24.0,
        first_sweep_delay_seconds: float = 300.0,
        max_trees_per_sweep: int = 0,
        presence: Any = None,
        busy_sessions: Optional[Callable[[], Awaitable[Set[str]]]] = None,
        backup_retention_days: int = 0,
        archive: bool = True,
    ) -> None:
        self._session_manager = session_manager
        # The copies a session delete keeps (.backup_<id>_<unix time>.json) go after this many days; 0 keeps them.
        self.backup_retention_days = backup_retention_days
        # Whether sweep_loop archives; without it, it only prunes backups.
        self.archive_enabled = archive
        self.storage_path = Path(session_manager.storage_path)
        self.archive_path = (
            Path(archive_path) if archive_path
            else self.storage_path.parent / "session_archive"
        )
        self.retention_days = retention_days
        self.sweep_interval_hours = sweep_interval_hours
        self.first_sweep_delay_seconds = first_sweep_delay_seconds
        self.max_trees_per_sweep = max_trees_per_sweep
        self._presence = presence
        self._busy_sessions = busy_sessions
        self._store = ArchiveStore(self.archive_path)
        # One restore at a time in this process: the second waits, instead of ArchiveBusy from the store's lock.
        self._restore_lock = asyncio.Lock()
        # Deletes that wait for a pass to end (forget_copy): the loop alone would not keep them.
        self._waiting: Set["asyncio.Task[None]"] = set()
        logger.info(
            "SessionArchive initialized: archive_path=%s retention_days=%d",
            self.archive_path, self.retention_days,
        )

    def _user_dir(self, user_id: str) -> Path:
        return user_dir_of(self.storage_path, user_id)

    @property
    def has_busy_guard(self) -> bool:
        """Whether anything here can tell a running session from an idle one.

        False without a job manager (a command-line process has none) and without session presence: then only the age
        limit protects a session somebody is using, and a caller should say so.
        """
        return self._busy_sessions is not None or self._presence is not None

    def known_users(self) -> List[str]:
        """Every user directory in the live store."""
        try:
            return sorted(
                entry.name for entry in os.scandir(self.storage_path)
                if entry.is_dir() and not entry.name.startswith(".")
            )
        except OSError as exc:
            logger.warning("session archive: cannot list %s (%s)", self.storage_path, exc)
            return []

    def _collect_trees(self, user_dir: Path) -> List[_Tree]:
        """Every session tree of one user. Opens no session file that an index knows: a store has tens of thousands."""
        try:
            files, indexes = _scan(user_dir)
        except OSError as exc:
            logger.warning("session archive: cannot scan %s (%s)", user_dir, exc)
            return []
        return _trees(files, *_read_rows(files, indexes))

    async def sweep(self, *, dry_run: bool = False) -> Dict[str, ArchiveReport]:
        """Archive what is due, for every user. One report per user."""
        reports: Dict[str, ArchiveReport] = {}
        for user_id in self.known_users():
            try:
                reports[user_id] = await self.archive_user(user_id, dry_run=dry_run)
            except Exception as exc:  # one user must not hide the rest
                logger.warning("session archive: user %s failed (%s)", user_id, exc)
                report = ArchiveReport(user_id=user_id, dry_run=dry_run)
                report.errors.append(str(exc))
                reports[user_id] = report
        return reports

    async def archive_user(
        self,
        user_id: str,
        *,
        dry_run: bool = False,
        retention_days: Optional[int] = None,
    ) -> ArchiveReport:
        """Archive every tree of one user whose sessions are all old enough."""
        days = self.retention_days if retention_days is None else retention_days
        report = ArchiveReport(user_id=user_id, dry_run=dry_run)
        if days < 1:
            report.errors.append(f"retention_days={days} would archive live sessions")
            return report

        user_dir = self._user_dir(user_id)
        if not user_dir.is_dir():
            return report
        if dry_run:
            # Without the lock: it writes nothing, and would keep a real pass from running for minutes.
            return await self._archive_user(report, user_dir, days, dry_run=True)

        # Refused while another pass runs (the API's timer and the CLI are two processes), not queued: its answer
        # would come minutes later and be about the other's work.
        with self._store.moving(user_id):
            return await self._archive_user(report, user_dir, days, dry_run=dry_run)

    async def _archive_user(
        self,
        report: ArchiveReport,
        user_dir: Path,
        days: int,
        *,
        dry_run: bool,
    ) -> ArchiveReport:
        user_id = report.user_id
        # What a pass that was killed left behind: a tree that is never archived again would keep its .tmp.
        if not dry_run:
            self._store.drop_leftovers(user_id)

        cutoff = time.time() - days * 86400
        trees = await asyncio.to_thread(self._collect_trees, user_dir)
        # The young ones are counted over all trees, before a cap ends the pass early; skipped_busy only over the
        # trees the pass came to, since asking costs something.
        eligible = [tree for tree in trees if tree.newest <= cutoff]
        report.skipped_young = len(trees) - len(eligible)

        for tree in eligible:
            # The cap bounds what one pass writes, so a dry run has none: its report would read as "that is all".
            # Ahead of the busy check: when all the trees left are in use, the pass must still say it was capped.
            if (not dry_run and self.max_trees_per_sweep
                    and report.trees >= self.max_trees_per_sweep):
                report.capped = True
                break
            # Per tree, right before it is taken: a pass runs for minutes, and a conversation may be resumed.
            if await self._in_use(user_id, tree.sessions):
                report.skipped_busy += 1
                continue
            try:
                archived_bytes, failures = await self._archive_tree(
                    user_id, tree, dry_run=dry_run)
            except _TreeInUse as exc:
                logger.info("session archive: %s left alone (%s)", tree.root, exc)
                report.skipped_busy += 1
                continue
            except ArchiveBusy as exc:
                # Another process holds the manifest: every further tree would wait out the same timeout. Nothing
                # of this one was deleted, as it could not be registered.
                logger.warning("session archive: pass for %s stopped (%s)", user_id, exc)
                report.errors.append(f"{tree.root}: {exc}")
                break
            except Exception as exc:  # one bad tree must not stop the pass
                logger.exception("session archive: tree %s failed", tree.root)
                report.errors.append(f"{tree.root}: {exc}")
                continue
            report.errors.extend(failures)
            report.trees += 1
            report.sessions += len(tree.sessions)
            report.bytes_live += tree.size
            report.bytes_archived += archived_bytes
            report.roots.append(tree.root)

        report.remaining = len(eligible) - report.trees

        if report.trees or report.errors:
            logger.info(
                "session archive%s: user=%s trees=%d sessions=%d %.1f MB -> %.1f MB "
                "(skipped: %d too young, %d busy, %d errors)",
                " (dry run)" if dry_run else "", user_id, report.trees, report.sessions,
                report.bytes_live / 1e6, report.bytes_archived / 1e6,
                report.skipped_young, report.skipped_busy, len(report.errors),
            )
        if report.capped:
            logger.info(
                "session archive: user=%s stopped at max_trees_per_sweep=%d, "
                "%d conversation(s) wait for the next pass",
                user_id, self.max_trees_per_sweep, report.remaining,
            )
        return report

    async def _running(self) -> Set[str]:
        """Sessions this process is running right now."""
        if self._busy_sessions is None:
            return set()
        try:
            return set(await self._busy_sessions())
        except Exception as exc:
            # not knowing means not archiving
            logger.warning("session archive: busy check failed (%s)", exc)
            raise ArchiveError(f"cannot determine running sessions: {exc}") from exc

    async def _in_use(self, user_id: str, session_ids: List[str]) -> List[str]:
        """Which of these sessions somebody is working in right now, in this process or another."""
        held = await asyncio.to_thread(self._held_in, user_id, session_ids)
        return sorted((held | await self._running()).intersection(session_ids))

    def _held_in(self, user_id: str, session_ids: List[str]) -> Set[str]:
        """Which of these sessions a lock file speaks for: the guard that crosses processes.

        Not ``SessionPresence.list_for_user``, which leaves sub-agent sessions out. Session presence is optional, so
        without it, or when it cannot answer for a session, nothing is held; ``_running`` has no such "off" and raises.
        """
        presence = self._presence
        if presence is None:
            return set()
        user_dir = self._user_dir(user_id)
        held: Set[str] = set()
        for session_id in session_ids:
            if not is_there(user_dir / f"{session_id}.lock"):
                continue
            try:
                state = presence.get(session_id, user_id)
            except Exception as exc:
                logger.warning("session archive: presence check failed (%s)", exc)
                continue
            # "idle" is a lock file nobody holds any more.
            if state and state.get("status") != "idle":
                held.add(session_id)
        return held

    async def _archive_tree(
        self, user_id: str, tree: _Tree, *, dry_run: bool,
    ) -> tuple[int, List[str]]:
        """Zip one tree, verify it, register it, then take its files out.

        Returns the archive's size and the sessions that could not be deleted.
        """
        if dry_run:
            return 0, []
        archived_bytes = await self._zip_and_register(user_id, tree)
        return archived_bytes, await self._delete_live(user_id, tree)

    async def _zip_and_register(self, user_id: str, tree: _Tree) -> int:
        """Write the tree's archive and put it into the manifest; the archive's size."""
        # The month is the root's, which is deleted last: by the newest session, a pass after one that could not
        # delete everything would work out another month and write a second zip.
        known = await self._store.entry_of(user_id, tree.root) or {}
        relative = known.get("archive") or f"{self._root_month(tree)}/{tree.root}.zip"
        target = self._store.user_dir(user_id) / relative
        entry = self._manifest_entry(user_id, tree, relative)

        existed = is_there(target)
        try:
            archived_bytes, session_count = await asyncio.to_thread(
                self._store.write_zip, target, tree.sessions, tree.files, entry)
        except FileNotFoundError as exc:   # deleted since the scan
            raise _TreeInUse(f"a session of it is gone: {exc}") from exc
        # Asked again: writing the zip of a big tree takes minutes. A zip this pass created goes again, one that was
        # there before stays.
        try:
            changed = await self._changed_since_read(user_id, tree)
        except BaseException:
            if not existed:
                target.unlink(missing_ok=True)
            raise
        if changed:
            if not existed:
                target.unlink(missing_ok=True)
            raise _TreeInUse(changed)
        entry["bytes"] = archived_bytes
        entry["session_count"] = session_count

        # Before the first delete: from then on the archive is the only copy, and one that is not in the manifest is
        # listed nowhere and cannot be restored.
        await self._store.remember(user_id, tree.root, entry)
        return archived_bytes

    async def _delete_live(self, user_id: str, tree: _Tree) -> List[str]:
        """Take an archived tree out of the live store; why, for each session that could not go.

        Such a session keeps the ones above it: with its parent gone it would
        be a conversation of its own.
        """
        failures: List[str] = []
        kept: Set[str] = set()
        try:
            for session_id in reversed(tree.sessions):   # deepest first
                if session_id in kept:
                    continue
                try:
                    # Asked again for each: a big tree takes seconds, and its conversation may be taken up meanwhile.
                    in_use = await self._in_use(user_id, [tree.root, session_id])
                    if in_use:
                        raise _TreeInUse(f"in use now: {in_use}")
                    await self._session_manager.delete_session(
                        user_id, session_id, create_backup=False, archived_mtime=tree.mtimes[session_id],
                        with_parent=session_id != tree.root)
                except Exception as exc:  # the archive has it already
                    failures.append(f"{session_id}: {exc}")
                    above: Optional[str] = session_id
                    while above in tree.files and above not in kept:
                        kept.add(above)
                        above = tree.parents.get(above)
        finally:
            # Rows go with the parent of their sessions (with_parent): here are the parents that stay.
            for session_id in set(tree.parents.values()).intersection(tree.sessions):
                try:
                    if self._session_manager.belongs_to(user_id, session_id):
                        await self._session_manager.drop_rows_of_gone(user_id, session_id)
                except Exception as exc:   # they only name sessions that are gone
                    logger.warning("session archive: rows below %s not cleaned up (%s)", session_id, exc)
        if failures:
            logger.warning(
                "session archive: %s is archived, but %d of its sessions stay live -- a later pass "
                "extends the same archive: %s", tree.root, len(kept), failures[:3])
        return failures

    async def _changed_since_read(self, user_id: str, tree: _Tree) -> Optional[str]:
        """Why the tree is no longer the one that was read (in use now, or a file written or deleted since), or None."""
        busy = await self._in_use(user_id, tree.sessions)
        if busy:
            return f"in use now: {busy[:3]}"

        def written() -> List[str]:
            changed = []
            for session_id, seen in tree.mtimes.items():
                try:
                    if tree.files[session_id].stat().st_mtime != seen:
                        changed.append(session_id)
                except OSError:   # deleted by its person, who would find it in the archive again
                    changed.append(session_id)
            return changed

        rewritten = await asyncio.to_thread(written)
        if rewritten:
            return f"written or deleted since it was read: {rewritten[:3]}"
        return None

    @staticmethod
    def _root_month(tree: _Tree) -> str:
        """The month a tree is filed under: the root's own timestamp."""
        stamp = _parse_iso(tree.root_meta.get("updated_at"))
        if stamp is None:
            stamp = tree.mtimes[tree.root]
        return datetime.fromtimestamp(stamp, timezone.utc).strftime("%Y-%m")

    def _manifest_entry(self, user_id: str, tree: _Tree, relative: str) -> Dict[str, Any]:
        meta = tree.root_meta
        return {
            "session_id": tree.root,
            "user_id": user_id,
            "title": meta.get("title") or tree.root,
            "agent_name": meta.get("agent_name", ""),
            "llm_profile": meta.get("llm_profile", ""),
            "created_at": meta.get("created_at", ""),
            "updated_at": meta.get(
                "updated_at",
                datetime.fromtimestamp(tree.newest, timezone.utc).isoformat(),
            ),
            "message_count": meta.get("message_count", 0),
            "session_count": len(tree.sessions),
            "archived_at": datetime.now(timezone.utc).isoformat(),
            "archive": relative,
            "bytes_live": tree.size,
            "bytes": 0,
        }

    async def list_archived(self, user_id: str) -> List[Dict[str, Any]]:
        """Every archived tree of a user, newest archive first."""
        manifest = await self._store.manifest(user_id)
        entries = [entry for entry in manifest.values() if isinstance(entry, dict)]
        entries.sort(key=lambda item: item.get("archived_at", ""), reverse=True)
        return entries

    async def restore(self, user_id: str, root_session_id: str) -> Dict[str, Any]:
        """Put an archived tree back into the live store, timestamps and all.

        Refuses when a session of the tree is live again as something else. One that is live as the very copy the
        archive holds comes from a restore that stopped half way: only its index row is written again.

        ArchiveBusy while a pass over this user's sessions runs: it would delete what this puts back.
        """
        async with self._restore_lock:
            with self._store.moving(user_id):
                return await self._restore(user_id, root_session_id)

    async def _restore(self, user_id: str, root_session_id: str) -> Dict[str, Any]:
        manifest = await self._store.manifest(user_id)
        entry = manifest.get(root_session_id)
        if not isinstance(entry, dict):
            raise ArchiveNotFound(
                f"No archived session {root_session_id} for user {user_id}")

        zip_path = self._store.archive_file(user_id, entry.get("archive", ""))
        try:
            sessions = await asyncio.to_thread(self._store.read_zip_sessions, zip_path)
        except ArchiveNotFound:
            if not self._session_manager.belongs_to(user_id, root_session_id):
                raise
            sessions = []   # all back: a restore was stopped between the zip and its entry
        else:
            if not sessions:
                raise ArchiveError(f"Archive {zip_path.name} holds no sessions")
        done = await self._already_back(user_id, sessions)

        for data in sessions:
            if data["session_id"] in done:
                await self._session_manager.restore_index_row(user_id, data["session_id"])
                continue
            try:
                await self._session_manager.reinstate_session(data)
            except ValueError as exc:
                raise ArchiveError(
                    f"Could not restore {data['session_id']}: {exc}") from exc

        try:
            await asyncio.to_thread(zip_path.unlink, missing_ok=True)
            await self._store.edit_manifest(
                user_id, lambda manifest: manifest.pop(root_session_id, None))
        except (OSError, ArchiveError) as exc:
            # Everything is back. The zip goes with the next restore of it, or a later pass extends it.
            logger.warning("session archive: %s is restored, but still listed as archived (%s)", root_session_id, exc)

        logger.info(
            "session archive: restored %s for user %s (%d sessions, %d were already back)",
            root_session_id, user_id, len(sessions), len(done),
        )
        return {
            "session_id": root_session_id,
            "restored": len(sessions) or entry.get("session_count", 0),
            "title": entry.get("title", ""),
        }

    async def _already_back(self, user_id: str, sessions: List[Dict[str, Any]]) -> Set[str]:
        """Which of an archive's sessions an earlier, stopped restore has put back.

        Raises ArchiveError when the archive cannot be restored whole: a session is somebody else's, is live again as
        something else, or its id is.
        """
        strangers = [
            data["session_id"] for data in sessions
            if data.get("user_id") != sanitize_user_id(user_id)
        ]
        if strangers:
            # reinstate_session would write each to the user its record names.
            raise ArchiveError(
                f"{len(strangers)} session(s) in this archive belong to someone "
                f"else ({', '.join(strangers[:3])}) -- not restoring it"
            )

        done: Set[str] = set()
        conflicts, taken = [], []
        for data in sessions:
            if not self._session_manager.belongs_to(user_id, data["session_id"]):
                # Another user's now: reinstate_session would refuse it with the tree half back. By the disk: one that
                # another process archived may still be in the cache.
                if any(session_files_anywhere(self.storage_path, data["session_id"])):
                    taken.append(data["session_id"])
                continue
            if await self._is_the_same_session(user_id, data):
                done.add(data["session_id"])
            else:
                conflicts.append(data["session_id"])
        if conflicts:
            raise ArchiveError(
                f"{len(conflicts)} session(s) of this tree are live again "
                f"({', '.join(conflicts[:3])}) -- refusing to overwrite them"
            )
        if taken:
            raise ArchiveError(
                f"{len(taken)} session id(s) of this tree are another user's now "
                f"({', '.join(taken[:3])}) -- not restoring it"
            )
        return done

    async def _is_the_same_session(self, user_id: str, data: Dict[str, Any]) -> bool:
        """Whether the live session under this id is the archived one. By ``updated_at``, which ``reinstate_session``
        keeps: only a restore gives a live copy the archive's time."""
        try:
            live = await self._session_manager.load_session(
                user_id, data["session_id"], bypass_cache=True)
        except Exception as exc:  # unreadable is not "the same"
            logger.debug("session archive: cannot read live %s (%s)",
                         data["session_id"], exc)
            return False
        return bool(live.get("updated_at")) and live["updated_at"] == data.get("updated_at")

    async def forget(self, user_id: str, root_session_id: str) -> Dict[str, Any]:
        """Delete an archived tree for good. There is no copy after this.

        The entry goes last: an archive that cannot be deleted stays listed (ArchiveError). ArchiveBusy while a pass
        over this user's sessions runs: it may be extending this very archive.
        """
        with self._store.moving(user_id):
            entry = await self._store.entry_of(user_id, root_session_id)
            if entry is None:
                raise ArchiveNotFound(f"No archived session {root_session_id} for user {user_id}")
            await self._forget(user_id, root_session_id, entry)
        return {"session_id": root_session_id, "sessions": entry.get("session_count", 0)}

    async def _forget(self, user_id: str, root_session_id: str, entry: Dict[str, Any]) -> None:
        """``forget``, under the lock of a pass."""
        try:
            zip_path: Optional[Path] = self._store.archive_file(user_id, entry.get("archive", ""))
        except ArchiveNotFound as exc:
            logger.warning("session archive: %s names no file of this archive (%s)", root_session_id, exc)
            zip_path = None
        # What stayed for a restore until now: the files the agents handed over and the record of file changes. Before
        # the zip, which alone names the sessions below the root: cut off after it, nobody could find theirs. The root
        # is known even when the archive cannot be read; a session still live keeps both.
        members = await asyncio.to_thread(self._members, zip_path) if zip_path is not None else []
        files_root = session_files.root_beside(self._session_manager.storage_path)
        for session_id in dict.fromkeys([root_session_id, *members]):
            if not self._session_manager.belongs_to(user_id, session_id):
                await asyncio.to_thread(session_files.remove, files_root, user_id, session_id)
                await forget_session_files(user_id, session_id)
        if zip_path is not None:
            try:
                await asyncio.to_thread(zip_path.unlink, missing_ok=True)
            except OSError as exc:
                raise ArchiveError(f"{zip_path.name} cannot be deleted: {exc.strerror or exc}") from exc
        await self._store.edit_manifest(user_id, lambda manifest: manifest.pop(root_session_id, None))
        logger.info("session archive: forgot %s for user %s", root_session_id, user_id)

    async def forget_copy(self, user_id: str, session_id: str, begun: str) -> None:
        """For a delete of the live conversation, one created at ``begun``: the copy the archive holds of it goes too,
        from a pass that could not take it out of the live store, or a restore that was stopped. Another conversation
        under the id stays. While a pass runs, which may be about to list a copy, a task does it afterwards. The live
        one is gone: only logged."""
        if not self._store.user_dir(user_id).is_dir():
            return   # nothing was ever archived, and no pass runs
        try:
            await self._forget_copy(user_id, session_id, begun)
        except ArchiveBusy:
            task = asyncio.create_task(self._forget_copy_later(user_id, session_id, begun))
            self._waiting.add(task)
            task.add_done_callback(self._waiting.discard)
        except (ArchiveError, OSError) as exc:
            self._copy_stays(session_id, exc)

    async def _forget_copy(self, user_id: str, session_id: str, begun: str) -> None:
        with self._store.moving(user_id):
            entry = await self._store.entry_of(user_id, session_id)
            if entry is not None and entry.get("created_at") == begun:
                await self._forget(user_id, session_id, entry)

    async def _forget_copy_later(self, user_id: str, session_id: str, begun: str) -> None:
        try:
            while self._store.user_dir(user_id).is_dir():   # gone with its user, it must not be made anew by a lock
                try:
                    await self._forget_copy(user_id, session_id, begun)
                    return
                except ArchiveBusy:
                    await asyncio.sleep(_BUSY_WAIT)
        except asyncio.CancelledError:
            self._copy_stays(session_id, "the server stops")
            raise
        except Exception as exc:
            self._copy_stays(session_id, exc)

    @staticmethod
    def _copy_stays(session_id: str, why: object) -> None:
        logger.warning("Session %s is deleted, but a copy in the archive may not be (%s)", session_id, why)

    async def stop(self) -> None:
        """For the app's shutdown: nobody waits for a pass any more (``forget_copy``)."""
        waiting = list(self._waiting)
        for task in waiting:
            task.cancel()
        await asyncio.gather(*waiting, return_exceptions=True)

    @staticmethod
    def _members(zip_path: Path) -> List[str]:
        """The sessions a zip holds, by the names of its members; none where it cannot be read."""
        if not zip_path.is_file():
            return []
        try:
            with zipfile.ZipFile(zip_path) as archive:
                return [sid for name in archive.namelist() if (sid := session_of_member(name)) is not None]
        except (OSError, zipfile.BadZipFile) as exc:
            logger.warning("session archive: %s unreadable, the files its sessions handed over stay (%s)", zip_path, exc)
            return []

    def prune_backups(self, *, now: Optional[float] = None) -> int:
        """Remove the copies session deletes kept that are older than ``backup_retention_days``; how many. Their age is
        the time in the name: the file has the session's own mtime."""
        days = self.backup_retention_days
        if days <= 0:
            return 0
        cutoff = (time.time() if now is None else now) - days * 86400
        removed = 0
        for user_id in self.known_users():
            try:
                entries = list(os.scandir(self._user_dir(user_id)))
            except OSError:
                continue
            for entry in entries:
                name = entry.name
                if not (name.startswith(".backup_") and name.endswith(".json")) or not entry.is_file():
                    continue
                stamp = name[: -len(".json")].rpartition("_")[2]
                try:
                    made = float(stamp) if stamp.isdigit() else entry.stat().st_mtime
                    if made < cutoff:
                        os.unlink(entry.path)
                        removed += 1
                except OSError as exc:
                    logger.warning("session archive: backup %s not removed (%s)", entry.path, exc)
        if removed:
            logger.info("session archive: removed %d session backups older than %d days", removed, days)
        return removed

    async def sweep_loop(self) -> None:
        """Sweep every ``sweep_interval_hours``, starting after a settling delay."""
        try:
            await asyncio.sleep(self.first_sweep_delay_seconds)
            while True:
                try:
                    if self.archive_enabled:
                        await self.sweep()
                    if self.backup_retention_days > 0:
                        await asyncio.to_thread(self.prune_backups)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.warning("session archive sweep failed: %s", exc, exc_info=True)
                await asyncio.sleep(self.sweep_interval_hours * 3600)
        except asyncio.CancelledError:
            logger.debug("session archive sweep loop cancelled")
