"""What a user leaves behind goes with the account; and what they keep here, they can take with them.

A user's data lies under their name: sessions (with the backups a session delete keeps), archived sessions, files
agents handed over, what their agents' runs said, and what plugins keep by user or by session. ``remove_user_data``
removes all of it for good, with the account or while the account stays: "delete" has to mean delete (CRA Annex I
part I (2)(m)), and a later account of the same name would find the old one's sessions.

Plugins. One that keeps data by user or by session registers a holder when it is built
(``register_user_data_holder``): ``remove_user_data(username, session_ids) -> int`` (sync or async), the number of
records or files it removed. ``session_ids`` are every session the user had: live, archived, or deleted with a backup
kept. One that is another user's by now is left out (archiving or deleting a session frees its id).

A holder may also offer ``export_user_data(username, session_ids) -> {name: content}`` for ``export_user_data``, which
writes everything kept under a user into one zip for them. Bytes and text are written as they are, anything else as
JSON.

The ledger. A removal is written to ``user_removals.json`` in the data directory before it begins, and struck off when
everybody has done their part. Where the plugins are not built (the CLI), one of them fails, or the process ends half
way, the app does the rest when it next starts (``finish_pending_removals``): the core's part unless the entry says
that it is done (``stored``), and the holders'. An entry stays until every holder registered then has done it. An
account that was kept (``kept``) may have been used since: what is younger than the removal stays then, and a holder
that removes by user takes ``before`` (epoch seconds) as well. Of a deleted account everything goes, unless somebody
used the name since, which takes no account (``agent-cli --session-user``): then the sessions the entry names go
whatever their age, with those below them, and of the rest what is older.
"""
from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import shutil
import sqlite3
import sys
import weakref
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from pathlib import PurePosixPath
from typing import IO, TYPE_CHECKING, Any, AsyncContextManager, Callable, Dict, Iterable, List, Optional, Sequence, Set

from filelock import FileLock

from .session_archive_store import (
    MANIFEST_NAME, SWEEP_LOCK_NAME, ArchiveBusy, ArchiveError, ArchiveNotFound, ArchiveStore, _read_manifest,
    session_of_member,
)
from .session_index import MAIN_INDEX, SUBS_PREFIX, SUBS_SUFFIX
from .session_paths import is_session_id, is_there, sanitize_user_id

if TYPE_CHECKING:
    from agent_system.run_events import RunEventStore

logger = logging.getLogger(__name__)

LEDGER_NAME = "user_removals.json"

#: How long a removal waits for an archive pass or a restore over the same user, in seconds, and for the saves under
#: way in their sessions. A pass runs out of trees once their sessions are gone.
_PASS_WAIT = 30.0

# Weak: a plugin that is gone (stopped, or one a test built) holds nothing any more.
_holders: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()


def register_user_data_holder(name: str, holder: Any) -> None:
    """For a plugin that keeps data by user or by session, when it is built; ``holder.remove_user_data`` is called
    for every removal from then on. A second holder under one name replaces the first."""
    if not callable(getattr(holder, "remove_user_data", None)):
        raise TypeError(f"{name}: a user data holder needs remove_user_data(username, session_ids)")
    _holders[name] = holder


def user_data_holders() -> Dict[str, Any]:
    return dict(_holders)


def last_change(path: Path) -> float:
    """When anything in a file or folder was last written (epoch seconds; 0.0 when it is gone): for a holder
    that keeps files and is asked with ``before``."""
    newest = 0.0
    for one in (path, *path.rglob("*")):
        try:
            if not one.is_dir():
                newest = max(newest, one.stat().st_mtime)
        except OSError:
            continue
    return newest


def removed_sessions_table(conn: sqlite3.Connection, session_ids: Sequence[str]) -> str:
    """For a plugin's SQLite delete: the session ids in a temporary table of this connection, and the
    subquery that names them -- ``... WHERE session_id IN (<that>)``; thousands of ids fit no IN list."""
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS removed_sessions (id TEXT PRIMARY KEY)")
    conn.execute("DELETE FROM removed_sessions")
    conn.executemany("INSERT OR IGNORE INTO removed_sessions VALUES (?)", [(sid,) for sid in session_ids])
    return "SELECT id FROM removed_sessions"


@dataclass
class Removal:
    """What removing one user's data did."""

    username: str
    sessions: int = 0          # live session files, sub-agent sessions included
    backups: int = 0           # copies session deletes had kept
    archived: int = 0          # sessions in archive zips
    handed_files: int = 0      # files agents handed over
    runs: int = 0              # runs of their agents, with what each said
    plugins: Dict[str, int] = field(default_factory=dict)
    pending: List[str] = field(default_factory=list)  # holders left for the app's next start
    errors: List[str] = field(default_factory=list)
    session_ids: List[str] = field(default_factory=list, repr=False)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "sessions": self.sessions,
            "backups": self.backups,
            "archived": self.archived,
            "handed_files": self.handed_files,
            "runs": self.runs,
            "plugins": dict(self.plugins),
            "pending": list(self.pending),
            "errors": list(self.errors),
        }

    def summary(self) -> str:
        """One line for a person: what went."""
        parts = [f"{self.sessions} sessions", f"{self.archived} archived", f"{self.backups} backups",
                 f"{self.handed_files} handed-over files"]
        if self.runs:
            parts.append(f"{self.runs} agent runs")
        parts += [f"{count} from {name}" for name, count in sorted(self.plugins.items()) if count]
        line = "Removed " + ", ".join(parts)
        if self.pending:
            line += f"; left for the next start of the app: {', '.join(self.pending)}"
        if self.errors:
            line += f"; {len(self.errors)} failed (see the log)"
        return line


def _sessions_root(sessions_root: Optional[Path]) -> Path:
    if sessions_root is not None:
        return Path(sessions_root)
    from agent_system import app_state
    manager = getattr(app_state, "session_manager", None)
    if manager is not None:
        return Path(manager.storage_path)
    from agent_system.core.session_presence.presence import sessions_dir
    return sessions_dir()


def _archive_root(sessions_root: Path, archive_root: Optional[Path]) -> Path:
    if archive_root is not None:
        return Path(archive_root)
    from agent_system import app_state
    archive = getattr(app_state, "session_archive", None)
    if archive is not None:
        return Path(archive.archive_path)
    return sessions_root.parent / "session_archive"


def _dirs_named(root: Path, username: str) -> List[Path]:
    """The directories under ``root`` that are this user's. Case aside, as account names are unique without regard to
    case."""
    wanted = sanitize_user_id(username).casefold()
    try:
        return [Path(entry.path) for entry in os.scandir(root)
                if entry.is_dir(follow_symlinks=False) and entry.name.casefold() == wanted]
    except FileNotFoundError:
        return []


def _places(username: str, sessions_root: Path, archive_root: Path) -> Dict[str, List[Path]]:
    from .session_files import root_beside
    return {
        "sessions": _dirs_named(sessions_root, username),
        "archive": _dirs_named(archive_root, username),
        "files": _dirs_named(root_beside(sessions_root), username),
    }


def _data_file(data_dir: Optional[Path], *parts: str) -> Path:
    if data_dir is not None:
        return Path(data_dir, *parts)
    from agent_system.paths import data_path
    return data_path(*parts)


def _run_events(data_dir: Optional[Path]) -> Optional["RunEventStore"]:
    """The store of what the agents' runs said; None while there is none (nothing is made to ask it)."""
    from agent_system.run_events import RunEventStore
    path = _data_file(data_dir, "run_events", "run_events.db")
    return RunEventStore(path, sweep=False) if path.is_file() else None


def user_data_left(username: str, *, sessions_root: Optional[Path] = None, archive_root: Optional[Path] = None,
                   data_dir: Optional[Path] = None) -> List[Path]:
    """The directories (and the run event store) still holding data under ``username``. A new account of that name would
    see it, so the name is refused while any is left; ``agent-cli users purge <name>`` clears it."""
    root = _sessions_root(sessions_root)
    places = _places(username, root, _archive_root(root, archive_root))
    left = [path for paths in places.values() for path in paths if any(path.iterdir())]
    runs = _run_events(data_dir)
    if runs is not None and runs.user_runs(username):
        left.append(runs.path)
    return left


class NameHoldsData(ValueError):
    """A new account would take a name that still has a deleted account's data."""


def refuse_name_with_data(username: str, *, archive_root: Optional[Path] = None) -> None:
    """Raise ``NameHoldsData`` while data of a deleted account lies under ``username`` (``user_data_left``), or the
    plugins' part of its removal is still to come: it goes by name, and would take the new account's."""
    if any(entry["username"].casefold() == username.casefold() for entry in pending_removals()):
        raise NameHoldsData(
            f"Plugin data of the deleted account '{username}' is still to be removed: restart the app first, "
            f"or choose another name")
    if user_data_left(username, archive_root=archive_root):
        raise NameHoldsData(
            f"Data of a deleted account is still kept under '{username}': remove it first "
            f"(agent-cli users purge {username}) or choose another name")


def _session_of_file(name: str) -> Optional[str]:
    """The session a file in a user's live directory is of: its record, or the backup of a deleted one."""
    if name.startswith(".backup_") and name.endswith(".json"):
        return name[len(".backup_"):-len(".json")].rpartition("_")[0]
    if name.startswith(".") or name == MAIN_INDEX or not name.endswith(".json"):
        return None
    return name[: -len(".json")]


def _live_sessions(user_dir: Path) -> tuple[List[str], List[str]]:
    """The session ids in a user's live directory, and those of the backups there: deleted sessions."""
    ids: List[str] = []
    backups: List[str] = []
    for entry in os.scandir(user_dir):
        session_id = _session_of_file(entry.name)
        if session_id is not None and entry.is_file():
            (backups if entry.name.startswith(".") else ids).append(session_id)
    return ids, backups


def _archived_sessions(zip_path: Path) -> List[str]:
    """The ids of the sessions in an archive zip."""
    try:
        with zipfile.ZipFile(zip_path) as archive:
            return [sid for sid in map(session_of_member, archive.namelist()) if sid is not None]
    except (OSError, zipfile.BadZipFile) as exc:
        logger.warning("user data: cannot read %s (%s); it is removed all the same", zip_path, exc)
        return []


def _sessions_of(places: Dict[str, List[Path]]) -> tuple[List[str], List[str], List[str]]:
    """The user's sessions: live, archived, and deleted with a backup kept."""
    live: List[str] = []
    backups: List[str] = []
    for user_dir in places["sessions"]:
        ids, kept = _live_sessions(user_dir)
        live += ids
        backups += kept
    archived = [sid for archive_dir in places["archive"] for zip_path in archive_dir.rglob("*.zip")
                for sid in _archived_sessions(zip_path)]
    return live, archived, backups


def _held_sessions(places: Dict[str, List[Path]]) -> List[str]:
    """The sessions a process holds (their presence files): one in its first run has no file of its own yet."""
    return [path.stem for user_dir in places["sessions"] for path in user_dir.glob("*.lock")
            if is_session_id(path.stem)]


def _stored(places: Dict[str, List[Path]]) -> tuple[Dict[str, int], List[str]]:
    """How much is kept there, under the names ``Removal`` counts it by, and the ids of the sessions."""
    live, archived, backups = _sessions_of(places)
    return ({"sessions": len(live), "archived": len(archived), "backups": len(backups),
             "handed_files": sum(_count_files(path) for path in places["files"])}, [*live, *archived, *backups])


def _their_own(session_ids: Iterable[str], places: Dict[str, List[Path]], sessions_root: Path,
               archive_root: Path, running_for_others: Set[str]) -> List[str]:
    """``session_ids`` once each, without those another user has, live, in a first run or as an archived conversation:
    an archived or deleted session's id is free again, and what is kept under it now is that user's."""
    others = set(running_for_others)

    def look_at_others(root: Path, own: List[Path], ids_in: Callable[[Path], Iterable[str]]) -> None:
        for folder in [Path(entry.path) for entry in os.scandir(root) if entry.is_dir()] if root.is_dir() else []:
            if folder not in own:
                try:
                    others.update(ids_in(folder))
                except (OSError, ArchiveError) as exc:   # a volume's lost+found, say: it must not stop every removal
                    logger.warning("user data: which sessions are in %s is not known (%s)", folder, exc)

    look_at_others(sessions_root, places["sessions"], lambda folder: _live_sessions(folder)[0])
    look_at_others(archive_root, places["archive"], lambda folder: _read_manifest(folder / MANIFEST_NAME))
    return [sid for sid in dict.fromkeys(session_ids) if sid not in others]


def _count_files(directory: Path) -> int:
    return sum(1 for path in directory.rglob("*") if path.is_file())


def _remove_tree(path: Path, errors: List[str]) -> None:
    def failed(_function: Callable, failed_path: str, exc: Any) -> None:
        errors.append(f"{failed_path}: {exc[1] if isinstance(exc, tuple) else exc}")
    # onexc from 3.12 on, where onerror is deprecated; the project runs on 3.11 too
    shutil.rmtree(path, **({"onexc": failed} if sys.version_info >= (3, 12) else {"onerror": failed}))


def _remove_all(username: str, sessions_root: Path, archive_root: Path, *kinds: str) -> List[str]:
    """Remove the user's directories of these kinds (``_places``); what could not go. Of the archive's the lock file
    stays, which the caller holds."""
    errors: List[str] = []
    try:
        places = _places(username, sessions_root, archive_root)
        for path in [path for kind in kinds for path in places[kind]]:
            if path not in places["archive"]:
                _remove_tree(path, errors)
                continue
            for entry in list(os.scandir(path)):
                if entry.is_dir(follow_symlinks=False):
                    _remove_tree(Path(entry.path), errors)
                elif entry.name != SWEEP_LOCK_NAME:
                    os.unlink(entry.path)
    except OSError as exc:
        errors.append(str(exc))
    return errors


async def remove_user_data(
    username: str,
    *,
    sessions_root: Optional[Path] = None,
    archive_root: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    plugins_here: bool = True,
    account_stays: bool = False,
) -> Removal:
    """Remove everything kept under ``username``, for good.

    ``plugins_here``: whether this process built the plugins. The app did; for the CLI (False) their part goes to the
    ledger for the app's next start. ``account_stays``: the account is not deleted, and may be used again before a
    removal that was cut short is finished.

    What could not be removed is in ``errors`` and logged, not raised. With ``plugins_here`` False it raises, with
    nothing removed, when the ledger cannot be written: the plugins' part would be lost.
    """
    root = _sessions_root(sessions_root)
    archives = _archive_root(root, archive_root)
    removal = Removal(username=username)
    running, of_others = await _running_sessions(username)
    had: Dict[str, int] = {}

    def look() -> None:
        places = _places(username, root, archives)
        counts, ids = _stored(places)
        if not account_stays:   # so that the next start knows whose they are, if they are saved after this
            ids += _held_sessions(places)
        removal.session_ids = _their_own([*ids, *running], places, root, archives, of_others)
        had.update(counts)

    def begun(earlier: Dict[str, Any]) -> Dict[str, Any]:
        named = earlier.get("session_ids") or []
        if named:
            named = _their_own(named, _places(username, root, archives), root, archives, of_others)
        return {
            "username": username,
            "session_ids": list(dict.fromkeys([*named, *removal.session_ids])),
            "removed_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "done": [],
            "stored": False,
            # An unfinished removal of a deleted account stays one, also when the name is purged after it.
            "kept": account_stays and earlier.get("kept", True),
        }

    unlisted: Optional[OSError] = None
    try:
        await asyncio.to_thread(look)
    except OSError as exc:
        unlisted = exc
    noted = True
    try:
        # Before the first file goes: afterwards nothing names the sessions, and a plugin that keeps data by session
        # only could never be asked for it. An earlier entry's are asked for once more.
        entry = await asyncio.to_thread(_edit_ledger, data_dir, username, begun)
        removal.session_ids = entry["session_ids"]
    except (OSError, ValueError) as exc:
        if not plugins_here:
            raise
        noted = False
        removal.errors.append(f"{LEDGER_NAME}: {exc}")

    if unlisted is not None:   # for the same reason nothing goes now: the next start does it all
        removal.errors.append(f"nothing removed, the sessions could not be listed: {unlisted}")
        removal.pending = ["everything"]
    else:
        failed = len(removal.errors)
        await _remove_stored(removal, root, archives, data_dir)
        await asyncio.to_thread(_count_gone, removal, had, root, archives)
        stored = len(removal.errors) == failed
        if plugins_here:
            await _ask_holders(removal, user_data_holders())
        else:
            removal.pending = ["plugins"]
        if noted:
            rest = {"session_ids": removal.session_ids, "done": list(removal.plugins), "stored": stored}
            finished = plugins_here and not removal.errors
            await asyncio.to_thread(_edit_ledger, data_dir, username,
                                    lambda entry: {} if finished else {**entry, **rest})

    for error in removal.errors:
        logger.warning("user data of %s: %s", username, error)
    logger.info("user data of %s: %s", username, removal.summary())
    return removal


def _count_gone(removal: Removal, had: Dict[str, int], root: Path, archives: Path) -> None:
    """Count what is no longer there of what the user ``had`` (``_stored``)."""
    try:
        left, _ = _stored(_places(removal.username, root, archives))
    except OSError as exc:
        removal.errors.append(f"what is left could not be counted: {exc}")
        return
    for kind, number in had.items():
        setattr(removal, kind, max(0, number - left[kind]))


async def _remove_stored(removal: Removal, root: Path, archives: Path, data_dir: Optional[Path]) -> None:
    """The core's own part: the directories and the runs."""
    username = removal.username

    def saved() -> List[str]:
        """The sessions known so far, and those a run that ends at its next step only has saved meanwhile."""
        return [*removal.session_ids, *(sid for path in _dirs_named(root, username) for sid in _live_sessions(path)[0])]

    async def once_more(*kinds: str) -> None:
        # On the loop, in one step with the tombstones, and with no save under way: one that is past its look at them
        # would bring its session back.
        async with _at_rest(saved) as at_rest:
            if not at_rest:
                removal.errors.append(f"a session was still being saved after {_PASS_WAIT:.0f}s")
            removal.session_ids = list(dict.fromkeys(saved()))
            removal.errors += _remove_all(username, root, archives, *kinds)
            _forget_in_manager(removal.session_ids)

    await _stop_sessions(removal.session_ids)
    # Before the wait: a pass that is at it now has nothing left to archive then.
    await asyncio.to_thread(_remove_all, username, root, archives, "sessions", "files")
    try:
        async with ArchiveStore(archives).moving_after(_archive_dir(username, archives), _PASS_WAIT):
            await asyncio.to_thread(_remove_all, username, root, archives, "sessions", "files", "archive")
            await once_more("sessions", "files", "archive")
    except ArchiveBusy as exc:
        await once_more("sessions", "files")
        removal.errors.append(str(exc))
    else:
        for path in _dirs_named(archives, username):   # with the lock file
            _remove_tree(path, removal.errors)
    await _remove_runs(removal, data_dir)


def _archive_dir(username: str, archives: Path) -> str:
    """The user's archive directory as it is spelled: by that name a pass over it takes its lock."""
    return next((path.name for path in _dirs_named(archives, username)), username)


async def _remove_runs(removal: Removal, data_dir: Optional[Path], before: Optional[float] = None,
                       whatever_age: Iterable[str] = ()) -> None:
    def runs() -> int:
        store = _run_events(data_dir)
        return store.remove_user(removal.username, before=before, whatever_age=whatever_age) if store is not None else 0

    try:
        removal.runs += await asyncio.to_thread(runs)
    except sqlite3.Error as exc:
        removal.errors.append(f"agent runs: {exc}")


async def _remove_older(removal: Removal, root: Path, archives: Path, data_dir: Optional[Path],
                        before: float, whatever_age: Set[str]) -> None:
    """The core's part made up for later: every file last written before ``before``, and those of the sessions
    ``whatever_age``; and what the indexes say of them. What else is younger came with the name's use since."""
    places = _places(removal.username, root, archives)
    store, archive_dir = ArchiveStore(archives), _archive_dir(removal.username, archives)

    def session_of(kind: str, folder: Path, path: Path) -> Optional[str]:
        if kind == "files":
            return path.relative_to(folder).parts[0]
        if kind == "archive":
            return path.stem if path.suffix == ".zip" else None
        return _session_of_file(path.name)

    def files() -> None:
        found = [(kind, folder, path) for kind, folders in places.items() for folder in folders
                 for path in folder.rglob("*")]
        for kind, folder, path in found:
            # The indexes are edited below. Handed over, a file of such a name is one like any other.
            if kind != "files" and (path.name == MAIN_INDEX or path.name.startswith(SUBS_PREFIX)
                                    or path.suffix in (".lock", ".mutex")):
                continue
            session_id = session_of(kind, folder, path)
            try:
                if path.is_dir() or (path.stat().st_mtime >= before and session_id not in whatever_age):
                    continue
                if session_id is not None and kind != "files":
                    removal.session_ids += _archived_sessions(path) if kind == "archive" else [session_id]
                path.unlink()
            except OSError as exc:
                removal.errors.append(f"{path.name}: {exc}")

    def only_with_a_zip(manifest: Dict[str, Any]) -> None:
        for sid, entry in list(manifest.items()):
            try:
                listed = isinstance(entry, dict) and is_there(store.archive_file(archive_dir, entry.get("archive", "")))
            except (ArchiveNotFound, ValueError):   # what it names is no file of this archive
                listed = False
            except OSError as exc:
                removal.errors.append(f"archived {sid}: {exc}")
                continue
            if not listed:
                del manifest[sid]

    from .session_manager import SessionManager
    index = SessionManager(str(root))
    try:
        async with store.moving_after(archive_dir, _PASS_WAIT):
            await asyncio.to_thread(files)
            await store.edit_manifest(archive_dir, only_with_a_zip)
        for user_dir in places["sessions"]:
            for path in user_dir.glob(f"{SUBS_PREFIX}*{SUBS_SUFFIX}"):
                parent = path.name[len(SUBS_PREFIX):-len(SUBS_SUFFIX)]
                if is_session_id(parent):
                    await index.drop_rows_of_gone(user_dir.name, parent)
                else:   # of an id no session can have any more: nobody reads or writes it
                    path.unlink(missing_ok=True)
            await index.drop_rows_of_gone(user_dir.name)
    except ArchiveError as exc:
        removal.errors.append(str(exc))
    await _remove_runs(removal, data_dir, before, whatever_age)


async def _with_those_below(session_ids: Iterable[str], places: Dict[str, List[Path]], root: Path) -> Set[str]:
    """``session_ids`` with every session below one of them, as the sub-indexes name it."""
    from .session_manager import SessionManager
    index = SessionManager(str(root))
    named = set(session_ids)
    below: Set[str] = set()
    for user_dir in places["sessions"]:
        parents = {path.name[len(SUBS_PREFIX):-len(SUBS_SUFFIX)]
                   for path in user_dir.glob(f"{SUBS_PREFIX}*{SUBS_SUFFIX}")}
        for parent in filter(is_session_id, named & parents):
            below.update(await index.subtree_ids(user_dir.name, parent))
    return named | below


async def _finish_stored(removal: Removal, data_dir: Optional[Path], before: float, *, gone: bool,
                         stored: bool) -> bool:
    """The core's part of a removal the ledger still names, and for which sessions the holders are asked. ``gone``: the
    account was deleted. ``stored``: the removal had got through this part. Answers whether everything under the name
    was the deleted account's: False when somebody may have used it since."""
    root = _sessions_root(None)
    archives = _archive_root(root, None)
    places = _places(removal.username, root, archives)
    had: Dict[str, int] = {}
    # A run the CLI could not stop has saved its session since, or one below it.
    theirs = await _with_those_below(removal.session_ids, places, root) if gone else set()
    if gone or not stored:
        had, _ = await asyncio.to_thread(_stored, places)
        await _remove_older(removal, root, archives, data_dir, before, theirs)
    _, of_others = await _running_sessions(removal.username)
    removal.session_ids = await asyncio.to_thread(
        _their_own, removal.session_ids, places, root, archives, of_others)
    if gone:
        _, left = await asyncio.to_thread(_stored, places)
        if since := set(left) - theirs:
            gone = False
            logger.warning("user data of %s: %d sessions stay that were written under the name after its account was "
                           "deleted; 'agent-cli users purge' removes them", removal.username, len(since))
        else:
            await _remove_stored(removal, root, archives, data_dir)
    if had:
        await asyncio.to_thread(_count_gone, removal, had, root, archives)
    return gone


async def _running_sessions(username: str) -> tuple[Set[str], Set[str]]:
    """The sessions this process runs, the user's and those of others: one in its first run has no file yet."""
    from agent_system import app_state
    if getattr(app_state, "session_manager", None) is None:
        return set(), set()  # not the app (the CLI)
    from agent_system.services.background_job_manager import get_background_job_manager
    try:
        active = await get_background_job_manager().active_sessions()
    except Exception as exc:
        logger.warning("user data: which sessions of %s are running is not known (%s)", username, exc)
        return set(), set()
    wanted = sanitize_user_id(username).casefold()
    theirs = {sid for sid, run in active.items() if sanitize_user_id(run["user_id"] or "").casefold() == wanted}
    return theirs, set(active) - theirs


def _at_rest(session_ids: Callable[[], Iterable[str]]) -> AsyncContextManager[bool]:
    """``SessionManager.at_rest``, where this process has one (the CLI's saves nothing)."""
    from agent_system import app_state
    manager = getattr(app_state, "session_manager", None)
    return contextlib.nullcontext(True) if manager is None else manager.at_rest(session_ids, _PASS_WAIT)


async def _stop_sessions(session_ids: Iterable[str]) -> None:
    """Cancel the runs still going in the user's sessions: a run saves its session, which would bring a file back."""
    from agent_system import app_state
    ids = list(session_ids)
    if not ids or getattr(app_state, "session_manager", None) is None:
        return  # not the app (the CLI): no run of this process is going
    from agent_system.core import background_runs
    from agent_system.services.background_job_manager import get_background_job_manager
    manager = get_background_job_manager()
    for session_id in ids:
        try:
            await manager.cancel_session(session_id)
            await background_runs.cancel(session_id)
        except Exception as exc:
            logger.warning("user data: run of session %s not cancelled (%s)", session_id, exc)


def _forget_in_manager(session_ids: List[str]) -> None:
    from agent_system import app_state
    manager = getattr(app_state, "session_manager", None)
    if manager is not None and session_ids:
        manager.forget_removed_sessions(session_ids)


async def _ask_holders(removal: Removal, holders: Dict[str, Any], *, skip: Iterable[str] = (),
                       before: Optional[float] = None) -> None:
    """Every holder's part. ``before``: when the removal was asked for, if it is made up for later."""
    skipped = set(skip)
    for name, holder in holders.items():
        if name in skipped:
            continue
        try:
            late = {}
            if before is not None and "before" in inspect.signature(holder.remove_user_data).parameters:
                late = {"before": before}
            answer = holder.remove_user_data(removal.username, list(removal.session_ids), **late)
            if inspect.isawaitable(answer):
                answer = await answer
            removal.plugins[name] = int(answer or 0)
        except Exception as exc:  # one plugin must not keep the others from removing theirs
            logger.warning("user data of %s: plugin %s failed (%s)", removal.username, name, exc, exc_info=True)
            removal.errors.append(f"plugin {name}: {exc}")
            removal.pending.append(name)


def _ledger_path(data_dir: Optional[Path]) -> Path:
    return _data_file(data_dir, LEDGER_NAME)


def _read_ledger(path: Path) -> List[Dict[str, Any]]:
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(entries, list):
            raise ValueError("it holds no list")
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as exc:
        logger.warning("user data: %s unreadable (%s); left as it is", path, exc)
        raise
    return [entry for entry in entries
            if isinstance(entry, dict) and entry.get("username") and isinstance(entry["username"], str)]


def _write_ledger(path: Path, entries: List[Dict[str, Any]]) -> None:
    if not entries:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _edit_ledger(data_dir: Optional[Path], username: str,
                 change: Callable[[Dict[str, Any]], Dict[str, Any]]) -> Dict[str, Any]:
    """Replace the user's entry (``{}`` without one) by what ``change`` makes of it -- ``{}`` strikes it off --
    and answer that."""
    path = _ledger_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock", timeout=30):
        entries = _read_ledger(path)
        others = [entry for entry in entries if entry["username"].casefold() != username.casefold()]
        entry = change(next((entry for entry in entries if entry not in others), {}))
        _write_ledger(path, [*others, entry] if entry else others)
    return entry


def pending_removals(data_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """The ledger's entries: users whose plugin data is still to be removed."""
    try:
        return _read_ledger(_ledger_path(data_dir))
    except (OSError, ValueError):
        return []


def _account_gone(username: str) -> bool:
    """Whether the account was deleted: then a session the removal named is still its own when it is younger (a run the
    CLI could not stop). False where that is unknown, and for the names that work without an account."""
    from agent_system.auth import database
    db = database._db  # not get_db(): it would make a store where the login is off
    if db is None or username.casefold() in db.RESERVED_USERNAMES:
        return False
    try:
        return db.get_user_in_any_case(username) is None
    except sqlite3.Error as exc:
        logger.warning("user data of %s: account not looked up (%s); what is younger stays", username, exc)
        return False


async def finish_pending_removals(data_dir: Optional[Path] = None) -> int:
    """For the app, once its plugins are built: every holder removes what the ledger still names, and the core what the
    removal did not get to, or of a deleted account what lies there again. An entry nobody has anything left of goes;
    how many did."""
    path = _ledger_path(data_dir)
    if not path.exists():
        return 0
    with FileLock(str(path) + ".lock", timeout=30):
        try:
            entries = _read_ledger(path)
        except (OSError, ValueError):
            return 0
        left: List[Dict[str, Any]] = []
        for entry in entries:
            try:
                rest = await _finish(entry, data_dir)
            except Exception as exc:   # one entry must not keep the others from being done
                logger.warning("user data of %s: its removal could not be finished (%s)", entry["username"], exc,
                               exc_info=True)
                rest = entry
            if rest is not None:
                left.append(rest)
        _write_ledger(path, left)
    return len(entries) - len(left)


async def _finish(entry: Dict[str, Any], data_dir: Optional[Path]) -> Optional[Dict[str, Any]]:
    """Do what is left of one removal; the entry as it stays in the ledger, None when nothing is left of it."""
    holders = user_data_holders()
    removal = Removal(username=entry["username"], session_ids=list(entry.get("session_ids") or []))
    done = set(entry.get("done") or [])
    try:
        before = datetime.fromisoformat(entry["removed_at"]).timestamp()
    except (KeyError, TypeError, ValueError):
        logger.warning("user data of %s: no time of removal in %s; left as it is", removal.username, LEDGER_NAME)
        return entry
    gone = not entry.get("kept") and _account_gone(removal.username)
    named = set(removal.session_ids)
    try:
        gone = await _finish_stored(removal, data_dir, before, gone=gone, stored=entry.get("stored", True))
    except OSError as exc:
        removal.errors.append(str(exc))
    if not named.issuperset(removal.session_ids):
        done = set()   # nobody was asked for the new ones
    files_left = bool(removal.errors)
    for error in removal.errors:
        logger.warning("user data of %s: %s", removal.username, error)
    await _ask_holders(removal, holders, skip=done, before=None if gone else before)
    done |= set(removal.plugins)
    if files_left or set(holders) - done:
        return {**entry, "session_ids": removal.session_ids, "done": sorted(done), "stored": not files_left}
    logger.info("user data of %s: the rest is done (%s)", removal.username, removal.summary())
    return None


_EXPORT_README = """Everything kept for {username}, as of {at} (UTC).

account.json      the account, without its password, and its settings
sessions/         the sessions as they are recorded (JSON); beside each with messages its markdown transcript.
                  .backup_<id>_<time>.json are copies kept from sessions deleted lately.
archive/          archived sessions: one zip per conversation, its sessions inside as JSON
files/            files agents handed over, by session
runs.json         what your agents' runs said while they worked: title, steps, result
plugins/<name>/   what a plugin keeps for you
{problems}"""


@dataclass
class Export:
    """What exporting one user's data wrote."""

    username: str
    sessions: int = 0       # session files written, backups and sub-agent sessions included
    transcripts: int = 0    # markdown transcripts beside them
    archive_files: int = 0
    handed_files: int = 0
    runs: int = 0           # agent runs, in runs.json
    plugins: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


def _export_files(zip_file: zipfile.ZipFile, folder: Path, prefix: str, export: Export) -> int:
    written = 0
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix in (".lock", ".mutex", ".tmp"):
            continue
        member = f"{prefix}/{path.relative_to(folder).as_posix()}"
        try:
            zip_file.write(path, member)
        except OSError as exc:   # gone since, or open in another process
            export.errors.append(f"{member}: {exc}")
            continue
        written += 1
    return written


def _transcript(path: Path) -> Optional[str]:
    """A session file's conversation as markdown, None without messages."""
    from agent_system.chat_actions import transcript_markdown
    record = json.loads(path.read_text(encoding="utf-8"))
    messages = record.get("messages") or []
    if not messages:
        return None
    return transcript_markdown(messages, agent_name=record.get("agent_name") or "agent",
                               session_id=path.stem, llm=record.get("llm_profile") or "")


def _plugin_member(holder_name: str, name: str) -> Optional[str]:
    """The zip member for a plugin's part, or None for a name that would leave its folder."""
    parts = PurePosixPath(str(name).replace("\\", "/")).parts
    if not parts or any(part in ("", ".", "..") or ":" in part for part in parts) or str(name).startswith("/"):
        return None
    return "/".join(("plugins", sanitize_user_id(holder_name), *parts))


def _write_export(target: IO[bytes], export: Export, account: Dict[str, Any], places: Dict[str, List[Path]],
                  plugin_parts: Dict[str, Dict[str, Any]], data_dir: Optional[Path]) -> None:
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        zip_file.writestr("account.json", json.dumps(account, ensure_ascii=False, indent=2, default=str))
        for user_dir in places["sessions"]:
            export.sessions += _export_files(zip_file, user_dir, "sessions", export)
            for path in sorted(user_dir.glob("*.json")):
                if path.name.startswith(".") or path.name == MAIN_INDEX or path.name.startswith(SUBS_PREFIX):
                    continue
                try:
                    markdown = _transcript(path)
                except Exception as exc:  # the JSON is in the zip all the same
                    export.errors.append(f"sessions/{path.stem}.md: {exc}")
                    continue
                if markdown:
                    zip_file.writestr(f"sessions/{path.stem}.md", markdown)
                    export.transcripts += 1
        for archive_dir in places["archive"]:
            export.archive_files += _export_files(zip_file, archive_dir, "archive", export)
        for files_dir in places["files"]:
            export.handed_files += _export_files(zip_file, files_dir, "files", export)
        try:
            store = _run_events(data_dir)
            runs = store.user_runs(export.username) if store is not None else []
        except sqlite3.Error as exc:
            export.errors.append(f"runs.json: {exc}")
        else:
            export.runs = len(runs)
            if runs:
                zip_file.writestr("runs.json", json.dumps(runs, ensure_ascii=False, indent=2))
        for holder_name, parts in plugin_parts.items():
            for name, content in parts.items():
                member = _plugin_member(holder_name, name)
                if member is None:
                    export.errors.append(f"plugin {holder_name}: {name!r} is no file name")
                    continue
                if not isinstance(content, (bytes, str)):
                    content = json.dumps(content, ensure_ascii=False, indent=2, default=str)
                zip_file.writestr(member, content)
                export.plugins[holder_name] = export.plugins.get(holder_name, 0) + 1
        problems = "".join(f"\nNot exported: {error}" for error in export.errors)
        zip_file.writestr("README.txt", _EXPORT_README.format(
            username=export.username, at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
            problems=problems))


async def export_user_data(
    username: str,
    account: Dict[str, Any],
    target: IO[bytes],
    *,
    sessions_root: Optional[Path] = None,
    archive_root: Optional[Path] = None,
    data_dir: Optional[Path] = None,
) -> Export:
    """Write everything kept under ``username`` into ``target`` as one zip. For the user themselves: the caller has made
    sure it is they who asks. ``account`` is what the zip says of the account (no password).

    A part that could not be exported is in ``errors`` and in the zip's README, not raised.
    """
    root = _sessions_root(sessions_root)
    archives = _archive_root(root, archive_root)
    places = _places(username, root, archives)
    export = Export(username=username)

    _, of_others = await _running_sessions(username)

    def look() -> List[str]:
        live, archived, backups = _sessions_of(places)
        return _their_own([*live, *archived, *backups], places, root, archives, of_others)

    session_ids = await asyncio.to_thread(look)

    plugin_parts: Dict[str, Dict[str, Any]] = {}
    for name, holder in user_data_holders().items():
        if not callable(getattr(holder, "export_user_data", None)):
            continue
        try:
            answer = holder.export_user_data(username, list(session_ids))
            if inspect.isawaitable(answer):
                answer = await answer
            if answer:
                plugin_parts[name] = dict(answer)
        except Exception as exc:  # one plugin must not keep the rest from the user
            logger.warning("export of %s: plugin %s failed (%s)", username, name, exc, exc_info=True)
            export.errors.append(f"plugin {name}: {exc}")

    await asyncio.to_thread(_write_export, target, export, account, places, plugin_parts, data_dir)
    logger.info("user data of %s exported: %d sessions, %d archive files, %d handed-over files, %d runs, plugins %s",
                username, export.sessions, export.archive_files, export.handed_files, export.runs,
                export.plugins or "-")
    return export
