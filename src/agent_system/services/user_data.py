"""What a user leaves behind goes with the account -- and what they keep here, they can take with them.

An account is a row in ``users.db``; what the person made with it lies under their name: the sessions
(``sessions/<name>/``, with the backups a session delete keeps), the archived ones
(``session_archive/<name>/``), the files agents handed them (``session_files/<name>/``) -- and what
plugins keep by user or by session. Deleting the account removes all of it, for good: the user can rely
on "delete" meaning delete (CRA Annex I part I (2)(m)), and a later account of the same name does not
open the old one's sessions, which are found by name.

Plugins. A plugin that keeps data by user or by session registers a holder when it is built
(``register_user_data_holder``): ``remove_user_data(username, session_ids) -> int`` (sync or async), the
number of records or files it removed. ``session_ids`` are every session the user had, live and
archived, for data kept by session only.

An admin can remove it all and keep the account (someone left; the account stays for the record): the
same ``remove_user_data``.

Export. ``export_user_data`` writes everything kept under a user into one zip for them -- the account,
the sessions (as recorded and as markdown), the archive, the handed-over files, and what a plugin offers
through ``export_user_data(username, session_ids) -> {name: content}`` on its holder (optional; bytes
and text are written as they are, anything else as JSON).

The ledger. Where the plugins are not built -- ``agent-cli users delete`` runs without them -- or one of
them fails, what is left to do is written to ``user_removals.json`` in the data directory, and the app
does it when it next starts (``finish_pending_removals``). An entry stays until every holder registered
then has done it; a plugin switched off at that time keeps what it holds. An account that was kept may
have been used since: a holder that removes by user takes ``before`` (epoch seconds) as well, and then
leaves alone what is the user's but younger. Of a deleted account everything goes, whatever its age.
"""
from __future__ import annotations

import asyncio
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
from typing import IO, Any, Callable, Dict, Iterable, List, Optional, Sequence

from filelock import FileLock

from .session_index import MAIN_INDEX, SUBS_PREFIX
from .session_paths import sanitize_user_id

logger = logging.getLogger(__name__)

LEDGER_NAME = "user_removals.json"

# Weak: a plugin that is gone (stopped, or one a test built) holds nothing any more.
_holders: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()


def register_user_data_holder(name: str, holder: Any) -> None:
    """A plugin that keeps data by user or by session, when it is built; ``holder.remove_user_data``
    is called for every account deleted from then on. A second holder under one name replaces the first."""
    if not callable(getattr(holder, "remove_user_data", None)):
        raise TypeError(f"{name}: a user data holder needs remove_user_data(username, session_ids)")
    _holders[name] = holder


def unregister_user_data_holder(name: str, holder: Any = None) -> None:
    """Take a holder away (its plugin shuts down); with ``holder``, only if it is still that one."""
    if holder is None or _holders.get(name) is holder:
        _holders.pop(name, None)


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
    backups: int = 0           # copies a session delete had kept
    archived: int = 0          # sessions in archive zips
    handed_files: int = 0      # files agents handed over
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
            "plugins": dict(self.plugins),
            "pending": list(self.pending),
            "errors": list(self.errors),
        }

    def summary(self) -> str:
        """One line for a person: what went."""
        parts = [f"{self.sessions} sessions", f"{self.archived} archived", f"{self.backups} backups",
                 f"{self.handed_files} handed-over files"]
        parts += [f"{count} from {name}" for name, count in sorted(self.plugins.items()) if count]
        line = "Removed " + ", ".join(parts)
        if self.pending:
            line += f"; left for the next start of the app: {', '.join(self.pending)}"
        if self.errors:
            line += f"; {len(self.errors)} failed (see the log)"
        return line


# -- where a user's data lies ----------------------------------------------------------------------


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
    """The directories under ``root`` that are this user's -- case aside: an account name is unique
    without regard to case, and on Windows "Admin" and "admin" are one directory anyway."""
    wanted = sanitize_user_id(username).casefold()
    try:
        return [Path(entry.path) for entry in os.scandir(root)
                if entry.is_dir(follow_symlinks=False) and entry.name.casefold() == wanted]
    except OSError:
        return []


def _places(username: str, sessions_root: Path, archive_root: Path) -> Dict[str, List[Path]]:
    from .session_files import root_beside
    return {
        "sessions": _dirs_named(sessions_root, username),
        "archive": _dirs_named(archive_root, username),
        "files": _dirs_named(root_beside(sessions_root), username),
    }


def user_data_left(username: str, *, sessions_root: Optional[Path] = None,
                   archive_root: Optional[Path] = None) -> List[Path]:
    """The directories still holding data under ``username`` -- for an account deleted before deleting
    removed its data. A new account of that name would see their sessions, so it is refused while any is
    left (``remove_user_data`` clears them: ``agent-cli users purge <name>``)."""
    root = _sessions_root(sessions_root)
    places = _places(username, root, _archive_root(root, archive_root))
    return [path for paths in places.values() for path in paths if any(path.iterdir())]


class NameHoldsData(ValueError):
    """A new account would take a name that still has a deleted account's data."""


def refuse_name_with_data(username: str, *, archive_root: Optional[Path] = None) -> None:
    """Raise ``NameHoldsData`` while data of a deleted account lies under ``username`` (``user_data_left``), or
    the plugins' part of its removal is still to come: it goes by name, and would take the new account's."""
    if any(entry["username"].casefold() == username.casefold() for entry in pending_removals()):
        raise NameHoldsData(
            f"Plugin data of the deleted account '{username}' is still to be removed: restart the app first, "
            f"or choose another name")
    if user_data_left(username, archive_root=archive_root):
        raise NameHoldsData(
            f"Data of a deleted account is still kept under '{username}': remove it first "
            f"(agent-cli users purge {username}) or choose another name")


def _live_sessions(user_dir: Path) -> tuple[List[str], int]:
    """The session ids in a user's live directory, and how many backups lie there."""
    ids: List[str] = []
    backups = 0
    for entry in os.scandir(user_dir):
        name = entry.name
        if not entry.is_file() or not name.endswith(".json"):
            continue
        if name.startswith(".backup_"):
            backups += 1
        elif name == MAIN_INDEX or name.startswith(SUBS_PREFIX) or name.startswith("."):
            continue
        else:
            ids.append(name[: -len(".json")])
    return ids, backups


def _archived_sessions(archive_dir: Path) -> List[str]:
    """The session ids in a user's archive zips (a zip's members are ``<session id>.json``)."""
    ids: List[str] = []
    for zip_path in archive_dir.rglob("*.zip"):
        try:
            with zipfile.ZipFile(zip_path) as archive:
                ids += [member[: -len(".json")] for member in archive.namelist()
                        if member.endswith(".json") and "/" not in member and not member.startswith("_")]
        except (OSError, zipfile.BadZipFile) as exc:
            logger.warning("user data: cannot read %s (%s); it is removed all the same", zip_path, exc)
    return ids


def _count_files(directory: Path) -> int:
    return sum(1 for path in directory.rglob("*") if path.is_file())


def _remove_tree(path: Path, removal: Removal) -> None:
    def failed(_function: Callable, failed_path: str, exc: Any) -> None:
        removal.errors.append(f"{failed_path}: {exc[1] if isinstance(exc, tuple) else exc}")
    # onexc from 3.12 on, where onerror is deprecated; the project runs on 3.11 too
    shutil.rmtree(path, **({"onexc": failed} if sys.version_info >= (3, 12) else {"onerror": failed}))


# -- removing --------------------------------------------------------------------------------------


async def remove_user_data(
    username: str,
    *,
    sessions_root: Optional[Path] = None,
    archive_root: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    plugins_here: bool = True,
) -> Removal:
    """Remove everything kept under ``username``, for good -- call it when the account is deleted.

    ``plugins_here``: whether this process built the plugins -- the app did; the CLI passes False, and
    their part goes to the ledger for the app's next start. Never raises for a file it could
    not remove: that is in ``errors``, and logged.
    """
    root = _sessions_root(sessions_root)
    places = _places(username, root, _archive_root(root, archive_root))
    removal = Removal(username=username)

    session_ids: List[str] = []
    for user_dir in places["sessions"]:
        ids, backups = _live_sessions(user_dir)
        session_ids += ids
        removal.sessions += len(ids)
        removal.backups += backups
    archived: List[str] = []
    for archive_dir in places["archive"]:
        archived += _archived_sessions(archive_dir)
    removal.archived = len(archived)
    removal.session_ids = list(dict.fromkeys(session_ids + archived))
    removal.handed_files = sum(_count_files(path) for path in places["files"])

    await _stop_sessions(removal.session_ids)
    for paths in places.values():
        for path in paths:
            _remove_tree(path, removal)
    _forget_in_manager(removal.session_ids)

    if plugins_here:
        await _ask_holders(removal, user_data_holders())
    if not plugins_here or removal.pending:
        _write_ledger_entry(data_dir, username, removal.session_ids, done=list(removal.plugins))
        if not plugins_here:
            removal.pending = ["plugins"]

    for error in removal.errors:
        logger.warning("user data of %s: %s", username, error)
    logger.info("user data of %s: %s", username, removal.summary())
    return removal


async def _stop_sessions(session_ids: Iterable[str]) -> None:
    """Runs still going in the user's sessions end first: a run saves its session, and a save after the
    removal would bring a file back."""
    from agent_system import app_state
    ids = list(session_ids)
    if not ids or getattr(app_state, "session_manager", None) is None:
        return  # not the app (the CLI): no run of this process is going
    from agent_system.services.background_job_manager import get_background_job_manager
    manager = get_background_job_manager()
    for session_id in ids:
        try:
            await manager.cancel_session(session_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("user data: run of session %s not cancelled (%s)", session_id, exc)


def _forget_in_manager(session_ids: List[str]) -> None:
    from agent_system import app_state
    manager = getattr(app_state, "session_manager", None)
    if manager is not None and session_ids:
        manager.forget_removed_sessions(session_ids)


async def _ask_holders(removal: Removal, holders: Dict[str, Any], *, skip: Iterable[str] = (),
                       before: Optional[float] = None) -> None:
    """``before``: the removal is made up for later -- what came after that moment is not its business."""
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
        except Exception as exc:  # noqa: BLE001 - one plugin must not keep the others from removing theirs
            logger.warning("user data of %s: plugin %s failed (%s)", removal.username, name, exc, exc_info=True)
            removal.errors.append(f"plugin {name}: {exc}")
            removal.pending.append(name)


# -- the ledger ------------------------------------------------------------------------------------


def _ledger_path(data_dir: Optional[Path]) -> Path:
    if data_dir is not None:
        return Path(data_dir) / LEDGER_NAME
    from agent_system.paths import data_path
    return data_path(LEDGER_NAME)


def _read_ledger(path: Path) -> List[Dict[str, Any]]:
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as exc:
        logger.warning("user data: %s unreadable (%s); left as it is", path, exc)
        raise
    return [entry for entry in entries if isinstance(entry, dict) and entry.get("username")]


def _write_ledger(path: Path, entries: List[Dict[str, Any]]) -> None:
    if not entries:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _write_ledger_entry(data_dir: Optional[Path], username: str, session_ids: List[str],
                        done: List[str]) -> None:
    """A second removal before the app's next start finds fewer sessions, or none: what an entry already names
    stays named, and a plugin is done only if it was done both times."""
    path = _ledger_path(data_dir)
    with FileLock(str(path) + ".lock", timeout=30):
        entries = _read_ledger(path)
        for earlier in entries:
            if earlier["username"].casefold() == username.casefold():
                session_ids = list(dict.fromkeys([*(earlier.get("session_ids") or []), *session_ids]))
                done = [name for name in done if name in (earlier.get("done") or [])]
        entries = [entry for entry in entries if entry["username"].casefold() != username.casefold()] + [{
            "username": username,
            "session_ids": session_ids,
            "removed_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "done": done,
        }]
        _write_ledger(path, entries)


def pending_removals(data_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """The ledger's entries: users whose plugin data is still to be removed."""
    try:
        return _read_ledger(_ledger_path(data_dir))
    except (OSError, ValueError):
        return []


def _account_gone(username: str) -> bool:
    """Whether the account was deleted: what is younger than its removal is then its own too (a run the CLI
    could not stop), as nobody else gets the name before the removal is finished. Not where that is unknown,
    nor for the names that work without an account."""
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
    """The app, once its plugins are built: every holder removes what the ledger still names. An entry
    every registered holder has done goes. The number of entries finished."""
    path = _ledger_path(data_dir)
    if not path.exists():
        return 0
    holders = user_data_holders()
    with FileLock(str(path) + ".lock", timeout=30):
        try:
            entries = _read_ledger(path)
        except (OSError, ValueError):
            return 0
        left: List[Dict[str, Any]] = []
        finished = 0
        for entry in entries:
            removal = Removal(username=entry["username"], session_ids=list(entry.get("session_ids") or []))
            done = set(entry.get("done") or [])
            try:
                before = datetime.fromisoformat(entry["removed_at"]).timestamp()
            except (KeyError, TypeError, ValueError):
                logger.warning("user data of %s: no time of removal in %s; left as it is", removal.username, path)
                left.append(entry)
                continue
            gone = _account_gone(removal.username)
            await _ask_holders(removal, holders, skip=done, before=None if gone else before)
            done |= set(removal.plugins)
            if set(holders) - done:
                left.append({**entry, "done": sorted(done)})
            else:
                finished += 1
                logger.info("user data of %s: the plugins removed theirs (%s)", removal.username,
                            removal.summary())
        _write_ledger(path, left)
    return finished


# -- export ----------------------------------------------------------------------------------------

_EXPORT_README = """Everything kept for {username}, as of {at} (UTC).

account.json      the account, without its password, and its settings
sessions/         the sessions as they are recorded (JSON); beside each with messages its markdown transcript.
                  .backup_<id>_<time>.json are copies kept from sessions deleted lately.
archive/          archived sessions: one zip per conversation, its sessions inside as JSON
files/            files agents handed over, by session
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
    plugins: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


def _export_files(zip_file: zipfile.ZipFile, folder: Path, prefix: str) -> int:
    written = 0
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix in (".lock", ".tmp"):
            continue
        zip_file.write(path, f"{prefix}/{path.relative_to(folder).as_posix()}")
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
                  plugin_parts: Dict[str, Dict[str, Any]]) -> None:
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        zip_file.writestr("account.json", json.dumps(account, ensure_ascii=False, indent=2, default=str))
        for user_dir in places["sessions"]:
            export.sessions += _export_files(zip_file, user_dir, "sessions")
            for path in sorted(user_dir.glob("*.json")):
                if path.name.startswith(".") or path.name == MAIN_INDEX or path.name.startswith(SUBS_PREFIX):
                    continue
                try:
                    markdown = _transcript(path)
                except Exception as exc:  # noqa: BLE001 - the JSON is in the zip all the same
                    export.errors.append(f"sessions/{path.stem}.md: {exc}")
                    continue
                if markdown:
                    zip_file.writestr(f"sessions/{path.stem}.md", markdown)
                    export.transcripts += 1
        for archive_dir in places["archive"]:
            export.archive_files += _export_files(zip_file, archive_dir, "archive")
        for files_dir in places["files"]:
            export.handed_files += _export_files(zip_file, files_dir, "files")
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
) -> Export:
    """Write everything kept under ``username`` into ``target`` as one zip (see the module): for the user
    themselves -- the caller has made sure it is they who asks. ``account`` is what the zip says of the
    account (no password). Never raises for a part it could not export: that is in ``errors`` and in the
    zip's README."""
    root = _sessions_root(sessions_root)
    places = _places(username, root, _archive_root(root, archive_root))
    export = Export(username=username)

    session_ids: List[str] = []
    for user_dir in places["sessions"]:
        session_ids += _live_sessions(user_dir)[0]
    for archive_dir in places["archive"]:
        session_ids += _archived_sessions(archive_dir)
    session_ids = list(dict.fromkeys(session_ids))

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
        except Exception as exc:  # noqa: BLE001 - one plugin must not keep the rest from the user
            logger.warning("export of %s: plugin %s failed (%s)", username, name, exc, exc_info=True)
            export.errors.append(f"plugin {name}: {exc}")

    await asyncio.to_thread(_write_export, target, export, account, places, plugin_parts)
    logger.info("user data of %s exported: %d sessions, %d archive files, %d handed-over files, plugins %s",
                username, export.sessions, export.archive_files, export.handed_files, export.plugins or "-")
    return export
