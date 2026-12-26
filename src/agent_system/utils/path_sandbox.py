"""The boundary for paths: the folders a plugin may use a path of the model in, and the installation's private files,
which no plugin path reaches.

No roots means nothing is allowed, never everything. A path is made canonical first and compared second: for
``a/link/..`` the system lands in the parent of the link's target, not in the lexical parent -- so ``..`` needs no ban
of its own, ``data/../data/x`` is the file that was named. The base of relative paths is captured once: a ``chdir`` at
runtime must not move the boundary.
"""
from __future__ import annotations

import functools
import json
import logging
import ntpath
import os
import re
import shutil
import stat
import sys
import time
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path, PureWindowsPath
from typing import Any, Awaitable, Callable, Generic, Iterable, TypeVar

from agent_system.paths import PROJECT_ROOT, _names_data, data_path, resolve_data_path
from agent_system.utils.params import as_list, as_restriction

logger = logging.getLogger(__name__)

#: The installation's private files. A root on the repository (".") or above it would otherwise hand them out:
#:   config/*.env*              the secrets (local.env, secrets.env), their backups and temp files (credential_name)
#:   .env*                      in the installation's own folder: docker compose's and direnv's
#:   paths.secrets_file         the installation's own secrets file outside the checkout (private_files)
#:   data/users.db              the user store (password hashes), with its -wal/-shm/-journal
#:                              -- or wherever auth keeps it
#:   data/sessions/             every user's conversations (AGENT_SESSION_STORAGE_PATH when set)
#:   data/session_archive/      the same, archived (beside the sessions)
#:   data/session_files/        what agents handed to a person in a session (beside the sessions)
#:   data/message_debugger/     every LLM request and answer of every user
#:   data/run_events/           what every run was asked and answered, in short
#:   data/file_checkpoints/     what files held before a run changed them (beside the sessions)
#:   data/mcp_client/oauth/     the sign-ins at remote MCP servers
#:   data/coding_cli/agy_home/  the home of a coding CLI: its sign-in and conversations
SECRETS_DIR = PROJECT_ROOT / "config"
USERS_DB = Path("users.db")
SESSIONS_DIR = Path("sessions")
ARCHIVE_DIR = Path("session_archive")
SESSION_FILES_DIR = Path("session_files")
CHECKPOINTS_DIR = Path("file_checkpoints")
DEBUGGER_DIR = Path("message_debugger")
_DB_COMPANIONS = ("", "-wal", "-shm", "-journal")
#: Private folders of plugins and of the core that have no setting of their own.
_MORE_IN_DATA = (Path("run_events"), Path("mcp_client", "oauth"))
#: The private places of a process that started this one with another data directory (hand_on_places).
HANDED_ON_ENV = "HIVE_PRIVATE_PLACES"
_TEMPLATES = (".example", ".sample", ".template", ".dist")
_CREDENTIALS = re.compile(r"\.env(?!ironment)")  # not prod.environments.yaml


def credential_name(name: str) -> bool:
    """Whether a file of this name in config/ holds credentials: local.env, but also local.env.bak, local.env~ and
    the atomic writer's .local.env.<hex>.tmp. Not a template (secrets.env.example)."""
    name = name.lower()
    return _CREDENTIALS.search(name) is not None and not name.endswith(_TEMPLATES)


#: Reparse points that lead elsewhere: a symlink, and a junction -- which ``is_symlink()`` does not report
#: (``is_junction`` needs Python 3.12).
_LINK_TAGS = frozenset(getattr(stat, name) for name in ("IO_REPARSE_TAG_SYMLINK", "IO_REPARSE_TAG_MOUNT_POINT")
                       if hasattr(stat, name))


#: First-observed canonical target for each configured private path. If a symlink along a private
#: path is later replaced (e.g. ``rm data && mkdir data``), the original real target stays private.
_first_files: dict[str, str] = {}
_first_folders: dict[str, str] = {}
_first_secret_links: dict[str, tuple[str, ...]] = {}


def _clear_windows_readonly(path: str) -> None:
    """Clear FILE_ATTRIBUTE_READONLY on *path* itself without following reparse points (Windows)."""
    if os.name != "nt":
        return
    import ctypes
    k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    attrs = k32.GetFileAttributesW(path)
    if attrs != 0xFFFFFFFF and (attrs & 0x1):
        k32.SetFileAttributesW(path, attrs & ~0x1)


def _verbatim_path(path: Path | str) -> str:
    text = os.path.abspath(str(path))
    if os.name != "nt" or text.startswith("\\\\?\\"):
        return text
    return f"\\\\?\\UNC{text[1:]}" if text.startswith("\\\\") else f"\\\\?\\{text}"


def _remove_link(path: str) -> None:
    """Remove a symlink or NTFS junction without following it or descending into its target."""
    if os.name != "nt":
        os.unlink(path)
        return
    try:
        os.rmdir(path)
    except (NotADirectoryError, PermissionError, OSError):
        _clear_windows_readonly(path)
        try:
            os.rmdir(path)
        except OSError:
            os.unlink(path)


#: ERROR_SHARING_VIOLATION: another program has it open.
_IN_USE = 32


def _remove_windows_tree(top: str, remove: Callable[[str], None], failed: Callable[[OSError], None]) -> None:
    """Hand every entry below *top*, then *top*, to *remove*; a folder another program will not let go of, to
    *failed*. Each folder is held open while it is emptied: without
    write or delete sharing nobody can move it away or make it a junction (shutil.rmtree lists by path, and follows)."""
    import _winapi

    held: list[tuple[str, int, list[str]]] = []
    patience = 2.0   # seconds, for the whole tree

    def hold(folder: str) -> int:
        nonlocal patience
        while True:
            try:   # FILE_LIST_DIRECTORY, FILE_SHARE_READ, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | _OPEN_REPARSE_POINT
                return _winapi.CreateFile(folder, 0x1, 0x1, 0, 3, 0x02000000 | 0x00200000, 0)
            except OSError as error:
                if error.winerror != _IN_USE or patience <= 0:
                    raise
            patience -= 0.05
            time.sleep(0.05)

    def enter(folder: str) -> None:
        handle = hold(folder)
        try:
            held.append((folder, handle, [] if is_link(folder) else os.listdir(folder)))
        except BaseException:
            _winapi.CloseHandle(handle)
            raise

    waiting: str | None = top
    try:
        while waiting is not None or held:
            if waiting is not None:
                entry, waiting = waiting, None
                if os.path.isdir(entry) and not is_link(entry):
                    try:
                        enter(entry)
                        continue
                    except OSError as error:
                        if error.winerror == _IN_USE:
                            failed(error)
                            continue
                        # gone, or not to be listed: removing it says which
                remove(entry)
            elif held[-1][2]:
                waiting = os.path.join(held[-1][0], held[-1][2].pop())
            else:
                folder, handle, _names = held.pop()
                _winapi.CloseHandle(handle)
                remove(folder)
    finally:
        for _folder, handle, _names in held:
            _winapi.CloseHandle(handle)


def remove_tree_no_follow(path: Path | str, *, ignore_errors: bool = False) -> None:
    """Delete *path* and everything inside it without ever following symlinks or NTFS junctions.

    Handles read-only files/junctions and long paths (``\\\\?\\``) safely on Windows and POSIX.
    """
    target = _verbatim_path(path)
    retried: set[str] = set()

    def again(function: Callable[..., object], failed: str | bytes, error: BaseException) -> None:
        if isinstance(error, FileNotFoundError):
            return
        name = os.fsdecode(failed)
        try:
            if name in retried or not isinstance(error, OSError):
                raise error
            retried.add(name)
            if os.name != "nt":   # a folder closed to its owner: this one, or the one the entry lies in
                for folder in (os.path.dirname(name), name):
                    if _within(folder, target) and os.path.isdir(folder) and not is_link(folder):
                        os.chmod(folder, 0o700)
            if is_link(name):
                _remove_link(name)
            elif os.name == "nt":
                _clear_windows_readonly(name)
                (os.rmdir if os.path.isdir(name) else os.unlink)(name)   # rmdir: of a junction only the junction
            elif os.path.isdir(name):
                shutil.rmtree(name, onexc=again)
            else:
                os.unlink(name)
        except FileNotFoundError:   # gone meanwhile
            return
        except OSError:
            if not ignore_errors:
                raise

    def remove(name: str) -> None:
        try:
            (os.rmdir if os.path.isdir(name) or is_link(name) else os.unlink)(name)
        except OSError as error:
            again(os.unlink, name, error)

    def failed(error: OSError) -> None:
        if not ignore_errors:
            raise error

    if is_link(target):
        try:
            _remove_link(target)
        except OSError:
            if not ignore_errors:
                raise
    elif os.path.isdir(target) and os.name == "nt":
        _remove_windows_tree(target, remove, failed)
    elif os.path.isdir(target):
        shutil.rmtree(target, onexc=again)   # by descriptor: what is swapped for a link meanwhile is not followed
    elif os.path.lexists(target):
        try:
            os.unlink(target)
        except OSError as error:
            again(os.unlink, target, error)


def is_link(path: Path | str | os.DirEntry[str]) -> bool:
    """Whether ``path`` itself is a symlink or a junction; False when it is not there."""
    try:  # Windows answers for an entry of a listing from the listing
        info = path.stat(follow_symlinks=False) if isinstance(path, os.DirEntry) else os.lstat(path)
    except (OSError, ValueError):
        return False
    return stat.S_ISLNK(info.st_mode) or getattr(info, "st_reparse_tag", 0) in _LINK_TAGS


def links_on(path: Path | str) -> list[Path]:
    """Every link followed on the way to *path*, each where it really lies (its folder resolved) -- the links of a
    link's target included. Who may write such a folder decides where *path* leads."""
    named = Path(os.path.abspath(path)) if not Path(path).is_absolute() else Path(path)
    at, rest = Path(named.anchor), list(named.parts[1:])
    found: list[Path] = []
    while rest:
        part = rest.pop(0)
        if part == "..":
            at = at.parent
            continue
        here = at / part
        if not is_link(here):
            at = here
            continue
        if len(found) == 40:  # the kernel's own limit: a loop
            break
        found.append(here)
        target = Path(os.readlink(here).removeprefix("\\\\?\\"))  # a junction's target carries the prefix
        if target.is_absolute():
            at = Path(target.anchor)
            rest[:0] = target.parts[1:]
        else:
            rest[:0] = target.parts
    return found


def data_dir_of(roots: Iterable[Path]) -> Path | None:
    """The data directory, where it really lies, if one of *roots* (resolved) holds the whole installation: who is
    given the installation is given its data, also where ``data`` is a link or ``paths.data_dir`` names another
    disk. None otherwise, or where there is none yet."""
    if not any(root == PROJECT_ROOT or root in PROJECT_ROOT.parents for root in roots):
        return None
    data = Path(os.path.realpath(PROJECT_ROOT / data_path()))
    return data if data.is_dir() else None


def changeable_link(written: Path | str, writable: Iterable[Path]) -> Path | None:
    """The first link on the way to *written* that lies in one of the *writable* folders (resolved): whoever works
    there could turn it, and after the next start the permission would hold for a place of their choice."""
    folders = tuple(writable)
    return next((link for link in links_on(written)
                 if any(link.parent == f or f in link.parent.parents for f in folders)), None)


def _canonical(path: Path | str) -> str | None:
    try:
        return os.path.normcase(str(Path(path).resolve()))
    except (OSError, ValueError):
        return None


def _within(path: str, folder: str) -> bool:
    try:
        return os.path.commonpath([path, folder]) == folder
    except ValueError:  # another drive
        return False


def _user_store() -> Path:
    """The user store this process opened, else the one its configuration names (auth.database_path)."""
    from agent_system.auth import database  # the auth package is imported lazily throughout the tools
    from agent_system.config import environment

    if database._db is not None:
        return Path(database._db.db_path)
    return PROJECT_ROOT / database.user_db_path(environment.user_store or None)


def private_places() -> tuple[Path, Path, tuple[Path, ...]]:
    """(secrets directory, user store, the private directories) -- read at each
    call: the data directory, the session store and the user store's place are
    configurable. A message_debugger db_path set outside its folder is not known
    here (its config lives with the plugin)."""
    from agent_system.config import environment

    data = PROJECT_ROOT / data_path()
    sessions = Path(os.getenv("AGENT_SESSION_STORAGE_PATH") or data / SESSIONS_DIR)
    folders = tuple(home / name for home in (sessions.parent, data)
                    for name in (ARCHIVE_DIR, SESSION_FILES_DIR, CHECKPOINTS_DIR))
    folders += (sessions, data / SESSIONS_DIR, data / DEBUGGER_DIR, *(data / name for name in _MORE_IN_DATA))
    if environment.session_archive:
        folders += (PROJECT_ROOT / resolve_data_path(environment.session_archive),)
    coding_cli = os.path.expanduser(os.getenv("CODING_CLI_DATA_ROOT", "").strip()) or data / "coding_cli"
    folders += (PROJECT_ROOT / coding_cli / "agy_home", *handed_on_places()[0])
    if os.name == "nt":  # the passwords of the Windows sandbox's accounts, which the server's user can read
        from agent_system.utils.windows_sandbox import keys_dir
        keys = keys_dir()
        # os.path, not Path.is_dir: that raises for a user whom the state directory is closed to
        folders += (keys,) if os.path.isdir(keys) else ()  # only where it was set up
    return SECRETS_DIR, _user_store(), tuple(dict.fromkeys(folders))


def private_files() -> tuple[Path, ...]:
    """The secrets files outside config/ this process was told of (``paths.secrets_file``, those beside a master
    config kept elsewhere) -- private as long as it runs, since it holds their values -- and those handed on."""
    from agent_system.config import environment  # lazily, as the auth package above

    return tuple(dict.fromkeys((*environment.named_secrets_files(), *environment.other_secrets_files(),
                                *handed_on_places()[1])))


def _copy_of(name: str, private: str) -> bool:
    """Whether a file of this *name* beside the credential file *private* is a backup or a temp file of it."""
    return credential_name(private) and private.lower() in name.lower() and credential_name(name)


def _names_in(folder: Path) -> list[str]:
    try:
        return os.listdir(folder)
    except (FileNotFoundError, NotADirectoryError):
        return []


def copies_beside(file: Path) -> tuple[Path, ...]:
    """The backups and temp files of the credential file *file* that are there now. Raises where its folder does not
    list."""
    names = _names_in(file.parent) if credential_name(file.name) else []
    return tuple(file.parent / name for name in sorted(names) if name != file.name and _copy_of(name, file.name))


def installation_env_files() -> tuple[Path, ...]:
    """The ``.env``, ``.envrc`` and their kin in the installation's own folder that are there now. Raises where it
    does not list."""
    return tuple(PROJECT_ROOT / name for name in sorted(_names_in(PROJECT_ROOT))
                 if _installation_env(name) and (PROJECT_ROOT / name).is_file())


def _installation_env(name: str) -> bool:
    return name.lower().startswith(".env") and credential_name(name)


def hand_on_places() -> str:
    """This process's private places for HANDED_ON_ENV of a process that gets another data directory: there they
    would be ordinary files, and an agent in it could read the installation's users and conversations."""
    _, users_db, folders = private_places()
    files = (*(f"{users_db}{suffix}" for suffix in _DB_COMPANIONS), *private_files())
    return json.dumps([[os.path.abspath(p) for p in folders], [os.path.abspath(p) for p in files]])


def handed_on_places() -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """(folders, files) from HANDED_ON_ENV; both empty where nothing was handed on."""
    return _parsed_places(os.environ.get(HANDED_ON_ENV, ""))


@functools.lru_cache(maxsize=2)
def _parsed_places(text: str) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    if not text:
        return (), ()
    folders, files = json.loads(text)  # raises where it is damaged: better no command than an open store
    return tuple(map(Path, folders)), tuple(map(Path, files))


def _user_stores(users_db: Path | None = None) -> tuple[Path, ...]:
    """The configured user store plus any canonical path latched when the store was opened."""
    from agent_system.auth import database

    primary = private_places()[1] if users_db is None else users_db
    extra = getattr(database._db, "_canonical_path", None) if database._db is not None else None
    if extra is not None and str(extra) != str(primary):
        return (primary, Path(extra))
    return (primary,)


def _latched_folder(place: Path) -> tuple[str, ...]:
    canon = _canonical(place)
    if not canon:
        return ()
    first = _first_folders.setdefault(str(place), canon)
    return (canon,) if first == canon else (canon, first)


def _latched_file(place: Path) -> tuple[str, ...]:
    canon = _canonical(place)
    if not canon:
        return ()
    first = _first_files.setdefault(str(place), canon)
    return (canon,) if first == canon else (canon, first)


def _latched_secret_links(secrets: Path) -> tuple[str, ...]:
    """Where the credential links in *secrets* lead: now, and at the first look. Only the first is kept -- a command may
    make up any number of them, each closing a folder until the restart."""
    key = str(secrets)
    current: list[str] = []
    try:
        names = _names_in(secrets)
    except OSError:   # not listable at the moment: no reason to fail every check of an unrelated path
        return _first_secret_links.get(key, ())
    for name in names:
        entry = secrets / name
        if credential_name(name) and is_link(entry):
            if canon := _canonical(entry):
                current.append(canon)
    first = _first_secret_links.setdefault(key, tuple(current))
    return tuple(dict.fromkeys((*first, *current)))


def private_names() -> frozenset[str]:
    """The names the private places go by, as configured and as resolved, for might_be_private: worked out once per
    state of the settings they come from, and read once per walk -- looking whether those changed costs more than
    the rest of the check."""
    from agent_system.auth import database
    from agent_system.config import environment

    base = _names_for((PROJECT_ROOT, str(data_path()), os.environ.get("AGENT_SESSION_STORAGE_PATH"),
                       os.environ.get("CODING_CLI_DATA_ROOT"), os.environ.get(HANDED_ON_ENV),
                       getattr(database._db, "db_path", None), getattr(database._db, "_canonical_path", None),
                       environment.user_store, environment.session_archive,
                       tuple(environment._named_files), tuple(environment._other_files)))
    secrets, users_db, folders = private_places()
    latched: list[str] = []
    for place in (secrets, *folders):
        if target := _first_folders.get(str(place)):
            latched.append(os.path.basename(target).lower())
    for place in (*_user_stores(users_db), *private_files()):
        if target := _first_files.get(str(place)):
            latched.append(os.path.basename(target).lower())
            for suffix in _DB_COMPANIONS:
                latched.append(os.path.basename(target + suffix).lower())
    for target in _latched_secret_links(secrets):
        latched.append(os.path.basename(target).lower())
    return base | frozenset(latched) if latched else base


@functools.lru_cache(maxsize=8)
def _names_for(settings: tuple[object, ...]) -> frozenset[str]:
    _, users_db, folders = private_places()
    stores_list = list(_user_stores())
    places = [str(place) for place in (*folders, *private_files(), *stores_list)]
    stores = [s for u in stores_list for s in (str(u), _canonical(u) or str(u))]  # one auth keeps under a name of its own
    return frozenset(os.path.basename(p).lower() for p in (
        *places, *(_canonical(p) or p for p in places), *(s + suffix for s in stores for suffix in _DB_COMPANIONS)))


def _private_files() -> tuple[str, ...]:
    """private_files, canonical (including first-observed symlink targets)."""
    secrets = private_places()[0]
    found: list[str] = []
    for f in private_files():
        found.extend(_latched_file(f))
    found.extend(_latched_secret_links(secrets))
    return tuple(dict.fromkeys(found))


def _private_user_stores() -> tuple[str, ...]:
    found: list[str] = []
    for store in _user_stores():
        found.extend(_latched_file(store))
    return tuple(dict.fromkeys(found))


def _private_places() -> tuple[str, str, tuple[str, ...]]:
    """private_places, canonical (including first-observed canonical targets if a symlink was replaced)."""
    secrets, users_db, folders = private_places()
    secret_targets = _latched_folder(secrets)
    canon_secrets = secret_targets[0] if secret_targets else ""
    canon_users = (_latched_file(users_db) or ("",))[0]
    all_folders: list[str] = []
    if len(secret_targets) > 1:
        # Replaced secrets directory: protect the original canonical folder wholesale.
        all_folders.extend(secret_targets[1:])
    for f in folders:
        all_folders.extend(_latched_folder(f))
    return canon_secrets, canon_users, tuple(dict.fromkeys(all_folders))


def private_folders() -> tuple[str, ...]:
    """The private directories (private_places), canonical: read once for a whole listing, compared with
    os.path.normcase of a path that is canonical already."""
    return _private_places()[2]


def might_be_private(name: str, private: frozenset[str] | None = None) -> bool:
    """A cheap test on one name of a directory walk: only these can be private,
    so only these are resolved (is_secret). *private*: the walk's private_names."""
    name = _bare(name.lower())
    return ".env" in name or name in (private_names() if private is None else private)


def _bare(part: str) -> str:
    """A part of a path as Windows opens it: ``local.env.``, ``local.env `` and ``local.env::$DATA`` are local.env."""
    return part.split(":", 1)[0].rstrip(" .")


def _folded(path: str) -> str:
    """``path`` as macOS compares it: APFS and HFS+ are case-insensitive by default, while
    ``resolve()`` keeps the case that was typed and ``normcase`` leaves it alone there --
    ``CONFIG/Local.ENV`` opens config/local.env."""
    return path.casefold() if sys.platform == "darwin" else path


def is_secret(path: Path | str) -> bool:
    """Whether ``path`` is one of the installation's private files (above) or
    lies in one of the private directories.

    Judged on the canonical path, so a symlink, ``..`` or an 8.3 short name
    pointing at one counts. Resolving also cleans the parts of a Windows path
    that are there; ``_bare`` those that are not (``session_archive./x``).
    """
    full = _canonical(path)
    if full is None:
        return False
    drive, below = os.path.splitdrive(_folded(full))
    parts = below.split(os.sep)
    first = 1 if os.name == "nt" else len(parts) - 1
    parent, name = os.path.split(drive + os.sep.join([*parts[:first], *map(_bare, parts[first:])]))
    secrets, _, folders = _private_places()
    secrets, folders = _folded(secrets), tuple(map(_folded, folders))
    user_stores = tuple(map(_folded, _private_user_stores()))
    cleaned = os.path.join(parent, name)
    return ((parent == secrets and credential_name(name))
            or (_installation_env(name) and parent == _folded(_canonical(PROJECT_ROOT) or "")
                and not os.path.isdir(cleaned))  # a virtual environment may be called .env
            or any(cleaned == store + suffix for store in user_stores for suffix in _DB_COMPANIONS)
            or any(cleaned == file or (parent == os.path.dirname(file) and _copy_of(name, os.path.basename(file)))
                   for file in map(_folded, _private_files()))
            or any(_within(cleaned, folder) for folder in folders))


def holds_secrets(directory: Path | str) -> bool:
    """Whether deleting, moving or copying ``directory`` would take a private
    file along: it is one of their directories or an ancestor of one."""
    full = _canonical(directory)
    if full is None:
        return False
    secrets, _, folders = _private_places()
    user_stores = _private_user_stores()
    return any(_within(_folded(place), _folded(full))
               for place in (secrets, *(os.path.dirname(s) for s in user_stores), *folders,
                             *(os.path.dirname(file) for file in _private_files())))


def is_way_to_secrets(entry: Path | str) -> bool:
    """Whether *entry* is, or holds, a link one of the private places is reached over (``data`` leading to another
    disk). Renamed or deleted, the place is looked for where it no longer is, and what the link led to is no longer
    known as private."""
    secrets, users_db, folders = private_places()
    links = [link for place in (secrets, users_db, *folders, *private_files()) for link in links_on(place)]
    if is_link(entry):   # compared as the entry it is: its name may be the 8.3 one, and resolved it is its target
        own = os.lstat(entry)
        return any(os.path.samestat(own, os.lstat(link)) for link in links)
    full = _canonical(entry)
    return full is not None and any(_within(_folded(_canonical(link.parent) or ""), _folded(full)) for link in links)


def remote_outside(path: str, base: Path, roots: Iterable[Path]) -> bool:
    """Whether ``path`` names a host or a device (``\\\\host\\share``, ``//host/share``,
    ``\\\\?\\...``, ``\\\\.\\...``) that lies in no root -- judged on the text alone.

    Resolving opens it: Windows connects to the host and signs in with the user's NTLM credentials before
    containment could refuse the path. ``abspath`` and ``commonpath`` only compute. A share that is itself a root is
    allowed.
    """
    # \??\ is the NT object namespace: no drive to pathlib, yet \??\UNC\host\share reaches the host too
    if path.replace("/", "\\").startswith("\\??\\"):
        return True
    drive = PureWindowsPath(path).drive
    if not drive.startswith("\\\\"):
        return False
    target = ntpath.normcase(ntpath.abspath(ntpath.join(str(base), path)))
    for root in roots:
        # A UNC/device path can only lie inside a root on the same UNC share/device -- never inside a local
        # drive or POSIX "/" (posixpath.commonpath(["//host/share/x", "/"]) == "/").
        if PureWindowsPath(str(root)).drive.lower() != drive.lower():
            continue
        folder = ntpath.normcase(ntpath.normpath(str(root)))
        try:
            if ntpath.commonpath([target, folder]) == folder:
                return False
        except ValueError:  # another drive or host
            continue
    return True


class PathSandboxDenied(Exception):
    """The path lies outside the allowed roots — or may not be written."""


def folder_list(value: object, key: str) -> list[str] | None:
    """The folders a configuration lists under *key*, one may stand there bare; None where the key is not set.

    Blank entries are kept: where an empty list means "everything", dropping one would open what was to be limited.
    A key that opens what it lists reads opened_folders.

    Raises:
        ValueError: anything else than folders, naming *key* and what to write.
    """
    if value is None:
        return None
    entries = as_list(value)
    if not all(isinstance(entry, (str, Path)) for entry in entries):
        raise ValueError(f"{key} must be a list of folders (one '- folder' per line), not {value!r}")
    return [str(entry) for entry in entries]


def opened_folders(value: object, key: str) -> list[str] | None:
    """folder_list for a key that opens what it lists. A blank entry opens nothing: pathlib reads ``""`` as ``.``, so
    a ``${VAR}`` nobody set would open the whole base."""
    listed = folder_list(value, key)
    if listed is None:
        return None
    named = [entry for entry in listed if entry.strip()]
    if len(named) < len(listed):
        logger.warning("%s: blank entry ignored", key)
    return named


#: The names Windows opens as a device in whatever folder they stand: which of them still are depends on its version.
_DEVICE_NAMES = frozenset({"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
                           *(port + number for port in ("COM", "LPT") for number in "123456789¹²³")})


def is_device_name(name: str) -> bool:
    """Whether Windows may read *name*, one part of a path, as a device: an extension, a stream and spaces before
    them do not count (``nul.txt``, ``CON .wav``)."""
    return name.split(":", 1)[0].split(".", 1)[0].rstrip(" ").upper() in _DEVICE_NAMES


def opens_device(path: Path) -> bool:
    """Whether Windows opens *path* as a device instead of a file. Windows 11 keeps most of the names as ordinary
    files: one that is there is no device."""
    if os.name != "nt":
        return False
    at = Path(path.anchor)
    for part in path.parts[1 if path.anchor else 0:]:
        at /= part
        if is_device_name(part) and not (os.path.isfile(at) or os.path.isdir(at)):
            return True
    return False


def refuse_untouchable(full: Path, named: object, *, write: bool) -> None:
    """Refuse what no folder of a configuration opens, whichever it is: the installation's private files, and on
    Windows what is no file of that folder -- a device, and for a write a stream. There a write reports success and
    the folder shows no file.

    Args:
        full: the resolved path.
        named: the path as the caller wrote it, for the message.
    """
    if is_secret(full):
        logger.warning("PathSandbox rejected a private file: %r", named)
        raise PathSandboxDenied(f"Access to the installation's private files (secrets, user store, sessions) is refused: {named}")
    if opens_device(full):
        raise PathSandboxDenied(f"Refusing a reserved Windows device name: {named}")
    if write and os.name == "nt" and any(":" in part for part in full.parts[1:]):
        raise PathSandboxDenied(f"Refusing to write a data stream (a name with ':'), which no folder shows as a file: {named}")


@dataclass(frozen=True)
class PathSandbox:
    """Allowed roots plus the base that relative paths count against.

    Args:
        roots: canonicalized absolute directories. EMPTY means nothing allowed.
        base: what a relative input path is resolved against.
        read_only: when True, every call with ``write=True`` is refused.
        data_base: what a relative ``data/...`` counts against while no data
            directory is configured; None means ``base``. Set when ``base`` is
            the person's directory, not the installation's: ``data/...`` stays
            the installation's, as every other tool reads it.
    """

    roots: tuple[Path, ...]
    base: Path
    read_only: bool = False
    data_base: Path | None = None
    relocate_data: bool = True

    @classmethod
    def from_config(
        cls,
        allowed_directories: str | Iterable[str] | None,
        *,
        base: Path | str,
        read_only: bool = False,
        data_base: Path | str | None = None,
    ) -> "PathSandbox":
        """Build from plugin configuration.

        Relative entries in ``allowed_directories`` count against ``base``, so
        ``- data`` names the same root in every configuration regardless of
        where the process was started.
        """
        named = opened_folders(allowed_directories, "allowed_directories") or []
        sandbox = cls(roots=(), base=Path(base).resolve(), read_only=read_only,
                      data_base=Path(data_base).resolve() if data_base is not None else None)
        # A data/... root lands where a data/... request does: a root left behind would deny every one.
        roots = tuple(sandbox._joined(Path(entry)).resolve() for entry in named)
        if not roots:
            logger.warning(
                "PathSandbox has no allowed directories — every path will be "
                "refused (fail closed)")
        return replace(sandbox, roots=roots)

    def _data_anchor(self) -> Path:
        """Where a relative ``data/...`` lands: the data directory."""
        return (self.data_base if self.data_base is not None else self.base) / data_path()

    def _joined(self, named: Path) -> Path:
        """``named`` made absolute, not yet resolved: ``data/...`` in the data directory (when ``relocate_data`` is
        on), the rest on the base."""
        if not self.relocate_data:
            return named if named.is_absolute() else self.base / named
        names_data = _names_data(str(named))
        moved = resolve_data_path(named)
        if moved.is_absolute():
            return moved
        anchor = self.data_base if names_data and self.data_base is not None else self.base
        return anchor / moved

    def resolve(self, path: str, *, write: bool = False, allow_imagined_root: bool = True) -> Path:
        """Canonicalize the path and return it if it lies inside.

        Raises:
            PathSandboxDenied: outside every root, unusable path, or a write
                attempt against a read-only sandbox.
        """
        if write and self.read_only:
            raise PathSandboxDenied(
                f"Sandbox is read-only, refusing to write: {path}")

        if isinstance(path, str) and remote_outside(path, self.base, self.roots):
            logger.warning("PathSandbox rejected a host or device path: %r", path)
            raise PathSandboxDenied(
                f"Path is outside the allowed directories: {path}. "
                f"Allowed: {self.describe_roots()}")
        # Path.resolve() raises on a null byte up to Python 3.12 only; 3.14 returns the path as it is.
        if "\x00" in str(path):
            raise PathSandboxDenied(f"Path contains a null byte: {path!r}")
        try:
            candidate = Path(path)
            # A leading "~" means the home directory, and resolve() keeps it as a folder of that name: below a root
            # the write would land inside, report success, and nobody finds the file. ``~lock.db`` is refused with
            # it, because ``~user`` looks the same; further along the path a "~" is an ordinary character.
            if candidate.parts and candidate.parts[0].startswith("~"):
                raise PathSandboxDenied(
                    f"Path starts with '~', which is not expanded here and "
                    f"would create a directory literally named '~': {path}. "
                    f"Use an explicit path under: {self.describe_roots()}")
            # A relative data/... names the data directory, wherever it is configured (agent_system/paths.py):
            # prompts and skills brief the model with those paths.
            full = self._joined(candidate).resolve()
        except (OSError, ValueError) as exc:  # an over-long path on Windows
            raise PathSandboxDenied(f"Path cannot be resolved: {path} ({exc})") from exc

        if not self._inside(full):
            behind = self._behind_an_imagined_root(Path(path)) if allow_imagined_root else None
            if behind is None or write:
                logger.warning("PathSandbox rejected out-of-root path: %r", path)
                # The read of the same path went through: say how to write it.
                hint = f". Write it as {self._as_named(behind)}" if behind is not None else ""
                raise PathSandboxDenied(
                    f"Path is outside the allowed directories: {path}. "
                    f"Allowed: {self.describe_roots()}{hint}")
            logger.info("PathSandbox read %r from the base, as %s", path, behind)
            full = behind  # read from the base: still never a private file

        refuse_untouchable(full, path, write=write)
        return full

    def _inside(self, full: Path) -> bool:
        return any(full == root or root in full.parents for root in self.roots)

    def _behind_an_imagined_root(self, named: Path) -> Path | None:
        """An absolute *named* that cannot exist here, read from the base past its leading folders; or None.

        Models put the root of a sandbox they imagine (``/workspace``, ``/home/user``) before a path that is right
        relative to the project. Folders are dropped from the first one that does not exist on: the path as written
        names nothing on this machine. The caller does this for reads only -- a write behind ``/tmp/build/src/...``
        would land on the project's own ``src``. The rest must name a root that is not the base or above it: there
        every rest lands inside, ``/tmp/x.txt`` as ``./x.txt``.
        """
        if not named.anchor or named.drive:
            return None             # relative; or a drive or share, a real place whatever is behind it
        parts = named.parts[1:]
        for cut in range(1, len(parts)):
            try:
                if Path(named.anchor, *parts[:cut]).exists():
                    continue
                full = self._joined(Path(*parts[cut:])).resolve()
            except (OSError, ValueError):
                return None         # too long, not allowed to look: refused as before
            if any((full == root or root in full.parents)
                   and not (root == self.base or root in self.base.parents) for root in self.roots):
                return full
        return None

    def describe_roots(self) -> str:
        """The roots as the model sees them in a refusal: as a relative path names them where one does (``data/...``,
        or below the base). The absolute form teaches it to write absolute paths, which no prompt can name for every
        machine."""
        return ", ".join(self._as_named(r) for r in self.roots) or "(none)"

    def _as_named(self, root: Path) -> str:
        # abspath, not resolve: naming the roots of a refused host path must not reach the file system. The base
        # first: a root that is the base is ".", since a caller may join the name to that root.
        for anchor, prefix in ((self.base, ""), (Path(os.path.abspath(self._data_anchor())), "data")):
            try:
                below = root.relative_to(anchor)
            except ValueError:
                continue
            return Path(prefix, below).as_posix()
        return str(root)

    def relative(self, resolved: Path) -> str:
        """Path relative to the closest root, absolute when none matches."""
        for root in self.roots:
            try:
                return str(resolved.relative_to(root))
            except ValueError:
                continue
        return str(resolved)


_T = TypeVar("_T")
#: The folders a BoundRoot keeps a sandbox for; one that is dropped is made again on its next call.
_HELD_FOLDERS = 256


class BoundRoot(Generic[_T]):
    """Per-call confinement to a caller-bound folder (``bound_only: root`` in schema.yaml).

    Shared across path-confined tool servers (``file_ops``, ``media_ops``) so there is one
    implementation of ``root`` and ``require_root``:

    * parses ``require_root`` strictly (an empty string such as an unset ``${VAR}`` counts as
      ``True`` so a misconfigured variable fails closed),
    * validates the bound ``root`` inside the instance's outer sandbox (non-empty, exists, is a
      directory, inside ``allowed_directories``, symlinks resolved),
    * caches one narrowed sandbox/validator per resolved folder and binds it into a per-instance
      ``ContextVar`` for the duration of each call (safe under concurrent runs),
    * resolves the current run's bound folder outside a call (``held_root`` / ``for_run``) for
      hooks such as ``project_instructions`` and ``file_checkpoints``.
    """

    def __init__(
        self,
        *,
        server_name: str,
        require_root: Any,
        validate_folder: Callable[[str, bool], Path],
        make_held: Callable[[Path], _T],
        tool_noun: str = "file tool",
        error_type: str = "SecurityError",
        denied_cls: type[PathSandboxDenied] = PathSandboxDenied,
        context_name: str | None = None,
    ) -> None:
        self.server_name = server_name
        self.require_root = as_restriction(require_root, name="require_root")
        self._validate_folder = validate_folder
        self._make_held = make_held
        self._tool_noun = tool_noun
        self._error_type = error_type
        self._denied_cls = denied_cls
        self._held_cache: dict[Path, _T] = {}
        self._var: ContextVar[_T | None] = ContextVar(
            context_name or f"bound_root_{server_name}", default=None
        )

    @property
    def is_held(self) -> bool:
        """Whether the current call context is confined to a bound root."""
        return self._var.get() is not None

    def current(self, default: _T) -> _T:
        """The sandbox/validator active in this context: the call's held root, else *default*."""
        active = self._var.get()
        return default if active is None else active

    def held(self, folder: Path) -> _T:
        """Cached narrowed sandbox/validator confined to *folder*."""
        cached = self._held_cache.get(folder)
        if cached is None:
            # A run may have a folder of its own: the oldest go. From a copy, another thread may add one meanwhile.
            for oldest in list(self._held_cache)[:1 - _HELD_FOLDERS]:
                self._held_cache.pop(oldest, None)
            cached = self._held_cache[folder] = self._make_held(folder)
        return cached

    def held_folder(self, root: Any, *, must_exist: bool = True) -> Path:
        """Validate *root* as an existing directory inside the outer sandbox, resolved."""
        if root is None or not str(root).strip():
            raise self._denied_cls("an empty folder name holds nothing")
        folder = self._validate_folder(str(root), must_exist)
        if not folder.is_dir() and (must_exist or folder.exists()):
            raise self._denied_cls(f"{root} is no folder")
        return folder

    def held_root(self, tool: str, *, must_exist: bool = True) -> Path | None:
        """The folder the running agent's tool bindings hold *tool* to, outside a call.

        Returns ``None`` when unbound and ``require_root`` is False; raises ``ValueError`` on
        conflicting bindings, a missing binding under ``require_root``, or an unusable folder.
        """
        from agent_system.core.request_context import current_tool_bindings
        from agent_system.servers.agent.components.tool_bindings import values_for

        values, conflict = values_for(
            current_tool_bindings.get(), f"{self.server_name}_{tool}", self.server_name
        )
        if conflict:
            raise ValueError(conflict)
        if "root" not in values:
            if self.require_root:
                raise ValueError(
                    f"held to no folder, and {self.server_name} works only for a run that is (require_root)"
                )
            return None
        try:
            return self.held_folder(values["root"], must_exist=must_exist)
        except (PathSandboxDenied, FileNotFoundError) as error:
            raise ValueError(
                f"held to {values['root']!r}, which {self.server_name} cannot use: {error}"
            ) from error

    def for_run(self, tool: str, default: _T) -> _T:
        """The sandbox/validator a call of *tool* will work in (for pre-call hooks)."""
        folder = self.held_root(tool, must_exist=False)
        return default if folder is None else self.held(folder)

    async def _refused(self, params: dict[str, Any], message: str) -> dict[str, Any]:
        status = params.get("_status")
        if status:
            await status.error(message[:140], meta={"error_type": self._error_type})
        return {"status": "error", "error": message, "error_type": self._error_type}

    async def call_with_root(
        self,
        params: dict[str, Any],
        invoke: Callable[[], Awaitable[Any]],
        *,
        enforce: bool = True,
    ) -> Any:
        """Run *invoke* confined to ``params['_bound']['root']`` when present, or refuse under ``require_root``."""
        if not enforce:
            return await invoke()
        bound = params.get("_bound")
        if not isinstance(bound, dict) or "root" not in bound:
            if self.require_root:
                return await self._refused(
                    params,
                    f"This {self._tool_noun} works only for a run held to a folder, and this "
                    "call is held to none. Nothing was read or changed. The run has "
                    "to be started with its folder.",
                )
            return await invoke()
        root = bound["root"]
        try:
            folder = self.held_folder(root)
        except (PathSandboxDenied, FileNotFoundError) as error:
            return await self._refused(
                params,
                f"This run is held to the folder {root}, which this {self._tool_noun} cannot "
                f"use: {error}. The run that set it has to be started with another "
                "folder.",
            )
        token = self._var.set(self.held(folder))
        try:
            return await invoke()
        finally:
            self._var.reset(token)
