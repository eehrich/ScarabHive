"""One vocabulary for path boundaries — a single resolution point for plugins.

Several plugins take a path straight from LLM arguments and may only use it
inside a set of allowed roots. Each had grown its own reading of that idea,
and they disagreed on three points:

* **What a relative path counts against.** ``media_ops`` captured a base at
  startup, ``file_ops`` resolved against whatever the process working
  directory happened to be at call time. The base is captured ONCE, at
  construction: a ``chdir`` at runtime used to move ``file_ops``' boundary
  under it; now it cannot. Callers pass the working directory -- except a
  ``file_ops`` instance that allows ``"."``, which counts from the directory
  the command was started in and keeps ``data/...`` on the installation
  (``data_base``).
* **Whether ``..`` is allowed.** ``file_ops`` rejected any path containing
  ``..`` lexically; ``media_ops`` resolved it and judged the result.
* **Whether a read-only mode exists.** ``file_ops`` had one, ``media_ops`` did
  not — even though both write.

The rules, decided here once:

**Fail closed.** No roots means nothing is allowed, never everything. That is
the most expensive line in this file if it is ever written the other way
round.

**Canonicalize first, compare second.** ``resolve()`` follows symlinks and
collapses ``..``; containment is then checked on the result. The order is
deliberate: for ``a/link/..`` the operating system lands in the parent of the
link's TARGET, not in the lexical parent. Normalizing lexically first means
judging a path nobody will open.

**No lexical ban on ``..``.** It is powerless once the path is canonicalized
and contained: ``data/../../etc/passwd`` resolves outside and is refused,
``data/../data/x`` resolves inside and IS the file that was named. An extra
ban only rejects harmless paths — and a rule that gets in the way daily gets
worked around instead of followed.

**A LEADING ``~`` is refused, a ``~`` inside a name is not.** ``resolve()``
does not expand ``~``, so ``~/notes.md`` becomes a directory literally named
``~``. Where an allowed root is an ancestor of the base — ``allowed_directories:
[.]`` — that lands INSIDE the sandbox: the write succeeds, reports success, and
the model believes it wrote to the home directory. Containment cannot catch
this because nothing escaped; only the meaning did. Refusing beats expanding:
the boundary should not reach into the home directory, it should name the
mistake. ``src/tmp/~lock.db`` stays allowed — an ordinary filename.

Deliberate false positive in that rule: ``~lock.db`` as the FIRST component is
refused too, because it cannot be told apart from ``~user`` — ``expanduser``
reads it that way. A refused editor lock file is friction the caller sees and
routes around by naming its directory; a silent write into a directory called
``~`` is a wrong result nobody sees. Do not "fix" this without reopening that
trade.

**A read reads past an imagined root, a write does not.** Models put the root
of a sandbox they picture before a path that is right relative to the base
(``/workspace/data/...``, ``/home/user/data/...``). For a read, folders are
dropped from the first one this machine does not have on, as many as it takes
-- the path as written names nothing -- when the rest names a root that is not the base or above it
(there every rest lands inside). A write behind such a root is refused: it
would land wherever the rest points, also on a real file. Refusals
name the roots as a relative path names them, not absolute: the absolute form
taught the model this machine's paths, which no prompt can carry.
"""
from __future__ import annotations

import functools
import json
import logging
import os
import re
import stat
import sys
from dataclasses import dataclass, replace
from pathlib import Path, PureWindowsPath
from typing import Iterable

from agent_system.paths import PROJECT_ROOT, _names_data, data_path, resolve_data_path

logger = logging.getLogger(__name__)

#: The installation's private files. No plugin path reaches them, whatever the
#: roots allow -- a root on the repository (".") or above it would otherwise
#: hand them out:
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


def _private_names() -> frozenset[str]:
    """The names the private places go by, as configured and as resolved. might_be_private runs for every entry of
    a walk, so they are worked out once per state of the settings they come from."""
    from agent_system.auth import database
    from agent_system.config import environment

    return _names_for((PROJECT_ROOT, str(data_path()), os.environ.get("AGENT_SESSION_STORAGE_PATH"),
                       os.environ.get("CODING_CLI_DATA_ROOT"), os.environ.get(HANDED_ON_ENV),
                       getattr(database._db, "db_path", None), environment.user_store, environment.session_archive,
                       tuple(environment._named_files), tuple(environment._other_files)))


@functools.lru_cache(maxsize=8)
def _names_for(settings: tuple[object, ...]) -> frozenset[str]:
    _, _, folders = private_places()
    places = [str(place) for place in (*folders, *private_files())]
    return frozenset(os.path.basename(p).lower() for p in (*places, *(_canonical(p) or p for p in places)))


def _private_files() -> tuple[str, ...]:
    """private_files, canonical."""
    return tuple(c for c in (_canonical(f) for f in private_files()) if c)


def _private_places() -> tuple[str, str, tuple[str, ...]]:
    """private_places, canonical."""
    secrets, users_db, folders = private_places()
    return (_canonical(secrets) or "", _canonical(users_db) or "",
            tuple(c for c in (_canonical(f) for f in folders) if c))


def private_folders() -> tuple[str, ...]:
    """The private directories (private_places), canonical: read once for a whole listing, compared with
    os.path.normcase of a path that is canonical already."""
    return _private_places()[2]


def might_be_private(name: str) -> bool:
    """A cheap test on one name of a directory walk: only these can be private,
    so only these are resolved (is_secret)."""
    name = _bare(name.lower())
    if ".env" in name or name.startswith(USERS_DB.name) or name in _private_names():
        return True
    return name.startswith(_user_store().name.lower())  # one auth keeps under a name of its own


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
    secrets, users_db, folders = _private_places()
    secrets, users_db, folders = _folded(secrets), _folded(users_db), tuple(map(_folded, folders))
    cleaned = os.path.join(parent, name)
    return ((parent == secrets and credential_name(name))
            or (_installation_env(name) and parent == _folded(_canonical(PROJECT_ROOT) or "")
                and not os.path.isdir(cleaned))  # a virtual environment may be called .env
            or any(cleaned == users_db + suffix for suffix in _DB_COMPANIONS)
            or any(cleaned == file or (parent == os.path.dirname(file) and _copy_of(name, os.path.basename(file)))
                   for file in map(_folded, _private_files()))
            or any(_within(cleaned, folder) for folder in folders))


def holds_secrets(directory: Path | str) -> bool:
    """Whether deleting, moving or copying ``directory`` would take a private
    file along: it is one of their directories or an ancestor of one."""
    full = _canonical(directory)
    if full is None:
        return False
    secrets, users_db, folders = _private_places()
    return any(_within(_folded(place), _folded(full))
               for place in (secrets, os.path.dirname(users_db), *folders,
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

    Resolving such a path is not lexical: Windows opens it, and for a share that
    means connecting to the host and signing in with the user's NTLM credentials
    -- before containment could refuse it (measured in file_ops: four file system
    calls on the host per refused path). ``abspath`` and ``commonpath`` only
    compute, so nothing here is opened. A share that is itself a root is allowed.
    """
    # \??\ is the NT object namespace: no drive to pathlib, yet \??\UNC\host\share reaches the host too
    if path.replace("/", "\\").startswith("\\??\\"):
        return True
    if not PureWindowsPath(path).drive.startswith("\\\\"):
        return False
    target = os.path.normcase(os.path.abspath(os.path.join(base, path)))
    for root in roots:
        folder = os.path.normcase(str(root))
        try:
            if os.path.commonpath([target, folder]) == folder:
                return False
        except ValueError:  # another drive or host
            continue
    return True


class PathSandboxDenied(Exception):
    """The path lies outside the allowed roots — or may not be written."""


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

    @classmethod
    def from_config(
        cls,
        allowed_directories: Iterable[str] | None,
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
        sandbox = cls(roots=(), base=Path(base).resolve(), read_only=read_only,
                      data_base=Path(data_base).resolve() if data_base is not None else None)
        # A data/... root lands in the data directory like a data/... request
        # does (resolve below) -- a root left behind would deny every one.
        roots = tuple(sandbox._joined(Path(entry)).resolve() for entry in allowed_directories or ())
        if not roots:
            logger.warning(
                "PathSandbox has no allowed directories — every path will be "
                "refused (fail closed)")
        return replace(sandbox, roots=roots)

    def _data_anchor(self) -> Path:
        """Where a relative ``data/...`` lands: the data directory."""
        return (self.data_base if self.data_base is not None else self.base) / data_path()

    def _joined(self, named: Path) -> Path:
        """``named`` made absolute, not yet resolved: ``data/...`` in the data directory, the rest on the base."""
        names_data = _names_data(str(named))
        moved = resolve_data_path(named)
        if moved.is_absolute():
            return moved
        anchor = self.data_base if names_data and self.data_base is not None else self.base
        return anchor / moved

    def resolve(self, path: str, *, write: bool = False) -> Path:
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
        # On Python 3.12 resolve() raises ValueError on an embedded null byte
        # and the except branch below refused it. On 3.14 (measured on
        # Windows) resolve() returns the path unchanged and containment passes
        # it; the refusal has to be explicit.
        if "\x00" in str(path):
            raise PathSandboxDenied(f"Path contains a null byte: {path!r}")
        try:
            candidate = Path(path)
            # A leading "~" is a home-directory intent that nothing here
            # honours: resolve() leaves it as a literal directory name, so with
            # a root that is an ancestor of the base the write lands INSIDE the
            # sandbox and reports success. Containment cannot see it — nothing
            # escaped, only the meaning did. A "~" further along the path is an
            # ordinary character and stays allowed.
            if candidate.parts and candidate.parts[0].startswith("~"):
                raise PathSandboxDenied(
                    f"Path starts with '~', which is not expanded here and "
                    f"would create a directory literally named '~': {path}. "
                    f"Use an explicit path under: {self.describe_roots()}")
            # A relative data/... names the data directory, wherever it is
            # configured (agent_system/paths.py) -- prompts and skills brief
            # the model with those paths. Nothing configured, nothing moves.
            full = self._joined(candidate).resolve()
        except (OSError, ValueError) as exc:
            # Over-long paths on Windows (null bytes are refused above).
            #
            # NOT the Windows device names: measured 05.09.2026, `Path("CON")`
            # and its siblings (PRN, AUX, COM1-9, LPT1-9) resolve without an
            # error and land inside the roots, so a caller that needs them
            # refused has to say so itself. `NUL` is the odd one out — it
            # resolves to \\.\NUL, which then fails containment.
            raise PathSandboxDenied(f"Path cannot be resolved: {path} ({exc})") from exc

        if not self._inside(full):
            behind = self._behind_an_imagined_root(Path(path))
            if behind is None or write:
                logger.warning("PathSandbox rejected out-of-root path: %r", path)
                # The read of the same path went through: say how to write it.
                hint = f". Write it as {self._as_named(behind)}" if behind is not None else ""
                raise PathSandboxDenied(
                    f"Path is outside the allowed directories: {path}. "
                    f"Allowed: {self.describe_roots()}{hint}")
            logger.info("PathSandbox read %r from the base, as %s", path, behind)
            full = behind  # read from the base: still never a private file

        if is_secret(full):
            logger.warning("PathSandbox rejected a private file: %r", path)
            raise PathSandboxDenied(f"Access to the installation's private files (secrets, user store, sessions) is refused: {path}")

        return full

    def _inside(self, full: Path) -> bool:
        return any(full == root or root in full.parents for root in self.roots)

    def _behind_an_imagined_root(self, named: Path) -> Path | None:
        """For a READ: an absolute ``named`` that cannot exist here, read from the base past its
        leading folders, or None.

        Models put the root of a sandbox they imagine before a path that is right as it stands
        relative to the project: measured 2026-10-07..14, 36 refusals, every one a correct
        ``data/...`` behind ``/workspace`` or ``/home/user``. Folders are dropped from the first
        one that does not exist on, as many as it takes: the path as written names nothing on this
        machine, so reading the file inside takes nothing it could have meant. Never for a write (the caller
        passes ``write``): a write, move or delete behind ``/tmp/build/src/...`` would land on the
        project's own ``src``. And the rest must name a root that is not the base or above it --
        there every rest lands inside, ``/tmp/x.txt`` as ``./x.txt``.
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
        """The roots as the model sees them in a refusal message: as a relative path names them where one
        does (``data/...``, or below the base). The absolute form taught the model to write absolute paths,
        which no prompt can name for every machine."""
        return ", ".join(self._as_named(r) for r in self.roots) or "(none)"

    def _as_named(self, root: Path) -> str:
        # abspath, not resolve: naming the roots asks the file system nothing -- a refused host path
        # must not reach it (remote_outside).
        # The base first: a root that is the base is "." -- named data/..., a caller that joins
        # relative paths to its root (ssh_control's local_root) nested it in itself.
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


# Deliberately NO helper that reads the configuration itself: the plugins get
# their values differently (top-level attributes, a `config:` sub-block, their
# own defaults). A shared reader would be a third reading next to the two that
# already exist. What is shared is the boundary, not the parsing.
