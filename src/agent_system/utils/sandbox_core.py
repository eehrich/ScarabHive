"""Process sandbox: the types every backend shares, the private places no confined command may see, and why the last probe found no backend."""
from __future__ import annotations

import contextlib
import errno
import logging
import os
import posixpath
import stat
import subprocess
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

logger = logging.getLogger("agent_system.utils.process_sandbox")  # one for the whole sandbox


SandboxMode = Literal["read-only", "workspace-write", "danger-full-access"]


SANDBOX_MODES: tuple[SandboxMode, ...] = (
    "read-only", "workspace-write", "danger-full-access")


#: How complete a backend's enforcement is; "none" for danger-full-access only.
Enforcement = Literal["full", "partial", "none"]


class SandboxUnavailable(Exception):
    """No backend can enforce the requested mode on this host. An exception, not a falsy return: nobody may run a command
    unconfined while believing otherwise."""


class ProbeDidNotRun(Exception):
    """The backend's probe could not run just now: no verdict on this host, so none is kept."""


#: What keeps a probe from running and passes: no process, memory, descriptor or space -- a command can bring it about.
_PASSING = frozenset({errno.EAGAIN, errno.ENOMEM, errno.EMFILE, errno.ENFILE, errno.ENOSPC, errno.EDQUOT, errno.EINTR})


@dataclass(frozen=True)
class ConfinedCommand:
    """What to spawn, with which environment, and how well it is actually held."""

    argv: tuple[str, ...]
    #: Spawn ``argv`` with exactly this. What starts first is a program of the server's user outside the sandbox;
    #: given the command's own environment, an LD_PRELOAD in it would run a library from the workspace there.
    env: Mapping[str, str]
    enforcement: Enforcement
    backend: str
    #: The command leads a session of its own below what is spawned (bwrap): a signal to the spawned process ends that
    #: one, and the command with it, unasked.
    own_session: bool = False


def _split_environment(env: Mapping[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """*env* in two parts: what the program outside the sandbox may start with, and what only the command gets.

    Outside goes what the server has itself, unchanged; the caller chose the rest for the command. Not the loader's
    own variables: a folder they name may be one the commands write. The rest ends in an argv, which every user of
    the machine can read, as it can the command's own text -- so no more than has to."""
    outside = {name: value for name, value in env.items()
               if os.environ.get(name) == value and not name.startswith(("LD_", "DYLD_"))}
    return outside, {name: value for name, value in env.items() if name not in outside}


def _posix(root: object) -> str:
    """*root* as the kernel walks it: ``..`` and doubled slashes gone (a root built without from_config is not
    resolved), so ``/tmp/../proc`` and ``//proc`` are judged as /proc."""
    posix = posixpath.normpath(Path(str(root)).as_posix())
    return "/" + posix.lstrip("/") if posix.startswith("/") else posix


def _refuse_sandbox_owned(root: object, error: type[Exception] = SandboxUnavailable) -> None:
    """A listed root the sandbox mounts its own over (/dev, /proc, the private /tmp) is refused: bound before
    those mounts it is covered, after them it replaces them -- a root of /proc showed the host's processes."""
    posix = _posix(root)
    if posix in ("/tmp", "/dev", "/proc") or posix.startswith(("/dev/", "/proc/")):  # noqa: S108
        raise error(
            f"the folder {root} lies where the sandbox mounts its own /dev, /proc "
            f"or private /tmp; list the folders inside it instead (a folder below /tmp is fine).")


_tmpdir_warned: set[str] = set()


def tmpdir_below_dev() -> str | None:
    """Return the offending temp path when ``TMPDIR`` (or the POSIX default temp directory) lies under ``/dev``
    (for example ``/dev/shm``), where the process sandbox cannot mount roots or workspaces; else ``None``."""
    import tempfile

    candidates: list[str] = []
    env_tmp = os.environ.get("TMPDIR")
    if env_tmp:
        candidates.append(env_tmp)
    if os.name != "nt":
        candidates.append(tempfile.gettempdir())
    for raw in candidates:
        posix = _posix(raw)
        if posix == "/dev" or posix.startswith("/dev/"):
            return raw
    return None


def warn_tmpdir_if_below_dev() -> str | None:
    """Log once when ``TMPDIR`` lies below ``/dev`` so the sandbox failure is obvious at startup."""
    bad = tmpdir_below_dev()
    if not bad:
        return None
    message = (f"TMPDIR ({bad}) is below /dev, the sandbox cannot work there; "
               f"set TMPDIR outside /dev (for example /tmp)")
    if bad not in _tmpdir_warned:
        _tmpdir_warned.add(bad)
        logger.warning(message)
    return message


def _private_places() -> tuple[Path, tuple[Path, ...], tuple[Path, ...]]:
    """The installation's private places (``path_sandbox.private_places``), read at each wrap -- they are
    configurable: the secrets directory (its ``*.env`` files are the private ones), the private files -- the user
    store with its companion files, and ``paths.secrets_file`` (path_sandbox.private_files) -- and the private
    directories.

    Where each place led when this process first asked stays in the answer: where the data directory is a link in the
    workspace, a command can replace the link (``rm data && mkdir data``), and the next one would find the old target
    unhidden. The first target only: one a command made up must not stay hidden after it is gone."""
    from agent_system.utils import path_sandbox  # lazily: it reads the configuration

    secrets, users_db, folders = path_sandbox.private_places()
    # SQLite keeps the companions beside the real file, also where the configured one is a link to it.
    files = path_sandbox.private_files()
    stores = (*(Path(f"{base}{suffix}") for base in dict.fromkeys((str(users_db), os.path.realpath(users_db)))
                for suffix in path_sandbox._DB_COMPANIONS), *files)
    # What is found by looking: credential files kept elsewhere and linked into config/ (the link itself is hidden
    # with it), the installation's .env files, copies of the others. Remembered from the first question only: a
    # command may make up any number of them.
    found = (*(entry for entry in _listed(lambda: [secrets / name for name in path_sandbox._names_in(secrets)])
               if path_sandbox.credential_name(entry.name) and entry.is_symlink()),
             *_listed(path_sandbox.installation_env_files),
             *(copy for file in files for copy in _listed(lambda: path_sandbox.copies_beside(file))))  # noqa: B023
    for place in (*stores, *(() if _first_folders else found)):
        _first_files.setdefault(str(place), os.path.realpath(place))
    stores += found
    for place in (secrets, *folders):
        _first_folders.setdefault(str(place), os.path.realpath(place))
    # list(): confine runs in worker threads. A secrets directory that was replaced is hidden whole: none of its
    # other files is in use any more.
    now = {os.path.realpath(place) for place in (secrets, *stores, *folders)}
    stores += tuple(Path(p) for p in dict.fromkeys(list(_first_files.values())) if p not in now)
    folders += tuple(Path(p) for p in dict.fromkeys(list(_first_folders.values())) if p not in now)
    return secrets, stores, folders


def _listed(look: Callable[[], Iterable[Path]]) -> tuple[Path, ...]:
    try:
        return tuple(sorted(look()))
    except OSError as exc:
        if not closed_by_us(Path(exc.filename) / "x"):
            return ()  # a command cannot list it either, nor add to it
        raise SandboxUnavailable(
            f"{exc.filename} does not list ({exc.strerror}), so private files in it cannot be hidden from the command; "
            f"refusing to run it. Give the folder its rights back.") from exc


def closed_by_us(place: Path) -> bool:
    """Of a place that cannot be looked at: whether the folder that keeps it so is this process's own user's. Then a
    command may have closed it, and any other can open it again. Another user's is closed to them as well."""
    for folder in place.parents:
        with contextlib.suppress(OSError):
            return os.stat(folder).st_uid == getattr(os, "geteuid", lambda: 0)()
    return False


#: Each private file and folder, as configured, and where it led when this process first asked.
_first_files: dict[str, str] = {}
_first_folders: dict[str, str] = {}


def _within(path: Path, place: Path) -> bool:
    return path == place or place in path.parents


def looked_at(path: Path | str) -> int:
    """What *path* leads to (``stat.S_IFMT``), 0 where nothing is there. Raises where it cannot be looked at: a
    command may have taken the right away (``chmod 0 data``) for the next one to find it unguarded, and
    ``Path.exists`` answers no there (from Python 3.14 on; ``os.path.exists`` always did)."""
    try:
        return stat.S_IFMT(os.stat(path).st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return 0


def _refuse_a_private_workspace(root: Path, secrets: Path, folders: Sequence[Path]) -> None:
    """A workspace inside a private place would be hidden by its mask, or would expose it: neither is
    confinement."""
    for place in (secrets, *folders):
        if _within(root, place):
            raise SandboxUnavailable(
                f"the workspace {root} lies inside {place}, which the sandbox hides or "
                f"rebuilds to keep this installation's private files from a confined "
                f"process; choose a workspace outside it.")


#: Why the last probe found nothing usable; named in the refusal.
_backend_problem: str = ""


def _unusable(reason: str) -> Any:  # None, typed Any so a probe can `return _unusable(...)`
    """Record why no backend is usable, and answer None for the probe."""
    global _backend_problem
    _backend_problem = reason
    logger.info("process sandbox: %s", reason)
    return None


def _no_run(what: str, exc: Exception) -> Any:
    """The probe's answer where running it failed with *exc*: a verdict (``_unusable``), unless it passes."""
    if isinstance(exc, subprocess.TimeoutExpired) or getattr(exc, "errno", None) in _PASSING:
        raise ProbeDidNotRun(f"{what}: {exc}") from exc
    return _unusable(f"{what}: {exc}")


def _first_line(raw: bytes) -> str:
    text = raw.decode(errors="replace").strip()
    return text.splitlines()[0][:300] if text else "no output"
