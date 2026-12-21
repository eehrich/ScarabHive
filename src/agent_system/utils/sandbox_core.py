"""Process sandbox: the types every backend shares, the private places no confined command may see, and why the last probe found no backend."""
from __future__ import annotations

import logging
import os
import posixpath
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

logger = logging.getLogger("agent_system.utils.process_sandbox")  # one logger for the whole sandbox, as before the split


SandboxMode = Literal["read-only", "workspace-write", "danger-full-access"]


SANDBOX_MODES: tuple[SandboxMode, ...] = (
    "read-only", "workspace-write", "danger-full-access")


#: Enforcement completeness a backend claims. "none" is only ever reported for
#: danger-full-access, so a caller can tell "not confined" from "confined by a
#: mechanism that covers part of the surface".
Enforcement = Literal["full", "partial", "none"]


class SandboxUnavailable(Exception):
    """No backend can enforce the requested mode on this host.

    Deliberately an exception rather than a falsy return: the one failure mode
    that must never be quietly ignored is running unconfined while believing
    otherwise.
    """


@dataclass(frozen=True)
class ConfinedCommand:
    """What to spawn, and how well it is actually held."""

    argv: tuple[str, ...]
    enforcement: Enforcement
    backend: str
    #: Hands the command's environment over where what is spawned is not the command itself but a program of the
    #: server's user, which it may not steer (Windows).
    hand_over: Callable[[Mapping[str, str]], dict[str, str]] | None = None

    def environment(self, env: Mapping[str, str]) -> dict[str, str]:
        """What to spawn ``argv`` with, so that the command gets *env*."""
        return dict(env) if self.hand_over is None else self.hand_over(env)


def _posix(root: object) -> str:
    """*root* as the kernel walks it: ``..`` and doubled slashes gone (a root built without from_config is not
    resolved), so ``/tmp/../proc`` and ``//proc`` are judged as /proc."""
    posix = posixpath.normpath(Path(str(root)).as_posix())
    return "/" + posix.lstrip("/") if posix.startswith("/") else posix


def _refuse_sandbox_owned(root: object, error: type[Exception] = SandboxUnavailable) -> None:
    """A listed root the sandbox mounts its own over (/dev, /proc, the private /tmp) is refused: bound before
    those mounts it is covered, after them it replaces them -- a root of /proc showed the host's processes."""
    posix = _posix(root)
    if posix in ("/tmp", "/dev", "/proc") or posix.startswith(("/dev/", "/proc/")):  # noqa: S108 -- a path compared, not used
        raise error(
            f"the folder {root} lies where the sandbox mounts its own /dev, /proc "
            f"or private /tmp; list the folders inside it instead (a folder below /tmp is fine).")


# ── private places ─

def _private_places() -> tuple[Path, tuple[Path, ...], tuple[Path, ...]]:
    """The installation's private places (``path_sandbox.private_places``), read at each wrap -- they are
    configurable: the secrets directory (its ``*.env`` files are the private ones), the private files -- the user
    store with its companion files, and ``paths.secrets_file`` (path_sandbox.private_files) -- and the private
    directories. Where each place led when this process first asked stays in the answer: where the data directory
    is a link in the workspace, a command can replace the link, and the next one would otherwise find the old
    target unhidden (measured: ``rm data && mkdir data``, then the user store read). The first target only: one a
    command made up must not stay hidden, or refuse another terminal's workspace, after it is gone."""
    from agent_system.utils import path_sandbox  # lazily: it reads the configuration

    secrets, users_db, folders = path_sandbox.private_places()
    stores = (*(Path(f"{users_db}{suffix}") for suffix in path_sandbox._DB_COMPANIONS), *path_sandbox.private_files())
    # A credential file kept elsewhere and linked in: the link itself is hidden with config/. Remembered from the
    # first question only: in a replaced config/ a command may make up any number of them.
    linked = (tuple(entry for entry in sorted(secrets.iterdir()) if ".env" in entry.name.lower() and entry.is_symlink())
              if secrets.is_dir() else ())
    for place in (*stores, *(() if _first_folders else linked)):
        _first_files.setdefault(str(place), os.path.realpath(place))
    stores += linked
    for place in (secrets, *folders):
        _first_folders.setdefault(str(place), os.path.realpath(place))
    # list(): confine runs in worker threads. A secrets directory that was replaced is hidden whole: none of its
    # other files is in use any more.
    now = {os.path.realpath(place) for place in (secrets, *stores, *folders)}
    stores += tuple(Path(p) for p in dict.fromkeys(list(_first_files.values())) if p not in now)
    folders += tuple(Path(p) for p in dict.fromkeys(list(_first_folders.values())) if p not in now)
    return secrets, stores, folders


#: Each private file and folder, as configured, and where it led when this process first asked.
_first_files: dict[str, str] = {}
_first_folders: dict[str, str] = {}


def _within(path: Path, place: Path) -> bool:
    return path == place or place in path.parents


def _refuse_a_private_workspace(root: Path, secrets: Path, folders: Sequence[Path]) -> None:
    """A workspace inside a private place would be hidden by its mask, or would expose it: neither is
    confinement."""
    for place in (secrets, *folders):
        if _within(root, place):
            raise SandboxUnavailable(
                f"the workspace {root} lies inside {place}, which the sandbox hides or "
                f"rebuilds to keep this installation's private files from a confined "
                f"process; choose a workspace outside it.")


#: Why the last probe found nothing usable -- named in the refusal, so the
#: operator reads the cause, not only the verdict.
_backend_problem: str = ""


def _unusable(reason: str) -> Any:  # None, typed Any so a probe can `return _unusable(...)`
    """Record why no backend is usable, and answer None for the probe."""
    global _backend_problem
    _backend_problem = reason
    logger.info("process sandbox: %s", reason)
    return None


def _first_line(raw: bytes) -> str:
    text = raw.decode(errors="replace").strip()
    return text.splitlines()[0][:300] if text else "no output"
