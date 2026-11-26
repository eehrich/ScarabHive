"""The runs folder and the files of a run: listings shared by every instance, claims, atomic writes, scratch
repositories (rooms).
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import logging
import os
import secrets
import shutil
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

from agent_system.utils.proctree import run_bounded
from agent_system.paths import data_path
from .constants import SAVE_ATTEMPTS

logger = logging.getLogger(__name__)


# Every instance of the plugin sweeps the same runs folder, all of them on the same beat (they start together), and the
# folder holds every file of every run ever made. Measured: 20 instances listing 67k entries at once, each listing
# handing the GIL back per entry and then filtering every name in Python -- they starved the event loop for seconds,
# and a thread with an open SQLite write transaction beside them, whose lock the other writers then waited out.
# Ended records by folder, names: the process's, shared by every instance (an ended run is ended for all of them).
_READ_ENDED: dict[str, set[str]] = {}


_listing_guard = threading.Lock()


# folder -> [listings started, (number, future) of the one under way or None]
_listings: dict[str, list] = {}


class _Listing:
    """The runs folder's records, wakes and views by name, sorted out once per listing for every caller."""

    def __init__(self, names: list[str]) -> None:
        self.records = frozenset(n for n in names if n.endswith(".json"))
        self.wakes = tuple(n for n in names if n.endswith(".wake"))
        self.views = tuple(n for n in names if n.endswith(".view"))


def _run_folder_listing(folder: Path) -> _Listing:
    """``folder`` listed no earlier than the call: a caller joins a listing only when it started after the caller
    arrived, and waits out an older one before starting its own -- a record saved before the call is always in it
    (run_task counts the runs going right after saving one). Callers arriving together share one listing, and
    nothing is kept between calls, so nothing goes stale. A folder that cannot be read has no names."""
    key = str(folder)
    with _listing_guard:
        state = _listings.setdefault(key, [0, None])
        arrived = state[0]
    while True:
        with _listing_guard:
            under_way = state[1]
            if under_way is None:
                state[0] += 1
                mine: Optional[concurrent.futures.Future] = concurrent.futures.Future()
                state[1] = (state[0], mine)
                joined = None
            else:
                mine, joined = None, under_way
        if joined is not None:
            number, future = joined
            if number > arrived:
                return future.result()
            with contextlib.suppress(Exception):
                future.result()              # older than this call: wait it out, then list or join anew
            continue
        assert mine is not None
        try:
            try:
                names = os.listdir(folder)
            except OSError:
                names = []
            listing = _Listing(names)
            mine.set_result(listing)
            return listing
        except BaseException as exc:
            mine.set_exception(exc)
            raise
        finally:
            with _listing_guard:
                state[1] = None


def _claim(path: Path, content: str = "") -> bool:
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    try:
        os.write(fd, content.encode("utf-8"))
    except BaseException:
        # An empty claim would hold everybody off for good.
        os.close(fd)
        with contextlib.suppress(OSError):
            path.unlink()
        raise
    os.close(fd)
    return True


def _replace(path: Path, text: str) -> None:
    """`text` as the file at `path`, put in place in one step."""
    tmp = path.with_name(f"{path.stem}.{os.getpid()}-{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(SAVE_ATTEMPTS):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            # Windows refuses the replace while another process reads the file.
            if attempt == SAVE_ATTEMPTS - 1:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.05)


def _identity(path: Any) -> Optional[tuple[int, int]]:
    """A folder as the file system knows it (device, file id), whatever spelling or mount names it."""
    try:
        found = os.stat(path)
    except (OSError, TypeError, ValueError):
        return None
    return found.st_dev, found.st_ino


def _scratch_repo(path: Path, anywhere: bool = False) -> bool:
    """A workdir in the data directory that is not there yet: an empty repository with one empty commit (a run's
    worktree branches from it), the shape every such workdir has -- the scratch folder a run as an LLM works in. A
    data directory of its own (an eval's) starts without them. A folder that is there is left alone, repository or
    not: its content is someone's. Made whole or not at all: built beside it and moved into place, so another process
    making it at the same time (the API beside the worker) never finds it half made -- the one that comes second
    takes its own away and uses the other's. A failed attempt takes the folder it made away again (git's objects are
    read-only on Windows), and the workdir is skipped as before. False: it tried and failed.
    anywhere: a room of this plugin's own (DATA_ROOT may lie elsewhere), made the same way."""
    if path.exists() or not (anywhere or path.is_relative_to(data_path().resolve())):
        return True
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logger.warning("coding_cli: workdir %s could not be created -- %s", path, e)
        return False
    making = path.parent / f".{path.name}.{secrets.token_hex(4)}"
    if not _init_repo(making, path.name):
        return False
    for attempt in range(SAVE_ATTEMPTS):
        try:
            making.rename(path)
            return True
        except OSError as e:
            if path.exists():
                break       # another process was first: its own is used
            if not isinstance(e, PermissionError) or attempt == SAVE_ATTEMPTS - 1:
                logger.warning("coding_cli: workdir %s could not be created -- %s", path, e)
                _remove_tree(making)
                return False
            # Windows refuses the rename while a process holds a file in it (a scanner reading the new objects).
            time.sleep(0.05)
    _remove_tree(making)
    return True


def _init_repo(path: Path, message: str) -> bool:
    """An empty repository with one empty commit (`message`), made at `path` (a new folder); False, and the folder taken away
    again, when that fails."""
    try:
        path.mkdir()
    except OSError as e:
        logger.warning("coding_cli: workdir %s could not be created -- %s", path, e)
        return False
    # No template, hook, fsmonitor or signing of the operator's git (run._pinned): they would run programs in this
    # process, with its keys, or wait for a passphrase.
    git = ["git", "-c", "user.name=coding_cli", "-c", "user.email=coding_cli@localhost", "-c", "commit.gpgsign=false",
           "-c", f"core.hooksPath={path / '.git' / 'coding_cli-no-hooks'}", "-c", "core.fsmonitor=false",
           "-C", str(path)]
    try:
        for args in (["init", "-q", "--template="], ["commit", "-q", "--allow-empty", "-m", message]):
            done = run_bounded([*git, *args], timeout=60)  # the whole tree on a timeout
            if done.returncode:
                raise subprocess.CalledProcessError(done.returncode, done.args, done.stdout, done.stderr)
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning("coding_cli: workdir %s could not be created -- %s", path, e)
        _remove_tree(path)
        return False
    return True


def _in_room(spec: dict, prior: Optional[dict]) -> bool:
    """Whether a run works in its workdir's room: a resume where its run did, whatever the workdir says now; a fresh
    run where the workdir has no files. A workdir a caller adds at run time without the key has files."""
    return bool(prior.get("room")) if prior else spec.get("files", True) is False


def _make_room(path: Path) -> None:
    """The room, made whole or not at all (_scratch_repo): no run starts in a room half made, or in one that is taken
    away under it. A folder that is there is left alone; one that could not be made is not there (_prepare says so)."""
    _scratch_repo(path, anywhere=True)


def _remove_tree(path: Path) -> None:
    """Git's objects are read-only on Windows."""
    def writable(remove, name, _exc):
        os.chmod(name, stat.S_IWRITE)
        remove(name)
    try:
        # onexc from 3.12 on, where onerror is deprecated; the project runs on 3.11 too
        shutil.rmtree(path, **({"onexc": writable} if sys.version_info >= (3, 12) else {"onerror": writable}))
    except OSError as left:
        logger.warning("coding_cli: %s is left half made -- remove it (%s)", path, left)
