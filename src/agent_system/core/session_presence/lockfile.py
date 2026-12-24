"""The OS locks on the lock files, and the few bytes written into them: every platform difference of the locking.

A lock file is held by an OS lock on it, not by its existence: flock on POSIX, msvcrt.locking on Windows, and the OS
lets go however the process ends. Another process may delete the file at any moment.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

if os.name == "nt":
    import msvcrt
else:
    import fcntl

# Windows locks are mandatory: the lock sits on a byte far past the content,
# so other processes can still read what the file says.
_LOCK_BYTE = 1 << 30
# Short: a delete is through in microseconds, and the wait is spent under the store's own guard.
_DELETE_WAIT = 0.002
_BINARY = getattr(os, "O_BINARY", 0)
_Answer = TypeVar("_Answer")


def _lock(fd: int) -> bool:
    """Take the lock without waiting; False while another handle has it."""
    try:
        if os.name == "nt":
            os.lseek(fd, _LOCK_BYTE, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock_and_close(fd: int) -> None:
    try:
        if os.name == "nt":
            os.lseek(fd, _LOCK_BYTE, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _is_file_at(fd: int, path: Path) -> bool:
    """Whether the path still names the file this handle has open."""
    try:
        return os.stat(path).st_ino == os.fstat(fd).st_ino
    except OSError:
        return False


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError:  # gone already, or open in another process (Windows)
        pass


def _past_a_refusal(call: Callable[[], _Answer], attempts: int = 20) -> _Answer:
    """``call()``, asked again while Windows refuses it: a name whose delete is not through cannot be opened, a file
    another handle has open cannot be moved. POSIX knows neither; a refusal there is the directory's, raised at once."""
    for _ in range(attempts - 1):
        try:
            return call()
        except PermissionError:
            if os.name != "nt":
                raise
            time.sleep(_DELETE_WAIT)
    return call()


def _open_locked(path: Path, attempts: int = 20) -> Optional[int]:
    """The lock file, created if missing, opened and locked by a new handle;
    None while another handle holds it.

    Bounded on purpose: every attempt means the file was deleted under this
    one, and a filesystem that keeps answering that way would spin here forever
    instead of letting the run report it.
    """
    for _ in range(attempts):
        fd = _past_a_refusal(lambda: os.open(path, os.O_RDWR | os.O_CREAT | _BINARY))
        if not _lock(fd):
            os.close(fd)
            return None
        if _is_file_at(fd, path):
            return fd
        # Deleted between the open and the lock (only POSIX deletes an open
        # file): that file no longer belongs to the session.
        _unlock_and_close(fd)
    raise OSError(f"{path} is replaced faster than it can be locked")


def _drop(fd: int, path: Path) -> None:
    """Delete a lock file this handle holds, and let go of it."""
    ours = _is_file_at(fd, path)
    if ours and os.name != "nt":
        _unlink(path)  # still locked: a handle opened meanwhile sees the file is gone
    _unlock_and_close(fd)
    if ours and os.name == "nt":
        _unlink(path)  # refused while another process has it open -- then it is theirs


def _read(fd: int) -> dict[str, Any]:
    os.lseek(fd, 0, os.SEEK_SET)
    try:
        content = json.loads(os.read(fd, 4096) or b"{}")
    except ValueError:  # being written this very moment
        return {}
    return content if isinstance(content, dict) else {}


def _write(fd: int, content: dict[str, Any]) -> None:
    os.ftruncate(fd, 0)
    os.lseek(fd, 0, os.SEEK_SET)
    os.write(fd, json.dumps(content).encode())
