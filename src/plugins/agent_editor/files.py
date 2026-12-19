"""Files on disk: a stamp to notice changes, the cached problem of a config file, reads and atomic writes
that retry while Windows holds the file, and the read-only check."""
from __future__ import annotations

import os
import stat
import tempfile
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

from .yaml_text import load

#: Attempts for a replace or unlink that Windows refuses while another process holds the file.
ATTEMPTS = 5


def _stamp(path: Path) -> tuple[int, int, int]:
    try:
        info = path.stat()
    except OSError:
        return (-1, -1, -1)
    return (info.st_mtime_ns, info.st_size, info.st_mode)


@lru_cache(maxsize=1024)
def _file_problem(path: Path, root: Path, stamp: tuple[int, int, int]) -> Optional[str]:
    """Why a file cannot be written in place, None when it can (cached per file state)."""
    if not path.is_relative_to(root):
        return "the file is outside the repository root"
    if read_only(path):
        return "the file is read-only"
    try:
        text = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        return f"the file cannot be read: {error}"
    if "\r\n" in text and text.count("\n") != text.count("\r\n"):
        return "the file mixes CRLF and LF line endings"
    try:
        load(text.replace("\r\n", "\n"))
    except Exception as error:
        return f"the file cannot be read for a round-trip: {error}"
    return None


def _retry(action: Callable[[], Any]) -> Any:
    """Windows refuses a replace or unlink while another process has the file open; that passes quickly."""
    for attempt in range(ATTEMPTS):
        try:
            return action()
        except PermissionError:
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def _read(path: Path) -> Optional[bytes]:
    """The file's bytes, None when it is gone; a file another process holds is retried like a write."""
    try:
        return _retry(path.read_bytes)
    except FileNotFoundError:
        return None


def _discard(tmp: str) -> None:
    try:
        os.chmod(tmp, stat.S_IREAD | stat.S_IWRITE)  # a read-only file cannot be deleted on Windows
        _retry(Path(tmp).unlink)
    except FileNotFoundError:
        pass


def read_only(path: Path) -> bool:
    """The file may not be written: this process lacks the right, or nobody has it (no write bit). The second holds
    for root on Linux and macOS, whom os.access lets write any file -- a file marked read-only stays so for it too, as
    the read-only attribute does for an administrator on Windows."""
    try:
        mode = path.stat().st_mode
    except OSError:
        return False
    return not os.access(path, os.W_OK) or not mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)


def atomic_write(path: Path, data: bytes) -> None:
    """A temp file in the same directory, then a rename; the file keeps its permissions."""
    if path.exists() and read_only(path):
        raise PermissionError(f"{path.name} is read-only")
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.chmod(tmp, mode)
        _retry(lambda: os.replace(tmp, path))
    except BaseException:
        _discard(tmp)
        raise
