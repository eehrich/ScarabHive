"""Files written whole or not at all, and read while another process may be writing them."""
import json
import logging
import os
import stat
import time
from contextlib import nullcontext
from pathlib import Path
from typing import IO, Any, Callable, ContextManager, Dict, Optional, Tuple, TypeVar, Union
from uuid import uuid4


logger = logging.getLogger(__name__)

T = TypeVar("T")

#: The waits between the tries of a replace or a read, in seconds, about 1.5 together. Windows refuses (PermissionError)
#: to replace a file that another process has open, and to open one that is being replaced; either passes.
_PAUSES = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2)


def _patiently(action: Callable[[], T]) -> T:
    """``action()``, tried again while it is refused with a PermissionError; the last one is raised."""
    for pause in _PAUSES:
        try:
            return action()
        except PermissionError:
            time.sleep(pause)
    return action()


def atomic_write_text(
    filepath: Union[str, Path],
    content: str,
    encoding: str = "utf-8",
    *,
    mode: int = 0o600,
    mkdir: bool = False,
    replacing: Optional[Callable[[], ContextManager[None]]] = None,
) -> None:
    """Write text to a file whole or not at all, as ``atomic_write_json`` does.

    Args:
        mode: The file's permission bits, less the umask: its owner's alone by default (config/local.env is written
            here). A file that was there does not hand on its own.
        mkdir: Create the missing parent directories first.
        replacing: See ``atomic_write_json``.

    Raises:
        OSError: The write or the rename failed.
    """
    _atomic_replace(Path(filepath), lambda handle: handle.write(content),
                    encoding=encoding, mode=mode, mkdir=mkdir, replacing=replacing)


def atomic_write_bytes(
    filepath: Union[str, Path],
    content: bytes,
    *,
    mode: int = 0o666,
    mkdir: bool = True,
    replacing: Optional[Callable[[], ContextManager[None]]] = None,
) -> None:
    """``atomic_write_text`` for bytes, with the permissions any new file gets. Creates the missing parents."""
    _atomic_replace(Path(filepath), lambda handle: handle.buffer.write(content),
                    encoding="utf-8", mode=mode, mkdir=mkdir, replacing=replacing)


def atomic_write_json(
    path: Union[str, Path],
    data: Any,
    *,
    indent: int = 2,
    replacing: Optional[Callable[[], ContextManager[None]]] = None,
) -> os.stat_result:
    """Write *data* as JSON to *path* whole or not at all: a temp file (``.<name>.<hex>.tmp`` beside it), then a rename.

    Every write has a temp file of its own, and none outlives a failed write. A rename that is refused because another
    process has the file open is tried again for a while (``replace_file``).

    Returns the file's stat as written, taken before it took its name -- nobody else knows a temp file's name, and a
    rename keeps a file's id and mtime: as long as *path* stats the same, it is this write's file.

    *replacing* makes what is held around each attempt of the rename. What it raises before the rename comes out as it
    is, the target untouched: for a caller that replaces only the file it knows.

    Raises:
        OSError: The write or the rename failed; also for *data* JSON cannot hold (the cause is chained).
    """
    return _atomic_replace(Path(path), lambda handle: json.dump(data, handle, indent=indent, ensure_ascii=False),
                           encoding="utf-8", mode=0o666, mkdir=False, replacing=replacing)


def _atomic_replace(path: Path, write: Callable[[IO[str]], Any], *, encoding: str, mode: int, mkdir: bool,
                    replacing: Optional[Callable[[], ContextManager[None]]]) -> os.stat_result:
    """``write`` into a temp file, then rename it onto *path*. The temp file's stat, taken in between."""
    if mkdir:
        path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.parent / f".{path.name}.{uuid4().hex[:8]}.tmp"
    try:
        try:
            fd = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), mode)
            with os.fdopen(fd, "w", encoding=encoding) as handle:
                write(handle)
        except OSError:
            raise
        except Exception as e:
            raise OSError(f"Failed to write {path.name}: {e}") from e
        written = os.stat(temp_path)
        replace_file(temp_path, path, replacing=replacing)
        return written
    except OSError as e:
        logger.error("Failed to write %s: %s", path, e)
        raise
    finally:
        temp_path.unlink(missing_ok=True)  # not there any more once it has its name


def replace_file(source: Union[str, Path], target: Union[str, Path], *,
                 replacing: Optional[Callable[[], ContextManager[None]]] = None) -> None:
    """``os.replace`` that waits for a while when another process has *target* open; the last refusal is raised, and the
    first one where waiting cannot help.

    For a writer with a temp file of its own. *replacing*: see ``atomic_write_json``.
    """
    for pause in (*_PAUSES, 0.0):
        with (replacing or nullcontext)():
            try:
                os.replace(source, target)
                return
            except PermissionError:
                if not pause or _refuses_for_good(target):
                    raise
        time.sleep(pause)


def _refuses_for_good(target: Union[str, Path]) -> bool:
    """Whether *target* is read-only or a folder, rather than open in another process."""
    try:
        mode = os.stat(target).st_mode
    except OSError:  # being replaced at this moment
        return False
    return stat.S_ISDIR(mode) or not mode & stat.S_IWRITE


def read_json_retrying(path: Union[str, Path]) -> Any:
    """The JSON in *path*, which another process may be replacing at this moment (``_PAUSES``).

    FileNotFoundError is raised at once: callers rely on it meaning "not there".
    """
    def text() -> str:
        with open(path, encoding="utf-8") as handle:
            return handle.read()

    return json.loads(_patiently(text))  # with the file closed: as long as it is open, nobody can replace it


def read_json_object(path: Union[str, Path], *, what: str = "") -> Dict[str, Any]:
    """The JSON object in *path*, or ``{}`` for a file that is missing, unreadable or holds something else.

    A missing file is the normal state of a store that has not been written yet and passes silently; one that cannot be
    read is logged as a warning naming *what* the file is.
    """
    try:
        data = read_json_retrying(path)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning("%scould not read %s (%s)", f"{what}: " if what else "", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def file_fingerprint(path: Path) -> Optional[Tuple[int, int]]:
    """``(mtime_ns, size)`` if the file is there, else None: whether a file was written, not merely that there is one."""
    try:
        st = path.stat()
    except (OSError, ValueError):  # ValueError: a name with a NUL in it
        return None
    return st.st_mtime_ns, st.st_size
