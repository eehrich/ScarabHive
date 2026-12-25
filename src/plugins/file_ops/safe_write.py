"""Changing the disk safely: whole writes through a temp file, one call at a time per path, moves and deletes that
leave no half behind, secrets refused."""
from __future__ import annotations

import asyncio
import contextlib
import errno
import functools
import logging
import os
import secrets
import shutil
import stat
import sys
import threading
import time
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, Iterable, List, Optional

from agent_system.utils.path_sandbox import holds_secrets, is_link, is_secret, is_way_to_secrets

from .security import SecurityError, repository_place

logger = logging.getLogger(__name__)

_WINDOWS = os.name == "nt"
if _WINDOWS:
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.ReplaceFileW.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                                       wintypes.LPVOID, wintypes.LPVOID)
    _kernel32.ReplaceFileW.restype = wintypes.BOOL
    _kernel32.SetFileAttributesW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD)
    _kernel32.SetFileAttributesW.restype = wintypes.BOOL
    _kernel32.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                      wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    _kernel32.CreateFileW.restype = wintypes.HANDLE
    _kernel32.SetFileInformationByHandle.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    _kernel32.SetFileInformationByHandle.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)

#: ERROR_SHARING_VIOLATION and ERROR_LOCK_VIOLATION: somebody has the file open.
_IN_USE = frozenset({32, 33})

#: How long a change is tried again while Windows refuses it because somebody has the file open.
_PATIENCE_SECONDS = 2.0

#: Bytes of the file's name a temp name keeps (".<name>.<12 hex>.tmp"): at most
#: 218 bytes, under the 255 a file system allows for one name.
_TEMP_NAME_KEEP = 200


def _secrets_refused(*paths: Path) -> Optional[Dict[str, Any]]:
    """The error for a delete, move or rename that would touch a private file
    (config/*.env, data/users.db, data/sessions) or a link one is reached over, else None."""
    for path in paths:
        if is_secret(path) or is_way_to_secrets(path) or (not is_link(path) and holds_secrets(path)):
            return {
                "status": "error",
                "error": f"Access to the installation's private files (secrets, user store, sessions) is refused: {path}",
                "error_type": "PermissionError",
                "path": str(path),
            }
    return None


# --- one call at a time --------------------------------------------------------------------------------------------

class _Claim:
    """The paths one call changes, or only reads, from the moment it asks for them until it is through.
    ``async with`` waits for the earlier ones it meets and for nothing else, so no two wait for each other and none
    is overtaken."""

    def __init__(self, paths: Iterable[Any], changes: bool = True, session: Optional[str] = None):
        self.keys = {os.path.normcase(os.path.abspath(repository_place(p) if changes else p)) for p in paths}
        self.changes = changes
        self.session = session
        self.over = asyncio.Event()

    async def __aenter__(self) -> "_Claim":
        earlier = [other for other in _CLAIMS if other.meets(self)]
        _CLAIMS.append(self)
        try:
            for other in earlier:
                await other.over.wait()
        except BaseException:
            self._let_go()
            raise
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        self._let_go()

    def _let_go(self) -> None:
        _CLAIMS.remove(self)
        self.over.set()

    def holds(self, other: "_Claim") -> bool:
        """Whether what ``other`` asks for is this claim's already."""
        return other.keys <= self.keys and (self.changes or not other.changes)

    def meets(self, other: "_Claim") -> bool:
        """Whether a path of the one is, holds or lies in a path of the other, and one of the two changes it."""
        return (self.changes or other.changes) and any(
            a == b or a.startswith(os.path.join(b, "")) or b.startswith(os.path.join(a, ""))
            for a in self.keys for b in other.keys)


#: Every claim held or waited for, in the order the calls came.
_CLAIMS: List[_Claim] = []

#: The claim of the tool call that runs here (_in_call_order).
_OF_THE_CALL: ContextVar[Optional[_Claim]] = ContextVar("file_ops_claim_of_the_call", default=None)


def _in_call_order(places: Callable[[Any, Dict[str, Any]], Iterable[Path]], changes: bool = True):
    """The decorated tool holds the paths its call names (``places`` reads them from the parameters) from its first
    moment to its last. A step's calls start in their order: what waits before it asks for its paths -- a write looks
    at the file first -- is overtaken, and a read_file behind an edit showed the text before it. Looked at only once
    the calls before are through, a file they made is there, too."""
    def wrap(tool):
        @functools.wraps(tool)
        async def held(self, params: Dict[str, Any]) -> Dict[str, Any]:
            try:
                claim = _Claim(places(self, params), changes, params.get("_session_id"))
            except (SecurityError, ValueError, OSError):  # the tool itself says what is wrong with them
                return await tool(self, params)
            async with claim:
                token = _OF_THE_CALL.set(claim)
                try:
                    return await tool(self, params)
                finally:
                    _OF_THE_CALL.reset(token)
        return held
    return wrap


async def _changes_before(session: Optional[str], *folders: Path) -> None:
    """Wait for the changes below ``folders`` that ``session`` called earlier. Without a claim: a search may take
    long, and a write behind it, of any session, does not wait for it."""
    looks = _Claim(folders, changes=False)
    for other in [claim for claim in _CLAIMS if claim.session == session and claim.meets(looks)]:
        await other.over.wait()


def _one_writer_per_path(named=lambda path, *rest: (path,), changes: bool = True):
    """The decorated method one call at a time per path it changes (``named`` names them from its
    arguments), in this process. With ``changes`` off it only reads them, and waits for writers alone.

    The tool calls of one step run side by side (one task each): two replace_string_in_file on one
    file both read it, each wrote the file whole with its own edit, and both said success. A move or
    rename holds its target too: a create of that name checked "not there", the move landed, and the
    create's temp replaced it. A folder counts with everything below it: deleted or renamed beside a
    write inside, it takes the write's temp along. Module-wide, not per instance: instances may share a
    tree.

    A tool holds its paths already (_in_call_order), and what it let in after the wait has to be what it holds.
    Without a tool the method waits itself.

    The method takes ``judge`` besides, the check that let its paths in: another call, or another program, may have
    put a link in the place of a folder above them since, or the rest of a git repository beside them. So they are
    judged again right before the method runs, and have to be the same paths still.
    """
    def elsewhere(path: Any) -> SecurityError:
        return SecurityError(f"{path} leads somewhere else by now: another call changed what is there. "
                             "Nothing was done. List the folder before the next try.")

    def wrap(method):
        @functools.wraps(method)
        async def held(self, *args, judge: Optional[Callable[[str], Path]] = None, **kwargs):
            paths = named(*args)
            claim = _Claim(paths, changes)
            of_the_call = _OF_THE_CALL.get()
            held_already = of_the_call is not None and not of_the_call.over.is_set()
            if held_already and not of_the_call.holds(claim):
                raise elsewhere(paths[0])
            async with contextlib.nullcontext() if held_already else claim:
                for path in paths if judge is not None else ():
                    if judge(str(path)) != path:
                        raise elsewhere(path)
                return await method(self, *args, **kwargs)
        return held
    return wrap


#: The answer of _in_thread's worker for a work it did not begin.
_UNDONE = object()


async def _in_thread(work: Callable[[threading.Event], Any]) -> Any:
    """``work(stop)`` in a worker thread. A cancel sets ``stop``, waits for the work to end and is raised then:
    raised at once, the thread would go on changing the disk after the call's paths are free for the next one."""
    stop = threading.Event()
    # Cancelled while it waits for a free thread, it does not start at all.
    running = asyncio.get_running_loop().run_in_executor(None, lambda: _UNDONE if stop.is_set() else work(stop))
    cancelled: Optional[asyncio.CancelledError] = None
    while not running.done():
        try:
            await asyncio.wait({running})
        except asyncio.CancelledError as exc:
            cancelled = exc
            stop.set()
    if cancelled is not None:
        # For the caller: the change, or a part of it, is on the disk all the same (WriteTools._own_change).
        failure = running.exception()
        cancelled.went_through = failure is None and running.result() is not _UNDONE
        cancelled.partly = getattr(failure, "partly", False)
        raise cancelled
    return running.result()


async def _to_the_end(work: Coroutine[Any, Any, None]) -> None:
    """Await ``work`` whole; a cancel is raised once it is through."""
    task = asyncio.ensure_future(work)
    cancelled: Optional[asyncio.CancelledError] = None
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError as exc:
            cancelled = exc
    if cancelled is not None:
        raise cancelled
    task.result()


def _patiently(action: Callable[[], Any], stop: threading.Event) -> Any:
    """``action()``, on Windows tried again for _PATIENCE_SECONDS while it is refused: a reader's open handle -- a
    read_file of the same step, a virus scanner -- denies every rename and delete, and is gone in a moment."""
    deadline = time.monotonic() + _PATIENCE_SECONDS
    pause = 0.01
    while True:
        try:
            return action()
        except PermissionError:
            if not _WINDOWS or time.monotonic() + pause > deadline or stop.wait(pause):
                raise
            pause = min(pause * 2, 0.05)


# --- the read-only attribute of Windows ----------------------------------------------------------------------------

def _read_only_attributes(path: Path | str) -> int:
    """The attributes of an entry of Windows that has the read-only one, a link's own; 0 for any other."""
    try:
        attributes = getattr(os.lstat(path), "st_file_attributes", 0)
    except OSError:
        return 0
    return attributes if attributes & stat.FILE_ATTRIBUTE_READONLY else 0


def _read_only_refused(path: Path) -> Optional[Dict[str, Any]]:
    """The error for changing the text of a file with the read-only attribute, else None. (POSIX asks the folder,
    not the file, whether it may be replaced.)"""
    if not _read_only_attributes(path):
        return None
    return {
        "status": "error",
        "error": f"{path.name} is read-only: nothing was changed. Its read-only attribute has to be cleared first "
                 f"(attrib -R): {path}",
        "error_type": "PermissionError",
        "file_path": str(path),
    }


def _delete_read_only(path: Path | str) -> bool:
    """Delete an entry in spite of its read-only attribute, which stays with the file's other names (hard links).
    False where the disk or an older Windows cannot."""
    handle = _kernel32.CreateFileW(str(path), 0x10000, 7, None, 3, 0x02200000, None)  # DELETE; the link, not its target
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        how = wintypes.DWORD(0x1 | 0x2 | 0x10)   # delete, the name gone at once, read-only or not
        done = _kernel32.SetFileInformationByHandle(handle, 21, ctypes.byref(how), ctypes.sizeof(how))
        error = 0 if done else ctypes.get_last_error()
    finally:
        _kernel32.CloseHandle(handle)
    if error and error not in (1, 50, 87):   # not one of: function unknown, not supported, parameter unknown
        raise ctypes.WinError(error)
    return not error


def _remove(remove: Callable[[Any], Any], path: Path | str) -> None:
    """``remove(path)`` (os.unlink, os.rmdir), also where Windows refuses it for the read-only attribute: POSIX
    deletes such an entry, and every git clone holds hundreds."""
    try:
        remove(path)
        return
    except PermissionError:
        attributes = _read_only_attributes(path)
        if not attributes:
            raise
    if _delete_read_only(path):
        return
    _kernel32.SetFileAttributesW(str(path), attributes & ~stat.FILE_ATTRIBUTE_READONLY)
    try:
        remove(path)
    except OSError:
        _kernel32.SetFileAttributesW(str(path), attributes)
        raise


def _clear_away(path: Path) -> None:
    """A name this call made beside a file, gone where it still is; one that cannot go is logged."""
    try:
        _patiently(lambda: _remove(os.unlink, path), threading.Event())
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning(f"Could not remove the temp file {path}: {exc}")


def _remove_tree(path: Path, stop: threading.Event) -> None:
    """The folder and all in it; a link in it goes, what it points to stays. What somebody else removes meanwhile is
    gone as well. The error it ends with says whether something is gone already (``partly``)."""
    def failed(remove, entry, error):
        error = error[1] if isinstance(error, tuple) else error
        if not isinstance(error, FileNotFoundError):
            raise error

    partly = not _WINDOWS   # rmtree does not say
    folders: List[str] = [str(path)]
    try:
        if not _WINDOWS:   # by file descriptors: nobody can put a link in the place of a folder on the way
            # onexc from 3.12 on, where onerror is deprecated; the project runs on 3.11 too
            shutil.rmtree(path, **({"onexc": failed} if sys.version_info >= (3, 12) else {"onerror": failed}))
            return
        for folder in folders:   # grows on the way
            if is_link(folder):
                raise OSError(errno.ELOOP, "A link has taken the place of the folder", folder)
            with contextlib.suppress(FileNotFoundError):
                for entry in list(os.scandir(folder)):
                    if stop.is_set():
                        raise InterruptedError(errno.EINTR, "The delete was cancelled")
                    if entry.is_dir(follow_symlinks=False) and not is_link(entry.path):
                        folders.append(entry.path)
                        continue
                    with contextlib.suppress(FileNotFoundError):
                        _patiently(lambda: _remove(os.unlink, entry.path), stop)
                    partly = True
        for folder in reversed(folders):
            with contextlib.suppress(FileNotFoundError):
                _patiently(lambda: _remove(os.rmdir, folder), stop)
            partly = True
    except OSError as exc:
        exc.partly = partly
        raise


# --- parent folders ------------------------------------------------------------------------------------------------

def _make_parents(path: Path) -> List[Path]:
    """The folders ``path`` lies in, made where they are missing; those this call made, the outermost first."""
    missing: List[Path] = []
    parent = path.parent
    while not parent.exists() and parent != parent.parent:
        missing.append(parent)
        parent = parent.parent
    if parent.exists() and not parent.is_dir():
        raise NotADirectoryError(f"{parent} is a file, not a folder: nothing can lie in it.")
    made: List[Path] = []
    try:
        for folder in reversed(missing):
            try:
                folder.mkdir()
            except FileExistsError:   # another call's, made meanwhile
                continue
            made.append(folder)
    except BaseException:
        _remove_made(made)
        raise
    return made


def _remove_made(made: List[Path]) -> None:
    """The folders _make_parents made, gone again after what they were for failed -- as far as they are empty."""
    for folder in reversed(made):
        try:
            folder.rmdir()
        except OSError:
            return


# --- moving --------------------------------------------------------------------------------------------------------

def _move_entry(source: Path, destination: Path, copy_across: bool, stop: threading.Event) -> None:
    """Rename ``source`` to ``destination``; with ``copy_across`` (a file) copied where they lie on two drives.

    Only then, not after any failed rename as shutil.move does: a file another program holds open would be copied, not
    be removed, and stand in both places. A move that fails leaves the source and nothing else."""
    try:
        _patiently(lambda: os.rename(source, destination), stop)
        return
    except OSError as exc:
        if not copy_across or exc.errno != errno.EXDEV:
            raise
    try:
        shutil.copy2(source, destination)
        if stop.is_set():
            raise InterruptedError(errno.EINTR, "The move was cancelled")
        _patiently(lambda: _remove(os.unlink, source), stop)
    except BaseException as failed:
        # The source goes in one step: while it is there it is whole, and the copy is this call's own.
        if not os.path.lexists(source):
            raise OSError(f"{failed}. {source} is gone: what the move copied of it is {destination}.") from failed
        try:
            with contextlib.suppress(FileNotFoundError):
                _patiently(lambda: _remove(os.unlink, destination), threading.Event())
        except OSError as left:
            raise OSError(f"{failed}. {source} is untouched, but the copy {destination} could not be removed "
                          f"again: {left}") from failed
        raise


# --- writing -------------------------------------------------------------------------------------------------------

def _temp_beside(path: Path) -> Path:
    """A name next to ``path`` that no file has yet.

    The writes used ``<name>.tmp``: a file of that name the person kept beside
    ``<name>`` was overwritten, then deleted with the temp -- and a checkpoint of
    the write, which names only ``<name>``, could not bring it back.
    """
    # The name only shortened: a temp name longer than the file's own failed on
    # names near the file system's limit (255 bytes) that the plain write took.
    kept = os.fsencode(path.name)[:_TEMP_NAME_KEEP].decode("utf-8", "ignore")
    return path.with_name(f".{kept}.{secrets.token_hex(6)}.tmp")


def _take_over(path: Path, temp: Path) -> Path:
    """Give the text in ``temp`` what Windows keeps with the file ``path`` beside its own: the access list, the
    attributes, the creation time, the alternate streams. The name the text has then. PermissionError while somebody
    has the file open; any other failure is logged, and the write goes on without them.

    ReplaceFileW carries them over, but between its two renames the name it replaces is missing, and a reader finds
    no file. So it replaces a second name (a hard link) of the file, and ``path`` changes hands in one rename. What it
    replaced gets a name from here: its own choice stays behind, hidden, where a reader has it open."""
    second, replaced = _temp_beside(path), _temp_beside(path)
    done = False
    try:
        os.link(path, second)
        done = bool(_kernel32.ReplaceFileW(str(second), str(temp), str(replaced), 0, None, None))
        if not done:
            raise ctypes.WinError(ctypes.get_last_error())
        return second
    except OSError as exc:
        if getattr(exc, "winerror", None) in _IN_USE:
            raise
        logger.warning(f"Could not carry the access list and attributes of {path} over: {exc}")
        return temp
    finally:
        _clear_away(replaced)
        if not done:
            _clear_away(second)


def _write_whole(path: Path, content: str, encoding: str, errors: str, keep_mode: bool, stop: threading.Event) -> int:
    """The write of _write_through_temp, in one thread: the bytes written."""
    data = content.encode(encoding, errors)   # before anything is made: the encoding may lack a character
    temp_path = ready = _temp_beside(path)
    # O_EXCL: a name that exists after all is an error -- never a file overwritten, and not deleted either.
    handle = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666)
    try:
        with open(handle, "wb") as f:
            f.write(data)
        if keep_mode:
            try:
                temp_path.chmod(path.stat().st_mode)
            except OSError as exc:
                logger.warning(f"Could not carry the mode of {path} over: {exc}")
            if _WINDOWS and not stop.is_set():
                ready = _patiently(lambda: _take_over(path, temp_path), stop)
        if stop.is_set():
            raise InterruptedError(errno.EINTR, "The write was cancelled")
        _patiently(lambda: os.replace(ready, path), stop)
    finally:
        for name in {temp_path, ready}:   # neither is there any more after a write that went through
            _clear_away(name)
    return len(data)


async def _write_through_temp(path: Path, content: str, encoding: str, keep_mode: bool, errors: str = "strict") -> int:
    """Replace ``path`` whole in one rename, through a temp file of its own; the bytes written.

    ``keep_mode``: the replacement is a new file, and without the old mode an
    executable script comes back without its bit, a 0600 file world-readable --
    for an edit as much as for an overwrite. On Windows the same holds for the
    access list and the attributes.
    """
    return await _in_thread(lambda stop: _write_whole(path, content, encoding, errors, keep_mode, stop))
