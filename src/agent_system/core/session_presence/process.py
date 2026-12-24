"""The processes presence deals with: whether one still runs, and how a woken run is started (its depth in the wake
chain, the command, its log). Whether a session is woken is SessionPresence.notify's decision (presence.py)."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Optional, Sequence

import psutil

from ... import own_console
from ...config import settings as config_settings
from ...paths import PROJECT_ROOT, launch_dir, python_path
from ..request_context import run_value

if os.name == "nt":
    import ctypes
    import msvcrt

    # A handle is a pointer: read back as the default c_int it would be cut in half on 64-bit.
    _CreateFileW = ctypes.windll.kernel32.CreateFileW
    _CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
                             ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    _CreateFileW.restype = ctypes.c_void_p

logger = logging.getLogger(__name__)

WAKE_DEPTH_ENV = "HIVE_WAKE_DEPTH"
WAKE_TASK = "You were woken because input is waiting for this session. Read it and act on it."
#: The reason a ring gives when it names none: input written for the session (a message, a reply).
INPUT_WAITING = "input is waiting for this session"


def wake_text(reasons: Sequence[str] = ()) -> str:
    """What a woken turn is told: why it was woken, as the rings said (SessionPresence.take_for_wake). A ring for work
    that ended names it ("sub-agent ab12"); input, or a ring that named nothing, is WAKE_TASK."""
    named = [reason for reason in reasons if reason and reason != INPUT_WAITING]
    if not named:
        return WAKE_TASK
    text = f"You were woken for: {'; '.join(named)}. Look at it and act on it."
    if INPUT_WAITING in reasons:
        text += " Input is waiting for this session as well."
    return text


def alive(pid: Optional[int], started: Optional[float] = None) -> bool:
    """Whether the process runs; with ``started``, whether it is still the same one."""
    if not pid:
        return False
    try:
        process = psutil.Process(pid)
        # Windows has no zombies, and status() there walks every process of the system, too slow for the event loop.
        # pids() leaves out an ended process whose handle someone holds, which Process(pid) still finds.
        if os.name == "nt":
            if pid not in psutil.pids():
                return False
        elif process.status() == psutil.STATUS_ZOMBIE:
            return False
        return started is None or abs(process.create_time() - started) < 1.0
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied:
        return True


def _own_start() -> float:
    """This process's create_time, so ``alive`` recognises its own marker."""
    try:
        return psutil.Process().create_time()
    except psutil.Error:
        return 0.0


#: The depth of a run woken inside this process (api/woken_runs.py). Everything it starts inherits the context, through
#: the MCP gateway too (run_value), so a ring for that work is judged at the depth of the run it came from. A woken
#: PROCESS carries its depth in HIVE_WAKE_DEPTH instead.
_WOKEN_DEPTH: ContextVar[int] = run_value(ContextVar("hive_woken_depth", default=0))


def woken_at(depth: int) -> None:
    """The run of the current task (and everything it starts) was woken at ``depth``."""
    _WOKEN_DEPTH.set(depth)


def _process_depth() -> int:
    try:
        return int(os.environ.get(WAKE_DEPTH_ENV) or 0)
    except ValueError:
        return 0


def woken_process() -> bool:
    """Whether this PROCESS is a woken run (``agent-cli run --woken``): one that ends with its turn and takes the
    work it starts with it. Not a turn woken inside the API (woken_at), whose process goes on."""
    return _process_depth() > 0


def wake_depth() -> int:
    """How many wakes led to the run of the current task."""
    return _WOKEN_DEPTH.get() or _process_depth()


#: (session id, user) of every session this process has run.
_ran_here: set[tuple[str, str]] = set()


def runs_here(session_id: str, user_id: str) -> None:
    """This process runs the session: woken again from here, it goes on in this one's folder."""
    _ran_here.add((session_id, user_id))


def wake_command(session_id: str, user_id: str) -> list[str]:
    """agent-cli continuing the session from its file, on its stored agent and profile. --woken: it steps aside
    quietly when the session turns out to be taken."""
    # -P: not the folder it starts in first on the module path, which its commands may write.
    return [sys.executable, "-P", "-m", "agent_system.agent_cli", "--raw", "run", WAKE_TASK,
            "--session", session_id, "--session-user", user_id, "--woken"]


def _wake_log() -> Any:
    """Where a woken run's stderr goes, the one place that says why a wake failed; DEVNULL when it cannot be opened.
    Appended to: two wakes can overlap. Not its stdout, the answer, which is in the session file."""
    try:
        path = PROJECT_ROOT / "logs" / "agent-wake.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        return _append_handle(path)
    except OSError as exc:
        logger.warning("Session presence: no wake log (%s); stderr is discarded", exc)
        return subprocess.DEVNULL


#: CreateFileW, for a handle that appends (winnt.h, fileapi.h).
_FILE_APPEND_DATA = 0x0004
_FILE_SHARE_READ_WRITE = 0x0003
_OPEN_ALWAYS = 4


def _append_handle(path: Path) -> Any:
    """A handle whose every write lands at the end, whatever other handles do, in the child that inherits it too.

    On Windows ``open(path, "ab")`` appends only in this process's C runtime: a child writes at the handle's own
    offset, over the lines of a wake beside it. FILE_APPEND_DATA appends in the file system, as O_APPEND does.
    """
    if os.name != "nt":
        return open(path, "ab")
    handle = _CreateFileW(str(path), _FILE_APPEND_DATA, _FILE_SHARE_READ_WRITE,
                          None, _OPEN_ALWAYS, 0, None)
    # INVALID_HANDLE_VALUE is -1, which comes back as the unsigned pointer it is.
    if not handle or handle == (1 << (8 * ctypes.sizeof(ctypes.c_void_p))) - 1:
        raise ctypes.WinError()
    return os.fdopen(msvcrt.open_osfhandle(handle, os.O_APPEND), "wb")


def spawn_wake(session_id: str, user_id: str, depth: int) -> tuple[int, float]:
    """Start the woken run on its own, out of sight; returns its (pid, create_time).

    CREATE_NO_WINDOW, not DETACHED_PROCESS: a detached process has no console, and Windows would open a window for
    every console program it starts, one per stdio tool server.
    """
    detach = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
              if os.name == "nt" else {"start_new_session": True})
    env = {**os.environ, WAKE_DEPTH_ENV: str(depth)}
    from ...auth import security  # here only: the auth stack is no concern of a process that never wakes
    if security.AUTH_ENFORCED or config_settings.AUTH_REQUIRED_BY_WAKER:
        # The run reads the config from disk, where auth may be off by now while this API enforces it until a restart.
        # It acts for a user of this API and judges them as the API does, and so do the runs it wakes.
        env[config_settings.AUTH_REQUIRED_ENV] = "1"
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = python_path()
    # The woken run's relative paths, and the workspace of its terminals. A session another process ran (a message
    # from one agent to another) was not working in this one's folder; where it was is not recorded.
    start = launch_dir() if (session_id, user_id) in _ran_here else PROJECT_ROOT
    errors = _wake_log()
    try:
        # Out of the job an API on a console of its own dies with.
        process = own_console.popen_outliving(
            wake_command(session_id, user_id), cwd=start if start.is_dir() else PROJECT_ROOT,
            env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors,
            memory_limited=False,   # an agent run, as unlimited as the API that woke it
            **detach)
    finally:
        # The child has its own handle by now.
        if errors is not subprocess.DEVNULL:
            errors.close()
    try:
        return process.pid, psutil.Process(process.pid).create_time()
    except psutil.Error:  # gone already
        return process.pid, 0.0
