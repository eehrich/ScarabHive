"""A memory limit for each process started for a tool. Without one a tool that runs away grows the page file until the
whole machine stalls; held, its allocations fail and it ends alone. What it starts is held too, each process to the
limit on its own -- not one limit for a tree.

- Windows: a job object with a per-process memory limit (committed memory).
- Linux: RLIMIT_DATA, set from outside with prlimit (private writable memory). It counts reserved address space, not
  use: a sanitizer build (ASan, go test -race) reserves terabytes and cannot start under any limit -- 0 is the way out
  there. A cgroup would count use, but holds a whole tree.
- macOS: nothing. It does not enforce RLIMIT_DATA on mapped memory, and there is no prlimit.

The limit is `processes.memory_limit_gb` (0: none), fixed when the first process is held: a change needs a restart. Held
is what goes through here: terminal commands, coding CLIs, and what `utils/proctree` starts (git calls, Godot, ffmpeg,
the processes of an eval). A plugin that starts a program by other means calls `confine` itself. The API is not held.
"""
from __future__ import annotations

import contextlib
import ctypes
import functools
import logging
import math
import os
import sys
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)

DEFAULT_LIMIT_GB = 20.0
_PROCESS_MEMORY = 0x100          # JOB_OBJECT_LIMIT_PROCESS_MEMORY
_EXTENDED_LIMITS = 9             # JobObjectExtendedLimitInformation
_SET_QUOTA_AND_TERMINATE = 0x0100 | 0x0001
_PROC = Path("/proc")
#: What the configuration this process loaded says, its includes and layers applied; None before one was loaded.
_loaded_gb: float | None = None


def use_loaded(limit_gb: float) -> None:
    """``processes.memory_limit_gb`` as a start loaded it. No effect once a process was held."""
    global _loaded_gb
    _loaded_gb = limit_gb


@contextlib.contextmanager
def loaded_anew() -> Iterator[None]:
    """Inside, the limit is what the next load says, whatever held before, and that one again afterwards: an eval
    suite's own configuration may name another for the processes of its runs."""
    global _loaded_gb
    before = _loaded_gb
    memory_limit_bytes.cache_clear()
    try:
        yield
    finally:
        _loaded_gb = before
        memory_limit_bytes.cache_clear()


def _bytes(gb: float) -> int:
    """0, no limit, for infinity and what is no number too."""
    return max(0, int(gb * 2**30)) if math.isfinite(gb) else 0


@functools.lru_cache(maxsize=1)
def memory_limit_bytes() -> int:
    """The limit in bytes, 0 for none. A process that loaded no configuration reads the master config and local.yaml
    here; one that does not read leaves the default in force."""
    if _loaded_gb is not None:
        return _bytes(_loaded_gb)
    gb = DEFAULT_LIMIT_GB
    try:
        from agent_system.config.environment import environment_at_restart, expand_env
        from agent_system.config.layers import master_path, master_section
        path = master_path()
        section = master_section(path, "processes")
        if "${" in str(section):
            section = expand_env(section, environ=environment_at_restart(str(path)))
        if isinstance(section, dict) and section.get("memory_limit_gb") is not None:
            gb = float(section["memory_limit_gb"])
    except Exception:  # the start reports a broken config; here the default holds
        logger.debug("processes.memory_limit_gb not read, %s GB holds", gb, exc_info=True)
    return _bytes(gb)


def _kernel32():
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                              ctypes.c_void_p]
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    return k32


def _limit(limit_gb: float | None) -> int:
    """The installation's limit in bytes, or *limit_gb* where that is lower; 0 for none."""
    general = memory_limit_bytes()
    own = _bytes(limit_gb) if limit_gb else 0
    return min(own, general) if own and general else own or general


def limit_job(job, limit_gb: float | None = None) -> bool:
    """Hold every process of *job* (a job handle) to the limit, keeping the job's other limits; whether it is."""
    limit = _limit(limit_gb)
    if os.name != "nt" or not limit or not job:
        return False
    from agent_system.own_console import _JobLimits
    k32 = _kernel32()
    info = _JobLimits()
    if not k32.QueryInformationJobObject(job, _EXTENDED_LIMITS, ctypes.byref(info), ctypes.sizeof(info), None):
        return False
    info.LimitFlags |= _PROCESS_MEMORY
    info.ProcessMemoryLimit = limit
    return bool(k32.SetInformationJobObject(job, _EXTENDED_LIMITS, ctypes.byref(info), ctypes.sizeof(info)))


def confine(pid: int, limit_gb: float | None = None) -> bool:
    """Hold process *pid*, and all it starts from now, to the limit; whether it is held. *limit_gb*: a lower limit
    for a program known to run away, in force also where the installation sets none.

    What it started before this call escapes on Windows and is held on Linux: a sandboxed command is the child of
    a program that starts it at once. One that cannot be held runs without the limit.
    """
    if not _limit(limit_gb):
        return False
    if os.name == "nt":
        job, held = own_job(pid, limit_gb)
        if job:
            close_job(job)
        return held
    if sys.platform.startswith("linux"):
        return _confine_by_rlimit(pid, limit_gb)
    return False


def children(pid: int) -> list[int]:
    """The processes *pid* has started and that are still its own (Linux; empty where the kernel does not say)."""
    found: list[int] = []
    try:
        for thread in (_PROC / str(pid) / "task").iterdir():
            found += map(int, (thread / "children").read_text().split())
    except OSError:  # gone meanwhile
        pass
    return found


def _confine_by_rlimit(pid: int, limit_gb: float | None = None) -> bool:
    """RLIMIT_DATA of *pid* and of what it started, never above the hard limit each has: raising that needs
    privileges it should not. Each before its children are asked for: one started later inherits the limit."""
    limit, pending, held = _limit(limit_gb), [pid], set()
    while pending:
        current = pending.pop()
        if _set_rlimit(current, limit):
            held.add(current)
            pending += [child for child in children(current) if child not in held]
    return pid in held


def _set_rlimit(pid: int, limit: int) -> bool:
    if not sys.platform.startswith("linux"):   # also tells mypy that resource.prlimit exists below
        return False
    import resource  # type: ignore[unreachable,unused-ignore]  # mypy on Windows sees the rest as dead
    try:
        _soft, hard = resource.prlimit(pid, resource.RLIMIT_DATA)
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        resource.prlimit(pid, resource.RLIMIT_DATA, (limit, limit))   # hard too: no child raises it again
        return True
    except (OSError, ValueError):  # gone, or not ours
        logger.debug("Could not hold process %s to a memory limit", pid, exc_info=True)
        return False


def own_job(pid: int, limit_gb: float | None = None) -> tuple[int | None, bool]:
    """(the handle of a new job object with process *pid* in it, whether its processes are held to the limit); no
    handle where Windows refuses. For the caller to close: the job lasts as long as a process is in it."""
    try:
        k32 = _kernel32()
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None, False
        held = limit_job(job, limit_gb)
        process = k32.OpenProcess(_SET_QUOTA_AND_TERMINATE, False, pid)
        assigned = bool(process) and bool(k32.AssignProcessToJobObject(job, process))
        if process:
            k32.CloseHandle(process)
        if assigned:
            return job, held
        k32.CloseHandle(job)
    except Exception:  # without the job the process runs unheld
        logger.debug("Could not put process %s into a job object", pid, exc_info=True)
    return None, False


def end_job(job: int) -> None:
    """End every process of the job."""
    _kernel32().TerminateJobObject(job, 1)


def close_job(job: int) -> None:
    _kernel32().CloseHandle(job)
