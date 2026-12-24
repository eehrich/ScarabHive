"""A memory limit for each process started for a tool.

A tool that runs away took the whole machine with it: an objdump reached 154 GB of committed memory, Windows grew
its page file until it ran out, and everything stalled -- the editor first -- until it died. Held to a limit, such a
process fails alone: past it its allocations fail, and it ends with its own out-of-memory error. What it starts from
then on is held too, each process to the limit on its own -- a limit per process, not one for a tree.

- Windows: a job object with a per-process memory limit (committed memory).
- Linux: RLIMIT_DATA, set from outside with prlimit (private writable memory -- heap and anonymous mappings).
  Measured: Claude Code and agy start and run under it. It counts reserved address space, not use: a sanitizer
  build (ASan, go test -race) reserves terabytes and cannot start under any limit -- 0 is the way out there. A
  cgroup would count use, but it holds a whole tree, and the limit is meant for each process on its own.
- macOS: nothing. It does not enforce RLIMIT_DATA on mapped memory, and there is no prlimit.

The limit is `processes.memory_limit_gb` in config.yaml (0: none), read once per process: a change needs a restart.
The API itself is not held to it.
"""
from __future__ import annotations

import ctypes
import functools
import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_LIMIT_GB = 20.0
_PROCESS_MEMORY = 0x100          # JOB_OBJECT_LIMIT_PROCESS_MEMORY
_EXTENDED_LIMITS = 9             # JobObjectExtendedLimitInformation
_SET_QUOTA_AND_TERMINATE = 0x0100 | 0x0001
_PROC = Path("/proc")


@functools.lru_cache(maxsize=1)
def memory_limit_bytes() -> int:
    """The limit in bytes, 0 for none. A config that does not read leaves the default in force."""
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
    except Exception:  # noqa: BLE001 - the start reports a broken config; here the default holds
        logger.debug("processes.memory_limit_gb not read, %s GB holds", gb, exc_info=True)
    return max(0, int(gb * 2**30))


def _kernel32():
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                              ctypes.c_void_p]
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    return k32


def _limit(limit_gb: float | None) -> int:
    """The installation's limit in bytes, or *limit_gb* where that is lower; 0 for none."""
    general = memory_limit_bytes()
    own = int(limit_gb * 2**30) if limit_gb else 0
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
    a program that starts it at once. One that cannot be held runs without the limit, as before.
    """
    if not _limit(limit_gb):
        return False
    if os.name == "nt":
        return _confine_in_job(pid, limit_gb)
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


def _confine_in_job(pid: int, limit_gb: float | None = None) -> bool:
    """A job of its own for *pid*. The job lasts as long as a process is in it, so its handle is closed here."""
    try:
        k32 = _kernel32()
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return False
        try:
            if not limit_job(job, limit_gb):
                return False
            handle = k32.OpenProcess(_SET_QUOTA_AND_TERMINATE, False, pid)
            if not handle:
                return False
            try:
                return bool(k32.AssignProcessToJobObject(job, handle))
            finally:
                k32.CloseHandle(handle)
        finally:
            k32.CloseHandle(job)
    except Exception:  # noqa: BLE001 - without the job the process runs as before
        logger.debug("Could not hold process %s to a memory limit", pid, exc_info=True)
        return False
