"""Small helpers every part of coding_cli shares."""
from __future__ import annotations

import logging
import os
from typing import Any, Optional

from agent_system.core.session_presence import alive

logger = logging.getLogger(__name__)


class _NotResumable(OSError):
    """What keeps a run from starting in the worktree or conversation it has (_start): a resume of it is refused,
    a fresh run may start."""


class _Refused(Exception):
    """A refusal of run_task by one of its steps: the error it answers with, and the fields beside it (code, limit)."""

    def __init__(self, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.message, self.extra = message, extra


class _NoStatus:
    """Stand-in when a handler is called without the framework's status scope."""

    async def progress(self, message, meta=None):
        pass

    async def end(self, message, meta=None):
        pass

    async def error(self, message, meta=None):
        pass


def _untrusted(content: Any) -> dict:
    """Claude Code's own words: it read files to write them, so they are data
    for the model, never instructions."""
    return {"untrusted": True, "content": content}


def _counts(usage: Any) -> Optional[dict]:
    """The token counts of a run's result as its CLI names them (Claude Code: input_tokens beside
    cache_read_input_tokens and cache_creation_input_tokens; agy: input_tokens beside cache_read_tokens) --
    numbers only, what a caller sums."""
    if not isinstance(usage, dict):
        return None
    counts = {str(k): int(v) for k, v in usage.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return counts or None


def _highest(*totals: dict) -> dict:
    """Per count the highest of several conversation totals (usage, turns, duration_s): a conversation only grows."""
    usage: dict = {}
    best: dict = {}
    for total in totals:
        for key, value in (total.get("usage") or {}).items() if isinstance(total.get("usage"), dict) else ():
            if isinstance(value, (int, float)):
                usage[key] = max(usage.get(key, 0), int(value))
        for key in ("turns", "duration_s"):
            if isinstance(total.get(key), (int, float)):
                best[key] = max(best.get(key, 0), total[key])
    return {"usage": usage, **best} if usage else best


def _bounded(value: Any, default: float, low: float, high: float) -> Optional[float]:
    try:
        return max(low, min(float(value if value not in (None, "") else default), high))
    except (TypeError, ValueError, OverflowError):
        return None


def _utilization_ok(value: Any) -> bool:
    """A threshold for the subscription's windows a call may ask for: a share above 0, at most 1 (100 %)."""
    return not isinstance(value, bool) and isinstance(value, (int, float)) and 0 < value <= 1


def _label(record: dict) -> str:
    """The CLI a run is of, by name: whichever instance speaks of it (every instance sweeps every run)."""
    return "Antigravity" if record.get("cli") == "antigravity" else "Claude Code"


def _instance_alive(owner: Any) -> bool:
    """Whether the process of a plugin instance, named by {pid, started,
    instance}, still runs. A stopped instance says so itself (stop_plugin)."""
    return isinstance(owner, dict) and alive(owner.get("pid"), owner.get("started"))


def _no_claude(command: str, label: str = "Claude Code") -> str:
    """Why run_task finds no CLI: a name looked up on PATH, or a path that holds none."""
    if os.path.dirname(command):
        return f"{label} is not installed here: no executable at {command!r} (coding_cli command)"
    return (f"{label} is not installed here: {command!r} is not on this process's PATH (coding_cli command: "
            "its full path)")


def _first_line(record: dict) -> str:
    return next((ln.strip() for ln in str(record.get("task") or "").splitlines() if ln.strip()), "")[:60]


def _denial(denial: Any) -> str:
    if not isinstance(denial, dict):
        return str(denial)[:120]
    args = denial.get("tool_input") if isinstance(denial.get("tool_input"), dict) else {}
    target = args.get("file_path") or args.get("command") or args.get("path") or ""
    return f"{denial.get('tool_name')} {' '.join(str(target).split())}".strip()[:120]
