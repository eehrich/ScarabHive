"""What a rewind will do and what it did: the plan per file and the texts that report it."""

from __future__ import annotations

import logging
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from agent_system.file_rewind import (
    NOTHING,
    PARTIAL,
    REFUSED,
)

from .base import _display, _redirected, _untracked_lines, inside_roots
from .fs import State
from .store import (
    Journal,
)

logger = logging.getLogger(__name__)


class _RewindPlan:
    def __init__(self) -> None:
        self.actions: "OrderedDict[str, Tuple[State, State]]" = OrderedDict()
        #: Per path in ``actions``: the allowed directories of each server that recorded it.
        self.roots: Dict[str, List[Tuple[Path, ...]]] = {}
        #: Unrestorable for a reason that may pass: their record stays.
        self.retry: Set[str] = set()
        #: Paths to be put back under another spelling of their name (case, NFC/NFD).
        self.names: Dict[str, str] = {}
        #: Per planned path: the ids of the rows it was planned from.
        self.ids: Dict[str, List[int]] = {}
        self.restore: List[str] = []
        self.remove: List[str] = []
        self.unchanged: List[str] = []
        self.conflicts: List[Tuple[str, str]] = []
        self.unrestorable: List[Tuple[str, str]] = []
        self.failed: List[Tuple[str, str]] = []
        self.untracked: Dict[str, int] = {}
        self.what = ""
        #: A revert of one checkpoint (or one file of it), not a rewind to before it.
        self.alone = False
        #: A revert of one: a path as spelled on disk -> the first checkpoint that changed it since.
        self.later: Dict[str, int] = {}
        #: A revert of one: a path already as it was -> the later checkpoint for whose sake its record stays.
        self.stays: Dict[str, int] = {}
        #: After a partial rewind to a checkpoint: the number that takes up the rest.
        self.again: Optional[int] = None

    def inside(self, path: str) -> bool:
        """Whether ``path`` may be written now: inside the directories of every
        server that recorded it, and reached without a link -- asked of the disk
        as it is at this moment."""
        groups = self.roots.get(path) or []
        return bool(groups) and not _redirected(path) and all(inside_roots(path, roots) for roots in groups)

    def report(self, status: str, journal: Journal) -> dict:
        refused = status == REFUSED
        restored = [] if refused else [str(Path(p).with_name(self.names[p])) if p in self.names else p
                                       for p in self.restore if p not in {f for f, _ in self.failed}]
        removed = [] if refused else [p for p in self.remove if p not in {f for f, _ in self.failed}]
        result = {
            "status": status,
            "restored": restored,
            "removed": removed,
            "conflicts": [{"path": p, "reason": r} for p, r in self.conflicts],
            "unrestorable": [{"path": p, "reason": r} for p, r in self.unrestorable],
            "failed": [{"path": p, "reason": r} for p, r in self.failed],
            "untracked": [{"tool": t, "count": c} for t, c in sorted(self.untracked.items())],
        }
        result["text"] = _rewind_text(status, self, result)
        return result


def _report(status: str, text: str) -> dict:
    return {"status": status, "restored": [], "removed": [], "conflicts": [], "unrestorable": [],
            "failed": [], "untracked": [], "text": text}


def _paths(items: List[dict], limit: int = 10) -> List[str]:
    lines = [f"    {_display(item['path'])} -- {item['reason']}" for item in items[:limit]]
    if len(items) > limit:
        lines.append(f"    ... and {len(items) - limit} more")
    return lines


def _not_done(plan: _RewindPlan, why: str) -> str:
    what = plan.what
    if not plan.alone:
        return f"Files not rewound to before {what} -- {why}:"
    named = what if " in checkpoint " in what else what.capitalize()   # a path stays as it is written
    return f"{named} not reverted -- {why}:"


def _rewind_text(status: str, plan: _RewindPlan, result: dict) -> str:
    what, alone = plan.what, plan.alone
    lines: List[str] = []
    if status == REFUSED:
        lines.append(_not_done(plan, "nothing was changed"))
        if result["conflicts"]:
            lines.append("  Changed since it wrote them:" if alone else "  Changed outside the agent since it wrote them:")
            lines.extend(_paths(result["conflicts"]))
        if result["unrestorable"]:
            lines.append("  Cannot be put back:")
            lines.extend(_paths(result["unrestorable"]))
        lines.append("  Add 'overwrite' to put back the rest anyway"
                     + (" (the files changed since included)." if alone and result["conflicts"]
                        else " (the files changed outside the agent included)." if result["conflicts"] else "."))
        return "\n".join(lines)
    done = len(result["restored"]) + len(result["removed"])
    partly = status == PARTIAL
    if not done and (result["unrestorable"] or result["failed"]):
        lines.append(_not_done(plan, "nothing was put back"))
    elif status == NOTHING:
        lines.append(f"No file of {what} needed putting back." if alone
                     else f"No file needed putting back since {what}.")
    elif alone:
        lines.append(f"{'Partly reverted' if partly else 'Reverted'} {what}: {len(result['restored'])} put back, "
                     f"{len(result['removed'])} removed.")
    else:
        lines.append(f"Files {'partly ' if partly else ''}rewound to before {what}: "
                     f"{len(result['restored'])} put back, {len(result['removed'])} removed.")
        lines.extend(f"    put back  {_display(p)}" for p in result["restored"][:20])
        lines.extend(f"    removed   {_display(p)}" for p in result["removed"][:20])
        if done > 40:
            lines.append(f"    ({done} in all)")
    if result["unrestorable"]:
        lines.append("  Not put back:")
        lines.extend(_paths(result["unrestorable"]))
    if result["failed"]:
        lines.append("  Could not be written:")
        lines.extend(_paths(result["failed"]))
    if partly:
        recorded = len(plan.retry | {path for path, _ in plan.failed})
        lines.append(f"  Still recorded: {recorded} file(s) -- try again"
                     f"{f' with /rewind {plan.again}' if plan.again else ''} once the reason is gone.")
    if plan.stays:
        lines.append("  Already as it was; still recorded, because a later checkpoint changed it too:")
        lines.extend(_paths([{"path": p, "reason": f"checkpoint {n}"} for p, n in plan.stays.items()]))
    lines.extend(_untracked_lines(result["untracked"]))
    return "\n".join(lines)
