"""What the snapshot area (``<store>/.snapshots/<user>/``) lets go of by itself.

``calls/<id>`` holds the copies of one call under way, ``loose/<key>`` the cache of one directory outside
work trees. Processes of one user share both, so whatever a call may still need is told by files: a call's
folder by its age, a cache by the ``leases`` in it.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Container, Iterator

#: How long a call another process has under way keeps its copies: one older belongs to a process that ended.
LEASE_SECONDS = 86400.0


def leased(leases: Path, but: Container[str] = ()) -> bool:
    """Whether a call, but for those named, has a lease here; one that ran out goes."""
    found = False
    try:
        entries = list(os.scandir(leases))
    except OSError:
        return False
    for entry in entries:
        if entry.name in but:
            continue
        try:
            if entry.stat().st_mtime < time.time() - LEASE_SECONDS:
                os.unlink(entry.path)
            else:
                found = True
        except OSError:
            continue
    return found


def _folders(area: Path, kind: str) -> Iterator[Path]:
    for parent in area.glob(f"*/{kind}"):
        try:
            yield from [child for child in parent.iterdir() if child.is_dir()]
        except OSError:
            continue


def clear_stale_scratch(area: Path, older_than: float = LEASE_SECONDS) -> None:
    """Remove the copies of calls a process never finished (it ended mid-call)."""
    cutoff = time.time() - older_than
    for folder in _folders(area, "calls"):
        try:
            if folder.stat().st_mtime < cutoff:
                shutil.rmtree(folder, ignore_errors=True)
        except OSError:
            continue


def clear_lost_caches(area: Path) -> None:
    """Remove the caches of directories that are gone, but for one a call is looking at."""
    for folder in _folders(area, "loose"):
        if not leased(folder / "leases") and not _still_there(folder):
            shutil.rmtree(folder, ignore_errors=True)


def _still_there(folder: Path) -> bool:
    """Whether the directory a cache was made of exists -- told by its manifest, by the files in it where that
    names none, and by its age when there is no manifest (a first look that ran out of time)."""
    try:
        raw = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        root = raw.get("root") or os.path.commonpath(raw["files"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        try:
            return folder.stat().st_mtime >= time.time() - LEASE_SECONDS
        except OSError:
            return False
    return os.path.isdir(root) or os.path.isfile(root)
