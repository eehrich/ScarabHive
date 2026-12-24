"""What the semantic index records about files, pure: stamps and digests, the racy-clean window, what changed
since a pass, the newest finding per path, a pass's progress, and a file read for indexing."""

from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import text_sniff

logger = logging.getLogger(__name__)


#: A stamp this close to the pass that took it proves nothing: a change in
#: the same timestamp tick leaves the mtime as it was (Windows file times
#: move in ticks of up to ~16 ms, ext4's coarse clock in jiffies). git's
#: "racy clean" rule: such an entry counts as changed until a later pass
#: stamps it again. An mtime in the future hides nothing: a change sets another.
_RACY_SECONDS = 2.0


@dataclass(frozen=True)
class _Stamps:
    """What the tree looked like when the last COMPLETE pass ran.

    A semantic search compares these with the disk before it answers: equal
    means nothing the index covers changed, and the search answers at once
    without walking the tree (a walk of the coder tree is 2.6-3.5 s, statting
    every stamp 0.3-0.4 s, measured 12.11.2026).

    Directories carry the structure: their mtime moves when an entry is
    created, copied in (even with an old mtime of its own), renamed or deleted
    -- measured on NTFS, and what POSIX requires. Each one is stamped when the
    walk QUEUES it, before it is scanned, so a change after the stamp moves the
    mtime and one before it is seen by the scan. Files carry their content: a
    content edit moves only the file's own mtime. Ignore files are stamped
    because editing one moves nothing else. Configured roots are stamped even
    when absent (None), so one that appears later counts. The state file is
    stamped because another process may change the index without any file
    changing (a full rebuild after a format change empties the collection).

    Known gaps, as with the pass itself: a change that keeps the mtime (a tool
    that restores it), and the Windows hidden attribute, which moves nothing.
    """

    taken_at: float
    #: Directories, roots and ignore files -> st_mtime_ns, None when absent.
    entries: Dict[str, Optional[int]]
    #: Booked and skipped files -> the mtime the pass booked them with.
    files: Dict[Path, float]
    #: (st_mtime_ns, st_size) of the state file once the pass had written it.
    state: Optional[Tuple[int, int]]
    #: Files the pass could not read: one that opens now counts as changed
    #: (it may well keep its mtime -- a lock going away moves nothing).
    unreadable: Tuple[Path, ...] = ()


def content_digest(chunks: Iterable[bytes]) -> str:
    """The content hash the index keeps per file, of its bytes -- one reading, shared with
    the changed-files notice, which compares a file with what an own write left."""
    digest = hashlib.sha1(usedforsecurity=False)
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()


def latest_per_path(findings: List[Tuple[float, str, str]]) -> List[Tuple[str, str]]:
    """(kind, path) of journal entries, the latest one per path, oldest first."""
    latest: Dict[str, Tuple[float, str]] = {}
    for found, kind, path in findings:
        if path not in latest or found >= latest[path][0]:
            latest[path] = (found, kind)
    return [(kind, path) for path, (found, kind)
            in sorted(latest.items(), key=lambda item: item[1][0])]


def _stat_ns(path: Any) -> Optional[int]:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


def _state_stamp(path: Optional[Path]) -> Optional[Tuple[int, int]]:
    try:
        info = os.stat(path) if path else None
    except OSError:
        return None
    return (info.st_mtime_ns, info.st_size) if info else None


def _changes_since(stamps: _Stamps, state_path: Optional[Path]) -> int:
    """How many stamps the disk no longer matches. Blocking: run it in a thread."""
    racy, now = int((stamps.taken_at - _RACY_SECONDS) * 1e9), time.time_ns()
    changed = 0
    for path, mtime in stamps.files.items():
        try:
            info = os.stat(path)
        except OSError:
            changed += 1
            continue
        if info.st_mtime != mtime or racy <= info.st_mtime_ns <= now:
            changed += 1
    for path, stamp in stamps.entries.items():
        if _stat_ns(path) != stamp or (stamp is not None and racy <= stamp <= now):
            changed += 1
    if _state_stamp(state_path) != stamps.state:
        changed += 1
    changed += sum(1 for path in stamps.unreadable if text_sniff.text_verdict(path) is not None)
    return changed


@dataclass
class _PassProgress:
    """Where the running pass is, for the answer a search gives meanwhile."""

    seq: int
    #: "walking" until the tree is walked and triaged, then "reading".
    phase: str = "walking"
    #: Files read so far, of those the triage found to need reading.
    done: int = 0
    total: int = 0
    started: float = field(default_factory=time.monotonic)
    reading_since: Optional[float] = None

    def eta(self) -> Optional[float]:
        """Seconds still to go at the rate so far; None before there is a rate."""
        if self.phase != "reading" or self.reading_since is None:
            return None
        if self.done >= self.total:
            return 0.0
        if not self.done:
            return None
        elapsed = max(time.monotonic() - self.reading_since, 1e-3)
        return (self.total - self.done) * elapsed / self.done


@dataclass
class _PendingFile:
    """A file read and cut into documents, waiting for its batch to be stored."""

    path: Path
    mtime: float
    digest: str
    ids: List[str] = field(default_factory=list)
    texts: List[str] = field(default_factory=list)
    metadatas: List[Dict[str, Any]] = field(default_factory=list)


def _relative_to(path: Path, root: Path) -> Path:
    """*path* relative to the directory it was found under; its name alone if
    it does not lie there (a walk that followed a link out)."""
    try:
        return path.relative_to(root)
    except ValueError:
        return Path(path.name)
