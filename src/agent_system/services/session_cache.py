"""What a ``SessionManager`` keeps of its sessions in memory, and what it has seen of their files.

Two things, each bounded on its own: copies of recently used sessions, so that
a load need not read the file again, and the mark of each session's file (id,
mtime, size) as this process last had it, which ``SessionManager.changed_on_disk``
holds the file against.

For the event loop only. It takes no lock: every method is synchronous, so no
other task gets between its steps.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

#: A session file's id, mtime and size (session_store._disk_mark); None where it could not be read.
Mark = Optional[tuple[int, int, int]]

logger = logging.getLogger(__name__)


class SessionCache:
    """The session copies and seen stamps of one ``SessionManager``."""

    #: How many sessions keep what was seen of them (changed_on_disk). A stamp does not grow old -- the file is
    #: newer than it or not -- so it goes only when newer ones push it out.
    SEEN_KEPT = 10000

    def __init__(self) -> None:
        # In-memory cache: {session_id: (session_data, when cached, the file's mark as read or written)}
        self.entries: Dict[str, tuple[Dict[str, Any], float, Mark]] = {}
        # The file as this process last had it: its own writes, and a load read into a tracker (mark_seen).
        # Apart from the cache: a load that only shows a session caches it, but does not count as seen -- it
        # would hide from changed_on_disk what another process wrote.
        self.seen: dict[str, tuple[int, int, int]] = {}
        self.ttl = 300  # seconds
        self.max_size = 200

    def fresh(self, session_id: str) -> Optional[tuple[Dict[str, Any], float, Mark]]:
        """The cached copy of a session, when it was cached and its file's mark; None when there is none younger than
        the TTL."""
        cached = self.entries.get(session_id)
        if cached is not None and time.time() - cached[1] < self.ttl:
            return cached
        return None

    def put(self, session_id: str, session_data: Dict[str, Any], mark: Mark) -> None:
        """Cache a copy just read from the file, *mark* taken before the read. Not seen: see ``mark_seen``."""
        self.entries.pop(session_id, None)
        self.cleanup()
        self.entries[session_id] = (session_data, time.time(), mark)

    def wrote(self, session_id: str, session_data: Dict[str, Any], mark: Mark) -> None:
        """Cache a copy this process just wrote, *mark* its file as written; what it wrote is seen."""
        self.put(session_id, session_data, mark)
        self.saw(session_id, mark)

    def drop(self, session_id: str) -> None:
        """A deleted session: neither its copy nor its stamp stays."""
        self.entries.pop(session_id, None)
        self.seen.pop(session_id, None)

    def cleanup(self) -> None:
        """Make room for one entry: remove expired ones, then evict the oldest-cached while full.

        Oldest by when a copy was put or written: a hit in ``fresh`` does not renew it, so this is not an LRU.
        """
        now = time.time()

        expired = [
            sid for sid, (_, ts, _mark) in self.entries.items()
            if now - ts > self.ttl
        ]
        for sid in expired:
            del self.entries[sid]

        if expired:
            logger.debug(f"SessionManager: Cleaned up {len(expired)} expired cache entries")

        while len(self.entries) >= self.max_size:
            oldest = min(self.entries.keys(), key=lambda k: self.entries[k][1])
            del self.entries[oldest]
            logger.debug(f"SessionManager: Evicted cache entry {oldest} (oldest cached)")

    def mark_seen(self, session_id: str) -> None:
        """The session's last load went into a tracker: what it read counts as seen (changed_on_disk)."""
        cached = self.entries.get(session_id)
        if cached is not None:
            self.saw(session_id, cached[2])

    def saw(self, session_id: str, mark: Mark) -> None:
        self.seen.pop(session_id, None)
        if mark is None:
            return  # the file could not be looked at: no answer (changed_on_disk None) instead of an older one
        self.seen[session_id] = mark
        while len(self.seen) > self.SEEN_KEPT:
            del self.seen[next(iter(self.seen))]

    def clear(self) -> None:
        """Forget every copy and every stamp."""
        self.entries.clear()
        self.seen.clear()

    def stats(self) -> Dict[str, Any]:
        """Size, bounds and the cached session ids (SessionManager.get_cache_stats)."""
        return {
            "size": len(self.entries),
            "max_size": self.max_size,
            "ttl_seconds": self.ttl,
            "entries": list(self.entries.keys())
        }
