"""Writing into a bundle: atomic writes that keep the front matter, and one lock per bundle across threads and processes."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List

from filelock import FileLock

from . import core
from .base import OUTSIDE_CONTENT_KEY, _outside_of

logger = logging.getLogger(__name__)


def _atomic_write(path: Path, text: str) -> None:
    """Write via tmp-file + replace so a reader never sees a half-written file
    and a crash can't truncate the target (bundles are git-versioned).

    The temp name carries pid and thread id. A FIXED name would be worse than no
    temp file at all under concurrency: two writers would interleave their bytes
    into the SAME scratch file and then both rename it over the target — a
    corrupted concept instead of a merely lost one. On Windows the second
    ``replace`` can also fail outright while the first writer holds the handle.
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    finally:
        # A failed replace must not leave scratch files lying in the bundle.
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:  # pragma: no cover - best effort
                pass


def _keep_frontmatter(index_path: Path, text: str, outside: Iterable[str] = ()) -> str:
    """``text`` under the frontmatter the existing index.md carries, if any.

    The root index declares ``okf_version`` there; a regenerated body alone
    dropped it on every reindex. An index whose lines are descriptions of
    concepts written after outside content (*outside*: what they read) is
    marked as they are, and only while it lists one -- read_concept shows it.
    """
    try:
        old = index_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):  # missing or broken: nothing to keep
        old = ""
    fm, _body, _err = core.parse_frontmatter(old) if old else (None, "", None)
    if fm is not None:
        fm.pop(OUTSIDE_CONTENT_KEY, None)
    if outside:
        fm = fm if fm is not None else {}
        fm[OUTSIDE_CONTENT_KEY] = sorted(set(outside))
    return core.dump_frontmatter(fm, text) if fm else text


def _read_by(bundle: "core.Bundle", paths: Iterable[str]) -> List[str]:
    """What the concepts at *paths* name as read before they were written (OUTSIDE_CONTENT_KEY)."""
    return [source for p in paths for source in _outside_of(bundle.concepts[p].frontmatter)]


#: Cross-process guard file, one per bundle root. It lives IN the bundle on
#: purpose: services run under different accounts (agent-api, a job worker,
#: a developer's CLI), and their temp directories differ — a lock outside the
#: bundle would silently fail to be the same lock.
LOCK_FILENAME = ".okf.lock"


#: Long enough that a slow bundle walk never trips it, short enough that a
#: genuinely wedged holder surfaces as an error instead of hanging the turn.
LOCK_TIMEOUT_S = 30.0


#: In-process serialization, keyed by resolved bundle root. Module-level, not
#: per-server: a parent agent and the sub-agent it spawned may hold different
#: OkfServer instances, and both write the same bundle.
#:
#: A ``threading.Lock``, deliberately NOT an ``asyncio.Lock``: the latter binds
#: itself to the event loop of its first use and raises "bound to a different
#: event loop" on the next one. Two sequential ``asyncio.run()`` calls in one
#: process are enough to trip that, and the bundle path is stable in production
#: so the same lock object is reached again. This one has no loop affinity, and
#: the critical section already runs off the loop anyway.
_bundle_locks: Dict[str, threading.Lock] = {}


_bundle_locks_guard = threading.Lock()


def _lock_for(root: Path) -> threading.Lock:
    with _bundle_locks_guard:
        key = str(root)
        lock = _bundle_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _bundle_locks[key] = lock
        return lock


def _run_locked(root: Path, fn: Callable[[], Any]) -> Any:
    """Run ``fn`` holding both guards, on one thread.

    filelock's bookkeeping is per-thread, so acquire and release must not land
    on different pool threads — hence one call around the whole critical section
    instead of separate awaits for acquire and release.
    """
    root.mkdir(parents=True, exist_ok=True)
    with _lock_for(root):
        with FileLock(str(root / LOCK_FILENAME), timeout=LOCK_TIMEOUT_S):
            return fn()


async def _exclusive(root: Path, fn: Callable[[], Any]) -> Any:
    """Run a read-modify-write on ``root`` serialized against every other writer.

    Both guards are needed and neither is redundant:

    * the **in-process lock** covers this process — parallel tool calls of a
      single turn and spawned sub-agents all run as tasks on one event loop, so
      today's safety rests only on there being no ``await`` between the read and
      the write. Measured: insert one, and 11 of 12 log entries vanish.
    * the **file lock** covers other processes — agent-api, a job worker
      and a developer's CLI share ``data/okf``. Measured: two processes
      appending concurrently lose half the entries (and on Windows ``os.replace``
      raises outright while the other holds the file).

    ``fn`` is synchronous and does the whole read-modify-write; it runs off the
    event loop, so waiting never stalls other turns.
    """
    return await asyncio.to_thread(_run_locked, root, fn)
