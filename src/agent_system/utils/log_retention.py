"""Log lines kept for so many days at most: ``logging.retention_days`` (0, the default, keeps them as
rotation does -- until ``backup_count`` files of ``max_bytes`` are full).

The logs hold who did what: ``logs/security.log`` names every request's user and address, the
process logs name users, sessions and, at DEBUG, what was sent. Rotation by size alone keeps a quiet
installation's lines for months. With a retention:

- a log file whose first line is more than a day old is rotated (by the handler that writes it, under
  its lock, so a process writing it at the same moment loses nothing) -- each rotated file then holds
  about a day;
- a rotated file (``<name>.log.<n>``) last written before the retention is deleted.

So a line is gone ``retention_days`` after it was written, a day later at most. The app does it every
hour; every process does it once when it sets up its logging (``agent-cli`` rotates its own file then).
Only files that rotate are covered: with ``rotation_enabled: false`` the file starts afresh at each
start and is left alone.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from concurrent_log_handler import ConcurrentRotatingFileHandler

logger = logging.getLogger(__name__)

DAY = 86400.0
CHECK_INTERVAL_SECONDS = 3600.0

# Every log line starts with its time: "%(asctime)s ..." writes "2026-12-11 16:46:12,123", local time.
_STAMP = re.compile(rb"(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})")


def first_line_time(path: Path) -> Optional[float]:
    """When the file's first line was written (epoch seconds), or None: no file, empty, no time in front."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(32)
    except OSError:
        return None
    match = _STAMP.match(head)
    if not match:
        return None
    try:
        return datetime.strptime(f"{match[1].decode()} {match[2].decode()}", "%Y-%m-%d %H:%M:%S").timestamp()
    except ValueError:
        return None


def rotated_files(active: Path) -> List[Path]:
    """The rotated copies of a log file: ``<name>.<n>``, gzipped or not."""
    pattern = re.compile(re.escape(active.name) + r"\.\d+(\.gz)?")
    try:
        return [path for path in active.parent.glob(active.name + ".*") if pattern.fullmatch(path.name)]
    except OSError:
        return []


def rotating_handlers() -> List[logging.Handler]:
    """The size-rotating file handlers of this process, on any logger."""
    loggers = [logging.getLogger()] + [one for one in logging.Logger.manager.loggerDict.values()
                                       if isinstance(one, logging.Logger)]
    found: Dict[int, logging.Handler] = {}
    for one in loggers:
        for handler in one.handlers:
            if isinstance(handler, (ConcurrentRotatingFileHandler, RotatingFileHandler)):
                found[id(handler)] = handler
    return list(found.values())


def _older_than_a_day(active: Path, now: float) -> bool:
    started = first_line_time(active)
    return started is not None and started < now - DAY


def _roll(handler: logging.Handler, now: float) -> bool:
    """Rotate the handler's file now, under the lock its writes take. Every rotated copy is kept (the
    retention deletes them by age): ``backup_count`` would otherwise drop the oldest day each time."""
    active = Path(handler.baseFilename)  # type: ignore[attr-defined]
    concurrent = isinstance(handler, ConcurrentRotatingFileHandler)
    if concurrent:
        handler._do_lock()  # the file lock other processes writing this file take too
    else:
        handler.acquire()
    keep = handler.backupCount  # type: ignore[attr-defined]
    try:
        if not _older_than_a_day(active, now):  # another process rotated it meanwhile
            return False
        handler.backupCount = max(keep, len(rotated_files(active)) + 1)  # type: ignore[attr-defined]
        handler.doRollover()  # type: ignore[attr-defined]
        return not _older_than_a_day(active, now)  # a rename Windows refused leaves the file where it was
    except OSError:
        return False
    finally:
        handler.backupCount = keep  # type: ignore[attr-defined]
        if concurrent:
            handler._do_unlock()
        else:
            handler.release()


def keep_logs_within(days: int, *, now: Optional[float] = None,
                     handlers: Optional[Iterable[logging.Handler]] = None) -> Dict[str, int]:
    """Rotate this process's log files that hold a line older than a day, and delete the rotated log
    files (of every ``*.log`` beside them) last written more than ``days`` ago. ``days`` 0: nothing."""
    if days <= 0:
        return {"rotated": 0, "removed": 0}
    now = time.time() if now is None else now
    rotated = removed = 0
    actives = set()
    for handler in rotating_handlers() if handlers is None else handlers:
        active = Path(handler.baseFilename)  # type: ignore[attr-defined]
        actives.add(active)
        if _older_than_a_day(active, now) and _roll(handler, now):
            rotated += 1
    cutoff = now - days * DAY
    # a file just rotated is there again only at its next line: its own name counts all the same
    log_files = set(actives).union(*(active.parent.glob("*.log") for active in actives))
    for log_file in log_files:
        for old in rotated_files(log_file):
            try:
                if old.stat().st_mtime < cutoff:
                    old.unlink()
                    removed += 1
            except OSError:  # gone meanwhile, or held open: the next round
                continue
    if rotated or removed:
        logger.info("log retention (%d days): %d files rotated, %d old ones deleted", days, rotated, removed)
    return {"rotated": rotated, "removed": removed}


async def retention_loop(days: int, interval: float = CHECK_INTERVAL_SECONDS) -> None:
    """The app's: ``keep_logs_within`` now and every ``interval`` seconds."""
    while True:
        try:
            await asyncio.to_thread(keep_logs_within, days)
        except Exception:  # noqa: BLE001 - the next round tries again
            logger.warning("log retention failed", exc_info=True)
        await asyncio.sleep(interval)
