"""Log lines kept for so many days at most: ``logging.retention_days`` (0, the default: until ``backup_count`` files of
``max_bytes`` are full, which on a quiet installation takes months).

The logs name users, addresses and sessions. With a retention, a log file whose first line is more than a day old is
rotated by the handler that writes it, so that each copy holds about a day, and a copy last written before the retention
is deleted: a line is gone ``retention_days`` after it was written, a day later at most. There can be more copies than
``backup_count`` then. The app does it every hour, every process once when it sets up its logging. A file that does not
rotate (``rotation_enabled: false``) is left alone: it starts afresh at each start.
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

# What "%(asctime)s ..." writes in front of every line: "2026-12-11 16:46:12,123", local time.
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
    """Rotate the handler's file now, under the lock its writes take."""
    active = Path(handler.baseFilename)  # type: ignore[attr-defined]
    concurrent = isinstance(handler, ConcurrentRotatingFileHandler)
    if concurrent:
        handler._do_lock()  # the file lock other processes writing this file take too
    else:
        handler.acquire()
    try:
        if not _older_than_a_day(active, now):  # another process rotated it meanwhile
            return False
        handler.doRollover()  # type: ignore[attr-defined]
        return not _older_than_a_day(active, now)  # a rename Windows refused leaves the file where it was
    except OSError:
        return False
    finally:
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
        due = _older_than_a_day(active, now)
        # A rollover deletes the copy with the number backupCount and moves only those below it: with more copies than
        # that, one day out of the middle. So no fewer than there are, one more for the rotation of today's.
        handler.backupCount = max(handler.backupCount, len(rotated_files(active)) + due)  # type: ignore[attr-defined]
        if due and _roll(handler, now):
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
        except Exception:  # the next round tries again
            logger.warning("log retention failed", exc_info=True)
        await asyncio.sleep(interval)
