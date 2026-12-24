"""How long an audio or video file runs, measured once per file.

Here and not in the LLM layer, because the encoder of an attachment (multimodal_processor) needs the number too, and
utils imports nothing above it.
"""
from __future__ import annotations

import logging
import math
import subprocess
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Callable

logger = logging.getLogger(__name__)

#: For a file whose duration cannot be read: about what a second of it weighs.
AUDIO_BYTES_PER_SECOND = 16 * 1024
VIDEO_BYTES_PER_SECOND = 100 * 1024


@dataclass
class _CacheEntry:
    """A measured duration (None: the file names none) and what tells whether it still holds."""
    duration: float | None
    mtime: float  # of the file when it was measured
    timestamp: float  # when it was measured


class _MediaDurationCache:
    """Thread-safe LRU cache of durations; an entry ends with its TTL or when the file's mtime changes."""

    def __init__(self, max_size: int = 1000, ttl_seconds: float = 3600.0):
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()  # least recently used first
        self._lock = Lock()
        self._max_size = max_size
        self._ttl = ttl_seconds

    def get(self, path: str, mtime: float) -> float | None | type[_CacheEntry]:
        """The duration in seconds, None for a file known to have none, or the ``_CacheEntry`` class for a miss."""
        with self._lock:
            entry = self._entries.get(path)
            if entry is None:
                return _CacheEntry
            if entry.mtime != mtime or time.time() - entry.timestamp > self._ttl:
                del self._entries[path]
                return _CacheEntry
            self._entries.move_to_end(path)
            return entry.duration

    def set(self, path: str, mtime: float, duration: float | None) -> None:
        with self._lock:
            self._entries.pop(path, None)
            while len(self._entries) >= self._max_size:
                self._entries.popitem(last=False)
            self._entries[path] = _CacheEntry(duration=duration, mtime=mtime, timestamp=time.time())


_cache = _MediaDurationCache()


def _cached(path: Path, measure: Callable[[Path], float | None]) -> float | None:
    """``measure(path)``, kept in _cache; None if the file cannot be stat'ed."""
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    # By the reader too: a recording without a duration in its header has none as a video, but decoded as audio it has.
    key = f"{measure.__name__}:{path}"
    duration = _cache.get(key, mtime)
    if duration is _CacheEntry:
        duration = measure(path)
        _cache.set(key, mtime, duration)
    return duration


def _probed(path: Path) -> float | None:
    """The duration ffprobe finds in the file's header, in seconds; None without ffprobe or without one there."""
    try:
        # Only this one entry: the whole report repeats the file's name and tags in UTF-8, and Windows reads it with
        # the console's code page.
        report = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=10).stdout
        duration = float(report)
    except Exception as e:
        logger.debug("No duration from ffprobe for %s: %s", path, e)
        return None
    return duration if 0 < duration < math.inf else None


def _probed_or_decoded(path: Path) -> float | None:
    """From the header, else by decoding the file: a browser's recording has no duration in its header, and a machine
    without ffprobe still has pydub for WAV."""
    duration = _probed(path)
    if duration is not None:
        return duration
    try:
        from pydub import AudioSegment
        return len(AudioSegment.from_file(str(path))) / 1000.0  # pydub counts in milliseconds
    except Exception as e:
        logger.debug("Could not decode %s for its duration: %s", path, e)
        return None


def audio_duration_seconds(path: Path) -> float | None:
    """How long an audio file runs, None when nothing here can read it. May decode the whole file: call it off the
    event loop."""
    return _cached(path, _probed_or_decoded)


def video_duration_seconds(path: Path) -> float | None:
    """How long a video runs, None when its header does not say or ffprobe is not there. Starts a process."""
    return _cached(path, _probed)
