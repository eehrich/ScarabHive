"""What a look at what a call changed may cost (``snapshot``, ``work_tree``)."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass


class TooBig(Exception):
    """A tree beyond the limits (or the time): the call is counted instead of recorded."""


@dataclass(frozen=True)
class Limits:
    #: Bytes of one file that are kept (larger: recorded, not restorable).
    file_bytes: int
    #: Files looked at outside work trees, copied from one, or changed in one, per call.
    files: int
    #: Bytes copied per call, and kept in the cache of files outside work trees.
    total_bytes: int
    #: Seconds one look may take (the hooks give up at 60).
    seconds: float = 40.0


class Clock:
    def __init__(self, seconds: float):
        self.until = time.monotonic() + seconds
        self.seconds = seconds

    def check(self) -> None:
        if time.monotonic() > self.until:
            raise TooBig(f"looking took longer than {self.seconds:g} s")


class Budget:
    def __init__(self, limits: Limits):
        self.file_bytes = limits.file_bytes
        self.files = limits.files
        self.left = self.all = limits.total_bytes
        self._lock = threading.Lock()     # work trees are looked at side by side

    def take(self, size: int) -> None:
        with self._lock:
            self.left -= size
            self.fits(0)

    def spares(self, size: int) -> bool:
        """Whether ``size`` bytes leave half of all for what has to be copied."""
        return self.left - size >= self.all // 2

    def fits(self, size: int) -> None:
        if size > self.left:
            raise TooBig("more bytes to copy than the limit allows")
