"""Failed sign-ins, counted per client address and per account: past the limit the next try waits.

The general rate limit (auth/middleware/rate_limit.py) counts every request of an address -- scripts, icons, the
panels' refresh -- and is off by default; guessing passwords is what this check is for. ``limit`` failures within a
minute, from one address or for one account, make the next try wait a minute; every further ``limit`` failures in
the quarter hour double the wait, up to 15 minutes. A successful sign-in clears the account's count and the
address's. Kept in memory: a restart forgets it, and so does a second process.

Locking an account by failing on purpose is the price of the per-account count: the wait ends by itself after at
most 15 minutes, and the address count keeps one attacker from trying many accounts.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from typing import Dict, List, Optional

#: how long a failure counts towards the growing wait
WINDOW = 15 * 60
#: the longest wait
MAX_WAIT = 15 * 60


class LoginThrottle:
    """Failures per key ("ip:<address>", "user:<name>"); ``wait`` says how many seconds the next try must wait."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._failures: Dict[str, List[float]] = defaultdict(list)
        self._lock = threading.Lock()

    def _recent(self, key: str, now: float) -> List[float]:
        times = [moment for moment in self._failures.get(key, []) if now - moment < WINDOW]
        if times:
            self._failures[key] = times
        else:
            self._failures.pop(key, None)
        return times

    def wait(self, keys: List[str], now: Optional[float] = None) -> int:
        """Seconds the next try of these keys must wait (0: it may go ahead)."""
        if self.per_minute <= 0:
            return 0
        now = time.time() if now is None else now
        longest = 0.0
        with self._lock:
            for key in keys:
                times = self._recent(key, now)
                if len([moment for moment in times if now - moment < 60]) < self.per_minute and len(times) < 2 * self.per_minute:
                    continue
                rounds = len(times) // self.per_minute  # 1: a minute, 2: two, 3: four ...
                wait = min(MAX_WAIT, 60 * 2 ** max(0, rounds - 1))
                longest = max(longest, times[-1] + wait - now)
        return max(0, int(longest + 0.999))

    def failed(self, keys: List[str], now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            for key in keys:
                self._recent(key, now)
                self._failures[key].append(now)

    def succeeded(self, keys: List[str]) -> None:
        with self._lock:
            for key in keys:
                self._failures.pop(key, None)


def keys_of(address: str, account: str) -> List[str]:
    """The counts one sign-in touches: its address and the account it names (in lower case, as typed)."""
    return [f"ip:{address or 'unknown'}", f"user:{(account or '').strip().lower()}"]
