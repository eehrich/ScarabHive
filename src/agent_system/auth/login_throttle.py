"""Failed sign-ins, counted per client address and per account: past the limit the next try waits.

The general rate limit (auth/middleware/rate_limit.py) counts every request of an address -- scripts, icons, the
panels' refresh -- and is off by default; guessing passwords is what this check is for. ``limit`` failures within a
minute, from one address or for one account, make the next try wait a minute; every further ``limit`` failures in
the quarter hour double the wait, up to 15 minutes. A successful sign-in clears the account's count, and of the
address's the failures against that account: those against others stay, or signing in to one's own account between
guesses at others would reset the address (password spraying). Kept in memory: a restart forgets it, and so does a
second process.

Locking an account by failing on purpose is the price of the per-account count: the wait ends by itself after at
most 15 minutes, and the address count keeps one attacker from trying many accounts. An address counts
``ADDRESS_FACTOR`` times the failures an account does: behind a proxy the server does not trust (uvicorn's
FORWARDED_ALLOW_IPS: only the loopback by default, so not a proxy in front of the container), or Docker Desktop's
port forwarding, every client has the same address, and a few people
mistyping would otherwise hold back everyone's sign-in.

Memory: a failure is forgotten after the quarter hour, the whole table is swept once a minute, an account key
keeps at most the length a username may have, and past ``MAX_KEYS`` the oldest keys go first.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, OrderedDict
from typing import List, Optional

#: how long a failure counts towards the growing wait
WINDOW = 15 * 60
#: the longest wait
MAX_WAIT = 15 * 60
#: an address may fail this many times as often as an account before it waits
ADDRESS_FACTOR = 5
#: an account key keeps at most this much of the typed name: a username is at most 50 characters (auth/models.py);
#: an email (sign-in takes one too) sharing its first 50 with another shares their count -- stricter, never weaker
NAME_LENGTH = 50
#: the most keys kept; past it the ones whose last failure is oldest go first, a held account last
MAX_KEYS = 100_000
#: how often the whole table is swept of failures past the window
SWEEP_EVERY = 60


class LoginThrottle:
    """Failures per key ("ip:<address>", "user:<name>"); ``wait`` says how many seconds the next try must wait."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        # in the order of each key's last failure: the front is the oldest
        self._failures: "OrderedDict[str, List[float]]" = OrderedDict()
        self._lock = threading.Lock()
        self._swept = 0.0

    def _sweep(self, now: float) -> None:
        """Drop the keys whose failures are all past the window; past MAX_KEYS, the oldest as well -- an account
        that waits right now only when nothing else is left to drop, so a flood of new keys does not lift its wait.
        Lock held."""
        if now - self._swept >= SWEEP_EVERY:
            self._swept = now
            for key in [key for key, times in self._failures.items() if now - times[-1] >= WINDOW]:
                del self._failures[key]
        excess = len(self._failures) - MAX_KEYS
        if excess <= 0:
            return
        passed_over = 0  # held accounts moved to the back, each at most once a call
        while excess > 0 and passed_over < len(self._failures):
            key = next(iter(self._failures))
            if key.startswith("user:") and self._wait_of(key, self._failures[key], now) > 0:
                self._failures.move_to_end(key)
                passed_over += 1
                continue
            del self._failures[key]
            excess -= 1
        for _ in range(excess):  # only held accounts are left
            self._failures.popitem(last=False)

    def _recent(self, key: str, now: float) -> List[float]:
        times = [moment for moment in self._failures.get(key, []) if now - moment < WINDOW]
        if times:
            self._failures[key] = times
        else:
            self._failures.pop(key, None)
        return times

    def _wait_of(self, key: str, times: List[float], now: float) -> float:
        """Seconds this key's recent failures hold back the next try."""
        limit = self.per_minute * (ADDRESS_FACTOR if key.startswith("ip:") else 1)
        if len([moment for moment in times if now - moment < 60]) < limit and len(times) < 2 * limit:
            return 0.0
        rounds = len(times) // limit  # 1: a minute, 2: two, 3: four ...
        return max(0.0, times[-1] + min(MAX_WAIT, 60 * 2 ** max(0, rounds - 1)) - now)

    def wait(self, keys: List[str], now: Optional[float] = None) -> int:
        """Seconds the next try of these keys must wait (0: it may go ahead)."""
        if self.per_minute <= 0:
            return 0
        now = time.time() if now is None else now
        with self._lock:
            longest = max((self._wait_of(key, self._recent(key, now), now) for key in keys), default=0.0)
        return max(0, int(longest + 0.999))

    def failed(self, keys: List[str], now: Optional[float] = None) -> None:
        if self.per_minute <= 0:  # off: nothing is held back, so nothing is kept
            return
        now = time.time() if now is None else now
        with self._lock:
            for key in keys:
                self._failures[key] = self._recent(key, now) + [now]
                self._failures.move_to_end(key)
            self._sweep(now)

    def succeeded(self, keys: List[str]) -> None:
        """The account's failures go, and the address's failures against it: ``failed`` stamps both keys with the
        same moment, so the account's moments are what to take out of the address's count -- each once, as often
        as the account has it: another account failing at the same moment (the clock ticks in 15 ms on Windows)
        keeps its own."""
        with self._lock:
            own = Counter(moment for key in keys if not key.startswith("ip:")
                          for moment in self._failures.pop(key, []))
            for key in keys:
                if key.startswith("ip:") and key in self._failures:
                    left = []
                    for moment in self._failures[key]:
                        if own[moment] > 0:
                            own[moment] -= 1
                        else:
                            left.append(moment)
                    if left:
                        self._failures[key] = left
                    else:
                        del self._failures[key]


def keys_of(address: str, account: str) -> List[str]:
    """The counts one sign-in touches: its address and the account it names (in lower case, as typed)."""
    return [f"ip:{address or 'unknown'}", f"user:{(account or '').strip().lower()[:NAME_LENGTH]}"]
