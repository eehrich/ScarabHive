"""How many model calls visitors without a login may start: ``auth.llm_security.max_requests_per_hour_anonymous``."""
from __future__ import annotations

import ipaddress
import math
import time
from collections import OrderedDict, deque

HOUR = 3600.0
#: the most clients kept; past it the one that has not started anything for longest goes, and has a new hour
MAX_CLIENTS = 100_000


def _client(address: str) -> str:
    """Whom an address counts for. An IPv6 host picks its address freely within its /64; an IPv4 address written as
    IPv6 (``::ffff:203.0.113.7``) is the IPv4 one: all of those lie in a single /64."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return address
    if isinstance(ip, ipaddress.IPv4Address):
        return address
    if ip.ipv4_mapped is not None:
        return str(ip.ipv4_mapped)
    return str(ipaddress.IPv6Address(int(ip) >> 64 << 64))


class HourlyLimit:
    """Requests per client within the last hour, in memory. Only on the event loop: it takes no lock."""

    def __init__(self, per_hour: int) -> None:
        self.per_hour = per_hour
        # in the order of each client's last counted request: the front is the oldest
        self._times: OrderedDict[str, deque[float]] = OrderedDict()

    def wait(self, address: str) -> int:
        """Counts one request from *address* and says 0, or how many seconds it has to wait for the next; one that
        has to wait does not count."""
        now = time.monotonic()
        while self._times and now - next(iter(self._times.values()))[-1] >= HOUR:
            self._times.popitem(last=False)
        client = _client(address)
        times = self._times.get(client, deque())
        while times and now - times[0] >= HOUR:
            times.popleft()
        if len(times) >= self.per_hour:
            return max(1, math.ceil(times[0] + HOUR - now))
        times.append(now)
        self._times[client] = times
        self._times.move_to_end(client)
        if len(self._times) > MAX_CLIENTS:
            self._times.popitem(last=False)
        return 0
