"""Model calls of this process that wait for room on the machine, by the request of the run they belong to.

A coding CLI's run does not start while the machine is short of memory, and its model call waits for room
instead of moving its chain on (llm_coding_cli). Such a run is not stuck: a wait for it -- a sub-agent
manager's -- does not time out on it, as it does not on one that only waits for the network
(network_state.py). Nothing here bounds the wait: the call's own does (the agent's llm_task_max_iterations).
"""
from __future__ import annotations

import contextlib
import threading
from collections import Counter
from typing import Iterator

_lock = threading.Lock()   # the agent loops of a process can run on more than one event loop
#: request id -> calls of it waiting now
_waiting: Counter[str] = Counter()


@contextlib.contextmanager
def waiting(request_id: str) -> Iterator[None]:
    """While the block runs, a call of *request_id* waits for room."""
    with _lock:
        _waiting[request_id] += 1
    try:
        yield
    finally:
        with _lock:
            _waiting[request_id] -= 1
            if _waiting[request_id] <= 0:
                del _waiting[request_id]


def waiting_in(request_id: str) -> bool:
    """Whether a call of *request_id*, or of a run below it (its id followed by ``_``), waits for room now."""
    if not request_id:
        return False
    below = f"{request_id}_"
    with _lock:
        return any(r == request_id or r.startswith(below) for r in _waiting)
