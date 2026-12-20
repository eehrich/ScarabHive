"""``max_concurrent_runs``: so many runs of one sub-agent manager at a time, the others wait in their order."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextvars import ContextVar
from typing import Optional

from agent_system.core.request_context import run_value

#: How often a waiting run looks whether it may start, or is not to run any more.
POLL_SECONDS = 0.2


class _Place:
    """One place in a queue, held by the run that took it and by every run below that one."""

    def __init__(self, queue: RunQueue) -> None:
        self.queue, self.runs = queue, 1


#: The places this run, or one above it, holds. A value of the run: a tool that a coding CLI it runs on calls
#: through the MCP gateway starts its sub-agent below this run too.
_places: ContextVar[tuple[_Place, ...]] = run_value(ContextVar("sub_agent_run_places", default=()))


class RunQueue:
    """The places of one manager, of this process: the runs of all its sessions share them.

    It polls rather than using an ``asyncio.Semaphore``: the runs can be on more than one event loop, the limit
    changes with a config reload, and a run that waits has more than its place to watch for (``gives_up``).

    # ponytail: two managers with a limit each whose agents start each other's can still lock each other out when
    # both are full, each run waiting below one of the other queue. No such pair exists; one queue for both if so.
    """

    def __init__(self, limit: Callable[[], int]) -> None:
        self._limit = limit   # 0: no limit. Asked each time
        self._waiting: deque[object] = deque()
        self._lock = threading.Lock()
        self.running = 0

    def _enter(self, ticket: object) -> Optional[_Place]:
        with self._lock:
            limit = self._limit()
            if limit > 0 and (self.running >= limit or self._waiting[0] is not ticket):
                return None
            self._waiting.remove(ticket)
            self.running += 1
            return _Place(self)

    def _share(self) -> Optional[_Place]:
        with self._lock:
            # one without runs was given back: this is a job its run left behind, and it queues as any other
            place = next((p for p in _places.get() if p.queue is self and p.runs), None)
            if place is not None:
                place.runs += 1
            return place

    def _leave(self, place: _Place) -> None:
        with self._lock:
            place.runs -= 1
            if not place.runs:
                self.running -= 1

    @contextlib.asynccontextmanager
    async def place(self, gives_up: Callable[[], bool],
                    while_waiting: Callable[[], contextlib.AbstractAsyncContextManager[None]],
                    ) -> AsyncIterator[None]:
        """Around one run: starts once there is a place for it, and frees the place at its end.

        A run started below one that has a place here shares it: the run above may wait for it, and with every place
        held by such a run none would ever come free. The place is free once the last run in it has ended, so a job
        in the background below still counts after the run that started it. ``gives_up``: the run is not to wait any
        longer -- it was called off, or is to pause -- and goes on without a place, to end by its own rules.
        ``while_waiting`` is entered only when there is no place at once.
        """
        place = self._share()
        if place is None:
            ticket = object()
            with self._lock:
                self._waiting.append(ticket)
            try:
                place = self._enter(ticket)
                if place is None:
                    async with while_waiting():
                        # asked before every look at the places: the cancel that calls this run off also ends the
                        # ones at work, so a place comes free at the same moment
                        while not gives_up():
                            place = self._enter(ticket)
                            if place is not None:
                                break
                            await asyncio.sleep(POLL_SECONDS)
            except BaseException:
                if place is not None:
                    self._leave(place)
                raise
            finally:
                with self._lock:
                    if ticket in self._waiting:   # called off, or stopped while it waited
                        self._waiting.remove(ticket)
        if place is None:
            yield
            return
        above = _places.set((*_places.get(), place))
        try:
            yield
        finally:
            _places.reset(above)
            self._leave(place)
