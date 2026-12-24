"""Waiting for work of the run while its events go on.

A run is one async generator: while it awaits a hook, a model call or a pause of its own, nobody hands on the status
lines that come up meanwhile -- the line that says why it waits among them -- unless the wait does.
"""
from __future__ import annotations

import asyncio
from typing import AsyncIterator, Callable, Iterable, Optional

#: Seconds between two looks at the pending events and at the watch.
TICK_S = 0.1


async def events_while(work: asyncio.Future, pending: Callable[[], Iterable[dict]], *,
                       watch: Optional[Callable[[], Iterable[dict]]] = None,
                       tick: float = TICK_S) -> AsyncIterator[dict]:
    """What *pending* hands out, until *work* is done; the caller reads ``work.result()``.

    *watch* is asked once per tick while the work is out: its events go out too, and an exception it raises ends the
    wait. A wait that ends early (that, or a caller that leaves) cancels the work: nobody is left to read it.
    """
    try:
        while not work.done():
            for event in pending():
                yield event
            if watch is not None:
                for event in watch():
                    yield event
            await asyncio.wait({work}, timeout=tick)
        for event in pending():
            yield event
    finally:
        if not work.done():
            work.cancel()
