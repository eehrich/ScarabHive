"""Methods of one object that take turns."""
from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any


def synchronized(method: Callable[..., Any]) -> Callable[..., Any]:
    """``method`` under the lock its object keeps in ``_lock``; a reentrant one when such methods call each other.

    For a store on one sqlite3 connection (``check_same_thread=False``) that the event loop reads while worker threads
    (``asyncio.to_thread``) write: used by two threads at once it fails with "recursive use of cursors" or mixes their
    results.
    """
    @functools.wraps(method)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper
