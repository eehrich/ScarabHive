"""Threads for what a sign-in waits for: the account store and bcrypt.

Not the event loop's own (``asyncio.to_thread``): those may all be busy with tools that run for minutes, and nobody
could sign in meanwhile. Two pools, because every request with credentials needs a lookup: passwords being hashed,
which anybody can ask for without a login, must not hold those up.
"""
from __future__ import annotations

import asyncio
import contextvars
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, TypeVar

T = TypeVar("T")

_LOOKUPS = ThreadPoolExecutor(max_workers=4, thread_name_prefix="account-lookup")
_ACCOUNT_WORK = ThreadPoolExecutor(max_workers=4, thread_name_prefix="account-work")


async def look_up(call: Callable[..., T], *args: Any) -> T:
    """Who a request is: a read of the account store."""
    return await _run(_LOOKUPS, call, *args)


async def account_work(call: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Checking or hashing a password, and writing to the account store. A call that is cancelled ends the waiting
    only: what has begun runs to its end, what still waits for a thread does not begin."""
    return await _run(_ACCOUNT_WORK, call, *args, **kwargs)


async def _run(pool: ThreadPoolExecutor, call: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    context = contextvars.copy_context()  # as asyncio.to_thread does: the request's ids for the log
    return await asyncio.get_running_loop().run_in_executor(
        pool, functools.partial(context.run, call, *args, **kwargs))
