"""Reading a provider's streamed answer: its parts, its lines, its events' data.

A stream ends at once on the user's cancel, and one that falls silent raises
``httpx.ReadTimeout``, which the request loops retry like any dropped connection.
"""
from __future__ import annotations

import asyncio
import codecs
import contextlib
import time
from typing import Any, AsyncIterator, Optional

import httpx

from agent_system.llm.retry_utils import execute_with_cancellation

__all__ = ["StreamWatch", "open_stream", "read_events", "read_lines"]


class StreamWatch:
    """Waits for the next part of a stream, but not past the user's cancel.

    A token looked at only between two parts holds a stop up until the next one arrives, and a
    model that thinks without sending stays silent for minutes.
    """

    def __init__(self, cancellation_token: Any) -> None:
        self._token = cancellation_token
        wait = getattr(cancellation_token, "wait_for_cancellation", None)
        self._cancelled = asyncio.ensure_future(wait()) if callable(wait) else None

    def __enter__(self) -> "StreamWatch":
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._cancelled is not None:
            self._cancelled.cancel()

    def check(self) -> None:
        """Raise ``CancelledError`` once the user has cancelled."""
        if self._token is not None and self._token.is_cancelled:
            raise asyncio.CancelledError("Request cancelled by user")

    async def next(self, parts: AsyncIterator[Any], timeout: Optional[float] = None) -> Any:
        """The next of *parts* (``StopAsyncIteration`` at their end), at most *timeout* seconds away."""
        self.check()
        step = asyncio.ensure_future(parts.__anext__())
        try:
            waited_for = {step} if self._cancelled is None else {step, self._cancelled}
            await asyncio.wait(waited_for, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            if step.done():
                return step.result()
        finally:
            if not step.done():
                step.cancel()
                with contextlib.suppress(BaseException):
                    await step
        self.check()
        raise httpx.ReadTimeout(f"Stream stalled - no data for {timeout:g}s")


@contextlib.asynccontextmanager
async def open_stream(http: httpx.AsyncClient, method: str, url: str, cancellation_token: Any = None,
                      **request: Any) -> AsyncIterator[httpx.Response]:
    """``http.stream``, except that a cancel also ends the wait for the head of the answer."""
    response = await execute_with_cancellation(
        http.send(http.build_request(method, url, **request), stream=True), cancellation_token)
    try:
        yield response
    finally:
        await response.aclose()


async def read_lines(response: Any, cancellation_token: Any = None,
                     read_timeout: Optional[float] = None) -> AsyncIterator[str]:
    """The lines of a streamed answer, an unterminated last one included.

    Cut at LF only. ``Response.aiter_lines`` also cuts at U+2028, U+0085 and their kin, which JSON
    carries raw inside a string: one of them in the text would cut an event in two.
    """
    decoder = codecs.getincrementaldecoder("utf-8-sig")(errors="replace")
    rest = ""
    with StreamWatch(cancellation_token) as watch:
        parts = response.aiter_bytes()
        while True:
            try:
                part = decoder.decode(await watch.next(parts, read_timeout))
            except StopAsyncIteration:
                break
            rest += part
            if "\n" not in part:
                continue
            *lines, rest = rest.split("\n")
            for line in lines:
                yield line.rstrip("\r")
                watch.check()
    rest += decoder.decode(b"", final=True)
    if rest.strip():
        yield rest


async def read_events(response: Any, cancellation_token: Any = None, read_timeout: Optional[float] = None,
                      silence_limit: Optional[float] = None) -> AsyncIterator[str]:
    """Each ``data`` line of server-sent events, ``[DONE]`` included; a body that holds none is given whole.

    A line is an event: no provider spreads one over several, and some leave out the empty line between two. A server
    that does not stream answers without events, and a gateway with its upstream's error. Gateways fill a silent
    upstream's pauses with comment lines, so the read timeout never fires; *silence_limit* is how long a stream may
    carry nothing else.
    """
    last_event = time.monotonic()
    body: Optional[list[str]] = []  # the lines, as long as no event came
    async with contextlib.aclosing(read_lines(response, cancellation_token, read_timeout)) as lines:
        async for line in lines:
            if line.startswith("data:"):
                body = None
                if data := line[len("data:"):].strip():
                    yield data
                    last_event = time.monotonic()
                    continue
            if body is not None and line.strip() and not line.startswith((":", "event:", "id:", "retry:")):
                body.append(line)
            # Any other line begins an event, whose data is still to come.
            idle = line.startswith(":") or line.strip() in ("", "data:")
            if idle and silence_limit and time.monotonic() - last_event > silence_limit:
                raise httpx.ReadTimeout(
                    f"Stream stalled - no event for {silence_limit:g}s, only keep-alives")
    if body:
        yield "\n".join(body)
