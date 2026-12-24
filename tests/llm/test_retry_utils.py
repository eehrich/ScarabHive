"""execute_with_cancellation: a call the user cancelled ends as a cancel, and it has ended when the caller goes on.

The agent loop takes only ``asyncio.CancelledError`` for a cancel; anything else walks the fallback chain.
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent_system.llm.retry_utils import MAX_RETRY_AFTER_SECONDS, asks_too_long, execute_with_cancellation


class Call:
    """A provider call that answers after *seconds*; *ending* is what a cancel makes of it."""

    def __init__(self, seconds=30.0, ending=None, token=None, answer="hello"):
        self.seconds, self.ending, self.token, self.answer = seconds, ending, token, answer
        self.started, self.ended = asyncio.Event(), False

    async def __call__(self):
        self.started.set()
        if self.token is not None:
            self.token.is_cancelled = True
        try:
            await asyncio.sleep(self.seconds)
            return self.answer
        except asyncio.CancelledError:
            await asyncio.sleep(0.05)       # a client closing its connection on the way out
            if isinstance(self.ending, Exception):
                raise self.ending
            if self.ending is not None:
                return self.ending
            raise
        finally:
            self.ended = True


@pytest.fixture
def token():
    return SimpleNamespace(is_cancelled=False)


@pytest.mark.parametrize("ending", [None, RuntimeError("connection closed"), "half an answer"],
                         ids=["cancelled", "an error of its own", "an answer after all"])
async def test_a_cancelled_call_ends_as_a_cancel_however_it_ends(token, ending):
    call = Call(token=token, ending=ending)
    with pytest.raises(asyncio.CancelledError, match="Request cancelled by user") as cancelled:
        await asyncio.wait_for(execute_with_cancellation(call(), token, check_interval=0.01), 5)
    assert call.ended, "the caller went on while the call still held its connection"
    if isinstance(ending, Exception):
        assert cancelled.value.__cause__ is ending, "what really ended the call is lost"


async def test_a_call_that_fails_while_the_user_cancels_is_a_cancel(token):
    async def fail():
        token.is_cancelled = True
        raise ValueError("boom")

    with pytest.raises(asyncio.CancelledError) as cancelled:
        await execute_with_cancellation(fail(), token)
    assert isinstance(cancelled.value.__cause__, ValueError)


async def test_a_token_cancelled_before_the_call_never_starts_it(token):
    token.is_cancelled = True
    call = Call()
    with pytest.raises(asyncio.CancelledError, match="Request cancelled by user"):
        await execute_with_cancellation(call(), token)
    assert not call.started.is_set(), "a request went out for a run that is over"


async def test_an_error_stays_the_error_it_is(token):
    async def fail():
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        await execute_with_cancellation(fail(), token)


@pytest.mark.parametrize("watched", [True, False], ids=["with a token", "without one"])
@pytest.mark.parametrize("as_task", [True, False], ids=["task", "coroutine"])
async def test_an_answer_comes_back(token, watched, as_task):
    call = Call(seconds=0.05)()
    call = asyncio.ensure_future(call) if as_task else call
    assert await execute_with_cancellation(call, token if watched else None, check_interval=0.01) == "hello"


@pytest.mark.parametrize("watched", [True, False], ids=["with a token", "without one"])
async def test_a_cancel_from_outside_ends_the_call_too(token, watched):
    """The run itself was cancelled: a call left running is billed to its end."""
    call = Call()
    waiting = asyncio.ensure_future(execute_with_cancellation(call(), token if watched else None, check_interval=0.01))
    await asyncio.wait_for(call.started.wait(), 5)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert call.ended, "the call was only asked to stop, not waited for"


def test_a_client_sleeps_what_it_was_asked_for_only_up_to_the_cap():
    """Nothing asked is the client's own backoff."""
    assert [asks_too_long(seconds) for seconds in (None, 0.0, MAX_RETRY_AFTER_SECONDS)] == [False] * 3
    assert asks_too_long(MAX_RETRY_AFTER_SECONDS + 0.1)
