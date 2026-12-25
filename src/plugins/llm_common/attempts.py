"""The attempts of one chat request: which failure is worth another, after what wait, and what the last one raises."""
from __future__ import annotations

import asyncio
import random
from contextlib import aclosing
from typing import Any, AsyncIterator, Callable, Optional

import httpx

from agent_system.llm.models import LLMConnectionError, LLMRateLimitError, LLMServerError
from agent_system.llm.retry_utils import asks_too_long

from .answers import AnswerFailed
from .errors import asked_wait, lost_connection, out_of_quota, status_of, typed_error, with_cause
from .network_errors import is_permanent_network_error
from .request_end import RequestReport

__all__ = ["Attempts"]

#: How much of an error's text a retry reports; a 429's says which limit was hit.
_REASON_CHARS = 600


class Attempts:
    """Runs one request until an attempt brings an answer::

        async with RequestReport(self, "ollama", is_streaming=True, status_scope=scope) as report:
            await report.start(url, body)
            attempts = Attempts(report, token, retries=3, backoff=lambda number: 2.0 ** number)
            async with aclosing(attempts.run(Answer, lambda answer: self._read(answer, body, token))) as events:
                async for event in events:
                    yield event

    An answer has ``usage``, ``finish_reason`` and ``result(retried)``, the dict a client returns.

    *retries* is how often a failed attempt is repeated, *rate_limit_retries* how often one after a 429. After a 429
    that names no wait it is *rate_limit_wait*; *rate_limit_margin* is added to one it names. Without
    *repeat_timeouts* an attempt that was as long as the model entry allows is not waited out again.
    *connection_errors* are an SDK's own classes for a connection that failed.
    """

    def __init__(self, report: RequestReport, cancellation_token: Any, *, retries: int,
                 backoff: Callable[[int], float], rate_limit_retries: Optional[int] = None,
                 rate_limit_wait: float = 0.0, rate_limit_margin: float = 0.0, repeat_timeouts: bool = True,
                 connection_errors: tuple[type[BaseException], ...] = ()) -> None:
        self.number = 0
        self.report = report
        self.token = cancellation_token
        self.retries = retries
        self.backoff = backoff
        self._rate_limit_retries = retries if rate_limit_retries is None else rate_limit_retries
        self._rate_limit_wait = rate_limit_wait
        self._rate_limit_margin = rate_limit_margin
        self._repeat_timeouts = repeat_timeouts
        self._connection_errors = connection_errors
        self._slept_out_a_limit = False
        self._answer: Any = None

    async def run(self, new_answer: Callable[[], Any],
                  read: Callable[[Any], AsyncIterator[dict[str, Any]]]) -> AsyncIterator[dict[str, Any]]:
        """What the caller of a streamed request gets: the deltas, a ``stream_restart`` where an attempt came to
        nothing after its first, the ``final``. A request that is not streamed gives the ``final`` alone.

        *read* fills an answer and yields its deltas; it raises when the attempt brought none.
        """
        report, shown = self.report, False
        while True:
            if self.token is not None and self.token.is_cancelled:
                raise asyncio.CancelledError("Request cancelled by user")
            if shown:
                shown = False
                yield {"type": "stream_restart"}
            answer = self._answer = new_answer()
            try:
                async with aclosing(read(answer)) as deltas:
                    async for delta in deltas:
                        if report.is_streaming:
                            shown = True
                            yield delta
            except BaseException as error:
                report.usage = answer.usage
                if not isinstance(error, Exception):  # a cancel, a caller that stops reading
                    raise
                await self.after_error(error)
                report.usage = None
                continue
            report.usage = answer.usage
            if await self.after_answer(answer):
                report.usage = None
                continue
            result = answer.result(self.number > 0)
            failed = result["assistant"].get("error")
            await report.end(**{"usage": answer.usage,
                                "finish_reason": result.get("finish_reason") or answer.finish_reason,
                                **({"error": failed["message"]} if failed else {}), **self.reported(answer)})
            yield {"type": "final", **result}
            return

    async def after_answer(self, answer: Any) -> bool:
        """Whether to ask again although *answer* came; whoever says so has called :meth:`again`."""
        return False

    def reported(self, answer: Any) -> dict[str, Any]:
        """Fields of the report of the end beside usage, finish reason and error, or in their place."""
        return {}

    async def after_error(self, error: Exception) -> None:
        """Wait for the next attempt, or raise what the agent loop's fallback chain reads."""
        status = status_of(error)
        if status == 429:
            return await self._after_rate_limit(error)
        if status is not None:
            why, passes = f"Server error ({status})", status >= 500 or status == 408
        elif lost_connection(error, self._connection_errors):
            why, passes = "Connection lost", not is_permanent_network_error(error) and (
                self._repeat_timeouts or not isinstance(error, httpx.TimeoutException))
        else:
            why, passes = "No answer", isinstance(error, AnswerFailed)
        if not passes or self.number >= self.retries:
            raise with_cause(self.typed(error), error)
        await self.again(why, self.pause(error), detail=str(error) or type(error).__name__)

    def pause(self, error: Exception) -> float:
        """The seconds before the attempt after *error*, which is no rate limit."""
        return self.backoff(self.number)

    async def _after_rate_limit(self, error: Exception) -> None:
        asked = asked_wait(error)
        if self.number >= self._rate_limit_retries or asks_too_long(asked) or out_of_quota(error):
            raise with_cause(self.typed(error), error)
        # spread: every agent on the model was refused in the same second
        wait = max(self._rate_limit_wait if asked is None else asked + self._rate_limit_margin,
                   self.backoff(self.number)) * random.uniform(1.0, 1.25)  # noqa: S311
        self._slept_out_a_limit = True
        await self.again("Rate limited (429)", wait, detail=str(error), retries=self._rate_limit_retries)

    async def again(self, why: str, wait: float, *, detail: str = "", retries: Optional[int] = None,
                    counted: bool = True) -> None:
        """Report that this attempt is repeated, and wait. One that is not *counted* costs none of the retries."""
        await self.report.retry(why, wait, self.number, self.retries if retries is None else retries, self.token,
                                detail=" ".join(detail.split())[:_REASON_CHARS],
                                response_data=self.reported(self._answer).get("response_data"))
        self.number += counted

    def typed(self, error: Exception) -> BaseException:
        names = {"provider": self.report.provider, "model": self.report.client.model}
        limit = {"retry_after": asked_wait(error), "quota": out_of_quota(error)} if status_of(error) == 429 else {}
        typed = typed_error(error, **names, **limit, retried=self._slept_out_a_limit,
                            connection_errors=self._connection_errors)
        if typed is error and not isinstance(
                error, (LLMServerError, LLMConnectionError, LLMRateLimitError, httpx.HTTPStatusError)):
            # The agent loop ends the run on a type it does not know; another profile may still answer.
            return LLMServerError(f"{type(error).__name__}: {error}", **names)
        return typed
