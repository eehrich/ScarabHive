"""The attempts of one Gemini request, streamed or not: what the next one changes, and when there is none."""
from __future__ import annotations

import asyncio
import random
from typing import Any, Optional

import httpx

from agent_system.llm.models import LLMConnectionError, LLMRateLimitError, LLMServerError
from agent_system.llm.retry_utils import is_rate_limit_error, parse_retry_delay
from plugins.llm_common.agentless import MAX_RETRY_AFTER
from plugins.llm_common.errors import status_of, typed_error, with_cause
from plugins.llm_common.network_errors import is_permanent_network_error
from plugins.llm_common.quota import quota_exhausted
from plugins.llm_common.request_end import RequestReport

from .gemini_answer import GeminiAnswer
from .gemini_thinking import adjust_thinking_for_retry

#: The wait after a 429 that names none.
_RATE_LIMIT_WAIT = 60.0
#: How much of an error's text a retry reports; a 429's says which limit was hit.
_REASON_CHARS = 600
_TYPED = (LLMConnectionError, LLMRateLimitError, LLMServerError)


class Attempts:
    def __init__(self, client: Any, report: RequestReport, cancellation_token: Any, has_tools: bool) -> None:
        self.number = 0
        #: Whether the next attempt has to call a function (mode ANY), after a call Gemini could not read back.
        self.force_call = False
        self._client = client
        self._report = report
        self._token = cancellation_token
        self._has_tools = has_tools
        self._slept_out_a_limit = False

    def begin(self) -> None:
        if self._token is not None and self._token.is_cancelled:
            raise asyncio.CancelledError("Request cancelled before attempt")

    def thinking(self, number: Optional[int] = None) -> tuple[Optional[int], Optional[str]]:
        """``(budget, level)`` of this attempt: a repeated one thinks less, so that its answer fits."""
        params = self._client.extra_params
        return adjust_thinking_for_retry(self.number if number is None else number,
                                         params.get("thinking_budget"), params.get("thinking_level"))

    async def after_answer(self, answer: GeminiAnswer) -> bool:
        """Whether to ask again because *answer* holds nothing another attempt could not better."""
        if self.number >= self._client.max_retries:
            return False
        if answer.malformed:
            self.force_call = self._has_tools
            await self._again("MALFORMED_FUNCTION_CALL", 1.0 + self.number, self._client.max_retries)
            return True
        if answer.only_thought and self.number == 0 and self.thinking(1) != self.thinking(0):
            await self._again("MAX_TOKENS spent on thinking", 1.0, self._client.max_retries)
            return True
        return False

    async def after_error(self, error: Exception) -> None:
        """Wait for the next attempt, or raise what the agent loop's fallback chain reads."""
        status, text = status_of(error), str(error)
        if status == 429 or (status is None and is_rate_limit_error(error)):
            return await self._after_rate_limit(error, text)
        retries = self._client.max_retries
        if status == 400 and self.force_call and self.number > 0:
            self.force_call = False  # refused when the conversation ends with a tool's result
            if self.number < retries:
                return await self._again("Mode ANY refused (400)", 1.0, retries)
        if "too many states" in text.lower():  # a 400 about the tools' schemas that comes and goes
            wait = 2.0 * 2 ** self.number
        elif is_permanent_network_error(error) or (status is not None and 400 <= status < 500 and status != 408):
            raise with_cause(self._typed(error), error)
        else:
            wait = (5.0 if status == 500 else 1.0) * 2 ** self.number
        if self.number >= retries:
            raise with_cause(self._typed(error), error)
        why = f"Server error ({status})" if status else f"No answer ({type(error).__name__})"
        await self._again(why, wait, retries, text)

    async def _after_rate_limit(self, error: Exception, text: str) -> None:
        asked = parse_retry_delay(text)
        retries = self._client.rate_limit_max_retries
        if self.number >= retries or quota_exhausted(text, asked or None) or (asked or 0) > MAX_RETRY_AFTER:
            raise typed_error(error, provider=self._report.provider, model=self._client.model, status=429,
                              retry_after=asked, retried=self._slept_out_a_limit) from error
        wait = _RATE_LIMIT_WAIT if asked is None else asked + 2.0
        self._slept_out_a_limit = True
        # spread: every agent on the model was refused in the same second
        await self._again("Rate limited (429)", wait * random.uniform(1.0, 1.5), retries, text)  # noqa: S311

    async def finish(self, answer: GeminiAnswer) -> dict[str, Any]:
        """Report the end of the request; returns the answer for the caller."""
        result = answer.result(retried=self.number > 0)
        error = result["assistant"].get("error")
        await self._report.end(usage=answer.usage, finish_reason=answer.finish_reason or result.get("finish_reason"),
                               **({"error": error["message"]} if error else {}))
        return result

    async def _again(self, why: str, wait: float, retries: int, detail: str = "") -> None:
        await self._report.retry(why, wait, self.number, retries, self._token,
                                 detail=" ".join(detail.split())[:_REASON_CHARS])
        self.number += 1

    def _typed(self, error: Exception) -> BaseException:
        names = {"provider": self._report.provider, "model": self._client.model}
        if status_of(error) == 400 and "API_KEY_INVALID" in str(error):
            return typed_error(error, status=401, **names)  # a dead key, which blocks the model
        typed = typed_error(error, **names)
        if typed is error and not isinstance(error, (httpx.HTTPStatusError, *_TYPED)):
            # A success whose body is none, or an error event without a status.
            return LLMServerError(f"unreadable answer: {type(error).__name__}: {error}", **names)
        return typed
