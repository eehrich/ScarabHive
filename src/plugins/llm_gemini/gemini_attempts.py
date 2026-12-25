"""The attempts of one Gemini request: what the next one changes in it, and which of Google's refusals pass."""
from __future__ import annotations

from typing import Any, Optional

from plugins.llm_common.attempts import Attempts
from plugins.llm_common.errors import status_of, typed_error
from plugins.llm_common.request_end import RequestReport

from .gemini_answer import GeminiAnswer
from .gemini_thinking import adjust_thinking_for_retry, build_thinking_config


class GeminiAttempts(Attempts):
    """The attempts of the request *body*, which is in the REST shape."""

    def __init__(self, client: Any, report: RequestReport, cancellation_token: Any, body: dict[str, Any]) -> None:
        # The margin: Google names the wait in whole seconds, cut.
        super().__init__(report, cancellation_token, retries=client.max_retries, backoff=lambda number: 2.0 ** number,
                         rate_limit_retries=client.rate_limit_max_retries, rate_limit_wait=60.0, rate_limit_margin=2.0)
        self._params = client.extra_params
        self._body = body
        #: Whether the next attempt has to call a function (mode ANY), after a call Gemini could not read back.
        self._force_call = False

    def body(self) -> dict[str, Any]:
        """The body of this attempt. A repeated one thinks less, so that its answer fits."""
        config = {name: value for name, value in self._body["generationConfig"].items() if name != "thinkingConfig"}
        if thinking := build_thinking_config(self._params.get("include_thoughts"), *self._thinking(self.number)):
            config["thinkingConfig"] = thinking
        forced = {"toolConfig": {"functionCallingConfig": {"mode": "ANY"}}} if self._force_call else {}
        return {**self._body, "generationConfig": config, **forced}

    def _thinking(self, number: int) -> tuple[Optional[int], Optional[str]]:
        """Budget and level of attempt *number*."""
        return adjust_thinking_for_retry(number, self._params.get("thinking_budget"), self._params.get("thinking_level"))

    async def after_answer(self, answer: GeminiAnswer) -> bool:
        if self.number >= self.retries:
            return False
        if answer.malformed:
            self._force_call = "tools" in self._body
            await self.again("MALFORMED_FUNCTION_CALL", 1.0 + self.number)
            return True
        if answer.only_thought and self._thinking(self.number + 1) != self._thinking(self.number):
            await self.again("MAX_TOKENS spent on thinking", 1.0)
            return True
        return False

    async def after_error(self, error: Exception) -> None:
        if self.number < self.retries and status_of(error) == 400:
            if self._force_call:  # refused when the conversation ends with a tool's result
                self._force_call = False
                return await self.again("Mode ANY refused (400)", 1.0, detail=str(error))
            if "too many states" in str(error).lower():  # about the tools' schemas; it comes and goes
                return await self.again("Schema refused (400)", 2.0 * 2 ** self.number, detail=str(error))
        await super().after_error(error)

    def pause(self, error: Exception) -> float:
        return super().pause(error) * (5.0 if status_of(error) == 500 else 1.0)

    def typed(self, error: Exception) -> BaseException:
        if status_of(error) == 400 and "API_KEY_INVALID" in str(error):  # a dead key, which has to block the model
            return typed_error(error, provider=self.report.provider, model=self.report.client.model, status=401)
        return super().typed(error)

    def reported(self, answer: GeminiAnswer) -> dict[str, Any]:
        """Gemini's own word for the end, and an answer that came whole."""
        return {**({"finish_reason": answer.finish_reason} if answer.finish_reason else {}),
                **({"response_data": answer.body} if answer.body else {})}
