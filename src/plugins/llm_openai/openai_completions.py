"""The non-streaming Chat Completions path of ``OpenAIAsyncClient``."""

from __future__ import annotations

import asyncio
import logging
import time as _time
from typing import TYPE_CHECKING, Any, Optional, cast

import httpx

from agent_system.llm.models import (
    ChatMessage,
    LLMConnectionError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMServerError,
)
from agent_system.llm.structured_output import ResponseFormat
from agent_system.utils.id import short_id
from plugins.llm_common import cancellation
from plugins.llm_common.http_status import body_rate_limit
from plugins.llm_common.refusal import refusal_reason
from plugins.llm_common.request_end import ending_error as _ending_error

from .openai_api import _error_in, _sdk_error, _status_of, _usage_dict

if TYPE_CHECKING:
    from .openai_client import OpenAIAsyncClient


class OpenAICompletionsMixin:
    """Non-streaming Chat Completions request loop: retries, endings, hooks."""

    async def _chat_tools_chat_completions(self: "OpenAIAsyncClient",
                                           messages: list[ChatMessage], tools: list[dict], cancellation_token=None, status_scope=None,
                                           response_format: Optional[ResponseFormat] = None) -> dict:
        """Original Chat Completions API implementation."""
        # the client's logger name, as before the split
        logger = logging.getLogger("plugins.llm_openai.openai_client")
        
        # Status reporting helper
        async def report_status(message: str) -> None:
            if status_scope is None:
                return
            try:
                await status_scope.progress(message)
            except Exception as e:
                logger.debug(f"Failed to report LLM status: {e}")
        
        opts = await self._request_opts(messages, tools, response_format)

        max_attempts = self._retry_max_attempts
        _request_start = _time.time()
        await self._notify_pre_request({
            "provider": "openai", "model": self.model,
            "url": self._base_url, "is_streaming": False,
            "timestamp_ms": _request_start * 1000,
        })

        # Every way this request ends reaches post_llm_response exactly once:
        # an answer, a refusal after the retries, a cancel, an unexpected error.
        ended = False

        async def report_end(**info: Any) -> None:
            nonlocal ended
            ended = True
            await self._notify_post_response({
                "provider": "openai", "model": self.model, "url": self._base_url, "is_streaming": False,
                "duration_ms": (_time.time() - _request_start) * 1000,
                "timestamp_ms": _time.time() * 1000, **info,
            })

        try:
            try:
                resp = None
                rate_limit_waits = 0  # the 429 waits this call slept itself: LLMRateLimitError.retried
                for attempt in range(1, max_attempts + 1):
                    if cancellation_token and cancellation_token.is_cancelled:
                        raise asyncio.CancelledError("Request cancelled by user")
                    try:
                        client_any = cast(Any, self._client)
                        if cancellation_token:
                            llm_task = asyncio.create_task(client_any.chat.completions.create(**opts))
                            resp = await cancellation.await_call(llm_task, cancellation_token)
                        else:
                            resp = await client_any.chat.completions.create(**opts)
                        # A gateway's error in the body. A rate limit among them takes the road of a status 429.
                        body_error = _error_in(resp)
                        if body_rate_limit(body_error):
                            raise _sdk_error(body_error, self._base_url)
                    except Exception as e:
                        retry = self._retry_wait(e, attempt)
                        if retry is not None and attempt < max_attempts:
                            label, wait = retry
                            await report_status(f"{label}, retry {attempt}/{max_attempts} in {wait:.0f}s: {self.model}")
                            logger.warning("OpenAI %s, retrying in %.1f sec (attempt %d/%d)", label, wait, attempt, max_attempts)
                            await self._notify_retry("openai", self.model, self._base_url, False, label, attempt - 1, max_attempts)
                            rate_limit_waits += _status_of(e) == 429
                            await self._cancellable_sleep(wait, cancellation_token)
                            continue
                        final = self._final_error(e, attempt, rate_limit_waits)
                        if final is None or final is e:
                            raise
                        raise final from e
                    # A 200 without choices carries no answer at all -- not an
                    # empty one the model gave. It used to become content "",
                    # which the loop finally took as the final answer.
                    if getattr(resp, "choices", None) and not body_error:
                        break
                    # Any other body error is an answer: the upstream error, as the httpx route reports it.
                    if body_error:
                        text = (body_error.get("message") if isinstance(body_error, dict) else None) \
                            or str(body_error)
                        code = body_error.get("code", "unknown") if isinstance(body_error, dict) else "unknown"
                        # A server error in the envelope passes, as on the httpx route: retried first.
                        # A refusal (content filter, bad request) is final at once.
                        if str(code).startswith("5") and attempt < max_attempts:
                            wait = max(self._retry_min_backoff, min(
                                self._retry_backoff_cap, self._retry_base_backoff * (2 ** (attempt - 1))))
                            logger.warning("OpenAI body error %s, retrying in %.1f sec (attempt %d/%d)",
                                           code, wait, attempt, max_attempts)
                            await self._notify_retry("openai", self.model, self._base_url, False,
                                                     f"body error {code}", attempt - 1, max_attempts)
                            await self._cancellable_sleep(wait, cancellation_token)
                            continue
                        await report_end(error=text)
                        return {"assistant": {"role": "assistant", "content": "",
                                              "error": {"message": text, "type": f"upstream_error_{code}"}}}
                    if attempt < max_attempts:
                        wait = max(self._retry_min_backoff, min(
                            self._retry_backoff_cap, self._retry_base_backoff * (2 ** (attempt - 1))))
                        logger.warning("OpenAI 200 without choices, retrying in %.1f sec (attempt %d/%d)",
                                       wait, attempt, max_attempts)
                        await self._notify_retry("openai", self.model, self._base_url, False,
                                                 "200 without choices", attempt - 1, max_attempts)
                        await self._cancellable_sleep(wait, cancellation_token)
                        continue
                    error_msg = f"{self.model} answered 200 without choices (attempt {attempt})"
                    await report_end(error=error_msg)
                    raise LLMServerError(error_msg, provider="openai", model=self.model)

                choice = resp.choices[0]
                message = choice.message
                out = {"role": "assistant", "content": getattr(message, "content", None)}
                tool_calls = getattr(message, "tool_calls", None) or []
                if tool_calls:
                    out_calls = []
                    for tc in tool_calls:
                        function = getattr(tc, "function", None)
                        name = getattr(function, "name", None) if function is not None else getattr(tc, "name", None)
                        arguments = getattr(function, "arguments", None) if function is not None else getattr(tc, "arguments", None)
                        tc_id = getattr(tc, "id", None) or f"call_{short_id()}"
                        out_calls.append({
                            "id": tc_id,
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        })
                    out["tool_calls"] = out_calls

                # The thinking, under whichever name the provider used. Reading
                # neither meant the non-streaming path never kept any reasoning at
                # all. Only real strings count — see the streaming path.
                thinking = next(
                    (value for value in (getattr(message, "reasoning_content", None),
                                         getattr(message, "reasoning", None))
                     if isinstance(value, str) and value.strip()), None)
                if thinking:
                    out["reasoning_content"] = thinking

                result: dict[str, Any] = {"assistant": out}
                usage = _usage_dict(getattr(resp, "usage", None))
                if usage:
                    result["usage"] = usage
                finish_reason = getattr(choice, "finish_reason", None)
                if isinstance(finish_reason, str):
                    # The agent's truncation guard reads it ("length").
                    result["finish_reason"] = finish_reason
                    why = refusal_reason(getattr(message, "refusal", None))
                    if finish_reason == "content_filter" and why:
                        result["refusal"] = why
                await report_end(usage=usage, finish_reason=finish_reason)
                return result
            except (LLMRateLimitError, LLMQuotaExhaustedError, LLMServerError, LLMConnectionError,
                    httpx.HTTPStatusError):
                # Typed for the agent server's fallback: rate-limit block,
                # 5xx and transport fallback, and for a 4xx the profile
                # fallback plus the dead-key block. As an error dict they
                # went through the generic upstream-error branch instead.
                raise
            except Exception as e:
                logger.exception("OpenAI chat with tools failed: %s", e)
                await report_end(error=str(e))
                return {"assistant": {"role": "assistant", "content": "",
                                      "error": {"error": True, "type": "openai_api_error", "message": str(e)}}}
        except BaseException as error:
            # Whatever ended the request without a report -- a cancel, a
            # refusal after the retries -- is reported here, once, and
            # travels on unchanged.
            if not ended:
                await report_end(error=_ending_error(error))
            raise
