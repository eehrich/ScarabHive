"""Non-streaming HTTPX request execution, JSON decoding diagnostics, and response formatting mixin."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from typing import TYPE_CHECKING, Any, Optional

import httpx

from agent_system.core.cancellation import CancellationToken
from agent_system.llm.models import (
    LLMConnectionError,
    LLMRateLimitError,
    LLMServerError,
)
from agent_system.llm.structured_output import ResponseFormat
from plugins.llm_common.network_errors import (
    NETWORK_ERRORS, failed_after, is_permanent_network_error)
from plugins.llm_common.refusal import refusal_reason
from plugins.llm_common.request_end import ending_error as _ending_error

from .httpx_config import _MAX_HEALS
from .openrouter_routing import openrouter_routing_info

if TYPE_CHECKING:
    from .httpx_client import HTTPXOpenAIClient

logger = logging.getLogger(__name__)


class HTTPXNonStreamingMixin:
    """Non-streaming POST execution, retry/self-heal loop, JSON decoder, and response formatter."""

    def _decode_json_response(self: HTTPXOpenAIClient, response: httpx.Response) -> Any:
        """Decode response JSON, logging truncation diagnostics before re-raising on failure."""
        try:
            return response.json()
        except json.JSONDecodeError as json_err:
            body_bytes = response.content or b""
            content_length_hdr = response.headers.get("content-length")
            try:
                cl_int = int(content_length_hdr) if content_length_hdr else None
            except ValueError:
                cl_int = None
            truncated = cl_int is not None and len(body_bytes) < cl_int
            # Sample body endpoints; encoding-safe slicing on bytes
            head = body_bytes[:300].decode("utf-8", errors="replace")
            tail = body_bytes[-300:].decode("utf-8", errors="replace")
            logger.warning(
                "JSON decode failed on LLM response (likely truncated body). "
                "model=%s status=%s content_type=%r content_length_hdr=%s "
                "received_bytes=%d truncated=%s transfer_encoding=%r "
                "cf_ray=%r server=%r error=%s",
                self.model,
                response.status_code,
                response.headers.get("content-type"),
                content_length_hdr,
                len(body_bytes),
                truncated,
                response.headers.get("transfer-encoding"),
                response.headers.get("cf-ray"),
                response.headers.get("server"),
                json_err,
            )
            logger.warning("  body head[0:300]: %r", head)
            logger.warning("  body tail[-300:]: %r", tail)
            raise

    async def _make_request_non_streaming(
        self: HTTPXOpenAIClient,
        messages: list,
        tools: list,
        cancellation_token: Optional[CancellationToken] = None,
        status_scope=None,
        response_format: Optional[ResponseFormat] = None,
    ) -> dict:
        """Make non-streaming HTTP POST request for models that don't support streaming.

        Returns:
            dict: Response with 'assistant' key containing the assistant message
        """
        logger.debug(f"_make_request_non_streaming called for model {self.model}")
        req = await self._prepare_request(
            messages, tools, is_streaming=False, response_format=response_format,
        )
        payload = req.payload
        url = req.url

        # Retry logic with exponential backoff
        _request_start = time.time()

        # Every way this request ends reaches post_llm_response exactly once
        # (see the streaming path).
        ended = False

        async def _report_end(**info: Any) -> None:
            nonlocal ended
            ended = True
            await self._notify_post_response({
                "provider": "openai_httpx", "model": self.model, "url": url,
                "is_streaming": False, "duration_ms": (time.time() - _request_start) * 1000,
                "timestamp_ms": time.time() * 1000, "provider_pinned": req.pinned, **info,
            })

        last_exception: Optional[Exception] = None
        _effective_max = max(self.max_retries, self.rate_limit_max_retries)
        try:
            # A self-heal (provider pin released, encrypted-reasoning strip,
            # signature bypass) retries the SAME attempt: counted as one, a
            # heal on the last attempt mutated the request -- and the session's
            # messages -- and then left the loop untyped. Each heal is bounded
            # (one pin, two strips, one bypass), so _MAX_HEALS bounds the loop.
            for _pass in range(_effective_max + 1 + _MAX_HEALS):
                attempt = _pass - req.heals
                if attempt > _effective_max:
                    break
                # Check cancellation before each attempt
                if cancellation_token and cancellation_token.is_cancelled:
                    raise asyncio.CancelledError("Request cancelled by user")

                try:
                    # Create fresh client for each request
                    client_kwargs: dict[str, Any] = {"timeout": self._timeout}
                    if getattr(self, "_verify", None) is not None:
                        client_kwargs["verify"] = self._verify

                    async with httpx.AsyncClient(**client_kwargs) as client:
                        logger.debug(
                            f"HTTPX non-streaming request attempt {attempt + 1}/{self.max_retries + 1} to {url}"
                        )

                        # Make regular POST request (not streaming)
                        response = await client.post(url=url, headers=self._headers, json=payload)

                        if await self._handle_http_status_error(
                            response, req, messages,
                            attempt=attempt, is_streaming=False,
                            cancellation_token=cancellation_token,
                            status_scope=status_scope,
                            report_end=_report_end,
                        ):
                            continue

                        # Parse successful response (logs truncation diagnostics on decode failure)
                        response_data = self._decode_json_response(response)

                        # A 200 without choices (`{}`, `{"choices": []}`) carries no
                        # answer at all -- not an empty one the model gave. It used to
                        # become content "", which the loop finally took as the final
                        # answer. A body error is no such case: _format_response reports it.
                        if not isinstance(response_data, dict) or (
                                not response_data.get("choices") and not response_data.get("error")):
                            if attempt < self.max_retries:
                                backoff_time = self.retry_backoff * (2 ** attempt)
                                logger.warning(f"200 without choices from {self.model}, retrying in "
                                               f"{backoff_time}s (attempt {attempt + 1}/{self.max_retries + 1})")
                                await self._notify_retry("openai_httpx", self.model, url, False,
                                                         "200 without choices", attempt, self.max_retries + 1)
                                await self._cancellable_sleep(backoff_time, cancellation_token)
                                continue
                            error_msg = f"{self.model} answered 200 without choices (attempt {attempt + 1})"
                            await _report_end(error=error_msg)
                            raise LLMServerError(error_msg, provider="httpx", model=self.model)

                        # Body-level upstream 429 (e.g. OpenRouter proxying upstream
                        # rate-limit from OpenAI/Gemini Flex). Same backoff schedule
                        # as HTTP-status 429. Drop service_tier from the *local*
                        # payload (flex -> standard) on the first 429 so the retry
                        # tries the standard tier - without mutating self, which
                        # keeps the singleton clean for parallel requests.
                        _body_429_msg = self._detect_body_429(response_data)
                        if _body_429_msg and attempt < self.rate_limit_max_retries:
                            base = self.rate_limit_backoff * (1.5 ** attempt)
                            jitter = base * random.uniform(0.0, 0.5)  # noqa: S311 -- jitter, order or load spread, not a secret
                            backoff_time = 0.0 if req.release_pin(self) else base + jitter
                            tier_note = ""
                            if payload.get("service_tier"):
                                dropped = payload.pop("service_tier")
                                tier_note = f", dropping service_tier={dropped!r}"
                            logger.warning(
                                f"Upstream 429 in response body ({_body_429_msg[:80]}), "
                                f"retrying in {backoff_time:.0f}s "
                                f"(attempt {attempt + 1}/{self.rate_limit_max_retries}){tier_note}"
                            )
                            await self._report_status(
                                status_scope,
                                f"Upstream 429, retry {attempt + 1}/{self.rate_limit_max_retries}: {self.model} (wait {backoff_time:.0f}s)"
                            )
                            await self._notify_retry(
                                "openai_httpx", self.model, url, False,
                                f"Upstream 429 body-error{tier_note}",
                                attempt, self.rate_limit_max_retries + 1,
                            )
                            req.rate_limit_waits += 1
                            await self._cancellable_sleep(backoff_time, cancellation_token)
                            continue

                        # Body-level 400: OpenAI encrypted-reasoning mismatch (rs_*
                        # item fails verification on the routed backend). Checked
                        # FIRST (more specific) so the permissive generic signature
                        # detector below doesn't claim it — its Gemini bypass token
                        # would overwrite the encrypted `data` and corrupt the chain.
                        _enc_issue = (
                            self._detect_openai_encrypted_reasoning_400(response_data)
                            if req.enc_retries < 2 else None
                        )
                        if _enc_issue is not None:
                            recovery = self._recover_encrypted_reasoning(
                                _enc_issue, payload, messages, req.enc_retries)
                            if recovery:
                                req.enc_retries += 1
                                logger.warning(
                                    "Body-400 retry: %s (defective encrypted "
                                    "reasoning item). model=%s detail=%r",
                                    recovery, self.model, _enc_issue[:500],
                                )
                                await self._report_status(
                                    status_scope,
                                    f"Encrypted-reasoning retry: {self.model}",
                                )
                                await self._notify_retry(
                                    "openai_httpx", self.model, url, False,
                                    "body-400 encrypted-reasoning strip",
                                    attempt, self.max_retries + 1,
                                )
                                req.heals += 1  # a self-heal retries the same attempt
                                continue

                        # Body-level 400: probable Gemini cross-backend thought-signature
                        # mismatch. One-shot: if the retry still 400s, fall through to
                        # the agent-level fallback chain.
                        _sig_issue = (
                            self._detect_body_400_signature_issue(response_data)
                            if not req.sig_retried else None
                        )
                        if _sig_issue is not None:
                            n_patched = self._inject_signature_bypass(payload)
                            if n_patched > 0:
                                req.sig_retried = True
                                response_backend = response_data.get("provider")
                                logger.warning(
                                    "Body-400 retry: injecting signature bypass token "
                                    "into reasoning_details (likely cross-backend "
                                    "Vertex<->AI Studio routing mismatch). model=%s "
                                    "response_backend=%r patched_blocks=%d detail=%r",
                                    self.model, response_backend, n_patched,
                                    _sig_issue[:200],
                                )
                                await self._report_status(
                                    status_scope,
                                    f"Signature bypass retry: {self.model}",
                                )
                                await self._notify_retry(
                                    "openai_httpx", self.model, url, False,
                                    "body-400 signature bypass",
                                    attempt, self.max_retries + 1,
                                )
                                req.heals += 1  # a self-heal retries the same attempt
                                continue

                        # Detect Gemini MALFORMED_FUNCTION_CALL — a transient model error
                        # where identical payloads can succeed or fail non-deterministically.
                        if self._is_gemini_malformed_response(response_data) and attempt < self.max_retries:
                            backoff_time = self.retry_backoff * (2 ** attempt)
                            logger.warning(
                                f"Gemini MALFORMED_FUNCTION_CALL (transient), "
                                f"retrying in {backoff_time}s (attempt {attempt + 1}/{self.max_retries + 1})"
                            )
                            await self._report_status(
                                status_scope,
                                f"Gemini malformed response, retry {attempt + 1}/{self.max_retries}: {self.model}"
                            )
                            await self._notify_retry(
                                "openai_httpx", self.model, url, False,
                                "MALFORMED_FUNCTION_CALL", attempt, self.max_retries + 1,
                                response_data=response_data,
                            )
                            await self._cancellable_sleep(backoff_time, cancellation_token)
                            continue

                        # Detect Gemini's internal-format-leak — same family as MALFORMED
                        # but without the error signal: the model emits its function call
                        # as plain text (`call:default_api:NAME{…}`) instead of structured
                        # tool_calls, and finish_reason is just "stop".
                        if self._is_gemini_internal_format_leak(response_data) and attempt < self.max_retries:
                            backoff_time = self.retry_backoff * (2 ** attempt)
                            leaked = response_data["choices"][0]["message"].get("content", "")[:120]
                            logger.warning(
                                f"Gemini internal-format leak in content (no tool_calls), "
                                f"retrying in {backoff_time}s (attempt {attempt + 1}/{self.max_retries + 1}). "
                                f"Leaked head: {leaked!r}"
                            )
                            await self._report_status(
                                status_scope,
                                f"Gemini internal-format leak, retry {attempt + 1}/{self.max_retries}: {self.model}"
                            )
                            await self._notify_retry(
                                "openai_httpx", self.model, url, False,
                                "GEMINI_INTERNAL_FORMAT_LEAK",
                                attempt, self.max_retries + 1, response_data=response_data,
                            )
                            await self._cancellable_sleep(backoff_time, cancellation_token)
                            continue

                        # Notify post-response hook with successful response
                        _finish = None
                        if response_data.get("choices"):
                            _finish = response_data["choices"][0].get("finish_reason")
                        await _report_end(
                            response_data=response_data,
                            usage=response_data.get("usage"),
                            finish_reason=_finish,
                            routing=openrouter_routing_info(response_data),
                        )

                        # Use centralized response formatting (handles usage, tool_calls, etc.)
                        return self._format_response(response_data)

                except httpx.HTTPStatusError:
                    raise  # Re-raise HTTP errors immediately
                except asyncio.CancelledError:
                    raise  # Re-raise cancellation (reported by the guard below)
                except (LLMRateLimitError, LLMServerError, LLMConnectionError):
                    # Typed fallback errors (incl. LLMQuotaExhaustedError, a
                    # subclass of LLMRateLimitError) are raised intentionally above
                    # for the agent server's LLM-fallback mechanism. They must NOT
                    # be caught by the generic handler below.
                    raise
                except Exception as e:
                    last_exception = e
                    err_label = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
                    if attempt < self.max_retries and not is_permanent_network_error(e):
                        backoff_time = self.retry_backoff * (2 ** attempt)
                        logger.warning(
                            f"Request failed (attempt {attempt + 1}/{self.max_retries + 1}) "
                            f"model={self.model} url={url}: {err_label}. Retrying in {backoff_time}s"
                        )
                        await self._report_status(status_scope, f"Request failed, retry {attempt + 1}/{self.max_retries}: {self.model} ({err_label})")
                        await self._notify_retry("openai_httpx", self.model, url, False, err_label, attempt, self.max_retries + 1)
                        await self._cancellable_sleep(backoff_time, cancellation_token)
                    else:
                        logger.error(
                            f"Request failed {failed_after(e, self.max_retries + 1)} "
                            f"model={self.model} url={url}: {err_label}"
                        )
                        await self._report_status(status_scope, f"Request failed {failed_after(e, self.max_retries + 1)}: {self.model} ({err_label})")
                        await _report_end(error=f"Request failed {failed_after(e, self.max_retries + 1)} ({err_label})")
                        if isinstance(last_exception, NETWORK_ERRORS):
                            raise LLMConnectionError(
                                f"HTTP request failed {failed_after(e, self.max_retries + 1)} ({err_label}) url={url}",
                                provider="openai_httpx", model=self.model,
                            ) from last_exception
                        if isinstance(last_exception, (ValueError, httpx.HTTPError)):
                            raise LLMServerError(
                                f"HTTP request failed {failed_after(e, self.max_retries + 1)} ({err_label}) url={url}",
                                provider="openai_httpx", model=self.model,
                            ) from last_exception
                        raise Exception(f"HTTP request failed {failed_after(e, self.max_retries + 1)} ({err_label}) url={url}") from last_exception

            # The attempts ran out on a retry (a retryable answer on the last
            # one): typed, so the agent's fallback chain moves on -- a plain
            # Exception is not recognised there.
            await _report_end(error=f"Request failed after {_effective_max + 1} attempts")
            raise LLMServerError(
                f"HTTP request failed after {_effective_max + 1} attempts: {last_exception!r}",
                provider="httpx", model=self.model,
            ) from last_exception
        except BaseException as error:
            # Whatever ends the request without a report yet -- a cancel during
            # a retry wait, an unexpected exception -- is reported here, once,
            # and travels on unchanged.
            if not ended:
                await _report_end(error=_ending_error(error))
            raise

    def _format_response(self: HTTPXOpenAIClient, response_data: dict) -> dict:
        """Format OpenAI API response to our standard format."""
        try:
            logger.debug(f"Formatting response_data keys: {list(response_data.keys())}")

            # Check for provider-level errors returned inside a 200 response body
            # (e.g. OpenRouter proxying upstream errors from Qwen/Alibaba, Gemini, etc.)
            if "error" in response_data:
                error_info = response_data["error"]
                error_msg = error_info.get("message", "Unknown upstream error") if isinstance(error_info, dict) else str(error_info)
                error_code = error_info.get("code", "unknown") if isinstance(error_info, dict) else "unknown"
                logger.warning(f"Provider returned error in response body: [{error_code}] {error_msg}")
                return {"assistant": {"role": "assistant", "content": "", "error": {"message": error_msg, "type": f"upstream_error_{error_code}"}}}

            choices = response_data.get("choices", [])
            if not choices:
                return {"assistant": {"role": "assistant", "content": ""}}

            choice = choices[0]
            message = choice.get("message", {})

            # Log finish_reason for debugging (Gemini MALFORMED_FUNCTION_CALL shows up here)
            finish_reason = choice.get("finish_reason")
            tool_calls = message.get("tool_calls")

            if finish_reason and finish_reason not in ("stop", "tool_calls", "end_turn"):
                # Gemini sometimes returns MALFORMED_FUNCTION_CALL but still includes
                # valid tool_calls in the response. This is a known Gemini output bug
                # where the model partially fails to generate one of several function
                # calls. If we got usable tool_calls, log at debug and continue normally.
                native_reason = choice.get("native_finish_reason", "")
                if tool_calls:
                    tc_names = [tc.get("function", {}).get("name", "?") for tc in tool_calls]
                    logger.debug(
                        f"Non-standard finish_reason '{finish_reason}' "
                        f"(native: {native_reason}) but {len(tool_calls)} tool_calls "
                        f"present — using them (model={self.model}): {tc_names}"
                    )
                else:
                    logger.warning(
                        f"Non-standard finish_reason: {finish_reason} "
                        f"(native: {native_reason}, model={self.model})"
                    )
                    try:
                        choice_str = json.dumps(choice, ensure_ascii=False, default=str)[:2000]
                        logger.warning(f"Error response choice data: {choice_str}")
                    except Exception:
                        logger.warning(f"Error response choice (raw): {choice}")

                    # Content-filter block (Gemini PROHIBITED_CONTENT etc.) — surface
                    # as upstream-body-error so the server-side fallback-profile
                    # mechanism switches to the llm_profile fallback chain. Retrying the same
                    # model is pointless: the filter is deterministic per content,
                    # not transient like MALFORMED_FUNCTION_CALL.
                    if finish_reason == "content_filter":
                        native = native_reason or "content_filter"
                        why = refusal_reason(message.get("refusal"))
                        return {
                            "assistant": {
                                "role": "assistant",
                                "content": "",
                                "error": {
                                    "message": (
                                        f"Provider content filter blocked response "
                                        f"({native}, model={self.model})"
                                        + (f": {why}" if why else "")
                                    ),
                                    "type": f"content_filter_{native.lower()}",
                                },
                            }
                        }

            # Build assistant response
            assistant: dict[str, Any] = {
                "role": "assistant",
                "content": message.get("content", "") or ""
            }

            # Add the thinking text if present. Three names, one payload:
            # DeepSeek sends reasoning_content, OpenRouter sends reasoning, and
            # both may carry it in reasoning_details[].text. Only reading the
            # first name meant DeepSeek's own contract below
            # (_postprocess_messages_for_provider fills in "") could never be
            # satisfied over OpenRouter.
            reasoning_content = (message.get("reasoning_content")
                                 or message.get("reasoning"))
            # ...but only when the artifacts do not already carry the same
            # text. OpenRouter sends both, and storing each would keep every
            # thought twice in the session. Readers ask
            # ``reasoning_artifacts.thinking_text``, which knows both homes.
            if reasoning_content and not self._reasoning_text_from_details(
                    message.get("reasoning_details")):
                assistant["reasoning_content"] = reasoning_content

            # Add tool calls if present — sanitize to standard fields only.
            # Note: tool_calls was already extracted above for finish_reason handling.
            if tool_calls:
                assistant["tool_calls"] = self._sanitize_tool_calls(tool_calls)

            # Capture reasoning_details verbatim. For Gemini 3.x via OpenRouter
            # this carries the encrypted thought_signature that MUST be sent back
            # on subsequent turns or Google returns MALFORMED_FUNCTION_CALL.
            reasoning_details = message.get("reasoning_details")
            if reasoning_details:
                assistant["reasoning_details"] = reasoning_details

            # Which backend answered: the next request of this run goes back
            # to it (routing_pinned_to_last_backend).
            served_by = (openrouter_routing_info(response_data) or {}).get("selected")
            if served_by:
                assistant["served_by"] = served_by

            # Track usage if available
            usage = response_data.get("usage", {})
            logger.debug(f"Extracted usage from response_data: {usage}")

            result: dict[str, Any] = {"assistant": assistant}

            if usage:
                # Pass through complete usage data (OpenAI may include additional details like cached_tokens, reasoning_tokens etc.)
                result["usage"] = usage
                logger.debug(f"Added usage to result: {result['usage']}")
            else:
                logger.debug("No usage data in response_data")

            # Same contract as the streaming paths: the caller needs to tell a
            # truncated answer ("length") from an empty one.
            if finish_reason:
                result["finish_reason"] = finish_reason

            return result

        except Exception as e:
            logger.error(f"Failed to format response: {e}, raw data: {response_data}")
            # An empty content with no error marker is indistinguishable from
            # "the model said nothing": the agent loop then treats a CLIENT
            # bug (an unexpected response shape from a new gateway backend) as
            # a content problem — retrying the same model, writing an issue,
            # never reaching the fallback chain. Same shape the content_filter
            # branch above uses, and the SDK client's error path.
            return {
                "assistant": {
                    "role": "assistant",
                    "content": "",
                    "error": {
                        "message": (f"Could not parse the provider response "
                                    f"({type(e).__name__}: {e}, "
                                    f"model={self.model})"),
                        "type": "response_format_error",
                    },
                }
            }
