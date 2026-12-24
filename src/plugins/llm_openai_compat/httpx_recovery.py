"""HTTP error parsing, body-level error detection, signature bypass, and encrypted-reasoning recovery mixin."""

from __future__ import annotations

import logging
import random
import re
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional

import httpx

from agent_system.core.cancellation import CancellationToken
from agent_system.llm.models import (
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMServerError,
)
from agent_system.llm.retry_utils import asks_too_long
from agent_system.utils.reasoning_artifacts import (
    BINDING_REFUSAL,
    strip_all_reasoning_artifacts,
    strip_reasoning_artifacts_containing,
    unsigned_tool_calls,
)
from plugins.llm_common.http_status import retry_after_seconds
from plugins.llm_common.model_dialects import DIALECT_GEMINI_FUNCTION_DECLARATIONS
from plugins.llm_common.quota import quota_exhausted

if TYPE_CHECKING:
    from .httpx_client import HTTPXOpenAIClient
    from .httpx_payload import _PreparedRequest

logger = logging.getLogger(__name__)


class HTTPXRecoveryMixin:
    """Error detection, Retry-After parsing, signature bypass, and encrypted-reasoning self-heal."""

    def _parse_retry_after(self: HTTPXOpenAIClient, retry_after: Optional[str]) -> Optional[float]:
        """Retry-After as seconds (number, duration or HTTP date), as long as the server
        asked: the error hands it on to the model's block and the fallback chain. What is
        slept is decided where the 429 is answered."""
        return retry_after_seconds(retry_after)

    def _parse_error_response(self: HTTPXOpenAIClient, response: httpx.Response) -> str:
        """Extract error message from HTTP error response."""
        try:
            error_data = response.json()
            if "error" in error_data:
                error_info = error_data["error"]
                if isinstance(error_info, dict):
                    return error_info.get("message", f"HTTP {response.status_code}")
                else:
                    return str(error_info)
        except Exception:
            pass

        return f"HTTP {response.status_code}: {response.text[:200]}"

    def _is_gemini_malformed_response(self: HTTPXOpenAIClient, response_data: dict) -> bool:
        """Check if a Gemini response contains a MALFORMED_FUNCTION_CALL error.

        This is a transient, non-deterministic Gemini model error where the model
        fails to generate valid function call JSON. Identical payloads can succeed
        or fail randomly. The response comes as HTTP 200 with finish_reason="error"
        and native_finish_reason="MALFORMED_FUNCTION_CALL", with no usable content
        or tool_calls.

        Returns True only when the response is truly unusable (no tool_calls present).
        If tool_calls ARE present despite the error, returns False so they can be used.

        Decided on the ANSWER's shape, not on the model: an endpoint that never
        produces this native_finish_reason never trips the detector.
        """
        choices = response_data.get("choices", [])
        if not choices:
            return False

        choice = choices[0]
        native_reason = choice.get("native_finish_reason", "")
        if native_reason != "MALFORMED_FUNCTION_CALL":
            return False

        # If tool_calls are present despite the error, they're usually usable
        message = choice.get("message", {})
        if message.get("tool_calls"):
            return False

        return True

    # Pattern Gemini emits when its function-call decoder leaks its internal
    # representation into the text channel instead of the structured tool_calls
    # field. Looks like `call:default_api:NAME{key:value,key:value}` —
    # unquoted keys/values, curly-brace block. Observed when a response had
    # finish_reason=stop (NOT MALFORMED), no tool_calls, and the would-be call
    # as content, causing the agent loop to treat it as a final text answer.
    _GEMINI_INTERNAL_CALL_RE = re.compile(r"^\s*call:default_api:\w+\s*\{")

    def _is_gemini_internal_format_leak(self: HTTPXOpenAIClient, response_data: dict) -> bool:
        """True when Gemini emitted a function call as plain-text content.

        Detection criteria (the answer's shape, not the model's name):
          - response has no tool_calls (otherwise the call worked)
          - message content starts with the `call:default_api:NAME{` marker

        Unlike the MALFORMED case the finish_reason here is usually "stop" —
        Gemini sees its own text as a valid completion. Without this detection
        the agent loop accepts an empty assistant turn and treats it as final.

        Only where the endpoint speaks that dialect: the marker is plain text,
        and a model WRITING about this bug would otherwise lose its answer to a
        retry.
        """
        if self.tool_schema_dialect != DIALECT_GEMINI_FUNCTION_DECLARATIONS:
            return False
        choices = response_data.get("choices", [])
        if not choices:
            return False

        choice = choices[0]
        message = choice.get("message", {})
        if message.get("tool_calls"):
            return False

        content = message.get("content")
        if not isinstance(content, str) or not content:
            return False

        return bool(self._GEMINI_INTERNAL_CALL_RE.match(content))

    @staticmethod
    def _detect_body_400_signature_issue(response_data: Any) -> Optional[str]:
        """Detect a body-level 400 that LIKELY indicates a Gemini thought-signature
        cross-backend mismatch.

        Background: For Gemini via OpenRouter, OR routes requests between Vertex
        and AI Studio backends (per provider_routing.order with allow_fallbacks=true).
        Thought signatures are encrypted blobs keyed to the signing backend - Vertex
        cannot decrypt AI Studio's signatures and vice versa. When OR routes a
        follow-up request to a different backend than the one that signed the last
        assistant turn, Google rejects with "Corrupted thought signature" 400.
        Vertex is strict; AI Studio is lenient and tolerates absence.

        Detection is permissive on purpose: OR often masks the underlying Google
        error to a generic "Provider returned error". We therefore treat ANY
        body-level 400 as a candidate for the signature-strip retry, gated by the
        actual presence of reasoning_details in the payload (otherwise stripping
        does nothing).

        Returns the underlying error string (truthy) for any body-level 400, or
        None for non-400 bodies. The caller decides whether to retry based on
        whether the payload still has reasoning_details to strip.
        """
        if not isinstance(response_data, dict):
            return None
        err = response_data.get("error")
        if not isinstance(err, dict):
            return None
        code = str(err.get("code", ""))
        if code != "400" and "400" not in code:
            return None
        msg = err.get("message", "")
        meta = err.get("metadata") if isinstance(err.get("metadata"), dict) else {}
        raw = meta.get("raw") if isinstance(meta, dict) else None
        # Compose a useful description for logging
        if raw:
            return f"{msg} | raw={raw[:300]}"
        return msg or "Provider returned 400"

    # Google-documented bypass token. Recognized by both Vertex AI (strict)
    # and AI Studio (lenient) as a signal to skip thought_signature validation.
    # Used in reactive recovery when OpenRouter's translation layer or its
    # backend-routing switch (Vertex <-> AI Studio) has produced a signature
    # the target backend can't validate. AI Studio also accepts
    # "context_engineering_is_the_way_to_go" but Vertex does not - so we use
    # the universal one.
    _GEMINI_SIGNATURE_BYPASS = "skip_thought_signature_validator"

    @classmethod
    def _inject_signature_bypass(cls, payload: dict) -> int:
        """Replace the `data` field of every `reasoning.encrypted` block in the
        payload's assistant messages with Google's documented bypass token.

        Returns the number of blocks that were patched. Used by the reactive
        retry on body-level 400 - the structural shape of reasoning_details is
        preserved (type, format, id, index untouched) so OpenRouter still
        translates each block into a Google `thoughtSignature` part, but the
        target backend now sees the bypass token instead of a cross-backend
        signature it can't decrypt.

        Note: only `reasoning.encrypted` blocks carry signatures. `reasoning.text`
        blocks are left alone - they're descriptive text, not signed material.
        Only Google's blocks are patched: the same type carries Claude's
        redacted_thinking (``anthropic-claude-v1``) and OpenAI's chains
        (``openai-responses-v1``), which the token would only corrupt. A block
        without a format is treated as Google's, the format this heal was
        built for. Patched blocks are new dicts in a new list -- the payload
        shares its block dicts with the caller's history.
        """
        patched = 0
        for msg in payload.get("messages") or []:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            rds = msg.get("reasoning_details")
            if not rds:
                continue
            new_rds = []
            for block in rds:
                fmt = block.get("format") if isinstance(block, dict) else None
                if (
                    isinstance(block, dict)
                    and block.get("type") == "reasoning.encrypted"
                    and (not fmt or str(fmt).startswith("google"))
                    and block.get("data") != cls._GEMINI_SIGNATURE_BYPASS
                ):
                    block = {**block, "data": cls._GEMINI_SIGNATURE_BYPASS}
                    patched += 1
                new_rds.append(block)
            msg["reasoning_details"] = new_rds
        return patched

    @staticmethod
    def _detect_openai_encrypted_reasoning_400(response_data: Any) -> Optional[str]:
        """Detect a body-level 400 caused by an unverifiable OpenAI reasoning item.

        OpenAI reasoning models (GPT-5.x, o-series) return reasoning items whose
        ``encrypted_content`` must be round-tripped intact. The provider rejects
        a request with

            "The encrypted content for item rs_… could not be verified.
             Reason: Encrypted content could not be decrypted or parsed."

        Verified root cause (by replaying captured payloads against a pinned
        provider): the blob named in the error is DEFECTIVE AS DELIVERED by
        OpenRouter's Responses→Chat-Completions bridge — observed on assistant
        turns with multiple parallel tool_calls. Byte-identical round-tripping
        cannot heal it, and the rejection is deterministic; all OTHER items of
        the chain keep verifying once the named one is dropped. Backend/org
        switching (an outage-forced reroute breaking the org-bound encryption)
        is the residual second cause.

        Unlike Gemini's thought signatures there is NO bypass token. Recovery is
        ``_recover_encrypted_reasoning``: drop the named item (payload AND
        session), escalate to a full strip only if a second 400 follows.

        Returns the underlying error string for a matching 400, else None.
        """
        if not isinstance(response_data, dict):
            return None
        err = response_data.get("error")
        if not isinstance(err, dict):
            return None
        code = str(err.get("code", ""))
        if code != "400" and "400" not in code:
            return None
        msg = str(err.get("message", ""))
        meta = err.get("metadata") if isinstance(err.get("metadata"), dict) else {}
        raw = str(meta.get("raw", "")) if isinstance(meta, dict) else ""
        haystack = f"{msg} {raw}"
        # Signature of the OpenAI encrypted-reasoning failure. "rs_" is the
        # reasoning-item id prefix; the phrase appears verbatim in the upstream
        # error OpenRouter forwards.
        if "encrypted content" in haystack and ("rs_" in haystack or "reasoning" in haystack.lower()):
            return (f"{msg} | raw={raw[:300]}") if raw else (msg or "encrypted reasoning 400")
        # Claude's preserved thinking: a block replayed behind an edited history
        # (system prompt, tool list or an earlier turn changed). It names no rs_
        # item, so the recovery strips the chain -- Anthropic's documented
        # recovery is the named block and every later one. Retrying unchanged
        # never clears it.
        if BINDING_REFUSAL in haystack.lower():
            return (f"{msg} | raw={raw[:300]}") if raw else msg
        return None

    @staticmethod
    def _strip_reasoning_details(payload: dict, item_id: Optional[str] = None) -> int:
        """Remove ``reasoning_details`` from assistant messages in *payload*.

        Recovery for ``_detect_openai_encrypted_reasoning_400``. With *item_id*,
        only the message(s) carrying a block with that id are stripped (the
        surgical path — the rest of the chain keeps verifying); without it,
        every assistant message is stripped (escalation).

        Returns the number of messages that had reasoning_details removed.
        """
        stripped = 0
        for msg in payload.get("messages") or []:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            if item_id is not None:
                blocks = msg.get("reasoning_details") or []
                if not any(isinstance(b, dict) and b.get("id") == item_id for b in blocks):
                    continue
            removed = msg.pop("reasoning_details", None) is not None
            if item_id is None:
                # The full strip matches the session's (strip_all also drops
                # tool-call signatures).
                calls = unsigned_tool_calls(msg.get("tool_calls"))
                if calls is not None:
                    msg["tool_calls"] = calls
                    removed = True
            stripped += removed
        return stripped

    def _recover_encrypted_reasoning(
        self: HTTPXOpenAIClient, detail: str, payload: dict, messages: list, enc_retries: int
    ) -> Optional[str]:
        """Two-stage recovery for the encrypted-reasoning 400.

        Root cause (verified empirically by replaying captured payloads with a
        pinned provider): OpenRouter's Responses→Chat-Completions bridge can
        deliver a DEFECTIVE encrypted blob for assistant turns with multiple
        parallel tool_calls — the provider then rejects it deterministically
        ("could not be decrypted or parsed") even though we round-trip it
        byte-identically, while every other item of the chain still verifies.

        Stage 0 (surgical): drop ONLY the rs_* item named in the error — from
        the request payload AND the original session messages, so the healing
        persists. Chain, prompt cache and reasoning continuity of the healthy
        turns survive.
        Stage 1 (escalation): full strip of all reasoning artifacts, payload +
        session. The model re-reasons once and rebuilds a fresh chain.

        Returns a short description of the applied recovery for logging, or
        None when no further recovery is available.
        """
        if enc_retries == 0:
            m = re.search(r"\brs_[A-Za-z0-9]+", detail or "")
            if m:
                item_id = m.group(0)
                n_payload = self._strip_reasoning_details(payload, item_id=item_id)
                n_session = strip_reasoning_artifacts_containing(messages, item_id)
                if n_payload or n_session:
                    return (f"targeted strip of {item_id} "
                            f"(payload={n_payload}, session={n_session} msgs)")
            # item id absent or not found in our messages -> escalate directly
        if enc_retries <= 1:
            n_payload = self._strip_reasoning_details(payload)
            n_session = strip_all_reasoning_artifacts(messages)
            if n_payload or n_session:
                return f"full strip (payload={n_payload}, session={n_session} msgs)"
        return None

    async def _handle_body_429(
        self: HTTPXOpenAIClient, text: str, req: _PreparedRequest, *, attempt: int, is_streaming: bool,
        cancellation_token: Optional[CancellationToken], status_scope: Any,
    ) -> None:
        """A rate limit inside a 200 body, for both paths: waits and returns when the caller is to ask again,
        else raises. The flex tier goes with the first one, out of this request only: the client serves others.
        """
        # As for the status 429: a pinned backend's refusal, a cap too, is asked once more without the pin.
        free = attempt < self.rate_limit_max_retries and req.release_pin(self)
        if quota_exhausted(text) and not free:
            raise LLMQuotaExhaustedError(f"Quota exhausted: {text[:200]}", provider="openai_httpx", model=self.model)
        if attempt >= self.rate_limit_max_retries:
            raise LLMRateLimitError(
                f"Upstream 429 body-error after retries: {text[:200]}",
                provider="openai_httpx", model=self.model, retried=req.rate_limit_waits > 0,
            )
        base = self.rate_limit_backoff * (1.5 ** attempt)
        jitter = base * random.uniform(0.0, 0.5)  # noqa: S311 -- jitter, order or load spread, not a secret
        backoff_time = 0.0 if free else base + jitter
        dropped = req.payload.pop("service_tier", None)
        tier_note = f", dropping service_tier={dropped!r}" if dropped else ""
        logger.warning(
            f"Upstream 429 in a 200 body ({text[:80]}), retrying in {backoff_time:.0f}s "
            f"(attempt {attempt + 1}/{self.rate_limit_max_retries}){tier_note}"
        )
        await self._report_status(
            status_scope,
            f"Upstream 429, retry {attempt + 1}/{self.rate_limit_max_retries}: {self.model} (wait {backoff_time:.0f}s)"
        )
        await self._notify_retry(
            "openai_httpx", self.model, req.url, is_streaming, f"Upstream 429 body-error{tier_note}",
            attempt, self.rate_limit_max_retries + 1,
        )
        req.rate_limit_waits += 1
        await self._cancellable_sleep(backoff_time, cancellation_token)

    async def _handle_http_status_error(
        self: HTTPXOpenAIClient,
        response: httpx.Response,
        req: _PreparedRequest,
        messages: list,
        *,
        attempt: int,
        is_streaming: bool,
        cancellation_token: Optional[CancellationToken],
        status_scope: Any,
        report_end: Callable[..., Awaitable[None]],
    ) -> bool:
        """Handle HTTP 4xx/5xx status codes shared across streaming and non-streaming paths.

        Returns ``True`` when the caller should retry (``continue`` the attempt loop),
        ``False`` when the response is not an HTTP error (``status_code < 400``), or
        raises the terminal typed LLM / HTTPX error.
        """
        if response.status_code < 400:
            return False

        # Handle rate limiting (429) - longer backoff + jitter to avoid thundering herd
        if response.status_code == 429:
            retry_after = self._parse_retry_after(response.headers.get("retry-after"))
            if is_streaming:
                error_body = await response.aread()
                full_error_text = error_body.decode(errors="replace") if error_body else ""
            else:
                full_error_text = response.text or ""
            # No wait helps a spent quota: straight to the fallback chain (as llm_openai does). Google words
            # its per-minute limit like a cap ("exceeded your current quota"); a short Retry-After says throttle.
            spent = quota_exhausted(full_error_text) and (retry_after is None or asks_too_long(retry_after))
            # A longer ask is not slept: while this call sleeps, the fallback chain cannot run. A pinned
            # backend's refusal -- a cap too, often that one backend's -- is asked once more without the pin.
            free = attempt < self.rate_limit_max_retries and req.release_pin(self)
            if attempt < self.rate_limit_max_retries and (free or not spent and not asks_too_long(retry_after)):
                base = retry_after or (self.rate_limit_backoff * (1.5 ** attempt))
                jitter = base * random.uniform(0.0, 0.5)  # noqa: S311 -- jitter, order or load spread, not a secret
                # No waiting out a pinned backend's 429: the retry is
                # free to go to another one.
                backoff_time = 0.0 if free else base + jitter
                logger.warning(
                    f"Rate limited (429), retrying in {backoff_time:.0f}s "
                    f"(attempt {attempt + 1}/{self.rate_limit_max_retries})"
                )
                await self._report_status(
                    status_scope,
                    f"Rate limited, retry {attempt + 1}/{self.rate_limit_max_retries}: "
                    f"{self.model} (wait {backoff_time:.0f}s)",
                )
                await self._notify_retry(
                    "openai_httpx", self.model, req.url, is_streaming,
                    "Rate limited (429)", attempt, self.rate_limit_max_retries + 1,
                )
                req.rate_limit_waits += 1
                await self._cancellable_sleep(backoff_time, cancellation_token)
                return True
            # Retries exhausted - raise for fallback
            error_text = full_error_text[:200]
            await self._report_status(status_scope, f"Rate limit exceeded: {self.model}")
            await report_end(error=f"Rate limit: {error_text}")
            if spent:
                raise LLMQuotaExhaustedError(
                    f"Quota exhausted: {error_text}",
                    provider="httpx", model=self.model, retry_after=retry_after,
                )
            raise LLMRateLimitError(
                f"Rate limit exceeded: {error_text}",
                provider="httpx", model=self.model, retry_after=retry_after,
                retried=req.rate_limit_waits > 0,
            )

        # Handle server errors (5xx) - retry with exponential backoff BEFORE reading body
        if response.status_code >= 500 and attempt < self.max_retries:
            backoff_time = 0.0 if req.release_pin(self) else self.retry_backoff * (2 ** attempt)
            logger.warning(f"Server error {response.status_code}, retrying in {backoff_time}s")
            await self._report_status(
                status_scope,
                f"Server error, retry {attempt + 1}/{self.max_retries}: {self.model}",
            )
            await self._notify_retry(
                "openai_httpx", self.model, req.url, is_streaming,
                f"Server error ({response.status_code})", attempt, self.max_retries + 1,
            )
            await self._cancellable_sleep(backoff_time, cancellation_token)
            return True

        # Check remaining HTTP errors (4xx client errors or exhausted 5xx retries)
        if is_streaming:
            error_body = await response.aread()
            full_body = error_body.decode("utf-8", errors="replace")
        else:
            full_body = response.text or ""
        error_msg = f"HTTP {response.status_code}: {full_body[:200]}"
        stream_suffix = " (stream)" if is_streaming else ""
        log_prefix = "HTTP-400 stream retry" if is_streaming else "HTTP-400 retry"

        # A 404 under our own pin: that backend does not serve this model
        # (endpoint list changed, alias moved on). Not a dead model until a
        # request without the pin says so.
        if response.status_code == 404 and req.release_pin(self):
            await self._notify_retry(
                "openai_httpx", self.model, req.url, is_streaming,
                f"404, provider pin released{stream_suffix}", attempt, self.max_retries + 1,
            )
            req.heals += 1  # a self-heal retries the same attempt
            return True
        if req.drop_price_wish(self, response.status_code, full_body):
            await self._notify_retry(
                "openai_httpx", self.model, req.url, is_streaming,
                f"404, price wish dropped{stream_suffix}", attempt, self.max_retries + 1,
            )
            req.heals += 1
            return True

        # Self-healing: OpenAI encrypted-reasoning 400 (defective blob from the
        # OpenRouter bridge) can arrive as an HTTP-STATUS 400 — not just a
        # body-level 400. Recovery happens BEFORE the ERROR log: the healed case
        # is routine self-repair and only logs its own WARNING.
        if response.status_code == 400 and req.enc_retries < 2:
            if (("encrypted content" in full_body and "rs_" in full_body)
                    or BINDING_REFUSAL in full_body.lower()):
                recovery = self._recover_encrypted_reasoning(
                    full_body, req.payload, messages, req.enc_retries)
                if recovery:
                    req.enc_retries += 1
                    logger.warning(
                        "%s: %s (defective encrypted reasoning item). model=%s detail=%r",
                        log_prefix, recovery, self.model, full_body[:500],
                    )
                    await self._report_status(
                        status_scope,
                        f"Encrypted-reasoning retry: {self.model}",
                    )
                    await self._notify_retry(
                        "openai_httpx", self.model, req.url, is_streaming,
                        f"http-400 encrypted-reasoning strip{stream_suffix}",
                        attempt, self.max_retries + 1,
                    )
                    req.heals += 1  # a self-heal retries the same attempt
                    return True

        # Self-healing: Gemini "Corrupted thought signature" can ALSO arrive as
        # an HTTP-STATUS 400 — the body-level bypass doesn't see status-level 400s.
        if (response.status_code == 400 and not req.sig_retried
                and "thought signature" in full_body.lower()):
            n_patched = self._inject_signature_bypass(req.payload)
            if n_patched > 0:
                req.sig_retried = True
                logger.warning(
                    "%s: injecting signature bypass token into reasoning_details "
                    "(%d block(s)). model=%s detail=%r",
                    log_prefix, n_patched, self.model, full_body[:500],
                )
                await self._report_status(
                    status_scope,
                    f"Signature bypass retry: {self.model}",
                )
                await self._notify_retry(
                    "openai_httpx", self.model, req.url, is_streaming,
                    f"http-400 signature bypass{stream_suffix}",
                    attempt, self.max_retries + 1,
                )
                req.heals += 1  # a self-heal retries the same attempt
                return True

        mode = "streaming" if is_streaming else "non-streaming"
        logger.error(f"HTTPX {mode} request failed: {error_msg}")
        if not is_streaming:
            await report_end(error=error_msg)
        if response.status_code >= 500:
            raise LLMServerError(
                error_msg, provider="httpx", model=self.model,
                status_code=response.status_code,
            )
        raise httpx.HTTPStatusError(error_msg, request=response.request, response=response)
