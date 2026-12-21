"""Streaming HTTPX SSE request execution, delta accumulators, salvage, and keep-alive transport mixin."""

from __future__ import annotations

import asyncio
import codecs
from dataclasses import dataclass, field
import json
import logging
import random
import socket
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
    NETWORK_ERRORS, failed_after, is_transient_network_error)
from plugins.llm_common.refusal import refusal_reason
from plugins.llm_common.request_end import ending_error as _ending_error

from .httpx_config import _MAX_HEALS
from .openrouter_routing import openrouter_routing_info

if TYPE_CHECKING:
    from .httpx_client import HTTPXOpenAIClient
    from .httpx_payload import _PreparedRequest

logger = logging.getLogger(__name__)


@dataclass
class _StreamAccumulator:
    """Per-attempt SSE accumulation state, reset cleanly on every retry."""

    content: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    tool_calls: dict[int, dict[str, Any]] = field(default_factory=dict)
    reasoning_details: dict[int, dict[str, Any]] = field(default_factory=dict)
    usage: Any = None
    routing: Optional[dict[str, Any]] = None
    finish_reason: Optional[str] = None
    # why a content filter stopped the answer: the provider's native reason, a model's refusal text
    native_finish_reason: Optional[str] = None
    refusal: list[str] = field(default_factory=list)
    body_429_msg: Optional[str] = None
    body_400_sig_msg: Optional[str] = None
    body_400_enc_msg: Optional[str] = None

    @property
    def has_body_retry(self) -> bool:
        return bool(self.body_429_msg or self.body_400_sig_msg or self.body_400_enc_msg)


class HTTPXStreamingMixin:
    """Streaming SSE request path, TCP keepalive transport, delta accumulators, and final assembly."""

    def _get_keepalive_socket_options(self: HTTPXOpenAIClient) -> list:
        """Get TCP keep-alive socket options for the current platform.

        This prevents connection drops during long "thinking" pauses (e.g., DeepSeek reasoning).
        Especially important on Linux servers where firewalls/proxies may close idle connections.
        """
        options = [
            (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),  # Enable keep-alive
        ]
        # Linux-specific: set keep-alive timing (not available on all platforms)
        if hasattr(socket, "TCP_KEEPIDLE"):
            options.append((socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 15))  # Start after 15s idle
        if hasattr(socket, "TCP_KEEPINTVL"):
            options.append((socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 15))  # Probe every 15s
        if hasattr(socket, "TCP_KEEPCNT"):
            options.append((socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 5))  # 5 probes before giving up
        return options

    def _build_streaming_transport(self: HTTPXOpenAIClient) -> httpx.AsyncHTTPTransport:
        """Build an HTTP/1.1 keep-alive transport carrying the shared TLS context."""
        socket_options = self._get_keepalive_socket_options()
        return httpx.AsyncHTTPTransport(
            retries=0,  # We handle retries ourselves
            socket_options=socket_options,
            # Disable HTTP/2 to avoid potential compatibility issues
            http2=False,
            # httpx ignores the client-level verify once a transport is
            # passed in -- the TLS context has to be handed to the
            # transport itself, or every streaming request builds its
            # own (measured: one CA-bundle load per request).
            verify=self._verify,
        )

    async def _close_streaming_client(
        self: HTTPXOpenAIClient, client: httpx.AsyncClient,
    ) -> None:
        """Safely close a streaming client with a 5s timeout to avoid OpenSSL shutdown hangs."""
        try:
            await asyncio.wait_for(client.aclose(), timeout=5.0)
        except asyncio.TimeoutError:
            logger.warning("Client close timed out, forcing close")
            # Force close without waiting for SSL shutdown
            try:
                await asyncio.shield(asyncio.sleep(0))  # Give event loop a tick
            except Exception:
                pass
        except Exception as close_err:
            logger.debug(f"Error during client close (ignored): {close_err}")

    @staticmethod
    def _accumulate_reasoning_detail(accumulated: dict[int, dict], rd: dict) -> None:
        """Merge one streamed ``reasoning_details`` fragment into the accumulator.

        Keyed by the fragment's ``index``; later fragments for the same index
        append ``data`` and overwrite the remaining keys. Shared by the main
        chunk loop and the tail-buffer parser so a fragment arriving only in
        the unterminated rest buffer is not lost (a dropped Gemini signature
        means MALFORMED_FUNCTION_CALL on the next turn).

        ``index`` is optional on the wire. A fragment without one continues
        the last block when it has the same type and no signature yet, and
        opens a new block otherwise -- keying it as 0 merged a Claude thinking
        block and its redacted sibling into one tampered block, and a signature
        closes a block. A ``None`` value never
        overwrites a field that already holds fragments.
        """
        if "index" in rd:
            rd_index = rd["index"]
        elif accumulated:
            last = max(accumulated)
            open_block = (accumulated[last].get("type") == rd.get("type")
                          and not accumulated[last].get("signature"))
            rd_index = last if open_block else last + 1
        else:
            rd_index = 0
        if rd_index in accumulated:
            existing = accumulated[rd_index]
            for k, v in rd.items():
                if v is None and existing.get(k) is not None:
                    continue
                # Every field that carries payload arrives as FRAGMENTS of one
                # block and must be concatenated: ``text`` (plain thinking),
                # ``summary`` (condensed thinking) and ``data`` (encrypted).
                # Which one is used depends on the block's type, so all three
                # need the same treatment. Overwriting kept only the LAST
                # fragment — silently, because a short thought still looks valid.
                if k in ("data", "text", "summary") and existing.get(k) and isinstance(v, str):
                    existing[k] += v
                else:
                    existing[k] = v
        else:
            accumulated[rd_index] = dict(rd)

    @staticmethod
    def _accumulate_tool_call_delta(accumulated: dict[int, dict], tc_delta: dict) -> int:
        """Merge one streamed tool-call delta into the accumulator (by index).

        Returns the tool-call index the delta belongs to. Shared by the main
        chunk loop and the tail-buffer parser — an argument fragment arriving
        only in the rest buffer would otherwise leave truncated JSON args.
        Keys beyond id/type/function (Gemini's ``extra_content`` with the
        thought signature) are kept as they come, as on the non-streaming path.
        """
        index = tc_delta.get("index", 0)
        if index not in accumulated:
            accumulated[index] = {
                "id": "",
                "type": "function",
                "function": {"name": "", "arguments": ""}
            }
        # Some providers repeat ``"id": ""`` (and empty type/name) on every
        # later chunk of the same call; only a non-empty id may set it, or the
        # call loses its id and its tool result is dropped as orphaned.
        if tc_delta.get("id"):
            accumulated[index]["id"] = tc_delta["id"]
        if "function" in tc_delta:
            func_delta = tc_delta["function"] or {}
            accumulated[index]["function"]["name"] += func_delta.get("name") or ""
            accumulated[index]["function"]["arguments"] += func_delta.get("arguments") or ""
        for key, value in tc_delta.items():
            if key not in ("index", "id", "type", "function") and value is not None:
                accumulated[index][key] = value
        return index

    def _assemble_stream_final_result(
        self: HTTPXOpenAIClient, acc: _StreamAccumulator,
    ) -> dict[str, Any]:
        """Assemble the final assistant payload from accumulated SSE deltas."""
        assistant: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(acc.content) if acc.content else "",
        }
        # Add the thinking text if any — but store it ONCE. OpenRouter sends the
        # same text as ``reasoning`` deltas AND inside reasoning_details blocks,
        # which have to be kept verbatim for replay; a copy here would double
        # every thought in the session. Readers ask ``reasoning_artifacts.thinking_text``.
        thinking = "".join(acc.reasoning)
        if thinking and not self._reasoning_text_from_details(acc.reasoning_details):
            assistant["reasoning_content"] = thinking
        if acc.tool_calls:
            assistant["tool_calls"] = [
                acc.tool_calls[idx] for idx in sorted(acc.tool_calls.keys())
            ]
        if acc.reasoning_details:
            assistant["reasoning_details"] = [
                acc.reasoning_details[idx] for idx in sorted(acc.reasoning_details.keys())
            ]
        if acc.routing and acc.routing.get("selected"):
            assistant["served_by"] = acc.routing["selected"]

        final_result: dict[str, Any] = {"assistant": assistant}
        if acc.usage:
            final_result["usage"] = acc.usage
        # Carry finish_reason to the caller, not just to the hook: "length" means
        # the answer was CUT OFF, which the agent loop must not mistake for an
        # empty response.
        if acc.finish_reason:
            final_result["finish_reason"] = acc.finish_reason
        if acc.finish_reason == "content_filter":
            native = acc.native_finish_reason if acc.native_finish_reason != "content_filter" else None
            why = refusal_reason(native, "".join(acc.refusal))
            if why:
                final_result["refusal"] = why
        return final_result

    def _salvage_rest_buffer(
        self: HTTPXOpenAIClient, line_buffer: str, acc: _StreamAccumulator,
    ) -> bool:
        """Process remaining buffered SSE lines after stream EOF; returns True if [DONE] was seen."""
        if not line_buffer.strip():
            return False
        for line in line_buffer.split("\n"):
            line = line.strip()
            if not line or not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                return True
            try:
                chunk_data = json.loads(data)
                if "usage" in chunk_data:
                    acc.usage = chunk_data["usage"]
                routing = openrouter_routing_info(chunk_data)
                if routing and (acc.routing is None or "available" in routing):
                    acc.routing = routing
                choices = chunk_data.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {})
                    reasoning_delta = (
                        delta.get("reasoning_content") or delta.get("reasoning")
                    )
                    if reasoning_delta:
                        acc.reasoning.append(reasoning_delta)
                    if "content" in delta and delta["content"]:
                        acc.content.append(delta["content"])
                    # Same accumulation as the main loop — fragments that only
                    # arrive in the unterminated rest buffer must not be dropped
                    # (lost signature / broken tool-call args otherwise).
                    if "reasoning_details" in delta and delta["reasoning_details"]:
                        for rd in delta["reasoning_details"]:
                            self._accumulate_reasoning_detail(acc.reasoning_details, rd)
                    if "tool_calls" in delta:
                        for tc_delta in delta["tool_calls"]:
                            self._accumulate_tool_call_delta(acc.tool_calls, tc_delta)
            except json.JSONDecodeError:
                # EXPECTED here: this is the salvage pass over an unterminated
                # buffer, so a partial JSON tail is the normal case. Narrow on
                # purpose — a TypeError/KeyError from the accumulators would be
                # a real bug, and `except Exception` used to bury it in a path
                # that is already degraded.
                pass
            except Exception as salvage_error:
                logger.warning(
                    "Rest-buffer salvage failed on a well-formed chunk (%s): %s",
                    type(salvage_error).__name__,
                    salvage_error,
                )
        return False

    async def _handle_stream_body_errors(
        self: HTTPXOpenAIClient,
        acc: _StreamAccumulator,
        req: _PreparedRequest,
        messages: list,
        response: httpx.Response,
        *,
        attempt: int,
        cancellation_token: Optional[CancellationToken],
        status_scope: Any,
    ) -> bool:
        """Handle SSE body-level 400/429 error signals after the stream client closes.

        Returns ``True`` when the caller should retry (``continue`` the attempt loop),
        ``False`` when no body error was signaled, or raises on exhausted retries.
        """
        payload = req.payload
        url = req.url

        # Body-level 400 signature-bypass retry for streaming (mirrors
        # the non-streaming path). One-shot per request via req.sig_retried.
        if acc.body_400_sig_msg and not req.sig_retried:
            n_patched = self._inject_signature_bypass(payload)
            if n_patched > 0:
                req.sig_retried = True
                logger.warning(
                    "Body-400 stream retry: injecting signature bypass "
                    "token into reasoning_details (likely cross-backend "
                    "Vertex<->AI Studio routing mismatch). model=%s "
                    "patched_blocks=%d detail=%r",
                    self.model, n_patched, acc.body_400_sig_msg[:200],
                )
                await self._report_status(
                    status_scope,
                    f"Signature bypass retry: {self.model}",
                )
                await self._notify_retry(
                    "openai_httpx", self.model, url, True,
                    "body-400 signature bypass (stream)",
                    attempt, self.max_retries + 1,
                )
                req.heals += 1  # a self-heal retries the same attempt
                return True

        # Body-level 400 OpenAI encrypted-reasoning retry for streaming
        # (mirrors the non-streaming path). Two-stage recovery, heals
        # payload AND original session messages.
        if acc.body_400_enc_msg and req.enc_retries < 2:
            recovery = self._recover_encrypted_reasoning(
                acc.body_400_enc_msg, payload, messages, req.enc_retries)
            if recovery:
                req.enc_retries += 1
                logger.warning(
                    "Body-400 stream retry: %s (defective encrypted "
                    "reasoning item). model=%s detail=%r",
                    recovery, self.model, acc.body_400_enc_msg[:500],
                )
                await self._report_status(
                    status_scope,
                    f"Encrypted-reasoning retry: {self.model}",
                )
                await self._notify_retry(
                    "openai_httpx", self.model, url, True,
                    "body-400 encrypted-reasoning strip (stream)",
                    attempt, self.max_retries + 1,
                )
                req.heals += 1  # a self-heal retries the same attempt
                return True

        # Body-level upstream 429 retry for streaming (mirrors the
        # non-streaming path). Drop service_tier from the *local* payload
        # (flex -> standard) on the first 429 without mutating self.
        if acc.body_429_msg and attempt < self.rate_limit_max_retries:
            base = self.rate_limit_backoff * (1.5 ** attempt)
            jitter = base * random.uniform(0.0, 0.5)  # noqa: S311 -- jitter, order or load spread, not a secret
            backoff_time = 0.0 if req.release_pin(self) else base + jitter
            tier_note = ""
            if payload.get("service_tier"):
                dropped = payload.pop("service_tier")
                tier_note = f", dropping service_tier={dropped!r}"
            logger.warning(
                f"Upstream 429 in stream chunk ({acc.body_429_msg[:80]}), "
                f"retrying in {backoff_time:.0f}s "
                f"(attempt {attempt + 1}/{self.rate_limit_max_retries}){tier_note}"
            )
            await self._report_status(
                status_scope,
                f"Upstream 429, retry {attempt + 1}/{self.rate_limit_max_retries}: {self.model} (wait {backoff_time:.0f}s)"
            )
            await self._notify_retry(
                "openai_httpx", self.model, url, True,
                f"Upstream 429 body-error{tier_note}",
                attempt, self.rate_limit_max_retries + 1,
            )
            req.rate_limit_waits += 1
            await self._cancellable_sleep(backoff_time, cancellation_token)
            return True

        # Retries exhausted (or one-shot recovery already spent):
        # raise instead of silently starting another attempt.
        if acc.body_429_msg:
            raise LLMRateLimitError(
                f"Upstream 429 body-error after retries: {acc.body_429_msg[:200]}",
                provider="openai_httpx", model=self.model, retried=req.rate_limit_waits > 0,
            )
        if acc.body_400_sig_msg or acc.body_400_enc_msg:
            detail = acc.body_400_sig_msg or acc.body_400_enc_msg or ""
            msg = f"Unrecoverable body-400 in stream: {detail[:300]}"
            # A request the endpoint refuses as it is: the status
            # error the agent server falls back on, as for a 400.
            raise httpx.HTTPStatusError(
                msg, request=response.request,
                response=httpx.Response(400, text=msg, request=response.request),
            )
        return False

    async def _make_request_streaming(
        self: HTTPXOpenAIClient,
        messages: list,
        tools: list,
        cancellation_token: Optional[CancellationToken] = None,
        status_scope=None,
        response_format: Optional[ResponseFormat] = None,
    ):
        """Make streaming HTTP request that yields chunks.

        Yields:
            dict: Chunks with types: content_delta, tool_call_delta, final
        """
        req = await self._prepare_request(
            messages, tools, is_streaming=True, response_format=response_format,
        )
        payload = req.payload
        url = req.url

        # Retry logic with exponential backoff
        _streaming_request_start = time.time()

        # Every way this request ends reaches post_llm_response exactly once --
        # an answer, a refusal after the retries, a cancelled stream. Without
        # the failed ones the message debugger shows a request that never got
        # a response, and the chat span and the cost readers miss the call.
        ended = False
        # Whether the caller has seen a delta of an attempt that did not
        # finish. A retry starts from scratch, so the caller is told to drop
        # what it has (stream_restart) -- otherwise it shows the text twice.
        yielded_delta = False

        async def _report_end(**info: Any) -> None:
            nonlocal ended
            ended = True
            await self._notify_post_response({
                "provider": "openai_httpx", "model": self.model, "url": url,
                "is_streaming": True,
                "duration_ms": (time.time() - _streaming_request_start) * 1000,
                "timestamp_ms": time.time() * 1000, "provider_pinned": req.pinned, **info,
            })

        last_exception: Exception | None = None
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
                # Accumulators MUST be reset at the start of every attempt:
                # keeping partial chunks from a failed attempt would duplicate
                # text and corrupt tool-call argument JSON.
                acc = _StreamAccumulator()

                # Check cancellation before each attempt
                if cancellation_token and cancellation_token.is_cancelled:
                    raise asyncio.CancelledError("Request cancelled by user")

                if yielded_delta:
                    yielded_delta = False
                    yield {"type": "stream_restart"}

                try:
                    transport = self._build_streaming_transport()
                    client_kwargs: dict[str, Any] = {
                        "timeout": self._timeout,
                        "transport": transport,
                    }
                    # Only include verify if explicitly configured (None means use httpx default)
                    if getattr(self, "_verify", None) is not None:
                        client_kwargs["verify"] = self._verify

                    # Create client - we'll handle cleanup carefully to avoid SSL shutdown segfaults
                    client = httpx.AsyncClient(**client_kwargs)
                    try:
                        logger.debug(
                            f"HTTPX streaming request attempt {attempt + 1}/{self.max_retries + 1} to {url}"
                        )

                        # Make streaming request
                        async with client.stream("POST", url=url, headers=self._headers, json=payload) as response:
                            if await self._handle_http_status_error(
                                response, req, messages,
                                attempt=attempt, is_streaming=True,
                                cancellation_token=cancellation_token,
                                status_scope=status_scope,
                                report_end=_report_end,
                            ):
                                continue

                            # Parse SSE stream with chunk timeout.
                            # Use aiter_bytes() instead of aiter_lines() because aiter_lines()
                            # can block indefinitely inside httpcore when server keeps connection
                            # open but stops sending data.
                            chunk_timeout = self.timeout_config.read
                            line_buffer = ""
                            byte_stream = response.aiter_bytes()
                            # Keep-alive comments reset the per-chunk timeout, so
                            # only events count as progress.
                            silence_limit = self.stream_silence_timeout
                            last_event = time.monotonic()
                            # The network cuts where it likes: a character split
                            # across two chunks must not decode as two U+FFFD.
                            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

                            while True:
                                if cancellation_token and cancellation_token.is_cancelled:
                                    raise asyncio.CancelledError("Request cancelled during streaming")

                                try:
                                    chunk_bytes = await asyncio.wait_for(
                                        byte_stream.__anext__(), timeout=chunk_timeout,
                                    )
                                    line_buffer += decoder.decode(chunk_bytes)
                                except StopAsyncIteration:
                                    break
                                except (asyncio.TimeoutError, *NETWORK_ERRORS) as error:
                                    # the answer is complete; only [DONE] is missing -- whether the
                                    # stream then stalled or the connection dropped
                                    if acc.finish_reason:
                                        logger.warning("HTTPX stream: finish arrived, then %r: %s", error, self.model)
                                        break
                                    if isinstance(error, NETWORK_ERRORS):
                                        raise
                                    logger.warning(f"HTTPX stream chunk timeout after {chunk_timeout}s")
                                    raise httpx.RemoteProtocolError(f"Stream stalled - no data for {chunk_timeout}s")

                                # Process complete lines from buffer
                                while "\n" in line_buffer:
                                    line, line_buffer = line_buffer.split("\n", 1)
                                    line = line.strip()

                                    if not line or not line.startswith("data: "):
                                        continue
                                    last_event = time.monotonic()

                                    data = line[6:]  # Remove "data: " prefix

                                    if data == "[DONE]":
                                        final_result = self._assemble_stream_final_result(acc)
                                        await _report_end(
                                            usage=acc.usage,
                                            routing=acc.routing,
                                            finish_reason=acc.finish_reason,
                                        )
                                        yield {"type": "final", **final_result}
                                        return  # Success - exit retry loop

                                    try:
                                        chunk_data = json.loads(data)
                                    except Exception:
                                        logger.debug(f"Failed to parse chunk data: {data[:100]}")
                                        continue

                                    # Upstream-error chunk (e.g. OpenRouter wrapping a
                                    # provider 429 as a body-error inside SSE).
                                    body_err_msg = self._detect_body_429(chunk_data)
                                    if body_err_msg:
                                        acc.body_429_msg = body_err_msg
                                        break

                                    # Body-level 400: check OpenAI encrypted-reasoning FIRST
                                    # (more specific) so the generic signature detector
                                    # doesn't claim it.
                                    if req.enc_retries < 2:
                                        enc_err = self._detect_openai_encrypted_reasoning_400(chunk_data)
                                        if enc_err:
                                            acc.body_400_enc_msg = enc_err
                                            break
                                    if not req.sig_retried:
                                        sig_err = self._detect_body_400_signature_issue(chunk_data)
                                        if sig_err:
                                            acc.body_400_sig_msg = sig_err
                                            break

                                    # Any other upstream failure mid-stream (OpenRouter
                                    # sends {"error": ...} with finish_reason "error"):
                                    # retried like a dropped stream, then LLMConnectionError.
                                    upstream_err = chunk_data.get("error")
                                    if upstream_err or any(
                                            isinstance(c, dict) and c.get("finish_reason") == "error"
                                            for c in chunk_data.get("choices") or []):
                                        detail = (upstream_err.get("message", upstream_err)
                                                  if isinstance(upstream_err, dict) else upstream_err)
                                        raise httpx.RemoteProtocolError(
                                            f"Upstream error in stream: {str(detail or 'finish_reason error')[:300]}")

                                    # Track usage and routing if available in chunk
                                    if "usage" in chunk_data:
                                        acc.usage = chunk_data["usage"]
                                    routing = openrouter_routing_info(chunk_data)
                                    if routing and (acc.routing is None or "available" in routing):
                                        acc.routing = routing

                                    choices = chunk_data.get("choices", [])
                                    if not choices:
                                        continue

                                    choice = choices[0]
                                    delta = choice.get("delta", {})

                                    fr = choice.get("finish_reason")
                                    if fr:
                                        acc.finish_reason = fr
                                    if choice.get("native_finish_reason"):
                                        acc.native_finish_reason = choice["native_finish_reason"]
                                    if delta.get("refusal"):
                                        acc.refusal.append(delta["refusal"])

                                    # Handle the thinking delta (DeepSeek: reasoning_content,
                                    # OpenRouter: reasoning). Comes BEFORE content in thinking models.
                                    reasoning_delta = (
                                        delta.get("reasoning_content") or delta.get("reasoning")
                                    )
                                    if reasoning_delta:
                                        acc.reasoning.append(reasoning_delta)
                                        yielded_delta = True
                                        yield {
                                            "type": "thinking_delta",
                                            "delta": reasoning_delta,
                                            "accumulated": "".join(acc.reasoning),
                                        }

                                    # Capture reasoning_details verbatim (Gemini 3.x thought_signature).
                                    if "reasoning_details" in delta and delta["reasoning_details"]:
                                        for rd in delta["reasoning_details"]:
                                            self._accumulate_reasoning_detail(acc.reasoning_details, rd)

                                    # Handle content delta
                                    if "content" in delta and delta["content"]:
                                        acc.content.append(delta["content"])
                                        yielded_delta = True
                                        yield {
                                            "type": "content_delta",
                                            "delta": delta["content"],
                                            "accumulated": "".join(acc.content),
                                        }

                                    # Handle tool call deltas
                                    if "tool_calls" in delta:
                                        for tc_delta in delta["tool_calls"]:
                                            index = self._accumulate_tool_call_delta(
                                                acc.tool_calls, tc_delta)
                                            yielded_delta = True
                                            yield {
                                                "type": "tool_call_delta",
                                                "index": index,
                                                "delta": tc_delta,
                                                "accumulated": acc.tool_calls[index],
                                            }

                                if acc.has_body_retry:
                                    break
                                if silence_limit and time.monotonic() - last_event > silence_limit:
                                    if acc.finish_reason:
                                        break  # the answer is complete; only [DONE] is missing
                                    logger.warning(f"HTTPX stream: only keep-alives for {silence_limit:g}s: {self.model}")
                                    raise httpx.RemoteProtocolError(
                                        f"Stream stalled - no event for {silence_limit:g}s, only keep-alives")

                            # A body-level retry was signaled from the chunk parser.
                            # Skip the finalization tail so the handlers after `finally` run.
                            if not acc.has_body_retry:
                                saw_done = self._salvage_rest_buffer(line_buffer, acc)
                                if not saw_done:
                                    # Stream ended without [DONE] - yield final result anyway
                                    logger.warning("Stream ended without [DONE] marker, yielding accumulated content")
                                    # Without a marker we cannot tell a complete answer from one
                                    # cut off mid-generation.
                                    if not acc.finish_reason:
                                        acc.finish_reason = "incomplete_stream"
                                final_result = self._assemble_stream_final_result(acc)
                                await _report_end(
                                    usage=acc.usage,
                                    routing=acc.routing,
                                    finish_reason=acc.finish_reason,
                                )
                                yield {"type": "final", **final_result}
                                return  # Success - exit retry loop
                    finally:
                        await self._close_streaming_client(client)

                    if await self._handle_stream_body_errors(
                        acc, req, messages, response,
                        attempt=attempt,
                        cancellation_token=cancellation_token,
                        status_scope=status_scope,
                    ):
                        continue

                except asyncio.CancelledError as error:
                    # Re-raise cancellation without wrapping -- after telling the
                    # hooks: what streamed so far is billed.
                    logger.info("HTTPX streaming request cancelled by user")
                    if not ended:
                        await _report_end(
                            error=str(error) or "cancelled",
                            usage=acc.usage,
                            routing=acc.routing,
                        )
                    raise

                except httpx.TimeoutException as e:
                    last_exception = e
                    if attempt < self.max_retries:
                        backoff_time = self.retry_backoff * (2 ** attempt)
                        logger.warning(f"Request timeout, retrying in {backoff_time}s: {e}")
                        await self._report_status(status_scope, f"Timeout, retry {attempt + 1}/{self.max_retries}: {self.model}")
                        await self._notify_retry("openai_httpx", self.model, url, True, f"Timeout: {e}", attempt, self.max_retries + 1)
                        await self._cancellable_sleep(backoff_time, cancellation_token)
                        continue
                    else:
                        logger.error(f"Request timed out after {self.max_retries + 1} attempts: {e}")
                        await self._report_status(status_scope, f"Timeout after retries: {self.model}")
                        raise LLMConnectionError(
                            f"Request timed out: {e}", provider="openai_httpx", model=self.model,
                        ) from e

                except httpx.HTTPStatusError as e:
                    last_exception = e
                    if e.response.status_code >= 500 and attempt < self.max_retries:
                        backoff_time = self.retry_backoff * (2 ** attempt)
                        logger.warning(f"Server error {e.response.status_code}, retrying in {backoff_time}s")
                        await self._report_status(status_scope, f"Server error, retry {attempt + 1}/{self.max_retries}: {self.model}")
                        await self._notify_retry("openai_httpx", self.model, url, True, f"Server error ({e.response.status_code})", attempt, self.max_retries + 1)
                        await self._cancellable_sleep(backoff_time, cancellation_token)
                        continue
                    else:
                        error_msg = str(e)
                        logger.error(f"HTTP error (streaming): {error_msg}")
                        await self._report_status(status_scope, f"HTTP error: {self.model}")
                        raise

                except NETWORK_ERRORS as e:
                    last_exception = e
                    if attempt < self.max_retries and is_transient_network_error(e):
                        backoff_time = self.retry_backoff * (2 ** attempt)
                        logger.warning(f"Network/protocol error (stream interrupted), retrying in {backoff_time}s: {e}")
                        await self._report_status(status_scope, f"Network error, retry {attempt + 1}/{self.max_retries}: {self.model}")
                        await self._notify_retry("openai_httpx", self.model, url, True, f"Network error: {e}", attempt, self.max_retries + 1)
                        await self._cancellable_sleep(backoff_time, cancellation_token)
                        continue
                    else:
                        logger.error(f"Network/protocol error {failed_after(e, self.max_retries + 1)}: {e}")
                        await self._report_status(status_scope, f"Network error {failed_after(e, self.max_retries + 1)}: {self.model}")
                        raise LLMConnectionError(
                            f"Network/protocol error: {e}", provider="openai_httpx", model=self.model,
                        ) from e

            # The attempts ran out on a retry: typed, as in the non-streaming path.
            await _report_end(error=f"Request failed after {_effective_max + 1} attempts")
            raise LLMServerError(
                f"Request failed after {_effective_max + 1} attempts: {last_exception!r}",
                provider="httpx", model=self.model,
            ) from last_exception
        except BaseException as error:
            # Whatever ends the request without a report yet -- a cancel during
            # a retry wait, a caller abandoning the stream (GeneratorExit; awaiting
            # is allowed while it closes), an unexpected exception -- is reported
            # here, once, and travels on unchanged.
            if not ended:
                await _report_end(error=_ending_error(error))
            raise
