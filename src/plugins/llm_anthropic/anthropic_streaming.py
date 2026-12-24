"""The client's streaming path: ``chat_tools_streaming``, its event loop and its retries."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import time
import uuid
from typing import TYPE_CHECKING, Any, AsyncGenerator, Dict, List, Optional

from agent_system.llm.models import (
    ChatMessage,
)
from agent_system.llm.structured_output import ResponseFormat
from agent_system.utils.reasoning_artifacts import BINDING_REFUSAL
from plugins.llm_common.request_end import ending_error as _ending_error

from . import anthropic_utils, thinking_layout
from .anthropic_api import _DEFAULT_URL, _error_kind, _retry_after, _typed_error, _worth_retrying

if TYPE_CHECKING:
    from .anthropic_client import AnthropicAsyncClient

# one logger, as before the split
logger = logging.getLogger("plugins.llm_anthropic.anthropic_client")


#: Longest retry-after (seconds) this client sleeps itself; a longer one goes to the server.
_MAX_RATE_LIMIT_WAIT = 60.0

async def _next_event(events: Any, cancelled: Optional["asyncio.Future"]) -> Any:
    """The stream's next event, or CancelledError as soon as the run is cancelled.

    Checking the token between events is not enough: the SDK swallows the API's
    keep-alive pings, and a model thinking with display omitted sends nothing
    for minutes -- billed all the while a cancel waits for the next event.
    """
    if cancelled is None:
        return await events.__anext__()
    step = asyncio.ensure_future(events.__anext__())
    try:
        await asyncio.wait({step, cancelled}, return_when=asyncio.FIRST_COMPLETED)
        if step.done():
            return step.result()
    finally:
        if not step.done():
            step.cancel()
            with contextlib.suppress(BaseException):
                await step
    raise asyncio.CancelledError("Request cancelled during streaming")


class AnthropicStreamingMixin:
    """The streaming path and its retry loop."""

    async def chat_tools_streaming(
        self: "AnthropicAsyncClient",
        messages: List[ChatMessage],
        tools: List[Dict],
        cancellation_token=None,
        status_scope=None,
        *,
        response_format: Optional[ResponseFormat] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Stream chat with tools.
        
        Yields events in format compatible with other LLM clients:
        - content_delta: Text content chunks with delta and accumulated
        - tool_call_delta: Tool call information
        - thinking_delta: Extended thinking output (if enabled)
        - final: Final accumulated result
        """
        # Status reporting helper
        async def report_status(message: str) -> None:
            if status_scope is None:
                return
            try:
                await status_scope.progress(message)
            except Exception as e:
                logger.debug(f"Failed to report LLM status: {e}")
        
        self._require_response_format(response_format)
        # Attachments are read, converted and encoded here: not on the event loop.
        system_prompt, converted_messages = await asyncio.to_thread(self._convert_messages, messages)
        anthropic_tools = self._convert_tools(tools) if tools else []
        self._cap_anthropic_cache(system_prompt, converted_messages, anthropic_tools)

        # Build request kwargs
        request_kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": converted_messages,
            "max_tokens": self.max_tokens,
        }
        
        if system_prompt:
            request_kwargs["system"] = system_prompt
        
        if anthropic_tools:
            request_kwargs["tools"] = anthropic_tools
        
        self._add_sampling(request_kwargs, "stop_sequences")

        # Handle extended thinking
        if self.include_thinking:
            request_kwargs["thinking"] = self._build_thinking_param()

        self._add_output_config(request_kwargs, response_format)
        
        # Notify pre-request hook (LLM-client level)
        url = str(getattr(self._client, "_base_url", _DEFAULT_URL))
        await self._notify_pre_request({
            "provider": "anthropic",
            "model": self.model,
            "url": url,
            "payload": request_kwargs,
            "is_streaming": True,
            "timestamp_ms": time.time() * 1000,
        })

        _request_start = time.time()
        # Every way this request ends reaches post_llm_response exactly once --
        # an answer, a refusal after the retries, a cancel, an abandoned stream.
        ended = False
        # Whether the caller has seen a delta of an attempt that did not finish:
        # a retry starts from scratch, so the caller is told to drop what it has.
        yielded_delta = False

        async def report_end(**info: Any) -> None:
            nonlocal ended
            ended = True
            await self._notify_post_response({
                "provider": "anthropic", "model": self.model, "url": url,
                "is_streaming": True, "duration_ms": (time.time() - _request_start) * 1000,
                "timestamp_ms": time.time() * 1000, **info,
            })

        wait_for_cancel = getattr(cancellation_token, "wait_for_cancellation", None)
        cancelled = asyncio.ensure_future(wait_for_cancel()) if callable(wait_for_cancel) else None
        _effective_max = max(self.max_retries, self.rate_limit_max_retries)
        binding_healed = False
        try:
            rate_limit_waits = 0  # the 429 waits this call slept itself: LLMRateLimitError.retried
            for attempt in range(_effective_max + 1):
                if cancellation_token and cancellation_token.is_cancelled:
                    raise asyncio.CancelledError("Request cancelled by user")
                if yielded_delta:
                    yielded_delta = False
                    yield {"type": "stream_restart"}

                # Accumulators, fresh for every attempt: a retry starts from scratch.
                accumulated_content: List[str] = []
                accumulated_thinking: List[str] = []
                # Verbatim thinking/redacted_thinking blocks incl. signatures — see
                # _serialize_thinking_blocks.
                thinking_blocks: List[Dict[str, Any]] = []
                accumulated_tool_calls: Dict[str, Dict[str, Any]] = {}
                accumulated_usage: Optional[Dict[str, Any]] = None
                current_tool_call_id: Optional[str] = None
                current_tool_name: Optional[str] = None
                current_tool_input: str = ""
                stop: Optional[str] = None
                refusal: Optional[str] = None

                try:
                    logger.debug(f"[Anthropic] Starting streaming request to {self.model} (attempt {attempt + 1})")

                    async with self._client.messages.stream(**request_kwargs) as stream:
                        events = stream.__aiter__()
                        while True:
                            try:
                                event = await _next_event(events, cancelled)
                            except StopAsyncIteration:
                                break
                            if cancellation_token and cancellation_token.is_cancelled:
                                raise asyncio.CancelledError("Request cancelled during streaming")

                            event_type = event.type if hasattr(event, "type") else str(type(event).__name__)

                            # Handle content block start
                            if event_type == "content_block_start":
                                block = event.content_block
                                block_type = getattr(block, "type", None)

                                if block_type == "tool_use":
                                    current_tool_call_id = getattr(block, "id", f"call_{uuid.uuid4().hex[:16]}")
                                    current_tool_name = getattr(block, "name", "")
                                    current_tool_input = ""
                                    logger.debug(f"[Anthropic] Tool call started: {current_tool_name}")

                            # Handle content block delta
                            elif event_type == "content_block_delta":
                                delta = event.delta
                                delta_type = getattr(delta, "type", None)

                                if delta_type == "text_delta":
                                    text = getattr(delta, "text", "")
                                    accumulated_content.append(text)

                                    all_text = "".join(accumulated_thinking) + "".join(accumulated_content)
                                    yielded_delta = True
                                    yield {
                                        "type": "content_delta",
                                        "delta": text,
                                        "accumulated": all_text
                                    }

                                elif delta_type == "thinking_delta":
                                    thinking_text = getattr(delta, "thinking", "")
                                    accumulated_thinking.append(thinking_text)

                                    yielded_delta = True
                                    yield {
                                        "type": "thinking_delta",
                                        "delta": thinking_text,
                                        "accumulated": "".join(accumulated_thinking)
                                    }

                                elif delta_type == "input_json_delta":
                                    partial_json = getattr(delta, "partial_json", "")
                                    current_tool_input += partial_json

                            # Handle content block stop
                            elif event_type == "content_block_stop":
                                if current_tool_call_id and current_tool_name:
                                    # The input as the model sent it. Not repaired here:
                                    # tool_execution rejects malformed arguments and the
                                    # model sends the call again -- a repaired guess ran as
                                    # if it were the call, and input nothing could repair
                                    # ran with {} (2026-09-11).

                                    tool_call = {
                                        "id": current_tool_call_id,
                                        "type": "function",
                                        "function": {
                                            "name": current_tool_name,
                                            "arguments": current_tool_input or "{}"
                                        }
                                    }
                                    accumulated_tool_calls[current_tool_call_id] = tool_call

                                    yielded_delta = True
                                    yield {
                                        "type": "tool_call_delta",
                                        "index": len(accumulated_tool_calls) - 1,
                                        "delta": {"function": {"name": current_tool_name}},
                                        "accumulated": tool_call
                                    }

                                    logger.debug(f"[Anthropic] Tool call complete: {current_tool_name}")
                                    current_tool_call_id = None
                                    current_tool_name = None
                                    current_tool_input = ""

                            # Handle message delta (usage info)
                            elif event_type == "message_delta":
                                usage = getattr(event, "usage", None)
                                if usage:
                                    accumulated_usage = self._extract_usage(usage)

                        # Get final message for complete usage info
                        final_message = await stream.get_final_message()
                        if final_message and final_message.usage:
                            accumulated_usage = self._extract_usage(final_message.usage)
                        # why the answer ended: a cut (max_tokens) or a refusal must reach the loop's guards
                        stop = anthropic_utils.finish_reason(getattr(final_message, "stop_reason", None))
                        refusal = anthropic_utils.refusal_text(final_message)
                        # The accumulated final message is the ONLY place the thinking
                        # blocks' signatures exist — the stream deltas carry text only
                        # (and with display="omitted", the default on Opus 5 / Sonnet 5
                        # / Fable 5, not even that). Capture them verbatim here.
                        if final_message:
                            thinking_blocks = self._serialize_thinking_blocks(final_message)

                except asyncio.CancelledError:
                    logger.info("[Anthropic] Request cancelled by user")
                    raise

                except Exception as e:
                    error_str = str(e)
                    kind = _error_kind(e)

                    if kind == "rate_limit":
                        asked = _retry_after(e)
                        base_wait = 60.0 if asked is None else asked
                        wait_time = base_wait + base_wait * random.uniform(0.0, 0.5)  # noqa: S311 -- jitter, order or load spread, not a secret
                        # A longer wait is not slept here: while this call sleeps, the
                        # server's fallback chain cannot run. It blocks the model for
                        # retry_after and moves on instead.
                        if asked is not None and asked > _MAX_RATE_LIMIT_WAIT:
                            wait_time = asked
                        elif attempt < self.rate_limit_max_retries:
                            await report_status(f"Rate limit, waiting {wait_time:.0f}s, retry {attempt + 1}/{self.rate_limit_max_retries}: {self.model}")
                            logger.warning(
                                f"[Anthropic] Rate limit hit. Waiting {wait_time:.1f}s before retry "
                                f"(attempt {attempt + 1}/{self.rate_limit_max_retries})"
                            )
                            await self._notify_retry("anthropic", self.model, url, True, f"Rate limit (429): {error_str[:200]}", attempt, self.rate_limit_max_retries + 1)
                            rate_limit_waits += 1
                            await self._cancellable_sleep(wait_time, cancellation_token)
                            continue
                        await report_status(f"Rate limit exceeded after {attempt + 1} attempts: {self.model}")
                        raise _typed_error(e, kind, self.model, wait_time, retried=rate_limit_waits > 0) from e

                    # Overloaded, other 5xx, an error event mid-stream, a dropped or
                    # timed-out connection: retried from scratch with backoff.
                    if _worth_retrying(kind, e) and attempt < self.max_retries:
                        wait_time = 2.0 * (2 ** attempt)  # 2s, 4s, 8s
                        label = "Service overloaded" if "overloaded" in error_str.lower() else (
                            "Server error" if kind == "server" else "Connection error")
                        await report_status(f"{label}, retry {attempt + 1}/{self.max_retries} in {wait_time:.0f}s: {self.model}")
                        logger.warning(
                            f"[Anthropic] {label}. Waiting {wait_time:.1f}s "
                            f"(attempt {attempt + 1}/{self.max_retries + 1})"
                        )
                        await self._notify_retry("anthropic", self.model, url, True, f"{label}: {error_str[:200]}", attempt, self.max_retries + 1)
                        await self._cancellable_sleep(wait_time, cancellation_token)
                        continue

                    # Claude's preserved thinking: a block replayed behind an edited
                    # history (system prompt, tool list, an earlier turn) is refused
                    # on an enforcing account, on every later request too -- the
                    # same body never clears it. Anthropic's recovery: strip the
                    # named block and every thinking block after it, from the
                    # session as well, and retry once.
                    if (not binding_healed and attempt < _effective_max
                            and BINDING_REFUSAL in error_str.lower()):
                        binding_healed = True
                        n = thinking_layout.strip_from_refused(messages, request_kwargs["messages"], error_str)
                        system_prompt, converted_messages = await asyncio.to_thread(self._convert_messages, messages)
                        self._cap_anthropic_cache(system_prompt, converted_messages, anthropic_tools)
                        request_kwargs["messages"] = converted_messages
                        logger.warning("[Anthropic] Thinking bound to an edited history refused: "
                                       "stripped it from %d message(s), retrying. model=%s", n, self.model)
                        await self._notify_retry("anthropic", self.model, url, True,
                                                 "thinking-binding strip", attempt, _effective_max + 1)
                        continue

                    # Non-recoverable error
                    await report_status(f"Request failed: {self.model}")
                    logger.error(f"[Anthropic] Error: {error_str}")
                    typed = _typed_error(e, kind, self.model)
                    if typed is e:
                        raise
                    raise typed from e

                # Build final result
                assistant: Dict[str, Any] = {
                    "role": "assistant",
                    "content": "".join(accumulated_content)
                }

                if accumulated_tool_calls:
                    assistant["tool_calls"] = list(accumulated_tool_calls.values())

                # Inside `assistant` because the agent loop only reads
                # llm_out["assistant"] when building the ChatMessage.
                if thinking_blocks:
                    assistant["thinking_blocks"] = thinking_blocks
                    assistant["thinking_model"] = self.model

                final_result: Dict[str, Any] = {"assistant": assistant}
                if accumulated_usage:
                    final_result["usage"] = accumulated_usage
                if stop:
                    final_result["finish_reason"] = stop
                if refusal:
                    final_result["refusal"] = refusal

                # Include thinking in final result if present
                if accumulated_thinking:
                    final_result["thinking"] = "".join(accumulated_thinking)

                logger.debug(
                    f"[Anthropic] Streaming complete: {len(accumulated_content)} content parts, "
                    f"{len(accumulated_tool_calls)} tool calls"
                )

                await report_end(usage=accumulated_usage, finish_reason=stop)
                yield {"type": "final", **final_result}
                return  # Success
        except BaseException as error:
            # Whatever ends the request without a report yet -- a cancel during
            # a retry wait, a caller abandoning the stream (GeneratorExit; awaiting
            # is allowed while it closes), an unexpected exception -- is reported
            # here, once, and travels on unchanged.
            if not ended:
                await report_end(error=_ending_error(error))
            raise
        finally:
            if cancelled is not None:
                cancelled.cancel()
