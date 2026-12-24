"""The streaming Chat Completions path of ``OpenAIAsyncClient``."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time as _time
from typing import TYPE_CHECKING, Any, Optional, cast

import httpx

from agent_system.llm.models import ChatMessage
from agent_system.llm.structured_output import ResponseFormat
from agent_system.utils.id import short_id
from plugins.llm_common.refusal import refusal_reason
from plugins.llm_common.request_end import ending_error as _ending_error

from .openai_api import _error_body, _error_in, _sdk_error, _status_of, _usage_dict

if TYPE_CHECKING:
    from .openai_client import OpenAIAsyncClient


class OpenAIStreamingMixin:
    """Streaming Chat Completions request loop: chunks, tool-call deltas, retries, endings."""

    async def _chat_tools_streaming_chat_completions(self: "OpenAIAsyncClient",
                                                     messages: list[ChatMessage], tools: list[dict], cancellation_token=None, status_scope=None,
                                                     response_format: Optional[ResponseFormat] = None):
        """Original Chat Completions API streaming implementation."""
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
        
        opts = await self._request_opts(messages, tools, response_format,
                                        stream=True, stream_options={"include_usage": True})
        chunk_timeout = self._timeout if isinstance(self._timeout, (int, float)) else (self._timeout.read if hasattr(self._timeout, 'read') else 60.0)

        max_attempts = self._retry_max_attempts
        _request_start = _time.time()
        await self._notify_pre_request({
            "provider": "openai", "model": self.model,
            "url": self._base_url, "is_streaming": True,
            "timestamp_ms": _request_start * 1000,
        })

        # Every way this request ends reaches post_llm_response exactly once --
        # an answer, a refusal after the retries, a cancel, a caller that stops
        # reading. What streamed so far is billed; its usage is known only when
        # the usage chunk came before the end.
        ended = False
        accumulated_usage = None
        # Whether the caller has seen a delta of an attempt that did not finish.
        # A retry starts from scratch, so the caller is told to drop what it has
        # (stream_restart) -- otherwise it shows the text twice.
        yielded_delta = False

        async def report_end(**info: Any) -> None:
            nonlocal ended
            ended = True
            await self._notify_post_response({
                "provider": "openai", "model": self.model, "url": self._base_url, "is_streaming": True,
                "duration_ms": (_time.time() - _request_start) * 1000,
                "timestamp_ms": _time.time() * 1000, **info,
            })

        try:
            rate_limit_waits = 0  # the 429 waits this call slept itself: LLMRateLimitError.retried
            for attempt in range(1, max_attempts + 1):
                # CancelledError is what the agent server reports as a cancel; a
                # plain Exception would reach it as an upstream error (fallback).
                if cancellation_token and cancellation_token.is_cancelled:
                    raise asyncio.CancelledError("Request cancelled by user")
                if yielded_delta:
                    yielded_delta = False
                    yield {"type": "stream_restart"}

                accumulated_content = []
                accumulated_refusal: list[str] = []
                accumulated_reasoning = []  # the model's thinking, if it sends any
                accumulated_tool_calls = {}
                accumulated_usage = None  # usage information from final chunk
                finish_reason = None
                stream = None
                try:
                    client_any = cast(Any, self._client)
                    # OpenAI SDK's create() is async and returns AsyncStream when awaited
                    stream = await client_any.chat.completions.create(**opts)
                    error = await _error_body(stream)
                    if error:
                        raise _sdk_error(error, self._base_url)
                    stream_iter = stream.__aiter__()

                    while True:
                        if cancellation_token and cancellation_token.is_cancelled:
                            raise asyncio.CancelledError("Request cancelled by user")

                        try:
                            chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=chunk_timeout)
                        except StopAsyncIteration:
                            break  # Stream completed normally
                        except asyncio.TimeoutError:
                            logger.warning(f"Stream chunk timeout after {chunk_timeout}s (attempt {attempt}/{max_attempts})")
                            raise httpx.RemoteProtocolError(f"Stream stalled - no data for {chunk_timeout}s")

                        # Usage arrives in the final chunk (stream_options include_usage).
                        accumulated_usage = _usage_dict(getattr(chunk, 'usage', None)) or accumulated_usage

                        choices = chunk.choices if hasattr(chunk, 'choices') else []
                        if not choices:
                            continue
                        error = _error_in(chunk)
                        if error:
                            raise _sdk_error(error, self._base_url)
                        reason = getattr(choices[0], 'finish_reason', None)
                        if isinstance(reason, str):
                            finish_reason = reason

                        delta = choices[0].delta if hasattr(choices[0], 'delta') else None
                        if not delta:
                            continue

                        # Handle the thinking delta. Two names carry one payload —
                        # DeepSeek calls it reasoning_content, OpenRouter calls it
                        # reasoning — and only one of them ever arrives. The text
                        # used to be streamed live and then dropped: nothing kept
                        # it, so no session, no debugger row and no later turn saw
                        # what the model had thought.
                        #
                        # Only real strings count: on a mock every attribute exists
                        # and is truthy, which would make this read its own noise.
                        _reasoning_delta = next(
                            (value for value in (getattr(delta, 'reasoning_content', None),
                                                 getattr(delta, 'reasoning', None))
                             if isinstance(value, str) and value), None)
                        if _reasoning_delta:
                            accumulated_reasoning.append(_reasoning_delta)
                            yielded_delta = True
                            yield {
                                "type": "thinking_delta",
                                "delta": _reasoning_delta
                            }

                        # Handle content delta
                        if isinstance(getattr(delta, 'refusal', None), str):
                            accumulated_refusal.append(delta.refusal)
                        if hasattr(delta, 'content') and delta.content:
                            accumulated_content.append(delta.content)
                            yielded_delta = True
                            yield {
                                "type": "content_delta",
                                "delta": delta.content,
                                "accumulated": "".join(accumulated_content)
                            }

                        # Handle tool call deltas
                        if hasattr(delta, 'tool_calls') and delta.tool_calls:
                            for tc_delta in delta.tool_calls:
                                index = tc_delta.index if hasattr(tc_delta, 'index') else 0

                                if index not in accumulated_tool_calls:
                                    accumulated_tool_calls[index] = {
                                        "id": getattr(tc_delta, "id", None) or f"call_{short_id()}",
                                        "type": "function",
                                        "function": {"name": "", "arguments": ""}
                                    }

                                # Accumulate function name
                                if hasattr(tc_delta, 'function') and hasattr(tc_delta.function, 'name') and tc_delta.function.name:
                                    accumulated_tool_calls[index]["function"]["name"] += tc_delta.function.name

                                # Accumulate arguments
                                if hasattr(tc_delta, 'function') and hasattr(tc_delta.function, 'arguments') and tc_delta.function.arguments:
                                    accumulated_tool_calls[index]["function"]["arguments"] += tc_delta.function.arguments

                                # Update ID if provided
                                if hasattr(tc_delta, 'id') and tc_delta.id:
                                    accumulated_tool_calls[index]["id"] = tc_delta.id

                                yielded_delta = True
                                yield {
                                    "type": "tool_call_delta",
                                    "index": index,
                                    "delta": {
                                        "id": getattr(tc_delta, "id", None),
                                        "function": {
                                            "name": getattr(getattr(tc_delta, "function", None), "name", None),
                                            "arguments": getattr(getattr(tc_delta, "function", None), "arguments", None)
                                        }
                                    },
                                    "accumulated": accumulated_tool_calls[index]
                                }

                    # Build final message
                    assistant = {"role": "assistant", "content": "".join(accumulated_content) if accumulated_content else None}

                    # This client keeps no reasoning_details, so the message is the
                    # only home the thinking has here — no second copy to avoid.
                    if accumulated_reasoning:
                        assistant["reasoning_content"] = "".join(accumulated_reasoning)

                    if accumulated_tool_calls:
                        tool_calls_list = [accumulated_tool_calls[i] for i in sorted(accumulated_tool_calls.keys())]
                        assistant["tool_calls"] = tool_calls_list

                    final_result: dict[str, Any] = {"assistant": assistant}
                    if accumulated_usage:
                        final_result["usage"] = accumulated_usage
                    if finish_reason:
                        # The agent's truncation guard reads it ("length").
                        final_result["finish_reason"] = finish_reason
                    why = refusal_reason("".join(accumulated_refusal))
                    if finish_reason == "content_filter" and why:
                        final_result["refusal"] = why

                    await report_end(usage=accumulated_usage, finish_reason=finish_reason)
                    yield {"type": "final", **final_result}
                    return  # Success - exit retry loop

                except Exception as e:
                    retry = self._retry_wait(e, attempt)
                    if retry is not None and attempt < max_attempts:
                        label, wait = retry
                        await report_status(f"{label}, retry {attempt}/{max_attempts} in {wait:.0f}s: {self.model}")
                        logger.warning("OpenAI stream: %s, retrying in %.1f sec (attempt %d/%d)", label, wait, attempt, max_attempts)
                        await self._notify_retry("openai", self.model, self._base_url, True, label, attempt - 1, max_attempts)
                        rate_limit_waits += _status_of(e) == 429
                        await self._cancellable_sleep(wait, cancellation_token)
                        continue
                    final = self._final_error(e, attempt, rate_limit_waits)
                    if final is e:
                        raise
                    if final is not None:
                        await report_status(f"Stream failed after {attempt} attempts: {self.model}")
                        raise final from e
                    logger.exception("OpenAI streaming failed: %s", e)
                    await report_end(error=str(e))
                    # The shape the agent server reads (message/type).
                    yield {"type": "final", "assistant": {"role": "assistant", "content": "",
                                                          "error": {"error": True, "type": "openai_api_error", "message": str(e)}}}
                    return
                finally:
                    # The SDK stream holds the HTTP response: close it now, not
                    # whenever the garbage collector gets to it.
                    if stream is not None:
                        with contextlib.suppress(Exception):
                            await stream.close()
        except BaseException as error:
            # Whatever ended the request without a report -- a cancel, a cancel
            # during a retry wait, a caller abandoning the stream (GeneratorExit;
            # awaiting is allowed while it closes), a refusal after the retries --
            # is reported here, once, and travels on unchanged.
            if not ended:
                await report_end(error=_ending_error(error), usage=accumulated_usage)
            raise
