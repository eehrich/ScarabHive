"""The SDK client's streaming path: ``chat_tools_streaming`` and its retry loop."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import uuid
from contextlib import aclosing
from typing import TYPE_CHECKING, Any, AsyncGenerator, Dict, List, Optional

import httpx

from agent_system.llm.models import (
    ChatMessage,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
)
from agent_system.llm.retry_utils import is_rate_limit_error, parse_retry_delay
from agent_system.llm.structured_output import ResponseFormat
from agent_system.utils.json_utils import repair_json
from plugins.llm_common.quota import quota_exhausted

from .gemini_request_end import RequestEnd, is_refusal, raise_after_retries
from .gemini_sdk_common import _reason
from .gemini_signatures import signature_b64, signed_call, text_signature_details
from .gemini_stream import (
    StreamingLoopDetector,
    ThinkingProgressTracker,
    content_filter_reason,
)
from .gemini_thinking import (
    adjust_thinking_for_retry,
)
from .gemini_tool_filter import extract_available_tool_names, filter_unavailable_tool_calls

if TYPE_CHECKING:
    from .gemini_sdk_client import GeminiSDKClient

# one logger for the SDK client, as before the split
logger = logging.getLogger("plugins.llm_gemini.gemini_sdk_client")


class GeminiSDKStreamingMixin:
    """The streaming path and its retry loop."""

    async def chat_tools_streaming(
        self: "GeminiSDKClient",
        messages: List[ChatMessage],
        tools: List[Dict],
        cancellation_token=None,
        status_scope=None,
        *,
        response_format: Optional[ResponseFormat] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Stream chat with tools using official SDK.
        
        Yields events in format compatible with gemini_client.py:
        - content_delta: Text content chunks with delta and accumulated
        - tool_call_delta: Tool call information
        - final: Final accumulated result
        """
        self._require_response_format(response_format)
        end = RequestEnd(self, "gemini_sdk", is_streaming=True)
        # aclosing: a caller that stops reading closes the request with it.
        async with aclosing(self._stream(messages, tools, cancellation_token, status_scope,
                                         response_format, end)) as stream:
            try:
                async for chunk in stream:
                    yield chunk
            except BaseException as error:
                await end.fail(error)
                raise

    async def _stream(self: "GeminiSDKClient", messages, tools, cancellation_token, status_scope,
                      response_format, end: RequestEnd) -> AsyncGenerator[Dict[str, Any], None]:
        # Extract available tool names to filter out unavailable tool calls from history
        # This prevents UNEXPECTED_TOOL_CALL when switching agents
        available_tool_names = extract_available_tool_names(tools)
        
        # Filter messages to remove/convert tool calls for unavailable tools
        filtered_messages = filter_unavailable_tool_calls(messages, available_tool_names)
        
        system_instruction, contents = self._convert_messages_to_sdk(filtered_messages)
        sdk_tools = self._convert_tools_to_sdk(tools)
        
        # Note: Empty contents fallback is now handled in convert_openai_messages_to_gemini()
        # in gemini_utils.py. The _convert_messages_to_sdk method will always return at least
        # one content item due to the centralized fallback.
        
        # Track MALFORMED_FUNCTION_CALL for auto-retry
        got_malformed_function_call = False
        # Whether the caller has seen a delta of an attempt that did not
        # finish: a retry starts from scratch, so it is told to drop what it
        # has (stream_restart) -- otherwise it shows the text twice.
        yielded_delta = False
        # Loop detection utilities
        loop_detector = StreamingLoopDetector()
        progress_tracker = ThinkingProgressTracker()
        
        # Status reporting helper
        async def report_status(message: str) -> None:
            if status_scope is None:
                return
            try:
                await status_scope.progress(message)
            except Exception as e:
                logger.debug(f"Failed to report LLM status: {e}")
        
        await end.start("", {
            "contents_count": len(contents),
            "has_tools": sdk_tools is not None,
            "has_system": system_instruction is not None,
        })

        last_exception = None
        _effective_max = max(self.max_retries, self.rate_limit_max_retries)
        rate_limit_waits = 0  # the 429 waits this call slept itself: LLMRateLimitError.retried
        for attempt in range(_effective_max + 1):
            if cancellation_token and cancellation_token.is_cancelled:
                raise asyncio.CancelledError("Request cancelled before attempt")
            if yielded_delta:
                yielded_delta = False
                yield {"type": "stream_restart"}

            # Every attempt starts from scratch.
            accumulated_content = []  # Only non-thought content
            accumulated_thoughts = []  # Thought summaries
            accumulated_tool_calls = {}  # id -> tool call
            accumulated_usage = end.usage = None
            filtered = None  # why a safety filter stopped the answer (content_filter_reason)
            # The signature of the answer's text part (Google: often an empty
            # last part when streaming); a call's signature stays on that call.
            text_sig = None
            loop_detector.reset()
            progress_tracker.reset()

            # Per-attempt flag: a stale True from an earlier attempt made the
            # MAX_TOKENS check throw away good follow-up answers and re-request.
            # (got_malformed_function_call stays sticky on purpose -- mode=ANY.)
            hit_max_tokens = False

            # On retry after MALFORMED_FUNCTION_CALL, force function calling with mode=ANY
            # This helps the model generate proper JSON instead of Python code
            force_any_mode = attempt > 0 and got_malformed_function_call
            
            # DEFENSIVE RETRY: On retry, reduce thinking to avoid token exhaustion
            retry_thinking_budget, retry_thinking_level = adjust_thinking_for_retry(
                attempt,
                self.extra_params.get("thinking_budget"),
                self.extra_params.get("thinking_level"),
            )
            if attempt > 0 and (retry_thinking_budget != self.extra_params.get("thinking_budget") or 
                               retry_thinking_level != self.extra_params.get("thinking_level")):
                logger.info(
                    f"[GeminiSDK] Retry #{attempt}: reducing thinking "
                    f"(budget: {self.extra_params.get('thinking_budget')} -> {retry_thinking_budget}, "
                    f"level: {self.extra_params.get('thinking_level')} -> {retry_thinking_level})"
                )
            
            generation_config = self._build_generation_config(
                system_instruction, sdk_tools, force_any_mode=force_any_mode,
                retry_thinking_budget=retry_thinking_budget,
                retry_thinking_level=retry_thinking_level,
                response_format=response_format,
            )
            if force_any_mode:
                logger.debug(f"[GeminiSDK] Retry #{attempt} with forced function calling (mode=ANY)")
            
            try:
                logger.debug(f"[GeminiSDK] Starting streaming request to {self.model} (attempt {attempt + 1})")
                logger.debug(f"[GeminiSDK] Contents count: {len(contents)}")
                logger.debug(f"[GeminiSDK] Has system instruction: {system_instruction is not None}")
                logger.debug(f"[GeminiSDK] Has tools: {sdk_tools is not None}")
                
                # Log content summary for debugging 400 errors
                for i, content in enumerate(contents):
                    role = content.role
                    parts_summary = []
                    for p in content.parts:
                        if hasattr(p, 'text') and p.text:
                            parts_summary.append(f"text({len(p.text)} chars)")
                        elif hasattr(p, 'function_call') and p.function_call:
                            parts_summary.append(f"function_call({p.function_call.name})")
                        elif hasattr(p, 'function_response') and p.function_response:
                            parts_summary.append(f"function_response({p.function_response.name})")
                        elif hasattr(p, 'inline_data') and p.inline_data:
                            data_len = len(p.inline_data.data) if p.inline_data.data else 0
                            parts_summary.append(f"inline_data({p.inline_data.mime_type}, {data_len} bytes)")
                        else:
                            parts_summary.append("empty_part")
                    logger.debug(f"[GeminiSDK] Content[{i}] role={role} parts=[{', '.join(parts_summary)}]")
                
                # Use cancellable stream wrapper for cancellation support
                stream_coro = self._client.aio.models.generate_content_stream(
                    model=self.model,
                    contents=contents,
                    config=generation_config,
                )
                chunk_count = 0
                async with aclosing(self._cancellable_stream(stream_coro, cancellation_token)) as chunks:
                    async for chunk in chunks:
                        chunk_count += 1
                        # Usage first: a chunk without candidates or content
                        # may carry it (the last one often does), and those
                        # are skipped below.
                        if getattr(chunk, 'usage_metadata', None):
                            accumulated_usage = end.usage = self._extract_usage(chunk.usage_metadata)
                        filtered = content_filter_reason(chunk) or filtered

                        # Process chunk
                        if not chunk.candidates:
                            logger.debug(f"[GeminiSDK] Chunk {chunk_count} with no candidates: {type(chunk)}")
                            continue
                    
                        candidate = chunk.candidates[0]
                    
                        # Debug: log raw candidate info
                        raw_fr = getattr(candidate, 'finish_reason', None)
                        has_content = bool(candidate.content and candidate.content.parts)
                        num_parts = len(candidate.content.parts) if candidate.content and candidate.content.parts else 0
                        logger.debug(f"[GeminiSDK] Chunk {chunk_count}: finish_reason={raw_fr}, has_content={has_content}, parts={num_parts}")
                    
                        # Always log finish_reason (critical for debugging MALFORMED_FUNCTION_CALL)
                        has_finish_reason = False
                        if hasattr(candidate, 'finish_reason') and candidate.finish_reason:
                            has_finish_reason = True
                            loop_detector.reset()  # Reset on finish_reason
                            progress_tracker.reset()  # Reset on finish_reason
                            finish_reason_str = str(candidate.finish_reason)
                            finish_msg = getattr(candidate, 'finish_message', None)
                        
                            # Detect MALFORMED_FUNCTION_CALL for auto-retry
                            if 'MALFORMED' in finish_reason_str:
                                got_malformed_function_call = True
                                # Log contents to debug what was sent (including inline_data)
                                contents_json = json.dumps([
                                    {
                                        "role": c.role,
                                        "parts": [
                                            {
                                                "text": p.text if hasattr(p, 'text') and p.text else None,
                                                "function_call": {
                                                    "name": p.function_call.name,
                                                    "args": dict(p.function_call.args) if p.function_call.args else {}
                                                } if hasattr(p, 'function_call') and p.function_call else None,
                                                "function_response": {
                                                    "name": p.function_response.name if hasattr(p.function_response, 'name') else None,
                                                    "response": p.function_response.response if hasattr(p.function_response, 'response') else None
                                                } if hasattr(p, 'function_response') and p.function_response else None,
                                                "inline_data": {
                                                    "mime_type": p.inline_data.mime_type,
                                                    "data_len": len(p.inline_data.data) if p.inline_data.data else 0
                                                } if hasattr(p, 'inline_data') and p.inline_data else None
                                            }
                                            for p in c.parts
                                        ]
                                    }
                                    for c in contents
                                ], indent=2, default=str)
                                logger.warning(f"[GeminiSDK] MALFORMED_FUNCTION_CALL detected. Contents sent:\n{contents_json}")
                        
                            # Detect UNEXPECTED_TOOL_CALL - Gemini tried to call a tool that doesn't exist
                            # or conversation history contains tool calls/responses that don't match current tools
                            if 'UNEXPECTED_TOOL_CALL' in finish_reason_str:
                                # Log contents to help debug what caused this
                                contents_json = json.dumps([
                                    {
                                        "role": c.role,
                                        "parts": [
                                            {
                                                "text": (p.text[:100] + "...") if hasattr(p, 'text') and p.text and len(p.text) > 100 else (p.text if hasattr(p, 'text') else None),
                                                "function_call": {
                                                    "name": p.function_call.name,
                                                    "args": dict(p.function_call.args) if p.function_call.args else {}
                                                } if hasattr(p, 'function_call') and p.function_call else None,
                                                "function_response": {
                                                    "name": p.function_response.name if hasattr(p.function_response, 'name') else None,
                                                    "response_type": type(p.function_response.response).__name__ if hasattr(p.function_response, 'response') else None,
                                                    "response_len": len(str(p.function_response.response)) if hasattr(p.function_response, 'response') and p.function_response.response else 0
                                                } if hasattr(p, 'function_response') and p.function_response else None,
                                            }
                                            for p in c.parts
                                        ]
                                    }
                                    for c in contents
                                ], indent=2, default=str)
                                logger.warning(
                                    f"[GeminiSDK] UNEXPECTED_TOOL_CALL detected. This usually means:\n"
                                    f"  1. Gemini tried to call a tool not in the current tool list, OR\n"
                                    f"  2. Conversation history has tool calls/responses that don't match current tools.\n"
                                    f"Contents sent:\n{contents_json}"
                                )
                        
                            # Detect MAX_TOKENS - output token limit reached
                            # This is often caused by infinite thinking loops
                            if 'MAX_TOKENS' in finish_reason_str:
                                hit_max_tokens = True
                                logger.warning(
                                    "[GeminiSDK] MAX_TOKENS detected - output token limit reached. "
                                    "Will retry with thinking disabled."
                                )
                        
                            # Log at WARNING level if there's a message or if it's a problematic finish_reason
                            if finish_msg or 'MALFORMED' in finish_reason_str or 'ERROR' in finish_reason_str or 'UNEXPECTED' in finish_reason_str or 'MAX_TOKENS' in finish_reason_str:
                                msg = f"[GeminiSDK] finish_reason: {candidate.finish_reason}"
                                if finish_msg:
                                    msg += f", finish_message: {finish_msg}"
                                logger.warning(msg)
                            else:
                                # Normal STOP etc at DEBUG level
                                logger.debug(f"[GeminiSDK] finish_reason: {candidate.finish_reason}")
                    
                        if not candidate.content or not candidate.content.parts:
                            continue
                    
                        # Track if this chunk has any non-thought content
                        chunk_has_progress = False
                    
                        for part in candidate.content.parts:
                            if not getattr(part, 'function_call', None) and not getattr(part, 'thought', None):
                                text_sig = signature_b64(part) or text_sig
                            # Handle thought parts
                            if hasattr(part, 'thought') and part.thought:
                                text = part.text if hasattr(part, 'text') else ""
                                if text:
                                    accumulated_thoughts.append(text)
                                
                                    # Check for repetitive loop pattern in thoughts
                                    loop_result = loop_detector.check_for_loop(text)
                                    if loop_result:
                                        repeated_text, count = loop_result
                                        logger.error(
                                            f"[GeminiSDK] Repetitive thinking loop detected: "
                                            f"'{repeated_text}' repeated {count} times"
                                        )
                                        raise httpx.RemoteProtocolError(
                                            f"Gemini repetitive thinking loop: same text repeated {count} times"
                                        )
                                
                                    # Thinking as thinking_delta: the agent server shows
                                    # it as thinking and watches it for loops.
                                    yielded_delta = True
                                    yield {"type": "thinking_delta", "delta": text,
                                           "accumulated": "".join(accumulated_thoughts)}
                        
                            # Handle function calls
                            elif hasattr(part, 'function_call') and part.function_call:
                                func_call = part.function_call
                                tool_call_id = f"call_{uuid.uuid4().hex[:16]}"
                                chunk_has_progress = True  # Tool call = progress
                            
                                tool_call = {
                                    "id": tool_call_id,
                                    "type": "function",
                                    "function": {
                                        "name": func_call.name,
                                        "arguments": json.dumps(dict(func_call.args) if func_call.args else {})
                                    }
                                }
                            
                                # Only the step's first call carries a signature, and it goes
                                # back on that call alone (gemini_signatures).
                                signed_call(tool_call, signature_b64(part))

                                accumulated_tool_calls[tool_call_id] = tool_call
                            
                                logger.debug(f"[GeminiSDK] Function call: {func_call.name}")
                                yielded_delta = True
                                yield {
                                    "type": "tool_call_delta",
                                    "index": len(accumulated_tool_calls) - 1,
                                    "delta": {"function": {"name": func_call.name}},
                                    "accumulated": tool_call
                                }
                        
                            # Handle text parts (non-thought)
                            elif hasattr(part, 'text') and part.text:
                                text_delta = part.text
                                accumulated_content.append(text_delta)
                                chunk_has_progress = True  # Non-thought content = progress
                            
                                logger.debug(f"[GeminiSDK] Text delta: {len(text_delta)} chars")
                            
                                yielded_delta = True
                                yield {"type": "content_delta", "delta": text_delta,
                                       "accumulated": "".join(accumulated_content)}
                    
                        # Track consecutive thinking-only chunks to detect infinite loop
                        if progress_tracker.check_stuck(chunk_has_progress, has_finish_reason):
                            logger.error(
                                "[GeminiSDK] Infinite thinking loop detected: "
                                "too many consecutive thought-only chunks without progress. Breaking stream."
                            )
                            raise httpx.RemoteProtocolError(
                                "Gemini infinite thinking loop: too many chunks without progress"
                            )
                    
                        # Reset loop detector on progress/finish
                        if chunk_has_progress or has_finish_reason:
                            loop_detector.reset()
                
                # Stream finished successfully
                logger.debug(
                    f"[GeminiSDK] Streaming complete: {len(accumulated_content)} content parts, "
                    f"{len(accumulated_tool_calls)} tool calls"
                )
                
                # Check for MALFORMED_FUNCTION_CALL - retry conditions:
                # 1. No tool calls AND no content = definitely need to retry
                # 2. No tool calls BUT have content = Gemini tried to call function but failed,
                #    the content is likely thinking/reasoning output before the failed call
                # Only skip retry if we have actual tool calls (which may still have valid args)
                if got_malformed_function_call and not accumulated_tool_calls:
                    # We have NO tool calls - always retry (even if we have thinking content)
                    # The content is likely reasoning before the failed function call
                    if attempt < self.max_retries:
                        wait_time = 1.0 + attempt  # 1s, 2s, 3s
                        logger.warning(
                            f"[GeminiSDK] MALFORMED_FUNCTION_CALL detected (no tool calls, "
                            f"{len(accumulated_content)} content parts - likely thinking output). "
                            f"Retrying full request in {wait_time}s (attempt {attempt + 1}/{self.max_retries + 1})"
                        )
                        await self._notify_retry("gemini_sdk", self.model, "", True, "MALFORMED_FUNCTION_CALL (no tool calls)", attempt, self.max_retries + 1)
                        await self._cancellable_sleep(wait_time, cancellation_token)
                        # Keep got_malformed_function_call=True for mode=ANY in retry
                        continue
                    else:
                        logger.error(
                            f"[GeminiSDK] MALFORMED_FUNCTION_CALL persisted after all retries (no tool calls, "
                            f"{len(accumulated_content)} content parts). "
                            "This may indicate invalid tool schema or complex function call arguments."
                        )
                elif got_malformed_function_call:
                    # Check if tool calls have empty arguments - this indicates a parsing failure
                    # and we should retry instead of using the malformed output
                    def _parse_args_safe(args_str: str) -> dict:
                        try:
                            return json.loads(args_str)
                        except (json.JSONDecodeError, TypeError):
                            repaired = repair_json(args_str)
                            return repaired if isinstance(repaired, dict) else {}

                    empty_args_calls = [
                        tc["function"]["name"]
                        for tc in accumulated_tool_calls.values() 
                        if _parse_args_safe(tc["function"]["arguments"]) == {}
                    ]
                    
                    if empty_args_calls and attempt < self.max_retries:
                        # All or some tool calls have empty args - likely a parsing issue
                        wait_time = 1.0 + attempt
                        logger.warning(
                            f"[GeminiSDK] MALFORMED_FUNCTION_CALL with {len(empty_args_calls)} tool calls "
                            f"having empty arguments ({empty_args_calls}). "
                            f"Retrying in {wait_time}s (attempt {attempt + 1}/{self.max_retries + 1})"
                        )
                        await self._notify_retry("gemini_sdk", self.model, "", True, f"MALFORMED_FUNCTION_CALL (empty args: {empty_args_calls})", attempt, self.max_retries + 1)
                        await self._cancellable_sleep(wait_time, cancellation_token)
                        continue
                    elif empty_args_calls:
                        # Retries exhausted, log error and use what we have
                        logger.error(
                            f"[GeminiSDK] MALFORMED_FUNCTION_CALL persisted after retries. "
                            f"{len(empty_args_calls)} tool calls have empty arguments: {empty_args_calls}. "
                            f"This may indicate invalid tool schema or complex function call arguments."
                        )
                    else:
                        # We have tool calls with actual arguments despite MALFORMED_FUNCTION_CALL - use them
                        logger.warning(
                            f"[GeminiSDK] MALFORMED_FUNCTION_CALL finish_reason, but we have "
                            f"{len(accumulated_tool_calls)} tool calls and {len(accumulated_content)} content parts. "
                            f"Using the successfully parsed output instead of retrying."
                        )
                
                # Check for MAX_TOKENS - retry with thinking disabled
                if hit_max_tokens and not accumulated_tool_calls:
                    if attempt < self.max_retries:
                        wait_time = 1.0
                        logger.warning(
                            f"[GeminiSDK] MAX_TOKENS detected (no tool calls, "
                            f"{len(accumulated_content)} content parts - likely stuck in thinking). "
                            f"Will retry with thinking disabled (attempt {attempt + 1}/{self.max_retries + 1})"
                        )
                        await self._notify_retry("gemini_sdk", self.model, "", True, "MAX_TOKENS (stuck in thinking)", attempt, self.max_retries + 1)
                        await self._cancellable_sleep(wait_time, cancellation_token)
                        continue
                    else:
                        logger.error(
                            f"[GeminiSDK] MAX_TOKENS persisted after all retries. "
                            f"Final output has {len(accumulated_content)} content parts, no tool calls."
                        )
                
                # Warn if response is completely empty
                if not accumulated_content and not accumulated_tool_calls:
                    logger.warning(
                        "[GeminiSDK] Empty response from Gemini (no content, no tool calls). "
                        "This may indicate an issue with the request format."
                    )
                
                # Build final result in same format as gemini_client.py
                assistant = {
                    "role": "assistant",
                    "content": "".join(accumulated_content) if accumulated_content else ""
                }

                # The thoughts were collected for the live view only and then
                # dropped, so Gemini runs persisted no thinking at all. They
                # belong on the message like every other provider's.
                if accumulated_thoughts:
                    assistant["reasoning_content"] = "".join(accumulated_thoughts)

                if accumulated_tool_calls:
                    assistant["tool_calls"] = list(accumulated_tool_calls.values())
                if text_signature_details(text_sig):
                    assistant["reasoning_details"] = text_signature_details(text_sig)

                final_result = {"assistant": assistant}
                if accumulated_usage:
                    final_result["usage"] = accumulated_usage
                if filtered:
                    # the agent loop moves a filtered answer on to the fallback chain
                    final_result["finish_reason"] = "content_filter"
                    final_result["refusal"] = filtered

                logger.debug("[GeminiSDK] Yielding final result")
                _finish = None
                if accumulated_tool_calls:
                    _finish = "tool_calls"
                elif accumulated_content:
                    _finish = "stop"
                await end.report(usage=accumulated_usage, finish_reason=_finish)
                yield {"type": "final", **final_result}
                return  # Success
                
            except asyncio.CancelledError:
                logger.info("[GeminiSDK] Request cancelled by user")
                raise
            
            except Exception as e:
                last_exception = e
                error_str = str(e)
                
                # Check if this is a rate limit error
                is_rate_limit = is_rate_limit_error(e)
                
                if is_rate_limit:
                    # Parse retry delay from error message, default to 60s for rate limits
                    parsed_delay = parse_retry_delay(error_str)
                    base_wait = parsed_delay if parsed_delay else 60.0
                    # Add small buffer to parsed delay
                    if parsed_delay:
                        base_wait = parsed_delay + 2.0
                    jitter = base_wait * random.uniform(0.0, 0.5)  # noqa: S311 -- jitter, order or load spread, not a secret
                    wait_time = base_wait + jitter
                    
                    # Check if we have retries left
                    if attempt < self.rate_limit_max_retries:
                        logger.warning(
                            f"[GeminiSDK] Rate limit hit (429). Waiting {wait_time:.1f}s before retry "
                            f"(attempt {attempt + 1}/{self.rate_limit_max_retries}): {_reason(error_str)}"
                        )
                        await report_status(f"Rate limited, retry {attempt + 1}/{self.rate_limit_max_retries}: {self.model} (wait {wait_time:.0f}s)")
                        await self._notify_retry("gemini_sdk", self.model, "", True,
                                                 f"Rate limited (429): {_reason(error_str)}", attempt,
                                                 self.rate_limit_max_retries + 1)
                        rate_limit_waits += 1
                        await self._cancellable_sleep(wait_time, cancellation_token)
                        # Keep got_malformed_function_call for mode=ANY if it was set
                        continue
                    
                    # Retries exhausted - raise for fallback
                    await report_status(f"Rate limit exceeded: {self.model}")
                    if quota_exhausted(error_str):
                        raise LLMQuotaExhaustedError(
                            f"Quota exhausted: {error_str}",
                            provider="gemini_sdk", model=self.model, retry_after=wait_time
                        )
                    raise LLMRateLimitError(
                        f"Rate limit exceeded: {error_str}",
                        provider="gemini_sdk", model=self.model, retry_after=wait_time,
                        retried=rate_limit_waits > 0
                    )
                
                # Handle "too many states" error (sporadic server-side issue)
                if "too many states" in error_str.lower() and attempt < self.max_retries:
                    wait_time = 2.0 * (2 ** attempt)  # 2s, 4s, 8s
                    logger.warning(
                        f"[GeminiSDK] Schema 'too many states' error (sporadic). "
                        f"Retrying in {wait_time:.1f}s (attempt {attempt + 1}/{self.max_retries + 1})"
                    )
                    await report_status(f"Schema error, retry {attempt + 1}/{self.max_retries}: {self.model}")
                    await self._notify_retry("gemini_sdk", self.model, "", True, "Schema 'too many states' error", attempt, self.max_retries + 1)
                    await self._cancellable_sleep(wait_time, cancellation_token)
                    continue
                
                # Handle 500 INTERNAL errors (transient Google infrastructure issues)
                if ("500" in error_str and "internal" in error_str.lower()) and attempt < self.max_retries:
                    wait_time = 5.0 * (2 ** attempt)  # 5s, 10s, 20s - longer waits for server issues
                    logger.warning(
                        f"[GeminiSDK] Server error (500 INTERNAL). "
                        f"Retrying in {wait_time:.1f}s (attempt {attempt + 1}/{self.max_retries + 1})"
                    )
                    await report_status(f"Server error, retry {attempt + 1}/{self.max_retries}: {self.model}")
                    await self._notify_retry("gemini_sdk", self.model, "", True, "Server error (500 INTERNAL)", attempt, self.max_retries + 1)
                    await self._cancellable_sleep(wait_time, cancellation_token)
                    continue
                
                # Handle 400 INVALID_ARGUMENT that may be caused by mode=ANY after MALFORMED_FUNCTION_CALL
                # When the conversation ends with a tool-response, mode=ANY can cause 400 errors
                # because Gemini has no "pending" turn to complete with a function call.
                # Solution: Disable mode=ANY for the next retry by resetting got_malformed_function_call.
                is_400_error = "400" in error_str or "INVALID_ARGUMENT" in error_str
                
                # Dump contents for debugging 400 errors (only on first occurrence per request)
                if is_400_error and attempt == 0:
                    logger.error("[GeminiSDK] 400 INVALID_ARGUMENT - Dumping request contents for debugging:")
                    logger.error(f"[GeminiSDK] Model: {self.model}")
                    logger.error(f"[GeminiSDK] System instruction: {len(system_instruction) if system_instruction else 0} chars")
                    logger.error(f"[GeminiSDK] Tools: {sdk_tools is not None}")
                    logger.error(f"[GeminiSDK] force_any_mode: {force_any_mode}")
                    logger.error(f"[GeminiSDK] Contents ({len(contents)} messages):\n{self._dump_contents_for_debug(contents)}")
                
                if is_400_error and got_malformed_function_call and force_any_mode and attempt < self.max_retries:
                    wait_time = 1.0
                    logger.warning(
                        f"[GeminiSDK] 400 INVALID_ARGUMENT after mode=ANY retry. "
                        "This may be caused by conversation ending with tool-response. "
                        f"Retrying WITHOUT mode=ANY in {wait_time}s (attempt {attempt + 1}/{self.max_retries + 1})"
                    )
                    await report_status(f"Mode=ANY failed, retry without: {self.model}")
                    await self._notify_retry("gemini_sdk", self.model, "", True, "400 INVALID_ARGUMENT (mode=ANY)", attempt, self.max_retries + 1)
                    await self._cancellable_sleep(wait_time, cancellation_token)
                    got_malformed_function_call = False  # Disable mode=ANY for next retry
                    continue
                
                if is_refusal(e):
                    # A refusal a retry does not change: at once to the fallback.
                    await report_status(f"Refused: {self.model}")
                    raise_after_retries(e, "gemini_sdk", self.model, f"Gemini SDK streaming failed: {e}")

                logger.error(f"[GeminiSDK] Streaming error: {e}", exc_info=True)
                
                if attempt < self.max_retries:
                    wait_time = 2 ** attempt
                    logger.warning(
                        f"[GeminiSDK] Retrying in {wait_time}s "
                        f"(attempt {attempt + 1}/{self.max_retries + 1})"
                    )
                    await report_status(f"Error, retry {attempt + 1}/{self.max_retries}: {self.model}")
                    await self._notify_retry("gemini_sdk", self.model, "", True, str(e), attempt, self.max_retries + 1)
                    await self._cancellable_sleep(wait_time, cancellation_token)
                    continue
                else:
                    await report_status(f"Failed after retries: {self.model}")
                    raise_after_retries(e, "gemini_sdk", self.model, f"Gemini SDK streaming failed: {e}")
        
        # If we get here, all retries failed
        if last_exception:
            raise Exception(
                f"Gemini SDK streaming failed after {self.max_retries + 1} attempts"
            ) from last_exception
        raise Exception(f"Gemini SDK streaming failed after {self.max_retries + 1} attempts")
