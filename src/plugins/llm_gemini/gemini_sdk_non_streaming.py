"""The SDK client's non-streaming path: ``chat_tools`` and its retry loop."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import uuid
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from agent_system.llm.models import (
    ChatMessage,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
)
from agent_system.llm.retry_utils import is_rate_limit_error, parse_retry_delay
from agent_system.llm.structured_output import ResponseFormat
from plugins.llm_common.quota import quota_exhausted

from .gemini_request_end import RequestEnd, is_refusal, raise_after_retries
from .gemini_sdk_common import _reason
from .gemini_signatures import signature_b64, signed_call, text_signature_details
from .gemini_stream import (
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


class GeminiSDKNonStreamingMixin:
    """The non-streaming path and its retry loop."""

    async def chat_tools(
        self: "GeminiSDKClient",
        messages: List[ChatMessage],
        tools: List[Dict],
        cancellation_token=None,
        status_scope=None,
        *,
        response_format: Optional[ResponseFormat] = None,
    ) -> Dict[str, Any]:
        """Non-streaming chat with tools.
        
        Returns complete result in format compatible with gemini_client.py:
        {"assistant": {...}, "usage": {...}}
        """
        self._require_response_format(response_format)
        end = RequestEnd(self, "gemini_sdk", is_streaming=False)
        try:
            return await self._request(messages, tools, cancellation_token, status_scope,
                                       response_format, end)
        except BaseException as error:
            await end.fail(error)
            raise

    async def _request(self: "GeminiSDKClient", messages, tools, cancellation_token, status_scope,
                       response_format, end: RequestEnd) -> Dict[str, Any]:
# Status reporting helper
        async def report_status(message: str) -> None:
            if status_scope is None:
                return
            try:
                await status_scope.progress(message)
            except Exception as e:
                logger.debug(f"Failed to report LLM status: {e}")
        
        # Filter unavailable tool calls and convert messages
        # This prevents UNEXPECTED_TOOL_CALL when switching agents
        available_tool_names = extract_available_tool_names(tools)
        filtered_messages = filter_unavailable_tool_calls(messages, available_tool_names)
        
        system_instruction, contents = self._convert_messages_to_sdk(filtered_messages)
        sdk_tools = self._convert_tools_to_sdk(tools)
        
        await end.start("", {
            "contents_count": len(contents),
            "has_tools": sdk_tools is not None,
            "has_system": system_instruction is not None,
        })

        # As the REST client: an answer cut off as MALFORMED_FUNCTION_CALL is asked again with mode=ANY
        got_malformed_function_call = False
        last_exception = None
        _effective_max = max(self.max_retries, self.rate_limit_max_retries)
        rate_limit_waits = 0  # the 429 waits this call slept itself: LLMRateLimitError.retried
        for attempt in range(_effective_max + 1):
            if cancellation_token and cancellation_token.is_cancelled:
                raise asyncio.CancelledError("Request cancelled before attempt")
            
            # DEFENSIVE RETRY: On retry, reduce thinking to avoid token exhaustion
            retry_thinking_budget, retry_thinking_level = adjust_thinking_for_retry(
                attempt,
                self.extra_params.get("thinking_budget"),
                self.extra_params.get("thinking_level"),
            )
            if attempt > 0 and (retry_thinking_budget != self.extra_params.get("thinking_budget") or 
                               retry_thinking_level != self.extra_params.get("thinking_level")):
                logger.info(
                    f"[GeminiSDK] Non-streaming retry #{attempt}: reducing thinking "
                    f"(budget: {self.extra_params.get('thinking_budget')} -> {retry_thinking_budget}, "
                    f"level: {self.extra_params.get('thinking_level')} -> {retry_thinking_level})"
                )
            
            generation_config = self._build_generation_config(
                system_instruction, sdk_tools, force_any_mode=attempt > 0 and got_malformed_function_call,
                retry_thinking_budget=retry_thinking_budget,
                retry_thinking_level=retry_thinking_level,
                response_format=response_format,
            )
            
            try:
                logger.debug(f"[GeminiSDK] Starting non-streaming request to {self.model}")
                
                # Use cancellable request wrapper for responsive cancellation
                response = await self._cancellable_request(
                    self._client.aio.models.generate_content(
                        model=self.model,
                        contents=contents,
                        config=generation_config,
                    ),
                    cancellation_token
                )
                
                usage = self._extract_usage(getattr(response, 'usage_metadata', None))
                first = response.candidates[0] if response.candidates else None
                if "MALFORMED" in str(getattr(first, "finish_reason", None) or ""):
                    got_malformed_function_call = True
                    if attempt < self.max_retries:
                        wait_time = 1.0 + attempt  # 1s, 2s, 3s
                        logger.warning(f"[GeminiSDK] Non-streaming MALFORMED_FUNCTION_CALL. Retrying with mode=ANY "
                                       f"in {wait_time}s (attempt {attempt + 1}/{self.max_retries + 1})")
                        await self._notify_retry("gemini_sdk", self.model, "", False, "MALFORMED_FUNCTION_CALL",
                                                 attempt, self.max_retries + 1)
                        await self._cancellable_sleep(wait_time, cancellation_token)
                        continue
                    logger.error("[GeminiSDK] MALFORMED_FUNCTION_CALL persisted after all retries. "
                                 "This may indicate invalid tool schema or complex function call arguments.")
                # An answer without content (a blocked prompt, an empty
                # candidate) is reported too, or the debugger shows a request
                # without one.
                if not response.candidates or not response.candidates[0].content \
                        or not response.candidates[0].content.parts:
                    await end.report(usage=usage, finish_reason=None)
                    blocked = content_filter_reason(response)
                    return {"assistant": {"role": "assistant", "content": ""}, "usage": usage,
                            **({"finish_reason": "content_filter", "refusal": blocked} if blocked else {})}

                candidate = response.candidates[0]

                # Build assistant message
                assistant = {"role": "assistant", "content": ""}
                tool_calls = []
                text_parts = []
                thought_parts = []
                text_sig = None

                for part in candidate.content.parts:
                    if not getattr(part, 'function_call', None) and not getattr(part, 'thought', None):
                        text_sig = signature_b64(part) or text_sig
                    # Handle text
                    if hasattr(part, 'text') and part.text:
                        # Thinking belongs in reasoning_content, answer text in
                        # content. Skipping thought parts outright threw the
                        # model's thinking away entirely: it reached no session,
                        # no debugger row and no later turn.
                        if hasattr(part, 'thought') and part.thought:
                            thought_parts.append(part.text)
                        else:
                            text_parts.append(part.text)
                    
                    # Handle function calls
                    if hasattr(part, 'function_call') and part.function_call:
                        func_call = part.function_call
                        tool_call_id = f"call_{uuid.uuid4().hex[:16]}"
                        
                        tool_call = {
                            "id": tool_call_id,
                            "type": "function",
                            "function": {
                                "name": func_call.name,
                                "arguments": json.dumps(dict(func_call.args) if func_call.args else {})
                            }
                        }
                        
                        # Only the step's first call carries one (gemini_signatures).
                        signed_call(tool_call, signature_b64(part))
                        tool_calls.append(tool_call)
                
                assistant["content"] = "".join(text_parts)
                if thought_parts:
                    assistant["reasoning_content"] = "".join(thought_parts)
                if tool_calls:
                    assistant["tool_calls"] = tool_calls
                if text_signature_details(text_sig):
                    assistant["reasoning_details"] = text_signature_details(text_sig)

                await end.report(usage=usage, finish_reason="tool_calls" if tool_calls else "stop")

                blocked = content_filter_reason(response)
                return {"assistant": assistant, "usage": usage,
                        **({"finish_reason": "content_filter", "refusal": blocked} if blocked else {})}
                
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
                        await report_status(f"Rate limit, waiting {wait_time:.0f}s, retry {attempt + 1}/{self.rate_limit_max_retries}: {self.model}")
                        logger.warning(
                            f"[GeminiSDK] Rate limit hit (429). Waiting {wait_time:.1f}s before retry "
                            f"(attempt {attempt + 1}/{self.rate_limit_max_retries}): {_reason(error_str)}"
                        )
                        await self._notify_retry("gemini_sdk", self.model, "", False,
                                                 f"Rate limited (429): {_reason(error_str)}", attempt,
                                                 self.rate_limit_max_retries + 1)
                        rate_limit_waits += 1
                        await self._cancellable_sleep(wait_time, cancellation_token)
                        continue
                    
                    # Retries exhausted - raise for fallback
                    await report_status(f"Rate limit exceeded after {self.rate_limit_max_retries + 1} attempts: {self.model}")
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
                
                # Handle 500 INTERNAL errors (transient Google infrastructure issues)
                if ("500" in error_str and "internal" in error_str.lower()) and attempt < self.max_retries:
                    wait_time = 5.0 * (2 ** attempt)  # 5s, 10s, 20s - longer waits for server issues
                    logger.warning(
                        f"[GeminiSDK] Server error (500 INTERNAL). "
                        f"Retrying in {wait_time:.1f}s (attempt {attempt + 1}/{self.max_retries + 1})"
                    )
                    await report_status(f"Server error, retry {attempt + 1}/{self.max_retries}: {self.model}")
                    await self._notify_retry("gemini_sdk", self.model, "", False, "Server error (500 INTERNAL)", attempt, self.max_retries + 1)
                    await self._cancellable_sleep(wait_time, cancellation_token)
                    continue
                
                # As the REST client: mode=ANY can be refused with a 400 (the conversation
                # ends with a tool response) - that is retried without it, not a refusal.
                healed = (got_malformed_function_call and attempt > 0
                          and (getattr(e, "code", None) == 400 or "INVALID_ARGUMENT" in error_str))
                if healed:
                    logger.warning("[GeminiSDK] Non-streaming 400 after mode=ANY retry. "
                                   "Removing forced function calling for next attempt.")
                    got_malformed_function_call = False

                if not healed and is_refusal(e):
                    # A refusal a retry does not change: at once to the fallback.
                    await report_status(f"Refused: {self.model}")
                    raise_after_retries(e, "gemini_sdk", self.model, f"Gemini SDK request failed: {e}")

                logger.error(f"[GeminiSDK] Request error: {e}", exc_info=True)
                
                if attempt < self.max_retries:
                    wait_time = 2 ** attempt
                    await report_status(f"Error, retry {attempt + 1}/{self.max_retries} in {wait_time}s: {self.model}")
                    logger.warning(
                        f"[GeminiSDK] Retrying in {wait_time}s "
                        f"(attempt {attempt + 1}/{self.max_retries + 1})"
                    )
                    await self._notify_retry("gemini_sdk", self.model, "", False, str(e), attempt, self.max_retries + 1)
                    await self._cancellable_sleep(wait_time, cancellation_token)
                    continue
                else:
                    await report_status(f"Request failed after {self.max_retries + 1} attempts: {self.model}")
                    raise_after_retries(e, "gemini_sdk", self.model, f"Gemini SDK request failed: {e}")
        
        # If we get here, all retries failed
        await report_status(f"Failed after {self.max_retries + 1} attempts: {self.model}")
        if last_exception:
            raise Exception(
                f"Gemini SDK request failed after {self.max_retries + 1} attempts"
            ) from last_exception
        raise Exception(f"Gemini SDK request failed after {self.max_retries + 1} attempts")
