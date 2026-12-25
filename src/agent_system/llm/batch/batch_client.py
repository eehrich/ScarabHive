"""`BatchLLMClient`: an LLM client whose requests go through the batch queue."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from ..models import (
    CONVERTER_FIELDS, PRIVATE_MESSAGE_FIELDS, ChatMessage, LLMClient, LLMConnectionError, LLMRateLimitError, _CallFact,
)
from ..status_mixin import LLMStatusMixin
from .base import LOOP_ERRORS

if TYPE_CHECKING:
    from .queue_manager import BatchQueueManager
    from agent_system.config.models import BatchProviderConfig
    from agent_system.tools.status import StatusScope

logger = logging.getLogger(__name__)


class BatchLLMClient(LLMClient, LLMStatusMixin):
    """Wraps the sync client of a model with ``provider: batch`` (built by llm.factory).
    
    To its caller it is a client like any other whose answers take up to hours. It does not
    stream. With ``fallback_to_sync`` the sync client answers what the batch could not.
    """

    #: Whether the last answer came from the batch attempt (False after the
    #: sync fallback answered): what prices the call at the batch discount.
    #: batch_provider only says what this client is, not who answered.
    last_was_batch: Any = _CallFact(True)

    def __init__(
        self,
        underlying_client: LLMClient,
        queue_manager: "BatchQueueManager",
        batch_provider_config: "BatchProviderConfig",
        model_name: str,
        batch_provider: str,
        model_config: Any = None,
    ):
        """
        Args:
            underlying_client: The sync client, for the fallback
            queue_manager: The one of the process (llm/batch/initialization.py)
            batch_provider_config: The provider's entry under ``batch.providers``
            model_name: The provider's name for the model; requests of one model share a batch
            batch_provider: Batch provider name as configured (``batch_provider:``)
            model_config: The resolved model entry (LLMModelConfig) *underlying_client* was
                built from; travels with every request, for the batch client to build its line
                from. Without it the requests go out with the provider's defaults
        """
        self.underlying_client = underlying_client
        self.queue_manager = queue_manager
        self.batch_provider_config = batch_provider_config
        self.model_name = model_name
        self.batch_provider = batch_provider
        self.model_config = model_config
        
        self.reset_status_tracking()

        # What others read off the client of a call
        if hasattr(underlying_client, 'context_window'):
            self.context_window = underlying_client.context_window
        if hasattr(underlying_client, 'model'):
            self.model = underlying_client.model
        # its prompt cache's lifetime: the context_engineer reads it off the client of the call
        if hasattr(underlying_client, 'prompt_cache_ttl_minutes'):
            self.prompt_cache_ttl_minutes = underlying_client.prompt_cache_ttl_minutes

    def set_app_title(self, title: str) -> None:
        """Set it on the sync client too, which makes the fallback's requests."""
        super().set_app_title(title)
        if hasattr(self.underlying_client, "set_app_title"):
            self.underlying_client.set_app_title(title)
    
    async def chat(
        self, 
        messages: List[ChatMessage], 
        cancellation_token: Optional[Any] = None,
        status_scope: Optional["StatusScope"] = None
    ) -> str:
        """The text of the answer to *messages*, which go out with the next batch."""
        self.reset_status_tracking()

        result = await self._submit_reported(messages, None, cancellation_token, status_scope)

        if result is None:
            if self.batch_provider_config.fallback_to_sync:
                await self.report_status(status_scope, f"Fallback to sync: {self.model_name}")
                answer = await self.underlying_client.chat(messages, cancellation_token)
                self._take_sync_latency()
                return answer
            raise RuntimeError("Batch request failed and fallback is disabled")

        native = self._convert_to_native_format(result)
        from ..models import answer_text
        return answer_text(native, provider=f"batch_{self.batch_provider}", model=self.model_name)
    
    def _convert_to_native_format(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """A batch client's answer in the shape the agent loop reads: ``{"assistant": message, "usage",
        "finish_reason"}``. It comes in OpenAI's (``choices``), in this one already or as bare ``content``."""
        if not isinstance(result, dict):
            return {"assistant": {"role": "assistant", "content": str(result)}}
        
        if "assistant" in result:
            return result
            
        choices = result.get("choices")
        if choices and isinstance(choices, list) and len(choices) > 0:
            message = choices[0].get("message", {})
            native = {"assistant": message}
            # the loop's guards read it: a cut answer (length), a content filter
            if choices[0].get("finish_reason"):
                native["finish_reason"] = choices[0]["finish_reason"]
            if "usage" in result:
                native["usage"] = result["usage"]
            return native
        
        if "content" in result:
            native = {"assistant": {"role": "assistant", "content": result["content"]}}
            if "usage" in result:
                native["usage"] = result["usage"]
            return native
            
        return result
    
    async def chat_tools(
        self,
        messages: List[ChatMessage],
        tools: List[Dict[str, Any]],
        cancellation_token: Optional[Any] = None,
        status_scope: Optional["StatusScope"] = None
    ) -> Dict[str, Any]:
        """The answer to *messages*, which go out with the next batch: ``assistant``, and where known
        ``usage`` and ``finish_reason``."""
        self.reset_status_tracking()

        result = await self._submit_reported(messages, tools, cancellation_token, status_scope)

        if result is None:
            if self.batch_provider_config.fallback_to_sync:
                await self.report_status(status_scope, f"Fallback to sync: {self.model_name}")
                answer = await self.underlying_client.chat_tools(
                    messages, tools, cancellation_token
                )
                self._take_sync_latency()
                return answer
            raise RuntimeError("Batch request failed and fallback is disabled")

        return self._convert_to_native_format(result)
    
    def supports_streaming(self) -> bool:
        """Never, also with ``fallback_to_sync``: the agent then calls chat_tools."""
        return False
    
    async def close(self) -> None:
        """Close the client behind it, which answers the sync fallback."""
        await self.underlying_client.close()

    def _take_sync_latency(self) -> None:
        """The sync client's latency for the answer it served, where the
        agent-level readers look for it (this client)."""
        self._last_response_duration_ms = getattr(
            self.underlying_client, "_last_response_duration_ms", None)

    def set_llm_hooks(self, on_pre_request: Any = None, on_post_response: Any = None) -> None:
        """Wire the hooks here and on the sync client: a batch attempt and the fallback after it are
        two requests, each reported by the client that made it."""
        super().set_llm_hooks(on_pre_request, on_post_response)
        if hasattr(self.underlying_client, "set_llm_hooks"):
            self.underlying_client.set_llm_hooks(on_pre_request, on_post_response)

    async def _submit_reported(
        self,
        messages: List[ChatMessage],
        tools: Optional[List[Dict[str, Any]]],
        cancellation_token: Optional[Any],
        status_scope: Optional["StatusScope"],
    ) -> Optional[Dict[str, Any]]:
        """_submit_batch_request, reported to pre/post_llm_response exactly once.

        Every way the batch request ends reaches post_llm_response once: a
        result (with its usage -- the one row the cost readers count), a failure
        that falls back to sync, a cancel or an exception while waiting (re-raised
        unchanged).
        """
        start = time.time()
        await self._notify_pre_request({
            "provider": f"batch_{self.batch_provider}",
            "model": self.model_name,
            "url": "batch_queue",
            "payload": {"message_count": len(messages), "tool_count": len(tools or [])},
            "is_streaming": False,
            "timestamp_ms": start * 1000,
        })
        ended = False

        async def report_end(**info: Any) -> None:
            nonlocal ended
            ended = True
            await self._notify_post_response({
                "provider": f"batch_{self.batch_provider}", "model": self.model_name,
                "url": "batch_queue", "is_streaming": False,
                "duration_ms": (time.time() - start) * 1000,
                "timestamp_ms": time.time() * 1000, **info,
            })

        try:
            result = await self._submit_batch_request(
                messages=messages,
                tools=tools,
                cancellation_token=cancellation_token,
                status_scope=status_scope,
            )
            self.last_was_batch = result is not None
            if result is None:
                await report_end(error="Batch request failed")
            else:
                usage = result.get("usage") if isinstance(result, dict) else None
                await report_end(usage=usage)
            return result
        except BaseException as error:
            if not ended:
                if isinstance(error, asyncio.CancelledError):
                    text = str(error) or "cancelled"
                else:
                    text = str(error) or type(error).__name__
                await report_end(error=text)
            raise

    async def _submit_batch_request(
        self,
        messages: List[ChatMessage],
        tools: Optional[List[Dict[str, Any]]],
        cancellation_token: Optional[Any] = None,
        status_scope: Optional["StatusScope"] = None
    ) -> Optional[Dict[str, Any]]:
        """Queue a request and wait for its result. None when it failed in a way the sync route may
        still answer; what the agent loop has to act on is raised."""
        if cancellation_token and cancellation_token.is_cancelled:
            logger.info("Batch request cancelled before submission")
            raise asyncio.CancelledError("Cancelled before batch submission")
        
        await self.report_status(status_scope, f"Queuing batch: {self.model_name}")
        
        # mode='json': datetimes as ISO strings. What is ours and no converter reads stays home.
        messages_data = [
            msg.model_dump(mode="json", exclude=set(PRIVATE_MESSAGE_FIELDS - CONVERTER_FIELDS)) for msg in messages
        ]
        
        # From the entry, which has the agent's own settings applied: each client keeps them under
        # attributes of its own.
        entry = self.model_config
        
        try:
            return await self.queue_manager.submit_request(
                model=self.model_name,
                provider=self.batch_provider,
                messages=messages_data,
                tools=tools,
                max_tokens=getattr(entry, "max_tokens", None),
                thinking_budget=getattr(entry, "thinking_budget", None),
                thinking_level=getattr(entry, "thinking_level", None),
                safety_settings=getattr(entry, "safety_settings", None),
                model_config=entry,
                cancellation_token=cancellation_token,
                status_scope=status_scope,
            )
        except asyncio.CancelledError:
            logger.info("Batch request cancelled")
            raise
        except Exception as e:
            # What the agent loop changes the model on goes to it. With a sync fallback only what the
            # sync path of the same provider cannot help against: a used-up limit, a dead endpoint. A
            # 5xx or a broken upload can be the batch path's alone.
            for_the_loop = isinstance(e, (LLMRateLimitError, LLMConnectionError)
                                      if self.batch_provider_config.fallback_to_sync else LOOP_ERRORS)
            logger.error("Batch request failed: %s", e)
            await self.report_status(
                status_scope, f"{'LLM error' if for_the_loop else 'Batch failed'}: {self.model_name}")
            if for_the_loop:
                raise
            return None
    
    def __repr__(self) -> str:
        return f"BatchLLMClient(model={self.model_name}, batch_provider={self.batch_provider})"
