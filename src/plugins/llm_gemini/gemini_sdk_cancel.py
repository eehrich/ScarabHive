"""SDK calls that a cancellation token can interrupt: a stream and a single request."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, AsyncGenerator

if TYPE_CHECKING:
    from .gemini_sdk_client import GeminiSDKClient

# one logger for the SDK client, as before the split
logger = logging.getLogger("plugins.llm_gemini.gemini_sdk_client")


class GeminiSDKCancelMixin:
    """A stream and a request that stop when their cancellation token fires."""

    async def _cancellable_stream(
        self: "GeminiSDKClient",
        stream_coro,
        cancellation_token,
        check_interval: float = 0.5
    ) -> AsyncGenerator[Any, None]:
        """Wrap an async stream to make it cancellable.
        
        The Google SDK's streaming doesn't natively support cancellation.
        This wrapper uses a queue-based approach to check cancellation
        between chunks without corrupting the stream iterator.
        
        Args:
            stream_coro: Coroutine that returns an async iterator
            cancellation_token: Token to check for cancellation
            check_interval: How often to check cancellation while waiting (seconds)
            
        Yields:
            Chunks from the underlying stream
        """
        try:
            stream = await self._cancellable_request(stream_coro, cancellation_token)
        except Exception as e:
            # Log detailed error info for debugging 400 Bad Request errors
            error_type = type(e).__name__
            error_str = str(e)
            logger.error(f"[GeminiSDK] Error awaiting stream_coro: {error_type}: {error_str}")
            
            # Check for common 400 Bad Request causes
            if "400" in error_str or "INVALID_ARGUMENT" in error_str:
                logger.error("[GeminiSDK] 400 INVALID_ARGUMENT - Common causes:")
                logger.error("  - Empty content parts in message")
                logger.error("  - Invalid inline_data (wrong mime_type or corrupted base64)")
                logger.error("  - Invalid tool schema (unsupported JSON schema features)")
                logger.error("  - Mismatched function_call/function_response pairs")
            raise
        
        # Use a queue to decouple reading from yielding
        queue: asyncio.Queue[tuple[bool, Any]] = asyncio.Queue()
        producer_done = asyncio.Event()
        
        async def producer():
            """Read from stream and put chunks in queue."""
            try:
                async for chunk in stream:
                    await queue.put((False, chunk))  # (is_done, value)
            except Exception as e:
                await queue.put((True, e))  # Signal error
                return
            finally:
                await queue.put((True, None))  # Signal completion
                producer_done.set()
        
        # Start producer task
        producer_task = asyncio.create_task(producer())
        
        chunk_num = 0
        loop = asyncio.get_running_loop()
        last_chunk_at = loop.time()
        try:
            while True:
                # Check cancellation before waiting for chunk
                if cancellation_token and cancellation_token.is_cancelled:
                    logger.info("[GeminiSDK] Cancellation detected, breaking stream")
                    raise asyncio.CancelledError("Request cancelled during streaming")
                
                # Wait for next item with timeout to allow cancellation checks
                try:
                    is_done, value = await asyncio.wait_for(queue.get(), timeout=check_interval)
                except asyncio.TimeoutError:
                    if loop.time() - last_chunk_at > self.read_timeout:
                        raise TimeoutError(f"Stream stalled - no data for {self.read_timeout:g}s")
                    continue
                last_chunk_at = loop.time()

                if is_done:
                    if value is not None:
                        # Error from producer
                        raise value
                    # Stream finished normally
                    break
                
                chunk_num += 1
                yield value
                
        finally:
            # Cancel producer if still running
            if not producer_task.done():
                producer_task.cancel()
                try:
                    await producer_task
                except asyncio.CancelledError:
                    pass
            
            logger.debug(f"[GeminiSDK] _cancellable_stream: finished after {chunk_num} chunks")

    async def _cancellable_request(
        self: "GeminiSDKClient",
        coro,
        cancellation_token,
        check_interval: float = 0.5
    ) -> Any:
        """Wrap a single async request to make it cancellable.
        
        For non-streaming requests, we run the request in a task and
        periodically check the cancellation token.
        
        Args:
            coro: Coroutine to execute
            cancellation_token: Token to check for cancellation
            check_interval: How often to check cancellation (seconds)
            
        Returns:
            Result from the coroutine
        """
        if not cancellation_token:
            try:
                return await asyncio.wait_for(coro, self.read_timeout)
            except asyncio.TimeoutError:
                raise TimeoutError(f"No answer within {self.read_timeout:g}s") from None

        # Create task for the request
        task = asyncio.create_task(coro)
        deadline = asyncio.get_running_loop().time() + self.read_timeout

        try:
            while not task.done():
                if asyncio.get_running_loop().time() > deadline:
                    task.cancel()
                    raise TimeoutError(f"No answer within {self.read_timeout:g}s")
                # Check cancellation
                if cancellation_token.is_cancelled:
                    task.cancel()
                    logger.info("[GeminiSDK] Cancellation detected, cancelling request task")
                    raise asyncio.CancelledError("Request cancelled during execution")
                
                # Wait a bit for task to complete
                try:
                    return await asyncio.wait_for(
                        asyncio.shield(task),
                        timeout=check_interval
                    )
                except asyncio.TimeoutError:
                    # Just means we should check cancellation again
                    continue
            
            # Task completed, get result
            return task.result()
        except asyncio.CancelledError:
            task.cancel()
            raise
