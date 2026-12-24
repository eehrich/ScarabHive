"""Queuing a request, the collection window, submitting a batch -- and recovering a stalled queue.

The path of a request into a batch job: `submit_request` queues it per
``provider:model`` and waits for its future, `_collection_window_task` submits
a queue when its window has passed, `_submit_batch` makes one job of the queue,
`_send_to_provider` hands it over -- a retry comes in there as well -- and
`_check_stale_queues`, run by the polling loop, submits a queue whose collection
task is gone.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from agent_system.utils.id import short_id
from ..job_tracker import get_job_tracker
from ..models import BatchJob, BatchRequest, BatchStatus, _utc_now
from .core import _BatchQueueCore

logger = logging.getLogger(__name__)


class _QueueSubmission(_BatchQueueCore):
    """Mixin of `BatchQueueManager`: from a caller's request to a submitted batch job."""

    async def submit_request(
        self,
        model: str,
        provider: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        max_tokens: Optional[int] = None,
        thinking_budget: Optional[int] = None,
        thinking_level: Optional[str] = None,
        safety_settings: Optional[dict[str, str]] = None,
        model_config: Any = None,
        timeout: Optional[float] = None,
        cancellation_token: Optional[Any] = None,
        status_scope: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Send a request with the next batch of its model and wait for its answer.
        
        The batch goes out when the provider's collection window has passed or
        max_requests_per_batch is reached.
        
        Args (`BatchRequest` has the others):
            provider: Batch provider name as configured (``batch_provider:``)
            timeout: Seconds to wait at most (default: longer than the job with all its retries may take)
            status_scope: Gets the progress of the job
            
        Raises:
            asyncio.TimeoutError: No answer within *timeout*
            RuntimeError: The batch or this request in it failed
            asyncio.CancelledError: The request was cancelled
            LOOP_ERRORS (llm/batch/base.py): The batch could not be submitted
        """
        if not self._running:
            # its queue would never be submitted, and the caller wait for hours
            raise RuntimeError("The batch queue manager is not running")
        if not self.has_batch_client(provider):
            raise ValueError(
                f"No batch client registered for provider: {provider}. "
                f"Available providers: {self.batch_providers()}"
            )
        self._ensure_polling_started()
        self._ensure_upkeep_started()
        
        request = BatchRequest(
            model=model,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            thinking_budget=thinking_budget,
            thinking_level=thinking_level,
            safety_settings=safety_settings,
            model_config=model_config,
        )
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._request_futures[request.request_id] = future
        if status_scope:
            self._request_status_scopes[request.request_id] = status_scope
        self._enqueue(request, provider)
        
        if not timeout:
            settings = self.settings_for(provider)
            # An hour more per attempt, for collecting, the upload and the polls, and a day for a machine
            # that sleeps meanwhile: the job's own limit comes first, retries it and says why it failed
            timeout = ((settings.max_wait_hours + 1) * (settings.max_retries + 1) + 24) * 3600
        return await self._wait_for_answer(request.request_id, future, timeout, cancellation_token)
    
    def _enqueue(self, request: BatchRequest, provider: str) -> None:
        """Queue a request and see to it that its queue is submitted: now when it is full, else after its window."""
        queue_key = f"{provider}:{request.model}"
        queue = self._queues[queue_key]
        queue.append(request)
        logger.debug("Queued request %s for %s, queue size: %d", request.request_id, queue_key, len(queue))
        
        if len(queue) >= self.settings_for(provider).max_requests_per_batch:
            logger.debug("Queue %s is full, submitting it now", queue_key)
            task = asyncio.create_task(
                self._submit_batch(queue_key, provider, request.model),
                name=f"batch_immediate_{queue_key}"
            )
            self._immediate_submit_tasks.add(task)
            task.add_done_callback(self._immediate_submit_done)
        
        if not self._runs(self._submission_tasks.get(queue_key)):
            self._submission_tasks[queue_key] = asyncio.create_task(
                self._collection_window_task(queue_key, provider, request.model),
                name=f"batch_collection_{queue_key}"
            )
    
    async def _wait_for_answer(
        self,
        request_id: str,
        future: asyncio.Future,
        timeout: float,
        cancellation_token: Optional[Any],
    ) -> Dict[str, Any]:
        """The answer of a queued request. A caller who stops waiting -- out of time, stopped by its
        token or cancelled itself -- cancels the request."""
        stopped = asyncio.ensure_future(cancellation_token.wait_for_cancellation()) if cancellation_token else None
        try:
            await asyncio.wait({future, stopped} if stopped else {future},
                               timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            if future.done():
                return future.result()
            if stopped and stopped.done():
                raise asyncio.CancelledError("Cancelled by user")
            raise asyncio.TimeoutError(f"Batch request timed out after {timeout}s")
        except (asyncio.CancelledError, asyncio.TimeoutError) as e:
            logger.warning("Nobody waits for batch request %s any more: %s", request_id, str(e) or "cancelled")
            await self.cancel_request(request_id)
            raise
        finally:
            if stopped:
                stopped.cancel()
    
    def _immediate_submit_done(self, task: asyncio.Task) -> None:
        """Drop the reference to a finished immediate submission and log its failure."""
        self._immediate_submit_tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            logger.error(f"Immediate batch submission {task.get_name()} failed", exc_info=task.exception())
    
    async def _collection_window_task(
        self,
        queue_key: str,
        provider: str,
        model: str,
    ) -> None:
        """Submit a queue each time its collection window has passed, until nothing came in meanwhile."""
        try:
            while self._running:
                await asyncio.sleep(self.settings_for(provider).collection_window_seconds)
                await self._submit_batch(queue_key, provider, model)
                if not self._queues[queue_key]:
                    return
        except Exception as e:
            # Not re-raised: _check_stale_queues submits what is left in the queue
            logger.error(
                f"Collection window task for {queue_key} failed: {e}. "
                f"Queue has {len(self._queues[queue_key])} pending requests that may need recovery.",
                exc_info=True
            )
    
    async def _submit_batch(
        self,
        queue_key: str,
        provider: str,
        model: str,
    ) -> Optional[BatchJob]:
        """Submit everything in a queue as one batch job. Returns the job, also when its submit failed
        (its callers have the error then); None if the queue was empty."""
        requests = self._queues[queue_key]
        if not requests:
            return None
        self._queues[queue_key] = []
        
        job = BatchJob(job_id=short_id(), provider=provider, model=model, requests=requests)
        self._active_jobs[job.job_id] = job
        for request in requests:
            self._request_to_job[request.request_id] = job.job_id
        self._metrics.total_jobs += 1
        self._metrics.total_requests += len(requests)
        
        await self._send_to_provider(job, f"Batch submitting: {model}")
        return job
    
    async def _send_to_provider(self, job: BatchJob, announcement: str) -> None:
        """Submit a job, for the first time or again, and tell its callers *announcement*.

        From here until the provider named the job it has no id to cancel: a cancel in between only
        marks it, and the submit ends it (`_submit`).
        """
        job.provider_job_id = None
        job.status = BatchStatus.SUBMITTED
        job.submitted_at = _utc_now()
        job.cancel_confirmed, job.overdue_seconds = False, None
        job.not_found = job.results_failures = job.completed_count = job.failed_count = 0
        await self._see_through(self._submit(job, announcement))
    
    async def _submit(self, job: BatchJob, announcement: str) -> None:
        """The submit itself. A failed one ends the job; one whose callers gave up meanwhile is cancelled again."""
        await self._report_job_status(job, announcement)
        try:
            if not job.cancel_requested:
                await self._hand_over(job)
        except Exception as e:
            logger.error(f"Failed to submit batch job {job.job_id}: {e}")
            if not job.cancel_requested:
                job.status = BatchStatus.FAILED
                job.error_message = str(e)
                await self._complete_job(job, cause=e)
                return
        
        if job.cancel_requested:
            await self._end_cancelled(job)
        else:
            await self._report_job_status(job, f"Batch submitted: {job.model}")
    
    async def _hand_over(self, job: BatchJob) -> None:
        """Create the job at its provider. It has its id once it is tracked: from its creation on it costs
        money, and only the tracker outlives this process."""
        client = self._client_for(job.provider)
        if client is None:
            raise RuntimeError(f"No batch client for provider: {job.provider}")
        # Asked for before the wait: a shutdown that waits no longer for this submit clears it
        tracker = get_job_tracker()
        provider_job_id = await client.submit_batch(job, self.storage_path)
        if tracker:
            await tracker.add_job(job.provider, provider_job_id)
        job.provider_job_id = provider_job_id
        logger.debug(f"Batch job {job.job_id} submitted to {job.provider} as {provider_job_id}")
    
    def _check_stale_queues(self) -> None:
        """Submit every queue whose requests wait although no task is left to collect them."""
        now = _utc_now()
        for queue_key, requests in self._queues.items():
            if not requests or self._runs(self._submission_tasks.get(queue_key)):
                continue
            provider, model = queue_key.split(":", 1)
            waited = (now - requests[0].created_at).total_seconds()  # append-only: the first is the oldest
            if waited < 2 * self.settings_for(provider).collection_window_seconds:
                continue
            logger.warning("Queue %s has %d requests, the oldest %.0fs old, and no task that submits them; submitting now",
                           queue_key, len(requests), waited)
            self._submission_tasks[queue_key] = asyncio.create_task(
                self._submit_batch(queue_key, provider, model),
                name=f"batch_stale_recovery_{queue_key}"
            )
