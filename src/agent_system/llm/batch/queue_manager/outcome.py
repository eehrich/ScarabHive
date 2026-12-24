"""How a batch job ends: its results, its completion, its cancellation.

Every path that ends a job goes through `_complete_job`, which records the
metrics, moves the job to the completed ones and resolves every future still
waiting on it; `_process_results` hands each caller its own result first, and
`cancel_request` ends one caller's wait -- and the job with the last of them.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from ..base import LOOP_ERRORS
from ..models import BatchJob, BatchStatus, _utc_now
from .core import _BatchQueueCore

logger = logging.getLogger(__name__)


def _error_message(error: Any) -> str:
    """The message of a result's error: backends give a string or a ``{"message": ...}`` dict."""
    if isinstance(error, dict):
        return str(error.get("message") or error)
    return str(error)


class _JobOutcome(_BatchQueueCore):
    """Mixin of `BatchQueueManager`: results, completion and cancellation of jobs."""

    def _take_waiting(self, request_id: str) -> Optional[asyncio.Future]:
        """End a request's wait: its caller's future, for whoever ends it to resolve; None if nobody waits any more."""
        self._request_status_scopes.pop(request_id, None)
        future = self._request_futures.pop(request_id, None)
        return future if future is not None and not future.done() else None

    async def _process_results(
        self,
        job: BatchJob,
        results: List[Dict[str, Any]],
    ) -> None:
        """Hand every caller the result of its own request."""
        for result in results:
            custom_id = result.get("custom_id")
            request = job.get_request_by_custom_id(custom_id)
            if request is None:
                logger.warning(f"No request found for custom_id: {custom_id}")
                continue
            
            waiting = self._take_waiting(request.request_id)
            self._request_to_job.pop(request.request_id, None)
            request.settled = True
            if result.get("error"):
                job.failed_count += 1
                self._metrics.failed_requests += 1
                if waiting:
                    waiting.set_exception(RuntimeError(_error_message(result["error"])))
            else:
                job.completed_count += 1
                self._metrics.completed_requests += 1
                if waiting:
                    waiting.set_result(result.get("response", {}))
    
    async def _complete_job(self, job: BatchJob, cause: Optional[Exception] = None) -> None:
        """End a job, whose status says how: count it, move it to the completed ones and let its callers go.
        
        A second end of the same job does nothing: its callers may give it up while a poll reports to them
        how it ended. *cause* is what made it fail: one of LOOP_ERRORS reaches the callers as it is,
        because the agent loop changes the model on it.
        """
        if job.completed_at is not None:
            return
        job.completed_at = _utc_now()
        self._active_jobs.pop(job.job_id, None)
        self._completed_jobs[job.job_id] = job
        while len(self._completed_jobs) > self._max_completed_jobs:
            del self._completed_jobs[next(iter(self._completed_jobs))]  # the oldest
        self._count(job)
        
        for request in job.requests:
            self._request_to_job.pop(request.request_id, None)
            waiting = self._take_waiting(request.request_id)
            if waiting is None:
                continue
            if job.status == BatchStatus.COMPLETED:
                waiting.set_exception(RuntimeError(
                    f"Batch job {job.job_id} completed without a result for request {request.request_id}"))
            elif isinstance(cause, LOOP_ERRORS):
                waiting.set_exception(cause)
            else:
                waiting.set_exception(RuntimeError(f"Batch job {job.status.value}: {job.error_message}"))
        logger.debug(
            f"Batch job {job.job_id} completed with status {job.status.value}, "
            f"completed={job.completed_count}, failed={job.failed_count}"
        )
        
        # The job is kept for the monitor, without the messages and tools: they can be large. The
        # estimate is counted from them, so it is taken first
        job.metadata["estimated_input_tokens"] = job.estimated_input_tokens
        for request in job.requests:
            request.messages = []
            request.tools = None
    
    def _count(self, job: BatchJob) -> None:
        """Add an ended job to the metrics, with the requests it leaves without a result (`_process_results`
        counts the others). One taken over from an ended process is in no total here."""
        if not job.requests:
            return
        if job.submitted_at:
            self._metrics.add_processing_time((job.completed_at - job.submitted_at).total_seconds())
        if job.cancel_requested:
            self._metrics.cancelled_jobs += 1
        elif job.status == BatchStatus.COMPLETED:
            self._metrics.completed_jobs += 1
        else:
            self._metrics.failed_jobs += 1
        self._metrics.failed_requests += sum(not request.settled for request in job.requests)
    
    async def cancel_request(self, request_id: str) -> bool:
        """End the wait of a caller who gave its request up, and cancel its batch job once no one else waits on it.
        False if the request had ended already.
        
        A request not submitted yet is taken out of its queue. One whose submit is in flight has no
        job to cancel yet: the submit cancels it as soon as it has one (`_submit`).
        """
        waiting = self._take_waiting(request_id)
        if waiting:
            waiting.cancel()
        
        for queue in self._queues.values():
            for request in queue:
                if request.request_id == request_id:
                    queue.remove(request)
                    logger.info(f"Request {request_id} removed from queue before submission")
                    return True
        
        job = self._active_jobs.get(self._request_to_job.pop(request_id, ""))
        if job is None:
            logger.debug(f"Request {request_id} is in no queue and in no active job")
            return False
        for request in job.requests:
            if request.request_id == request_id:
                request.settled = True
        if not all(request.settled for request in job.requests):
            logger.info(
                f"Request {request_id} cancelled; batch job {job.job_id} kept for its other requests"
            )
            return True
        
        logger.info(f"Cancelling batch job {job.job_id} ({job.provider}: {job.provider_job_id}): nobody waits for it")
        job.cancel_requested = True
        if job.provider_job_id:
            await self._see_through(self._end_cancelled(job))
        return True
    
    async def _end_cancelled(self, job: BatchJob) -> None:
        """End a job whose callers all gave up; one that runs at its provider is cancelled there."""
        if job.provider_job_id and not job.is_terminal:
            job.status = BatchStatus.CANCELLING
            await self._cancel_at_provider(job)
        job.status = BatchStatus.CANCELLED
        job.error_message = "Cancelled by its callers"
        await self._complete_job(job)
