"""The polling loop: each submitted job's status at its provider, and what follows from it.

`_poll_active_jobs` runs as one task (`_ensure_polling_started` starts it with
the first request) and asks the provider about each job at that provider's
interval; `_poll_job` acts on the answer: results to hand out, a failure, or --
after an expiry, a cancellation by the provider or the local wait limit --
`_retry_or_give_up`. A call that failed is no answer: nothing follows from it
but the next poll.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

from ...models import LLMServerError
from ..base import LOOP_ERRORS, UNREACHED, BatchNotFoundError
from ..models import TERMINAL_STATUSES, BatchJob, BatchStatus, _utc_now
from .core import _BatchQueueCore

logger = logging.getLogger(__name__)

#: How often the results of a finished job are fetched, a poll interval apart, before the job counts as
#: failed. Only while the provider answers the status call before it, so no outage uses them up: the
#: provider keeps the results for days, and they are paid.
RESULTS_ATTEMPTS = 10

#: How long a job may take to end once a poll found it over max_wait_hours: a cancelled batch takes up to
#: ten minutes (OpenAI) to put together the answers it got to. Without an end by then it is given up.
#: Below the hour per attempt that `submit_request` adds to its own timeout.
OVERDUE_GRACE_SECONDS = 1800.0

#: What the time between two polls adds to that at most: more than that is a machine that slept.
LONGEST_POLL_GAP_SECONDS = 180.0

#: The 404s in a row that make a job unknown to its provider: a gateway may send a single one.
NOT_FOUND_ANSWERS = 2


class _JobPolling(_BatchQueueCore):
    """Mixin of `BatchQueueManager`: polling the submitted jobs and retrying them."""

    def _ensure_polling_started(self) -> None:
        """Start the polling loop unless it runs: before the first request there is nothing to poll."""
        if not self._runs(self._polling_task):
            self._polling_task = asyncio.create_task(self._poll_active_jobs(), name="batch_polling")
    
    async def _poll_active_jobs(self) -> None:
        """The loop: it wakes at the shortest poll interval of all providers and polls the jobs that are due."""
        while self._running:
            tick = min(self.settings_for(p).poll_interval_seconds for p in self.batch_providers())
            await asyncio.sleep(tick)
            self._check_stale_queues()
            for job in self._due_jobs(tick):
                try:
                    await self._poll_job(job)
                except Exception as e:
                    logger.error(f"Error polling batch job {job.job_id}: {e}", exc_info=True)
    
    def _due_jobs(self, tick: float) -> List[BatchJob]:
        """The submitted jobs whose provider's poll interval has passed, to the nearest *tick*: a wake-up
        a moment early must not put a job off by a whole one."""
        now = time.monotonic()
        due = [job for job in self._active_jobs.values() if job.provider_job_id and job.next_poll_at <= now + tick / 2]
        for job in due:
            job.next_poll_at = now + self.settings_for(job.provider).poll_interval_seconds
        return due

    async def _poll_job(self, job: BatchJob) -> None:
        """Ask the provider about a job and act on its answer. Without one the job stays as it is."""
        status, error = await self._ask_status(job)
        over = status in TERMINAL_STATUSES
        overdue = self._overdue_seconds(job)
        given_up = not over and overdue is not None and overdue > OVERDUE_GRACE_SECONDS
        if over:
            await self._untrack(job)
        elif given_up or (status and overdue is not None):
            # It would go on running, and billing, beside the job that a retry submits. The next polls
            # bring its end, and with it the answers it got to.
            await self._cancel_at_provider(job)
            if job.cancel_confirmed:
                status = BatchStatus.CANCELLING
        if job.cancel_requested or not (status or given_up):
            return  # given up by its callers meanwhile: its end is that cancel, not this state
        
        if given_up or (over and job.cancel_confirmed and status != BatchStatus.FAILED):
            # "completed" as well: a provider may call it that with the first answer in it (Anthropic)
            limit = self.settings_for(job.provider).max_wait_hours
            status, error = BatchStatus.EXPIRED, f"Exceeded max wait time of {limit:g} hours"
        
        if status != job.status:
            logger.debug("Batch job %s: %s -> %s", job.job_id, job.status.value, status.value)
            job.status = status
            await self._report_job_status(job, f"Batch {status.value}: {job.model}")
        
        if status == BatchStatus.COMPLETED:
            await self._deliver_results(job)
        elif status == BatchStatus.FAILED:
            job.error_message = error or "Unknown error"
            await self._complete_job(job)
        elif status in TERMINAL_STATUSES:
            if given_up or await self._deliver_finished_part(job):
                await self._retry_or_give_up(job, error or f"Batch {status.value} by the provider")
    
    async def _ask_status(self, job: BatchJob) -> Tuple[Optional[BatchStatus], Optional[str]]:
        """What the provider says about a job, and why it ended if it says so. No status when there was no
        answer: the call failed, named a state nobody knows, or got its first 404."""
        try:
            info = await self._client_for(job.provider).get_batch_status(job.provider_job_id)
            status = BatchStatus(info["status"])
        except BatchNotFoundError as e:
            job.not_found += 1
            if job.not_found >= NOT_FOUND_ANSWERS:
                return BatchStatus.EXPIRED, "The provider does not know it any more"
            logger.warning("Batch job %s is unknown to %s, asking once more: %s", job.provider_job_id, job.provider, e)
            return None, None
        except Exception as e:
            logger.error("No status of batch job %s from %s: %s", job.provider_job_id, job.provider, e)
            return None, None
        job.not_found = 0
        if not job.requests:  # taken over from an ended process: only its provider knows its model
            job.model = info.get("model") or job.model
        return status, info.get("error")
    
    def _overdue_seconds(self, job: BatchJob) -> Optional[float]:
        """How long the polls have found the job over its provider's max_wait_hours, counted from its last
        submit, or from when it was taken over; None when it is not. The time the machine slept does not
        count: it asks for the job's state before it gives it up."""
        now = time.monotonic()
        if job.overdue_seconds is not None:
            job.overdue_seconds += min(now - job.overdue_polled_at, LONGEST_POLL_GAP_SECONDS)
        elif (_utc_now() - (job.submitted_at or job.created_at)).total_seconds() > (
                self.settings_for(job.provider).max_wait_hours * 3600):
            job.overdue_seconds = 0.0
        job.overdue_polled_at = now
        return job.overdue_seconds
    
    async def _deliver_results(self, job: BatchJob) -> None:
        """Fetch the results of a finished job and hand them out. A failed fetch leaves the job as it is
        for the next poll, up to RESULTS_ATTEMPTS."""
        cause = None
        if job.requests:  # a job taken over from an ended process has none: nobody to hand them to
            await self._report_job_status(job, f"Batch downloading: {job.model}")
            try:
                results = await self._client_for(job.provider).get_batch_results(job)
                if job.cancel_requested:
                    return  # ended by its callers meanwhile
                await self._process_results(job, results)
            except Exception as e:
                job.results_failures += 1
                logger.error("Fetching the results of batch job %s failed (%d/%d): %s",
                             job.provider_job_id, job.results_failures, RESULTS_ATTEMPTS, e)
                if job.cancel_requested or job.results_failures < RESULTS_ATTEMPTS:
                    return
                job.status = BatchStatus.FAILED
                job.error_message = f"Failed to retrieve results after {job.results_failures} attempts: {e}"
                if isinstance(e, LOOP_ERRORS):
                    cause = LLMServerError(job.error_message, provider=job.provider, model=job.model)
        await self._complete_job(job, cause)
    
    async def _deliver_finished_part(self, job: BatchJob) -> bool:
        """Hand out the answers of a batch that expired or was cancelled halfway: they are paid. Its errors
        are left out, they say no more than that the batch ended: those requests are submitted again.
        False when nothing is to follow: its callers ended the job meanwhile, or the provider could not be
        reached and the next poll asks again, up to RESULTS_ATTEMPTS."""
        results: List[Dict[str, Any]] = []
        if job.requests:
            try:
                results = [r for r in await self._client_for(job.provider).get_batch_results(job)
                           if r.get("response") and not r.get("error")]
            except UNREACHED as e:
                job.results_failures += 1
                logger.error("Fetching the finished part of batch job %s failed (%d/%d): %s",
                             job.provider_job_id, job.results_failures, RESULTS_ATTEMPTS, e)
                if job.results_failures < RESULTS_ATTEMPTS:
                    return False
            except Exception as e:
                logger.debug("Batch job %s left no results: %s", job.provider_job_id, e)
        if job.cancel_requested:
            return False
        await self._process_results(job, results)
        return True
    
    async def _retry_or_give_up(self, job: BatchJob, why: str) -> None:
        """Submit a job that ended before its time again, for the callers who still wait. It ends as it is when
        there are none or its retries are used up."""
        if job.requests and job.completed_count == len(job.requests):  # it had got to all of them
            job.status = BatchStatus.COMPLETED
            await self._complete_job(job)
            return
        limit = self.settings_for(job.provider).max_retries
        waiting = [request for request in job.requests if not request.settled]
        if not waiting or job.retry_count >= limit:
            job.error_message = f"{why} (after {job.retry_count} retries)"
            logger.error("Batch job %s ends %s: %s", job.job_id, job.status.value, job.error_message)
            await self._complete_job(job)
            return
        job.retry_count += 1
        job.requests = waiting
        logger.warning("Batch job %s %s: %s. Submitting it again (%d/%d)",
                       job.job_id, job.status.value, why, job.retry_count, limit)
        await self._send_to_provider(job, f"Batch retry {job.retry_count}/{limit}: {job.model}")
