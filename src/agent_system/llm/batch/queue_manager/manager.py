"""`BatchQueueManager`: the parts of this package put together, and what concerns it as a whole --
starting, the jobs of processes that ended, stopping, and the views the batch monitor reads.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Dict, Iterable, List, Set

from agent_system.utils.id import short_id
from ..job_tracker import get_job_tracker
from ..models import BatchJob, BatchMetrics, BatchRequest, BatchStatus
from .outcome import _JobOutcome
from .polling import _JobPolling
from .submission import _QueueSubmission

logger = logging.getLogger(__name__)

#: How long a stop waits for the submits and cancels under way at the providers, in seconds: whoever told
#: the process to stop kills it when it takes too long.
STOP_WAIT_SECONDS = 5.0

#: How often the manager shows its process alive and looks for left jobs: several times within
#: run_events.ORPHAN_S, after which a process that the others cannot see counts as ended.
UPKEEP_SECONDS = 60.0


class BatchQueueManager(_QueueSubmission, _JobPolling, _JobOutcome):
    """Collects the requests for each model over a time window, submits them as one batch job, and
    gives every caller its own answer. One per process (llm/batch/initialization.py); how to use it:
    docs/llm_batch_api.md.
    """
    
    async def start(self) -> None:
        """Take requests from now on, and settle the left jobs. The polling starts with the first request."""
        self._running = True
        self._ensure_upkeep_started()
        logger.info("BatchQueueManager started")
    
    def _ensure_upkeep_started(self) -> None:
        if not self._runs(self._upkeep_task):
            self._upkeep_task = asyncio.create_task(self._upkeep(), name="batch_upkeep")
    
    async def _upkeep(self) -> None:
        """Show the other processes that this one lives, and beside that settle the left jobs: at a provider
        that does not answer, or in a poll that downloads a large batch, a task can take longer than the
        others wait for the sign of life."""
        while True:
            tracker = get_job_tracker()
            if tracker:
                await tracker.show_life()
                if not self._runs(self._settling_task):
                    self._settling_task = asyncio.create_task(self.settle_left_jobs(), name="batch_settling")
            await asyncio.sleep(UPKEEP_SECONDS)
    
    async def settle_left_jobs(self) -> None:
        """See to the jobs that run at a provider and have nobody here: those that ended processes, or an
        earlier manager of this one, left are cancelled, or without cancel_on_startup followed to their end;
        this manager's own are there because their cancel failed, and are cancelled again. Without a client
        for their provider they stay tracked."""
        tracker = get_job_tracker()
        if tracker is None:
            return
        for provider, job_ids in (await tracker.take_over()).items():
            if self._client_for(provider) is None:
                logger.warning("%d batch jobs of ended processes stay tracked, there is no client for %s",
                               len(job_ids), provider)
            elif not self.settings_for(provider).cancel_on_startup:
                self.recover_jobs(provider, job_ids)
        for provider in self.batch_providers():
            left = self._without_a_job(provider, await tracker.get_tracked_jobs(provider))
            client = self._client_for(provider) if left else None
            if client:
                cancelled = await client.cancel_all_pending_batches(left)
                if cancelled:
                    logger.info("Cancelled %d %s batch jobs nobody waits for", cancelled, provider)
    
    def _without_a_job(self, provider: str, tracked: Set[str]) -> Set[str]:
        """Which of a provider's tracked jobs no active job stands for. Says none while a submit is in flight:
        its id may be tracked already and the job not know it yet."""
        active = {job.provider_job_id for job in self._active_jobs.values() if job.provider == provider}
        return set() if None in active else tracked - active
    
    def recover_jobs(self, provider: str, job_ids: Iterable[str]) -> None:
        """Follow the jobs of an ended process to their end: the polling loop asks for them like for any other.
        
        Their callers are gone, so nobody gets their results; they show in the batch monitor, are in no
        figure of the metrics and leave the tracker once they are over.
        """
        for provider_job_id in job_ids:
            job = BatchJob(job_id=f"rec_{short_id()}", provider=provider, provider_job_id=provider_job_id,
                           model="unknown", status=BatchStatus.SUBMITTED)
            self._active_jobs[job.job_id] = job
            logger.info("Following %s batch job %s of an ended process", provider, provider_job_id)
        self._ensure_polling_started()
    
    async def stop(self) -> None:
        """Stop the background tasks, end every caller's wait and close the batch clients.
        
        The jobs nobody waits for then are cancelled at their providers. A submit in flight is waited for
        first: its provider creates the job whatever happens here, and only its answer brings the id. After
        STOP_WAIT_SECONDS the calls still under way go on alone, with their clients left open: a job whose
        id arrives before the process ends is tracked, and left to the next start. One whose id does not
        arrive runs on at the provider, and nothing here knows of it.
        """
        self._running = False
        background = [task for task in (*self._submission_tasks.values(), *self._immediate_submit_tasks,
                                        self._polling_task, self._upkeep_task, self._settling_task)
                      if self._runs(task)]
        for task in background:
            task.cancel()
        await asyncio.gather(*background, return_exceptions=True)
        self._polling_task = self._upkeep_task = self._settling_task = None
        
        ending = [asyncio.create_task(self.cancel_request(request_id)) for request_id in list(self._request_futures)]
        under_way = {*ending, *self._provider_calls}
        unfinished = (await asyncio.wait(under_way, timeout=STOP_WAIT_SECONDS))[1] if under_way else ()
        if unfinished:
            logger.warning("%d submits or cancels of batch jobs are still under way at the stop", len(unfinished))
        else:
            await self._client_registry.close()
        
        logger.info("BatchQueueManager stopped")
    
    def get_metrics(self) -> BatchMetrics:
        """What was counted since the start; the object lives on and keeps counting."""
        return self._metrics
    
    def get_active_jobs(self) -> List[BatchJob]:
        """The jobs submitted or being submitted that have not ended."""
        return list(self._active_jobs.values())
    
    def get_finished_jobs(self) -> List[BatchJob]:
        """The jobs that ended last, the oldest first, without their messages."""
        return list(self._completed_jobs.values())
    
    def get_queued_requests(self) -> Dict[str, List[BatchRequest]]:
        """The requests waiting for their batch, by ``provider:model``; no key without one."""
        return {queue_key: list(requests) for queue_key, requests in self._queues.items() if requests}
