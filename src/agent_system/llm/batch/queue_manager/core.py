"""The state every part of `BatchQueueManager` works on, and what they all use.

`BatchQueueManager` is assembled from mixins (submission, polling, outcome)
rather than collaborators because its concerns do not own separate state: the
queues, the active and completed jobs, the callers' futures and the metrics
are read and written by nearly every step, the steps call each other in both
directions (a poll completes a job, a submit cancels one, the polling loop
recovers a stalled queue), and the batch monitor and the tests read that state
off the manager itself. This base holds it -- `__init__` -- together with the
status reports to the waiting callers and the access to the batch clients,
which every part needs.

All of it runs on one event loop: between two awaits nothing else changes the
state, so it needs no locks. After an await a job may have been ended by its
callers (`BatchJob.cancel_requested`), so a step looks again before it goes on.
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional, Set, TYPE_CHECKING

from agent_system.config.models import BatchProviderConfig
from agent_system.paths import data_path, resolve_data_path
from ..job_tracker import get_job_tracker
from ..models import BatchJob, BatchRequest, BatchMetrics
from .clients import BatchClientRegistry

if TYPE_CHECKING:
    from agent_system.config.models import BatchSystemConfig

logger = logging.getLogger(__name__)


class _BatchQueueCore:
    """Shared state and services of `BatchQueueManager`; see the module docstring."""

    def __init__(
        self,
        batch_system_config: Optional["BatchSystemConfig"] = None,
        storage_path: Optional[Path] = None,
    ):
        """
        Args:
            batch_system_config: The ``batch`` section; without one every provider has the defaults
            storage_path: Directory for the batch files; comes before the config's
        """
        self.batch_system_config = batch_system_config
        
        # Resolved here too: the config loader moves configured paths, not the model's own default
        if storage_path:
            self.storage_path = resolve_data_path(storage_path)
        elif batch_system_config:
            self.storage_path = resolve_data_path(batch_system_config.storage_path)
        else:
            self.storage_path = data_path("batch_jobs")
        self.storage_path.mkdir(parents=True, exist_ok=True)
        
        # Settings by batch provider name (settings_for)
        self._provider_configs: Dict[str, "BatchProviderConfig"] = dict(
            (batch_system_config.providers if batch_system_config else None) or {})
        self._default_config = BatchProviderConfig()
        
        # Requests waiting for their batch, by "provider:model"
        self._queues: Dict[str, List[BatchRequest]] = defaultdict(list)
        
        # The jobs submitted or being submitted, by job_id
        self._active_jobs: Dict[str, BatchJob] = {}
        
        # The jobs that ended last, for the batch monitor
        self._completed_jobs: Dict[str, BatchJob] = {}
        self._max_completed_jobs = 100
        
        # By request_id, each until the request ends: the future its caller waits on, the job that
        # carries it, and where to report its progress
        self._request_futures: Dict[str, asyncio.Future] = {}
        self._request_to_job: Dict[str, str] = {}
        self._request_status_scopes: Dict[str, Any] = {}
        
        # The collecting tasks, by queue key
        self._submission_tasks: Dict[str, asyncio.Task] = {}
        # Immediate submissions (queue full): held so they are not collected mid-run
        self._immediate_submit_tasks: Set[asyncio.Task] = set()
        # Submits and cancels under way at a provider (_see_through)
        self._provider_calls: Set[asyncio.Task] = set()
        self._polling_task: Optional[asyncio.Task] = None
        self._upkeep_task: Optional[asyncio.Task] = None
        self._settling_task: Optional[asyncio.Task] = None
        self._running = False
        
        self._client_registry = BatchClientRegistry()
        
        self._metrics = BatchMetrics()
        
        logger.info("BatchQueueManager initialized for providers: %s", list(self._provider_configs))
    
    def settings_for(self, provider: str) -> BatchProviderConfig:
        """The batch settings of a provider (``batch.providers.<name>``); the defaults for one without an entry."""
        return self._provider_configs.get(provider, self._default_config)
    
    @staticmethod
    def _runs(task: Optional[asyncio.Task]) -> bool:
        """Whether a background task still works. One left on an event loop that has ended does not, done or
        not: a process may call asyncio.run more than once."""
        return task is not None and not task.done() and task.get_loop() is asyncio.get_running_loop()
    
    async def _report_job_status(self, job: "BatchJob", message: str) -> None:
        """Tell everybody waiting for the job, unless it is what they were told last."""
        if job.reported == message:
            return
        job.reported = message
        for request in job.requests:
            status_scope = self._request_status_scopes.get(request.request_id)
            if status_scope:
                try:
                    await status_scope.progress(message)
                except Exception:
                    pass  # Never let status reporting break batch processing

    async def _see_through(self, work: Coroutine[Any, Any, None]) -> None:
        """Await *work*, which goes on to its end even when the caller is cancelled meanwhile.

        For what changes a job at its provider: once the call is out the provider acts on it, and
        only its answer tells what is running there. `stop` waits for what is still under way.
        """
        task = asyncio.create_task(work)
        self._provider_calls.add(task)
        task.add_done_callback(self._provider_calls.discard)
        await asyncio.shield(task)

    async def _cancel_at_provider(self, job: BatchJob) -> None:
        """Cancel a job where it runs, unless that is done. It leaves the tracker only when the provider
        confirmed it: one that may still run, and bill, stays there to be cancelled again
        (`BatchQueueManager.settle_left_jobs`)."""
        if job.cancel_confirmed:
            return
        try:
            await self._client_for(job.provider).cancel_batch(job.provider_job_id)
        except Exception as e:
            logger.error("Failed to cancel batch job %s at %s, it stays tracked: %s",
                         job.provider_job_id, job.provider, e)
            return
        job.cancel_confirmed = True
        await self._untrack(job)

    async def _untrack(self, job: BatchJob) -> None:
        """Forget a job that is over at the provider: there is nothing left to cancel there."""
        tracker = get_job_tracker()
        if tracker:
            await tracker.remove_job(job.provider, job.provider_job_id)

    def register_batch_client(self, provider: str, client: Any) -> None:
        """Register the client of a batch provider, named as configured (``batch_provider:``)."""
        self._client_registry.register(provider, client)

    def register_batch_client_factory(self, provider: str, factory: Callable[[], Any]) -> None:
        """Register a batch provider whose client is built on first use: building it imports an SDK
        (about a second), which a process without a batch request should not pay for.

        ``factory`` returns the client, or None when the provider cannot come up (no API key).
        """
        self._client_registry.register_factory(provider, factory)

    def has_batch_client(self, provider: str) -> bool:
        """Whether a request for ``provider`` can be served. Builds the client: one whose factory
        declines must be refused before the request is queued and sits out the collection window."""
        return self._client_for(provider) is not None

    def batch_providers(self) -> list[str]:
        """Every provider name that has a client or can still build one."""
        return self._client_registry.providers()

    def _client_for(self, provider: str) -> Any:
        """The provider's client, built on first use; None if there is none. Never raises."""
        return self._client_registry.client_for(provider)

    if TYPE_CHECKING:
        # The parts call each other through self: _QueueSubmission, _JobPolling and _JobOutcome
        # implement these
        def _ensure_polling_started(self) -> None: ...

        def _ensure_upkeep_started(self) -> None: ...

        def _check_stale_queues(self) -> None: ...

        async def _send_to_provider(self, job: BatchJob, announcement: str) -> None: ...

        async def _process_results(self, job: BatchJob, results: List[Dict[str, Any]]) -> None: ...

        async def _complete_job(self, job: BatchJob, cause: Optional[Exception] = None) -> None: ...

        async def _end_cancelled(self, job: BatchJob) -> None: ...

        async def cancel_request(self, request_id: str) -> bool: ...
