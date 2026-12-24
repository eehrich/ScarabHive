"""What the batch client of a provider implements, and the cancellation of left jobs they share."""

from __future__ import annotations

import logging
import ssl
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, TYPE_CHECKING

import httpx

from ..models import LLMConnectionError, LLMRateLimitError, LLMServerError
from .job_tracker import get_job_tracker
from .models import TERMINAL_STATUSES

if TYPE_CHECKING:
    from .models import BatchJob, BatchRequest

logger = logging.getLogger(__name__)

#: The provider gave no answer: the same call may get one a little later.
UNREACHED = (LLMRateLimitError, LLMServerError, LLMConnectionError, httpx.TransportError, ssl.SSLError)
#: What a client's submit may raise for the agent loop to act on (it changes the model), a refusal such as
#: a 401 or 404 included: these reach the caller as they are. Any other failure ends as a RuntimeError,
#: which only the sync fallback answers.
LOOP_ERRORS = (*UNREACHED, httpx.HTTPStatusError)


class BatchNotFoundError(RuntimeError):
    """The provider does not know the batch (any more): there is nothing left to cancel or to ask about."""


class BatchProviderClient(ABC):
    """A provider's batch API; the implementations live in the LLM plugins.

    Every method raises when the provider could not be asked or gave no usable answer: the
    queue manager decides what follows. A 404 for a batch id is a `BatchNotFoundError`.
    """

    #: The batch provider name this client is registered under, set at registration. The job
    #: tracker is keyed by it: under a name of its own a client would not find its tracked jobs.
    provider_name: str = ""

    #: The entries of the models this backend serves, by API model id: set at
    #: registration (initialization._build_batch_client). Empty when the client
    #: was built by hand.
    model_configs: Dict[str, Any] = {}

    def _tracker_key(self) -> Optional[str]:
        """Key to look the tracked jobs up under, or None if unregistered."""
        return self.provider_name or None

    def config_for(self, request: "BatchRequest") -> Any:
        """The model entry a request's line is built from: that of its caller's client, its agent's
        settings applied, else the registered entry of its model; None when nobody named one."""
        return request.model_config or self.model_configs.get(request.model)

    @abstractmethod
    async def submit_batch(
        self,
        job: "BatchJob",
        storage_path: Path,
    ) -> str:
        """Submit a batch job to the provider.
        
        Args:
            job: The requests to submit
            storage_path: Directory for temporary files
            
        Returns:
            Provider-specific job ID

        Raises:
            One of `LOOP_ERRORS` where the agent loop should change the model. A client that uploads
            before it creates the batch may look at ``job.cancel_requested`` in between and raise
            anything: nobody waits for the job any more
        """
        ...
    
    @abstractmethod
    async def get_batch_status(
        self,
        provider_job_id: str,
    ) -> Dict[str, Any]:
        """Get the status of a batch job.
        
        Args:
            provider_job_id: Provider-specific job ID
            
        Returns:
            Dict with at least a 'status' key containing a BatchStatus value -- the provider's own
            state: a call that failed raises, it is no "failed" job, and the next poll asks again. A
            `BatchNotFoundError` counts from the second in a row. Optional: 'error', why the job
            ended without results; 'model', shown for a job taken over from an earlier process
        """
        ...
    
    @abstractmethod
    async def get_batch_results(
        self,
        job: "BatchJob",
    ) -> List[Dict[str, Any]]:
        """Get results for a completed batch job.
        
        Args:
            job: One that has its provider_job_id
            
        Returns:
            List of result dicts with 'custom_id', 'response', and optionally 'error', which is
            final for that request: what the provider said about it, never that a fetch failed.
            A failed fetch raises: the queue manager asks again at the next polls. Also asked for a
            batch that expired or was cancelled: the answers it holds are handed out, the other
            requests submitted again, whatever their errors. There only one of `UNREACHED` is
            asked again, anything else means that nothing finished
        """
        ...
    
    @abstractmethod
    async def cancel_batch(
        self,
        provider_job_id: str,
    ) -> Any:
        """Cancel a batch job. Returns, whatever it likes, once the provider accepted the cancellation."""
        ...
    
    async def cancel_all_pending_batches(self, job_ids: Optional[Iterable[str]] = None) -> int:
        """Cancel tracked batches at the provider; other systems may run some with the same API key.

        An entry leaves the job tracker once the provider confirmed that the batch is over --
        cancelled now, finished before or unknown to it. After any other answer it stays, to be
        cancelled again.

        Args:
            job_ids: Which of the tracked ones; None for all

        Returns:
            Number of batches cancelled
        """
        tracker = get_job_tracker()
        provider = self._tracker_key()
        if tracker is None or provider is None:
            logger.warning("%s: no job tracker or not registered with a provider name, no batch is cancelled",
                           type(self).__name__)
            return 0

        cancelled, failures = 0, []
        for job_id in await tracker.get_tracked_jobs(provider) if job_ids is None else job_ids:
            try:
                if not await self._is_over(job_id):
                    await self.cancel_batch(job_id)
                    cancelled += 1
                    logger.info("Cancelled tracked %s batch %s", provider, job_id)
            except BatchNotFoundError:
                logger.info("Tracked %s batch %s is unknown to the provider", provider, job_id)
            except Exception as e:
                failures.append(f"{job_id}: {e}")
                continue
            await tracker.remove_job(provider, job_id)
        if failures:
            logger.warning("Could not cancel %d tracked %s batches, they stay tracked. The last: %s",
                           len(failures), provider, failures[-1])
        return cancelled

    async def _is_over(self, job_id: str) -> bool:
        """Whether a batch has ended. A 404 does not say so yet, a gateway may send a single one: the cancel
        that follows asks once more."""
        try:
            return (await self.get_batch_status(job_id)).get("status") in TERMINAL_STATUSES
        except BatchNotFoundError:
            return False

    async def close(self) -> None:
        """Release the client's resources. Called once, when the batch system shuts down."""
