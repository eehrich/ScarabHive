"""The data of the batch system: a caller's request, the job that carries it, the job's status and the
counts of a queue manager."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from agent_system.llm.token_utils import estimate_token_count, estimate_tools_token_count


def _utc_now() -> datetime:
    """Now, in UTC and timezone-aware."""
    return datetime.now(timezone.utc)


class BatchStatus(str, Enum):
    """Status of a batch job."""
    PENDING = "pending"          # Not submitted yet
    SUBMITTED = "submitted"      # Handed to the provider, or on its way there
    VALIDATING = "validating"    # OpenAI: validating input file
    IN_PROGRESS = "in_progress"  # Processing
    FINALIZING = "finalizing"    # OpenAI: finalizing results
    COMPLETED = "completed"      # Its results can be fetched; single requests may have failed
    FAILED = "failed"
    EXPIRED = "expired"          # Out of time: the provider's, or max_wait_hours
    CANCELLED = "cancelled"      # Given up by its callers, or cancelled by the provider
    CANCELLING = "cancelling"


#: A job in one of these states is over at the provider: there is nothing left to cancel, to follow
#: or to pay for.
TERMINAL_STATUSES = frozenset({
    BatchStatus.COMPLETED.value,
    BatchStatus.FAILED.value,
    BatchStatus.EXPIRED.value,
    BatchStatus.CANCELLED.value,
})


@dataclass
class BatchRequest:
    """One caller's request.
    
    Attributes:
        custom_id: Names the request in the provider's results; the request_id unless given
        model: The provider's name for the model
        messages: Chat messages in OpenAI format
        max_tokens, thinking_budget, thinking_level, safety_settings: As in `model_config`
        model_config: The model entry (LLMModelConfig) of the caller's client, its agent's
            settings applied: everything a sync client for this request would be built from.
            None for a request built by hand
        settled: Nobody waits for it any more: it was answered, or its caller gave up
    """
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    custom_id: str = ""
    model: str = ""
    messages: List[Dict[str, Any]] = field(default_factory=list)
    tools: Optional[List[Dict[str, Any]]] = None
    max_tokens: Optional[int] = None
    thinking_budget: Optional[int] = None
    thinking_level: Optional[str] = None
    safety_settings: Optional[Dict[str, str]] = None
    model_config: Any = None
    created_at: datetime = field(default_factory=_utc_now)
    settled: bool = False
    
    def __post_init__(self):
        if not self.custom_id:
            self.custom_id = self.request_id
    
    def estimate_input_tokens(self) -> int:
        """The input tokens of the messages and the tool definitions, estimated."""
        total = 0
        
        if self.messages:
            total += estimate_token_count(self.messages)
        
        if self.tools:
            total += estimate_tools_token_count(self.tools)
        
        return total


@dataclass
class BatchJob:
    """Requests for one model sent as one batch, across its retries.
    
    Attributes:
        provider_job_id: What the provider calls it (OpenAI batch id, Gemini job name);
            None while a submit is in flight
        provider: Batch provider name as configured (``batch_provider:``)
        input_file_id, output_file_id, error_file_id: The OpenAI client's files
        requests: Empty in a job taken over from an ended process: its callers are gone
        submitted_at: The last submit; max_wait_hours counts from it. None before it, and for a job
            taken over from an ended process: nobody knows when that one submitted it
        completed_at: When the job ended, however it did
        cancel_requested: Every caller gave up. Whoever sets it while the job has an id ends
            the job; set during a submit, the submit ends it. Nobody else touches the job then
        cancel_confirmed: The provider took the cancel of this submit; it needs no second one
        overdue_seconds: How long polls have found it over max_wait_hours, None when none has
        overdue_polled_at: ``time.monotonic()`` of the last of these polls
        not_found: How many status calls in a row were answered with a 404
        results_failures: How often fetching the results of the finished job failed
        next_poll_at: ``time.monotonic()`` from which the polling loop asks for it again
        reported: What its callers were told last
    """
    job_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    provider_job_id: Optional[str] = None
    provider: str = ""
    model: str = ""
    status: BatchStatus = BatchStatus.PENDING
    requests: List[BatchRequest] = field(default_factory=list)
    
    input_file_id: Optional[str] = None
    output_file_id: Optional[str] = None
    error_file_id: Optional[str] = None
    
    created_at: datetime = field(default_factory=_utc_now)
    submitted_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    
    error_message: Optional[str] = None
    failed_count: int = 0
    completed_count: int = 0
    
    retry_count: int = 0
    
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Bookkeeping of the queue manager
    cancel_requested: bool = False
    cancel_confirmed: bool = False
    overdue_seconds: Optional[float] = None
    overdue_polled_at: float = 0.0
    not_found: int = 0
    results_failures: int = 0
    next_poll_at: float = 0.0
    reported: str = ""
    
    @property
    def request_count(self) -> int:
        return len(self.requests)
    
    @property
    def estimated_input_tokens(self) -> int:
        """The input tokens of all requests, estimated; for a finished job the figure kept before its
        messages were cleared."""
        kept = self.metadata.get("estimated_input_tokens")
        return kept if kept is not None else sum(req.estimate_input_tokens() for req in self.requests)
    
    @property
    def is_terminal(self) -> bool:
        """Whether the job is over (`TERMINAL_STATUSES`)."""
        return self.status in TERMINAL_STATUSES
    
    def get_request_by_custom_id(self, custom_id: str) -> Optional[BatchRequest]:
        """The request a provider's result belongs to."""
        for req in self.requests:
            if req.custom_id == custom_id:
                return req
        return None


@dataclass
class BatchMetrics:
    """What a queue manager counted since it started. ``cancelled_jobs`` are those given up by their
    callers; a job that expired or that the provider cancelled counts as failed.

    Attributes:
        min_processing_time, max_processing_time: Seconds from submit to end, None before
            the first job ended
    """
    total_jobs: int = 0
    completed_jobs: int = 0
    failed_jobs: int = 0
    cancelled_jobs: int = 0
    total_requests: int = 0
    completed_requests: int = 0
    failed_requests: int = 0
    min_processing_time: Optional[float] = None
    max_processing_time: Optional[float] = None
    _timed_jobs: int = 0
    _processing_seconds: float = 0.0
    
    def add_processing_time(self, seconds: float) -> None:
        """Record a job's processing time."""
        self._timed_jobs += 1
        self._processing_seconds += seconds
        if self.min_processing_time is None or seconds < self.min_processing_time:
            self.min_processing_time = seconds
        if self.max_processing_time is None or seconds > self.max_processing_time:
            self.max_processing_time = seconds
    
    @property
    def mean_processing_time(self) -> Optional[float]:
        """Mean processing time in seconds, None before the first job ended."""
        return self._processing_seconds / self._timed_jobs if self._timed_jobs else None
