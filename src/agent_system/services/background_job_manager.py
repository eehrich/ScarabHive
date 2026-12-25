"""The runs of this process as background jobs: a run goes on when the page that started it is gone, any number of
streams follow it, and whoever comes later reads its events from the buffer."""
from __future__ import annotations

import asyncio
import itertools
import logging
import time
from collections import deque
from contextlib import aclosing
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Callable, Iterator, Optional

from agent_system.core import turn_runs
from agent_system.core.cancellation import get_cancellation_manager
from agent_system.core.request_context import request_user_map, runs_at_work
from agent_system.core.session_presence import note_stop

logger = logging.getLogger(__name__)

# The events that end a run's answer, as the chat reads them too: after them the run only finishes. An `error` is
# none, as in the chat, which keeps such a run stoppable until its end.
ANSWER_EVENTS = ("final", "cancelled")


def _answer_delta(event: Any) -> Optional[dict[str, Any]]:
    """The answer delta ``event`` is, or carries as a sub-run's ``sub_run`` envelope; else None."""
    if not isinstance(event, dict):
        return None
    inner = event.get("event") if event.get("type") == "sub_run" else event
    return inner if isinstance(inner, dict) and inner.get("type") == "thinking_delta" else None


def _keep_only_the_end(events: deque[Any]) -> None:
    """Drop every buffered event before the run's last answer -- or, without one, its last error."""
    def last(kinds: tuple[str, ...]) -> int:
        return max((i for i, e in enumerate(events) if isinstance(e, dict) and e.get("type") in kinds),
                   default=-1)

    end = last(ANSWER_EVENTS)
    if end < 0:
        end = last(("error",))
    for _ in range(end if end >= 0 else len(events)):
        events.popleft()


def _without_answer_so_far(event: dict[str, Any]) -> dict[str, Any]:
    """A copy of an answer delta, or of its sub_run envelope, without ``accumulated``."""
    if event.get("type") == "sub_run":
        return {**event, "event": _without_answer_so_far(event["event"])}
    return {key: value for key, value in event.items() if key != "accumulated"}


class DuplicateRequestIdError(RuntimeError):
    """A job is already running under this request_id (``create_job``). To be told to the client, which reconnects
    under the same id, not answered with a second run."""

    def __init__(self, request_id: str) -> None:
        super().__init__(
            f"request_id {request_id} is already running — refusing to "
            "start a second job under the same id"
        )
        self.request_id = request_id


class JobStatus(Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class BackgroundJob:
    """One run: its task, its events, how it stands."""
    request_id: str
    user_id: str
    agent_name: str
    session_id: Optional[str]
    task: asyncio.Task[Any]
    # The run's newest events (create_job bounds it). Not a queue: every reader gets all of them, each from its own
    # place (``follow``), and nobody takes anything out.
    events: deque[Any] = field(default_factory=deque)
    status: JobStatus = JobStatus.RUNNING
    result: Optional[dict[str, Any]] = None
    error_message: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    # Streams that read it now (reader_came, reader_left)
    sse_client_count: int = 0
    # Since when no stream reads the job (time.monotonic()); None while one does. A reload drops the count to 0 for
    # a moment: a check that someone still watches (tool_approval) goes by this and allows for it.
    unread_since: Optional[float] = field(default_factory=time.monotonic)
    # The session a run made for itself, from its start event; ``session_id`` is empty then
    actual_session_id: Optional[str] = None
    # For a client that reconnects
    last_status_message: Optional[str] = None
    task_description: Optional[str] = None
    llm_profile: Optional[str] = None
    # What the chat set for the model (CHAT_LLM_PARAMS), and for the sub-agents' tiers (llm/model_tiers.py): a
    # reconnecting page restores both with the profile
    llm_params: Optional[dict] = None
    llm_tiers: Optional[dict] = None
    # The run has sent its answer (ANSWER_EVENTS) and only finishes now: saves, session-end hooks
    answered: bool = False

    @property
    def broke_off(self) -> bool:
        """Over without an answer and not cancelled: it failed, or its stream ended without one (a run that
        reports its failure as an error event ends normally). What a caller's ``rerun_ended`` starts again."""
        return self.status not in (JobStatus.RUNNING, JobStatus.CANCELLED) and not self.answered
    # A mirror of a run someone else collects (POST /run): pages follow it like any job, but the answer goes to that
    # caller -- once it is over, the status endpoint does not offer it as proof that the caller got it.
    mirror: bool = False
    # The task the run itself is in, where ``task`` is only a mirror's relay: what a forced cancel ends. None on
    # a mirror: a forced cancel cannot end its run.
    run_task: Optional[asyncio.Task[Any]] = None
    # How many events the run has sent, the ones the buffer dropped included. Event number n (from 0) is the one a
    # reader at ``n`` gets next: a client that has seen the first N asks from N on.
    events_emitted: int = 0
    # Woken whenever an event arrives or the run ends.
    changed: asyncio.Condition = field(default_factory=asyncio.Condition, repr=False)

    def reader_came(self) -> None:
        """A stream reads the job from now on, until ``reader_left``."""
        self.sse_client_count += 1
        self.unread_since = None
        logger.debug(f"[SSE_CLIENT] {self.request_id} clients: {self.sse_client_count}")

    def reader_left(self) -> None:
        """Undo one ``reader_came``."""
        self.sse_client_count = max(0, self.sse_client_count - 1)
        if self.sse_client_count == 0 and self.unread_since is None:
            self.unread_since = time.monotonic()
        logger.debug(f"[SSE_CLIENT] {self.request_id} clients: {self.sse_client_count}")

    def events_from(self, cursor: int) -> tuple[list[Any], int]:
        """The buffered events from number ``cursor`` on, and the number to read on from.

        What the buffer has dropped is gone: a reader that far behind starts at the oldest it
        still holds, and its gap stays -- only its next session load closes it. A cursor past
        the run's last event comes back as that event's number.
        """
        first_buffered = self.events_emitted - len(self.events)
        skip = max(0, cursor - first_buffered)
        return list(itertools.islice(self.events, skip, None)), self.events_emitted

    async def follow(self, cursor: int = 0, keepalive: float = 10.0) -> AsyncIterator[Any]:
        """Every event from number ``cursor`` on as the run sends it, until the run has ended.

        None each time ``keepalive`` seconds pass without one: the stream's cue to say it is
        still there, as a proxy closes a line that stays quiet.
        """
        while True:
            events, cursor = self.events_from(cursor)
            for event in events:
                yield event
            if events:
                continue
            if self.status != JobStatus.RUNNING:
                return
            async with self.changed:
                try:
                    await asyncio.wait_for(
                        self.changed.wait_for(
                            lambda: self.events_emitted > cursor or self.status != JobStatus.RUNNING),
                        keepalive)
                    continue
                except asyncio.TimeoutError:
                    pass
            yield None


class BackgroundJobManager:
    """The jobs of this process by request id: ``create_job`` starts one, ``job.follow()`` reads it, ``cancel_job``
    stops it. A finished job lets go of its buffer but how the run ended (start_cleanup_task, from the app's
    lifespan).
    """
    
    # Events a job keeps for its readers; the oldest go first
    MAX_EVENT_BUFFER = 1000
    # Seconds a finished job keeps all of them; see _cleanup_old_jobs
    COMPLETED_JOB_TTL = 300
    
    def __init__(self) -> None:
        self._jobs: dict[str, BackgroundJob] = {}
        self._lock = asyncio.Lock()
        self._cleanup_task: Optional[asyncio.Task[None]] = None
        # Where the agents of this process are (set_agent_registry): each knows only the requests it runs itself.
        self._agent_registry: Any = None
        self._default_agent: Any = None

    def set_agent_registry(self, registry: Any, default_agent: Any) -> None:
        """The tool registry and the default agent: whose runs a cancel reaches and a status question finds. Called
        by the app once the registry is filled."""
        self._agent_registry = registry
        self._default_agent = default_agent
    
    async def start_cleanup_task(self) -> None:
        if self._cleanup_task is None:
            self._cleanup_task = asyncio.create_task(self._cleanup_loop_impl())
    
    async def stop_cleanup_task(self) -> None:
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            self._cleanup_task = None

    async def settle(self, timeout: float) -> int:
        """Wait up to ``timeout`` seconds for the running jobs to end -- a server that stops has cancelled their runs
        and lets them finish before it takes their tools away. How many still run."""
        async with self._lock:
            tasks = [job.task for job in self._jobs.values() if job.status == JobStatus.RUNNING]
        if not tasks:
            return 0
        _, pending = await asyncio.wait(tasks, timeout=timeout)
        return len(pending)

    async def _cleanup_loop_impl(self) -> None:
        while True:
            try:
                await asyncio.sleep(60)
                await self._cleanup_old_jobs()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning(f"Error in job cleanup: {e}")
    
    async def _cleanup_old_jobs(self) -> None:
        """Finished jobs past COMPLETED_JOB_TTL keep only how their run ended.

        The job itself stays until the process ends: a job queue's retry reconnects under the same id long after and
        reads the run's answer, and would start the whole run again with the job gone.
        ponytail: records are kept for good, each with its task and its final answer; drop them by age once their
        number matters, but not before a job queue's longest retry backoff.
        """
        now = time.time()
        async with self._lock:
            for job in self._jobs.values():
                if (job.status != JobStatus.RUNNING and job.completed_at
                        and now - job.completed_at > self.COMPLETED_JOB_TTL
                        and job.sse_client_count == 0):   # not under a reader's feet
                    _keep_only_the_end(job.events)
    
    async def create_job(
        self,
        request_id: str,
        user_id: str,
        agent_name: str,
        session_id: Optional[str],
        agent_runner: Callable[[], Any],  # async generator function
        llm_profile: Optional[str] = None,
        mirror: bool = False,
        llm_params: Optional[dict] = None,
        llm_tiers: Optional[dict] = None,
    ) -> BackgroundJob:
        """Run ``agent_runner`` (an async generator function yielding the run's events) as a job. Raises
        DuplicateRequestIdError while a job under the id still runs; an ended one is replaced.
        """
        # The wrapper's own job, assigned below before its task first runs. Not looked up by its id: the id may name
        # a later job by the time this one ends.
        own_job: Optional[BackgroundJob] = None
        # (sub-run id or None, step) -> the number of that step's latest answer delta
        latest_answer_delta: dict[tuple[Any, Any], int] = {}

        async def publish(event: Any) -> None:
            """Hand an event to every reader, and note what a reconnect is told about the run."""
            assert own_job is not None
            if isinstance(event, dict) and event.get("type") == "heartbeat":
                return      # a job's reader has its own keep-alive, and the buffer drops its oldest event for each new one
            delta = _answer_delta(event)
            if delta is not None:
                # Each answer delta carries the whole answer so far: of the one before it a reader of both needs
                # only its ``delta``. Kept whole, the buffer would hold every prefix of the answer.
                key = (event.get("run_id"), delta.get("step"))
                at = latest_answer_delta.get(key, -1) - (own_job.events_emitted - len(own_job.events))
                if at >= 0:
                    # A copy: a reader may be holding the event
                    own_job.events[at] = _without_answer_so_far(own_job.events[at])
                latest_answer_delta[key] = own_job.events_emitted
            if isinstance(event, dict):
                kind = event.get("type")
                if kind in ANSWER_EVENTS:
                    own_job.answered = True
                # The session a run makes comes with its start event: the job is found by it from then on
                elif kind == "start" and event.get("session_id"):
                    own_job.actual_session_id = event["session_id"]
                elif kind == "status" and event.get("message"):
                    own_job.last_status_message = event["message"]
            own_job.events.append(event)   # the buffer drops its oldest once full, the count goes on
            own_job.events_emitted += 1
            async with own_job.changed:
                own_job.changed.notify_all()

        async def job_wrapper() -> None:
            try:
                # Closed with the job, wherever a cancel hits it: a run left open keeps its session
                async with aclosing(agent_runner()) as events:
                    async for event in events:
                        await publish(event)

                async with self._lock:
                    if own_job is not None:
                        own_job.status = JobStatus.COMPLETED
                        own_job.completed_at = time.time()
                        logger.info(f"[BACKGROUND_JOB] Job {request_id} completed successfully")

            except asyncio.CancelledError:
                # Said on the stream too, as a failure is below
                if own_job is not None and not own_job.answered:
                    await publish({"type": "cancelled", "request_id": request_id})
                async with self._lock:
                    if own_job is not None:
                        own_job.status = JobStatus.CANCELLED
                        own_job.completed_at = time.time()
                        logger.info(f"[BACKGROUND_JOB] Job {request_id} was cancelled")
                raise
            except Exception as e:
                logger.error(f"[BACKGROUND_JOB] Job {request_id} failed: {e}", exc_info=True)
                # Said on the stream too: a run that fails outside its own error handling
                # sends no error and no end, and its readers only saw the stream stop.
                await publish({"type": "error", "request_id": request_id, "message": str(e)})
                async with self._lock:
                    if own_job is not None:
                        own_job.status = JobStatus.FAILED
                        own_job.error_message = str(e)
                        own_job.completed_at = time.time()
            finally:
                # The run is over: every reader waiting for more hears it
                if own_job is not None:
                    async with own_job.changed:
                        own_job.changed.notify_all()

        # Checked and registered under one lock. The callers' own check (validate_client_request_id) is made in the
        # request handler, long before this: two requests with the same id both pass it, and the older run would go
        # on where neither a reconnect nor a cancel finds it.
        async with self._lock:
            existing = self._jobs.get(request_id)
            if existing is not None and existing.status == JobStatus.RUNNING:
                raise DuplicateRequestIdError(request_id)

            task = asyncio.create_task(
                job_wrapper(), name=f"background_job_{request_id}",
            )
            job = BackgroundJob(
                request_id=request_id,
                user_id=user_id,
                agent_name=agent_name,
                session_id=session_id,
                task=task,
                events=deque(maxlen=self.MAX_EVENT_BUFFER),
                llm_profile=llm_profile,
                llm_params=llm_params or None,
                llm_tiers=llm_tiers or None,
                mirror=mirror,
            )
            own_job = job
            self._jobs[request_id] = job

        logger.info(f"[BACKGROUND_JOB] Started job {request_id} for agent {agent_name}")
        return job
    
    async def get_job(self, request_id: str) -> Optional[BackgroundJob]:
        async with self._lock:
            return self._jobs.get(request_id)
    
    async def cancel_job(self, request_id: str, force_timeout: float = 0.0) -> bool:
        """Stop a run, as its user or an operator does: it ends at its next step and leaves its session stopped.

        ``force_timeout``: the seconds it may take to end before the task it runs in is cancelled -- a hook or a
        save asks no token; 0: never. Returns once it has ended or that time is up.

        False when nothing runs under the id; a run that has not begun yet is stopped as it begins.
        """
        # This job, whatever run its id names once the grace below is over
        job = self._jobs.get(request_id)
        if job is not None and job.status != JobStatus.RUNNING:
            job = None

        # Noted first: a run past what the cancels below reach (its finalize) still leaves its session marked
        # stopped, and one with no token yet asks for it once it has one.
        stopped = self._stopped_with(request_id, job)
        for run in stopped:
            note_stop(run)

        # The run's token and those of its sub-requests
        cancelled = get_cancellation_manager().cancel_request(request_id)
        # The agent's own flag: all there is to cancel before the run has made its token
        server = self.agent_running(request_id) or self._default_agent
        if server is not None:
            try:
                cancelled = bool(await server.cancel_request(request_id)) or cancelled
            except Exception:
                logger.debug("[BACKGROUND_JOB] the agent of %s could not cancel it", request_id, exc_info=True)

        if job is not None and force_timeout > 0:
            logger.info("[BACKGROUND_JOB] Waiting up to %ss for %s to end", force_timeout, request_id)
            await asyncio.wait({job.task}, timeout=force_timeout)
            # A mirror's own task is only its relay: ending it stops the pages that follow the run, not the run
            run = job.run_task or (None if job.mirror else job.task)
            if job.status == JobStatus.RUNNING and run is not None:
                logger.warning("[BACKGROUND_JOB] Force-cancelling the run of %s", request_id)
                run.cancel()

        return cancelled or bool(stopped)

    def _stopped_with(self, request_id: str, job: Optional[BackgroundJob]) -> list[str]:
        """The ids a stop of ``request_id`` is noted under: its own while it has a run -- a job, a request registered
        for a run about to begin -- or had one that left work behind; else those at work in its tree. None for an id
        nobody has: a note stays, and speaks for every later run whose id extends it."""
        at_work = runs_at_work(request_id)
        if job is not None or request_id in request_user_map or (at_work and request_id in self._jobs):
            return [request_id]
        return at_work

    async def cancel_session(self, session_id: str) -> list[str]:
        """Cancel every run of ``session_id`` in this process that has not answered yet -- its background jobs, and
        the requests an agent runs for it inline (a /run with files is no job) -- and return their request ids.

        For a deleted session: those runs would answer for nothing, since the session manager writes a deleted
        session no more. A run past its answer is not cancelled: it only finishes, and a cancel would take its
        background sub-agents along (their cancellation tokens share the run's id as a prefix) -- as the chat
        spares it when the viewer leaves. Graceful cancels only, so the delete answers at once; each run ends at
        its next step.
        """
        async with self._lock:
            request_ids = {
                job.request_id for job in self._jobs.values()
                if job.status == JobStatus.RUNNING and not job.answered
                and session_id in (job.session_id, job.actual_session_id)
            }
        for server in self._agent_servers():
            try:
                active = server._request_manager.get_active_requests()
            except Exception:  # an agent without a request manager runs nothing here
                continue
            request_ids.update(
                request_id for request_id in active
                if server._session_tracker.get_session_for_request(request_id) == session_id
            )
        for request_id in request_ids:
            await self.cancel_job(request_id)
        return sorted(request_ids)

    def _agent_servers(self) -> Iterator[Any]:
        """The Agent servers of this process: every registered one, then the default agent. A registry that cannot
        list, or a server that cannot be fetched, is left out."""
        from agent_system.servers.agent.server import Agent   # here: the servers import the services

        try:
            names = self._agent_registry.list() if self._agent_registry is not None else []
        except Exception:
            names = []
        for name in names:
            try:
                server = self._agent_registry.get(name)
            except Exception:
                continue
            if isinstance(server, Agent):
                yield server
        if self._default_agent is not None:
            yield self._default_agent

    async def is_request_active_anywhere(self, request_id: str) -> bool:
        """Whether a run goes on under the id in this process: as a job, or at any of its agents. A job queue takes
        "unknown" for a run that is gone and starts it a second time."""
        job = self._jobs.get(request_id)
        return (job is not None and job.status == JobStatus.RUNNING) or self.agent_running(request_id) is not None

    def agent_running(self, request_id: str) -> Any:
        """The Agent server of this process that runs ``request_id`` now, or None. For a run no job names
        the agent of -- a /run with files streams inline: a message appended to it has to reach that agent."""
        for server in self._agent_servers():
            try:
                if request_id in server._request_manager.get_active_requests():
                    return server
            except Exception:  # an agent without a request manager runs nothing here
                continue
        return None

    async def active_sessions(self) -> dict[str, dict[str, Any]]:
        """Which sessions this process is running right now: session_id -> info. Not filtered by who may see them:
        that is the caller's.

        From the jobs, each under both names of its session -- by ``session_id`` alone a session its run made looks
        idle for the whole first turn -- and from the agent servers' session locks: a ``/run`` with files is no job,
        nor is a sub-agent's run. Such an entry's ``user_id`` comes from the session's metadata and is None where the
        run named no user. A job's entry wins.
        """
        from agent_system.servers.agent.components.status_forwarding import said_by

        async with self._lock:
            running = [job for job in self._jobs.values() if job.status == JobStatus.RUNNING]
        active: dict[str, dict[str, Any]] = {}
        for server in self._agent_servers():
            tracker = getattr(server, "_session_tracker", None)
            try:
                owners = tracker.active_sessions()
            except Exception as err:  # one agent must not cost the others their runs
                logger.debug("[ACTIVE_SESSIONS] %s has no readable session tracker: %s",
                             getattr(server, "name", server), err, exc_info=True)
                continue
            for session_id, request_id in owners.items():
                if session_id:
                    meta = tracker.get_session_metadata(session_id) or {}
                    # A sub-agent's run is no job; what it says is kept to be followed all the same (RunSaid)
                    said = said_by(request_id)
                    active[session_id] = {
                        "request_id": request_id,
                        "agent_name": getattr(server, "name", None),
                        "user_id": meta.get("user_id"),
                        "attachable": said is not None and not said.ended,
                        "answered": False,
                    }
        for job in running:
            for session_id in (job.session_id, job.actual_session_id):
                if session_id:
                    active[session_id] = {
                        "request_id": job.request_id,
                        "agent_name": job.agent_name,
                        "user_id": job.user_id,
                        # /events finds it by its id and streams its buffer
                        "attachable": True,
                        # Past its answer, only finishing: whoever cancels from this has to spare it, as
                        # ``cancel_session`` does -- a cancel takes its background sub-agents along.
                        "answered": job.answered,
                    }
        return active

    def running_jobs_of(self, session_id: str) -> list[BackgroundJob]:
        """The jobs still running *session_id*, under either of its names (as ``active_sessions`` reads them).

        Without the lock, a snapshot: for a run's last cleanup, which cannot wait for it. A job's end
        is its task's end, after its status says so -- what waits for that (``job.task``) sees a job
        that no reader counts as running any more.
        """
        return [job for job in list(self._jobs.values())
                if job.status == JobStatus.RUNNING and session_id in (job.session_id, job.actual_session_id)]

    async def get_all_jobs(self, include_completed: bool = False) -> list[dict[str, Any]]:
        """The running jobs as dicts, with ``include_completed`` the ended ones too."""
        async with self._lock:
            jobs = []
            for job in self._jobs.values():
                if not include_completed and job.status != JobStatus.RUNNING:
                    continue
                jobs.append({
                    "request_id": job.request_id,
                    "user_id": job.user_id,
                    "agent_name": job.agent_name,
                    "session_id": job.session_id,
                    "status": job.status.value,
                    "created_at": job.created_at,
                    "completed_at": job.completed_at,
                    "error": job.error_message,
                    "sse_clients": job.sse_client_count,
                    "events_buffered": len(job.events),
                })
            return jobs
    
    def unread_for(self, request_id: str) -> Optional[float]:
        """Seconds no stream has read the job ``request_id`` (0.0 while one does);
        None when there is no such job (a run streamed inline, as POST /run with
        files is: it is read for as long as it runs)."""
        job = self._jobs.get(request_id)
        if job is None:
            return None
        if job.unread_since is None:   # cleared by every reader that comes
            return 0.0
        return time.monotonic() - job.unread_since


_background_job_manager: Optional[BackgroundJobManager] = None


def get_background_job_manager() -> BackgroundJobManager:
    """The process's one job manager, made at the first call. To be called on the event loop's thread: nothing here
    is locked."""
    global _background_job_manager
    if _background_job_manager is None:
        _background_job_manager = BackgroundJobManager()
        turn_runs.keep_jobs(_background_job_manager)   # a turn told as a run asks it who reads it, and stops by it
    return _background_job_manager


def reset_background_job_manager() -> None:
    """Forget the manager, for tests: the next get makes a new one."""
    global _background_job_manager
    _background_job_manager = None
    turn_runs.keep_jobs(None)
