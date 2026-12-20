"""Background sub-agent job execution, terminal-state recording, retention, and archival."""

from __future__ import annotations

import asyncio
import functools
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Optional

from agent_system.utils.id import short_id
from agent_system.utils.params import as_bool

from . import constants
from .common import _outcome_status, _ran_on, _register_request_user

if TYPE_CHECKING:
    from plugins.sub_agent_manager.manager import SubAgentManager

    from .server import SubAgentManagerServer

logger = logging.getLogger(__name__)


async def _ringing_over(job: dict[str, Any], bell: Callable[[], Awaitable[None]]) -> None:
    """Ring the bell of a job's ending with the job marked as rung for, so the retention leaves
    it alone meanwhile (`_drop_expired_endings`)."""
    job["_ringing"] = True
    try:
        await bell()
    finally:
        job["_ringing"] = False


class AsyncJobs:
    """Background task lifecycle: execution, finish/persist, retention sweep, and caller archive."""

    async def _archive_job(self: SubAgentManagerServer, instance_id: str) -> None:
        """What the caller's own `delete` does to the instance's background job: the caller is
        awake and done with it. A finished job goes -- nobody comes back for its entry. A running
        one keeps it, for its task handle is what a cancel needs, and is marked as called off by
        the caller, the same as a cancel of its own: its ending rings nobody, and goes once stored.

        An archiving that makes room at a limit (`auto_archive_on_limit`) changes nothing about the
        job. It happens behind the caller's back, which may be asleep over that very ending: it
        dropped a finished job's entry, which could then no longer say the ending is unread, and
        the ringing stopped; and a running one's at its ending, ringing without a guard. A poll
        finds an archived instance still, and a woken caller takes the entry (`_wake_parent`).
        """
        async with self._async_jobs_lock:
            job = self._async_jobs.get(instance_id)
            if job is None:
                return
            if job.get("status") in ("completed", "failed", "cancelled"):
                del self._async_jobs[instance_id]
            else:
                job["_ended_by_caller"] = True

    async def _finish_job(
        self: SubAgentManagerServer,
        instance_id: str,
        params: dict[str, Any],
        job_status: str,
        *,
        stored: dict[str, Any],
        manager: Optional[SubAgentManager] = None,
        drop_task: bool = False,
        **fields: Any,
    ) -> Optional[Callable[[], Awaitable[None]]]:
        """How a background job ends -- one place, whichever of the three ways led here: the run
        came back, the task was cancelled from outside, or it raised.

        It records the ending and hands back the bell for the session that asked to be woken, or
        None: rung by the caller once the ending is recorded, outside whatever turns a cancel into
        an ending (`_execute_async_job`). Rung in here, a cancel while it rang -- a shutdown takes
        minutes of it while the caller's session is held -- was recorded as a second ending:
        "cancelled" stored over a finished job, and rung again.

        Each has to leave the same two traces, because two readers ask different sources. A poll
        while this process lives reads the job in memory; a poll after a restart reads the stored
        metadata of the sub-session, and a status that stays "active" there sends a coordinator
        into a polling loop over a job that nobody runs any more.

        The job is kept, marked `_awaiting_poll`, until a poll has read its ending, or the caller
        was woken into a process of its own (`_wake_parent`) -- dropping it here would send a
        `wait` running meanwhile to the stored state, which may still say active. One the caller
        called off itself goes once that state is written: nobody reads it later.
        `stored` is what the sub-session's metadata records; the ways differ in that, so each
        caller says it.
        """
        # Memory first, and before anything is awaited: this also runs while the task is being
        # cancelled, where an await can be cut short. A job left saying "running" in memory is
        # answered "running" for good -- the polling loop this method exists to end.
        # The cost is a window: between here and the stored write below, a poll reads the ending
        # and takes the job away, and a second one in the same window falls back to metadata that
        # still says active and reads as completed. It closes itself when the write lands.
        ended_by_caller = False
        try:
            async with self._async_jobs_lock:
                job = self._async_jobs.get(instance_id)
                if job is not None:
                    # Said by the caller's own `cancel` or `delete`, under THIS lock, before the task
                    # unwinds into here. Read as a mark and not inferred from the status: a status is
                    # terminal here too when an earlier call of this method was cut short by a cancel
                    # from elsewhere -- and that caller is asleep, and waits for its bell.
                    ended_by_caller = bool(job.get("_ended_by_caller"))
                if job is not None:
                    job.update(status=job_status, completed_at=datetime.now(UTC).isoformat(),
                               _awaiting_poll=True, _ended_at=time.monotonic(), **fields)
                    if drop_task:
                        # a task ended by CancelledError keeps it, and with it every frame of the run
                        job["task_handle"] = None
                self._drop_expired_endings()

            parent_session_id = params.get("_session_id")
            # Whoever reads this ending may run in another process -- a caller woken into a run of its
            # own -- where this entry says nothing. So the stored ending says it is unread, until a
            # reader of the stored state hands it over (`_hand_over`); the bell asks that too.
            rings = bool(as_bool(params.get("wake_when_done")) and parent_session_id and not ended_by_caller
                         and job is not None)
            written = False
            # A run still going that holds the instance owns what the sub-session's metadata says:
            # a continue that took the slot before this job's run began, which then fails as
            # already running. Its "failed" stored over that run, and `list` dropped the running one.
            holder = self._slot_holder(instance_id)
            superseded = holder is not None and holder is not asyncio.current_task()
            try:
                if parent_session_id and not superseded:
                    if manager is None:
                        registry = self._extract_registry(params)
                        manager = self._get_manager(self._extract_session_service(params), registry)
                    written = await manager.update_sub_session_metadata(
                        parent_session_id=parent_session_id,
                        sub_session_id=instance_id,
                        **stored,
                        **({"ending_unread": True} if rings else {}),
                    ) is not False
            except Exception as persist_error:
                logger.warning(f"Failed to persist {job_status} status for {instance_id}: {persist_error}")

            if job is not None and written:
                # A poll can answer from the stored state now: the retention may let the entry go.
                job["_stored"] = True

            if ended_by_caller and job is not None and written:
                # Called off by the caller, awake: it knows how this ended and is not coming back
                # to read it, so an entry held for that read would stay for the life of the process.
                # Dropped only once the ending is stored -- a poll or wait meanwhile finds it there,
                # not a status that still says active; unstored (failed, or left to the run going after
                # this one), the entry stays.
                async with self._async_jobs_lock:
                    self._async_jobs.pop(instance_id, None)

            logger.info(f"Async execution finished for {instance_id} ({job_status})"
                        + ("" if instance_id not in self._async_jobs else ", awaiting result poll"))
        finally:
            # The RUN is over here, on every path that reaches this method, so the slot it held
            # goes now -- before the bell, not after it: the ringing that follows (in
            # `_execute_async_job`, once this has returned it) can last minutes, and
            # held that long the instance answers "already running" to the `continue` the woken
            # caller makes, and `list` reports a run that ended long ago. Here and nowhere else:
            # released again after the bell, it took the slot of the run that continue started.
            # And `_release_slot` leaves a slot another run holds alone.
            # And in a finally: an ending cut short (a second cancel) kept the slot for good.
            # before the slot goes: a continue after it binds its own job (_stop_with_caller). Kept while
            # background work below it runs on: a cancel of the caller still reaches that.
            from agent_system.core.cancellation import get_cancellation_manager
            cancellation = get_cancellation_manager()
            if params.get("_session_id") and not cancellation.has_session_work(instance_id):
                cancellation.drop_session_cancel(params["_session_id"], f"{self.name}:{instance_id}")
            async with self._running_lock:
                self._release_slot(instance_id)

        # Whatever the ending was: the session that asked to be woken is waiting for this one,
        # and a job that failed leaves it waiting just as a job that finished does.
        #
        # Unless the caller is demonstrably not waiting, and the job entry as it stood when the
        # task unwound says so in two ways:
        #   * the caller CALLED IT OFF -- a `cancel` or a `delete` of its own marked it, awake, in
        #     a turn of its own;
        #   * it is GONE -- a poll, a wait, a `continue` or a delete of a finished job took it, and
        #     each of those is a caller awake and handling the ending itself.
        # Ringing anyway is not free even once: the marker a ring leaves behind turns into a whole
        # woken run when the caller's turn ends.
        if rings and parent_session_id and job is not None:  # `rings` says job is not None; mypy does not see it
            return functools.partial(_ringing_over, job, functools.partial(
                self._wake_parent, instance_id, parent_session_id, manager, params, stored=written))
        return None

    def _drop_expired_endings(self: SubAgentManagerServer) -> None:
        """Let go of the endings nobody took: a stored one after FINISHED_JOB_RETENTION_SECONDS,
        one that could not be stored after UNSTORED_JOB_RETENTION_SECONDS. Called with
        `_async_jobs_lock` held whenever a job ends -- the only thing that leaves an ending here,
        so what is kept is bounded by the jobs of the retention.

        Never one whose bell is still ringing: the ringing stops once the entry is gone
        (`_ending_is_unread`), and the caller would sleep over its job.
        """
        now = time.monotonic()
        expired = []
        for instance_id, job in self._async_jobs.items():
            if job.get("status") not in ("completed", "failed", "cancelled") or job.get("_ringing"):
                continue
            # An ending that did not come through `_finish_job` -- a cancel whose task never
            # started -- has no time of its own: it ages from the first time it is seen here.
            ended_at = job.setdefault("_ended_at", now)
            keep = constants.FINISHED_JOB_RETENTION_SECONDS if job.get("_stored") else constants.UNSTORED_JOB_RETENTION_SECONDS
            if now - ended_at > keep:
                expired.append(instance_id)
        for instance_id in expired:
            del self._async_jobs[instance_id]
        if expired:
            logger.debug(f"Dropped {len(expired)} background job ending(s) nobody took: {expired}")

    async def _execute_async_job(
        self: SubAgentManagerServer,
        instance_id: str,
        params: dict[str, Any],
        agent_name: str,
        task: str,
        model_tier: Optional[str],
        tool_bindings: Optional[dict[str, Any]] = None,
    ) -> None:
        """Execute sub-agent in background and update job status.

        Args:
            instance_id: The sub_session_id (already created by caller)
            params: Full params dict with injected dependencies
            agent_name: Agent type name
            task: Task description
            model_tier: The tier asked for, None for the agent's own
        """
        opening: Any = constants._NOT_PREPARED   # the session's last opening once the run is prepared
        try:
            # Get dependencies
            registry = self._extract_registry(params)
            session_service = self._extract_session_service(params)
            manager = self._get_manager(session_service, registry)
            parent_session_id = params["_session_id"]

            logger.info(f"Async execution started for {instance_id}")

            # Mark as running (prevent concurrent execution)
            async with self._running_lock:
                if instance_id in self._running_agents:
                    raise ValueError(f"Sub-agent '{instance_id}' is already running")
                self._take_slot(instance_id)

            # Get agent and execute
            agent = registry.get(agent_name)
            if not agent:
                raise ValueError(f"Agent '{agent_name}' not found in registry")

            user_id = await self._prepare_agent(
                agent, manager, session_service, params,
                parent_session_id=parent_session_id, instance_id=instance_id,
                agent_name=agent_name,
            )
            opening = agent._session_tracker.last_opened(instance_id)

            # Execute (collect final result)
            parent_request_id = params.get("_request_id")
            sub_request_id = f"{parent_request_id}_async_{short_id(6)}" if parent_request_id else f"async_{short_id()}"
            if instance_id in self._async_jobs:  # cancel reaches the job's tool calls and sub-agents by it
                self._async_jobs[instance_id]["request_id"] = sub_request_id

            # Register sub-request user mapping for admin dashboard
            _register_request_user(sub_request_id, user_id)

            run: dict[str, Any] = {}  # what the run's error event said (_consume_run)
            result_text = await self._consume_run(
                agent, manager,
                parent_session_id=parent_session_id, instance_id=instance_id,
                task=task, request_id=sub_request_id,
                model_tier=model_tier, run=run, tool_bindings=tool_bindings,
            )
            refused = self._refusal_of(run)  # refused before it started: nothing to save, the job says why

            # Save session
            if refused is None:
                llm_profile = agent.agent_config.default_llm_profile
                saved = await session_service.save_session(
                    agent=agent,
                    user_id=user_id,
                    session_id=instance_id,
                    agent_name=agent_name,
                    llm_profile=llm_profile,
                    was_new_session=True,
                    after_run=True,
                )
                self._let_go_of_history(agent, instance_id, opening, saved)
            else:   # refused before it started: nothing to save, and nothing of it to keep
                self._let_go_of_history(agent, instance_id, opening, True)

            # A run whose ANSWER is "Error: ..."/"Cancelled: ..." did not
            # complete -- it aborted and handed the transport's complaint
            # back as content. Only an exception marked such a job failed
            # until now, so `wait_all` counted it under "Completed: N,
            # Failed: 0" and a fan-out of dead reviewers read as a clean
            # one. The job status uses the vocabulary it already has.
            outcome = _outcome_status(result_text)
            job_status = constants._ABORTED_AS.get(outcome, "completed")

            # Update metadata: a finished-but-aborted run is not active any
            # more, the same way the two paths below record it.
            # What a reader of the stored state gets -- a woken caller in its own process; it
            # answered "Sub-agent failed" without it -- and the first poll or wait, which reads
            # the job: it answered error null. Cut, for it goes into the parent's session file:
            # the whole answer is in the transcript (`info`).
            failure = ({} if job_status == "completed"
                       else {"error": (refused or {}).get("error") or result_text[:2000]})
            bell = await self._finish_job(
                instance_id, params, job_status, manager=manager,
                stored={"last_used": datetime.now(UTC).isoformat(),
                        "status": "active" if job_status == "completed" else job_status,
                        **failure,
                        # a refusal before the run says which there too: a later poll or wait reads it
                        **({"error_type": refused["error_type"]} if refused else {})},
                outcome=outcome, result=result_text, **_ran_on(run), **{**(refused or {}), **failure},
            )

        except asyncio.CancelledError:
            # Job was cancelled (e.g., parent agent interrupted). Persisting it is what keeps a
            # coordinator from polling a job nobody runs any more after a restart.
            bell = await self._finish_job(
                instance_id, params, "cancelled", drop_task=True,
                stored={"status": "cancelled", "completed_at": datetime.now(UTC).isoformat()},
            )
            try:
                if opening is not constants._NOT_PREPARED:   # after the ending is recorded, before the bell: woken elsewhere,
                    # a caller that goes on with the instance finds it saved, not saved over afterwards
                    await self._let_go_after_abort(agent, session_service, user_id, instance_id, agent_name,
                                                   opening)
            finally:
                if bell is not None:
                    await bell()
            raise

        except Exception as e:
            logger.exception(f"Async execution failed for {instance_id}: {e}")
            bell = await self._finish_job(
                instance_id, params, "failed", error=str(e),
                stored={"status": "failed", "completed_at": datetime.now(UTC).isoformat(),
                        "error": str(e)},
            )
            try:
                if opening is not constants._NOT_PREPARED:   # after the ending is recorded, before the bell (as above)
                    await self._let_go_after_abort(agent, session_service, user_id, instance_id, agent_name,
                                                   opening)
            except BaseException:
                if bell is not None:   # a cancel in the save: the bell rings all the same
                    await bell()
                raise

        # Out here, once the ending is recorded: a cancel while this rings is no ending of the job.
        if bell is not None:
            await bell()
