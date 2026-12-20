"""Async sub-agent job coordination: poll, wait, wait_all, and cancel."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Optional

from agent_system.llm import network_state, room_waits
from agent_system.servers.agent.components.session_tree import written_above

from . import constants, transcript
from .common import NEVER_BEGAN, WAITS_FOR_ITS_TURN, _count_reads, _left_mid_run, _without_status

#: What a wait answers when the person wrote to the conversation it held up (`_handle_wait`).
WROTE_WHILE_WAITING = ("The user wrote to this conversation while you waited; their message follows. The "
                       "sub-agent goes on in the background -- wait for it again or poll it once you have "
                       "answered them.")

if TYPE_CHECKING:
    from .server import SubAgentManagerServer

logger = logging.getLogger(__name__)


def _job_answer(job: dict[str, Any]) -> dict[str, Any]:
    """A background job as a poll or a wait hands it out: without the task handle (not
    serializable) and without our bookkeeping, every key of which starts with "_". An answer its
    sub-agent wrote after reading outside content is counted for the run it is handed to
    (_background_job): the call answers marked."""
    if job.get("result") and job.get("_reads") is not None:
        _count_reads(job["_reads"].sources)
    return {k: v for k, v in job.items() if k != "task_handle" and not k.startswith("_")}


class JobCoordination:
    """Poll, wait, wait_all, and cancel handlers for running sub-agents."""

    async def _poll_async_job(
        self: SubAgentManagerServer, instance_id: str, params: dict[str, Any], status: Any,
    ) -> Optional[dict[str, Any]]:
        """Check in-memory ``_async_jobs`` for ``instance_id``; returns ``None`` if untracked."""
        async with self._async_jobs_lock:
            if instance_id not in self._async_jobs:
                return None
            job = self._async_jobs[instance_id].copy()
            # Ownership check: _async_jobs is a process-wide singleton dict
            # keyed by guessable instance_id. Without this guard any
            # session could poll another user's in-flight sub-agent and
            # read its full result. Mirrors the DB-path check at the
            # parent_link comparison used by continue/info/delete.
            caller_session = params.get("_session_id")
            job_parent = job.get("parent_session_id")
            if job_parent and job_parent != caller_session:
                if status:
                    await status.error(f"Poll: {instance_id} not found")
                return {"status": "error", "error": "Instance not found"}
            job_status = job.get("status")

            # If job is completed/failed/cancelled, remove from memory after returning
            # Subsequent polls will load from DB (which is fine)
            if job_status in ("completed", "failed", "cancelled"):
                self._async_jobs.pop(instance_id, None)
                logger.debug(f"Removed completed job {instance_id} from memory after poll")

            job = _job_answer(job)
            if status:
                # A failed or cancelled job is not an END: that phase
                # renders as a completed row.
                if job_status in ("failed", "cancelled"):
                    await status.error(f"Poll: {instance_id} {job_status}")
                else:
                    await status.end(f"Poll: {instance_id} status={job_status}")
            return job

    async def _poll_stored_session(
        self: SubAgentManagerServer, instance_id: str, params: dict[str, Any], status: Any,
    ) -> dict[str, Any]:
        """Fallback poll path when ``instance_id`` is not tracked in ``_async_jobs``."""
        try:
            registry = self._extract_registry(params)
            session_service = self._extract_session_service(params)
            manager = self._get_manager(session_service, registry)
            parent_session_id = params.get("_session_id")

            if not parent_session_id:
                if status:
                    await status.error(f"Poll: {instance_id} not found (no session context)")
                return {"status": "error", "error": "Instance not found in async tracking and no session context available"}

            # Check if sub-agent exists (only from this manager instance)
            sub_agents = await manager.list_sub_sessions(
                parent_session_id,
                include_completed=False,
                creator_plugin=self.name  # Only check sub-agents created by THIS instance
            )
            # Support both dict and Pydantic object access
            matching = [s for s in sub_agents if (s.get("instance_id") if isinstance(s, dict) else s.instance_id) == instance_id]
            was_archived = False

            if not matching:
                # An archived instance drops out of that listing -- `list_sub_sessions` keeps
                # active and interrupted ones. It is still a run of ours with an answer, and
                # the caller may not even know it was archived: making room at a limit happens
                # behind its back, to the oldest instance, running or not.
                archived = [
                    s for s in await manager.list_sub_sessions(
                        parent_session_id, include_completed=True, creator_plugin=self.name)
                    if (s.get("instance_id") if isinstance(s, dict) else s.instance_id) == instance_id
                    and (s.get("status") if isinstance(s, dict) else s.status) == "archived"
                ]
                matching = archived
                was_archived = bool(archived)

            if matching:
                # Sub-agent exists but not in async tracking - it's completed, UNLESS it is
                # still running: there are two ways to be running with no job here -- a
                # blocking run never has one, and a job lives in the process that started it,
                # while a coordinator is woken into a process of its own. Answering
                # "completed" then hands the caller a transcript that is still being written
                # as the result, and ends a wait on an answer that is not there yet.
                #
                # Both questions `list` asks before it calls a sub-agent dead: this process's
                # own runs, and the lock a run holds next to its session, which answers the
                # same in every process. The second alone would miss a blocking run of this
                # one wherever `session_presence` is off.
                sub_agent = matching[0]
                user_id = manager._extract_user_id(parent_session_id, params)
                if self.is_agent_running(instance_id) \
                        or await self._runs_in_another_process(instance_id, user_id):
                    if status:
                        await status.end(f"Poll: {instance_id} running")
                    return {
                        "instance_id": instance_id,
                        "status": "running",
                        "agent_type": (sub_agent.get("agent_type") if isinstance(sub_agent, dict)
                                       else sub_agent.agent_type),
                        # not "in another process": the same branch answers for a blocking run
                        # of this one, which never has a job here either
                        "message": ("Archived while it runs; its ending is still to come"
                                    if was_archived else
                                    "Still running; its ending is still to come"),
                    }
                stored = sub_agent if isinstance(sub_agent, dict) else {}
                if stored.get("status") == "interrupted" or _left_mid_run(stored):
                    # `_shown_status`'s rule: an activity nobody holds was left by a process
                    # that died mid-run. Answered "completed", the caller took the transcript
                    # of a run nobody finished for its answer, while `list` called the same
                    # instance interrupted.
                    if status:
                        await status.error(f"Poll: {instance_id} interrupted")
                    return {
                        "instance_id": instance_id,
                        "status": "interrupted",
                        "agent_type": stored.get("agent_type"),
                        "error": (
                            NEVER_BEGAN if (stored.get("current_activity") == WAITS_FOR_ITS_TURN
                                            or stored.get("error") == NEVER_BEGAN) else
                            "Its run was cut off: the process running it ended before the "
                            "run did. Read how far it got with 'info', or 'continue' it."),
                    }
                if stored.get("ending_unread"):
                    await self._hand_over(manager, parent_session_id, instance_id)
                result = await transcript.stored_result(manager, user_id, instance_id)
                if status:
                    await status.end(f"Poll: {instance_id} completed")
                return {
                    "instance_id": instance_id,
                    "status": "completed",
                    "agent_type": sub_agent.get("agent_type") if isinstance(sub_agent, dict) else sub_agent.agent_type,
                    "started_at": sub_agent.get("created_at") if isinstance(sub_agent, dict) else (sub_agent.created_at.isoformat() if sub_agent.created_at else None),
                    "completed_at": sub_agent.get("last_used") if isinstance(sub_agent, dict) else sub_agent.last_used,
                    "result": result or "Sub-agent execution completed (session persisted)",
                    "message": "Use 'info' operation to see conversation history"
                }

            # Not among the active ones -- but a run that ABORTED persisted
            # a terminal status, and list_sub_sessions keeps only
            # active/interrupted. Without this second look such a poll
            # answers "not found", which reads like an instance that never
            # existed. Everything else keeps its old answer: the lookup
            # widens only for the two statuses that mean "it ran and
            # failed".
            aborted = [
                s for s in await manager.list_sub_sessions(
                    parent_session_id, include_completed=True,
                    creator_plugin=self.name)
                if (s.get("instance_id") if isinstance(s, dict) else s.instance_id) == instance_id
                and (s.get("status") if isinstance(s, dict) else s.status) in ("failed", "cancelled")
            ]
            if aborted:
                sub_agent = aborted[0]
                job_status = sub_agent.get("status") if isinstance(sub_agent, dict) else sub_agent.status
                if isinstance(sub_agent, dict) and sub_agent.get("ending_unread"):
                    await self._hand_over(manager, parent_session_id, instance_id)
                # Its "error" can be the sub-agent's own answer ("Error: ..." makes a run failed): counted as
                # the answer is, when it is the transcript's last one -- not a cancel's or an exception's text.
                said = sub_agent.get("error") if isinstance(sub_agent, dict) else getattr(sub_agent, "error", None)
                if said:
                    await transcript.stored_result(
                        manager, manager._extract_user_id(parent_session_id, params), instance_id, said)
                if status:
                    await status.error(f"Poll: {instance_id} {job_status}")
                error_type = (sub_agent.get("error_type") if isinstance(sub_agent, dict)
                              else getattr(sub_agent, "error_type", None))
                return {
                    "instance_id": instance_id,
                    "status": job_status,
                    "agent_type": sub_agent.get("agent_type") if isinstance(sub_agent, dict) else sub_agent.agent_type,
                    "error": (sub_agent.get("error") if isinstance(sub_agent, dict)
                              else getattr(sub_agent, "error", None)) or f"Sub-agent {job_status}",
                    **({"error_type": error_type} if error_type else {}),  # a refusal before the run
                    "message": "Use 'info' operation to see conversation history",
                }

            if status:
                await status.error(f"Poll: {instance_id} not found")
            return {"status": "error", "error": f"Instance '{instance_id}' not found"}
        except RuntimeError:
            # No registry available - can only check async tracking (already done above)
            if status:
                await status.error(f"Poll: {instance_id} not found in async tracking")
            return {"status": "error", "error": f"Instance '{instance_id}' not found in async tracking"}

    async def _handle_poll(self: SubAgentManagerServer, params: dict[str, Any]) -> dict[str, Any]:
        """Handle 'poll' - check status of running sub-agent without blocking."""
        status = params.get("_status") if params else None

        if not params:
            if status:
                await status.error("Poll: params is None")
            return {"status": "error", "error": "Invalid parameters (None)"}

        try:
            instance_id = params.get("instance_id")
            if not instance_id:
                if status:
                    await status.error("Poll: 'instance_id' is required")
                return {"status": "error", "error": "Missing required parameter: 'instance_id'"}

            tracked = await self._poll_async_job(instance_id, params, status)
            if tracked is not None:
                return tracked
            return await self._poll_stored_session(instance_id, params, status)

        except KeyError as e:
            logger.error(f"Missing parameter in poll: {e}")
            if status:
                await status.error(f"Poll: Missing parameter {e}")
            return {"status": "error", "error": f"Missing required parameter: {e}"}
        except Exception as e:
            logger.exception(f"Unexpected error in poll: {e}")
            if status:
                await status.error(f"Poll error: {e}")
            return {"status": "error", "error": str(e)}

    async def _handle_wait(self: SubAgentManagerServer, params: dict[str, Any]) -> dict[str, Any]:
        """Handle 'wait' - poll instance until completed or timeout."""
        status_ctx = params.get("_status") if params else None

        if not params:
            if status_ctx:
                await status_ctx.error("Wait: params is None")
            return {"status": "error", "error": "Invalid parameters (None)"}

        try:
            instance_id = params.get("instance_id")
            if not instance_id:
                if status_ctx:
                    await status_ctx.error("Wait: 'instance_id' is required")
                return {"status": "error", "error": "Missing required parameter: 'instance_id'"}

            timeout = self.default_wait_timeout  # Use configured timeout only

            if status_ctx:
                await status_ctx.progress(f"Waiting for {instance_id}...")

            # Check if async execution is tracked
            async with self._async_jobs_lock:
                is_async = instance_id in self._async_jobs

            if not is_async:
                # Not in async jobs - check DB immediately (may already be completed)
                # Silent poll: sharing the scope let the inner poll close it,
                # so wait's own verdict below never reached the status stream.
                poll_result = await self._handle_poll(_without_status(params))
                if poll_result.get("status") == "completed":
                    if status_ctx:
                        # No result size here: on this branch `_handle_poll` reaches the stored
                        # path, whose `result` is the run's own words when its transcript had
                        # any and the fixed "…(session persisted)" sentence when it had none.
                        # A size would therefore measure the answer sometimes and a constant
                        # the rest of the time, and the two are not told apart here.
                        await status_ctx.end(
                            f"Instance {instance_id} already completed "
                            f"({poll_result.get('agent_type', 'unknown type')})")
                    return poll_result
                elif poll_result.get("status") == "error":
                    if status_ctx:
                        await status_ctx.error(f"Instance {instance_id} not found")
                    return poll_result

            # Async execution in progress - poll until done
            start_time = asyncio.get_event_loop().time()
            # Two turns of this loop cost very different things. With a job here it is a dict
            # lookup under a lock; without one it is the parent's session file, re-parsed whenever
            # a sub-agent wrote its activity since -- which a running one does all the time. Half a
            # second of THAT is four thousand reads over a forty-minute run, once per waiter of a
            # wait_all, so the turn without a job backs off instead.
            db_pause = 0.5

            while True:
                # Check status -- on a copy: _handle_poll below takes the same lock, and an asyncio
                # lock held across that call hung every job of this manager (a cancelled job is gone)
                async with self._async_jobs_lock:
                    job = self._async_jobs.get(instance_id)
                    job = None if job is None else job.copy()
                if job is None:
                    # Async tracking lost - check DB (silent, see above)
                    poll_result = await self._handle_poll(_without_status(params))
                    poll_status = poll_result.get("status")
                    if poll_status not in ["running", "pending"]:
                        # Every other answer a poll gives is an ending and is the poll's to word:
                        # "completed", the two aborted ones, and the error that says an instance
                        # is not there. Say it ourselves though -- the inner poll is silent here,
                        # and the scope default would drop the instance id.
                        if status_ctx and poll_status == "completed":
                            await status_ctx.end(f"Instance {instance_id} completed")
                        elif status_ctx and poll_status != "error":  # "error" the scope reports itself
                            await status_ctx.error(f"Instance {instance_id} {poll_status}")
                        return poll_result
                    # It runs, with no job of ours to watch: in the process that started it, or on
                    # past an archiving. Waiting is what was asked for, so the wait goes on and the
                    # timeout below is what ends it. This is where a wait used to answer
                    # "disappeared during wait" about a sub-agent that was working.
                    pause, db_pause = db_pause, min(db_pause * 2, constants.WAIT_DB_POLL_MAX)
                else:
                    pause = 0.5
                    # Ownership check (see _handle_poll): the shared singleton
                    # _async_jobs is keyed by guessable instance_id; without this
                    # a session could wait on and read another user's sub-agent.
                    caller_session = params.get("_session_id")
                    job_parent = job.get("parent_session_id")
                    if job_parent and job_parent != caller_session:
                        if status_ctx:
                            await status_ctx.error(f"Instance {instance_id} not found")
                        return {"status": "error", "error": "Instance not found"}
                    job_status = job["status"]

                    if job_status in ["completed", "failed", "cancelled"]:
                        # The ending has been read, so the job may go -- the rule poll has always
                        # followed. Without it a job waited on but never polled kept its whole
                        # result text for the life of the process, and nothing else takes it out:
                        # only a continue of the same instance does, and the usual shape is
                        # create + wait_all + delete.
                        async with self._async_jobs_lock:
                            self._async_jobs.pop(instance_id, None)
                        job = _job_answer(job)

                        if status_ctx:
                            if job_status == "completed":
                                await status_ctx.end(f"Instance {instance_id} completed")
                            else:
                                await status_ctx.error(f"Instance {instance_id} {job_status}")

                        return job

                # The person wrote to the conversation this wait holds up: answered now, the run going on in
                # the background, so the caller reads the message instead of waiting the run out first --
                # up to default_wait_timeout. Its ending is taken by a wait or poll later, as always.
                if written_above(params.get("_request_id")):
                    if status_ctx:
                        await status_ctx.end(f"Stopped waiting for {instance_id}: the user wrote")
                    return {"instance_id": instance_id, "status": "running", "message": WROTE_WHILE_WAITING}

                # Check timeout -- not while the process sees the network gone: the sub-agent then
                # only waits for it (llm/network_state.py), and an answer of "timeout" would read
                # as its failure to the caller, who starts it again or gives up. No bound of its own:
                # the evidence ends with the runs that give it, each of which stops waiting within
                # LONGEST_OUTAGE_S and its budget -- a bound here could end the wait before them.
                # Nor does the time a sub-agent's model call only waits for room on the machine count (a coding
                # CLI short of memory, llm/room_waits.py): its run goes on once there is -- the clock stands
                # meanwhile, or the first poll after a long wait answered "timeout" for a run just begun.
                elapsed = asyncio.get_event_loop().time() - start_time
                if elapsed > timeout and not network_state.network_down():
                    if status_ctx:
                        await status_ctx.error(f"Timeout waiting for {instance_id} ({elapsed:.1f}s)")
                    return {
                        "status": "error",
                        "error": f"Timeout waiting for instance '{instance_id}' (waited {elapsed:.1f}s)"
                    }

                # Wait before next poll -- not counted while the run waits for room (see above)
                job_request = str((job or {}).get("request_id") or "")
                standing = room_waits.waiting_in(job_request)
                await asyncio.sleep(pause)
                if standing or room_waits.waiting_in(job_request):
                    start_time += pause

        except Exception as e:
            logger.exception(f"Error in wait: {e}")
            if status_ctx:
                await status_ctx.error(f"Failed to wait for instance: {e}")
            return {"status": "error", "error": str(e)}

    async def _handle_wait_all(self: SubAgentManagerServer, params: dict[str, Any]) -> dict[str, Any]:
        """Handle 'wait_all' - wait for multiple sub-agents to complete."""
        status_ctx = params.get("_status") if params else None

        if not params:
            if status_ctx:
                await status_ctx.error("Wait_all: params is None")
            return {"status": "error", "error": "Invalid parameters (None)"}

        try:
            instance_ids = params.get("instance_ids")
            if not instance_ids:
                if status_ctx:
                    await status_ctx.error("Wait_all: 'instance_ids' is required")
                return {"status": "error", "error": "Missing required parameter: 'instance_ids'"}
            if not isinstance(instance_ids, list):
                # No status.error here: the returned error IS the message, and
                # call_with_status publishes it for any error result the
                # handler did not report itself. A second call would only
                # duplicate the text (mutation-checked: removing it keeps the
                # test green, so it carried nothing).
                return {"status": "error",
                        "error": f"Wait_all: 'instance_ids' must be a list "
                                 f"(got {type(instance_ids).__name__})"}

            if status_ctx:
                await status_ctx.progress(f"Waiting for {len(instance_ids)} instances...")

            # Waiting twice for the same instance is waiting once, and the two waits would race
            # for its job: the loser finds it taken and answers from the stored state, without the
            # result. Deduplicated in order, as delete does it.
            instance_ids = list(dict.fromkeys(instance_ids))

            # Each wait gets the call's own params, minus the status scope this handler owns: a
            # rebuilt dict used to drop _user_id (so a lookup below fell back to scanning the
            # session directories), _request_id and the cancellation token.
            wait_tasks = [
                self._handle_wait({**_without_status(params), "instance_id": iid})
                for iid in instance_ids
            ]

            results = await asyncio.gather(*wait_tasks, return_exceptions=True)

            formatted_results: list[dict[str, Any]] = []
            for i, result in enumerate(results):
                if isinstance(result, BaseException):
                    formatted_results.append({
                        "instance_id": instance_ids[i],
                        "status": "error",
                        "error": str(result)
                    })
                else:
                    formatted_results.append(result)

            completed = sum(1 for r in formatted_results if r.get("status") == "completed")
            # a cancelled job did not complete either: counted nowhere, the totals read cleaner than the run was
            failed = sum(1 for r in formatted_results
                         if r.get("status") in ["failed", "error", "cancelled", "interrupted"])

            if status_ctx:
                await status_ctx.end(f"Completed: {completed}, Failed: {failed} of {len(instance_ids)} instances")

            return {
                "results": formatted_results,
                "total": len(instance_ids),
                "completed": completed,
                "failed": failed
            }

        except Exception as e:
            logger.exception(f"Error in wait_all: {e}")
            if status_ctx:
                await status_ctx.error(f"Failed to wait for instances: {e}")
            return {"status": "error", "error": str(e)}

    async def _cancel_blocking_run(
        self: SubAgentManagerServer, instance_id: str, params: dict[str, Any], status_ctx: Any,
    ) -> Optional[dict[str, Any]]:
        """Stop an in-flight blocking run for ``instance_id``; returns ``None`` if none is active."""
        run = self._blocking_runs.get(instance_id)
        if run is None or run.get("background"):  # a continue(blocking=false): stopped as its job
            return None
        # ownership, as for an async job below -- a caller without a session owns no sub-agent
        if run["parent_session_id"] != params.get("_session_id"):
            if status_ctx:
                await status_ctx.error(f"Cancel: {instance_id} not found")
            return {"status": "error", "error": "Instance not found"}
        if run["request_id"] is None or run.get("queued"):
            run["early"] = True  # being prepared, or waiting for its turn: the run stops itself at its first event
        elif not await run["agent"].cancel_request(run["request_id"]):
            if status_ctx:
                await status_ctx.error(f"Cancel: {instance_id} is already ending its run")
            return {"status": "error", "error": f"Instance '{instance_id}' is already ending its run"}
        logger.info(f"Cancel requested for the blocking run of {instance_id} ({run['request_id']})")
        if status_ctx:
            await status_ctx.end(f"Cancel requested for {instance_id}")
        # Requested, not done: the agent stops at its next check (a model not streaming finishes its
        # answer first). The run's caller learns the outcome; the run saves its session either way.
        return {"instance_id": instance_id, "status": "cancelling",
                "message": "Cancel requested: the sub-agent stops at its next step; "
                           "an answer it is already writing may still arrive"}

    def _stop_with_caller(self: SubAgentManagerServer, instance_id: str, params: dict[str, Any]) -> None:
        """A cancel of any run of the caller's session stops this background job, in whatever turn (the request
        prefix reaches only the turn that started it) -- as the caller's own cancel: nobody is woken."""
        from agent_system.core.cancellation import get_cancellation_manager

        def stop() -> None:
            job = self._async_jobs.get(instance_id)
            if job is not None and job.get("status") in ("pending", "running"):
                # as _cancel_async_job: a cancel landing in _finish_job's lock would leave it "running"
                job.update(status="cancelled", completed_at=datetime.now(UTC).isoformat(), _ended_by_caller=True)
                if job.get("request_id"):
                    get_cancellation_manager().cancel_request(job["request_id"])
                job["task_handle"].cancel()
            # what it started in the background below it, running or ended (_finish_job keeps this bound)
            get_cancellation_manager().cancel_session(instance_id)

        if params.get("_session_id"):
            get_cancellation_manager().on_session_cancel(params["_session_id"], f"{self.name}:{instance_id}", stop)

    async def _cancel_async_job(
        self: SubAgentManagerServer, instance_id: str, params: dict[str, Any], status_ctx: Any,
    ) -> dict[str, Any]:
        """Cancel a tracked background job and persist its cancelled metadata."""
        async with self._async_jobs_lock:
            if instance_id not in self._async_jobs:
                if status_ctx:
                    await status_ctx.error(f"Cancel: {instance_id} not found or not running")
                return {"status": "error", "error": f"Instance '{instance_id}' not found or not running"}

            job = self._async_jobs[instance_id]
            task_handle = job.get("task_handle")
            parent_session_id = job.get("parent_session_id")

            # Ownership check (see _handle_poll): cancel is a control/write
            # operation on the shared singleton _async_jobs - without this a
            # session could kill (DoS) another user's in-flight sub-agent.
            caller_session = params.get("_session_id")
            if parent_session_id and parent_session_id != caller_session:
                if status_ctx:
                    await status_ctx.error(f"Cancel: {instance_id} not found")
                return {"status": "error", "error": "Instance not found"}

            if job["status"] not in ["pending", "running"]:
                if status_ctx:
                    await status_ctx.error(f"Cancel: {instance_id} has status '{job['status']}'")
                return {
                    "status": "error",
                    "error": f"Cannot cancel instance with status '{job['status']}'"
                }

            unread = bool(job.get("queued"))
            if task_handle and not task_handle.done():
                if job.get("request_id"):
                    # Its tool calls and sub-agents are tasks and requests of their own: cancelling the job's
                    # task alone leaves them running. Cancelled tokens stop them (and let the timeout monitor
                    # force what does not stop).
                    from agent_system.core.cancellation import get_cancellation_manager
                    get_cancellation_manager().cancel_request(job["request_id"])
                task_handle.cancel()
                logger.info(f"Cancelled async execution of {instance_id}")

            job["status"] = "cancelled"
            job["completed_at"] = datetime.now(UTC).isoformat()
            # the caller calling it off, awake: `_finish_job` rings nobody for this ending
            job["_ended_by_caller"] = True

        # CRITICAL: Update session metadata in database to persist cancelled status
        # This prevents polling loops when parent agent restarts
        if parent_session_id:
            try:
                registry = self._extract_registry(params)
                session_service = self._extract_session_service(params)
                manager = self._get_manager(session_service, registry)

                await manager.update_sub_session_metadata(
                    parent_session_id=parent_session_id,
                    sub_session_id=instance_id,
                    status="cancelled",
                    completed_at=datetime.now(UTC).isoformat()
                )
                logger.info(f"Persisted cancelled status for {instance_id} in DB")
            except Exception as e:
                logger.warning(f"Failed to persist cancelled status for {instance_id}: {e}")

        if status_ctx:
            await status_ctx.end(f"Cancelled {instance_id}")

        return {
            "instance_id": instance_id,
            "status": "cancelled",
            "message": ("Cancelled while it waited for its turn: it never read this task" if unread
                        else "Sub-agent cancelled successfully")
        }

    async def _handle_cancel(self: SubAgentManagerServer, params: dict[str, Any]) -> dict[str, Any]:
        """Handle 'cancel' - stop a running sub-agent, a blocking run as well as an async job."""
        status_ctx = params.get("_status") if params else None

        if not params:
            if status_ctx:
                await status_ctx.error("Cancel: params is None")
            return {"status": "error", "error": "Invalid parameters (None)"}

        try:
            instance_id = params.get("instance_id")
            if not instance_id:
                if status_ctx:
                    await status_ctx.error("Cancel: 'instance_id' is required")
                return {"status": "error", "error": "Missing required parameter: 'instance_id'"}

            # A blocking run first: a finished async job of the same instance can still wait for its poll
            blocking_result = await self._cancel_blocking_run(instance_id, params, status_ctx)
            if blocking_result is not None:
                return blocking_result
            return await self._cancel_async_job(instance_id, params, status_ctx)

        except Exception as e:
            logger.exception(f"Error in cancel: {e}")
            if status_ctx:
                await status_ctx.error(f"Failed to cancel instance: {e}")
            return {"status": "error", "error": str(e)}
