"""Run execution, running-slot ownership, cross-process presence, session locking, and history release."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import weakref
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Optional

import anyio

from agent_system.core.session_presence import presence_for
from agent_system.llm.model_tiers import ADVANCED, current_llm_tiers, own_tier, settled_tier
from plugins.sub_agent_manager.manager import CallerMistake

from .common import WAITS_FOR_ITS_TURN

if TYPE_CHECKING:
    from plugins.sub_agent_manager.manager import SubAgentLimitReached, SubAgentManager

    from .server import SubAgentManagerServer

logger = logging.getLogger(__name__)


class RunExecution:
    """In-process/cross-process liveness, slot & session locks, run streaming, and refusal/abort cleanup."""

    def is_agent_running(self: SubAgentManagerServer, instance_id: str) -> bool:
        """Check if sub-agent is actually running (has active async task OR synchronous execution).

        Args:
            instance_id: Sub-agent instance ID

        Returns:
            True if agent has active task in _async_jobs with running/pending status,
            OR if agent is in _running_agents (synchronous continue/spawn execution),
            False otherwise
        """
        # Check synchronous running agents first (continue operation uses this)
        if instance_id in self._running_agents:
            return True

        # Check async jobs (async spawn operation uses this)
        if instance_id not in self._async_jobs:
            return False

        job_status = self._async_jobs[instance_id].get("status", "unknown")
        return job_status in ("pending", "running")

    async def _runs_in_another_process(self: SubAgentManagerServer, instance_id: str, user_id: str) -> bool:
        """Whether some other process has this sub-agent's session in hand, i.e. is running it.

        `is_agent_running` knows this process only. A coordinator is not tied to one: a run woken
        for a finished job continues the session in a process of its own, the API runs beside a
        job worker. Asking only ourselves, `list` calls a live sub-agent interrupted and
        writes that over its metadata -- the very thing the panel's read-only listing avoids
        (web_endpoints.py). A run holds the lock file next to its session for as long as it lasts
        (core/session_presence/), and that is the same answer in every process.

        False while session presence is off: then there is no such answer, and `list` falls back
        to what it always did.
        """
        presence = presence_for(self.system_config)
        if presence is None:
            return False
        try:
            # The lock only: get() would parse the session file beside it too -- a sub-agent's
            # whole transcript, per sub-agent and per LLM call for the injected list. A probe does
            # not wait for anything, so it stays on the loop.
            state = presence.status(instance_id, user_id)
        except Exception as error:  # a listing must not fail over a lock file
            logger.debug(f"Session presence: could not read {instance_id}: {error}")
            return False
        return state in ("running", "waking")

    def _presence_held_here(self: SubAgentManagerServer, instance_id: str, user_id: str) -> bool:
        """Whether this process holds the presence lock for ``instance_id``."""
        presence = presence_for(self.system_config)
        return bool(presence is not None and presence.held_here(instance_id, user_id))

    def _take_slot(self: SubAgentManagerServer, instance_id: str) -> None:
        """Mark the instance running, held by the task that runs it. Under `_running_lock`."""
        self._running_agents.add(instance_id)
        task = asyncio.current_task()
        if task is not None:
            self._slot_holders[instance_id] = weakref.ref(task)

    def _release_slot(self: SubAgentManagerServer, instance_id: str) -> None:
        """Let go of the instance's running slot -- unless another run still going holds it. A job
        whose run finds its instance already running -- a continue took the slot first -- ends
        without having held it (`_finish_job`): freeing the slot then let a second continue run
        beside the first on the same transcript. Under `_running_lock`."""
        holder = self._slot_holder(instance_id)
        if holder is not None and holder is not asyncio.current_task():
            return
        self._running_agents.discard(instance_id)
        self._slot_holders.pop(instance_id, None)

    def _slot_holder(self: SubAgentManagerServer, instance_id: str) -> Optional[asyncio.Task[Any]]:
        """The task still going that holds the instance's running slot, None for none."""
        ref = self._slot_holders.get(instance_id)
        task = ref() if ref is not None else None
        return task if task is not None and not task.done() else None

    def _slot_has_a_run(self: SubAgentManagerServer, instance_id: str) -> bool:
        """Whether the instance's running slot is held by a run still going: the task that took it
        has not ended. Every run lets go of it in a `finally`, so a slot whose task has ended, or
        that no task took, leaked -- the manager's fault, not the caller's, and it refuses every
        continue on that instance for the life of the process."""
        return self._slot_holder(instance_id) is not None

    @staticmethod
    async def _take_the_session(agent: Any, instance_id: str, request_id: str) -> None:
        """The sub-agent's session lock, under the id its run takes it by (a re-entry there), before anything of
        the session is touched. _prepare_agent sets the metadata and vars a run of it reads, and the refresh and
        the reopen write its record: a run of this process that has the session -- a chat on the sub-agent's
        session, a run still finishing -- had them replaced under it, and this run was then refused at the lock
        itself. Raises CallerMistake while one has it (an append or /undo saving it is waited for)."""
        if not await agent._session_tracker.acquire_session_lock(instance_id, request_id, timeout=5.0):
            raise CallerMistake(
                f"Sub-agent '{instance_id}' is running in another request of this process right now. "
                "Wait for it before you continue it.")

    @staticmethod
    async def _let_go_of_the_session(agent: Any, instance_id: str, request_id: str) -> None:
        """The lock _take_the_session took, if its run never started. A run that did registered its request
        (Agent.run_events, before it takes the lock again) and holds the lock under the same id: its end lets go
        of it -- let go of here, a run still closing lost it to the next one, and saved its turn under that."""
        tracker = agent._session_tracker
        if (tracker.check_session_locked(instance_id) == (True, request_id)
                and tracker.get_session_for_request(request_id) is None):
            await tracker.release_session_lock(instance_id, request_id)

    @staticmethod
    async def _read_back_history(agent: Any, session_service: Any, user_id: str, instance_id: str) -> None:
        """The stored conversation of a sub-agent about to be continued, when the agent holds none of it -- its
        last run's save let go of it (_let_go_of_history), or the process started since -- or holds one another
        process has continued since (SessionManager.changed_on_disk). A run reads its history from the agent's
        tracker alone and its save writes what the tracker holds: without this, such a continue went on without
        its history (or on an old one), and its save overwrote the stored conversation. Raises when the stored
        one cannot be read: that run would overwrite it the same way."""
        tracker = agent._session_tracker
        held = tracker.get_session_messages(instance_id) or tracker.emptied(instance_id)
        if held and session_service.session_manager.changed_on_disk(user_id, instance_id) is not True:
            return
        exists, _ = await session_service.load_and_restore_session(agent, user_id, instance_id)
        if not exists:
            raise RuntimeError(f"sub-agent '{instance_id}': its stored conversation could not be read")

    @staticmethod
    def _let_go_of_history(agent: Any, instance_id: str, opening: Optional[int], saved: bool,
                           holder: Optional[str] = None) -> None:
        """After its run's save, the agent's copy of the sub-session goes (a continue reads it back,
        _read_back_history). The agents are the registry's, shared by every run of the process: kept, every
        sub-agent's whole history stayed in memory until the process ended -- measured on a server: five days,
        63 721 sub-sessions written, 9.7 GB of them on disk, and a process grown to 18 GB when the host ran out
        of memory. Only a saved one goes -- a save that failed leaves the copy that is the only one -- and not one
        another request has opened or taken since ``opening`` (SessionTracker.forget_if_untouched; ``holder``: the
        request id this call holds the session's lock by itself)."""
        tracker = getattr(agent, "_session_tracker", None)
        if saved and tracker is not None:
            tracker.forget_if_untouched(instance_id, opening, holder)

    async def _let_go_after_abort(self: SubAgentManagerServer, agent: Any, session_service: Any,
                                  user_id: str, instance_id: str, agent_name: str,
                                  opening: Optional[int]) -> None:
        """A run that ended on an error or a cancel saved its conversation at its end too (the agent's
        finalize): saved once more after it, as one that ended well is, its copy goes the same way -- kept, every
        aborted sub-agent stayed in memory. Nothing that fails here hides the run's own error."""
        try:
            saved = await session_service.save_session(
                agent=agent, user_id=user_id, session_id=instance_id, agent_name=agent_name,
                llm_profile=agent.agent_config.default_llm_profile, was_new_session=False, after_run=True)
        except Exception:  # noqa: BLE001 - the copy stays, the run's error goes up
            logger.warning("Sub-agent %s: not saved after its aborted run, its copy stays in memory", instance_id,
                           exc_info=True)
            return
        self._let_go_of_history(agent, instance_id, opening, saved)

    async def _prepare_agent(
        self: SubAgentManagerServer,
        agent: Any,
        manager: SubAgentManager,
        session_service: Any,
        params: dict[str, Any],
        *,
        parent_session_id: str,
        instance_id: str,
        agent_name: str,
        context_vars: Optional[dict[str, Any]] = None,
    ) -> str:
        """Hand a registry agent the session it is about to run, and return that session's user.

        The agents come from the registry and are shared, so every run sets this again rather than
        trusting what the last one left: the session service it persists through (the same pattern
        app.py and agent_cli.py use), and the session's metadata, which is where tool execution
        reads the user id from.

        `context_vars` is what the caller has already resolved -- continue refreshes them against
        the parent's live state. Without it, the sub-session's own vars are read, which is what it
        inherited from the parent when it was created.
        """
        agent._session_service = session_service
        user_id = manager._extract_user_id(parent_session_id, params)
        agent._session_tracker.set_session_metadata(instance_id, {
            "user_id": user_id,
            "agent_name": agent_name,
            "llm_profile": getattr(agent.agent_config, 'default_llm_profile', 'normal')
        })
        logger.debug(f"Set session metadata for sub-agent {instance_id}: user_id={user_id}")

        try:
            if context_vars is None:
                sub_session_data = await session_service.session_manager.load_session(
                    user_id, instance_id
                )
                context_vars = sub_session_data.get("context_vars", {})
            if context_vars:
                # Session-scoped template vars (session-isolated, no global mutation)
                agent._session_tracker.set_session_template_vars(instance_id, context_vars)
                logger.debug(
                    f"Restored context_vars for sub-agent {instance_id}: {list(context_vars.keys())}"
                )
        except Exception as e:
            # A run without its inherited vars renders a staler prompt; a run that does not
            # happen renders none. Both callers have always chosen the first.
            logger.warning(f"Could not restore context_vars for sub-agent {instance_id}: {e}")
        return user_id

    async def _run_in_turn(
        self: SubAgentManagerServer,
        agent: Any,
        manager: SubAgentManager,
        *,
        parent_session_id: str,
        instance_id: str,
        request_id: str,
        run: dict[str, Any],
        status: Any = None,
        pauses_for: Optional[str] = None,
        caller_token: Any = None,
        **consumed: Any,
    ) -> str:
        """``_consume_run`` as soon as ``max_concurrent_runs`` leaves a place for it (run_queue.py).

        Meanwhile the run has its session, in this process (its lock: a chat on it would be refused beside the run,
        and must be beside one about to start) and for every other (the agent's presence hold). The run takes both
        over under the same id; here they are let go of when it never starts. A wait for it does not time out
        (room_waits). Its stored activity says that it waits: left behind by a process that died, it reads as
        interrupted, not as a run that ended. The run is at work for its owner's entry (run_at_work) and told below
        its caller's session (turn_runs) from here on: the caller's turn may be over when it starts.

        What ends the wait early: a cancel of the run (``early``, as while it is prepared), one of its waiting
        caller, or a message to that caller -- the run then starts and stops or pauses at once, which stores how it
        ended. A background job is stopped by its task. ``caller_token`` is that of the waiting caller's tool call;
        a caller without one (agent_caller) is asked by its run."""
        from agent_system.core import turn_runs
        from agent_system.core.cancellation import get_cancellation_manager
        from agent_system.core.request_context import run_at_work, run_done
        from agent_system.llm import room_waits
        from agent_system.servers.agent.components.session_tree import runs_above, written_above

        def caller_stopped() -> bool:
            if not pauses_for:
                return False
            cancellation = get_cancellation_manager()
            # cleanup work goes on while the runs above it are cancelled
            above = [] if cancellation.is_protected(pauses_for) else [pauses_for, *runs_above(pauses_for)]
            tokens = [caller_token, *map(cancellation.get_token, above)]
            return any(token is not None and token.is_cancelled for token in tokens)

        def gives_up() -> bool:
            if caller_stopped():
                run["early"] = True   # the run's own token, made at its start, knows nothing of that cancel
            return bool(run.get("early")) or bool(pauses and written_above(pauses_for))

        async def note(activity: Optional[str]) -> None:
            try:
                await manager.update_sub_agent_activity(parent_session_id, instance_id, activity)
            except Exception as error:  # what is shown must not stop what runs
                logger.debug(f"Could not note the activity of {instance_id}: {error}")

        # a machine does not pause: freed from the queue by a message, it would run to its end past the limit
        pauses = pauses_for and getattr(agent, "pauses_for_callers", True)
        locked = held = False

        @contextlib.asynccontextmanager
        async def while_waiting() -> AsyncIterator[None]:
            nonlocal locked, held
            if agent._session_tracker.check_session_locked(instance_id) != (True, request_id):   # a continue has it
                await self._take_the_session(agent, instance_id, request_id)
                locked = True
            job = self._async_jobs.get(instance_id)
            run["queued"] = True
            if job is not None:
                job["queued"] = True
            agent._presence_hold(instance_id, request_id)
            run_at_work(request_id)
            held = True
            logger.info("Sub-agent %s waits for one of %d places", instance_id, self.max_concurrent_runs)
            try:
                await note(WAITS_FOR_ITS_TURN)
                if status:
                    await status.progress(f"Waiting: {self._run_queue.running} of {self.max_concurrent_runs} "
                                          "sub-agent runs are under way")
                with room_waits.waiting(request_id):
                    yield
            except BaseException:   # no run follows to clear it
                with anyio.CancelScope(shield=True):
                    await note(None)
                raise
            finally:
                run.pop("queued", None)
                if job is not None:
                    job.pop("queued", None)

        try:
            async with self._run_queue.place(gives_up, while_waiting):
                with turn_runs.telling_below(parent_session_id if held and not pauses_for else None, keep=True):
                    return await self._consume_run(agent, manager, parent_session_id=parent_session_id,
                                                   instance_id=instance_id, request_id=request_id, run=run,
                                                   pauses_for=pauses_for, **consumed)
        finally:
            try:
                if locked:
                    await self._let_go_of_the_session(agent, instance_id, request_id)
            finally:
                if held:   # nothing left of it once the run took it over and ended. Last: it may wake the session
                    run_done(request_id)
                    agent._presence_release(request_id)

    async def _consume_run(
        self: SubAgentManagerServer,
        agent: Any,
        manager: SubAgentManager,
        *,
        parent_session_id: str,
        instance_id: str,
        task: str,
        request_id: str,
        model_tier: Optional[str] = None,
        run: Optional[dict[str, Any]] = None,
        tool_bindings: Optional[dict[str, Any]] = None,
        pauses_for: Optional[str] = None,
    ) -> str:
        """One run of a sub-agent, from its first event to its last, and the text it ends with.

        Every caller runs a sub-agent the same way -- create, continue and the background job --
        so they share this. What the callers do differ in is what happens around the run, not
        inside it.

        `run` is the entry in `_blocking_runs` of a blocking run: with it, a cancel that arrived
        while the run was still being prepared reaches the request as soon as it exists. A
        background job passes a dict of its own (it is stopped by its task handle); either way the
        run's error event leaves its `error_type` and message there (a refusal before the run,
        `_refusal_of`).

        The text is what the caller hands back to the model: the answer, or "Error: ..." /
        "Cancelled: ..." -- the two prefixes `_outcome_status` reads the outcome from.

        `tool_bindings` are the instance's (`_tool_bindings` of its create, kept in its metadata):
        every run of it -- create, continue, a background job -- is held to them.

        `pauses_for` is the caller's call id when the caller waits for the run (create and continue, not a
        background job): the run pauses at its next step once the person wrote to the caller's conversation,
        and its text starts "Paused:" (Agent.run_events).

        `model_tier` is the tier the caller asked for, None for the agent's own. The tier the run is on and the
        models that answered -- a fallback's too -- go into the instance's metadata as they answer
        (`model_tier`, `ran_on`) and into `run`: the stored `llm_profile` is the agent's configured one
        whatever it ran on.
        """
        own = own_tier(agent.agent_config)
        tier = settled_tier(model_tier, own, current_llm_tiers.get())
        ran_on: list[str] = []

        async def note_model(model: Any) -> None:
            if not model or model in ran_on:
                return
            ran_on.append(model)
            if run is not None:
                run["ran_on"] = ran_on
            try:
                await manager.update_sub_session_metadata(parent_session_id, instance_id, model_tier=tier,
                                                          ran_on=list(ran_on))
            except Exception as error:  # as with the activity: what is shown must not stop what runs
                logger.debug(f"Could not note the model of {instance_id}: {error}")

        async def track(activity: Optional[str]) -> None:
            try:
                await manager.update_sub_agent_activity(parent_session_id, instance_id, activity)
            except Exception as activity_err:
                # Don't fail execution if activity tracking fails
                logger.debug(f"Activity tracking failed: {activity_err}")

        # The activity is set only while the run holds its session's lock. A process that dies
        # mid-run leaves it behind, and that is what `_shown_status` reads as interrupted -- so an
        # activity nobody holds must never come from a run that is fine. The run takes its lock
        # right after "start" (Agent._presence_hold), before anything here sets one, and lets go
        # of it before its trailing status lines and "end" (Agent._run_events' finally): hence
        # cleared at the ending event, and nothing said after it. The finally is for a run that
        # raised.
        result_text, over = "", False
        # Only when there are any: an agent of its own kind whose run_events lacks the parameter is called as
        # before when unbound, and fails loudly when bound instead of running unbound.
        bound: dict[str, Any] = {"tool_bindings": tool_bindings} if tool_bindings else {}
        if pauses_for:
            bound["pauses_for"] = pauses_for
        if (model_tier or own) and tier != ADVANCED:
            bound["model_tier"] = tier  # named, not left to the run: started outside any, it would take the normal one
        events = agent.run_events(
            task=task,
            request_id=request_id,
            session_id=instance_id,
            use_advanced_model=tier == ADVANCED,
            **bound,
            # Note: config_overrides would go here if Agent.run_events supported them
            # For now, sub-agent uses its default configuration
        )
        try:
            async for event in events:
                if run is not None and run.pop("early", False):  # cancelled while it was prepared
                    await agent.cancel_request(request_id)
                event_type = event.get("type")
                ending = event_type in ("final", "error", "cancelled")
                if event_type == "thinking_complete":
                    await note_model(event.get("model"))

                # Track activity for the live status display
                activity = None
                if over or ending:
                    pass
                elif event_type == "thinking_delta":
                    activity = "💭 Thinking..."
                elif event_type in ("tool_call", "mcp_call"):  # the old name until every deployed side is new (rename 17.09.2026)
                    activity = f"🔧 Running tool: {event.get('action', 'tool')}"
                elif event_type == "status":
                    phase = event.get("phase", "progress")
                    icon = {"error": "❌", "end": "✅"}.get(phase, "⚙️")
                    activity = f"{icon} {event.get('message', 'Processing...')}"
                if activity:
                    await track(activity)
                if ending and not over:
                    over = True
                    await track(None)

                # Collect final result (can be "final", "error", or "cancelled")
                if event_type == "final":
                    result_text = event.get("summary", "")
                    # stopped for a message to its caller (Agent.run_events(pauses_for=...)): told by the event, not
                    # read from the text -- an answer of the model may start with any word
                    if event.get("paused") and run is not None:
                        run["paused"] = True
                    # DON'T break here - continue iterating to get "end" event
                    # This ensures _finalize_request runs and messages are persisted
                elif event_type == "end":
                    # Generator fully completed, messages are now in SessionTracker
                    break
                elif event_type in ("error", "cancelled"):
                    if event_type == "error":
                        result_text = f"Error: {event.get('message', 'Unknown error')}"
                        logger.warning(f"Sub-agent {instance_id} returned error: {result_text}")
                        if run is not None:  # a refusal before the run says which (Agent.run_events)
                            run["error_type"] = event.get("error_type")
                            run["error"] = event.get("message")
                    else:
                        # The event the agent loop sends carries neither, and then the run was stopped
                        # from outside: the sentence says that rather than "Unknown".
                        reason = event.get("reason") or event.get("message") or "Request was cancelled"
                        result_text = f"Cancelled: {reason}"
                        logger.info(f"Sub-agent {instance_id} was cancelled: {result_text}")
                    break  # Stop waiting for more events
        finally:
            try:
                await track(None)
            finally:
                # Closed here, not left to the garbage collector: that closes it in another task, and
                # this one would keep the run's request id and user (Agent.run_events restores them).
                # Shielded: a cancel scope hands its cancel out again at every await -- the close was
                # skipped with track(None), and the run lay at a yield holding its session's lock until
                # the collector came; or its last save and its session-end hooks were cut short.
                with anyio.CancelScope(shield=True):
                    await events.aclose()
        return result_text

    @staticmethod
    async def _limit_reached(error: SubAgentLimitReached, status: Any, **fields: Any) -> dict[str, Any]:
        """The answer when a limit leaves no room, to a create or a continue: the reason without the
        ids behind it, under a status the caller counts as a failure (agent_caller)."""
        message = str(error).split("Active sub-agents:")[0].strip()
        logger.info(f"Sub-agent limit reached: {message}")
        if status:
            await status.error(message)
        return {**fields, "status": "limit_reached", "error": message}

    @staticmethod
    def _refusal_of(run: dict[str, Any]) -> Optional[dict[str, Any]]:
        """``{"error_type", "error"}`` when the agent refused the run before it started (Agent.run_events:
        its own role gate after the SAM's passed, a session held for another user), else None. Nothing ran
        then: no transcript to save, no message to count."""
        from agent_system.servers.agent.server import REFUSED_BEFORE_THE_RUN

        if run.get("error_type") not in REFUSED_BEFORE_THE_RUN:
            return None
        return {"error_type": run["error_type"], "error": run.get("error") or "the agent refused the run"}

    async def _answer_refused_run(self: SubAgentManagerServer, run: dict[str, Any], manager: SubAgentManager,
                                  parent_session_id: str, instance_id: str, status: Any, *, agent: Any = None,
                                  created: bool = False,
                                  params: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
        """The tool's answer for a blocking run the agent refused before it started, or None: the refusal as
        one -- with its error_type, worded as the agent refused it (no "Error: " in front) -- not a completed
        instance whose answer is an error.

        An instance this call ``created`` goes again (its record and its file, and the agent's copy of it):
        nothing of a run that never started remains. One that existed before stays, continuable; its stored
        status says the run failed, and why."""
        refused = self._refusal_of(run)
        if refused is None:
            return None
        if created:
            await manager.discard_sub_session(parent_session_id, instance_id, params)
            tracker = getattr(agent, "_session_tracker", None)
            if tracker is not None:
                tracker.discard_session(instance_id)
        else:
            await self._store_blocking_abort(manager, parent_session_id, instance_id,
                                             RuntimeError(refused["error"]), error_type=refused["error_type"])
        if status:
            await status.error(refused["error"][:140])
        return {"status": "error", **refused, **({} if created else {"instance_id": instance_id})}

    async def _store_blocking_abort(
        self: SubAgentManagerServer, manager: SubAgentManager, parent_session_id: str,
        instance_id: str, error: BaseException, error_type: Optional[str] = None,
    ) -> None:
        """A blocking run that ended by an exception stores how, as a background one does: failed,
        or cancelled when the tool call itself was. Left "active" it read as idle -- done, the
        answer ready. Best effort: the run's own error is the one to report. ``error_type``: a refusal
        before the run says which, for a reader of the stored state too (poll, wait)."""
        ending = ({"status": "cancelled"} if isinstance(error, asyncio.CancelledError)
                  else {"status": "failed", "error": str(error), **({"error_type": error_type} if error_type else {})})
        try:
            await manager.update_sub_session_metadata(
                parent_session_id=parent_session_id,
                sub_session_id=instance_id,
                completed_at=datetime.now(UTC).isoformat(),
                **ending,
            )
        except Exception as persist_error:
            logger.warning(f"Failed to persist {ending['status']} status for {instance_id}: {persist_error}")
