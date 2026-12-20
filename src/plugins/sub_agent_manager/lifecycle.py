"""Sub-agent spawn (`create`) and continuation (`continue`) lifecycle mixin."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Optional

from agent_system.servers.agent.components.tool_bindings import form_problem, inherited
from agent_system.utils.id import short_id
from agent_system.utils.params import as_bool
from plugins.sub_agent_manager.manager import CallerMistake, SubAgentLimitReached

from . import constants
from .common import _background_job, _blocking_ending, _log_failure, _outcome_status, _ran_on, _register_request_user

if TYPE_CHECKING:
    from plugins.sub_agent_manager.manager import SubAgentManager

    from .server import SubAgentManagerServer

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _ValidatedCreate:
    agent_name: str
    task: str
    instance_label: Optional[str]
    model_tier: Optional[str]
    blocking: bool
    parent_session_id: str
    registry: Any
    session_service: Any
    manager: SubAgentManager
    tool_bindings: Optional[dict[str, Any]]


@dataclass(slots=True)
class _ValidatedContinue:
    instance_id: str
    message: str
    parent_session_id: str
    session_service: Any
    manager: SubAgentManager
    user_id: str
    sub_session_data: dict[str, Any]
    agent_type: str
    agent: Any
    model_tier: Optional[str]
    tool_bindings: Optional[dict[str, Any]]
    blocking: bool


class SubAgentLifecycle:
    """Handlers for creating new sub-agents (blocking or async) and continuing existing ones."""

    async def _validate_create_request(
        self: SubAgentManagerServer, params: dict[str, Any], status: Any,
    ) -> _ValidatedCreate | dict[str, Any]:
        """Validate and resolve a `create` call up to (but not including) sub-session creation.

        Mutates ``params`` in place for ``_tool_bindings`` and ``_user_id`` (via ``_settle_caller``)
        so ``manager.create_sub_session`` and ``_execute_async_job`` inherit the canonical values;
        ``inherited()`` runs synchronously in the caller's task before any async task is spawned.
        """
        raw_agent_name = params.get("agent_type")  # This is actually the agent instance name
        raw_task = params.get("task")
        missing = [
            key for key, val in (("agent_type", raw_agent_name), ("task", raw_task))
            if not (isinstance(val, str) and val.strip())
        ]
        if missing or not isinstance(raw_agent_name, str) or not isinstance(raw_task, str):
            phase_allowed = self._get_phase_allowed_agents(params)
            concrete = phase_allowed or [a for a in self.allowed_agents if a != "*"]
            agent_hint = (
                f"one of: {', '.join(concrete)}" if concrete
                else "the name of a registered agent"
            )
            error_msg = (
                f"Missing required parameter(s) for 'create': {', '.join(missing)}. "
                f"'create' needs 'agent_type' ({agent_hint}) and "
                f"'task' (the instruction text for the sub-agent)."
            )
            logger.info(f"create rejected — {error_msg}")
            if status:
                await status.error(error_msg)
            return {
                "status": "error",
                "error": error_msg,
                "error_type": "missing_parameter",
            }
        agent_name = raw_agent_name
        task = raw_task

        # The run's tool bindings, framework-set only (the leading `_`: drop_runtime_params takes it out of a
        # model's or a script's call). Checked before a sub-session exists that could never run with them.
        # The calling run's own come along: a sub-agent of a bound run is held at least as tight.
        tool_bindings = params.get("_tool_bindings") or None
        problem = form_problem(tool_bindings) if tool_bindings is not None else None
        if not problem:
            tool_bindings, problem = inherited(tool_bindings)
            params["_tool_bindings"] = tool_bindings  # what the manager keeps with the instance
        if problem:
            if status:
                await status.error(problem)
            return {"status": "error", "error": problem, "error_type": "invalid_tool_bindings"}

        instance_label = params.get("instance_label")
        model_tier = self._asked_tier(params)
        blocking = as_bool(params.get("blocking"), True)  # "false" as text is false

        parent_session_id = params.get("_session_id")
        if not parent_session_id:
            raise ValueError("No session context available - this tool must be called from an agent")

        # Validate agent is allowed by this manager instance (with phase filtering).
        # The manager's own allow/block lists first: a denial there is not
        # the phase's doing, even while a phase is active.
        phase_allowed = self._get_phase_allowed_agents(params)
        if not self._is_agent_allowed(agent_name):
            allowed_str = ', '.join(self.allowed_agents)
            error_msg = (
                f"Agent '{agent_name}' not allowed by this sub-agent manager. "
                f"Allowed agents: {allowed_str}"
            )
            logger.info(f"Agent filtering blocked agent: {error_msg}")
            if status:
                await status.error(error_msg)
            return {
                "status": "error",
                "error": error_msg,
                "error_type": "agent_blocked"
            }
        if not self._is_agent_allowed_for_phase(agent_name, phase_allowed):
            current_phase = self._get_current_phase(params)
            error_msg = (
                f"Agent '{agent_name}' not allowed in current phase '{current_phase}'. "
                f"Allowed agents for this phase: {', '.join(phase_allowed or ())}"
            )
            logger.info(f"Phase filtering blocked agent: {error_msg}")
            if status:
                await status.error(error_msg)
            return {
                "status": "error",
                "error": error_msg,
                "error_type": "phase_blocked"
            }

        # One user for the whole spawn: the gate, the sub-session's metadata and
        # its registered request, and where it is stored (_settle_caller).
        caller = self._settle_caller(params)

        registry = self._extract_registry(params)
        session_service = self._extract_session_service(params)
        manager = self._get_manager(session_service, registry)

        # The agent's role gate, for the user the calling run belongs to --
        # before a sub-session exists that could never run.
        refusal = self._role_gate_refusal(registry, agent_name, caller)
        if refusal:
            if status:
                await status.error(refusal)
            return {"status": "error", "error": refusal, "error_type": "agent_role_gate"}

        try:
            agent = registry.get(agent_name)
        except KeyError:  # not there: the start below says so
            agent = None
        model_tier = self._granted_tier(model_tier, agent_name, agent, create=True)

        return _ValidatedCreate(
            agent_name=agent_name, task=task, instance_label=instance_label,
            model_tier=model_tier, blocking=blocking,
            parent_session_id=parent_session_id, registry=registry,
            session_service=session_service, manager=manager, tool_bindings=tool_bindings,
        )

    async def _start_async_create(
        self: SubAgentManagerServer,
        *,
        sub_session_id: str,
        agent_name: str,
        task: str,
        parent_session_id: str,
        params: dict[str, Any],
        manager: SubAgentManager,
        status: Any,
        model_tier: Optional[str],
        tool_bindings: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        """Register and start a non-blocking sub-agent job and return its startup response."""
        if status:
            await status.progress(f"Starting async execution of {agent_name}")

        async with self._async_jobs_lock:
            self._async_jobs[sub_session_id] = {
                "instance_id": sub_session_id,
                "status": "pending",
                "agent_type": agent_name,
                "task": task,
                "parent_session_id": parent_session_id,
                "started_at": datetime.now(UTC).isoformat(),
                "completed_at": None,
                "result": None,
                "error": None,
                "task_handle": None
            }

        task_coro = self._execute_async_job(
            instance_id=sub_session_id,
            params=params,
            agent_name=agent_name,
            task=task,
            model_tier=model_tier,
            tool_bindings=tool_bindings,
        )
        task_handle, reads = _background_job(task_coro)

        async with self._async_jobs_lock:
            self._async_jobs[sub_session_id]["task_handle"] = task_handle
            self._async_jobs[sub_session_id]["_reads"] = reads
            self._async_jobs[sub_session_id]["status"] = "running"
            self._stop_with_caller(sub_session_id, params)

        if status:
            await status.end(f"Async execution started: {sub_session_id}")

        return {
            "instance_id": sub_session_id,
            "status": "running",
            "agent_type": agent_name,
            "message": await self._async_started_message(params, parent_session_id, manager),
        }

    async def _run_blocking_create(
        self: SubAgentManagerServer,
        *,
        sub_session_id: str,
        agent_name: str,
        task: str,
        parent_session_id: str,
        params: dict[str, Any],
        registry: Any,
        session_service: Any,
        manager: SubAgentManager,
        status: Any,
        model_tier: Optional[str],
        tool_bindings: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        """Acquire slot, execute initial blocking run, persist session & metadata, and clean up."""
        async with self._running_lock:
            if sub_session_id in self._running_agents:
                raise ValueError(
                    f"Sub-agent '{sub_session_id}' is already running. "
                    "Cannot execute the same sub-agent instance concurrently. "
                    "Wait for current execution to complete or use a different instance."
                )
            # Mark as running -- and cancellable from here on, not only once the run has begun
            self._take_slot(sub_session_id)
            run = self._blocking_runs[sub_session_id] = {
                "agent": None, "request_id": None, "parent_session_id": parent_session_id}

        # False while the stored status knows nothing of how this run ends (_store_blocking_abort)
        settled = False
        opening: Any = constants._NOT_PREPARED   # the session's last opening once the run is prepared (_let_go_of_history)
        try:
            agent = registry.get(agent_name)
            if not agent:
                raise ValueError(f"Agent '{agent_name}' not found in registry")

            user_id = await self._prepare_agent(
                agent, manager, session_service, params,
                parent_session_id=parent_session_id, instance_id=sub_session_id,
                agent_name=agent_name,
            )
            opening = agent._session_tracker.last_opened(sub_session_id)

            if status:
                await status.progress(f"Executing {agent_name} with initial task...")

            # Generate hierarchical request ID: parent_request_id + "_sub_" + counter
            parent_request_id = params.get("_request_id")
            if parent_request_id:
                sub_request_id = f"{parent_request_id}_sub_{short_id(6)}"
            else:
                sub_request_id = f"sub_{short_id()}"

            _register_request_user(sub_request_id, user_id)
            run.update(agent=agent, request_id=sub_request_id)

            result_text = await self._run_in_turn(
                agent, manager,
                parent_session_id=parent_session_id, instance_id=sub_session_id,
                task=task, request_id=sub_request_id,
                model_tier=model_tier, run=run, tool_bindings=tool_bindings,
                pauses_for=parent_request_id, status=status,
                caller_token=params.get("_cancellation_token"),
            )
            refused = await self._answer_refused_run(run, manager, parent_session_id, sub_session_id, status,
                                                     agent=agent, created=True, params=params)
            if refused is not None:
                settled = True
                return refused

            user_id = manager._extract_user_id(parent_session_id, params)
            llm_profile = agent.agent_config.default_llm_profile
            saved = await session_service.save_session(
                agent=agent,
                user_id=user_id,
                session_id=sub_session_id,
                agent_name=agent_name,
                llm_profile=llm_profile,
                was_new_session=True,
                after_run=True,
            )
            self._let_go_of_history(agent, sub_session_id, opening, saved)
            logger.debug(f"Saved sub-agent session {sub_session_id} with messages")

            await manager.update_sub_session_metadata(
                parent_session_id=parent_session_id,
                sub_session_id=sub_session_id,
                last_used=datetime.now(UTC).isoformat(),
                message_count=2,  # user + assistant for initial creation
                status=_blocking_ending(result_text),
            )
            settled = True
            # paused: stopped for a message to the caller, the instance open for a continue (_consume_run)
            outcome = "paused" if run.get("paused") else _outcome_status(result_text)

            if status:
                # result_text carries the outcome ("Error: ..."/"Cancelled: ...").
                # The end line reported "Created ..." either way, so an aborted
                # run was the green line that stayed in the WebUI.
                if outcome not in ("completed", "paused"):
                    await status.error(
                        f"Sub-agent {sub_session_id} ({agent_name}): "
                        f"{result_text[:70]}")
                else:
                    await status.end(
                        f"Created sub-agent {sub_session_id} (type: {agent_name}), "
                        f"{len(result_text)} chars")

            return {
                "instance_id": sub_session_id,
                "status": "completed",          # lifecycle: the run is over
                "outcome": outcome,  # verdict: how it ended
                "result": result_text,
                "message_count": 2,  # user + assistant
                "agent_type": agent_name,
                **_ran_on(run),
            }
        except (Exception, asyncio.CancelledError) as error:
            if not settled:
                await self._store_blocking_abort(manager, parent_session_id, sub_session_id, error)
            if opening is not constants._NOT_PREPARED:
                await self._let_go_after_abort(agent, session_service, user_id, sub_session_id, agent_name,
                                               opening)
            raise
        finally:
            # ALWAYS release lock, even on error (CRITICAL for preventing deadlock)
            async with self._running_lock:
                self._release_slot(sub_session_id)
                self._blocking_runs.pop(sub_session_id, None)
            logger.debug(f"Released running lock for sub-agent {sub_session_id}")

    async def _handle_create(self: SubAgentManagerServer, params: dict[str, Any]) -> dict[str, Any]:
        """Handle 'create' operation - create and execute new sub-agent."""
        status = params.get("_status")

        try:
            validated = await self._validate_create_request(params, status)
            if isinstance(validated, dict):
                return validated

            if status:
                await status.progress(f"Creating sub-agent: {validated.agent_name}")

            # Inject creator_plugin into params so manager knows which instance created this sub-agent
            params["_creator_plugin"] = self.name

            try:
                sub_session_id = await validated.manager.create_sub_session(
                    parent_session_id=validated.parent_session_id,
                    agent_type=validated.agent_name,
                    initial_message=validated.task,
                    instance_label=validated.instance_label,
                    params=params  # Pass params for user_id extraction and creator_plugin
                )
            except SubAgentLimitReached as e:
                return await self._limit_reached(e, status, instance_id=None, agent_type=validated.agent_name)

            logger.info(f"Created sub-session {sub_session_id} for parent {validated.parent_session_id}")

            if not validated.blocking:
                return await self._start_async_create(
                    sub_session_id=sub_session_id, agent_name=validated.agent_name, task=validated.task,
                    parent_session_id=validated.parent_session_id, params=params, manager=validated.manager,
                    status=status, model_tier=validated.model_tier,
                    tool_bindings=validated.tool_bindings,
                )

            return await self._run_blocking_create(
                sub_session_id=sub_session_id, agent_name=validated.agent_name, task=validated.task,
                parent_session_id=validated.parent_session_id, params=params, registry=validated.registry,
                session_service=validated.session_service, manager=validated.manager, status=status,
                model_tier=validated.model_tier, tool_bindings=validated.tool_bindings,
            )

        except Exception as e:
            _log_failure(logger, "create_sub_agent", e)
            if status:
                await status.error(f"Failed to create sub-agent: {str(e)}")
            return {
                "status": "error",
                "error": str(e)
            }

    async def _validate_continue_request(
        self: SubAgentManagerServer, params: dict[str, Any], status: Any,
    ) -> _ValidatedContinue | dict[str, Any]:
        """Validate a `continue` request, verify ownership/bindings/role-gate/cross-process liveness."""
        instance_id = params.get("instance_id")
        if not instance_id:
            if status:
                await status.error("Continue: 'instance_id' is required")
            return {"status": "error", "error": "Missing required parameter: 'instance_id'"}

        # Accept `task` as a fallback for `message`: when the model omits
        # `operation` and this call is inferred as a continue, it often put
        # the follow-up prompt in `task` (the create field) by habit.
        message = params.get("message") or params.get("task")
        if not message:
            if status:
                await status.error("Continue: 'message' is required")
            return {"status": "error", "error": "Missing required parameter: 'message'"}
        model_tier = self._asked_tier(params)

        parent_session_id = params.get("_session_id")
        if not parent_session_id:
            raise ValueError("No session context available")
        caller = self._settle_caller(params)  # see _handle_create

        registry = self._extract_registry(params)
        session_service = self._extract_session_service(params)
        manager = self._get_manager(session_service, registry)
        user_id = manager._extract_user_id(parent_session_id, params)

        sub_session_data = await self._callers_sub_session(manager, user_id, parent_session_id, instance_id)
        # The instance keeps the bindings of its create: a continue that names none runs with them, one that
        # names others is refused -- they would loosen or change what its runs may touch.
        tool_bindings = (sub_session_data.get("metadata") or {}).get("tool_bindings") or None
        asked = params.get("_tool_bindings") or None
        # as its create kept them, or with the run's own (a create in this bound run): AgentCaller names its
        # own again -- the run's own are added below either way, so neither loosens anything
        if asked is not None and asked != tool_bindings and inherited(asked)[0] != tool_bindings:
            error_msg = (f"Sub-agent '{instance_id}' holds other tool bindings than this continue names -- "
                         "spawn a new instance for other values.")
            if status:
                await status.error(error_msg)
            return {"status": "error", "error": error_msg, "error_type": "tool_bindings_mismatch"}
        # and those of the run that continues it, as at a create: an instance from before its caller was bound
        tool_bindings, problem = inherited(tool_bindings)
        if problem:
            if status:
                await status.error(problem)
            return {"status": "error", "error": problem, "error_type": "tool_bindings_mismatch"}

        agent_type = sub_session_data.get("agent_name") or ""
        try:
            agent = registry.get(agent_type)
        except KeyError:  # the registry raises for a name it does not know
            agent = None
        if not agent:
            raise ValueError(f"Agent type '{agent_type}' not found")
        # The role gate again: a reload may have put one on the agent since
        # the instance was created -- refused before the instance is reopened.
        refusal = self._role_gate_refusal(registry, agent_type, caller)
        if refusal:
            if status:
                await status.error(refusal)
            return {"status": "error", "error": refusal, "error_type": "agent_role_gate"}
        # An instance spawned as a worker goes on as one: staying cheap needs no second word, going up does.
        model_tier = model_tier or (sub_session_data.get("metadata") or {}).get("model_tier")
        model_tier = self._granted_tier(model_tier, agent_type, agent, create=False)

        # A run holds the lock beside the sub-session for as long as it lasts: one of another
        # process -- a coordinator woken into a process of its own continues an instance whose
        # job still runs in the API -- or one of this process that is still finishing: a run
        # that ended on an error or a cancel saves its transcript after the slot is let go
        # (the agent's own finally, run once the stream it stopped reading is dropped). The
        # slots know neither, and two runs on one transcript each save their own, the later
        # one over the other.
        if instance_id not in self._running_agents \
                and await self._runs_in_another_process(instance_id, user_id):
            where = ("is still finishing its last run"
                     if self._presence_held_here(instance_id, user_id)
                     else "is already running in another process")
            raise CallerMistake(
                f"Sub-agent '{instance_id}' {where}. "
                "Wait for it with 'wait' or 'poll' before you continue it.")

        return _ValidatedContinue(
            instance_id=instance_id, message=message, parent_session_id=parent_session_id,
            session_service=session_service, manager=manager, user_id=user_id,
            sub_session_data=sub_session_data, agent_type=agent_type, agent=agent,
            model_tier=model_tier, tool_bindings=tool_bindings,
            blocking=as_bool(params.get("blocking"), True),
        )

    async def _run_blocking_continue(
        self: SubAgentManagerServer,
        *,
        instance_id: str,
        message: str,
        parent_session_id: str,
        params: dict[str, Any],
        session_service: Any,
        manager: SubAgentManager,
        user_id: str,
        sub_session_data: dict[str, Any],
        agent_type: str,
        agent: Any,
        status: Any,
        model_tier: Optional[str],
        tool_bindings: Optional[dict[str, Any]],
        background: bool = False,
    ) -> dict[str, Any]:
        """Acquire slot + session lock, reopen, refresh vars, execute the continue, and clean up.

        *background*: the run of a continue(blocking=false), in the task of its job
        (`_execute_async_continue`): nobody waits for it, so it does not pause for the caller's
        conversation, and a cancel reaches it through its job."""
        # CRITICAL: Use single try-finally to ensure _running_agents is ALWAYS cleaned up
        async with self._running_lock:
            self._refuse_if_running(instance_id, own_job=background)
            # Mark as running -- and cancellable from here on, not only once the run has begun
            self._take_slot(instance_id)
            run = self._blocking_runs[instance_id] = {
                "agent": None, "request_id": None, "parent_session_id": parent_session_id,
                "background": background}

        # Generate hierarchical request ID for continue operation -- before anything else: the
        # session's lock is taken under it, and the run takes it again under the same id
        parent_request_id = params.get("_request_id")
        if parent_request_id:
            sub_request_id = f"{parent_request_id}_sub_cont_{short_id(6)}"
        else:
            sub_request_id = f"sub_cont_{short_id()}"
        job = self._async_jobs.get(instance_id) if background else None
        if job is not None:  # cancel and wait reach the run's tool calls and sub-agents by it
            job["request_id"] = sub_request_id

        # True while the stored status knows nothing of this run: before the reopen it still tells
        # the last one's ending, and a reopen refused at a limit leaves it at that
        settled = True
        opening: Any = constants._NOT_PREPARED   # the session's last opening once the run is prepared (_let_go_of_history)
        aborted = read_back = False
        try:
            await self._take_the_session(agent, instance_id, sub_request_id)
            # From here an opening by anybody else is one after ours (_let_go_of_history)
            opening = agent._session_tracker.last_opened(instance_id)
            # Reopen BEFORE execution starts -- and only once this run is registered: a continue
            # refused as "already running" must not touch the run it met.
            await manager.reopen_sub_session(parent_session_id, instance_id)
            settled = False
            await self._read_back_history(agent, session_service, user_id, instance_id)
            read_back = True   # the copy is the stored conversation: an abort may save it (below)

            # An earlier background run of this instance that has ended: this run replaces its ending, which
            # a later poll or wait would report instead of this run's
            async with self._async_jobs_lock:
                if self._async_jobs.get(instance_id, {}).get("status") in ("completed", "failed", "cancelled"):
                    del self._async_jobs[instance_id]

            # CRITICAL: Refresh context_vars from the PARENT's live state, rather than the
            # sub-session's own snapshot that _prepare_agent would read.
            #
            # A sub-agent inherits context_vars only once, at create time.
            # Re-reading only its own frozen snapshot here would render the
            # prompt from stale state: after the coordinator calls
            # set_context(task=World) and continues this sub-agent,
            # {{ task }} would still say the previous task while the task
            # text says "World" — two contradicting instructions. Vars the
            # sub-agent set itself survive (see merge_parent_context_vars).
            try:
                context_vars = await manager.refresh_sub_context_vars(
                    user_id=user_id,
                    sub_session_id=instance_id,
                    sub_session_data=sub_session_data,
                    parent_agent=params.get("_agent"),
                    parent_session_id=parent_session_id,
                )
            except Exception as e:
                # None, not {}: `_prepare_agent` then reads the sub-session's own snapshot.
                # An empty dict rendered the prompt with no vars at all.
                logger.warning(f"Could not restore context_vars for continued sub-agent: {e}")
                context_vars = None

            user_id = await self._prepare_agent(
                agent, manager, session_service, params,
                parent_session_id=parent_session_id, instance_id=instance_id,
                agent_name=agent_type, context_vars=context_vars,
            )

            if status:
                await status.progress(f"Continuing {agent_type} with new message...")

            _register_request_user(sub_request_id, user_id)
            run.update(agent=agent, request_id=sub_request_id)

            result_text = await self._run_in_turn(
                agent, manager,
                parent_session_id=parent_session_id, instance_id=instance_id,
                task=message, request_id=sub_request_id,
                model_tier=model_tier, run=run, tool_bindings=tool_bindings,
                pauses_for=None if background else parent_request_id, status=status,
                caller_token=params.get("_cancellation_token"),
            )
            refused = await self._answer_refused_run(run, manager, parent_session_id, instance_id, status)
            if refused is not None:
                settled = True
                # refused before it started: the copy is what it read back, as stored -- and the lock on
                # it is still this call's own (_let_go_of_the_session lets go of it below)
                self._let_go_of_history(agent, instance_id, opening, True, holder=sub_request_id)
                return refused

            user_id = manager._extract_user_id(parent_session_id, params)
            llm_profile = agent.agent_config.default_llm_profile
            saved = await session_service.save_session(
                agent=agent,
                user_id=user_id,
                session_id=instance_id,
                agent_name=agent_type,
                llm_profile=llm_profile,
                was_new_session=False,  # Updating existing session
                after_run=True,
            )
            self._let_go_of_history(agent, instance_id, opening, saved)
            logger.debug(f"Saved continued sub-agent session {instance_id} with messages")

            messages = sub_session_data.get("messages", [])
            new_message_count = len(messages) + 2  # existing + user + assistant

            await manager.update_sub_session_metadata(
                parent_session_id=parent_session_id,
                sub_session_id=instance_id,
                last_used=datetime.now(UTC).isoformat(),
                message_count=new_message_count,
                status=_blocking_ending(result_text),
            )
            settled = True
            # paused: stopped for a message to the caller, the instance open for a continue (_consume_run)
            outcome = "paused" if run.get("paused") else _outcome_status(result_text)

            if status:
                # Same as the create path: an aborted continuation must
                # not leave a green line behind.
                if outcome not in ("completed", "paused"):
                    await status.error(
                        f"Sub-agent {instance_id} ({agent_type}): "
                        f"{result_text[:70]}")
                else:
                    await status.end(
                        f"Continued sub-agent {instance_id} (type: {agent_type}), "
                        f"{len(result_text)} chars")

            return {
                "instance_id": instance_id,
                "status": "completed",          # lifecycle: the run is over
                "outcome": outcome,  # verdict: how it ended
                "result": result_text,
                "message_count": len(messages) + 2,  # existing + user + assistant
                "agent_type": agent_type,
                **_ran_on(run),
            }
        except (Exception, asyncio.CancelledError) as error:
            if not settled:
                await self._store_blocking_abort(manager, parent_session_id, instance_id, error)
            aborted = True
            raise
        finally:
            try:
                # The session's lock, if the run did not let go of it (it never started)
                await self._let_go_of_the_session(agent, instance_id, sub_request_id)
                if aborted and read_back:
                    # after the lock: held by this call, the save after an aborted run would leave the copy.
                    # Not a copy that was never read back: saved, a stale one replaced a newer stored one.
                    await self._let_go_after_abort(agent, session_service, user_id, instance_id, agent_type,
                                                   opening)
            finally:
                # ALWAYS release lock, even on error (CRITICAL for preventing deadlock) -- also when a second
                # cancel ends the save above
                async with self._running_lock:
                    if not background:
                        # A background run keeps it until its job's ending is stored (`_finish_job`, same
                        # task): let go of here, a continue in between reopened the instance and the stale
                        # ending was written over it -- or replaced the job, whose entry the old ending took.
                        self._release_slot(instance_id)
                    self._blocking_runs.pop(instance_id, None)
                logger.debug(f"Released running lock for sub-agent {instance_id}")

    def _refuse_if_running(self: SubAgentManagerServer, instance_id: str, *, own_job: bool = False) -> None:
        """Raise when the instance runs here: a run holds its slot, or a background job of it has not
        ended -- its task takes the slot only once it runs, and a continue in that moment ran beside it
        on the same transcript. *own_job*: the caller is that job's run. No await in here: the check
        and what the caller does next are one step."""
        if instance_id in self._running_agents:
            raise (CallerMistake if self._slot_has_a_run(instance_id) else ValueError)(
                f"Sub-agent '{instance_id}' is already running. "
                "Cannot execute the same sub-agent instance concurrently. "
                "Wait for current execution to complete."
            )
        if not own_job and self._async_jobs.get(instance_id, {}).get("status") in ("pending", "running"):
            raise CallerMistake(
                f"Sub-agent '{instance_id}' is already running in the background. "
                "Wait for it with 'wait' or 'poll' before you continue it.")

    async def _start_async_continue(
        self: SubAgentManagerServer, validated: _ValidatedContinue, params: dict[str, Any], status: Any,
    ) -> dict[str, Any]:
        """continue(blocking=false): the run goes on as a background job, as a create(blocking=false)
        does -- poll, wait, wait_all and cancel see it, wake_when_done wakes the caller at its end.
        Several instances continued this way run side by side; one instance still runs once at a time."""
        instance_id = validated.instance_id
        async with self._async_jobs_lock:
            self._refuse_if_running(instance_id)
            # replaces the ending of an earlier job of it, as a blocking continue does
            task_handle, reads = _background_job(self._execute_async_continue(validated, params))
            self._async_jobs[instance_id] = {
                "instance_id": instance_id,
                "status": "running",
                "agent_type": validated.agent_type,
                "task": validated.message,
                "parent_session_id": validated.parent_session_id,
                "started_at": datetime.now(UTC).isoformat(),
                "completed_at": None,
                "result": None,
                "error": None,
                "task_handle": task_handle,
                "_reads": reads,
            }
            self._stop_with_caller(instance_id, params)
        if status:
            await status.end(f"Continuing {instance_id} in the background")
        return {
            "instance_id": instance_id,
            "status": "running",
            "agent_type": validated.agent_type,
            "message": await self._async_started_message(params, validated.parent_session_id, validated.manager),
        }

    async def _execute_async_continue(
        self: SubAgentManagerServer, validated: _ValidatedContinue, params: dict[str, Any],
    ) -> None:
        """The task of a continue(blocking=false): the continue's own run, then the job's ending
        (`_finish_job`), as `_execute_async_job` records a create's."""
        instance_id = validated.instance_id

        def now() -> str:
            return datetime.now(UTC).isoformat()

        try:
            answer = await self._run_blocking_continue(
                instance_id=instance_id, message=validated.message,
                parent_session_id=validated.parent_session_id, params=params,
                session_service=validated.session_service, manager=validated.manager,
                user_id=validated.user_id, sub_session_data=validated.sub_session_data,
                agent_type=validated.agent_type, agent=validated.agent, status=None,
                model_tier=validated.model_tier, tool_bindings=validated.tool_bindings,
                background=True,
            )
        except asyncio.CancelledError:
            # the run saved what it had (_run_blocking_continue's finally); the ending is the job's
            bell = await self._finish_job(instance_id, params, "cancelled", drop_task=True,
                                          stored={"status": "cancelled", "completed_at": now()})
            if bell is not None:
                await bell()
            raise
        except SubAgentLimitReached as error:
            # as a blocking continue answers it (_limit_reached): the reopen was refused, the stored status
            # stays what it was, and the reason goes without the ids behind it
            limit_answer = await self._limit_reached(error, None)
            bell = await self._finish_job(instance_id, params, "failed", manager=validated.manager, stored={},
                                          error=limit_answer["error"], error_type="limit_reached")
        except Exception as error:
            _log_failure(logger, "continue_sub_agent (background)", error)
            bell = await self._finish_job(instance_id, params, "failed", error=str(error),
                                          stored={"status": "failed", "completed_at": now(), "error": str(error)})
        else:
            if answer.get("status") == "error":  # refused before it started (_answer_refused_run)
                refusal: dict[str, Any] = {"error": answer.get("error"), "error_type": answer.get("error_type")}
                bell = await self._finish_job(instance_id, params, "failed", manager=validated.manager,
                                              stored={"status": "failed", "completed_at": now(), **refusal},
                                              **refusal)
            else:
                outcome, result_text = answer["outcome"], answer["result"]
                job_status = constants._ABORTED_AS.get(outcome, "completed")
                failure = {} if job_status == "completed" else {"error": result_text[:2000]}
                bell = await self._finish_job(
                    instance_id, params, job_status, manager=validated.manager,
                    stored={"last_used": now(), "status": "active" if job_status == "completed" else job_status,
                            **failure},
                    outcome=outcome, result=result_text, **_ran_on(answer), **failure,
                )
        if bell is not None:
            await bell()

    async def _handle_continue(self: SubAgentManagerServer, params: dict[str, Any]) -> dict[str, Any]:
        """Handle 'continue' operation - continue existing sub-agent."""
        status = params.get("_status") if params else None

        if not params:
            if status:
                await status.error("Continue: params is None")
            return {"status": "error", "error": "Invalid parameters (None)"}

        try:
            validated = await self._validate_continue_request(params, status)
            if isinstance(validated, dict):
                return validated
            if not validated.blocking:
                return await self._start_async_continue(validated, params, status)

            return await self._run_blocking_continue(
                instance_id=validated.instance_id, message=validated.message,
                parent_session_id=validated.parent_session_id, params=params,
                session_service=validated.session_service, manager=validated.manager,
                user_id=validated.user_id, sub_session_data=validated.sub_session_data,
                agent_type=validated.agent_type, agent=validated.agent, status=status,
                model_tier=validated.model_tier, tool_bindings=validated.tool_bindings,
            )

        except SubAgentLimitReached as e:
            # the reopen takes a place: refused like a create, not reported as a crash
            return await self._limit_reached(e, status, instance_id=params.get("instance_id"))
        except Exception as e:
            _log_failure(logger, "continue_sub_agent", e)
            if status:
                await status.error(f"Failed to continue sub-agent: {str(e)}")
            return {
                "status": "error",
                "error": str(e)
            }
