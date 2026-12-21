"""The run of a request: its entry (run_events) and the three phases it drives (_run_events).

run_events is how every caller runs the agent: the role gate before anything is written, the
session's metadata, the LLM the run goes out on (an override, its tier's model, the caller's), the
status forwarder and the run's context variables. _run_events registers the request, takes the
session's lock and drives Phase 1 and Phase 3 (run_phases.py) around Phase 2, the step loop
(llm_loop/). With them: the session presence the request holds for as long as it runs, and the
request ids a run hands out.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

from ....core import turn_runs
from ....core.cancellation import get_cancellation_manager
from ....core.session_presence import SessionBusy, presence_for
from ....utils.id import short_id
from ....llm.model_tiers import (
    ADVANCED, MODEL_TIERS, WORKER, current_llm_tiers, own_tier, settled_tier, without_normal,
    without_own_profile)
from ....llm.models import ChatMessage, LLMClient, task_text as task_text_of
from ....llm.structured_output import ResponseFormat
from ....tools.status import (
    status_scope,
    status_bus,
    current_request_id
)
from ..components.status_forwarding import StatusEventForwarder, relay_run_event, run_said
from ..refusals import SESSION_LOCKED

if TYPE_CHECKING:
    from ..server import Agent

logger = logging.getLogger(__name__)


class RunMixin:
    """The run's entry and its orchestration (see the module docstring).

    Relies on Agent.__init__ for ``name``, ``system_config``, ``agent_config``, ``timeouts``,
    ``_session_tracker``, ``_request_manager``, ``_hook_manager``, ``_presence_holds`` and
    ``_internal_tool_counter`` with its lock.
    """

    async def run_events(
        self: Agent,
        task: Union[str, ChatMessage],
        request_id: Optional[str] = None,
        session_id: Optional[str] = None,
        llm_override: Optional[LLMClient] = None,
        llm_profile_info_override: Optional[str] = None,
        use_advanced_model: bool = False,
        response_format: Optional[ResponseFormat] = None,
        tool_bindings: Optional[dict] = None,
        tool_scope: Optional[list] = None,
        skills: Optional[list] = None,
        pauses_for: Optional[str] = None,
        model_tier: Optional[str] = None,
        llm_tiers: Optional[dict] = None,
    ):
        """Run the agent and yield structured events for UI streaming.

        Args:
            task: Either a string task description or a ChatMessage with multimodal content
            request_id: Optional request ID for tracking
            session_id: Optional session ID for conversation history
            llm_override: Optional LLM client to use instead of self.llm (for per-request profile overrides)
            llm_profile_info_override: Optional profile info string for status display (e.g., "turbo:openai_httpx/gpt-5-nano")
            use_advanced_model: The advanced tier, as ``model_tier="advanced"``
            response_format: Optional structured output for this run's FINAL answer (the step without
                tool calls): sent as the provider's field on every step of the run where the step's
                LLM takes it, described in the conversation where it does not and the format allows
                the prompt fallback, refused otherwise. The final answer is validated, and sent back
                once for correction; its ``final`` event carries it unformatted (content_format "json").
            tool_bindings: ``{tool pattern: {parameter: value}}`` this run's tool calls are held to
                (components/tool_bindings.py) -- also those of a model call that is a run of its own. None: none.
                The caller that resumes a session passes them again; a run never takes over its caller's.
            tool_scope: layers of tool patterns this run's tool calls are narrowed to (components/tool_scope.py):
                a call runs only when every layer has a pattern that matches its tool. None: the allowlist alone.
                Like tool_bindings, the caller passes it again for every run, and no run takes over its caller's.
            skills: skill names this run has on top of the agent's configured ``always`` skills: their bodies
                are appended to the system prompt of each of its model calls. An unknown name is refused.
            pauses_for: the id of the tool call whose caller waits for this run (a blocking sub-agent's). The run
                pauses at its next step once the person wrote to that call's run, or to the run that one is waited
                for by (and so on up, session_tree.written_above): it ends with an answer starting "Paused:", its
                session kept, and the caller is free to read the message. None: never.
            model_tier: the tier the run is on, "worker", "normal" or "advanced" (llm/model_tiers.py). None: the
                agent's own (agent_config.model_tier) as a sub-agent, else normal.
            llm_tiers: what the session chose for the tiers (model_tiers.run_tiers), for the sub-agents the run
                starts. Passed by whoever starts a person's run, ``{}`` for no choice; None: a run inside another,
                which hands on what that one holds.
        """
        if response_format is not None and not isinstance(response_format, ResponseFormat):
            # A dict would pass for "no field" at every client and then fail deep in the loop.
            raise TypeError(f"response_format must be a ResponseFormat, not {type(response_format).__name__}")
        if tool_bindings is not None:
            from ..components.tool_bindings import form_problem

            problem = form_problem(tool_bindings)
            if problem:
                # Ignored, they would leave the run free where its caller meant to hold it.
                raise ValueError(problem)
        if tool_scope is not None:
            from ..components.tool_scope import form_problem as scope_problem

            problem = scope_problem(tool_scope)
            if problem:
                raise ValueError(problem)
        if skills is not None:
            skills = self._run_skills(skills)
        if model_tier is not None and model_tier not in MODEL_TIERS:
            raise ValueError(f"model_tier must be one of {', '.join(MODEL_TIERS)}, not {model_tier!r}")

        # Generate request ID if not provided
        if request_id is None:
            request_id = short_id()

        # Role gate (metadata.min_role) -- before anything of the run is written:
        # the metadata below, the request registration, the session lock. The
        # endpoints refuse earlier with a 403; this is the backstop for every
        # path that reaches an agent without one (SAM, agent as a tool,
        # stategraph, agent-cli woken for a session). Refused the way the lock
        # refusal in _run_events is: an error, then the end.
        refusal = self._refusal_event(request_id, session_id)
        if refusal:
            yield refusal
            yield {"type": "end"}
            return

        # Track if this is a newly generated session
        was_new_session = not session_id
        
        # If no session_id provided, generate one and persist empty history
        if not session_id:
            session_id = short_id()

        # CRITICAL: Set session metadata for newly generated sessions AND ensure it exists for existing ones
        # This ensures user_id is available for tool execution even in sub-agents
        if self._session_tracker:
            existing_metadata = self._session_tracker.get_session_metadata(session_id)
            if not existing_metadata:
                # Extract user_id from the request ownership map
                # (populated by API layer / tool execution / sub_agent_manager)
                from ....core.request_context import get_request_user
                user_id = get_request_user(request_id)
                
                # Use agent's default llm_profile for metadata
                effective_llm_profile = self.agent_config.default_llm_profile if self.agent_config else "normal"
                self._session_tracker.set_session_metadata(session_id, {
                    "user_id": user_id,
                    "agent_name": self.name,
                    "llm_profile": effective_llm_profile
                })
                if was_new_session:
                    logger.debug(f"Set session metadata for new session {session_id}: user_id={user_id}")
                else:
                    logger.debug(f"Set session metadata for existing session {session_id} (was missing): user_id={user_id}")

        # Handle Union[str, ChatMessage] input
        initial_message: Optional[ChatMessage] = task if isinstance(task, ChatMessage) else None
        task_text = task_text_of(task)  # for logging/tracking

        # Create suffixed request IDs for coordinator and worker so their
        # status messages can be correlated separately while still linking
        # back to the base request_id. Use the Agent's centralized counter
        # to ensure monotonic, global numbering across components.
        coordinator_request_id = await self.next_internal_tool_request_id(request_id) if request_id else None
        worker_request_id = await self.next_internal_tool_request_id(request_id) if request_id else None

        # The tier the run is on, and its model where that is not the agent's own client: what the session
        # chose for the tier, or the agent's own chain for it (llm/model_tiers.py). An override passed in is a
        # choice made for this very run and stands.
        from ....core.request_context import current_run_session
        sub_run = llm_tiers is None and current_run_session.get() is not None  # still the caller's
        if llm_tiers is not None:
            tiers = without_own_profile(llm_tiers, self.agent_config)
        elif llm_override is not None or not (self.agent_config and self.agent_config.inherit_parent_llm):
            tiers = without_normal(current_llm_tiers.get())  # off the chat's model, and so is what it starts
        else:
            tiers = current_llm_tiers.get() or {}
        tier = settled_tier(ADVANCED if use_advanced_model else model_tier,
                            own_tier(self.agent_config) if sub_run else None, tiers)
        use_advanced_model = tier == ADVANCED
        on_worker = False
        if llm_override is None:
            of_tier = self._llm_for_tier(tier, tiers)
            if of_tier is not None:
                llm_override, llm_profile_info_override = of_tier
                on_worker = tier == WORKER
        elif tier == WORKER:
            on_worker = True    # its model built by the caller (a workflow step's llm_params): the same fallbacks

        # What the caller itself was switched to (agent_config.inherit_parent_llm),
        # where nothing above decided: no override passed in, no model picked for
        # the tier, no chain of the agent's own for it.
        if llm_override is None:
            from_caller = self._llm_from_caller()
            if from_caller is not None:
                llm_override, llm_profile_info_override = from_caller

        # Wire LLM hooks to llm_override if provided (per-request LLM clients
        # won't have hooks from __init__ since they are freshly created)
        if llm_override is not None and self._hook_manager:
            self._hook_manager.wire_llm_hooks(llm_override)

        # Set per-agent app identity on override LLMs (they bypass __init__'s
        # set_app_title call since they are freshly created by CLI --llm or
        # use_advanced_model).
        if llm_override is not None and hasattr(llm_override, 'set_app_title'):
            llm_override.set_app_title(self.name)

        # The run sets its request id, its user and its session in the context it runs in -- the
        # caller's: this generator runs in whoever iterates it. Its cleanup resets
        # them once a conversation context was built; a setup that failed before, or
        # a consumer that closed the stream early, left them to the caller. What they
        # were is what they are again when this generator ends -- and at "end", its
        # last event: a consumer that stops there (app, agent_service) never closes
        # it, and the garbage collector closes it in another task.
        from ....core.request_context import (OutsideContent, current_outside_content, current_run_agent,
                                              current_run_skills, current_run_pauses_for,
                                              current_run_user, current_tool_bindings, current_tool_scope)
        from ..components.session_tree import pauses_for_caller, stops_pausing
        from ..components.tool_scope import scope_of
        request_before, user_before = current_request_id.get(), current_run_user.get()
        session_before, bindings_before = current_run_session.get(), current_tool_bindings.get()
        scope_before, skills_before = current_tool_scope.get(), current_run_skills.get()
        agent_before, pauses_before = current_run_agent.get(), current_run_pauses_for.get()
        outside_before, tiers_before = current_outside_content.get(), current_llm_tiers.get()
        # What can raise comes before the vars are set: set, only the finally below puts them back.
        scope = scope_of(tool_scope)
        # a sub-agent's run: what it says, for a viewer of its session
        from ....core.request_context import get_request_user
        meta = (self._session_tracker.get_session_metadata(session_id) if self._session_tracker else None) or {}
        said = run_said(request_id, session_id, self.name, meta.get("user_id") or get_request_user(request_id))
        # Create and start status forwarder BEFORE entering status_scope context managers
        # This ensures the forwarder is subscribed to status_bus before any START events are generated
        # Fixes race condition where status_scope generates events before forwarder is ready.
        # Started after what can raise above: only the finally below stops it again.
        status_forwarder = StatusEventForwarder()
        await status_forwarder.start_forwarding(request_id)
        # Set here, before anything of the run can call a tool, and to None for a run without: a run started in a
        # copy of this context binds its own (a SAM sub-agent takes these over explicitly, tool_bindings.inherited).
        current_tool_bindings.set(tool_bindings or None)
        current_outside_content.set(OutsideContent(outside_before))
        current_tool_scope.set(scope)
        current_run_skills.set(tuple(skills) if skills else None)
        current_run_pauses_for.set(pauses_for or None)
        current_llm_tiers.set(tiers or None)
        try:
            if pauses_for:
                pauses_for_caller(request_id, pauses_for)
            # Pass status_scope parameters to _run_events which will open them AFTER
            # sending the 'start' event - this ensures frontend has currentRequestId
            # before any status events arrive
            async with contextlib.aclosing(self._run_events(
                    task_text,
                    request_id=request_id,
                    session_id=session_id,
                    coordinator_request_id=coordinator_request_id,
                    worker_request_id=worker_request_id,
                    initial_message=initial_message,
                    llm_override=llm_override,
                    llm_profile_info_override=llm_profile_info_override,
                    status_forwarder=status_forwarder,
                    use_advanced_model=use_advanced_model,
                    response_format=response_format,
                    on_worker=on_worker,
                )) as events:
                async for event in events:
                    relay_run_event(status_forwarder, event, self.name)
                    if said is not None:
                        said.add(event)
                    if event.get("type") == "end":
                        current_request_id.set(request_before)
                        current_run_user.set(user_before)
                        current_run_session.set(session_before)
                        current_run_agent.set(agent_before)
                        current_tool_bindings.set(bindings_before)
                        current_outside_content.set(outside_before)
                        current_tool_scope.set(scope_before)
                        current_run_skills.set(skills_before)
                        current_run_pauses_for.set(pauses_before)
                        current_llm_tiers.set(tiers_before)
                        if pauses_for:
                            stops_pausing(request_id)
                    yield event
        except GeneratorExit:
            # Generator is being closed early - clean exit without error
            raise
        finally:
            if said is not None:
                said.end()
            # Always remove the status_forwarder's handler from the global
            # status_bus. _finalize_request only does this when a context was
            # built (context.status_forwarder), so failure paths that return
            # before context assignment - session-lock failure, 'No LLM
            # available', any exception in _initialize_request_and_conversation
            # - would otherwise leak the handler permanently (it accumulates on
            # the shared bus and every future publish() invokes the dead
            # handler). stop_forwarding() is idempotent, so the normal-path
            # call inside _finalize_request remains harmless.
            try:
                await status_forwarder.stop_forwarding()
            except Exception as e:
                logger.debug(f"Failed to stop status_forwarder for {request_id}: {e}")
            current_request_id.set(request_before)
            current_run_user.set(user_before)
            current_run_session.set(session_before)
            current_run_agent.set(agent_before)
            current_tool_bindings.set(bindings_before)
            current_outside_content.set(outside_before)
            current_tool_scope.set(scope_before)
            current_run_skills.set(skills_before)
            current_run_pauses_for.set(pauses_before)
            current_llm_tiers.set(tiers_before)
            if pauses_for:
                stops_pausing(request_id)

    def _run_skills(self: Agent, skills: list) -> list[str]:
        """The skill names a run asks for, checked: each a known skill's name, or ``<plugin>/<skill>`` for the skill
        of that name that lies in that plugin's ``skills/`` folder. Raises ValueError naming one that is not
        installed -- a run that silently lacked the knowledge it was handed would answer without it."""
        from agent_system.skills.registry import configured_skill_registry

        if not isinstance(skills, (list, tuple)) or not all(isinstance(name, str) and name for name in skills):
            raise ValueError("skills must be a list of skill names")
        registry = configured_skill_registry(self.system_config)
        names: list[str] = []
        for ref in skills:
            plugin, _, name = ref.rpartition("/")
            skill = registry.get(name)
            if skill is None or (plugin and skill.path.parent.parent.name != plugin):
                known = ", ".join(s.name for s in registry.list_skills() if not s.user_only)
                raise ValueError(f"skill {ref!r} is not installed (known: {known or 'none'})")
            if name not in names:
                names.append(name)
        return names

    async def _run_events(
        self: Agent,
        task: str,
        request_id: str,
        session_id: str,
        coordinator_request_id: str,
        worker_request_id: str,
        initial_message: Optional[ChatMessage] = None,
        llm_override: Optional[LLMClient] = None,
        llm_profile_info_override: Optional[str] = None,
        status_forwarder: Optional[StatusEventForwarder] = None,
        use_advanced_model: bool = False,
        response_format: Optional[ResponseFormat] = None,
        on_worker: bool = False,
    ):
        """
        Core agent execution loop - orchestrates LLM conversation with tool usage.

        Three focused phases (see docs/refactoring_plan.md):
        1. Initialize: _initialize_request_and_conversation() - Setup and context building
        2. Execute: _execute_llm_loop() - Main LLM interaction loop with tool execution
        3. Finalize: _finalize_request() - Cleanup and persistence

        This orchestration method is now <150 LOC, delegating complex logic to focused helpers.

        Args:
            task: Text task description (may be empty if initial_message is provided)
            request_id: Request ID for tracking and cancellation
            session_id: Session ID for conversation history persistence
            coordinator_request_id: Request ID for coordinator status scope
            worker_request_id: Request ID for worker status scope
            initial_message: Optional ChatMessage with multimodal content
            llm_override: Optional LLM client override
            llm_profile_info_override: Optional profile info for status display
            status_forwarder: Pre-created status event forwarder (created before status_scope)

        Yields:
            Dict events: start, heartbeat, thinking, status, tool_*, final, error, cancelled, end
        """
        # Initialize state variables for access in finally block
        step = 0
        context = None
        messages = None
        checkpoint_loop: Optional[asyncio.Task] = None
        results: Dict[str, Any] = {"task": task, "calls": []}
        turn: Optional[turn_runs.Turn] = None

        # Register this request BEFORE emitting start event so appends work immediately
        request_entry = {
            "cancel": asyncio.Event(),
            "message_event": asyncio.Event(),
            "appended": []
        }
        self._request_manager.register_active_request(request_id, request_entry)
        self._session_tracker.register_request(request_id, session_id, request_entry)

        # Try to acquire session lock to prevent parallel requests on same session
        # This prevents race conditions when multiple browser tabs access the same session
        session_lock_timeout = self.timeouts.session_lock_timeout if self.timeouts else 5.0
        try:
            lock_acquired = await self._session_tracker.acquire_session_lock(
                session_id, request_id, timeout=session_lock_timeout)
        except BaseException:
            # Cancelled while waiting (client gone): the request was registered
            # above and nothing below runs to unregister it.
            self._request_manager.unregister_active_request(request_id)
            self._session_tracker.unregister_request(request_id)
            raise
        if not lock_acquired:
            # Another request is already processing this session
            is_locked, owner = self._session_tracker.check_session_locked(session_id)
            error_msg = f"Session {session_id} is currently locked by another request ({owner}). Please wait for that request to complete."
            logger.warning("Request %s failed to acquire lock for session %s (owner: %s)", 
                         request_id, session_id, owner)
            
            # CRITICAL: Clean up the request registration since we're aborting
            # Without this, the request stays registered as "active" forever
            self._request_manager.unregister_active_request(request_id)
            self._session_tracker.unregister_request(request_id)
            
            yield {"type": "error", "message": error_msg, "request_id": request_id, "error_type": SESSION_LOCKED}
            yield {"type": "end"}
            return

        # Emit start event BEFORE opening status_scope contexts
        # This ensures frontend has currentRequestId set before any status events arrive
        started = False
        try:
            yield {"type": "start", "task": task, "request_id": request_id, "session_id": session_id}
            started = True
        finally:
            if not started:
                # Closed at its first event (a client gone at once): nothing below runs, the
                # finally that ends a run included, and the session stayed held for good by a
                # run that never ran. Let go of it as a refused request does.
                self._request_manager.unregister_active_request(request_id)
                self._session_tracker.unregister_request(request_id)

        # Now open status_scope contexts - their START events will arrive AFTER the start event.
        # Entered before the block they cover, and guarded like the start event: entering one
        # publishes, and a cancel or an error there came before the try whose finally ends a run
        # -- the request stayed registered and its session held for good.
        scopes = contextlib.AsyncExitStack()
        try:
            status_coordinator = await scopes.enter_async_context(
                status_scope(status_bus, f"{self.name}_coordinator", coordinator_request_id))
            status_worker = await scopes.enter_async_context(
                status_scope(status_bus, f"{self.name}_worker", worker_request_id))
        except BaseException as error:
            self._request_manager.unregister_active_request(request_id)
            self._session_tracker.unregister_request(request_id)  # lets go of the session's lock too
            # A scope already open is told why it ends, as `async with` would tell it
            await scopes.__aexit__(type(error), error, error.__traceback__)
            raise
        async with scopes:
            try:
                # The checkpoint loop: started with the session held, first thing in the
                # try whose finally (_finalize_request) stops it -- this one, the loop this
                # run started. Started before the lock (in run_events, as it was), a
                # request refused there registered a loop of its own between two runs,
                # and the run after it went without one once that request cleaned up.
                checkpoint_loop = self._start_checkpoint_loop(session_id)

                # Session presence: held from here on, not from the first LLM
                # call -- whoever lets go of the endpoint's hold meanwhile (a
                # client that disconnects) would leave the session looking idle
                # while this run has it, and a direct message would wake a
                # second run of it.
                self._presence_hold(session_id, request_id)

                # Told as a run (core/turn_runs.py): who works, on what, below whom. The session the context
                # names here is still the caller's -- this run sets its own in Phase 1: the turn that started
                # this one, none for a turn of its own.
                from ....core.request_context import current_run_session, run_is_attended
                above = current_run_session.get() or ""
                turn = await turn_runs.started(
                    agent=self.name, system_config=self.system_config, session_id=session_id,
                    user_id=str((self._session_tracker.get_session_metadata(session_id) or {}).get("user_id") or ""),
                    task=task or (task_text_of(initial_message) if initial_message is not None else ""),
                    parent=above, attended=run_is_attended(request_id),
                    request_id=request_id)

                # Phase 1: Initialize request and build conversation context
                try:
                    context = await self._initialize_request_and_conversation(
                        task=task,
                        request_id=request_id,
                        session_id=session_id,
                        initial_message=initial_message,
                        llm_override=llm_override,
                        status_forwarder=status_forwarder
                    )
                except RuntimeError as e:
                    # LLM not available - emit error and end stream
                    results.setdefault("errors", []).append(str(e))
                    yield {"type": "error", "message": str(e), "request_id": request_id}
                    yield {"type": "end"}
                    return

                # Helper function to yield any pending status events from per-request forwarder
                def yield_pending_status_events():
                    if context and context.status_forwarder:
                        events = context.status_forwarder.get_pending_events()
                        for event in events:
                            yield event

                # CRITICAL: Give the forwarder task CPU time to process queued events
                # During Phase 1 (synchronous initialization), the forwarder task may not
                # have had a chance to read events from its queue. This sleep allows it to catch up.
                await asyncio.sleep(0)
                
                # CRITICAL: Yield any pending status events from Phase 1 initialization
                # This ensures START events from status_scope are delivered before LLM loop
                for status_event in yield_pending_status_events():
                    yield status_event

                # Track messages from context for updates during loop
                messages = context.messages
                # what earlier turns of this session read counts for this run (data_notice)
                from ..components.data_notice import record_outside_content_in
                record_outside_content_in(messages)

                # Phase 2: Execute main LLM loop with tool execution
                loop_generator = self._execute_llm_loop(
                    context=context,
                    request_id=request_id,
                    session_id=session_id,
                    status_coordinator=status_coordinator,
                    status_worker=status_worker,
                    llm_override=llm_override,
                    llm_profile_info_override=llm_profile_info_override,
                    use_advanced_model=use_advanced_model,
                    response_format=response_format,
                    on_worker=on_worker,
                )

                async with contextlib.aclosing(loop_generator) as loop_generator_closed:
                    async for event in loop_generator_closed:
                        if "step" in event:
                            step = event.get("step", step)

                        # Capture summary and errors from events -- before the yield:
                        # a consumer may stop reading at an error (sub_agent_manager
                        # and stategraph do), and the finalize, its status line and
                        # the session end hooks must still know of it.
                        if event.get("type") == "final" and "summary" in event:
                            results["summary"] = event["summary"]
                        elif event.get("type") == "error":
                            results.setdefault("errors", []).append(event.get("message", "Unknown error"))
                        elif event.get("type") == "thinking_complete" and event.get("model"):
                            # The model that answered, a fallback's included: the worker's end line names it.
                            models = results.setdefault("models", [])
                            if event["model"] not in models:
                                models.append(event["model"])

                        yield event

                        # Yield any pending status events after each main event
                        # This ensures status messages are delivered in real-time, not batched at the end
                        for status_event in yield_pending_status_events():
                            yield status_event

                        # Track messages updates from context during loop execution
                        if context:
                            messages = context.messages

            except Exception as e:
                logger.exception("Agent execution failed with exception:")
                # Into the results like every error event of the loop, and before
                # the yield (a consumer may stop reading there): unrecorded, the
                # finalize reported the crashed run "completed" and the session
                # end hooks saw no error.
                results.setdefault("errors", []).append(f"Agent execution failed: {e}")
                # Whether the run had been cancelled, read before the
                # cancel_request below: it cancels the run's own token too (its
                # tools and background work stop on it), and the finalize would
                # then report every crash a consumer reads past as a cancel.
                crash_token = get_cancellation_manager().get_token(request_id)
                results["cancelled"] = bool(crash_token is not None and crash_token.is_cancelled)
                # Why it was cancelled, as a cancelled event says it: a run the process stop (SHUTDOWN) cut short is
                # resumed by its caller, also when it crashed on its way out (a tool gone under it).
                reason = crash_token.reason if crash_token is not None else None
                yield {"type": "error", "message": f"Agent execution failed: {e}",
                       **({"cancel_reason": reason} if reason else {})}
                
                # CRITICAL: Cancel all sub-requests when parent agent fails
                # This ensures sub-agents don't continue running when the parent has an error
                # Uses prefix matching: request_id "abc123" will cancel "abc123_sub_xxx" etc.
                cancellation_manager = get_cancellation_manager()
                cancelled_count = cancellation_manager.cancel_request(request_id)
                if cancelled_count:
                    logger.info(f"Cancelled {cancelled_count} sub-request(s) due to parent agent error")
            finally:
                # Phase 3: Finalize and cleanup
                # Note: This runs even if generator is closed early, but we can't yield in that case
                try:
                    await self._finalize_request(
                        request_id=request_id,
                        session_id=session_id,
                        status_coordinator=status_coordinator,
                        status_worker=status_worker,
                        context=context,
                        messages=messages if messages else (context.messages if context else None),
                        results=results,
                        step=step,
                        checkpoint_loop=checkpoint_loop,
                    )
                finally:
                    # The run's live state, once nothing runs the session any more:
                    # now, or when the background job around this run has ended.
                    self._release_live_state(session_id)
                    # Session presence: after the save, so input still waiting
                    # wakes the session and the woken run finds the whole
                    # conversation on disk -- and in a finally, because a
                    # cancelled save (client gone) must not leave the session
                    # looking like it still runs. Called directly: this finally runs under
                    # the client's cancel, and an await here would be cancelled before the
                    # release starts (measured: 1 of 30 disconnects released).
                    self._presence_release(request_id)
                    # The run's end, told like the release: without an await this finally could lose to a cancel.
                    # "cancelled" is in the results once the finalize got that far, and of a run that crashed
                    # after it was stopped; one whose finalize was cut short has neither answer nor error.
                    turn_runs.ended(turn, session_id, results, bool(results.get("cancelled")))

            # Yield final status events and end marker
            # These won't execute if generator was closed early (GeneratorExit), which is fine
            if 'yield_pending_status_events' in locals():
                for status_event in yield_pending_status_events():
                    yield status_event

            yield {"type": "end"}

    def _presence_hold(self: Agent, session_id: str, request_id: str) -> None:
        """Session presence (core/session_presence/): the request holds its
        session for as long as it runs -- from its start, not from its first
        LLM call. A client that disconnects while the run is still setting
        itself up lets go of the endpoint's hold, and the session would look
        idle while it runs on: a direct message would wake a second run of it."""
        presence = presence_for(self.system_config)
        if presence is None or not session_id or request_id in self._presence_holds:
            return
        try:
            metadata = self._session_tracker.get_session_metadata(session_id) or {}
            user_id = metadata.get("user_id")
            if not user_id:
                from ....core.request_context import get_request_user
                user_id = get_request_user(request_id)
            held = None
            try:
                if presence.hold(session_id, user_id, self.name, run=request_id):
                    held = (presence, session_id, user_id)
            except SessionBusy as busy:
                # Forced past the refusal at the entry point. The input waiting
                # belongs to the process that holds the session.
                logger.warning("%s; this request runs it unheld", busy)
            self._presence_holds[request_id] = held
        except Exception as e:
            logger.warning("Session presence: holding %s failed: %s", session_id, e)

    def _presence_step(self: Agent, session_id: str, request_id: str) -> None:
        """Every LLM call takes the input waiting for the session -- the pre-LLM
        hooks hand it over -- as long as this request holds the session."""
        self._presence_hold(session_id, request_id)
        held = self._presence_holds.get(request_id)
        if not held:
            return
        presence, sid, user_id = held
        try:
            presence.take_pending(sid, user_id)
        except Exception as e:
            logger.warning("Session presence: step of %s failed: %s", session_id, e)

    def _presence_release(self: Agent, request_id: str) -> None:
        held = self._presence_holds.pop(request_id, None)
        if held is None:
            return
        presence, session_id, user_id = held
        try:
            presence.release(session_id, user_id)
        except Exception as e:
            logger.warning("Session presence: releasing %s failed: %s", session_id, e)

    async def next_internal_tool_request_id(self: Agent, base_request_id: str) -> str:
        """Return the next internal tool request id with a 3-digit suffix.

        This method is async and protected by an internal lock to ensure
        unique, monotonic counters for the lifetime of the Agent instance.
        """
        async with self._internal_tool_counter_lock:
            self._internal_tool_counter += 1
            return f"{base_request_id}_{self._internal_tool_counter:03d}"
