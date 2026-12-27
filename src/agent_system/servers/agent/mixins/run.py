"""The run of a request: its entry (run_events) and the three phases it drives (_run_events).

run_events is how every caller runs the agent: it checks the arguments and the role gate, chooses the
LLM the run goes out on, and sets the run's context variables. _run_events registers the request,
takes the session's lock and drives Phase 1 and Phase 3 (run_phases.py) around Phase 2, the step loop
(llm_loop/). Besides them: the session presence a request holds, and the request ids a run hands out.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Dict, NamedTuple, Optional, Union

from ....core import turn_runs
from ....core.cancellation import get_cancellation_manager
from ....core.request_context import (
    OutsideContent, current_outside_content, current_run_agent, current_run_pauses_for, current_run_session,
    current_run_skills, current_run_user, current_tool_bindings, current_tool_scope, get_request_user,
    run_is_attended)
from ....core.session_presence import SessionBusy, presence_for
from ....utils.id import short_id
from ....llm.model_tiers import (
    ADVANCED, MODEL_TIERS, WORKER, StartTiers, current_llm_tiers, own_tier, settled_tier, without_normal,
    without_own_profile)
from ....llm.models import ChatMessage, LLMClient, task_text as task_text_of
from ....llm.structured_output import ResponseFormat
from ....tools.status import (
    status_scope,
    status_bus,
    current_request_id
)
from ..components.data_notice import record_outside_content_in
from ..components.session_tracking import new_user_message
from ..components.session_tree import pauses_for_caller, run_holding, stops_pausing
from ..components.status_forwarding import StatusEventForwarder, relay_run_event, run_said
from ..components.tool_bindings import form_problem as bindings_problem
from ..components.tool_scope import form_problem as scope_problem, scope_of
from ..refusals import SESSION_LOCKED

if TYPE_CHECKING:
    from ..server import Agent

logger = logging.getLogger(__name__)


class RunLLM(NamedTuple):
    """The model a run goes out on (RunMixin._llm_for_run)."""

    #: The client that takes the agent's own one's place, and its label; None: the agent's own.
    override: Optional[LLMClient]
    profile_info: Optional[str]
    #: What the session chose for the tiers, for the sub-agents the run starts.
    tiers: dict
    advanced: bool
    #: The override is the worker tier's model: its chain is the first fallback.
    on_worker: bool
    #: True when _llm_for_run constructed ``override`` itself and must close it when the run ends.
    owned: bool = False


def _note_event(results: Dict[str, Any], event: Dict[str, Any]) -> None:
    """What the run's end is told of an event of its loop: the answer, the errors, the models that answered."""
    kind = event.get("type")
    if kind == "final" and "summary" in event:
        results["summary"] = event["summary"]
    elif kind == "error":
        results.setdefault("errors", []).append(event.get("message", "Unknown error"))
    elif kind == "thinking_complete" and event.get("model"):
        models = results.setdefault("models", [])
        if event["model"] not in models:
            models.append(event["model"])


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
            task: The task, or a ChatMessage with multimodal content.
            llm_override: The client this run uses in place of the agent's own.
            llm_profile_info_override: Its label for the status display ("turbo:openai_httpx/gpt-5-nano").
            use_advanced_model: The advanced tier, as ``model_tier="advanced"``.
            response_format: Structured output for the run's final answer: the provider's field on every step
                whose LLM takes it, else described in the conversation if the format allows that, else refused.
                The answer is validated and sent back once for correction; its ``final`` event carries it
                unformatted (content_format "json").
            tool_bindings: ``{tool pattern: {parameter: value}}`` this run's tool calls are held to
                (components/tool_bindings.py), also those of a model call that is a run of its own. The caller
                passes them again for every run: a run never takes over its caller's.
            tool_scope: Layers of tool patterns this run's tool calls are narrowed to
                (components/tool_scope.py): a call runs only when every layer has a pattern that matches its tool.
                None: the allowlist alone. Passed again for every run, like tool_bindings.
            skills: Skills this run has on top of the agent's configured ``always`` skills: their bodies are
                appended to its system prompts. An unknown name is refused.
            pauses_for: The id of the tool call whose caller waits for this run (a blocking sub-agent's). The run
                pauses at its next step once the person wrote to that call's run or to one above it
                (session_tree.written_above): it ends with an answer starting "Paused:", its session kept, and the
                caller is free to read the message. None: never.
            model_tier: "worker", "normal" or "advanced" (llm/model_tiers.py). None: the agent's own
                (agent_config.model_tier) as a sub-agent or with StartTiers, else normal.
            llm_tiers: What the session chose for the tiers (model_tiers.run_tiers), for the sub-agents the run
                starts. Passed by whoever starts a person's run, ``{}`` for no choice; None: a run inside another,
                which hands on what that one holds. StartTiers: chosen for this agent itself, which then starts on
                its own tier.
        """
        self._check_run_arguments(response_format, tool_bindings, tool_scope, model_tier)
        if skills is not None:
            skills = self._run_skills(skills)

        if request_id is None:
            request_id = short_id()

        # Before anything of the run is written (metadata, registration, lock). The endpoints refuse earlier with a
        # 403; this is the backstop for the paths without one (SAM, agent as a tool, stategraph, agent-cli).
        refusal = self._refusal_event(request_id, session_id)
        if refusal:
            yield refusal
            yield {"type": "end"}
            return

        session_id = self._session_for_run(request_id, session_id)

        initial_message: Optional[ChatMessage] = task if isinstance(task, ChatMessage) else None
        task_text = task_text_of(task)  # for logging/tracking

        # An id of its own per status scope, so that their lines can be told apart and still lead back to
        # request_id.
        coordinator_request_id = await self.next_internal_tool_request_id(request_id)
        worker_request_id = await self.next_internal_tool_request_id(request_id)

        llm = self._llm_for_run(llm_override, llm_profile_info_override, llm_tiers,
                                ADVANCED if use_advanced_model else model_tier)

        # What the run sets in the context it runs in: its caller's, for this generator runs in whoever iterates it.
        # The bindings, the scope and the skills are set here, before anything of the run can call a tool, and to None
        # for a run without. A run that keeps its caller's is handed them (tool_bindings.inherited). Phase 1 sets the
        # other four.
        own: Dict[ContextVar, Any] = {
            current_tool_bindings: tool_bindings or None,
            current_outside_content: OutsideContent(current_outside_content.get()),
            current_tool_scope: scope_of(tool_scope),
            current_run_skills: tuple(skills) if skills else None,
            current_run_pauses_for: pauses_for or None,
            current_llm_tiers: llm.tiers or None,
        }
        before = [(var, var.get()) for var in (*own, current_request_id, current_run_user, current_run_session,
                                               current_run_agent)]
        # a sub-agent's run: what it says, for a viewer of its session
        meta = (self._session_tracker.get_session_metadata(session_id) if self._session_tracker else None) or {}
        said = run_said(request_id, session_id, self.name, meta.get("user_id") or get_request_user(request_id))
        # Subscribed before the status scopes open, or their START events are lost.
        status_forwarder = StatusEventForwarder()

        closed_override = False

        async def leave() -> None:
            """The run is over: its caller's context as it was, nothing of the run left on the shared bus, and any
            tier/caller LLM override created for this run closed."""
            nonlocal closed_override
            for var, value in before:
                var.set(value)
            if pauses_for:
                stops_pausing(request_id)
            await status_forwarder.stop_forwarding()
            if llm.owned and llm.override is not None and not closed_override:
                closed_override = True
                from ....llm.factory import close_client
                await close_client(llm.override)

        # What can raise comes before this: from here on only the finally below undoes it.
        await status_forwarder.start_forwarding(request_id)
        for var, value in own.items():
            var.set(value)
        try:
            if pauses_for:
                pauses_for_caller(request_id, pauses_for)
            async with contextlib.aclosing(self._run_events(
                    task_text,
                    request_id=request_id,
                    session_id=session_id,
                    coordinator_request_id=coordinator_request_id,
                    worker_request_id=worker_request_id,
                    initial_message=initial_message,
                    llm_override=llm.override,
                    llm_profile_info_override=llm.profile_info,
                    status_forwarder=status_forwarder,
                    use_advanced_model=llm.advanced,
                    response_format=response_format,
                    on_worker=llm.on_worker,
                )) as events:
                async for event in events:
                    relay_run_event(status_forwarder, event, self.name)
                    if said is not None and event.get("type") != "heartbeat":
                        said.add(event)     # a heartbeat only keeps a connection alive
                    if event.get("type") == "end":
                        # Here too: a consumer that stops at the last event (the app does) never closes this
                        # generator, and the garbage collector closes it in another task.
                        await leave()
                    yield event
        finally:
            if said is not None:
                said.end()
            await leave()

    @staticmethod
    def _check_run_arguments(response_format: Any, tool_bindings: Any, tool_scope: Any, model_tier: Any) -> None:
        """Refuse arguments of a wrong form here: further in they would be ignored, or fail deep in the loop."""
        if response_format is not None and not isinstance(response_format, ResponseFormat):
            # A dict would pass for "no field" at every client.
            raise TypeError(f"response_format must be a ResponseFormat, not {type(response_format).__name__}")
        problem = ((tool_bindings is not None and bindings_problem(tool_bindings))
                   or (tool_scope is not None and scope_problem(tool_scope)))
        if problem:
            # Ignored, they would leave the run free where its caller meant to hold it.
            raise ValueError(problem)
        if model_tier is not None and model_tier not in MODEL_TIERS:
            raise ValueError(f"model_tier must be one of {', '.join(MODEL_TIERS)}, not {model_tier!r}")

    def _session_for_run(self: Agent, request_id: str, session_id: Optional[str]) -> str:
        """The session the run works in, a new one without *session_id*, with its metadata: the tools of a run ask
        there for its user, a sub-agent's too."""
        session_id = session_id or short_id()
        if self._session_tracker and not self._session_tracker.get_session_metadata(session_id):
            user_id = get_request_user(request_id)
            self._session_tracker.set_session_metadata(session_id, {
                "user_id": user_id,
                "agent_name": self.name,
                "llm_profile": self.agent_config.default_llm_profile if self.agent_config else "normal",
            })
            logger.debug("Set session metadata for session %s: user_id=%s", session_id, user_id)
        return session_id

    def _llm_for_run(self: Agent, override: Optional[LLMClient], profile_info: Optional[str],
                     llm_tiers: Optional[dict], model_tier: Optional[str]) -> RunLLM:
        """The tier the run is on, and its model where that is not the agent's own client: an override passed in (a
        choice made for this very run), else what the session chose for the tier or the agent's own chain for it
        (llm/model_tiers.py), else what the caller itself was switched to (agent_config.inherit_parent_llm)."""
        sub_run = llm_tiers is None and current_run_session.get() is not None   # still the caller's
        if llm_tiers is not None:
            tiers = without_own_profile(llm_tiers, self.agent_config)
        else:
            tiers = current_llm_tiers.get() or {}
            follows = isinstance(tiers, StartTiers) or (self.agent_config and self.agent_config.inherit_parent_llm)
            if override is not None or not follows:
                tiers = without_normal(tiers)     # off the chat's model, and so is what it starts
        # Not under an override: a profile picked for this very run is no tier's.
        by_own_tier = sub_run or (isinstance(tiers, StartTiers) and override is None)
        tier = settled_tier(model_tier, own_tier(self.agent_config) if by_own_tier else None, tiers)
        on_worker = tier == WORKER and override is not None     # built by the caller (a workflow step's llm_params)
        owned = False
        if override is None:
            of_tier = self._llm_for_tier(tier, tiers)
            on_worker = tier == WORKER and of_tier is not None
            override, profile_info = of_tier or self._llm_from_caller() or (None, profile_info)
            owned = override is not None
        if override is not None:
            # A client made for this run has neither what Agent.__init__ gives the agent's own.
            if self._hook_manager:
                self._hook_manager.wire_llm_hooks(override)
            if hasattr(override, "set_app_title"):
                override.set_app_title(self.name)
        # Plain from here on: what this agent starts follows a session's choice where it asks to.
        return RunLLM(override, profile_info, dict(tiers), tier == ADVANCED, on_worker, owned)

    def _run_skills(self: Agent, skills: list) -> list[str]:
        """The skill names a run asks for, checked: a skill's name, or ``<plugin>/<skill>`` for the one in that
        plugin's ``skills/`` folder. Raises ValueError for one that is not installed: without it the run would
        answer without the knowledge it was handed."""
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
        status_forwarder: StatusEventForwarder,
        initial_message: Optional[ChatMessage] = None,
        llm_override: Optional[LLMClient] = None,
        llm_profile_info_override: Optional[str] = None,
        use_advanced_model: bool = False,
        response_format: Optional[ResponseFormat] = None,
        on_worker: bool = False,
    ):
        """The run itself: the request registered, the session's lock taken, then

        1. _initialize_request_and_conversation: what the step loop works on,
        2. _execute_llm_loop: the steps,
        3. _finalize_request: the save and the run's end, also for a run that crashed or was left early.

        Yields start, heartbeat, thinking, status, tool_*, final, error, cancelled and end events.
        """
        step = 0
        context = None
        checkpoint_loop: Optional[asyncio.Task] = None
        results: Dict[str, Any] = {}
        turn: Optional[turn_runs.Turn] = None
        # The run's own id on the message it starts on: a session read back tells its runs apart by it, and finds a
        # sub-agent's run under the call that started it. Built here, for the finalize of a run whose setup fails.
        opening = initial_message or new_user_message(task)
        opening.request_id = request_id

        request_entry: Dict[str, Any] = {"cancel": asyncio.Event()}
        self._request_manager.register_active_request(request_id, request_entry)
        self._session_tracker.register_request(request_id, session_id, request_entry)

        # One run per session at a time: two browser tabs may write to the same one.
        session_lock_timeout = self.timeouts.session_lock_timeout if self.timeouts else 5.0
        try:
            lock_acquired = await self._session_tracker.acquire_session_lock(
                session_id, request_id, timeout=session_lock_timeout)
        except BaseException:
            # Cancelled while waiting: nothing below runs to unregister it.
            self._drop_request(request_id)
            raise
        if not lock_acquired:
            owner = run_holding(session_id) or self._session_tracker.check_session_locked(session_id)[1]
            error_msg = f"Session {session_id} is currently locked by another request ({owner}). Please wait for that request to complete."
            logger.warning("Request %s failed to acquire lock for session %s (owner: %s)", 
                         request_id, session_id, owner)
            
            self._drop_request(request_id)
            yield {"type": "error", "message": error_msg, "request_id": request_id, "error_type": SESSION_LOCKED}
            yield {"type": "end"}
            return

        # Before the start event: whoever gets that may append at once. Not before the lock: a refused request would take
        # the messages with it.
        request_entry["appended"] = []

        # Before the status scopes open: a client knows its request id before the first status line.
        started = False
        try:
            yield {"type": "start", "task": task, "request_id": request_id, "session_id": session_id}
            started = True
        finally:
            if not started:
                # Closed at its first event (a client gone at once): the finally that ends a run is not reached.
                self._drop_request(request_id)

        # Guarded like the start event: entering a scope publishes, and a cancel there comes before the try whose
        # finally ends the run.
        scopes = contextlib.AsyncExitStack()
        try:
            status_coordinator = await scopes.enter_async_context(
                status_scope(status_bus, f"{self.name}_coordinator", coordinator_request_id))
            status_worker = await scopes.enter_async_context(
                status_scope(status_bus, f"{self.name}_worker", worker_request_id))
        except BaseException as error:
            self._drop_request(request_id)
            # A scope already open is told why it ends, as `async with` would tell it
            await scopes.__aexit__(type(error), error, error.__traceback__)
            raise
        async with scopes:
            try:
                # First thing in the try whose finally stops it, and with the session held: a request refused at the
                # lock would register a loop of its own and stop it again, and the run after it go without one.
                checkpoint_loop = self._start_checkpoint_loop(session_id)

                self._presence_hold(session_id, request_id)

                # Told as a run (core/turn_runs.py). The session the context names here is still the caller's (this
                # run sets its own in Phase 1): the turn that started this one, none for a turn of its own.
                above = current_run_session.get() or ""
                turn = await turn_runs.started(
                    agent=self.name, system_config=self.system_config, session_id=session_id,
                    user_id=str((self._session_tracker.get_session_metadata(session_id) or {}).get("user_id") or ""),
                    task=task or (task_text_of(initial_message) if initial_message is not None else ""),
                    parent=above, attended=run_is_attended(request_id),
                    request_id=request_id)

                context = await self._initialize_request_and_conversation(
                    opening=opening,
                    request_id=request_id,
                    session_id=session_id,
                    llm_override=llm_override,
                    status_forwarder=status_forwarder
                )

                # The START events of the status scopes, and what the setup said, before the loop's own.
                for status_event in status_forwarder.get_pending_events():
                    yield status_event

                # What earlier turns of this session read from outside counts for this run (data_notice).
                record_outside_content_in(context.messages)

                async with contextlib.aclosing(self._execute_llm_loop(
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
                    )) as events:
                    async for event in events:
                        step = event.get("step", step)
                        # Before the yield: a consumer may stop reading at an error, and the finalize and the
                        # session end hooks must still know of it.
                        _note_event(results, event)

                        yield event

                        for status_event in status_forwarder.get_pending_events():
                            yield status_event

            except Exception as e:
                logger.exception("Agent execution failed with exception:")
                # Before the yield, like every error event: unrecorded, the finalize would report a crashed run as
                # completed.
                results.setdefault("errors", []).append(f"Agent execution failed: {e}")
                # Read before the cancel_request below, which cancels the run's own token too: the finalize would
                # report every crash as a cancel.
                results["cancelled"] = self._is_cancelled(request_id)
                # As a cancelled event says it: a run the process stop (SHUTDOWN) cut short is resumed by its caller,
                # also when it crashed on its way out.
                cancellation_manager = get_cancellation_manager()
                crash_token = cancellation_manager.get_token(request_id)
                reason = crash_token.reason if crash_token is not None else None

                # Its sub-agents stop with it ("abc" cancels "abc_sub_x" too), before the yield as well: a consumer
                # that stops reading at the error would leave them working.
                cancelled_count = cancellation_manager.cancel_request(request_id)
                if cancelled_count:
                    logger.info(f"Cancelled {cancelled_count} sub-request(s) due to parent agent error")
                yield {"type": "error", "message": f"Agent execution failed: {e}",
                       **({"cancel_reason": reason} if reason else {})}
            finally:
                # Runs also when the generator is closed early; nothing can be yielded then.
                try:
                    await self._finalize_request(
                        request_id=request_id,
                        session_id=session_id,
                        status_coordinator=status_coordinator,
                        status_worker=status_worker,
                        context=context,
                        opening=opening,
                        results=results,
                        step=step,
                        checkpoint_loop=checkpoint_loop,
                    )
                finally:
                    self._release_live_state(session_id)
                    # After the save: input still waiting wakes the session, and the woken run finds the whole
                    # conversation on disk. In a finally, because a cancelled save must not leave the session looking
                    # as if it still ran, and without an await, which that cancel would end.
                    self._presence_release(request_id)
                    # Without an await for the same reason. "cancelled" is missing in the results of a finalize that
                    # was cut short: that run has neither answer nor error.
                    turn_runs.ended(turn, session_id, results, bool(results.get("cancelled")))

            if context is not None:
                for status_event in status_forwarder.get_pending_events():
                    yield status_event

            yield {"type": "end"}

    def _drop_request(self: Agent, request_id: str) -> None:
        """A request that ends before its run began: registered nowhere any more, its session let go."""
        self._request_manager.unregister_active_request(request_id)
        self._session_tracker.unregister_request(request_id)

    def _presence_hold(self: Agent, session_id: str, request_id: str) -> None:
        """The request holds its session (core/session_presence/) for as long as it runs, from its start: a client
        that disconnects during the setup lets go of the endpoint's hold, and the session would look idle -- a direct
        message would wake a second run of it."""
        presence = presence_for(self.system_config)
        if presence is None or not session_id or request_id in self._presence_holds:
            return
        try:
            metadata = self._session_tracker.get_session_metadata(session_id) or {}
            user_id = metadata.get("user_id")
            if not user_id:
                user_id = get_request_user(request_id)
            held = None
            try:
                if presence.hold(session_id, user_id, self.name, run=request_id):
                    held = (presence, session_id, user_id)
            except SessionBusy as busy:
                # Forced past the refusal at the entry point. The input waiting is that process's.
                logger.warning("%s; this request runs it unheld", busy)
            self._presence_holds[request_id] = held
        except Exception as e:
            logger.warning("Session presence: holding %s failed: %s", session_id, e)

    def _presence_step(self: Agent, session_id: str, request_id: str) -> None:
        """Every LLM call takes the input waiting for the session (the pre-LLM hooks hand it over) while this request
        holds it."""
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
        """The next internal tool request id: the base id with a counter that is unique for the life of the agent."""
        async with self._internal_tool_counter_lock:
            self._internal_tool_counter += 1
            return f"{base_request_id}_{self._internal_tool_counter:03d}"
