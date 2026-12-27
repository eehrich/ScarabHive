"""What activities reach outside the process through: agents, tools, decision models (§5.8).

``ScarabHiveBackend`` is the production backend. An agent activity runs the
registered agent itself (``run_events``) on an instance session of its own, a
sub-session of the run's; a continue runs it again on that session. No SAM is
involved: the machine file names its agents, so it is their allowlist, and the
engine is the only retry layer. Each instance session holds the call's
template vars. Tools go through the runner agent's ``dispatch_tool_call``,
whose allowlist is the boundary of what a machine may call; configured
``inject_params`` are applied there, so secrets never live in machine files.
Decisions go through ``create_decisions_from_profile``. ``NoBackend`` refuses
everything; mock-only and test runs use it.

``make_config_check`` answers the validator's SG007 questions from the
resolved configuration, with the matchers the runtime itself uses.
"""

from __future__ import annotations

import asyncio
import fnmatch
import logging
from typing import TYPE_CHECKING, Any, Callable, Optional, Protocol

import jsonschema

from agent_system.core import turn_runs
from agent_system.core.cancellation import SHUTDOWN
from agent_system.llm.model_tiers import ADVANCED, current_llm_tiers, own_tier, settled_tier, tier_profiles
from plugins.stategraph.kinds import ActivityError

from .backend_calls import _protect, _redact, _Spend, _unprotect
from .backend_transcript import RunTranscript
# re-exported: callers outside this plugin import it from here
from .backend_config import make_config_check  # noqa: F401

if TYPE_CHECKING:
    from .activity import ActivityRun

logger = logging.getLogger(__name__)

#: After a timeout or terminate cancelled its token, how long an agent run gets to stop before the
#: activity ends without it. None: until the CancellationManager has force-cancelled what a cancelled
#: request left running (the run's cleanup time or its tool calls', whichever is longer, plus one
#: monitor round), and a second more.
AGENT_STOP_GRACE: Optional[float] = None


def _stop_grace(agent: Any) -> float:
    if AGENT_STOP_GRACE is not None:
        return AGENT_STOP_GRACE
    from agent_system.core.cancellation import get_cancellation_manager

    manager = get_cancellation_manager()
    timeouts = getattr(agent.agent_config, "timeouts", None)
    cleanup = max(manager.default_cleanup_timeout, getattr(timeouts, "tool_cleanup_timeout", 0.0))
    return cleanup + manager.monitor_interval + 1.0


#: Raised inside ``_answer`` when the process stops (SHUTDOWN) so ``_guarded`` can mark the run stopping
#: before turning it into ``CancelledError``.
class _ProcessStopping(Exception):
    pass


#: An agent call's ``opening`` before its session was opened: nothing to let go of.
_UNOPENED = object()

class Backend(Protocol):
    async def agent_create(self, act: "ActivityRun", *, agent: str, task: str, advanced: bool,
                           vars: dict[str, Any], llm_profile: Optional[str] = None,
                           llm_params: Optional[dict[str, Any]] = None,
                           tool_bindings: Optional[dict[str, Any]] = None, tools: Optional[list[str]] = None,
                           skills: Optional[list[str]] = None,
                           model_tier: Optional[str] = None) -> tuple[str, Optional[str]]:
        """Run a new instance of an agent: ``(answer text, instance id)``. ``llm_profile``, ``llm_params``: the
        model this call runs on, and params over the agent's own for it; ``tool_bindings``: what its tool calls are
        held to; ``tools``: the tool patterns its calls are narrowed to; ``skills``: skills it has on top of its
        configured ones; ``model_tier``: "worker" or "normal" in place of the agent's own (each passed only when an
        activity sets it)."""

    async def agent_continue(self, act: "ActivityRun", *, agent: str, instance_id: str, message: str,
                             advanced: bool, vars: dict[str, Any], llm_profile: Optional[str] = None,
                             llm_params: Optional[dict[str, Any]] = None,
                             tool_bindings: Optional[dict[str, Any]] = None, tools: Optional[list[str]] = None,
                             skills: Optional[list[str]] = None,
                             model_tier: Optional[str] = None) -> str:
        """Follow up an instance of ``agent``: its answer text. It keeps the narrowing and the skills of its create;
        ``tools`` narrows this call further, ``skills`` adds to them for this call."""

    async def call_tool(self, act: "ActivityRun", *, tool: str, args: dict[str, Any]) -> Any:
        """The tool's result; an error-shaped result raises ``ActivityError``."""

    async def decide(self, act: "ActivityRun", *, questions: dict[str, dict[str, Any]], input: Any,
                     profile: Optional[str]) -> dict[str, dict[str, Any]]:
        """``{name: {value, confidence, probabilities}}``."""


class NoBackend:
    """Refuses every external call: runs without a backend must mock agents, tools and decisions."""

    reason = "this run has no backend (mock the activity or start the run through the stategraph plugin)"

    def __init__(self, reason: Optional[str] = None) -> None:
        if reason:
            self.reason = reason

    async def agent_create(self, act: "ActivityRun", **_: Any) -> tuple[str, Optional[str]]:
        raise ActivityError("no_backend", f"{act.path}: {self.reason}")

    async def agent_continue(self, act: "ActivityRun", **_: Any) -> str:
        raise ActivityError("no_backend", f"{act.path}: {self.reason}")

    async def call_tool(self, act: "ActivityRun", **_: Any) -> Any:
        raise ActivityError("no_backend", f"{act.path}: {self.reason}")

    async def decide(self, act: "ActivityRun", **_: Any) -> dict[str, dict[str, Any]]:
        raise ActivityError("no_backend", f"{act.path}: {self.reason}")

    def agent_template_vars(self, agent: str) -> dict[str, Any]:
        return {}


#: How much of an emit's text a status line carries (the session gets all of it).
STATUS_CHARS = 500


async def tell(act: "ActivityRun", text: str) -> None:
    """An emit's text: a status line under the run's request -- a machine agent's run carries its caller's request
    id as prefix, so the caller's status stream shows it -- and, where the backend keeps the run's session, a
    message there. Telling never fails the run."""
    from agent_system.tools.status import publish_status

    try:
        await publish_status(act.machine_id, text[:STATUS_CHARS], request_id=act.run_id)
    except Exception:
        logger.debug("stategraph: the status line of run %s was not published", act.run_id, exc_info=True)
    note = getattr(act.backend, "note", None)
    if note is not None:
        await note(text)


def validate_answer(value: Any, schema: dict[str, Any]) -> Optional[str]:
    """None if ``value`` satisfies ``schema``, else a short reason."""
    try:
        jsonschema.validate(value, schema)
    except jsonschema.ValidationError as exc:
        where = "/".join(str(p) for p in exc.absolute_path) or "(root)"
        return f"{where}: {exc.message}"
    except jsonschema.SchemaError as exc:
        return f"the activity's schema is not a valid JSON schema: {exc.message}"
    return None


def inject(tool: str, args: dict[str, Any], inject_params: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """tool_script's rule: for every fnmatch pattern that matches the tool, its params win over the machine's."""
    merged = dict(args)
    for pattern, extra in inject_params.items():
        if isinstance(extra, dict) and fnmatch.fnmatchcase(tool, pattern):
            merged.update(extra)
    return merged


class ScarabHiveBackend(RunTranscript):
    def __init__(self, *, runner: Any, system_config: Any, session_id: str, user_id: Optional[str],
                 token: Any = None, inject_params: Optional[dict[str, dict[str, Any]]] = None,
                 config_check: Optional[Any] = None, nesting: Optional[dict[str, Any]] = None,
                 workflow: Optional[dict[str, Any]] = None,
                 ended: Optional[Callable[[str], Any]] = None, caller_session: Optional[str] = None):
        """``workflow``: a dynamic workflow's terms (its row's column): its agents take one of the process's
        ``max_concurrent_agents`` places (agent_place, which the engine waits for before an activity starts).
        ``ended(status)``: called once the run ended, after its session got the answer -- the service wakes the
        workflow's caller there. ``caller_session``: the session that started the run (its row's column), the one
        its agents' turns are told below (core/turn_runs.telling_below); None for a run no session started."""
        self.runner = runner
        self.system_config = system_config
        self.session_id = session_id
        self.user_id = user_id
        self.token = token
        self.nesting = nesting  # the run's caller in a sub-agent tree: {depth, depth_budget} of its session
        self.inject_params = dict(inject_params or {})
        self.config_check = config_check  # the validator's SG007 check, applied again at run time
        self._busy: set[str] = set()  # instances with a run in flight: one conversation, one run at a time
        self.workflow = dict(workflow or {})
        self.ended = ended
        self.caller_session = caller_session or ""

    # ------------------------------------------------------------ agents
    def _agent(self, name: str) -> Any:
        """The registered agent ``name`` -- the instance the app runs, not a copy (§3.9)."""
        if self.config_check is not None:  # the runner, a machine facade, an agent that controls machines
            problem = self.config_check("agent", name, {})
            if problem:
                raise ActivityError("config", problem)
        registry = getattr(self.runner, "registry", None)
        try:
            agent = registry.get(name) if registry is not None else None
        except Exception:  # the registry raises for a name it does not know
            agent = None
        if not callable(getattr(agent, "run_events", None)) or getattr(agent, "_session_tracker", None) is None:
            raise ActivityError("config", f"agent {name!r} is not configured, not enabled, or not an agent")
        return agent

    def _sessions(self, agent: Any) -> Any:
        service = getattr(agent, "_session_service", None) or getattr(self.runner, "_session_service", None)
        if getattr(service, "session_manager", None) is None:
            raise ActivityError("config", "no session service: an agent instance keeps its conversation in a session")
        return service

    def _token_for(self, act: "ActivityRun") -> Any:
        """The run's token -- none for a finally or close activity: it runs on after a terminate (§3.10)."""
        return None if act.finalizer else self.token

    async def _instance_of_this_run(self, service: Any, user: str, instance_id: str, agent: str) -> dict:
        """A continue reaches only an instance this run created, of the agent the activity names: what its create
        gave it -- ``tool_bindings``, ``tool_scope``, ``skills`` (each only when set)."""
        try:
            data = await service.session_manager.load_session(user, instance_id)
        except Exception:  # unknown, another user's, or not a session id at all
            data = None
        parent = ((data or {}).get("parent_session") or {}).get("session_id")
        if data is None or parent != self.session_id:
            raise ActivityError("config", f"continue: {instance_id!r} is not an agent instance of this run")
        if data.get("agent_name") != agent:
            raise ActivityError("config", f"continue: instance {instance_id!r} belongs to agent "
                                          f"{data.get('agent_name')!r}, not {agent!r}")
        metadata = data.get("metadata") or {}
        return {key: metadata[key] for key in ("tool_bindings", "tool_scope", "skills") if metadata.get(key)}

    def _llm_for(self, agent: Any, advanced: bool, profile: Optional[str],
                 params: Optional[dict[str, Any]], model_tier: Optional[str] = None) -> tuple[Any, Optional[str]]:
        """``(client, label)`` for a call with llm_profile or llm_params: that profile -- else the one the call's
        tier runs on, what the session chose for it included (model_tiers.tier_profiles) -- with the params over
        the agent's own for it (override_for_profile, as --llm builds it). ``(None, None)`` without: the run
        finds its client itself. Its fallbacks run as configured."""
        if not profile and not params:
            return None, None
        from agent_system.llm.factory import UnknownLLMProfile, override_for_profile

        config = agent.agent_config
        if not profile:
            tiers = current_llm_tiers.get()
            tier = settled_tier(ADVANCED if advanced else model_tier, own_tier(config), tiers)
            candidates = list(tier_profiles(config, tier, tiers))
            default_profile = config.default_llm_profile
            if not any(cand[0] == default_profile for cand in candidates):
                candidates.append((default_profile, {}, ""))
            last_error: Optional[Exception] = None
            last_profile = default_profile
            for cand_profile, picked, _ in candidates:
                merged = {**picked, **(params or {})}
                try:
                    return override_for_profile(self.system_config, config, cand_profile, merged)
                except Exception as exc:
                    last_error = exc
                    last_profile = cand_profile
                    logger.warning("stategraph: %s cannot build tier LLM profile %r with %s: %s",
                                   agent.name, cand_profile, merged, exc)
            if isinstance(last_error, UnknownLLMProfile):
                raise ActivityError("config", f"{agent.name}: LLM profile {last_profile!r} is not configured") from None
            raise ActivityError("config", f"{agent.name}: no LLM for profile {last_profile!r} with {params or {}}: "
                                          f"{last_error}") from last_error
        try:
            return override_for_profile(self.system_config, config, profile, params)
        except UnknownLLMProfile:
            raise ActivityError("config", f"{agent.name}: LLM profile {profile!r} is not configured") from None
        except Exception as exc:  # a value the model's schema refuses
            raise ActivityError("config", f"{agent.name}: no LLM for profile {profile!r} with {params or {}}: "
                                          f"{exc}") from exc

    def agent_place(self) -> Optional[asyncio.Semaphore]:
        """The process-wide places a dynamic workflow's agent activity waits for (workflows.agent_places); None for
        every other run. The engine takes it before the activity counts as started: the wait is no attempt's time."""
        from plugins.stategraph.workflows import agent_places

        return agent_places(self.workflow.get("max_concurrent_agents"))

    async def _run_agent(self, act: "ActivityRun", agent: Any, service: Any, *, instance_id: str, message: str,
                         advanced: bool, variables: dict[str, Any], new: bool,
                         llm: tuple[Any, Optional[str]] = (None, None),
                         grants: Optional[dict[str, Any]] = None, model_tier: Optional[str] = None) -> str:
        """One run of ``agent`` on its instance session: the run's final answer. ``grants``: what the run is held to
        and given (``tool_bindings``, ``tool_scope``, ``skills`` of run_events), each only when set.

        The instance session holds exactly this call's effective vars -- replaced, never accumulated
        (§3.9); the agent's own template_vars stay under them. A continue loads the instance's
        conversation from its stored session, so it holds across a restart of the process.
        """
        from agent_system.core.request_context import (
            register_request_user,
            release_request_user_tree,
        )

        from agent_system.llm.factory import close_client
        try:
            if instance_id in self._busy:
                raise ActivityError("config", f"instance {instance_id!r} is already running in this run: "
                                              "one conversation takes one call at a time")
            token = self._token_for(act)
            if token is not None and token.is_cancelled:
                raise asyncio.CancelledError("run cancelled")
        except BaseException:
            if llm[0] is not None:
                await close_client(llm[0])
            raise
        request_id = act.request_id()
        act.meta["request_id"] = request_id
        user = self.user_id or "anonymous"
        profile = getattr(agent.agent_config, "default_llm_profile", None) or "normal"
        tier = model_tier or own_tier(agent.agent_config)
        if tier and not advanced:  # named, not left to the run: a machine no run started has none around its agents
            grants = {**(grants or {}), "model_tier": tier}
        _protect(act, request_id)
        self._busy.add(instance_id)
        register_request_user(request_id, user)
        work: Optional[asyncio.Future[str]] = None
        opening: Any = _UNOPENED   # what last_opened said after this call's opening (forget_if_untouched)
        spend = _Spend(getattr(getattr(agent, "llm", None), "model", None))
        try:
            try:
                # the stored vars too: a save merges into them, and a sub-agent the instance starts
                # through its own SAM inherits what is stored
                await service.session_manager.replace_session_context_vars(user, instance_id, dict(variables))
                await service.open_for_run(agent, user, instance_id, profile)
                opening = agent._session_tracker.last_opened(instance_id)
            except Exception as exc:
                raise ActivityError("agent_failed", f"{agent.name}: its session could not be opened: {exc}") from exc
            tracker = agent._session_tracker
            tracker.clear_session_template_vars(instance_id)
            if variables:
                tracker.set_session_template_vars(instance_id, dict(variables))
            await self._show_call(act, agent.name, instance_id, message, request_id, new)
            # Told below the session that started the run (core/turn_runs.py) -- also once its own run ended with the
            # process that held it, and this one resumed the machine: the task copies the context as it is now.
            with turn_runs.telling_below(self.caller_session):
                work = asyncio.ensure_future(self._answer(agent, instance_id, message, request_id, advanced, spend,
                                                          *llm, grants=grants))
            try:
                text = await self._guarded(act, agent, work)
            except asyncio.CancelledError:  # a timeout, a terminate, a failed parallel sibling
                await self._show_answer(request_id, "Stopped before it answered: timed out or the run was stopped")
                raise
            except Exception as exc:
                await self._show_answer(request_id, f"Failed: {exc}")
                raise
            # saved first: a stop while the run's session is written must not cost the instance its conversation
            if not await service.save_session(agent, user, instance_id, agent.name, profile):
                logger.warning("stategraph: instance %s of %s was not saved; a continue after a restart "
                               "would miss its conversation", instance_id, agent.name)
            await self._show_answer(request_id, text)
            return text
        finally:
            spend.into(act.meta)  # what it cost so far: a failed or stopped run cost too

            def release(*_: Any) -> None:
                self._busy.discard(instance_id)
                release_request_user_tree(request_id)  # with the ids its tool calls registered
                _unprotect(act, request_id)
                if opening is not _UNOPENED:
                    # Settled, the instance's copy leaves the agent's tracker: the next call opens it from disk
                    # (open_for_run reads it back whatever the tracker holds). Kept, every instance a run's agents
                    # ran stayed in memory for the life of the process -- unless another request opened or took it
                    # since (forget_if_untouched).
                    agent._session_tracker.forget_if_untouched(instance_id, opening)

            if work is not None and not work.done():  # it outlived its grace: the instance stays busy until it ends
                work.add_done_callback(release)
            else:
                release()
            if llm[0] is not None:
                if work is not None and not work.done():
                    work.add_done_callback(lambda _t, c=llm[0]: asyncio.ensure_future(close_client(c)))
                else:
                    await close_client(llm[0])

    @staticmethod
    async def _answer(agent: Any, instance_id: str, message: str, request_id: str, advanced: bool,
                      spend: _Spend, llm: Any = None, label: Optional[str] = None,
                      grants: Optional[dict[str, Any]] = None) -> str:
        """Consume the run's events to its end; the final summary is the answer, an error or cancel a failure.
        ``spend`` adds up what its calls cost. ``llm``: the client of a call with llm_params, ``label`` its name."""
        from contextlib import aclosing

        text = ""
        async with aclosing(agent.run_events(task=message, request_id=request_id, session_id=instance_id,
                                             llm_override=llm, llm_profile_info_override=label,
                                             use_advanced_model=advanced, **(grants or {}))) as events:
            async for event in events:
                spend.add(event)
                kind = event.get("type")
                if kind in ("cancelled", "error") and event.get("cancel_reason") == SHUTDOWN:
                    # the process stops and stopped the agent with it: no failure of the activity, the run halts
                    # (ActivityRun._cancelled_by_run) and a resume runs it again
                    raise _ProcessStopping(f"{request_id}: the process stops")
                if kind == "final":
                    text = event.get("summary") or ""  # read on to "end": the run stores its messages there
                elif kind == "end":
                    break
                elif kind == "error":
                    raise RuntimeError(event.get("message") or "the agent run failed")
                elif kind == "cancelled":
                    raise RuntimeError(f"cancelled: {event.get('reason') or event.get('message') or 'from outside'}")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("the agent ended without an answer")
        return text

    async def _guarded(self, act: "ActivityRun", agent: Any, work: "asyncio.Future[Any]") -> Any:
        """Await the agent run, a task of its own, so that a timeout or terminate reaches the run's token
        first. A cancel that reaches the run itself can land in one of its tool calls, which turns it into a
        "cancelled" tool result -- and the agent runs on. The token is what it stops at: cancelled while the
        run still holds it, then the task, and the run gets ``_stop_grace`` to wind down -- also when a
        second cancel comes meanwhile (a terminate after a timeout)."""
        work.add_done_callback(lambda done: done.cancelled() or done.exception())  # retrieved, whoever waits
        try:
            await asyncio.wait({work})  # never cancels work, and logs nothing when it fails later (shield does)
            return work.result()
        except asyncio.CancelledError:
            request_id = act.meta.get("request_id")
            if request_id:
                try:
                    from agent_system.core.cancellation import get_cancellation_manager

                    get_cancellation_manager().cancel_request(request_id)
                except Exception:
                    logger.debug("cancel_request(%s) failed", request_id, exc_info=True)
            work.cancel()
            loop = asyncio.get_running_loop()
            grace = _stop_grace(agent)
            deadline = loop.time() + grace
            while not work.done() and loop.time() < deadline:
                try:
                    await asyncio.wait({work}, timeout=deadline - loop.time())
                except asyncio.CancelledError:
                    continue  # it is stopping already; the first cancel is the one that ends the activity
            if not work.done():
                logger.warning("stategraph: agent run %s of %s did not stop within %.0fs", request_id, agent.name,
                               grace)
            raise
        except _ProcessStopping as exc:
            run = getattr(act, "run", None)
            if run is not None:
                run.stopping = True
            raise asyncio.CancelledError(str(exc)) from None
        except ActivityError:
            raise
        except Exception as exc:
            raise ActivityError("agent_failed", f"{agent.name}: {exc}") from exc

    async def agent_create(self, act: "ActivityRun", *, agent: str, task: str, advanced: bool,
                           vars: dict[str, Any], llm_profile: Optional[str] = None,
                           llm_params: Optional[dict[str, Any]] = None,
                           tool_bindings: Optional[dict[str, Any]] = None, tools: Optional[list[str]] = None,
                           skills: Optional[list[str]] = None,
                           model_tier: Optional[str] = None) -> tuple[str, Optional[str]]:
        target = self._agent(agent)
        self._no_grants_for_a_machine(target, agent, tool_bindings, tools, skills)
        grants = {key: value for key, value in (("tool_bindings", tool_bindings),
                                                ("tool_scope", [list(tools)] if tools is not None else None),
                                                ("skills", self._skills(target, skills))) if value}
        service = self._sessions(target)
        llm = self._llm_for(target, advanced, llm_profile, llm_params, model_tier)  # refused before an instance exists
        try:
            budget = (self.nesting or {}).get("depth_budget")
            if budget is not None and budget < 1:  # the SAM above the run granted no level below its caller
                raise ActivityError("config", f"{agent}: the caller of this run has no sub-agent level left below it "
                                              f"(depth_budget {budget}); the SAM above it limits max_nesting_depth")
            try:
                created = await service.session_manager.create_session(
                    user_id=self.user_id or "anonymous", title=f"{agent} ({act.path})", agent_name=target.name,
                    llm_profile=getattr(target.agent_config, "default_llm_profile", None) or "normal",
                    parent_session_id=self.session_id)  # a sub-session: not in the user's session list
                if self.nesting:  # one level below the run's caller, where its SAM would have put it: a SAM the
                    created["depth"] = int(self.nesting.get("depth") or 1) + 1  # instance calls counts on from there
                    if budget is not None:
                        created["depth_budget"] = budget - 1
                if grants:  # kept with the instance: a continue runs with them
                    created.setdefault("metadata", {}).update(grants)
                if self.nesting or grants:
                    await service.session_manager.save_session(created)
            except Exception as exc:
                raise ActivityError("agent_failed", f"{agent}: its session could not be created: {exc}") from exc
            instance = created["session_id"]
        except BaseException:
            if llm[0] is not None:
                from agent_system.llm.factory import close_client
                await close_client(llm[0])
            raise
        text = await self._run_agent(act, target, service, instance_id=instance, message=task, advanced=advanced,
                                     variables=vars, new=True, llm=llm, grants=grants, model_tier=model_tier)
        return text, instance

    @staticmethod
    def _no_grants_for_a_machine(target: Any, agent: str, *grants: Any) -> None:
        """A machine behind an agent name (its facade) runs agents of its own in its steps: tool bindings, tools or
        skills given to it would hold nothing -- a configuration error, not a failed (retried) agent run."""
        from plugins.stategraph.facade import MachineAgent

        if isinstance(target, MachineAgent) and any(grant is not None for grant in grants):
            raise ActivityError("config", f"{agent} is a machine: tool_bindings, tools and skills hold nothing "
                                          "there -- its steps run agents of their own")

    def _skills(self, agent: Any, skills: Optional[list[str]]) -> Optional[list[str]]:
        """``skills`` checked as the agent run checks them (installed, ``<plugin>/<skill>`` in that plugin): an
        unknown one fails the activity, naming it, before an instance exists. So does one only a person starts
        (Skill.user_only), in a workflow a model wrote."""
        if not skills:
            return None
        try:
            names = agent._run_skills(list(skills))
        except ValueError as exc:
            raise ActivityError("config", f"{agent.name}: {exc}") from None
        if self.workflow:  # a model wrote it: a skill only a person starts is not its to hand out
            from agent_system.skills.registry import configured_skill_registry

            registry = configured_skill_registry(self.system_config)
            for name in names:
                if getattr(registry.get(name), "user_only", False):
                    raise ActivityError("config", f"{agent.name}: skill {name!r} is only started by the user")
        return names

    async def agent_continue(self, act: "ActivityRun", *, agent: str, instance_id: str, message: str,
                             advanced: bool, vars: dict[str, Any], llm_profile: Optional[str] = None,
                             llm_params: Optional[dict[str, Any]] = None,
                             tool_bindings: Optional[dict[str, Any]] = None, tools: Optional[list[str]] = None,
                             skills: Optional[list[str]] = None,
                             model_tier: Optional[str] = None) -> str:
        target = self._agent(agent)
        self._no_grants_for_a_machine(target, agent, tool_bindings, tools, skills)
        service = self._sessions(target)
        grants = await self._instance_of_this_run(service, self.user_id or "anonymous", instance_id, target.name)
        if tool_bindings is not None and tool_bindings != grants.get("tool_bindings"):  # they would loosen or change
            raise ActivityError("config", f"continue: instance {instance_id!r} holds other tool bindings than this "
                                          "step names -- the instance keeps those of its create")
        if tools is not None:  # a layer on top: it can only take tools away (tool_scope.admits)
            grants["tool_scope"] = [*(grants.get("tool_scope") or []), list(tools)]
        added = self._skills(target, skills)
        if added:
            grants["skills"] = [*(grants.get("skills") or []), *(n for n in added if n not in (grants.get("skills") or []))]
        llm = self._llm_for(target, advanced, llm_profile, llm_params, model_tier)
        return await self._run_agent(act, target, service, instance_id=instance_id, message=message,
                                     advanced=advanced, variables=vars, new=False, llm=llm, grants=grants,
                                     model_tier=model_tier)

    def agent_template_vars(self, agent: str) -> dict[str, Any]:
        from agent_system.config.settings import get_tool_server_config

        config = get_tool_server_config(agent, self.system_config)
        if config is None:
            raise ActivityError("config", f"vars_from: agent {agent!r} is not configured")
        agent_config = getattr(config, "agent_config", None)
        return dict(getattr(agent_config, "template_vars", None) or {})

    # ------------------------------------------------------------ tools
    async def call_tool(self, act: "ActivityRun", *, tool: str, args: dict[str, Any]) -> Any:
        from agent_system.servers.agent.components.tool_execution import ToolDispatchError
        from agent_system.tools.base import _error_result_message

        if self.config_check is not None:  # a computed tool name never passed the validator's check
            problem = self.config_check("tool", tool, {})
            if problem:
                raise ActivityError("tool_denied", problem)
        request_id = act.request_id()
        act.meta["request_id"] = request_id
        _protect(act, request_id)
        try:
            # a tool that starts agents (a sub-agent) has them told below the session that started the run, as
            # _run_agent does with the machine's own agents
            with turn_runs.telling_below(self.caller_session):
                result = await self.runner.dispatch_tool_call(tool, inject(tool, args, self.inject_params),
                                                              session_id=self.session_id, user_id=self.user_id,
                                                              request_id=request_id)
        except ToolDispatchError as exc:
            raise ActivityError("tool_denied", str(exc)) from exc
        finally:
            _unprotect(act, request_id)
        result = _redact(result, tool, self.inject_params)  # before anything reads it: out, error text, error_if
        if isinstance(result, dict) and result.get("cancelled") is True and act.run.cancelled and not act.finalizer:
            raise asyncio.CancelledError()
        message = _error_result_message(result)
        if message is not None:
            raise ActivityError("tool_failed", f"{tool}: {message}", data=result)
        return result

    # ------------------------------------------------------------ decisions
    async def decide(self, act: "ActivityRun", *, questions: dict[str, dict[str, Any]], input: Any,
                     profile: Optional[str]) -> dict[str, dict[str, Any]]:
        from agent_system.llm.decisions import create_decisions_from_profile

        try:
            client = create_decisions_from_profile(self.system_config, profile)
            result = await client.decide(input, questions, cancellation_token=self._token_for(act),
                                         session_id=self.session_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise ActivityError("decision_failed", f"{type(exc).__name__}: {exc}") from exc
        # tokens as an agent's meta carries them: run.output_tokens and limits.max_output_tokens count them too
        act.meta.update({"model": result.model, "cost": result.cost,
                         "tokens": {"prompt": result.input_tokens, "completion": result.output_tokens, "cached": 0}})
        return {name: {"value": answer.value, "confidence": answer.confidence,
                       "probabilities": answer.probabilities}
                for name, answer in result.answers.items()}
