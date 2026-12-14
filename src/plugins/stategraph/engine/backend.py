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
import collections
import contextlib
import contextvars
import fnmatch
import functools
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, Protocol

import jsonschema

from agent_system.core import turn_runs
from agent_system.core.cancellation import SHUTDOWN
from plugins.stategraph.kinds import ActivityError

if TYPE_CHECKING:
    from .activity import ActivityRun

logger = logging.getLogger(__name__)

#: After a timeout or terminate cancelled its token, how long an agent run gets to stop before the
#: activity ends without it. None: until the CancellationManager force-cancels what a cancelled
#: request left running (its cleanup timeout plus one monitor round), and a second more.
AGENT_STOP_GRACE: Optional[float] = None


def _stop_grace() -> float:
    if AGENT_STOP_GRACE is not None:
        return AGENT_STOP_GRACE
    try:
        from agent_system.core.cancellation import get_cancellation_manager

        manager = get_cancellation_manager()
        return float(manager.default_cleanup_timeout) + float(manager.monitor_interval) + 1.0
    except Exception:
        return 12.0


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
                           skills: Optional[list[str]] = None) -> tuple[str, Optional[str]]:
        """Run a new instance of an agent: ``(answer text, instance id)``. ``llm_profile``, ``llm_params``: the
        model this call runs on, and params over the agent's own for it; ``tool_bindings``: what its tool calls are
        held to; ``tools``: the tool patterns its calls are narrowed to; ``skills``: skills it has on top of its
        configured ones (each passed only when an activity sets it)."""

    async def agent_continue(self, act: "ActivityRun", *, agent: str, instance_id: str, message: str,
                             advanced: bool, vars: dict[str, Any], llm_profile: Optional[str] = None,
                             llm_params: Optional[dict[str, Any]] = None,
                             tool_bindings: Optional[dict[str, Any]] = None, tools: Optional[list[str]] = None,
                             skills: Optional[list[str]] = None) -> str:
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


#: What a run's session shows of an agent call's task and answer; the instance's session holds them whole.
SHOWN_CHARS = 2000


def _shown(text: str) -> str:
    return text if len(text) <= SHOWN_CHARS else text[:SHOWN_CHARS] + " [... the agent's session holds it whole]"


def _run_message(role: str, content: str) -> dict[str, Any]:
    """A message of a run's session: written by the plugin, not by a person or a model (``injected_by``)."""
    from datetime import datetime, timezone

    return {"role": role, "content": content, "injected_by": "stategraph",
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")}


def inject(tool: str, args: dict[str, Any], inject_params: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """tool_script's rule: for every fnmatch pattern that matches the tool, its params win over the machine's."""
    merged = dict(args)
    for pattern, extra in inject_params.items():
        if isinstance(extra, dict) and fnmatch.fnmatchcase(tool, pattern):
            merged.update(extra)
    return merged


class ScarabHiveBackend:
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
                 params: Optional[dict[str, Any]]) -> tuple[Any, Optional[str]]:
        """``(client, label)`` for a call with llm_profile or llm_params: that profile -- else the one the agent
        runs on, its advanced one with ``advanced`` -- with the params over the agent's own for it
        (override_for_profile, as --llm builds it). ``(None, None)`` without: the agent's own client. Its
        fallbacks run as configured."""
        if not profile and not params:
            return None, None
        from agent_system.llm.factory import override_for_profile

        from agent_system.llm.factory import UnknownLLMProfile

        config = agent.agent_config
        profile = profile or (advanced and config.advanced_llm_profile) or config.default_llm_profile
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
                         grants: Optional[dict[str, Any]] = None) -> str:
        """One run of ``agent`` on its instance session: the run's final answer. ``grants``: what the run is held to
        and given (``tool_bindings``, ``tool_scope``, ``skills`` of run_events), each only when set.

        The instance session holds exactly this call's effective vars -- replaced, never accumulated
        (§3.9); the agent's own template_vars stay under them. A continue loads the instance's
        conversation from its stored session, so it holds across a restart of the process.
        """
        from agent_system.core.request_context import register_request_user, release_request_user_tree

        if instance_id in self._busy:
            raise ActivityError("config", f"instance {instance_id!r} is already running in this run: "
                                          "one conversation takes one call at a time")
        token = self._token_for(act)
        if token is not None and token.is_cancelled:
            raise asyncio.CancelledError("run cancelled")
        request_id = act.request_id()
        act.meta["request_id"] = request_id
        user = self.user_id or "anonymous"
        profile = getattr(agent.agent_config, "default_llm_profile", None) or "normal"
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
                text = await self._guarded(act, agent.name, work)
            except asyncio.CancelledError:  # a timeout, a terminate, a failed parallel sibling
                await self._show_answer(request_id, "Stopped before it answered: timed out or the run was stopped")
                raise
            except Exception as exc:
                await self._show_answer(request_id, f"Failed: {exc}")
                raise
            # saved first: a stop while the run's session is written must not cost the instance its conversation
            if not await service.save_session(agent, user, instance_id, agent.name, profile, was_new_session=new):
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

    async def _guarded(self, act: "ActivityRun", agent: str, work: "asyncio.Future[Any]") -> Any:
        """Await the agent run, a task of its own, so that a timeout or terminate reaches the run's token
        first. A cancel that reaches the run itself can land in one of its tool calls, which turns it into a
        "cancelled" tool result -- and the agent runs on. The token is what it stops at: cancelled while the
        run still holds it, then the task, and the run gets ``_stop_grace()`` to wind down -- also when a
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
            deadline = loop.time() + _stop_grace()
            while not work.done() and loop.time() < deadline:
                try:
                    await asyncio.wait({work}, timeout=deadline - loop.time())
                except asyncio.CancelledError:
                    continue  # it is stopping already; the first cancel is the one that ends the activity
            if not work.done():
                logger.warning("stategraph: agent run %s of %s did not stop within %.0fs", request_id, agent,
                               _stop_grace())
            raise
        except _ProcessStopping as exc:
            run = getattr(act, "run", None)
            if run is not None:
                run.stopping = True
            raise asyncio.CancelledError(str(exc)) from None
        except ActivityError:
            raise
        except Exception as exc:
            raise ActivityError("agent_failed", f"{agent}: {exc}") from exc

    async def agent_create(self, act: "ActivityRun", *, agent: str, task: str, advanced: bool,
                           vars: dict[str, Any], llm_profile: Optional[str] = None,
                           llm_params: Optional[dict[str, Any]] = None,
                           tool_bindings: Optional[dict[str, Any]] = None, tools: Optional[list[str]] = None,
                           skills: Optional[list[str]] = None) -> tuple[str, Optional[str]]:
        target = self._agent(agent)
        self._no_grants_for_a_machine(target, agent, tool_bindings, tools, skills)
        grants = {key: value for key, value in (("tool_bindings", tool_bindings),
                                                ("tool_scope", [list(tools)] if tools is not None else None),
                                                ("skills", self._skills(target, skills))) if value}
        service = self._sessions(target)
        llm = self._llm_for(target, advanced, llm_profile, llm_params)  # refused before an instance exists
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
        text = await self._run_agent(act, target, service, instance_id=instance, message=task, advanced=advanced,
                                     variables=vars, new=True, llm=llm, grants=grants)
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
        unknown one fails the activity, naming it, before an instance exists."""
        if not skills:
            return None
        try:
            return agent._run_skills(list(skills))
        except ValueError as exc:
            raise ActivityError("config", f"{agent.name}: {exc}") from None

    # ------------------------------------------------------------ the run's own session
    def _run_sessions(self) -> Any:
        """The session service of the runner -- the host of runs -- or None: then the run keeps no session."""
        service = getattr(self.runner, "_session_service", None)
        return service if getattr(service, "session_manager", None) is not None else None

    async def run_began(self, *, machine: str, title: str, params: dict[str, Any],
                        category: Optional[str] = None) -> None:
        """The run's own session, ``sg_<run id>``: its agents' instance sessions are its sub-sessions, so the
        session list shows the run with them -- under the caller's session when an agent started it (a machine
        facade, a tool call), at the top of its user's list otherwise. A resume finds it there already. The view
        of a run: a run never fails over it. ``category`` is the machine's agent group (its ``agent:`` block): the
        session's agent is the runner, which names none, so the list's folders file the run by this."""
        service = self._run_sessions()
        if service is None:
            return
        manager, user = service.session_manager, self.user_id or "anonymous"
        try:
            await manager.load_session(user, self.session_id)
            return  # a resume: begun before
        except Exception:
            pass
        try:
            created = await manager.create_session(
                user_id=user, title=f"{title or machine} · {self.session_id.removeprefix('sg_')}",
                agent_name=getattr(self.runner, "name", "stategraph_runner"),
                llm_profile=getattr(getattr(self.runner, "agent_config", None), "default_llm_profile", None) or "normal",
                session_id=self.session_id, parent_session_id=(self.nesting or {}).get("session"))
            # a level below its caller, or the top: the chat opens a session with a depth whose agent it cannot
            # pick -- the runner is private -- read-only (static/js/shell/sessions.js), so nobody types a message
            # that would run the runner on the session the run's tool activities use
            created["depth"] = int((self.nesting or {}).get("depth") or 0) + 1
            if category:
                created.setdefault("metadata", {})["category"] = category
            shown = json.dumps(params, ensure_ascii=False, indent=2) if params else "(none)"
            created["messages"].append(_run_message("user", f"Run of the state machine `{machine}`, params:\n\n"
                                                            f"```json\n{shown}\n```"))
            await manager.save_session(created)
        except Exception:
            logger.warning("stategraph: the session of run %s could not be created", self.session_id, exc_info=True)

    async def note(self, text: str) -> None:
        """What the run tells about itself (an emit activity), as a message in its session."""
        await self._append(text, "emit")

    async def run_ended(self, *, status: str, final_state: Optional[str], output: Any, error: Any) -> None:
        """How the run ended, as the answer in its session: status, final state, output or error."""
        lines = [f"The run ended **{status}**" + (f" in `{final_state}`" if final_state else "") + "."]
        if error:
            lines.append(f"\n**{error.get('type', 'error')}**: {error.get('message', '')}" if isinstance(error, dict)
                         else f"\n{error}")
        if output is not None:
            shown = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, indent=2)
            lines.append(f"\nOutput:\n\n```json\n{shown}\n```" if not isinstance(output, str) else f"\n{shown}")
        await self._append("\n".join(lines), "end")
        if self.ended is not None:
            try:
                result = self.ended(status)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:  # the run has ended and is recorded: telling its caller must not change that
                logger.warning("stategraph: the end of run %s was not handed on", self.session_id, exc_info=True)

    async def _show_call(self, act: "ActivityRun", agent: str, instance_id: str, task: str, request_id: str,
                         new: bool) -> None:
        """An agent activity as a call of the run in its session, keyed by the agent run's request id
        (``tool_request_ids``) -- the chat hangs the run read from the instance's session under it, as it hangs
        a sub-agent's under the call that spawned it. A new instance is listed among the session's sub-agents
        (``metadata.sub_agents``, the SAM's shape), which is what makes the chat look for them. Task and answer
        are cut here (SHOWN_CHARS): the instance's session holds them whole, and the run's session is written
        anew with every message."""
        call_id = f"sg_{request_id}"
        message = _run_message("assistant", "")
        message.update(tool_calls=[{"id": call_id, "type": "function", "function": {
            "name": agent, "arguments": json.dumps({"state": act.path, "task": _shown(task)}, ensure_ascii=False)}}],
            tool_request_ids={call_id: request_id})
        await self._append_message(message, "call")
        service = self._run_sessions()
        if new and service is not None:
            try:  # merged into what is there (save_session keeps the file's metadata, by design)
                await service.session_manager.update_session_metadata(
                    self.user_id or "anonymous", self.session_id, {"sub_agents": {instance_id: {
                        # not one of the SAM's open statuses: its limits count those, and these are not its
                        "instance_id": instance_id, "agent_type": agent, "status": "stategraph",
                        "created_at": message["timestamp"], "task_summary": task[:100]}}})
            except Exception:
                logger.warning("stategraph: instance %s was not listed in the session of run %s", instance_id,
                               self.session_id, exc_info=True)

    async def _show_answer(self, request_id: str, text: str) -> None:
        """What the call of ``_show_call`` answered, or why it failed -- right behind that call: parallel
        branches and emits write between a call and its answer, and the chat reads a call's answer from the
        messages up to the next call."""
        message = _run_message("tool", _shown(text))
        message["tool_call_id"] = f"sg_{request_id}"
        await self._append_message(message, "answer", behind=message["tool_call_id"])

    async def _append(self, content: str, what: str) -> None:
        """An assistant message in the run's session."""
        await self._append_message(_run_message("assistant", content), what)

    async def _append_message(self, message: dict[str, Any], what: str, behind: Optional[str] = None) -> None:
        """A message in the run's session -- at its end, or right behind the call ``behind`` names -- a view of
        the run: it never fails it."""
        service = self._run_sessions()
        if service is None:
            return
        manager, user = service.session_manager, self.user_id or "anonymous"
        try:
            lock = service.save_lock(self.session_id) if hasattr(service, "save_lock") else None
            async with lock if lock is not None else contextlib.nullcontext():
                data = await manager.load_session(user, self.session_id)
                messages = data["messages"]
                at = next((i + 1 for i in range(len(messages) - 1, -1, -1)
                           if any(call.get("id") == behind for call in messages[i].get("tool_calls") or ())),
                          len(messages)) if behind else len(messages)
                messages.insert(at, message)
                await manager.save_session(data)
        except Exception:
            logger.warning("stategraph: the %s of run %s was not written to its session", what, self.session_id,
                           exc_info=True)

    async def agent_continue(self, act: "ActivityRun", *, agent: str, instance_id: str, message: str,
                             advanced: bool, vars: dict[str, Any], llm_profile: Optional[str] = None,
                             llm_params: Optional[dict[str, Any]] = None,
                             tool_bindings: Optional[dict[str, Any]] = None, tools: Optional[list[str]] = None,
                             skills: Optional[list[str]] = None) -> str:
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
        llm = self._llm_for(target, advanced, llm_profile, llm_params)
        return await self._run_agent(act, target, service, instance_id=instance_id, message=message,
                                     advanced=advanced, variables=vars, new=False, llm=llm, grants=grants)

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


#: The shortest injected value _redact hides wherever it appears.
REDACT_MIN = 8


def _redact(result: Any, tool: str, inject_params: dict[str, dict[str, Any]]) -> Any:
    """Injected values never reach the journal, even when a tool echoes its arguments."""
    # a value worth hiding: text or a number of some length -- an empty one (an unset ${VAR}) would put
    # "[redacted]" between every character, a short one (5, "true") would garble every text that holds it (API-11)
    secrets = {str(v) for pattern, extra in inject_params.items() if fnmatch.fnmatchcase(tool, pattern)
               for v in (extra or {}).values()
               if isinstance(v, (str, int, float)) and not isinstance(v, bool) and len(str(v)) >= REDACT_MIN}
    if not secrets:
        return result

    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: scrub(v) for k, v in value.items()}
        if isinstance(value, list):
            return [scrub(v) for v in value]
        if isinstance(value, str):
            for secret in secrets:
                value = value.replace(secret, "[redacted]")
        return value

    return scrub(result)


# ------------------------------------------------------------------ config checks

@functools.cache
def _control_tools() -> tuple[str, ...]:
    """stategraph's tools that save, run or control machines: all of schema.yaml but the read-only ones."""
    import re

    from plugins.stategraph.server import READ_ONLY_TOOLS

    text = (Path(__file__).resolve().parents[1] / "schema.yaml").read_text(encoding="utf-8")
    return tuple(tool for tool in re.findall(r'name: "\{\{ name \}\}_(\w+)"', text) if tool not in READ_ONLY_TOOLS)


#: The meter of the call activity whose function runs now (CallKind): every LLM call made under it -- by the function,
#: by the code it calls (a caller's pipeline), by a tool it runs -- adds to it (hooks.StateGraphHooks on
#: post_llm_response). The context var goes along into tasks the function starts and into its worker thread.
CALL_SPEND: contextvars.ContextVar[Optional["_Spend"]] = contextvars.ContextVar("stategraph_call_spend",
                                                                                default=None)


class _Spend:
    """What an agent run cost: its LLM calls and its sub-agents' (their events come as ``sub_run``), each priced by
    the core's rule -- the provider's billed cost wins, else the price table's estimate. A final event repeats its
    run's last call: it counts only when it differs (the CLI counts so). LLM calls a tool makes itself are not in
    the run's events and not in here."""

    def __init__(self, model: Optional[str]) -> None:
        self.models: dict[str, Optional[str]] = {"": model}  # by run: "" the agent's own, else a sub-agent's run id
        self.batch: dict[str, bool] = {}
        self.last: dict[str, Any] = {}
        self.tokens = {"prompt": 0, "completion": 0, "cached": 0}
        self.cost = 0.0
        self.estimated = False
        self.unpriced = 0
        #: the calls counted last (hooks.py): each stategraph instance registers the hook and gets its own copy
        #: of the call's context -- one call must count once, also while parallel calls interleave their hooks
        self.counted: collections.deque = collections.deque(maxlen=64)

    def add(self, event: dict[str, Any]) -> None:
        run = ""
        if event.get("type") == "sub_run" and isinstance(event.get("event"), dict):
            run, event = str(event.get("run_id") or "?"), event["event"]
        kind, usage = event.get("type"), event.get("usage")
        if kind not in ("thinking_complete", "final") or not isinstance(usage, dict):
            return
        if kind == "final" and usage == self.last.get(run):
            return
        if kind == "thinking_complete" and isinstance(event.get("model"), str) and event["model"]:
            self.models[run] = event["model"]  # a final names no model, nor a batch: its run's last call does
            self.batch[run] = event.get("batch") is True
        self.last[run] = usage
        self.add_call(usage, self.models.get(run), is_batch=self.batch.get(run, False))

    def add_call(self, usage: dict[str, Any], model: Optional[str], *, is_batch: bool = False) -> None:
        """One LLM call, priced by the core's rule (what the tracker books for it)."""
        from agent_system.llm.pricing import normalize_usage, resolve_call_cost

        call = normalize_usage(usage)
        self.tokens["prompt"] += call.prompt_tokens
        self.tokens["completion"] += call.completion_tokens
        self.tokens["cached"] += call.cached_tokens
        cost, estimated = resolve_call_cost(usage, model, is_batch=is_batch)
        if cost is None:
            self.unpriced += 1
            return
        self.cost += cost
        self.estimated = self.estimated or estimated

    def into(self, meta: dict[str, Any]) -> None:
        """Add to the activity's meta: a feedback round's run adds to the rounds before it."""
        tokens = meta.setdefault("tokens", {"prompt": 0, "completion": 0, "cached": 0})
        for key, value in self.tokens.items():
            tokens[key] = tokens.get(key, 0) + value
        meta["cost"] = round((meta.get("cost") or 0.0) + self.cost, 6)
        if self.models.get(""):
            meta["model"] = self.models[""]
        if self.estimated:
            meta["cost_is_estimate"] = True
        if self.unpriced:  # the cost leaves these out: no billed figure, no price for their model
            meta["cost_unpriced_calls"] = meta.get("cost_unpriced_calls", 0) + self.unpriced


def _protect(act: "ActivityRun", request_id: str) -> None:
    """A finally or close activity's request runs to its end (§3.10): no cancel of the requests around it cuts it --
    a terminate of its run, nor a cancel of the caller's request tree above the run; only the platform's forced
    cancel after the cleanup timeout does."""
    if act.finalizer:
        from agent_system.core.cancellation import get_cancellation_manager

        get_cancellation_manager().protect(request_id)


def _unprotect(act: "ActivityRun", request_id: str) -> None:
    if act.finalizer:
        from agent_system.core.cancellation import get_cancellation_manager

        get_cancellation_manager().unprotect(request_id)


def scope_pattern_problem(agent: str, pattern: str, config: Any) -> Optional[str]:
    """Why an agent activity's ``tools`` pattern can match no tool the agent may call, as far as its configuration
    shows (its tool names are known only once its servers run): a ``server/tool`` pattern whose server no allowlist
    entry reaches, or whose tool name lacks that server's prefix -- tool names carry it (``files/files_read``)."""
    import fnmatch

    if config is None or "/" not in pattern:
        return None
    server_part, _, tool_part = pattern.partition("/")
    tools = getattr(getattr(config, "agent_config", None), "tools", None)
    allowed = [str(entry) for entry in getattr(tools, "allowed", None) or []]
    servers = [entry.partition("/")[0] if "/" in entry else entry for entry in allowed]
    # a wildcard without a slash matches bare tool names (tool_matches_patterns): any server's tools may pass it
    any_server = any("/" not in entry and "*" in entry for entry in allowed)
    if not any_server and not any(fnmatch.fnmatchcase(server_part, entry) or fnmatch.fnmatchcase(entry, server_part)
                                  for entry in servers):
        return (f"tools: {pattern!r} matches no tool {agent} may call -- its allowlist reaches no server "
                f"{server_part!r} ({', '.join(allowed) or 'nothing allowed'})")
    if not any(ch in pattern for ch in "*?[") and not tool_part.startswith(f"{server_part}_"):
        return (f"tools: {pattern!r} matches no tool -- tool names carry their server's prefix "
                f"({server_part}/{server_part}_{tool_part})")
    return None


def make_config_check(system_config: Any, *, runner: str, own_instance: str,
                      is_agent: Optional[Callable[[str], Optional[bool]]] = None, default_runner: Optional[str] = None,
                      semaphores: Optional[Callable[[], dict[str, Any]]] = None, caller: Optional[str] = None):
    """SG007: can the configuration run what a machine names? Same matchers as the runtime.

    ``caller``: the agent that wrote a dynamic workflow (service.start_workflow). Its machine may then name only the
    agents that agent could start through a SAM of its own, and call only the tools it may call itself -- a
    workflow never reaches further than its author. Without it (every other machine) nothing changes.

    ``runner`` is the runner of a machine whose folder no runner claims (runners.py): a tool question that carries
    the run's root file (``extra["root"]``, as the validator asks it) is checked against the root's runner, one
    without it -- the run time's, whose backend knows its runner -- against ``runner``. ``default_runner``: the
    instance's, when ``runner`` is another: it is a runner too, and no agent to call.

    ``is_agent(name)`` answers from the running registry whether a server is an agent (None: it does not
    know); without it the configuration alone is checked, and a tool server named as an agent fails at run
    time instead. ``semaphores()``: the instance's semaphores as its runs read them (else its configuration's).
    """
    from agent_system.config.settings import _resolve_server_inheritance, get_tool_server_config
    from agent_system.servers.agent.components.server_resolution import resolve_longest_prefix
    from agent_system.servers.agent.tool_schema_builder import tool_matches_patterns

    from plugins.stategraph.runners import DEFAULT_RUNNER, runner_names, runner_of

    servers = getattr(getattr(system_config, "plugins", None), "servers", None) or {}
    runners = runner_names(system_config, runner) | ({default_runner} if default_runner else set())
    @functools.cache
    def final_type(name: str) -> str:
        try:
            return _resolve_server_inheritance(name, system_config)[0]
        except Exception:
            return str(getattr(servers.get(name), "type", "") or "")

    stategraphs = {own_instance} | {name for name in servers if final_type(name) == "stategraph"}

    sams = sorted(name for name in servers if final_type(name) == "sub_agent_manager")

    def may_call(config: Any, tool: str, owner: str) -> bool:
        tools = getattr(getattr(config, "agent_config", None), "tools", None)
        allowed = list(getattr(tools, "allowed", None) or [])
        blocked = list(getattr(tools, "blocked", None) or [])
        return tool_matches_patterns(tool, owner, allowed) and not tool_matches_patterns(tool, owner, blocked)

    def own_reason(name: str) -> Optional[str]:
        """Why agent ``name`` itself would save, start or control machines; None when it would not."""
        if name in runners or any((getattr(server(sg), "runner_agent", None) or DEFAULT_RUNNER) == name
                                  for sg in stategraphs if server(sg) is not None):
            return f"{name!r} is a runner: it hosts runs' tool activities and is no agent to call"
        if final_type(name) == "stategraph_machine":
            return (f"{name!r} runs a machine as an agent: a machine may not start machines -- import that "
                    "machine and use it as a submachine (machine:)")
        config = server(name)
        tool = next((f"{instance}_{tool}" for instance in sorted(stategraphs) for tool in _control_tools()
                     if config is not None and may_call(config, f"{instance}_{tool}", instance)), None)
        return f"agent {name!r} may call {tool}: a machine may not save, run or control machines" if tool else None

    @functools.cache
    def reaching() -> dict[str, str]:
        """Every configured agent that reaches machines, and why: itself, or an agent it can start through a
        SAM it may call -- the whole graph at once, walked back from the ones that reach them themselves."""
        from agent_system.auth.agent_access import agent_allowed

        names = sorted(name for name in servers if server(name) is not None)
        why = {name: reason for name in names if (reason := own_reason(name))}
        starters: dict[str, list[tuple[str, str]]] = {}  # spawned -> [(the agent that can start it, through)]
        for sam in (s for s in sams if server(s) is not None):
            allowed = list(getattr(server(sam), "allowed_agents", None) or ["*"])  # the SAM's own default
            blocked = list(getattr(server(sam), "blocked_agents", None) or [])
            callers = [name for name in names if may_call(server(name), f"{sam}_manage_sub_agent", sam)]
            for spawned in (n for n in names if callers and agent_allowed(n, allowed, blocked)):
                starters.setdefault(spawned, []).extend((caller, sam) for caller in callers if caller != spawned)
        queue = sorted(why)
        while queue:
            spawned = queue.pop(0)
            for caller, sam in starters.get(spawned, []):
                if caller not in why:
                    why[caller] = f"agent {caller!r} can start {spawned!r} through {sam} -- {why[spawned]}"
                    queue.append(caller)
        return why

    @functools.cache
    def server(name: str) -> Any:
        try:
            config = get_tool_server_config(name, system_config)
        except Exception:
            return None
        return config if config is not None and getattr(config, "enabled", False) else None

    def runner_refuses(tool: str, prefix: str, name: str) -> Optional[str]:
        """Why runner ``name`` may not call ``tool`` (None: it may): tool activities go through its allowlist."""
        host = server(name)
        if host is None:
            return f"runner agent {name!r} is not configured or not enabled"
        tools = getattr(getattr(host, "agent_config", None), "tools", None)
        allowed = list(getattr(tools, "allowed", None) or [])
        blocked = list(getattr(tools, "blocked", None) or [])
        if not tool_matches_patterns(tool, prefix, allowed) or tool_matches_patterns(tool, prefix, blocked):
            return f"{tool!r} is not in {name}'s tool allowlist"
        return None

    def caller_cannot_start(name: str) -> Optional[str]:
        """Why the workflow's author could not start agent ``name`` itself (None: it could, or no author)."""
        if caller is None:
            return None
        from agent_system.auth.agent_access import agent_allowed

        author = server(caller)
        if author is None:
            return f"the workflow's author {caller!r} is not configured or not enabled"
        for sam in sams:
            config = server(sam)
            if (config is not None and may_call(author, f"{sam}_manage_sub_agent", sam)
                    and agent_allowed(name, list(getattr(config, "allowed_agents", None) or ["*"]),
                                      list(getattr(config, "blocked_agents", None) or []))):
                return None
        return (f"agent {name!r}: {caller} could not start it through a sub-agent manager of its own, so its "
                "workflow may not either")

    def caller_cannot_call(tool: str, prefix: str) -> Optional[str]:
        """Why the workflow's author may not call ``tool`` itself (None: it may, or no author)."""
        if caller is None:
            return None
        author = server(caller)
        if author is None:
            return f"the workflow's author {caller!r} is not configured or not enabled"
        if may_call(author, tool, prefix):
            return None
        return f"tool {tool!r} is not in {caller}'s own tool allowlist, so its workflow may not call it"

    def check(what: str, name: str, extra: dict[str, Any]) -> Optional[str]:
        if what == "vars_from":
            return None if server(name) is not None else f"agent {name!r} is not configured or not enabled"
        if what == "agent":  # the backend runs the registered agent itself; the machine file names it
            config = server(name)
            if config is None:
                return f"agent {name!r} is not configured or not enabled"
            if is_agent is not None and is_agent(name) is False:
                return f"{name!r} is not an agent"
            return reaching().get(name) or caller_cannot_start(name)
        if what == "tool":
            owner, prefix = resolve_longest_prefix(lambda p: p if p in servers else None, name)
            if owner is None:
                return f"tool {name!r}: no configured server owns it (tool names carry the server prefix)"
            if prefix == own_instance or server(prefix) is not None and final_type(prefix) == "stategraph":
                return f"tool {name!r} belongs to stategraph itself: a machine may not save, run or control machines"
            if server(prefix) is not None and final_type(prefix) == "sub_agent_manager":
                return (f"tool {name!r} belongs to the SAM {prefix}: a machine starts agents with an agent activity, "
                        "which the run journals and cancels with itself")
            host, claimed_twice = runner_of(system_config, extra.get("root"), runner)
            if claimed_twice:
                return f"tool {name!r}: {claimed_twice}"
            refused = runner_refuses(name, prefix, host)
            if refused is None:
                return caller_cannot_call(name, prefix)
            return refused if server(host) is None else f"tool {refused} (the runner is the boundary)"
        if what == "offer":  # an agent: block's name: free -- or this machine's own offer, declared at the start
            held = servers.get(name)  # the offer is the machine's, whichever instance (sharing its folder) made it
            same = final_type(name) == "stategraph_machine" and str(getattr(held, "machine", None) or "") == extra.get(
                "machine")
            if held is None or same and getattr(held, "from_machine_file", False):
                return None
            if same:
                return (f"a config entry holds {name!r} for this machine: its settings run, not this block's -- "
                        "remove the entry or name the agent")
            return f"{name!r} is the name of another server ({final_type(name) or 'unknown type'}); name the agent"
        if what == "llm_profile":
            llm = getattr(system_config, "llm_system", None)
            profiles = getattr(llm, "profiles", None) or {}
            return None if name in profiles else (f"LLM profile {name!r} is not configured "
                                                  f"(known: {', '.join(sorted(profiles)) or 'none'})")
        if what == "profile":
            llm = getattr(system_config, "llm_system", None)
            profiles = getattr(llm, "decision_profiles", None) or {}
            if name not in profiles:
                return f"decision profile {name!r} is not configured (known: {', '.join(profiles) or 'none'})"
            return None
        if what == "tool_scope":  # a warning: an agent activity's literal tools pattern that can reach no tool
            return scope_pattern_problem(name, extra["pattern"], server(name))
        if what == "semaphore":  # the acquire and release kinds: the instance's semaphores setting (FEAT-2)
            known = semaphores() if semaphores is not None else semaphores_of(server(own_instance))
            if name not in known:
                return (f"semaphore {name!r} is not in {own_instance}'s semaphores setting (known: "
                        f"{', '.join(sorted(known)) or 'none'}): a run fails there with error 'config'")
            return None
        return None

    return check


def semaphores_of(config: Any) -> dict[str, int]:
    """An instance's ``semaphores`` setting -- ``{name: capacity}`` -- with the entries that are a whole number of
    at least 1; the others are left out (the server names them)."""
    raw = getattr(config, "semaphores", None)
    if not isinstance(raw, dict):
        return {}
    return {str(name): capacity for name, capacity in raw.items()
            if isinstance(capacity, int) and not isinstance(capacity, bool) and capacity >= 1}
