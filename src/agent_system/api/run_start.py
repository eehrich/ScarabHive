"""A run the API starts, from the request to the last thing it lets go of: POST /run (run_routes), /events
(event_routes) and a woken turn (woken_runs).

``asked_from`` reads the request, ``validate_client_request_id`` checks the id a caller gives its run,
``run_for`` picks the agent and its model (``get_agent_with_overrides``). The ``ApiRun`` it returns opens and
claims the session and begins the run as a background job. The run belongs to that job: it saves the session
and lets go of everything as it ends, whoever is still there. A stream only reads the job (``job_lines``,
``sse_response``), and a caller that waits waits for its end.

How a session is held across processes is in session_writes, which the appends and the chat commands share.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Mapping, Optional

from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from agent_system import app_state
from agent_system.api.app_context import AppContext, NotAnAgent, lookup_agent
from agent_system.api.session_writes import claim_session, let_go
from agent_system.auth.session_access import viewer
from agent_system.core.request_context import (
    register_request_user,
    release_request_user_tree,
    release_run_attended,
    set_run_attended,
)
from agent_system.core.session_ids import validate_session_id
from agent_system.core.session_presence import forget_stop
from agent_system.llm.model_tiers import START_TIERS, llm_profiles, llm_tiers_problem, run_tiers
from agent_system.services.background_job_manager import (
    BackgroundJob,
    DuplicateRequestIdError,
    get_background_job_manager,
)
from agent_system.services.session_store import SessionPermissionError
from agent_system.servers.agent.components.status_forwarding import in_line_with_a_live_run
from agent_system.servers.agent.refusals import refused_before_the_run
from agent_system.servers.agent.result_utils import RunOutcome
from agent_system.utils.id import short_id
from agent_system.utils.json_utils import dumps_lenient, safe_serialize
from agent_system.utils.params import bool_param

logger = logging.getLogger(__name__)


def asks_a_person(attended: bool, current_user: Any, auth_enabled: bool) -> bool:
    """Whether a run may put questions to the person who started it: the client
    says it shows them (``attended``), and that person can answer -- signed in,
    or authentication is off. Nobody signed in with authentication on cannot (an
    anonymous visitor, an endpoint that let the request through without a user):
    the answer route takes a sign-in, so a question would only time out."""
    if not attended:
        return False
    if not auth_enabled:
        return True
    return current_user is not None and getattr(current_user, "is_authenticated", True) is not False


async def validate_client_request_id(client_request_id: str) -> str:
    """Guard a caller-supplied request_id before adopting it for a NEW run.

    Shared by POST /run and GET/POST /events (non-reconnect path). The id
    flows into log lines, ownership maps and cancellation-token keys, so:
      - format whitelist (8-64 url-safe chars) → 400;
      - 409 when the id is already live ANYWHERE (BackgroundJob, any
        registry agent, default agent) — the duplicate-dispatch guard: a
        caller retry that fires while the original run is still grinding
        gets a clean 409 instead of silently starting a second run;
      - 409 when the id and a live run's id are in line, one being the other
        followed by `_…`: that is how the server names a run's sub-runs, and
        every stream above a run takes what starts with its id and `_`. Such
        an id would read as a live run's sub-run and be handed its events, or
        make a live run's sub-runs read as its own. (A job dispatched again
        under its id while a sub-agent of its last attempt still works waits
        for that one, as it waits for a run of its own id.)
    """
    rid = str(client_request_id)
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", rid):
        raise HTTPException(
            status_code=400,
            detail="invalid request_id: expected 8-64 chars [A-Za-z0-9_-]",
        )
    if in_line_with_a_live_run(rid):
        raise HTTPException(
            status_code=409,
            detail=f"request_id {rid} is in line with a run in flight (one extends the other by _)",
        )
    if await get_background_job_manager().is_request_active_anywhere(rid):
        raise HTTPException(
            status_code=409,
            detail=(
                f"request_id {rid} is already active — "
                "the original run is still in flight"
            ),
        )
    # A new run under an id that was stopped before (a job queue dispatches a run
    # again under its id): that stop was the earlier run's (core/session_presence/).
    # Here and nowhere else -- the ids every other caller mints are new, and a stop
    # noted before their run registers is theirs.
    forget_stop(rid)
    return rid


def _object_from(raw: Any, name: str, problem_of: Callable[[Any], Optional[str]]) -> dict:
    """A request's field *name*: an object (JSON body) or its JSON text (a form field); 400 if neither, or if
    *problem_of* finds one."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raise HTTPException(status_code=400, detail=f"{name} is not valid JSON")
    problem = problem_of(raw)
    if problem:
        raise HTTPException(status_code=400, detail=problem)
    return dict(raw)


def llm_params_from(raw: Any) -> dict:
    """A request's llm_params, what a chat set for its model."""
    from agent_system.llm.factory import chat_llm_params_problem

    return _object_from(raw, "llm_params", chat_llm_params_problem)


def llm_tiers_from(raw: Any, ctx: AppContext) -> dict:
    """A request's llm_tiers, the models its session chose for the worker and the advanced tier
    (llm/model_tiers.py). A profile the configuration does not have is a 400 too: run without it, every
    sub-agent would silently go out on another model than the one shown."""
    return _object_from(raw, "llm_tiers", lambda tiers: llm_tiers_problem(tiers, llm_profiles(ctx.live_config())))


def start_tiers_from(raw: Any, ctx: AppContext) -> Optional[dict]:
    """A request's start_tiers, the models chosen for the agent it starts, by tier (model_tiers.StartTiers); None
    without any. {} is a choice too: the agent on its own tier, its own models."""
    if raw is None or raw == "":
        return None
    return _object_from(raw, "start_tiers", lambda tiers: llm_tiers_problem(
        tiers, llm_profiles(ctx.live_config()), tiers=START_TIERS, name="start_tiers"))


@dataclass(slots=True)
class RunAsked:
    """What a caller asks for with POST /run or /events; ``asked_from`` reads it."""
    task: str
    session_id: Optional[str]
    agent_name: Optional[str]
    llm_profile: Optional[str]
    session_title: Optional[str]
    request_id: Optional[str]
    llm_params: dict
    llm_tiers: dict
    start_tiers: Optional[dict]
    force: bool         # run a session another process holds
    attended: bool      # the client shows the run's questions to the person who started it
    detach: bool        # answer at once and run on
    rerun_ended: bool   # run a job that broke off again under its request_id


def text_field(fields: Mapping[str, Any], name: str) -> Optional[str]:
    """A request's field *name*, or None when it is missing or empty; 400 if it is no text."""
    value = fields.get(name)
    if value is not None and not isinstance(value, str):
        raise HTTPException(status_code=400, detail=f"'{name}' must be text")
    return value or None


def asked_from(fields: Mapping[str, Any], ctx: AppContext) -> RunAsked:
    """The run a request asks for, from its JSON body, its form or its query alike; 400 for a field that is not
    what it must be. What only a new run needs -- a task, a profile the configuration has -- is asked where it
    starts: a client that reconnects names what its run started with."""
    session_id = text_field(fields, "session_id")
    try:
        if session_id:
            validate_session_id(session_id)
        flags = {name: bool_param(fields, name) for name in ("force", "attended", "detach", "rerun_ended")}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return RunAsked(
        task=text_field(fields, "task") or "",
        session_id=session_id,
        agent_name=text_field(fields, "agent_name"),
        llm_profile=text_field(fields, "llm_profile"),
        session_title=text_field(fields, "session_title"),
        request_id=text_field(fields, "request_id"),
        llm_params=llm_params_from(fields.get("llm_params")),
        llm_tiers=llm_tiers_from(fields.get("llm_tiers"), ctx),
        start_tiers=start_tiers_from(fields.get("start_tiers"), ctx),
        **flags,
    )


def _agent_not_found(agent_name: str) -> HTTPException:
    """POST /run's and /events' answer for an agent name nothing is registered under."""
    return HTTPException(
        status_code=404,
        detail=(
            f"agent_not_found:{agent_name}. "
            "Check the plugin name (registered tool server name, not "
            "the agent yaml filename) and that the plugin is loaded."
        ),
    )


def get_agent_with_overrides(ctx: AppContext, agent_name: Optional[str] = None,
                             llm_profile: Optional[str] = None,
                             *, requester: Any, llm_params: Optional[dict] = None):
    """Get agent instance with optional overrides.

    Args:
        agent_name: Name of agent to use (None = use default global agent)
        llm_profile: LLM profile to use (None = use agent's configured profile)
        llm_params: what a chat set for its model (llm_params_from checked it); without a
            profile they apply to the agent's own primary, which is no switch of model
        requester: the caller the endpoint resolved; an agent it may not run
            (its role gate) is answered as an unknown agent (404), the default
            agent -- which has a name only the server knows -- with a 403.
            Keyword and required: a run started without asking is the hole.

    Returns:
        Tuple of (agent_instance, llm_override, llm_profile_info)
        - agent_instance: The selected agent
        - llm_override: LLM client to pass to run_events (None if using agent's default)
        - llm_profile_info: Profile info string for status display (None if no override)
    """
    selected_agent = ctx.agent
    llm_override = None
    llm_profile_info = None

    # Override agent if specified. When the caller passes an
    # EXPLICIT agent_name we must NOT silently fall back to the
    # default agent — that turns an "agent name typo" or a "plugin
    # not loaded" bug into a chat_agent run that returns HTTP 200,
    # which downstream batch dispatchers (a job queue's generation
    # / fix jobs) treat as success. Strict 404 instead, so the caller's
    # job-row goes 'failed' with a useful error.
    if agent_name and agent_name != selected_agent.name:
        try:
            selected_agent = lookup_agent(ctx.app, agent_name)
            # Always, an agent that has one included: build_app may have replaced the service since.
            selected_agent._session_service = app_state.session_service
            logger.debug(f"Injected SessionService into agent '{agent_name}' via /run endpoint")
        except KeyError:
            logger.warning(
                "Agent '%s' not found — returning 404 (no silent fallback)",
                agent_name,
            )
            raise _agent_not_found(agent_name)
        except NotAnAgent:
            raise HTTPException(status_code=400, detail=f"'{agent_name}' is not an agent")
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to get agent: {str(e)}")

    # The role gate, for the named agent and the default one alike -- before
    # an LLM client is built for a run that is not going to happen.
    if ctx.gate_refuses(selected_agent, requester):
        if agent_name:
            raise _agent_not_found(agent_name)
        raise HTTPException(status_code=403, detail="Permission denied")

    # Resolved against the LIVE config: a reload may have added the profile. One it does not have is refused --
    # run on another model instead, neither the answer nor the session's record would say so.
    if llm_params and not llm_profile:
        llm_profile = selected_agent.agent_config.default_llm_profile
    if llm_profile:
        from agent_system.llm.factory import UnknownLLMProfile, override_for_profile

        try:
            llm_override, llm_profile_info = override_for_profile(
                ctx.live_config(), selected_agent.agent_config, llm_profile, llm_params or None)
        except UnknownLLMProfile:
            raise HTTPException(status_code=400, detail=f"LLM profile '{llm_profile}' is not configured")
        except Exception as e:
            logger.error(f"Failed to create LLM override: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Failed to apply LLM profile: {str(e)}")

    return selected_agent, llm_override, llm_profile_info


async def open_session_for_run(selected_agent, user_id: str, session_id: str,
                               llm_profile: Optional[str], llm_choice: dict) -> bool:
    """SessionService.open_for_run for /run and /events; whether the session
    existed. 403 for another user's session, 503 for one that is there and
    cannot be read.

    While a run of this process has the session, the tracker holds that
    run's state -- a session it has not saved yet reads as new, and must
    not be reset under it (in_use). Another user's such run answers 403:
    the metadata this writes would hand them its session.
    """
    running = (await get_background_job_manager().active_sessions()).get(session_id)
    if running is not None and running.get("user_id") not in (None, user_id):
        raise HTTPException(status_code=403,
                            detail=f"Permission denied: session {session_id} belongs to another user")
    try:
        return await app_state.session_service.open_for_run(
            selected_agent, user_id, session_id,
            llm_profile or selected_agent.agent_config.default_llm_profile,
            in_use=running is not None, llm_choice=llm_choice)
    except SessionPermissionError as e:
        raise HTTPException(status_code=403, detail=f"Permission denied: {e}")
    except (OSError, ValueError) as e:
        raise HTTPException(status_code=503, detail=f"Session {session_id} could not be read "
                                                    f"({type(e).__name__}); nothing was run") from e


@dataclass(eq=False)
class ApiRun:
    """One run and what it holds: its session, its request id, the caller's marks. ``open``, ``claim`` and
    ``begin`` in this order; from ``begin`` on it belongs to its job, which settles it as it ends."""
    agent: Any
    user_id: str
    request_id: str
    session_id: str
    task: Any
    #: What the caller chose for the model: {"profile", "params", "tiers", "start_tiers"}. The session's record keeps
    #: it. A session goes on with the start_tiers it was started with (_take_start_tiers).
    llm_choice: dict
    llm_override: Any = None
    llm_profile_info: Optional[str] = None
    title: Optional[str] = None     # names a session the run creates
    attended: bool = False          # a person reads the run and can answer what it asks
    #: Set for a caller that wants the answer: the run's events are taken into it.
    outcome: Optional[RunOutcome] = None
    job: Optional[BackgroundJob] = None
    _held: Optional[str] = None
    _opening: Optional[int] = None  # the tracker's number of this run's opening of the session
    _opened_before: Optional[int] = None  # and of the one before it, when another request has the session
    _refused: bool = False
    _unsaved: bool = False          # the tracker has the only copy of the conversation

    async def close_llm(self) -> None:
        """Close the per-run LLM override client once, if one was created."""
        client, self.llm_override = self.llm_override, None
        if client is not None:
            from agent_system.llm.factory import close_client
            await close_client(client)

    async def open(self) -> None:
        """Read the session, or start a new one (open_session_for_run's 403 and 503)."""
        self._opened_before = self.agent._session_tracker.last_opened(self.session_id)
        try:
            exists = await open_session_for_run(
                self.agent, self.user_id, self.session_id, self.llm_choice["profile"], self.llm_choice)
        except BaseException:
            await self.close_llm()
            raise
        self._opening = self.agent._session_tracker.last_opened(self.session_id)
        self._take_start_tiers()
        if exists:
            self.title = None

    def _take_start_tiers(self) -> None:
        """The tiers the session's agent was started with, unless this run brings its own: what the opening left with
        the session (SessionService._open)."""
        from agent_system.cli_utils.session_defaults import usable_start_tiers

        if self.llm_choice.get("start_tiers") is None:
            stored = (self.agent._session_tracker.get_session_metadata(self.session_id) or {}).get("start_tiers")
            self.llm_choice["start_tiers"] = usable_start_tiers(stored, self.session_id, self.agent.system_config)

    async def claim(self, force: bool = False) -> None:
        """Hold the session against other processes (session presence) until it is saved after the run; 409 when
        one of them has it."""
        try:
            refusal, self._held = await claim_session(self.agent, self.session_id, self.user_id, force)
            if refusal:
                raise HTTPException(status_code=409, detail=refusal)
        except BaseException:
            self.leave()
            await self.close_llm()
            raise

    async def begin(self, runner: Optional[Callable[[], Any]] = None, *, mirror: bool = False) -> None:
        """Start the job on ``runner`` (``events`` without one); 409 while a run goes on under the id, which
        validate_client_request_id cannot rule out for two requests at the same time."""
        try:
            self.job = await get_background_job_manager().create_job(
                request_id=self.request_id, user_id=self.user_id, agent_name=self.agent.name,
                session_id=self.session_id, agent_runner=runner or self.events,
                llm_profile=self.llm_choice["profile"], llm_params=self.llm_choice["params"],
                llm_tiers=self.llm_choice["tiers"], mirror=mirror)
        except DuplicateRequestIdError:
            logger.warning("Refused duplicate request_id=%s: a job is already running under it", self.request_id)
            self.leave()
            await self.close_llm()
            raise HTTPException(status_code=409, detail="request_id is already running -- reconnect instead of "
                                                        "starting a second run")
        except BaseException:
            self.leave()
            await self.close_llm()
            raise
        # Not before: under a refused duplicate's id the entry is the running one's
        register_request_user(self.request_id, self.user_id)
        self.job.task.add_done_callback(lambda _task: self._settle())

    def leave(self) -> None:
        """Let go of the session when no run follows."""
        let_go(self.agent, self._held, self.user_id)
        self._held = None
        self._withdraw()

    def _withdraw(self) -> None:
        self.agent._session_tracker.withdraw_opening(self.session_id, self._opening, self._opened_before)

    async def events(self) -> AsyncIterator[dict]:
        """The run's events, then the save after it: what the job runs."""
        # Set by the run itself: a request refused under its id never touches the mark
        set_run_attended(self.request_id, self.attended)
        self._unsaved = True
        try:
            # Closed here, whatever breaks the loop: left to the garbage collector, a run keeps its session's lock
            async with aclosing(self.agent.run_events(
                    self.task, request_id=self.request_id, session_id=self.session_id,
                    llm_override=self.llm_override, llm_profile_info_override=self.llm_profile_info,
                    llm_tiers=run_tiers(self.llm_choice))) as events:
                async for event in events:
                    self._saw(event)
                    yield event
        except (asyncio.CancelledError, GeneratorExit):
            if self.outcome is not None and self.outcome.final is None and self.outcome.cancelled is None:
                self.outcome.cancelled = {}     # cut off, the run itself says nothing
            raise
        except Exception as error:
            if self.outcome is None:
                raise
            # The caller's answer names it, as collect_final_result has it
            failed = {"type": "error", "request_id": self.request_id, "message": str(error)}
            self.outcome.take(failed)
            yield failed
        finally:
            try:
                await self._save()
            finally:
                await self.close_llm()

    def _saw(self, event: dict) -> None:
        """Before an event goes on. The run waits at it meanwhile, so no save of the run comes before the title."""
        self._refused = self._refused or refused_before_the_run(event)
        if event.get("type") == "start":
            tracker = self.agent._session_tracker
            title = (self.title or "").strip()
            if title:
                tracker.carry_title(self.session_id, title)
            tracker.set_session_metadata(self.session_id, {
                "user_id": self.user_id, "agent_name": self.agent.name, "llm_profile": self._llm_profile,
                "llm_choice": self.llm_choice})
        if self.outcome is not None:
            self.outcome.take(event)

    @property
    def _llm_profile(self) -> str:
        return self.llm_choice["profile"] or self.agent.agent_config.default_llm_profile

    async def _save(self) -> None:
        """The session after its run -- not one the run was refused, nor one somebody holds by now (after_run):
        another run, or an append that saves it itself."""
        if app_state.session_service and not self._refused:
            self._unsaved = not await app_state.session_service.save_session(
                self.agent, self.user_id, self.session_id, self.agent.name, self._llm_profile,
                after_run=True, llm_choice=self.llm_choice)

    def _settle(self) -> None:
        """The job is over. The saved session leaves the agent's memory, the next turn reads it from disk; only
        now, since a page that loads it during the job is shown the live state, which goes with it."""
        release_run_attended(self.request_id)
        release_request_user_tree(self.request_id)
        let_go(self.agent, self._held, self.user_id)
        if self._refused:
            self._withdraw()
        elif not self._unsaved:
            self.agent._session_tracker.forget_if_untouched(self.session_id, self._opening, self.request_id)
        else:
            self.agent._session_tracker.close_opening(self.session_id, self._opening)
        if self.llm_override is not None:
            try:
                asyncio.get_running_loop().create_task(self.close_llm())
            except RuntimeError:
                pass

    async def ended(self) -> None:
        """Until the run is over and settled. Whoever waits here takes the run along when cancelled."""
        assert self.job is not None
        try:
            await asyncio.wait({self.job.task})
        except asyncio.CancelledError:
            self.job.task.cancel()
            await asyncio.wait({self.job.task})
            raise


def run_for(ctx: AppContext, asked: RunAsked, current_user: Any, request_id: str) -> ApiRun:
    """The run *asked* for, on its agent and model (get_agent_with_overrides), with nothing opened yet."""
    agent, llm_override, llm_profile_info = get_agent_with_overrides(
        ctx, asked.agent_name, asked.llm_profile, requester=current_user, llm_params=asked.llm_params)
    return ApiRun(
        agent=agent, user_id=viewer(current_user), request_id=request_id,
        session_id=asked.session_id or short_id(), task=asked.task,
        llm_choice={"profile": asked.llm_profile, "params": asked.llm_params, "tiers": asked.llm_tiers,
                    "start_tiers": asked.start_tiers},
        llm_override=llm_override, llm_profile_info=llm_profile_info, title=asked.session_title,
        attended=asks_a_person(asked.attended, current_user, ctx.live_config().auth.enabled))


def sse_data(event: Any) -> str:
    """An event as the data line of a stream. A tool may answer with what JSON has no type for (a date, a set, a
    tuple as key): shown as text."""
    try:
        return f"data: {dumps_lenient(event)}\n\n"
    except (TypeError, ValueError):
        return f"data: {safe_serialize(event)}\n\n"


async def follow_lines(ctx: AppContext, run: Any, cursor: int = 0, named: bool = False) -> AsyncIterator[str]:
    """What a run says -- a BackgroundJob, or a sub-agent's RunSaid -- from event ``cursor`` on as SSE lines, a
    keepalive while it is quiet. ``named``: an ``event:`` line before each event, as /run with files sends them."""
    async with aclosing(run.follow(cursor, ctx.config.status.sse_keepalive_interval)) as events:
        async for event in events:
            if event is None:
                yield ":keepalive\n\n"
            else:
                yield (f"event: {event.get('type')}\n" if named else "") + sse_data(event)


async def job_lines(ctx: AppContext, job: BackgroundJob, cursor: int = 0, named: bool = False) -> AsyncIterator[str]:
    """follow_lines of a job, counted as one of its readers. Ends once the job has let go of its session, so the
    client's next message finds it free."""
    job.reader_came()
    try:
        async with aclosing(follow_lines(ctx, job, cursor, named)) as lines:
            async for line in lines:
                yield line
        await asyncio.wait({job.task})
    finally:
        job.reader_left()


def sse_response(stream) -> StreamingResponse:
    """A stream of Server-Sent Events whose generator is closed as soon as its client has gone.

    Starlette cancels a response whose client went away but never closes its body
    generator. Caught at a yield -- in the middle of a send, or at a stream's
    farewell line -- the generator waited there for the garbage collector, and its
    ``finally`` with it: the job's reader count, the run's session save, its hold on
    the session, the request's owner entries.
    """
    async def close() -> None:
        # A coroutine function: handed `stream.aclose` itself, Starlette takes it for a plain
        # callable, calls it in a thread -- and the awaitable it returns is never awaited.
        await stream.aclose()

    # X-Accel-Buffering: nginx passes each event on instead of collecting them
    return StreamingResponse(stream, media_type="text/event-stream", background=BackgroundTask(close),
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
