"""The steps agent-cli's `run` and `chat` take the same way as agent-run.

Both continue the same sessions, so which model a run goes out on, what goes in, how its session is held, opened
and saved is decided once. The order of the steps is each entry point's own: agent-run is one coroutine
(agent_run.main_async), agent-cli a sequence on a loop that stays open (commands/run.py). A step that cannot go
on ends the process (refuse).
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Dict, List, NoReturn, Optional, Tuple, Union

from ..core.session_ids import is_ephemeral_session
from ..core.session_presence import SessionBusy
from ..llm.model_tiers import llm_profiles, llm_tiers_problem
from ..services.session_store import SessionPermissionError
from .agent_runner import exit_stopped
from .attachments import greedy_attach_hint, sort_attachments
from .common import format_error
from .session_defaults import (
    choose_llm_profile,
    load_session_llm_params,
    load_session_llm_tiers,
    load_session_start_tiers,
    profile_for_record,
)

if TYPE_CHECKING:
    from ..config.models import AgentSystemConfig
    from ..llm.models import ChatMessage
    from ..servers.agent.server import Agent

logger = logging.getLogger(__name__)


@dataclass
class LLMChoice:
    """The model a run goes out on."""

    #: The profile forced on the agent; None leaves it on its own.
    profile: Optional[str] = None
    #: llm_params laid over it (--llm-params, or the session's own).
    params: Optional[Dict[str, Any]] = None
    #: The client built for them; None runs the agent's own.
    client: Any = None
    #: How the status line names it.
    info: Optional[str] = None
    #: The models of its sub-agents' tiers (--worker-llm, --advanced-llm, or the session's own).
    tiers: Dict[str, Any] = field(default_factory=dict)
    #: The tiers a panel started the session's agent with (model_tiers.StartTiers); None: it did not.
    start_tiers: Optional[Dict[str, Any]] = None

    @property
    def chosen(self) -> Dict[str, Any]:
        """What was chosen, as the session records it (SessionService.save_session) and a run takes its tiers
        from it (model_tiers.run_tiers)."""
        return {"profile": self.profile, "params": self.params or {}, "tiers": self.tiers,
                **({} if self.start_tiers is None else {"start_tiers": self.start_tiers})}


def refuse(reason: str, *more: str) -> NoReturn:
    """End a run that cannot go on: the reason on stderr, exit 1."""
    print(format_error(reason), *more, sep="\n", file=sys.stderr)
    sys.exit(1)


def exit_for(result: Dict[str, Any]) -> None:
    """Exit as the run ended: stopped by its user, or 1 for any error of its loop. Returns for a finished one."""
    if result.get("cancelled"):
        exit_stopped()
    if result.get("errors"):
        sys.exit(1)


def start_system(config: AgentSystemConfig) -> Tuple[Any, Any, Any]:
    """The InitializationService and what it built: the registry and the session service.

    A system that does not start ends the run: without its tools and sessions the agent would answer all the
    same, and something else."""
    from ..llm.factory import set_batch_config
    from ..services.initialization_service import InitializationService

    set_batch_config(config)   # get_batch_queue_manager() builds its manager from it when one is first needed
    try:
        service = InitializationService(config)
        registry, session_service = service.initialize_for_cli()
    except Exception as e:
        logger.info("The system did not start", exc_info=True)
        refuse(f"The system did not start: {e}")
    return service, registry, session_service


def check_models(config: Any, profile: Optional[str], tiers: Optional[Dict[str, Any]] = None) -> None:
    """Refuse a typed model the configuration does not have -- before the start of the system, which is slow."""
    from ..llm.factory import UnknownLLMProfile

    profiles = llm_profiles(config)
    if profile and profiles and profile not in profiles:
        refuse(str(UnknownLLMProfile(profile, profiles)))
    problem = llm_tiers_problem({tier: choice for tier, choice in (tiers or {}).items() if choice}, profiles)
    if problem:
        refuse(problem)


async def choose_llm(config: Any, agent: Agent, agent_name: str, session_manager: Any, session_user: str,
                     session_id: Optional[str], *, stored_agent: Optional[str], stored_profile: Optional[str],
                     profile: Optional[str] = None, params: Optional[Dict[str, Any]] = None,
                     tiers: Optional[Dict[str, Any]] = None) -> LLMChoice:
    """The model of this run: what was typed (*profile*, *params*, *tiers*), else what its session was started
    with, when that was for this agent (session_defaults).

    Before the attachments, whose check asks this model, and before the session is held: a refused profile leaves
    no trace. A tier typed as None takes the session's back.
    """
    own_profile = agent.agent_config.default_llm_profile
    profile = choose_llm_profile(profile, stored_profile, stored_agent, agent_name, own_profile)
    kept_tiers: Dict[str, Any] = {}
    if stored_agent and stored_agent == agent_name:
        if params is None:
            params = await load_session_llm_params(session_manager, session_user, session_id)
        kept_tiers = await load_session_llm_tiers(session_manager, session_user, session_id, config) or {}
    choice = LLMChoice(profile, params, tiers={
        tier: chosen for tier, chosen in {**kept_tiers, **(tiers or {})}.items() if chosen},
        start_tiers=await load_session_start_tiers(session_manager, session_user, session_id, agent_name, config))
    if (profile or params) and llm_profiles(config):
        from ..llm.factory import UnknownLLMProfile, override_for_profile

        switched_to = profile or own_profile   # params alone apply to the agent's own profile
        try:
            choice.client, choice.info = override_for_profile(config, agent.agent_config, switched_to, params)
        except UnknownLLMProfile as e:
            refuse(str(e))
        except Exception as e:
            logger.info("Failed to build the client for %s", switched_to, exc_info=True)
            refuse(f"Failed to apply LLM profile '{switched_to}': {e}")
        logger.info("LLM of this run: %s", choice.info)
    return choice


def accepted_files(paths: Optional[List[str]], command: str) -> Dict[str, List[str]]:
    """The attached files by kind (cli_utils.attachments); one that cannot be sent is refused, with a hint when
    --attach took the task for a file. *command*: what the hint tells to type."""
    files, problems = sort_attachments(paths or [])
    if problems:
        hint = greedy_attach_hint(paths or [], command=command)
        refuse(*problems, *([hint] if hint else []))
    return files


def with_files(task: Union[str, ChatMessage], files: Dict[str, List[str]], agent: Agent,
               client: Any) -> Union[str, ChatMessage]:
    """*task* with the attached files in it, checked against the model that will read them: *client*, else the
    agent's own."""
    if not any(files.values()):
        return task
    from ..utils.multimodal_processor import AttachmentRejected, message_with_attachments

    try:
        return message_with_attachments(task, files, client, agent)
    except AttachmentRejected as e:
        refuse(str(e))


def hold_session(presence: Any, session_id: str, session_user: str, agent_name: str, *,
                 woken: bool = False, force: bool = False) -> Optional[List[str]]:
    """Hold the session before it is loaded (core/session_presence/): a run that reads the record first can be
    overtaken by the process that holds it, and would write its own copy over that run.

    Returns what a woken run was woken for, [] for a run somebody started, None when a woken run steps aside.
    Refused: a session another process runs, unless *force*.
    """
    try:
        presence.hold(session_id, session_user, agent_name)
    except SessionBusy as busy:
        if woken:
            logger.info("%s; that process hands the waiting input over itself", busy)
            return None
        if not force:
            refuse(f"{busy}.", "Wait for it to finish, or pass --force if its lock is a leftover.")
        print(f"Warning: {busy}; running it anyway (--force).", file=sys.stderr)
        return []
    if not woken:
        return []
    if not presence.pending(session_id, session_user):
        logger.info("Woken run of %s: a run in between took the input already", session_id)
        presence.release(session_id, session_user)
        return None
    # Taken with the hold, not on the first LLM step: until then every ring of the held session starts a wake run, and
    # a run that reaches no LLM call would leave the mark and wake itself.
    reasons = presence.take_for_wake(session_id, session_user)
    # Its turn is its person's though nobody is at this process: told as a run, with what it starts.
    from ..core.turn_runs import report_turns

    report_turns(every=True)
    return list(reasons or [])


async def open_session(session_service: Any, agent: Agent, session_id: str, session_user: str, llm: LLMChoice, *,
                       named: bool) -> bool:
    """Open the session for this run as the API does (SessionService.open_for_run); True when it existed.
    *named*: somebody typed the id, and is told whether it was found. Refused: a session of another user, or one
    that cannot be loaded -- the run would go on without its history and save over it."""
    try:
        exists = await session_service.open_for_run(
            agent, session_user, session_id,
            profile_for_record(llm.profile, agent.agent_config.default_llm_profile), llm_choice=llm.chosen)
    except SessionPermissionError as e:
        logger.info("Permission denied for session %s: %s", session_id, e)
        refuse(str(e), "This session belongs to a different user. Use a different session ID.")
    except Exception as e:
        logger.info("Failed to load session %s", session_id, exc_info=True)
        refuse(f"Error loading session: {e}")
    if exists:
        count = len(agent._session_tracker.get_session_messages(session_id) or [])
        print(f"Continuing session '{session_id}' ({count} messages)", file=sys.stderr)
    elif named:
        print(f"Creating new session '{session_id}'", file=sys.stderr)
    return exists


async def save_session_after_run(session_service: Any, agent: Agent, session_id: str, session_user: str,
                                 llm: LLMChoice, result: Dict[str, Any], *, agent_name: str, named: bool,
                                 title: Optional[str]) -> None:
    """Save the session once the run is over, also one that ended in errors. The record names the agent and the
    profile that ran, so a bare --session continues on them. A save that fails is said on stderr and is one of the
    *result*'s errors from then on (exit_for).

    Not after a run its user stopped, which saved itself as it unwound, nor after one that was refused before it ran
    (the agent's role gate, another user's session, another run's lock): a save would only write this agent into the
    record. Comes after the answer is printed, which a Ctrl-C in here must not cost."""
    if result.get("cancelled") or result.get("refused"):
        return
    failure: Union[str, Exception, None] = None
    try:
        saved = await session_service.save_session(
            agent=agent, user_id=session_user, session_id=session_id, agent_name=agent_name,
            llm_profile=profile_for_record(llm.profile, agent.agent_config.default_llm_profile),
            title=title, llm_choice=llm.chosen)
        if not saved and not _nothing_to_save(session_service, agent, session_id):
            failure = "the log says why"
    except Exception as e:
        logger.info("Failed to save session %s", session_id, exc_info=True)
        saved, failure = False, e
    if failure:
        message = f"Failed to save session: {failure}"
        print(format_error(message), file=sys.stderr)
        result["errors"] = [*(result.get("errors") or []), message]
    elif saved and not named:
        print(f"\nSession saved: {session_id}", file=sys.stderr)   # the only place that names a new session's id


def _nothing_to_save(session_service: Any, agent: Agent, session_id: str) -> bool:
    """Whether a save that wrote nothing had nothing to write: no message, a session deleted while its run went on, or
    one that is never written."""
    return (is_ephemeral_session(session_id) or session_service.session_manager.is_deleted(session_id)
            or not agent._session_tracker.get_session_messages(session_id))


async def shut_down_runtime(shutdown_batch_system: Callable[[], Awaitable[Any]],
                            shutdown_tools: Callable[[], Awaitable[Any]]) -> None:
    """End what the start brought up, however far it came: the batch system, then the tool integration -- with it
    every plugin (a terminal's processes, an SSH channel, a stdio child), whatever became of the first, a Ctrl-C
    included."""
    try:
        await shutdown_batch_system()
    except Exception as e:
        logger.warning("Failed to shut down the batch system: %s", e)
    finally:
        try:
            await shutdown_tools()
        except Exception as e:
            logger.warning("Failed to shut down the tool integration: %s", e)
