"""`agent-cli run` and `agent-cli chat`: from the loaded config to the answer.

``run_agent_command`` takes its steps in the order docs/_arch_cli_architecture.md (section 4) describes. The steps
agent-run takes the same way are in cli_utils/run_steps.py; the one-shot run itself -- its stop, its stream on the
terminal, the printed result -- is one_shot.py; ``chat`` shares every step up to the run and then hands over to the
REPL (cli_utils/chat/), on the same event loop.
"""
from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Union

from ...config.models import AgentSystemConfig
from ...config.settings import default_agent_name
from ...core.session_presence import presence_for, sessions_dir
from ...llm.batch.initialization import init_batch_system, shutdown_batch_system
from ...llm.model_tiers import ADVANCED, WORKER, parse_tier_choice, run_tiers
from ...llm.models import ChatMessage
from ...servers.agent.entry import NotAnAgent, entry_agent
from ...tools.integration import initialize_tools, shutdown_tools
from ...utils.id import short_id
from ...utils.logging import ColorizedFormatter, setup_role_logging
from ..agent_runner import wake_message
from ..cli_parser import store_only
from ..common import supports_color
from ..event_loop import get_cli_loop, run_async
from ..run_steps import (
    LLMChoice,
    accepted_files,
    check_models,
    choose_llm,
    exit_for,
    hold_session,
    open_session,
    refuse,
    save_session_after_run,
    shut_down_runtime,
    start_system,
    with_files,
)
from ..session_archive_cli import build_archive, print_archived, run_restore, run_sweep
from ..session_defaults import choose_agent_name, profile_for_record, session_defaults
from ..session_listing import in_chat_selector, newest_of, parse_limit, parse_listing, print_sessions
from .one_shot import RunControl, print_result, run_one_shot

if TYPE_CHECKING:
    from ...servers.agent.server import Agent

logger = logging.getLogger(__name__)

#: agent_cli's progress printer for -v.
VPrint = Callable[[str], None]


def typed_tiers(args: Any) -> Dict[str, Any]:
    """The tiers typed for this run (model_tiers.parse_tier_choice); None for one typed as ``default``."""
    typed = {WORKER: getattr(args, "worker_llm", None), ADVANCED: getattr(args, "advanced_llm", None)}
    return {tier: parse_tier_choice(text) for tier, text in typed.items() if text}


def colour_console_logs() -> None:
    """Log lines follow --color as the rest of agent-cli's output does, on stderr's terms: that is where they go."""
    for handler in logging.getLogger().handlers:
        if isinstance(handler.formatter, ColorizedFormatter):
            handler.formatter.use_colors = supports_color(sys.stderr)


def setup_cli_logging(config: AgentSystemConfig, verbose: bool) -> None:
    """Logging from the config, into the CLI's own file (logs/agent-cli.log: it and the API do not write into one).
    On the console it goes to stderr, stdout carries the result; warnings only, unless *verbose*."""
    # Told at once: what the config loader had to say comes out while logging is being set up.
    log_file = setup_role_logging(config.logging, "cli", console=sys.stderr,
                                  console_level=None if verbose else logging.WARNING)
    colour_console_logs()
    if log_file:
        logger.info("Logging initialized, file=%s", log_file)


def resolve_session_ref(session_manager: Any, session_user: str, typed: Optional[str]) -> Optional[str]:
    """The id of the session --session names by its id, the start of it, or its title
    (SessionManager.resolve_session_ref); an unknown name as it is, for a new session.

    Before anything reads the session: its agent and LLM profile are looked up by the id, and its lock is taken under
    it.
    """
    if typed:
        others: list = []
        named = run_async(session_manager.resolve_session_ref(session_user, typed, others=others))
        if named and named != typed:
            print(f"Session '{typed}': {named}{newest_of(others, '--list-sessions all')}",
                  file=sys.stderr)
            return named
    return typed


def start_runtime(config: AgentSystemConfig, registry: Any, vprint: VPrint) -> None:
    """The tool integration, which every agent of this process shares, and the batch system; a failure of either is
    a warning."""
    vprint(f"[cli] servers registered: {', '.join(registry.list())}")
    try:
        run_async(initialize_tools(config))
    except Exception as e:
        logger.warning("Failed to initialize tool integration: %s", e)
    try:
        run_async(init_batch_system(config))
    except Exception as e:
        logger.warning("Failed to initialize batch queue manager: %s", e)


def build_entry_agent(entry_name: str, config: AgentSystemConfig, registry: Any, session_service: Any) -> Agent:
    """Get or create the agent -- the one factory the API and /agent use too. A name that is no agent is refused
    with the list of agents."""
    try:
        return entry_agent(entry_name, config, registry, session_service)
    except NotAnAgent as e:
        refuse(str(e))


def apply_max_steps(agent: Agent, max_steps_override: Optional[int], vprint: VPrint) -> None:
    """--max-steps, for this process: on a copy of the agent's config, which every reader of the budget asks. Not for
    the API, where one agent instance serves every request."""
    if max_steps_override is not None:
        agent.agent_config = agent.agent_config.model_copy(
            update={"max_steps": max_steps_override})
        vprint(f"[cli] max_steps override: {max_steps_override}")


def run_session_store_command(args: Any, config: AgentSystemConfig) -> bool:
    """--list-sessions and the archive commands (cli_parser.store_only), on the store alone: the start of the
    system takes far longer than they do, and what keeps it from starting must not hide the sessions. False when
    one of them failed; each says why."""
    from ...services.session_manager import SessionManager

    manager = SessionManager(storage_path=str(sessions_dir()))
    if args.list_sessions is not None:
        return _list_sessions(args, config, manager)

    archive = build_archive(manager, config)
    done = []
    if args.list_archived is not None:
        limit, complaint = parse_limit(args.list_archived)
        if complaint:
            print(f"Ignoring '{complaint}': --list-archived takes a count.")
        done.append(run_async(print_archived(archive, args.session_user, limit=limit)))
    if args.restore_session is not None:
        done.append(run_async(run_restore(archive, args.session_user, args.restore_session)))
    if args.archive_sessions is not None:
        done.append(run_async(run_sweep(
            archive, args.session_user, dry_run=args.archive_dry_run,
            retention_days=None if args.archive_sessions == "" else args.archive_sessions)))
    return all(done)


def _list_sessions(args: Any, config: AgentSystemConfig, manager: Any) -> bool:
    from ...runtime import Runtime

    limit, everything, complaint = parse_listing(args.list_sessions)
    if complaint:
        print(f"Ignoring '{complaint}': --list-sessions takes a count or 'all'.")
    session_id = resolve_session_ref(manager, args.session_user, args.session_id)
    stored_agent, _ = run_async(session_defaults(manager, args.session_user, session_id, config))
    entry_name = choose_agent_name(args.agent_override, stored_agent, default_agent_name(config))
    listed = run_async(print_sessions(
        manager, args.session_user,
        limit=limit,
        current_session_id=session_id,
        more_hint="--list-sessions <count>, --list-sessions 0 for no limit",
        footer="Continue one with: --session <id or title>",
        # declared only, not started: which agents are meant for chat is in their declarations
        shown=None if everything else in_chat_selector(Runtime(config), keep=(entry_name,)),
        everything_hint="--list-sessions all",
    ))
    return listed is not None


def _cli_vars(agent: Agent, session_id: str, cli_vars_raw: Optional[list]) -> Dict[str, str]:
    """Merge CLI --vars overrides into session template_vars; returns what was applied."""
    cli_vars: dict[str, str] = {}
    # The agent's fixed_vars wired its configuration: a session's value would change nothing (as /vars says).
    fixed = getattr(getattr(agent, "agent_config", None), "fixed_vars", None) or {}
    if cli_vars_raw and hasattr(agent, '_session_tracker'):
        for item in cli_vars_raw:
            if '=' not in item:
                print(f"Warning: ignoring invalid --vars entry (expected KEY=VALUE): {item}", file=sys.stderr)
                continue
            key, _, value = item.partition('=')
            key = key.strip()
            if key in fixed:
                print(f"Warning: ignoring --vars {key}: it is fixed by this agent's configuration "
                      f"({key}={fixed[key]}); a session cannot change it", file=sys.stderr)
                continue
            cli_vars[key] = value.strip()
        if cli_vars:
            agent._session_tracker.set_session_template_vars(session_id, cli_vars)
            logger.debug(f"[cli] Applied CLI template_vars overrides: {list(cli_vars.keys())}")
    return cli_vars


def run_in_session(args: Any, config: AgentSystemConfig, service: Any, session_service: Any, agent: Agent,
                   entry_name: str, llm: LLMChoice, task: Union[str, ChatMessage, None],
                   files: Dict[str, list]) -> None:
    """Hold and open the session, run the task (or the chat) in it, print the result, save the session and let it go;
    then exit as the run ended."""
    session_user, session_id = args.session_user, args.session_id or short_id()
    show_status = not args.no_status
    is_chat = args.subcommand == "chat"
    control = RunControl(short_id())
    presence = presence_for(config)
    reasons = hold_session(presence, session_id, session_user, entry_name,
                           woken=args.woken, force=args.force) if presence else []
    if reasons is None:
        return   # a woken run steps aside
    if reasons:
        task = wake_message(reasons)   # built before the hold took the marker: told what rang now
    # Chat takes the hold over and lets go of it itself: after /new or /resume it is on another session, and a turn
    # abandoned by a third Ctrl-C still has a hold of its own, which a release here would drop.
    ours = presence is not None
    try:
        existed = run_async(open_session(
            session_service, agent, session_id, session_user, llm, named=bool(args.session_id)))
        cli_vars = _cli_vars(agent, session_id, args.template_vars)
        if is_chat:
            from ..chat import run_chat_loop

            ours = False
            run_chat_loop(
                # The shared one: the external MCP servers were connected on it, and answer only while it runs.
                loop=get_cli_loop(),
                agent=agent,
                entry_name=entry_name,
                session_service=session_service,
                session_manager=service.session_manager,
                session_user=session_user,
                session_id=session_id,
                was_new_session=not existed,
                llm_profile=profile_for_record(llm.profile, agent.agent_config.default_llm_profile),
                llm_override=llm.client,
                llm_profile_info=llm.info,
                show_status=show_status,
                initial_task=task,
                template_vars=cli_vars,
                llm_params=llm.params,
                llm_tiers=llm.tiers,
                session_title=args.session_title,
                attachments=[path for group in files.values() for path in group],
                runtime=service.runtime,
            )
            return   # it saved its sessions per turn and printed its own output
        logger.info("Running task: %s", args.task)
        result = run_one_shot(
            agent, task, control, session_id,
            raw=args.raw, verbose=args.verbose, show_tools=args.show_tools, show_status=show_status,
            llm_override=llm.client, llm_profile_info=llm.info, llm_tiers=run_tiers(llm.chosen))
        try:
            print_result(result, raw=args.raw, show_tools=args.show_tools, verbose=args.verbose,
                         streamed_errors=control.streamed_errors)
        finally:   # also when stdout's reader left
            run_async(save_session_after_run(
                session_service, agent, session_id, session_user, llm, result, agent_name=entry_name,
                named=bool(args.session_id), title=args.session_title))
    except KeyboardInterrupt:
        control.stopped = True   # around the run: its user stopped it all the same
        raise
    finally:
        if ours:
            presence.release(session_id, session_user, stopped=control.stopped)
        from ...core.request_context import release_request_user_tree
        release_request_user_tree(control.request_id)

    exit_for(result)


def run_agent_command(args: Any, config: AgentSystemConfig,
                      llm_params_override: Optional[Dict[str, Any]], vprint: VPrint) -> None:
    """`run` and `chat`: *args* from cli_parser's main parser, *llm_params_override* its --llm-params as they were
    checked, *vprint* agent_cli's -v printer."""
    setup_cli_logging(config, args.verbose)
    if store_only(args):
        if not run_session_store_command(args, config):
            sys.exit(1)
        return

    tiers = typed_tiers(args)
    check_models(config, args.llm_profile_override, tiers)
    vprint("[cli] starting the system...")
    service, registry, session_service = start_system(config)
    session_manager = service.session_manager
    args.session_id = resolve_session_ref(session_manager, args.session_user, args.session_id)
    stored_agent, stored_profile = run_async(session_defaults(
        session_manager, args.session_user, args.session_id, config))
    entry_name = choose_agent_name(args.agent_override, stored_agent, default_agent_name(config))
    vprint(f"[cli] agent: {entry_name}")

    # Every way out from here shuts the runtime down: a refused profile or attachment, a busy session, and a Ctrl-C
    # while the tool servers still connect.
    try:
        start_runtime(config, registry, vprint)
        agent = build_entry_agent(entry_name, config, registry, session_service)
        apply_max_steps(agent, args.max_steps, vprint)
        llm = run_async(choose_llm(
            config, agent, entry_name, session_manager, args.session_user, args.session_id,
            stored_agent=stored_agent, stored_profile=stored_profile,
            profile=args.llm_profile_override, params=llm_params_override, tiers=tiers))
        files = accepted_files(args.attachments, f"agent-cli {args.subcommand}")
        # A woken run says so in the ROLE, not only in the words (agent_runner.wake_message).
        task = wake_message() if args.woken else args.task
        if args.subcommand == "run":   # the chat sends the files with its first message, as /attach does
            task = with_files(task, files, agent, llm.client)
        run_in_session(args, config, service, session_service, agent, entry_name, llm, task, files)
    finally:
        run_async(shut_down_runtime(shutdown_batch_system, shutdown_tools))
