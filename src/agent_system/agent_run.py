#!/usr/bin/env python3
"""agent-run: one request, one answer on stdout.

The small entry point beside agent-cli, for scripts. It continues the same sessions; the steps both take the same
way are in cli_utils/run_steps.py.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys
from typing import TYPE_CHECKING, Any

from .cli_utils.agent_runner import create_and_register_agent, exit_if_reader_left, run_as_local_operator
from .cli_utils.attachments import greedy_attach_hint
from .cli_utils.cli_parser import add_attachment_args, add_colour_args, add_session_args
from .cli_utils.common import apply_colour_flags, format_error, format_status_event, print_agent_response, status_lines
from .cli_utils.run_steps import (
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
from .cli_utils.session_defaults import choose_agent_name, session_defaults
from .cli_utils.session_listing import parse_listing, print_sessions
from .config.settings import default_agent_name, load_settings
from .llm.batch.initialization import init_batch_system, shutdown_batch_system
from .llm.model_tiers import run_tiers
from .servers.agent.entry import NotAnAgent
from .tools.integration import shutdown_tools
from .utils.id import short_id
from .utils.json_utils import dumps_lenient

if TYPE_CHECKING:
    from .llm.models import ChatMessage
    from .servers.agent.server import Agent

logger = logging.getLogger(__name__)


def setup_basic_logging(verbose: bool = False) -> None:
    """Log lines on stderr, stdout carries the result: warnings, or everything with *verbose*."""
    from .utils.logging import LibraryDebugFilter

    handler = logging.StreamHandler(sys.stderr)
    handler.addFilter(LibraryDebugFilter())
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format='%(levelname)s: %(message)s' if not verbose else '%(levelname)s: %(name)s: %(message)s',
        handlers=[handler]
    )


async def initialize_system(config: Any) -> tuple[Any, Any]:
    """The registry with every configured server, and the session service. A system that does not start ends the
    process (run_steps.start_system)."""
    _, registry, session_service = start_system(config)
    await init_batch_system(config)
    return registry, session_service


async def create_agent(config: Any, registry: Any, agent_name: str, session_service: Any = None) -> Agent:
    """The agent of the run. Looked up in this module at call time, as run_agent_request and load_settings are:
    the agent_eval plugin wraps the three."""
    return await create_and_register_agent(config, registry, agent_name, session_service=session_service)


async def run_agent_request(agent: Agent, request: str | ChatMessage, session_id: str, llm_override: Any = None,
                            llm_profile_info: str | None = None, request_id: str | None = None,
                            tool_bindings: dict | None = None, llm_tiers: dict | None = None) -> dict:
    """Run *request* and return its result (result_utils.collect_final_result).

    *request_id*: None makes a new one. *tool_bindings*, *llm_tiers*: as Agent.run_events takes them.
    """
    from .core.request_context import release_request_user_tree
    from .servers.agent.result_utils import collect_final_result

    request_id = request_id or short_id()
    try:
        return await collect_final_result(
            agent, request, request_id=request_id, session_id=session_id, llm_override=llm_override,
            llm_profile_info_override=llm_profile_info, tool_bindings=tool_bindings, llm_tiers=llm_tiers or {})
    finally:
        release_request_user_tree(request_id)


def _request_id(value: str) -> str:
    """A caller's request id: no '_' -- the run's sub-requests are named "<id>_<n>", and a root id that
    held one would be taken for a sub-request of another."""
    if not re.fullmatch(r"[A-Za-z0-9-]{1,64}", value):
        raise argparse.ArgumentTypeError("letters, digits and '-' only, at most 64")
    return value


async def _list_sessions(typed: str, session_user: str, current_session_id: str | None) -> None:
    """--list-sessions: every session of the user, without a config -- one that does not load must not hide them."""
    from .core.session_presence import sessions_dir
    from .services.session_manager import SessionManager

    limit, _, complaint = parse_listing(typed)   # `all` is what this lists anyway
    if complaint:
        print(f"Ignoring '{complaint}': --list-sessions takes a count or 'all'.")
    listed = await print_sessions(
        SessionManager(storage_path=str(sessions_dir())), session_user,
        limit=limit,
        current_session_id=current_session_id,
        more_hint="--list-sessions <count>, --list-sessions 0 for no limit",
        # <id>: agent-run takes --session as it is, titles are agent-cli's
        footer="Continue one with: --session <id>",
    )
    if listed is None:
        sys.exit(1)


def _print_result(result: dict) -> None:
    """The answer, or the whole result of a run that has none; of a stopped run nothing. The errors go to stderr."""
    if not result.get("cancelled"):
        if summary := result.get("summary"):
            print_agent_response(summary)
        else:
            print(dumps_lenient(result, indent=2))
    for error in result.get("errors") or []:
        print(format_error(str(error)), file=sys.stderr)


async def main_async(request: str, agent_name: str | None = None, llm_profile: str | None = None, show_status: bool = True,
                     session_id: str | None = None, session_user: str = "cli_user",
                     list_sessions: str | None = None, session_title: str | None = None,
                     attachments: list[str] | None = None, force: bool = False,
                     request_id: str | None = None) -> dict | None:
    """Run *request* in its session, print the answer and return the run's result; None after a listing.

    The caller exits as the run ended (run_steps.exit_for), once the event loop is left: raised in here while a second
    Ctrl-C ends the loop, the exit would be reported as an exception nobody retrieved.

    *session_id*: a new one when None. *list_sessions*: list the sessions instead, as many as it says (0 = all, ""
    for the default). *force*: run the session even though another process holds it.
    """
    from .core.session_presence import presence_for, process_ends_with_its_run

    # this process ends with the run: a job the run starts in the background is told to poll, not to wait for a wake
    process_ends_with_its_run()
    run_session = session_id or short_id()
    presence = None
    stopped = False   # Ctrl-C: its user stopped the run (core/session_presence/)
    try:
        if list_sessions is not None:
            await _list_sessions(list_sessions, session_user, session_id)
            return None

        try:
            config = load_settings()
        except FileNotFoundError as e:   # a mistyped AGENT_CONFIG_PATH
            refuse(str(e))
        check_models(config, llm_profile)
        registry, session_service = await initialize_system(config)
        session_manager = session_service.session_manager
        # What the session was started with, as agent-cli reads it: both write that record.
        stored_agent, stored_profile = await session_defaults(session_manager, session_user, session_id, config)
        agent_name = choose_agent_name(agent_name, stored_agent, default_agent_name(config))
        logger.info("Using agent: %s", agent_name)
        try:
            agent = await create_agent(config, registry, agent_name, session_service=session_service)
        except NotAnAgent as e:
            refuse(str(e))
        llm = await choose_llm(config, agent, agent_name, session_manager, session_user, session_id,
                               stored_agent=stored_agent, stored_profile=stored_profile, profile=llm_profile)
        task = with_files(request, accepted_files(attachments, "agent-run"), agent, llm.client)

        presence = presence_for(config)
        if presence:   # held through the save after the run
            hold_session(presence, run_session, session_user, agent_name, force=force)
        await open_session(session_service, agent, run_session, session_user, llm, named=bool(session_id))

        async with status_lines(show_status, lambda event: print(
                format_status_event(event, sys.stderr), file=sys.stderr)):
            result = await run_agent_request(agent, task, run_session, llm.client, llm.info,
                                             request_id=request_id, llm_tiers=run_tiers(llm.chosen))
        # The Ctrl-C cancelled this task, not the run: the run cannot tell, this hold can.
        stopped = bool(result.get("cancelled"))
        try:
            _print_result(result)
        finally:   # also when stdout's reader left
            await save_session_after_run(
                session_service, agent, run_session, session_user, llm, result, agent_name=agent_name,
                named=bool(session_id), title=session_title)
        return result
    except (asyncio.CancelledError, KeyboardInterrupt):
        stopped = True   # before or around the run: its user stopped it all the same
        raise
    except Exception as e:
        exit_if_reader_left(e)
        logger.error("Agent execution failed", exc_info=True)
        sys.exit(1)
    finally:
        process_ends_with_its_run(False)
        if presence:
            presence.release(run_session, session_user, stopped=stopped)
        # The tool integration too is this process's, not the agent's, which only set it up because it asked first.
        await shut_down_runtime(shutdown_batch_system, shutdown_tools)


def main() -> None:
    """The agent-run entry point, run as the local operator (cli_utils.agent_runner.run_as_local_operator)."""
    run_as_local_operator(_main)


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Simple Agent Runner - Execute requests with the default agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    agent-run "What's the weather like today?"
    agent-run "Search for information about Python MCP protocol"
    agent-run "Help me analyze this data: [1, 2, 3, 4, 5]"
    agent-run --agent sysadmin_agent "List all SSH servers"
    agent-run --llm fast "Quick question about Python"
    agent-run --agent financial_analyst_agent --llm smart "Analyze AAPL stock"
    agent-run --no-status "What time is it?"
    agent-run --no-color "Tell me a joke"
        """
    )
    parser.add_argument("request", nargs="?", help="The request/question to send to the agent")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging (DEBUG level)")
    add_colour_args(parser)
    parser.add_argument("--no-status", action="store_true", help="Disable status messages during execution")
    add_session_args(parser, names_a_session_by="its ID", listing_help="'all' is taken, this lists everything anyway.")
    add_attachment_args(parser)
    parser.add_argument("--request-id", dest="request_id", type=_request_id, default=None,
                        help="Request id for this run (letters, digits, '-'; default: a new one) -- "
                             "lets a caller find the run's LLM calls again")
    args = parser.parse_args()

    # As agent-cli's: an agent somebody named may take an empty request for what it is.
    if args.list_sessions is None and (args.request is None or not (args.request.strip() or args.agent_override)):
        # A request that --attach took for a file is there for whoever typed it: say what happened.
        hint = greedy_attach_hint(args.attachments, command="agent-run")
        parser.error(hint or "Either 'request' or --list-sessions must be provided")

    apply_colour_flags(args.no_color, args.color)
    setup_basic_logging(verbose=args.verbose)
    result = asyncio.run(main_async(
        request=args.request,
        agent_name=args.agent_override,
        llm_profile=args.llm_profile_override,
        show_status=not args.no_status,
        session_id=args.session_id,
        session_user=args.session_user,
        list_sessions=args.list_sessions,
        session_title=args.session_title,
        attachments=args.attachments,
        force=args.force,
        request_id=args.request_id,
    ))
    if result:
        exit_for(result)


if __name__ == "__main__":
    main()
