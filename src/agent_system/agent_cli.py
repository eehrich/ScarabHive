"""agent-cli: read the command line, load the config, hand over to the command.

The entry point only. How the line is read is cli_utils/cli_parser.py (three
stages, docs/_arch_cli_architecture.md section 2); each command lives in
cli_utils/commands/ -- ``run``/``chat`` in run.py, ``plugins``, ``mcp``,
``hooks`` and ``reload`` in their own modules -- and ``users`` is the Typer app
in cli_utils/users.py. What stays here is what every command shares: the
project directory, the console streams, the colour mode, the checks that need
no config, and the config itself.
"""
from __future__ import annotations

import os
import sys
from typing import List, Optional

from .config.settings import load_settings
from .paths import enter_project, use_config, user_path
from .config.models import AgentSystemConfig
from .cli_utils.common import set_color_mode
from .cli_utils.agent_runner import run_as_local_operator
from .cli_utils.cli_parser import (
    main_parser,
    main_parser_args,
    parse_llm_params_args,
    preliminary_parser,
    take_agent_word,
)
from .cli_utils.session_defaults import config_defines_agent
from .cli_utils.commands.hooks import run_hooks_command
from .cli_utils.commands.mcp import run_mcp_command
from .cli_utils.commands.plugins import run_plugins_command
from .cli_utils.commands.reload import run_reload_command
from .cli_utils.commands.run import run_agent_command, typed_tiers
from .cli_utils.commands.runs import run_runs_command


def _exit_on_unknown_profile(config: AgentSystemConfig, profile: str) -> None:
    """Exit 1 with the available profiles when `profile` is not configured --
    before the bootstrap, which is slow; the message is the factory's own."""
    from .llm.factory import UnknownLLMProfile

    profiles = config.llm_system.profiles if config.llm_system else {}
    if profile not in profiles:
        print(f"ERROR: {UnknownLLMProfile(profile, profiles)}", file=sys.stderr)
        sys.exit(1)


def _run_users_cli(users_args: List[str], config_path: Optional[str]) -> None:
    """Hand `agent-cli users ...` to the typer app, tokens as typed."""
    from .cli_utils import users as users_cli
    users_cli.CONFIG_PATH = config_path
    # `list` is the default, also when only its options are given
    # (`users --limit 5`); -h/--help stay with the group.
    if not users_args or (users_args[0].startswith("-") and users_args[0] not in ("-h", "--help")):
        users_args = ["list", *users_args]
    users_cli.app(users_args, prog_name="agent-cli users")


def _tolerate_unencodable_text() -> None:
    """Console streams that replace what they cannot encode instead of crashing."""
    # Windows consoles/pipes often run with cp1252 — Unicode in output
    # (box characters of the plugin table, emojis in descriptions) then crashed
    # with UnicodeEncodeError.
    # - Terminal (tty): keep the encoding, replace characters that cannot be
    #   displayed (the display degrades visibly instead of crashing).
    # - Pipe/file (non-tty): force UTF-8 — machine consumers (e.g.
    #   `agent-cli mcp status | jq`) get byte-exact data instead of silent
    #   '?' corruption. Same convention as utils/logging.py.
    # - stdin: only errors="replace" (no encoding change) — prevents
    #   UnicodeDecodeError on paste/pipe input in chat modes.
    for _stream in (sys.stdout, sys.stderr):
        if _stream is not None and hasattr(_stream, "reconfigure"):
            try:
                if _stream.isatty():
                    _stream.reconfigure(errors="replace")
                else:
                    _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass  # exotic streams (tests, pipes) -- behaviour as before
    if sys.stdin is not None and hasattr(sys.stdin, "reconfigure"):
        try:
            sys.stdin.reconfigure(errors="replace")
        except Exception:
            pass


def _apply_colour_flags(no_color: bool, color: str) -> None:
    """--color/--no-color, decided early so helpers behave predictably."""
    if no_color:
        set_color_mode("never")
    else:
        set_color_mode(color)

    # Initialize colorama on interactive TTYs so ANSI renders on Windows
    try:
        mode = "never" if no_color else color
        if mode != "never" and sys.stdout.isatty():
            import colorama
            colorama.init()
    except Exception:
        pass


def main() -> None:
    """The agent-cli entry point, run as the local operator
    (cli_utils.agent_runner.run_as_local_operator)."""
    # A person is at an agent-cli: its turns are told as runs (core/turn_runs.py), beside the server's.
    from .core.turn_runs import report_turns
    report_turns()
    run_as_local_operator(_main)


def _main() -> None:
    # Run from the repository, whatever directory this was started in: config,
    # prompts, databases and logs are declared as repository-relative strings
    # all over the plugin configs. What the person meant by "." is kept by
    # paths.launch_dir() for the arguments THEY typed.
    enter_project()
    _tolerate_unencodable_text()

    prelim = preliminary_parser()
    orig_args = sys.argv[1:]

    # users: typer owns its arguments, help and exit codes. The argparse copy
    # of them had drifted -- `update --admin` and `create --force` reached
    # typer as options it does not have (a traceback), the EMAIL of
    # `update USER EMAIL` was dropped without a word, and every failure
    # exited 0.
    #
    # Split off BEFORE the preliminary parser sees the line: it reads option
    # VALUES as well -- `-p -vS3cret` arrived as `-p -S3cret`, `-p --no` died
    # as an ambiguous option, `-p --conf x` became the config path. Only what
    # precedes `users` is global; after it, typer refuses global options out
    # loud.
    # sandbox the same way: an administrator's command with a parser of its own.
    at = next((i for i, word in enumerate(orig_args) if word in ("users", "sandbox")), None)
    if at is not None:
        ns_before, stray = prelim.parse_known_args(orig_args[:at])
        if not stray:  # nothing but global options before it: it is the subcommand
            # --color/--no-color before `users` count there as everywhere else.
            _apply_colour_flags(getattr(ns_before, "no_color", False),
                                getattr(ns_before, "color", "auto"))
            # Resolved here as well: this branch RETURNS, so the --config the
            # run path resolves further down never reaches it, and the same
            # flag would have named two different files.
            config_path = str(user_path(ns_before.config)) if ns_before.config else None
            if config_path:
                use_config(config_path)
            if orig_args[at] == "sandbox":
                from .cli_utils.commands.sandbox import run_sandbox_command
                sys.exit(run_sandbox_command(orig_args[at + 1:], config_path))
            return _run_users_cli(orig_args[at + 1:], config_path)

    ns, rest = prelim.parse_known_args(orig_args)
    _apply_colour_flags(getattr(ns, "no_color", False), getattr(ns, "color", "auto"))

    parser, mcp_parser = main_parser()
    args, extra = parser.parse_known_args(main_parser_args(ns, rest))
    # Before Python 3.14 an option between AGENT and TASK (`chat helper --session-user u1 "the task"`) ends the
    # positionals at it: the task comes back unparsed. One plain word left over is that task.
    if (len(extra) == 1 and not extra[0].startswith("-")
            and hasattr(args, "task_after_agent") and args.task_after_agent is None):
        args.task_after_agent = extra.pop()
    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")

    # If no subcommand was provided, show help and exit instead of proceeding
    if not getattr(args, "subcommand", None):
        parser.print_help()
        return

    # Checked HERE, where arguments are checked -- not where the override is
    # applied. That sits behind the bootstrap, and answering a typo with an
    # error message fifteen seconds later is the wrong place to learn it.
    if getattr(args, "max_steps", None) is not None and args.max_steps < 1:
        parser.error("--max-steps must be at least 1")
    # Same place for --llm-params: parsing them needs no config. Behind the
    # bootstrap a typo was answered late -- and with exit code 0.
    try:
        llm_params_override = parse_llm_params_args(getattr(args, "llm_params", None))
    except ValueError as e:
        parser.error(str(e))

    def vprint(msg: str) -> None:
        if args.verbose:
            print(msg, flush=True)

    vprint("[cli] verbose mode on")
    # A --config is typed where the person stands, not where the process runs.
    cfg_arg = str(user_path(args.config)) if args.config else None
    if cfg_arg:
        use_config(cfg_arg)
    vprint(f"[cli] loading config: {cfg_arg or os.environ.get('AGENT_CONFIG_PATH') or 'config/config.yaml'}")
    try:
        config = load_settings(cfg_arg)
    except FileNotFoundError as e:  # a mistyped --config or AGENT_CONFIG_PATH
        parser.error(str(e))
    # `chat coder` names the agent: which word is one, only the config knows.
    if args.subcommand in ("run", "chat"):
        problem = take_agent_word(args, lambda name: config_defines_agent(config, name))
        if problem:
            parser.error(problem)
    # A mistyped --llm needs only the config to be recognised -- behind the
    # bootstrap it cost the whole plugin start before the error. Not for the
    # commands that only read or move the session store: they need no profile
    # and must not be hidden by a broken one.
    store_only = (
        getattr(args, "list_sessions", None) is not None
        or getattr(args, "list_archived", None) is not None
        or getattr(args, "archive_sessions", None) is not None
        or bool(getattr(args, "restore_session", None))
    )
    if (getattr(args, "llm_profile_override", None)
            and not store_only
            and config.llm_system and config.llm_system.profiles):
        _exit_on_unknown_profile(config, args.llm_profile_override)
    if not store_only:
        from .llm.model_tiers import llm_profiles, llm_tiers_problem

        problem = llm_tiers_problem({tier: choice for tier, choice in typed_tiers(args).items() if choice},
                                    llm_profiles(config))
        if problem:
            print(f"ERROR: {problem}", file=sys.stderr)
            sys.exit(1)

    # The commands that inspect or post first: no agent, no heavy bootstrap.
    if args.subcommand == "reload":
        run_reload_command(args, config)
    elif args.subcommand == "plugins":
        run_plugins_command(args, config)
    elif args.subcommand == "runs":
        run_runs_command(args, config)
    elif args.subcommand == "hooks":
        run_hooks_command(args, config)
    elif args.subcommand == "mcp":
        if args.action:
            run_mcp_command(args, config)
        else:
            mcp_parser.print_help()
    else:
        run_agent_command(args, config, llm_params_override, vprint)


if __name__ == "__main__":
    main()
