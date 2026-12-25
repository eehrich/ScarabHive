"""agent-cli: read the command line, load the config, hand over to the command.

The entry point only. How the line is read is cli_utils/cli_parser.py (three stages,
docs/_arch_cli_architecture.md section 2); each command is a module of cli_utils/commands/, loaded when it is
the one asked for: the agent's own modules take seconds, which `--help` and `users` need not wait for.
"""
from __future__ import annotations

import os
import sys
from typing import List, Optional

from .cli_utils.agent_runner import run_as_local_operator
from .cli_utils.cli_parser import (
    main_parser,
    main_parser_args,
    parse_llm_params_args,
    preliminary_parser,
    run_args_problem,
    take_agent_word,
)
from .cli_utils.common import apply_colour_flags
from .config.settings import load_settings
from .paths import use_config, user_path


def _run_users_cli(users_args: List[str], config_path: Optional[str]) -> None:
    """Hand `agent-cli users ...` to the typer app, tokens as typed."""
    from .cli_utils import users as users_cli
    users_cli.CONFIG_PATH = config_path
    # `list` is the default, also with its options alone (`users --limit 5`); -h/--help stay with the group.
    if not users_args or (users_args[0].startswith("-") and users_args[0] not in ("-h", "--help")):
        users_args = ["list", *users_args]
    users_cli.app(users_args, prog_name="agent-cli users")


def main() -> None:
    """The agent-cli entry point, run as the local operator
    (cli_utils.agent_runner.run_as_local_operator)."""
    # A person is at an agent-cli: its turns are told as runs (core/turn_runs.py), beside the server's.
    from .core.turn_runs import report_turns
    report_turns()
    run_as_local_operator(_main)


def _main() -> None:
    prelim = preliminary_parser()
    orig_args = sys.argv[1:]

    # `users` (typer) and `sandbox` have parsers of their own and get their words as typed. Split off before the
    # preliminary parser sees them: it reads option values as well, and `-p -vS3cret` would arrive as `-p -S3cret`.
    # Only what stands before them is global.
    at = next((i for i, word in enumerate(orig_args) if word in ("users", "sandbox")), None)
    if at is not None:
        ns_before, stray = prelim.parse_known_args(orig_args[:at])
        if not stray:  # nothing but global options before it: it is the subcommand
            apply_colour_flags(ns_before.no_color, ns_before.color)
            # A --config is typed where the person stands, not where the process runs.
            config_path = str(user_path(ns_before.config)) if ns_before.config else None
            if config_path:
                use_config(config_path)
            if orig_args[at] == "sandbox":
                from .cli_utils.commands.sandbox import run_sandbox_command
                sys.exit(run_sandbox_command(orig_args[at + 1:], config_path))
            return _run_users_cli(orig_args[at + 1:], config_path)

    ns, rest = prelim.parse_known_args(orig_args)
    apply_colour_flags(ns.no_color, ns.color)

    parser, mcp_parser = main_parser()
    args, extra = parser.parse_known_args(main_parser_args(ns, rest))
    # Before Python 3.14 an option between AGENT and TASK (`chat helper --session-user u1 "the task"`) ends the
    # positionals at it: the task comes back unparsed. One plain word left over is that task.
    if (len(extra) == 1 and not extra[0].startswith("-")
            and hasattr(args, "task_after_agent") and args.task_after_agent is None):
        args.task_after_agent = extra.pop()
    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")

    if not getattr(args, "subcommand", None):
        parser.print_help()
        return

    runs_an_agent = args.subcommand in ("run", "chat")
    llm_params_override = None
    if runs_an_agent:
        if problem := run_args_problem(args):
            parser.error(problem)
        try:
            llm_params_override = parse_llm_params_args(args.llm_params)
        except ValueError as e:
            parser.error(str(e))

    def vprint(msg: str) -> None:
        if args.verbose:
            print(msg, file=sys.stderr)   # stdout carries the result

    # A --config is typed where the person stands, not where the process runs.
    cfg_arg = str(user_path(args.config)) if args.config else None
    if cfg_arg:
        use_config(cfg_arg)
    vprint(f"[cli] loading config: {cfg_arg or os.environ.get('AGENT_CONFIG_PATH') or 'config/config.yaml'}")
    try:
        config = load_settings(cfg_arg)
    except FileNotFoundError as e:  # a mistyped --config or AGENT_CONFIG_PATH
        parser.error(str(e))
    if runs_an_agent:
        from .cli_utils.commands.run import run_agent_command
        from .cli_utils.session_defaults import config_defines_agent

        # `chat coder` names the agent: which word is one, only the config knows.
        if problem := take_agent_word(args, lambda name: config_defines_agent(config, name)):
            parser.error(problem)
        run_agent_command(args, config, llm_params_override, vprint)
    elif args.subcommand == "reload":
        from .cli_utils.commands.reload import run_reload_command
        run_reload_command(args, config)
    elif args.subcommand == "plugins":
        from .cli_utils.commands.plugins import run_plugins_command
        run_plugins_command(args, config)
    elif args.subcommand == "runs":
        from .cli_utils.commands.runs import run_runs_command
        run_runs_command(args, config)
    elif args.subcommand == "hooks":
        from .cli_utils.commands.hooks import run_hooks_command
        run_hooks_command(args, config)
    elif args.subcommand == "mcp":
        if args.action:
            from .cli_utils.commands.mcp import run_mcp_command
            run_mcp_command(args, config)
        else:
            mcp_parser.print_help()


if __name__ == "__main__":
    main()
