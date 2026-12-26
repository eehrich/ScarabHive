"""agent-cli's command line: the preliminary parser, the main parser, --llm-params; and the options agent-run shares.

The line is read in three stages (docs/_arch_cli_architecture.md, section 2). A flag is defined on one parser only:
on a parent and its subparser, the subparser's default overwrites what the parent read.
"""
from __future__ import annotations

import argparse
from typing import Any, Callable, Dict, List, Literal, Optional, Union, get_args, get_origin

from .session_listing import DEFAULT_LIMIT

#: What --color takes.
COLOR_CHOICES = ("auto", "always", "never", "ansi", "html", "text")

#: What `run` asks without a task.
RUN_DEFAULT_TASK = "What can you do?"

#: The words the main parser knows as its first token; anything else gets an implicit `run` in front of it.
_SUBCOMMANDS = ("plugins", "mcp", "hooks", "run", "chat", "users", "sandbox", "reload", "runs", "-h", "--help")
_HELP = ("-h", "--help")


def _literal_strings(annotation: Any) -> frozenset:
    """String values a field's type accepts verbatim: its ``Literal`` members, also inside ``Optional[...]``."""
    found: set = set()
    todo = [annotation]
    while todo:
        ann = todo.pop()
        if get_origin(ann) is Literal:
            found.update(a for a in get_args(ann) if isinstance(a, str))
        else:
            todo.extend(get_args(ann))
    return frozenset(found)


def _coerce_cli_value(value: str, keep: frozenset = frozenset()) -> Any:
    """Auto-type a CLI KEY=VALUE value: int/float/bool/none, otherwise string.

    ``keep``: spellings the field takes as a string of its own. ``thinking_level=none`` as Python ``None`` would drop
    the field, and the provider's default would think.
    """
    v = value.strip()
    low = v.lower()
    if low in keep:
        return low
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


def parse_llm_params_args(raw_items: Optional[List[str]]) -> Optional[Dict[str, Any]]:
    """``--llm-params KEY=VALUE ...`` as a flat llm_params dict with typed values, None when nothing is given.

    Raises ValueError for an entry without ``=`` -- mostly the task, taken by the greedy ``nargs='+'`` -- and for a
    key that is no LLMModelConfig field: ``resolve_llm_params`` reads a dict of unknown keys alone as keyed by
    profile, and the override would vanish.
    """
    if not raw_items:
        return None
    from ..config.models import LLMModelConfig
    fields = LLMModelConfig.model_fields
    params: Dict[str, Any] = {}
    for item in raw_items:
        if "=" not in item:
            raise ValueError(
                f"invalid --llm-params entry (expected KEY=VALUE): {item!r}. "
                f"Is --llm-params placed BEFORE the task? Give the task first or "
                f"put --llm-params at the end."
            )
        key, _, value = item.partition("=")
        key = key.strip()
        if key:
            field = fields.get(key)
            keep = _literal_strings(field.annotation) if field else frozenset()
            params[key] = _coerce_cli_value(value, keep)
    if params:
        valid_keys = set(fields.keys())
        unknown = sorted(set(params) - valid_keys)
        if unknown:
            raise ValueError(
                f"unknown --llm-params key(s): {', '.join(unknown)}. "
                f"Valid keys: {', '.join(sorted(valid_keys))}"
            )
    return params or None


def preliminary_parser() -> argparse.ArgumentParser:
    """Stage one: the global options, wherever on the line they stand. What is left begins with the subcommand, or
    with a task (main_parser_args)."""
    prelim = argparse.ArgumentParser(add_help=False)
    # No default: load_settings(None) reads AGENT_CONFIG_PATH, then config/config.yaml.
    prelim.add_argument("--config", dest="config", default=None)
    prelim.add_argument("-v", "--verbose", dest="verbose", action="store_true")
    add_colour_args(prelim)
    prelim.add_argument("--show-tools", "--show-mcp", dest="show_tools", action="store_true")
    prelim.add_argument("--no-status", dest="no_status", action="store_true")
    prelim.add_argument("--raw", dest="raw", action="store_true")
    return prelim


def main_parser_args(ns: argparse.Namespace, rest: List[str]) -> List[str]:
    """The tokens for the main parser: the global options the preliminary parser found, then the subcommand -- an
    implicit `run` when the first remaining word is none -- and its arguments."""
    if rest:
        if not rest[0].startswith("-") and rest[0] not in _SUBCOMMANDS:
            rest.insert(0, "run")
        # `agent-cli -s ID "task"`: run's options first and no command anywhere. With one (`-s ID chat`) the main
        # parser refuses the line; help after run's options is run's help.
        elif rest[0] not in _HELP and not any(word in _SUBCOMMANDS and word not in _HELP for word in rest):
            rest.insert(0, "run")
    else:
        rest = []

    final_args = []
    if getattr(ns, "config", None):
        final_args.extend(["--config", ns.config])
    if getattr(ns, "verbose", False):
        final_args.append("--verbose")
    if getattr(ns, "no_color", False):
        final_args.append("--no-color")
    elif getattr(ns, "color", "auto") != "auto":
        final_args.extend(["--color", ns.color])
    if getattr(ns, "show_tools", False):
        final_args.append("--show-tools")
    if getattr(ns, "no_status", False):
        final_args.append("--no-status")
    if getattr(ns, "raw", False):
        final_args.append("--raw")
    return final_args + rest


def add_colour_args(p: argparse.ArgumentParser) -> None:
    # 'auto', not 'always': that writes escape sequences into files, and into consoles that print them literally.
    p.add_argument("--color", dest="color", choices=COLOR_CHOICES, default="auto",
                   help="Output format: auto=ANSI where it renders, always/ansi=force ANSI, html=HTML, never/text=plain text")
    p.add_argument("--no-color", dest="no_color", action="store_true", help="Disable color output (alias for --color never)")


def add_session_args(p: argparse.ArgumentParser, *, names_a_session_by: str, listing_help: str,
                     model_target: Any = None, session_target: Any = None) -> None:
    """The agent, model and session options `run`, `chat` and agent-run take alike."""
    m = model_target or p
    s = session_target or p
    m.add_argument("--agent", dest="agent_override", help="Override the default agent (use agent name from config)")
    m.add_argument("--llm", dest="llm_profile_override", help="Override the LLM profile (use profile name from llm.yaml)")
    s.add_argument("-s", "--session", dest="session_id", help=f"Continue an existing session: {names_a_session_by}")
    s.add_argument("--session-user", dest="session_user", default="cli_user", help="User ID for session storage (default: cli_user)")
    s.add_argument("--session-title", dest="session_title", help="Title for the new session (auto-generated from task if not provided)")
    s.add_argument("--force", dest="force", action="store_true",
                   help="Run the session even though another process holds it "
                        "(for a lock left behind by a process that hangs)")
    # No type=int: argparse takes the next word before it converts it, and `--list-sessions "a task"` would end on
    # int() instead of listing. parse_listing tells a count from a task.
    s.add_argument("--list-sessions", dest="list_sessions", nargs="?", const="", default=None, metavar="COUNT|all",
                   help=f"List this user's sessions, one line each (default {DEFAULT_LIMIT}, 0 = no limit). "
                        f"{listing_help} Sub-agent sessions are not listed.")


def _days(typed: str) -> Union[int, str]:
    """--archive-sessions: a number of days, "" for the configured one. A typo is refused, not taken for the
    default: this moves files."""
    try:
        return int(typed) if typed else ""
    except ValueError:
        raise argparse.ArgumentTypeError(f"takes a number of days, not {typed!r}") from None


def _add_agent_session_args(p: argparse.ArgumentParser) -> None:
    """Arguments shared verbatim between `run` and `chat`, grouped by topic for readable --help."""
    model_grp = p.add_argument_group("Agent & model")
    session_grp = p.add_argument_group("Session")
    archive_grp = p.add_argument_group("Session archive")

    add_session_args(p, names_a_session_by="its ID, the start of it, or its title",
                     listing_help="Only agents the chat offers; 'all' adds the runs pipelines started.",
                     model_target=model_grp, session_target=session_grp)
    model_grp.add_argument("--llm-params", dest="llm_params", nargs="+", metavar="KEY=VALUE",
                           help="Override LLM parameters for this run (e.g. --llm-params thinking_level=max max_tokens=16384). "
                                "Values are auto-typed (int/float/bool/none); applies to the --llm profile or the agent's default profile.")
    model_grp.add_argument("--worker-llm", dest="worker_llm", metavar="PROFILE[:LEVEL]",
                           help="LLM profile for sub-agents on the worker tier, with an optional thinking level "
                                "(default: each agent's own). Kept with the session; 'default' takes a kept one back.")
    model_grp.add_argument("--advanced-llm", dest="advanced_llm", metavar="PROFILE[:LEVEL]|off",
                           help="The same for runs on the advanced tier; 'off' runs none of this session's on an advanced model.")
    model_grp.add_argument("--max-steps", dest="max_steps", type=int, metavar="N",
                           help="Step budget for this run, overriding the agent's max_steps. "
                                "Only for this process -- nothing is written to the YAML.")
    model_grp.add_argument("--vars", "--template-vars", dest="template_vars", nargs="+", metavar="KEY=VALUE",
                           help="Template variables for prompt rendering (e.g. --vars lang=German user_name=Alice)")
    # Set by the wake command (core/session_presence.wake_command): nobody typed this run, so it steps aside quietly
    # where a person gets an error.
    p.add_argument("--woken", dest="woken", action="store_true", help=argparse.SUPPRESS)
    archive_grp.add_argument("--list-archived", dest="list_archived", nargs="?",
                             const="", default=None, metavar="COUNT",
                             help=f"List this user's archived conversations (default {DEFAULT_LIMIT}, 0 = all).")
    archive_grp.add_argument("--restore-session", dest="restore_session", metavar="ID",
                             help="Restore an archived conversation and its sub-agent sessions.")
    archive_grp.add_argument("--archive-sessions", dest="archive_sessions", nargs="?", type=_days,
                             const="", default=None, metavar="DAYS",
                             help="Archive this user's conversations that are older than DAYS "
                                  "(default: config session_archive.retention_days). "
                                  "Add --dry-run to see what it would take.")
    archive_grp.add_argument("--dry-run", dest="archive_dry_run", action="store_true",
                             help="With --archive-sessions: report, change nothing.")


def run_args_problem(args: argparse.Namespace) -> Optional[str]:
    """What is wrong with a `run` or `chat` line, or None. Asked before the config is loaded: taken and ignored,
    each of these starts a paid run in place of what was asked for."""
    if args.max_steps is not None and args.max_steps < 1:
        return "--max-steps must be at least 1"
    if args.archive_dry_run and args.archive_sessions is None:
        return "--dry-run belongs to --archive-sessions; a task has no dry run"
    if args.restore_session is not None and not args.restore_session.strip():
        return "--restore-session needs an id (--list-archived shows them)"
    # An agent that was named gets it all the same: one that is no chat may take it as a parameter left empty.
    if (args.subcommand == "run" and not args.task.strip() and not args.agent_override
            and not args.attachments and not store_only(args)):
        return "the task is empty"
    return None


def store_only(args: argparse.Namespace) -> bool:
    """Whether a `run` or `chat` line only reads or moves the session store: nothing runs, so neither a model nor
    a tool is needed, and a broken one must not hide the store."""
    return any(value is not None for value in (
        args.list_sessions, args.list_archived, args.restore_session, args.archive_sessions))


def _add_agent_and_task(p: argparse.ArgumentParser, task_help: str, default: Optional[str]) -> None:
    """`AGENT TASK`, `AGENT` or `TASK`: which one a single word is, take_agent_word decides."""
    p.set_defaults(default_task=default)
    p.add_argument("task", nargs="?", default=default, metavar="AGENT|TASK",
                   help=f"an agent name (as --agent), else {task_help}")
    p.add_argument("task_after_agent", nargs="?", default=None, metavar="TASK",
                   help=f"after an agent name: {task_help}")


def take_agent_word(args: argparse.Namespace, is_agent: Callable[[str], bool]) -> Optional[str]:
    """Read `run`/`chat`'s leading agent name into --agent; an error message, or None.

    One word is the agent when *is_agent* knows it and no --agent was given, else the task. Two words: the first must
    be an agent -- a typo there is an error, not a message to the default agent.
    """
    first, second = getattr(args, "task", None), getattr(args, "task_after_agent", None)
    override = getattr(args, "agent_override", None)
    if second is not None:
        if override:
            return (f"--agent {override} and a second word: put the message in quotes "
                    f"(\"{first} {second} ...\")")
        if not is_agent(first):
            return (f"'{first}' is no agent; a message of several words "
                    f"goes in quotes (\"{first} {second} ...\")")
        args.agent_override, args.task = first, second
    elif first is not None and not override and is_agent(first):
        args.agent_override, args.task = first, getattr(args, "default_task", None)
    return None


def add_attachment_args(p: Any) -> None:
    """One flag for every kind of file, like `/attach` in the chat: the kind is read from the file
    (cli_utils/attachments.py). The flags named after a kind fill the same list and stay out of the help."""
    p.add_argument("--attach", dest="attachments", nargs="+", metavar="PATH",
                   action="extend", default=None,
                   help="File(s) to attach to the task -- images, audio or "
                        "text; the kind is detected per file")
    p.add_argument("--images", "--audio", "--text", "--files",
                   dest="attachments", nargs="+", metavar="PATH",
                   action="extend", default=None, help=argparse.SUPPRESS)


def _add_format(p: argparse.ArgumentParser, always_json: str = "") -> None:
    """--format; *always_json* names what prints JSON whatever it says."""
    p.add_argument("--format", dest="out_format", choices=["json", "table"], default="table",
                   help="Output format" + (f" ({always_json} is always JSON)" if always_json else ""))


def main_parser() -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    """Stage three: the parser with a subparser per command, and the `mcp` subparser, whose help a bare `mcp`
    prints."""
    parser = argparse.ArgumentParser(
        prog="agent-cli",
        description="ScarabHive Agent System CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  agent-cli chat                       Start an interactive chat\n"
            "  agent-cli chat coder -s <id>         Resume a session with an agent\n"
            '  agent-cli "Summarize README.md"      One-shot task (implicit `run`)\n'
            "  agent-cli runs --watch               Follow active agent runs\n"
            "  agent-cli plugins list               Inspect discovered plugins\n"
        ),
    )
    parser.add_argument("--config", dest="config", default=None, help="Path to config (default: AGENT_CONFIG_PATH, else config/config.yaml)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print progress messages")
    add_colour_args(parser)
    parser.add_argument("--show-tools", "--show-mcp", dest="show_tools", action="store_true",
                        help="Show tool call/result details (for debugging)")
    parser.add_argument("--no-status", dest="no_status", action="store_true", help="Hide status messages during execution")
    parser.add_argument("--raw", dest="raw", action="store_true", help="Output raw JSON result instead of pretty printing (plugins info: add factory details)")
    subparsers = parser.add_subparsers(dest="subcommand")

    run_parser = subparsers.add_parser(
        "run",
        help="Run an agent task (default)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            '  agent-cli run "Check disk usage"\n'
            '  agent-cli run coder "Explain src/app.py" --llm smart\n'
            '  agent-cli run --session <id> "Follow up"\n'
        ),
    )
    _add_agent_and_task(run_parser, "the task to run", RUN_DEFAULT_TASK)
    add_attachment_args(run_parser.add_argument_group("Attachments"))
    _add_agent_session_args(run_parser)

    chat_parser = subparsers.add_parser(
        "chat",
        help="Interactive chat with an agent (stays in the session)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  agent-cli chat\n"
            "  agent-cli chat coder --llm smart\n"
            "  agent-cli chat --session <id or title>\n"
            "  agent-cli chat --list-sessions\n"
        ),
    )
    _add_agent_and_task(chat_parser, "a first message, sent at once", None)
    add_attachment_args(chat_parser.add_argument_group("Attachments"))
    _add_agent_session_args(chat_parser)

    runs_parser = subparsers.add_parser(
        "runs", help="What the agents are doing now: the runs at work with the step each is on, what needs you")
    runs_parser.add_argument("--watch", action="store_true", help="Stay and follow (Ctrl-C leaves)")

    # The global --raw, not one of its own (module docstring).
    plugins_parser = subparsers.add_parser("plugins", help="Inspect discovered plugins")
    plugins_parser.add_argument("action", choices=["list", "info", "search"], nargs="?", default="list", help="Action to perform on plugins")
    plugins_parser.add_argument("name", nargs="?", help="Plugin name for 'info', search term for 'search'")
    _add_format(plugins_parser, always_json="search")
    plugins_parser.add_argument("--show-metadata", dest="show_metadata", action="store_true", help="Also display plugin._plugin_metadata in listing (JSON output only)")

    reload_parser = subparsers.add_parser(
        "reload", help="Reload the running server's config (no restart)")
    reload_parser.add_argument("--url", dest="reload_url", default=None,
                               help="Server base URL (default: http://127.0.0.1:8000 or AGENT_SERVER_URL)")
    reload_parser.add_argument("--api-key", dest="reload_api_key", default=None,
                               help="Admin API key (default: AGENT_ADMIN_API_KEY / AGENT_API_KEY env)")
    _add_format(reload_parser)
    reload_parser.add_argument("--timeout", dest="timeout", type=float, default=None,
                               help="Request timeout seconds (default: network.cli_request_timeout or 30)")

    # No connect/disconnect: a connection opened here ends with this process. --format sits on the actions, not on
    # `mcp` as well (module docstring).
    mcp_parser = subparsers.add_parser("mcp", help="Inspect external MCP servers")
    mcp_subparsers = mcp_parser.add_subparsers(dest="action", description="Action to perform on external MCP servers")

    list_p = mcp_subparsers.add_parser("list", help="List configured external MCP servers")
    _add_format(list_p)

    status_p = mcp_subparsers.add_parser("status", help="Show status for a server or all servers")
    _add_format(status_p, always_json="one server's status")
    status_p.add_argument("server", nargs="?", help="Optional server name to show status for")

    test_p = mcp_subparsers.add_parser("test", help="Test connectivity and basic functionality of an external MCP server")
    test_p.add_argument("server", help="Server name to test")

    tools_p = mcp_subparsers.add_parser("tools", help="List a server's tools and which of them are blocked")
    _add_format(tools_p)
    tools_p.add_argument("server", help="Server name")

    # No statistics: they live in the process that runs the hooks.
    hooks_parser = subparsers.add_parser("hooks", help="Hook introspection")
    hooks_parser.add_argument("action", choices=["list", "inspect"], nargs="?", default="list", help="Action to perform")
    hooks_parser.add_argument("name", nargs="?", help="Hook name for 'inspect' action")
    from agent_system.hooks import HookType as _HookType
    hooks_parser.add_argument("--type", dest="hook_type", choices=[t.value for t in _HookType],
                              help="Filter by hook type (e.g., pre_llm_call, post_llm_call)")
    _add_format(hooks_parser, always_json="inspect")

    # These two for `agent-cli --help` only: each is handed to a parser of its own before this one runs
    # (agent_cli._main).
    subparsers.add_parser("users", help="Manage users (admin) -- see `agent-cli users --help`")
    subparsers.add_parser("sandbox", help="Set up the optional Windows sandbox -- see `agent-cli sandbox --help`")

    return parser, mcp_parser
