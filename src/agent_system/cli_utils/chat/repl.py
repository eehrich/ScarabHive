"""The chat REPL: read a line, run what it names, show what came back.

One event loop for all turns and the prompt between them: LLM and http clients
pool their connections per loop, and background work goes on while the prompt
waits.

A line resolves (chat_commands.resolve) to a message, a skill, a plugin command
or a built-in one. A built-in goes through the table _COMMANDS to its handler in
the module of its topic; the handler finishes, or -- /retry, /edit -- hands back
the task of a turn. What Tab completion offers is worked out here too
(_completions_for): the REPL knows what exists.
"""
from __future__ import annotations

import asyncio
import logging
import shutil
import sys
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

from agent_system.chat_actions import one_line as _one_line
from agent_system.chat_commands import (
    CLI as _CLI_SURFACE,
    PluginCommand,
    commands_for,
    parse_chat_command,
    resolve as resolve_chat_input,
    suggest_command,
)
from agent_system.plugin_commands import (
    collect_plugin_commands,
    run_plugin_command,
    spellings as _plugin_spellings,
)
from ...core.session_presence import INPUT_WAITING, wake_text
from ...llm.model_tiers import ADVANCED, CHOSEN_TIERS, OFF, tier_label
from ...paths import user_path
from ...utils.text import cut_to_width, display_width, printable
from ..agent_runner import wake_message
from ..common import restore_console_input_mode, snapshot_console_input_mode, supports_color
from ..event_loop import shut_down_loop
from . import (
    agent_setup,
    context,
    display,
    interruptible,
    prompt_input,
    sessions,
    token_usage,
    transcript,
    turn,
)

if TYPE_CHECKING:
    from .context import _ChatContext
    from .display import ChatRenderer
    from .prompt_input import _PromptEditor

logger = logging.getLogger(__name__)


@dataclass
class _Repl:
    """The REPL as its command handlers see it.

    The session side is ``ctx`` (context._ChatContext); this is the terminal
    side around it. A handler gets this and the rest of the line.
    """

    loop: asyncio.AbstractEventLoop
    ctx: _ChatContext
    renderer: ChatRenderer
    editor: Optional[_PromptEditor]
    #: A line that becomes a turn without passing the prompt (/retry, /edit)
    #: is printed behind it, to keep the transcript complete.
    prompt: str
    cont_prompt: str
    #: How a line is read, None: with input().
    read_line: Optional[Callable[[str], str]]
    read_cont: Optional[Callable[[str], str]]
    ansi: bool
    interactive: bool
    #: The console's input mode as it was when the chat began.
    input_mode: Optional[int]
    #: Lines that run without passing the prompt: the first task, and what was
    #: sent during a turn and did not reach it.
    pending: list[str] = field(default_factory=list)
    #: The runnable skills as of the line being handled: they are folders on
    #: disk, which a person can edit mid-chat.
    skill_names: Sequence[str] = ()


def _path_candidates(word: str) -> list[tuple[str, str]]:
    """Files and directories under what has been typed of a path so far.

    Written back with the separator the person typed: the editor offers what
    starts with their word, and ``src\\age`` never starts with
    ``src/agent_system``. Not prompt_toolkit's PathCompleter: it reads the whole
    line as the path and appends no separator behind a directory.
    """
    separator = "\\" if "\\" in word and "/" not in word else "/"
    directory, slash, prefix = word.replace("\\", "/").rpartition("/")
    try:
        # Where the person stands, as /attach and /export resolve a path; the
        # process runs from the project.
        entries = sorted(user_path(directory or ".").iterdir())
    except OSError:
        return []  # no such directory yet: the person is still typing it
    head = (directory + slash).replace("/", separator)
    candidates = []
    for entry in entries:
        if not entry.name.startswith(prefix):
            continue
        is_dir = entry.is_dir()
        candidates.append((head + entry.name + (separator if is_dir else ""),
                           "dir" if is_dir else ""))
    return candidates[:200]


def _completions_for(ctx: "_ChatContext", skill_names: Sequence[str],
                     line: str) -> Sequence[prompt_input.Candidate]:
    """(value, hint) pairs that could continue the line being typed -- a
    built-in once, under its name, with its aliases as the spellings that find
    it (prompt_input._build_completer).

    A plain message gets nothing: prompt_toolkit completes while the person
    types, and an offer in the middle of a sentence is noise.
    """
    head, separator, _ = line.partition(" ")
    if not separator:
        if not head.startswith("/"):
            return []
        # Plugin commands and skills carry their one spelling too: spellings are matched
        # without case, as the parser runs /Compact; the values below stay matched as typed.
        spellings = _plugin_spellings(ctx.plugin_commands)
        return ([(command.aliases[0], command.summary, command.aliases)
                 for command in commands_for(_CLI_SURFACE)]
                + [(f"/{spelling}", command.summary, (f"/{spelling}",))
                   for spelling, command in zip(spellings, ctx.plugin_commands)]
                + [(f"/{name}", "skill", (f"/{name}",)) for name in skill_names])

    command, _payload = parse_chat_command(head)
    word = prompt_input._completion_word(line)
    if command == "model":
        profiles = agent_setup._llm_profiles(ctx)
        named = [(name, _one_line(getattr(profiles[name], "description", "") or "", 60))
                 for name in sorted(profiles)]
        typed = line.split()[1:] + ([""] if line.endswith(" ") else [])
        if len(typed) > 1 and typed[0] in CHOSEN_TIERS:
            if len(typed) > 2:
                from ...llm.factory import THINKING_LEVELS

                return [(level, "thinking level") for level in THINKING_LEVELS]
            return named + [("default", "each agent's own")] + (
                [(OFF, "no advanced model")] if typed[0] == ADVANCED else [])
        return named + [(tier, f"the sub-agents' {tier} model") for tier in CHOSEN_TIERS]
    if command == "agent":
        return [(name, "agent") for name in agent_setup._agent_names(ctx)]
    if command == "think":
        from ...llm.factory import THINKING_LEVELS

        return [(level, "thinking level") for level in THINKING_LEVELS] + [("default", "the model's own")]
    if command == "resume":
        # What the last listing knows (/sessions, a bare /resume). Not read here:
        # the completer runs in a thread, not on the REPL's loop.
        return [(entry["session_id"],
                 _one_line(" ".join((entry.get("title") or "").split()), 60))
                for entry in sessions._resumable_sessions(ctx)]
    if command == "attach":
        return [("clear", "drop what is queued")] + _path_candidates(word)
    if command == "export":
        return _path_candidates(word)
    if command == "vars":
        tracker: Any = context._tracker(ctx)
        current: dict[str, Any] = {}
        try:
            current = dict(tracker.get_session_template_vars(ctx.session_id) or {})
        except Exception:
            logger.debug("Could not read template vars for completion", exc_info=True)
        return ([("unset", "remove one"), ("clear", "empty them")]
                + [(f"{name}=", str(value)[:60]) for name, value in sorted(current.items())])
    return []


_HELP_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Session", ("new", "session", "sessions", "resume", "title", "cls", "exit")),
    ("Agent & Model", ("agent", "model", "think", "vars", "tools", "skills", "runs")),
    ("Conversation", ("history", "last", "copy", "undo", "retry", "rewind", "export")),
    ("Diagnostics", ("context", "costs")),
    ("Input & Help", ("attach", "edit", "help")),
)


def _wrap_columns(text: str, width: int) -> list[str]:
    """Wrap *text* on word boundaries to at most *width* display columns, breaking oversized tokens."""
    limit = max(width, 1)
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = ""
    used = 0
    for word in words:
        piece = word if not cur else f" {word}"
        if cur and used + display_width(piece) > limit:
            lines.append(cur)
            cur, used, piece = "", 0, word
        while display_width(piece) > limit:
            head = cut_to_width(piece, limit)
            if not head:
                # A single wide glyph (> limit=1) still has to make forward progress.
                head = piece[0]
            lines.append(head)
            piece = piece[len(head):]
        cur += piece
        used += display_width(piece)
    if cur or not lines:
        lines.append(cur)
    return lines


def _format_help_rows(rows: Sequence[tuple[str, str]], *, indent: int, cols: int,
                      ansi: bool, col_width: Optional[int] = None) -> list[str]:
    """Render `(label, summary)` rows aligned into columns or stacked cleanly on narrow panes."""
    def _style(text: str, code: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if ansi else text

    label_col = col_width if col_width is not None else max((display_width(label) for label, _ in rows), default=0)
    prefix = " " * indent
    gap = 3
    desc_room = cols - indent - label_col - gap
    out: list[str] = []
    for label, summary in rows:
        label = printable(label)
        summary = printable(summary)
        if not summary:
            for chunk in _wrap_columns(label, max(cols - indent, 1)):
                out.append(f"{prefix}{_style(chunk, '36')}")
            continue
        if desc_room >= 20:
            wrapped = _wrap_columns(summary, desc_room)
            pad = " " * max(label_col - display_width(label), 0)
            out.append(f"{prefix}{_style(label, '36')}{pad}{' ' * gap}{wrapped[0]}")
            cont_indent = " " * (indent + label_col + gap)
            for cont in wrapped[1:]:
                out.append(f"{cont_indent}{cont}")
        else:
            # Narrow pane: wrap oversized labels and stack descriptions cleanly indented below.
            for chunk in _wrap_columns(label, max(cols - indent, 1)):
                out.append(f"{prefix}{_style(chunk, '36')}")
            cont_indent = " " * (indent + 2)
            for cont in _wrap_columns(summary, max(cols - indent - 2, 1)):
                out.append(f"{cont_indent}{cont}")
    return out


def _help_text(skills: Sequence[str] = (),
               plugin_commands: Sequence[PluginCommand] = (),
               *, ansi: bool = False, width: Optional[int] = None) -> str:
    """Help built from the shared catalogue, grouped and wrapped to the terminal width."""
    def _style(text: str, code: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if ansi else text

    cols = width if width is not None else min(max(shutil.get_terminal_size((96, 24)).columns - 1, 20), 110)
    available = commands_for(_CLI_SURFACE)
    by_name = {c.name: c for c in available}
    cmd_col = max((display_width(c.display) for c in available), default=0)

    lines = [_style("Commands:", "1")]
    shown_names: set[str] = set()
    grouped: list[tuple[str, list[Any]]] = []
    for title, names in _HELP_GROUPS:
        items = [by_name[n] for n in names if n in by_name]
        if items:
            grouped.append((title, items))
            shown_names.update(n for n in names if n in by_name)
    leftover = [c for c in available if c.name not in shown_names]
    if leftover:
        grouped.append(("Other", leftover))

    for title, items in grouped:
        lines.append(f"  {_style(title, '90')}")
        lines.extend(_format_help_rows(
            [(c.display, c.summary) for c in items],
            indent=4, cols=cols, ansi=ansi, col_width=cmd_col,
        ))

    if plugin_commands:
        plugin_rows = [
            (
                f"/{printable(spelling)}"
                + (f" {printable(c.argument_hint)}" if c.argument_hint else ""),
                printable(c.summary),
            )
            for spelling, c in zip(_plugin_spellings(plugin_commands), plugin_commands)
        ]
        lines += ["", _style("Plugin commands:", "1")]
        lines.extend(_format_help_rows(plugin_rows, indent=2, cols=cols, ansi=ansi))
    if skills:
        skills_title = "Skills (run one directly, arguments are passed to it):"
        if display_width(skills_title) <= cols:
            lines += ["", _style("Skills", "1") + _style(" (run one directly, arguments are passed to it):", "90")]
        else:
            lines += ["", _style("Skills:", "1")]
            lines += [_style(f"  {row}", "90")
                      for row in _wrap_columns("(run one directly, arguments are passed to it)", max(cols - 2, 1))]
        lines += [f"  {_style('/' + printable(name), '36')}" for name in skills]

    input_rows = [
        ("Alt+Enter", "insert a newline without sending"),
        ('"""', "start/end a multi-line message (paste code between them)"),
        ("\\ at line end", "continue on the next line"),
        ("//text", "send a message that starts with a command word"),
        ("Tab", "complete commands/arguments, or accept a suggested reply"),
        ("Ctrl-C", "cancel the running turn; twice at the prompt exits"),
    ]
    lines += ["", _style("Input:", "1")]
    lines.extend(_format_help_rows(input_rows, indent=2, cols=cols, ansi=ansi))
    manual_line = "Manual: /help manual -- or /help <question or topic>"
    lines += [""] + [_style(row, "90") for row in _wrap_columns(manual_line, cols)]
    return "\n".join(lines)


def _on_help(repl: _Repl, payload: str) -> None:
    if not payload:
        print(_help_text(repl.skill_names, repl.ctx.plugin_commands, ansi=repl.ansi))
        return
    # The guides, browsed right here: nothing of it reaches the agent or the session.
    from ..help_viewer import open_help
    open_help(payload, getattr(repl.ctx.agent, "system_config", None),
              read=repl.read_cont or (lambda text: input(text)),
              run=lambda coro: interruptible._run_interruptible(repl.loop, coro, "/help"),
              ansi=repl.ansi, interactive=repl.interactive)


def _on_runs(repl: _Repl, payload: str) -> None:
    """What works now, as `agent-cli runs` prints it: this terminal's turns, the browser's, the sub-agents below."""
    from ..commands.runs import runs_text
    print(runs_text())


def _on_cls(repl: _Repl, payload: str) -> None:
    """Empty the screen and its scrollback; the session is not touched."""
    if not repl.interactive:
        print("(/cls: the output is not a terminal, nothing to clear)")
        return
    if repl.ansi:
        # 2J the screen, 3J the scrollback, H the cursor home.
        sys.stdout.write("\033[2J\033[3J\033[H")
        sys.stdout.flush()
    else:
        try:
            from prompt_toolkit.shortcuts import clear
            clear()
        except Exception:
            logger.debug("Could not clear the screen", exc_info=True)
            print("(/cls: this terminal cannot be cleared from here)")
            return
    sep = getattr(getattr(repl, "renderer", None), "sym", {}).get("sep", " · ")
    if repl.ansi:
        print(f"\x1b[1;36m{repl.ctx.entry_name}\x1b[0m\x1b[90m{sep}session {repl.ctx.session_id}\x1b[0m")
    else:
        print(f"{repl.ctx.entry_name}{sep}session {repl.ctx.session_id}")


def _on_unknown(repl: _Repl, payload: str) -> None:
    """A command word nobody claims: say so, never send it as a message."""
    hint = suggest_command(
        payload,
        list(repl.skill_names) + _plugin_spellings(repl.ctx.plugin_commands))
    did_you_mean = f"  Did you mean {hint}?" if hint else ""
    print(f"Unknown command: {payload}{did_you_mean}")
    print(f"/help lists the commands; //{payload[1:]} sends it as a message.")


#: Every built-in command except /exit, which ends the loop itself, under the
#: name chat_commands resolves it to -- "unknown" for a command word nobody
#: claims. A handler returns None when the command is done, or, for /retry and
#: /edit, the task of a turn: that then runs like a typed message.
_COMMANDS: dict[str, Callable[[_Repl, str], Optional[Any]]] = {
    "new": sessions._on_new,
    "cls": _on_cls,
    "session": sessions._on_session,
    "sessions": sessions._on_sessions,
    "resume": sessions._on_resume,
    "title": sessions._on_title,
    "agent": agent_setup._on_agent,
    "vars": sessions._on_vars,
    "think": agent_setup._on_think,
    "model": agent_setup._on_model,
    "tools": agent_setup._on_tools,
    "skills": agent_setup._on_skills,
    "runs": _on_runs,
    "context": agent_setup._on_context,
    "costs": token_usage._on_costs,
    "history": transcript._on_history,
    "last": transcript._on_last,
    "copy": transcript._on_copy,
    "attach": sessions._on_attach,
    "export": transcript._on_export,
    "rewind": transcript._on_rewind,
    "undo": transcript._on_undo,
    "retry": transcript._on_retry,
    "edit": prompt_input._on_edit,
    "help": _on_help,
    "unknown": _on_unknown,
}


def _run_plugin_command(loop: asyncio.AbstractEventLoop, ctx: "_ChatContext",
                        commands: Sequence[PluginCommand], qualified: str,
                        payload: str) -> None:
    """Run one plugin command on the REPL's loop and print what it says."""
    match = next(c for c in commands if c.qualified == qualified)
    finished, output = interruptible._run_interruptible(loop, run_plugin_command(
        ctx.agent, match, payload,
        session_id=ctx.session_id, user_id=ctx.session_user), f"/{match.name}")
    if finished:
        print(printable(output, multiline=True))
        if ctx.last_context is not None:
            try:
                from agent_system.chat_actions import measured_context
                if measured_context(ctx.agent, ctx.session_id).get("is_stale"):
                    ctx.last_context = None
            except Exception:
                logger.debug("Could not check measured_context staleness", exc_info=True)


def _close_own_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Tear down a loop the REPL created itself (standalone use, tests)."""
    try:
        # On this loop, before it is closed: every subprocess transport (the
        # terminal plugin's shells) belongs to it, and one left open complains
        # about a closed pipe after the goodbye.
        try:
            from ...tools.integration import shutdown_tools
            loop.run_until_complete(shutdown_tools())
        except Exception:
            logger.debug("MCP shutdown on the chat loop failed", exc_info=True)
        shut_down_loop(loop)
    except Exception:
        logger.debug("Event loop teardown failed", exc_info=True)
    loop.close()


def _status_toolbar(ctx: "_ChatContext", renderer: ChatRenderer,
                    editor: Optional["_PromptEditor"]) -> list[tuple[str, str]]:
    """Compact live status bar rendered below the prompt, fitted to the terminal width.

    Never raises: an exception inside prompt_toolkit's bottom_toolbar callback breaks every redraw.
    """
    try:
        sep = renderer.sym["sep"]
        cols = max(shutil.get_terminal_size((80, 24)).columns - 1, 1)

        agent_text = cut_to_width(f" {printable(ctx.entry_name or '')}", cols)
        # Atomic groups (leading separator + value) in priority order so narrow terminals never
        # leave a dangling separator and high-priority badges (queued attachments, context %) stay visible.
        groups: list[list[tuple[str, str]]] = [
            [("class:bottom-toolbar.agent", agent_text)],
        ]
        if ctx.attachments:
            groups.append([("class:bottom-toolbar.dim", sep),
                           ("class:bottom-toolbar.badge", f"{len(ctx.attachments)} attached")])

        if ctx.last_context:
            used, window = ctx.last_context
            if window:
                pct = round(used * 100 / window)
                cls = ("class:bottom-toolbar.err" if pct >= 85
                       else "class:bottom-toolbar.warn" if pct >= 65
                       else "class:bottom-toolbar.ok")
                groups.append([("class:bottom-toolbar.dim", sep), (cls, f"ctx {pct}%")])
            else:
                groups.append([("class:bottom-toolbar.dim", f"{sep}ctx {token_usage._short(used)}")])

        model_text = printable(ctx.llm_profile or "")
        thinking = (ctx.llm_params or {}).get("thinking_level")
        if thinking:
            t_text = printable(str(thinking))
            model_text = f"{model_text} ({t_text})" if model_text else f"({t_text})"
        model_text = cut_to_width(model_text, 26)
        if model_text:
            groups.append([("class:bottom-toolbar.dim", sep), ("class:bottom-toolbar.value", model_text)])

        raw_title = ctx.session_title or getattr(ctx, "display_title", None)
        session_label = printable(raw_title) if raw_title else printable(ctx.session_id or "")
        session_label = cut_to_width(session_label, 24)
        if session_label:
            groups.append([("class:bottom-toolbar.dim", f"{sep}{session_label}")])

        cost = (ctx.total_usage or {}).get("cost")
        if isinstance(cost, (int, float)) and cost > 0:
            marker = "~$" if ctx.total_usage.get("cost_is_estimate") else "$"
            groups.append([("class:bottom-toolbar.dim", f"{sep}{marker}{cost:.4f}")])

        out: list[tuple[str, str]] = []
        used_cols = 0
        for group in groups:
            gw = sum(display_width(text) for _, text in group)
            if out and used_cols + gw > cols:
                continue
            out.extend(group)
            used_cols += gw

        typed = editor.typed_text() if (editor is not None and hasattr(editor, "typed_text")) else ""
        offer_accept = bool(editor and getattr(editor, "suggestion", None) and not typed)
        hint = "Tab/→ accept · /help" if offer_accept else "Alt+Enter newline · /help"
        if not _draws_unicode(renderer):
            hint = hint.replace("→", "Right").replace("·", "-")
        hint_w = display_width(hint)
        if used_cols + 3 + hint_w <= cols:
            out.append(("class:bottom-toolbar.dim", " " * (cols - used_cols - hint_w) + hint))
        return out
    except Exception:
        logger.debug("Status toolbar rendering failed", exc_info=True)
        return []


def _open_terminal(ctx: "_ChatContext", loop: asyncio.AbstractEventLoop, renderer: ChatRenderer) -> _Repl:
    """The terminal side of the chat: how lines are read, and what the prompt looks like."""
    # The line editor needs a terminal at both ends: with stdout redirected it
    # would still turn the tty's echo off and draw into the file.
    try:
        interactive = sys.stdin.isatty() and sys.stdout.isatty()
    except Exception:
        interactive = False
    try:
        piped = not sys.stdin.isatty()
    except Exception:
        piped = False
    editor = prompt_input._build_prompt_editor(
        context._history_seed(ctx),
        suggest=lambda line: _completions_for(ctx, agent_setup._available_skills(ctx), line),
        loop=loop,
    ) if interactive else None
    unicode_ok = _draws_unicode(renderer)
    ctx._ansi = renderer.ansi
    cont_prompt = "… " if unicode_ok else ". "
    if editor is not None and hasattr(editor, "configure_ui"):
        editor.configure_ui(
            ansi=renderer.ansi,
            bottom_toolbar=(lambda: _status_toolbar(ctx, renderer, editor)) if ctx.show_status else None,
            cont_prompt=cont_prompt,
        )
    return _Repl(
        loop=loop, ctx=ctx, renderer=renderer, editor=editor,
        prompt="❯ " if unicode_ok else "> ", cont_prompt=cont_prompt,
        read_line=editor.read if editor else prompt_input._piped_reader() if piped else None,
        read_cont=editor.read_continuation if editor else None,
        ansi=renderer.ansi, interactive=interactive,
        # Restored before every prompt: a tool's child shell (MSYS bash) switches
        # the console's input mode, and Enter, Backspace and Ctrl-C go dead.
        input_mode=snapshot_console_input_mode())


def _draws_unicode(renderer: ChatRenderer) -> bool:
    return renderer.sym is display._UNICODE_SYMBOLS


def _print_banner(ctx: "_ChatContext", renderer: ChatRenderer) -> None:
    cols = renderer._width()
    dash = "─" if _draws_unicode(renderer) else "-"
    sep = renderer.sym["sep"]
    rule = renderer._colored(dash * min(max(cols - 1, 20), 78), "90")

    head_parts = [renderer._colored(f"Chat with {printable(ctx.entry_name)}", "1;36")]
    head_parts.append(renderer._colored("Session: ", "90") + printable(ctx.session_id))
    shown_title = cut_to_width(printable(ctx.session_title or getattr(ctx, "display_title", None) or ""), 32)
    if shown_title:
        head_parts.append(renderer._colored(shown_title, "90"))
    if ctx.session_user != "cli_user":
        head_parts.append(renderer._colored(f"user {printable(ctx.session_user)}", "90"))

    model_parts = [renderer._colored("LLM: ", "90") + printable(ctx.llm_label())]
    if ctx.llm_tiers:
        tiers = printable(", ".join(f"{t}={tier_label(v)}" for t, v in ctx.llm_tiers.items()))
        model_parts.append(renderer._colored(f"sub-agents: {tiers}", "90"))

    print(rule)
    print(renderer._colored(sep, "90").join(head_parts))
    print(renderer._colored(sep, "90").join(model_parts))
    if ctx.attachments:
        print(renderer._colored(
            f"{len(ctx.attachments)} attachment(s) go with the first message (/attach lists them).",
            "33"))
    print(renderer._colored(
        "Type /help for commands, Alt+Enter for newline, /exit to quit. Ctrl-C cancels the running turn.",
        "90"))
    print(rule)


def _next_line(repl: _Repl) -> Optional[tuple[str, Optional[list[str]]]]:
    """The next line to handle; None: leave the chat.

    With it the reasons where a finished background job started it, None where
    a person wrote it.
    """
    if repl.pending:
        line = repl.pending.pop(0)
        print(f"{repl.prompt}{line}")  # keep the transcript complete
        if repl.editor:
            repl.editor.remember(line)
        return line, None
    interrupted = False  # two Ctrl-C in a row leave
    while True:
        restore_console_input_mode(repl.input_mode)
        try:
            with context._watch_for_wake(repl.ctx, repl.editor):
                line = prompt_input._read_input(repl.prompt, cont_prompt=repl.cont_prompt,
                                                echo=not repl.interactive,
                                                read_line=repl.read_line,
                                                read_cont=repl.read_cont)
            # A reader that ran a loop of its own leaves the thread without a
            # current one, and a library called during the turn may ask for it.
            asyncio.set_event_loop(repl.loop)
            return line, None
        except EOFError:
            print()
            return None
        except KeyboardInterrupt:
            if interrupted:
                print("\nBye.")
                return None
            interrupted = True
            print("\n(Ctrl-C again or /exit to quit)")
        except context._WokenAtThePrompt:
            asyncio.set_event_loop(repl.loop)
            reasons = context._take_wake_mark(repl.ctx)
            line = wake_text(reasons)
            print(repl.renderer._colored(
                f"(woken: {printable('; '.join(reasons)) or INPUT_WAITING})", "90"))
            print(f"{repl.prompt}{printable(line, multiline=True)}")
            return line, reasons


def _handle_line(repl: _Repl, line: str, wake_reasons: Optional[list[str]]) -> bool:
    """Do what a line asks: a command, or a turn with it. False: leave the chat."""
    ctx = repl.ctx
    # A /word that is not a built-in is looked up as a skill:
    # "/teach X" runs the teach skill with "X" as its arguments.
    repl.skill_names = agent_setup._available_skills(ctx)
    resolution = resolve_chat_input(line, repl.skill_names, ctx.plugin_commands)
    if resolution.kind == "unknown":
        repl.skill_names = agent_setup._skills_written_since(ctx)
        resolution = resolve_chat_input(line, repl.skill_names, ctx.plugin_commands)
    if repl.editor and resolution.kind != "message":
        repl.editor.remember_command(line)

    task: Any
    if resolution.kind == "plugin":
        # The plugin does the work: no LLM turn, no tokens.
        _run_plugin_command(repl.loop, ctx, ctx.plugin_commands, resolution.name, resolution.payload)
        return True
    if resolution.kind == "message":
        task = resolution.payload
    elif resolution.kind == "skill":
        # The skill becomes the turn: the text an `always` skill puts in the prompt.
        task = agent_setup._expand_skill(ctx, resolution.name, resolution.payload)
        if task is not None:
            print(f"[skill: {resolution.name}]")
    elif resolution.name == "exit":
        return False
    else:
        handler = _COMMANDS.get("unknown" if resolution.kind == "unknown" else resolution.name)
        task = handler(repl, resolution.payload) if handler else line

    # A str: a /retry hands over a message with its own parts, and merged into a
    # second one its text would go twice and its file not at all. Not when woken:
    # the queued files belong to the message the person is writing.
    if ctx.attachments and isinstance(task, str) and wake_reasons is None:
        task = sessions._task_with_attachments(ctx, task, repl.renderer)
    if task is None:
        return True

    # A message whose role says that the run is speaking, not the person. A
    # string up to here, for the echo and the command lookup above.
    if wake_reasons is not None and task == wake_text(wake_reasons):
        task = wake_message(wake_reasons)
    _run_turn(repl, task, woken=wake_reasons is not None)
    return True


def _ask(repl: _Repl, task: Any, *, woken: bool) -> dict:
    """Run the turn for *task*. A message that never got into the session is noted (``refused_task``), whichever way the
    turn ended: /undo and /retry would take the exchange before it."""
    ctx = repl.ctx
    held = list(context._session_messages(ctx))
    result: dict = {}
    try:
        result = turn._execute_turn(repl.loop, ctx, task, repl.renderer, repl.editor)
        return result
    finally:
        if not woken:
            stayed_out = result.get("refused") or (
                not result.get("summary") and list(context._session_messages(ctx)) == held)
            ctx.refused_task = task if stayed_out else None


def _run_turn(repl: _Repl, task: Any, *, woken: bool) -> None:
    """One turn, and what the chat does with what it brought back: the answer, its cost, the lines typed meanwhile."""
    ctx, renderer, editor = repl.ctx, repl.renderer, repl.editor
    started = time.monotonic()
    if editor:
        editor.suggestion = None  # it was for the answer this turn replies to
    result = _ask(repl, task, woken=woken)

    # A half-typed line waits at the next prompt: the person never sent it.
    if result.get("typed_partial"):
        if editor:
            editor.draft = result["typed_partial"]
        else:
            print(renderer._colored(f"(unsent: {result['typed_partial']})", "90"))

    # Cancelled or not: the calls before the Ctrl-C were billed.
    usage = result.get("usage") or {}
    token_usage._merge_totals(ctx.total_usage, usage)

    # Lines sent during the turn that never reached the agent run next, in order.
    repl.pending.extend(result.get("typed_queue") or [])
    if result.get("cancelled") or result.get("interrupted"):
        # Ctrl-C means stop: nothing queued starts another billed turn, also
        # where the answer won the race (interrupted, not cancelled).
        _drop_pending(repl)

    if result.get("cancelled"):
        print("Turn cancelled.", file=sys.stderr)
        # The call it cut off reports nothing: said, or no cost line reads as "free".
        if ctx.show_status:
            print(renderer._colored(
                token_usage._format_usage(usage, time.monotonic() - started, renderer.sym)
                if usage.get("prompt_tokens") or usage.get("completion_tokens")
                else "(no LLM call finished before the cancel; the one cut off reports no usage)",
                "90"))
    else:
        summary = result.get("summary")
        if summary:
            turn._render_answer(renderer, summary)
        elif not result.get("errors"):
            print(renderer._colored("(no answer returned)", "90"))
        if result.get("unanswered"):   # the browser's sentence (C.LATE_MESSAGE in static/js/chat/state.js)
            print(renderer._colored("The run had already answered when your message arrived -- it is kept in "
                                    "the session, and the next run answers it.", "90"))
        if editor:  # offered at the next prompt
            editor.suggestion = result.get("reply_suggestion") or None
        context_fill = result.get("context_tokens")
        if context_fill:
            ctx.last_context = (context_fill, result.get("context_window"))
        elif summary:
            ctx.last_context = None
        if ctx.show_status:
            print(renderer._colored(
                token_usage._format_usage(usage, time.monotonic() - started,
                                          renderer.sym,
                                          context=(context_fill,
                                                   result.get("context_window"))
                                          if context_fill else None), "90"))

    # A cancelled turn too: there may be no next one whose save would do. Not
    # one refused before it ran: there is nothing of it to save.
    if not result.get("refused"):
        context._save_now(repl.loop, ctx)


def _drop_pending(repl: _Repl) -> None:
    """Forget the lines that wait for a turn of their own, and name them."""
    for dropped in repl.pending:
        print(repl.renderer._colored(f"(dropped: {dropped})", "90"))
    repl.pending.clear()


def _farewell(ctx: "_ChatContext", renderer: ChatRenderer, seconds: float) -> None:
    """What the chat cost, and how to come back to its session."""
    if ctx.total_usage:
        print(renderer._colored(
            "Session total: " + token_usage._format_usage(ctx.total_usage, seconds, renderer.sym), "90"))
    # The session last saved: after /new there is no record of the open one yet. No claim about saving
    # where the chat saved nothing; the agent writes the session itself when a run ends.
    named = ctx.session_id if ctx.save_failed == ctx.session_id else ctx.last_saved or ctx.session_id
    if ctx.save_failed == named:
        print(f"Session NOT saved: {named} (the last save failed, the log says why)", file=sys.stderr)
    else:
        print(f"Session{' saved' if ctx.last_saved else ''}: {named}", file=sys.stderr)
    ran_by = ctx.last_saved_agent if named == ctx.last_saved else ctx.entry_name
    print(f"Resume with: {context._resume_hint(ctx, named, ran_by)}", file=sys.stderr)


def run_chat_loop(
    *,
    agent: Any,
    entry_name: str,
    session_service: Any,
    session_user: str,
    session_id: str,
    was_new_session: bool,
    llm_profile: str,
    llm_override: Any = None,
    llm_profile_info: Optional[str] = None,
    show_status: bool = True,
    initial_task: Optional[str] = None,
    session_manager: Any = None,
    template_vars: Optional[dict] = None,
    loop: Optional[asyncio.AbstractEventLoop] = None,
    llm_params: Optional[dict] = None,
    session_title: Optional[str] = None,
    attachments: Sequence[str] = (),
    runtime: Any = None,
    llm_tiers: Optional[dict] = None,
) -> None:
    """The chat REPL. Drives one event loop for its whole lifetime.

    ``loop`` stays the caller's: the CLI hands over its bootstrap loop, because
    the external MCP connections made there only make progress while that one
    runs. Without it the REPL creates one and tears it down at the end.

    ``session_id`` comes in held by the caller (core/session_presence/), and the
    REPL takes that over: it lets go of the open session however it ends.

    ``attachments`` go with the first message, as ``/attach`` would send them."""
    ctx = context._ChatContext(
        agent=agent, entry_name=entry_name, session_service=session_service,
        session_user=session_user, session_id=session_id,
        was_new_session=was_new_session, llm_profile=llm_profile,
        llm_override=llm_override, llm_profile_info=llm_profile_info,
        show_status=show_status, session_manager=session_manager,
        template_vars=template_vars, llm_params=llm_params,
        session_title=session_title, attachments=attachments,
        runtime=runtime, llm_tiers=llm_tiers,
    )
    renderer = display.ChatRenderer(ansi=supports_color())
    owns_loop = loop is None
    if loop is None:
        loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    started = time.monotonic()
    silenced: list[tuple[Any, int]] = []
    try:   # from here on every way out lets go of the session
        repl = _open_terminal(ctx, loop, renderer)
        silenced = display._silence_stdout_logging()
        _print_banner(ctx, renderer)
        # Once: the plugins cannot change while the REPL runs, only with the agent (/agent).
        ctx.plugin_commands = list(collect_plugin_commands(ctx.agent))
        if initial_task and initial_task.strip():
            repl.pending.append(initial_task.strip())
        while (found := _next_line(repl)) is not None:
            line, wake_reasons = found[0].strip(), found[1]
            if not line:
                continue
            word = line.split()[0]
            try:
                if not _handle_line(repl, line, wake_reasons):
                    break
            except KeyboardInterrupt:
                # Ctrl-C outside a turn: what runs synchronously (building a
                # /model client, a long /history) is abandoned, not the chat.
                renderer.close()
                print("\n(interrupted)", file=sys.stderr)
                _drop_pending(repl)
            except Exception as e:
                # A broken command ends the chat as little as a broken turn does (turn._execute_turn).
                logger.error("%s failed", word, exc_info=True)
                renderer.close()
                display._say(f"{word if word.startswith('/') else 'Turn'} failed: {e}", error=True)
    finally:
        context._release_session(ctx, ctx.session_id)
        display._restore_logging(silenced)
        _farewell(ctx, renderer, time.monotonic() - started)
        # A borrowed loop is the caller's to tear down: the CLI still shuts its
        # tools and the batch system down on it. No `return` in here: it would
        # swallow what the chat raised.
        if owns_loop:
            _close_own_loop(loop)
