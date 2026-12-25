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
    help_lines as _plugin_help_lines,
    run_plugin_command,
    spellings as _plugin_spellings,
)
from ...core.session_presence import INPUT_WAITING, wake_text
from ...llm.model_tiers import ADVANCED, CHOSEN_TIERS, OFF
from ...paths import user_path
from ...utils.text import printable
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


def _help_text(skills: Sequence[str] = (),
               plugin_commands: Sequence[PluginCommand] = ()) -> str:
    """Help built from the shared catalogue, plus the terminal-only input hints."""
    width = max((len(c.display) for c in commands_for(_CLI_SURFACE)), default=0)
    lines = ["Commands:"]
    lines += [f"  {c.display:<{width}}   {c.summary}" for c in commands_for(_CLI_SURFACE)]
    lines += _plugin_help_lines(plugin_commands)
    if skills:
        lines += ["", "Skills (run one directly, arguments are passed to it):"]
        lines += [f"  /{name}" for name in skills]
    lines += [
        "",
        "Input:",
        '  """               start/end a multi-line message (paste code between them)',
        "  \\ at line end     continue on the next line",
        "  //text             send a message that starts with a command word",
        "",
        "  Ctrl-C             cancel the running turn; twice at the prompt exits",
        "",
        "Manual: /help manual -- or /help <question or topic>",
    ]
    return "\n".join(lines)


def _on_help(repl: _Repl, payload: str) -> None:
    if not payload:
        print(_help_text(repl.skill_names, repl.ctx.plugin_commands))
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
    print(f"{repl.ctx.entry_name} · session {repl.ctx.session_id}")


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
    return _Repl(
        loop=loop, ctx=ctx, renderer=renderer, editor=editor,
        prompt="❯ " if unicode_ok else "> ", cont_prompt="… " if unicode_ok else "... ",
        read_line=editor.read if editor else prompt_input._piped_reader() if piped else None,
        read_cont=editor.read_continuation if editor else None,
        ansi=renderer.ansi, interactive=interactive,
        # Restored before every prompt: a tool's child shell (MSYS bash) switches
        # the console's input mode, and Enter, Backspace and Ctrl-C go dead.
        input_mode=snapshot_console_input_mode())


def _draws_unicode(renderer: ChatRenderer) -> bool:
    return renderer.sym is display._UNICODE_SYMBOLS


def _print_banner(ctx: "_ChatContext", renderer: ChatRenderer) -> None:
    dash = "─" if _draws_unicode(renderer) else "-"
    rule = dash * min(shutil.get_terminal_size((80, 20)).columns, 72)
    print(rule)
    print(f"Chat with {ctx.entry_name}   LLM: {ctx.llm_label()}   Session: {ctx.session_id}")
    print("Type /help for commands, /exit to quit. Ctrl-C cancels the running turn.")
    if ctx.attachments:
        print(f"{len(ctx.attachments)} attachment(s) go with the first message "
              "(/attach lists them).")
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
        if ctx.show_status:
            context_fill = result.get("context_tokens")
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
