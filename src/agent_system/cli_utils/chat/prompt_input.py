"""How a message gets written at the chat's prompt.

The line itself (_read_input: a triple-quote fence or a trailing backslash
spans several lines), the line editor behind it (_PromptEditor on
prompt_toolkit, with the session's arrow-up history and Tab completion, or
plain input() where no console can be driven), piped stdin that starts with
a byte-order mark, and /edit, which writes the message in $EDITOR instead.
What the text means, and what Tab may offer, is the REPL's (repl.py).
"""
from __future__ import annotations

import asyncio
import codecs
import locale
import logging
import os
import signal
import subprocess
import sys
import tempfile
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional, Sequence, Union

from agent_system.chat_actions import one_line as _one_line
from agent_system.chat_commands import parse_chat_command

from ...config.environment import text_encoding
from ..event_loop import run_on
from . import display

if TYPE_CHECKING:
    from .repl import _Repl

logger = logging.getLogger(__name__)


def _posix_readline_fallback() -> None:
    """Stdlib line editing when prompt_toolkit is not available.

    POSIX only: on Windows importing readline activates pyreadline3, whose
    raw-mode loop replaces input()'s console handling -- every key prints a
    space, Enter and Ctrl-C go dead.
    """
    if os.name == "nt":
        return
    try:
        import readline  # noqa: F401
    except ImportError:
        pass


def _prompt_style() -> Any:
    """Restrained terminal-native prompt_toolkit palette.

    Uses standard ANSI colour names instead of hardcoded RGB boxes so the prompt,
    completion popup and status bar stay legible on both dark and light themes.
    """
    from prompt_toolkit.styles import Style

    return Style.from_dict({
        "prompt": "bold ansicyan",
        "prompt.cont": "nobold ansibrightblack",
        "placeholder": "ansibrightblack italic",
        "bottom-toolbar": "noreverse fg:ansibrightblack",
        "bottom-toolbar.agent": "noreverse bold ansicyan",
        "bottom-toolbar.value": "noreverse fg:default",
        "bottom-toolbar.dim": "noreverse fg:ansibrightblack",
        "bottom-toolbar.ok": "noreverse fg:ansigreen",
        "bottom-toolbar.warn": "noreverse fg:ansiyellow",
        "bottom-toolbar.err": "noreverse fg:ansired",
        "bottom-toolbar.badge": "noreverse bold ansiyellow",
        "completion-menu": "bg:default fg:default",
        "completion-menu.completion": "bg:default fg:ansicyan",
        "completion-menu.completion.current": "bg:default fg:default reverse bold",
        "completion-menu.meta.completion": "bg:default fg:ansibrightblack",
        "completion-menu.meta.completion.current": "bg:default fg:default reverse",
        "scrollbar.background": "bg:default",
        "scrollbar.button": "bg:ansibrightblack",
    })


class _PromptEditor:
    """The prompt's line editor, with the session's history behind it.

    Two prompt sessions: the continuation lines of a fence are content, so they
    get the same editor but neither the history nor the completion.
    """

    def __init__(self, prompt_session_cls: Any, history_cls: Any,
                 seed: Sequence[str], key_bindings: Any = None,
                 completer: Any = None,
                 loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
        self._prompt_session_cls = prompt_session_cls
        self._history_cls = history_cls
        self._key_bindings = key_bindings
        self._completer = completer
        #: The REPL's loop, so waiting for a line RUNS it -- see _ask.
        self._loop = loop
        self._ansi: Optional[bool] = None
        self._style: Any = None
        self._bottom_toolbar: Optional[Callable[[], Any]] = None
        self._prompt_continuation: Optional[Callable[[int, int, int], Any]] = None
        # Same bindings as the main prompt: Ctrl-Z also gets a person out of a
        # fence they opened by accident.
        self._continuation = prompt_session_cls(
            history=history_cls(), key_bindings=key_bindings)
        #: Commands typed in this process; they never enter a session.
        self._commands: list[str] = []
        #: The reply the agent suggested with its last answer: shown in the empty line, Tab takes
        #: it (agent_config.reply_suggestion). The REPL clears it before a turn and sets it after one
        #: that answered; a cancelled turn leaves none, as the web chat does.
        self.suggestion: Optional[str] = None
        #: What was being typed when a turn ended, not sent yet: the next prompt opens with it.
        self.draft = ""
        self.reseed(seed)

    def configure_ui(
        self,
        *,
        ansi: bool = True,
        bottom_toolbar: Optional[Callable[[], Any]] = None,
        cont_prompt: str = "... ",
    ) -> None:
        """Apply terminal theme, live bottom toolbar and multi-line continuation gutter."""
        self._ansi = ansi
        self._style = _prompt_style() if ansi else None
        self._bottom_toolbar = bottom_toolbar if ansi else None

        def _cont(width: int, _line: int, wrap_count: int) -> Any:
            # Soft-wrapped single lines indent with spaces; only explicit newlines get the gutter.
            gutter = (" " * width) if wrap_count > 0 else cont_prompt
            return [("class:prompt.cont", gutter)] if ansi else gutter

        self._prompt_continuation = _cont
        self._apply_ui_to_sessions()

    def _apply_ui_to_sessions(self) -> None:
        color_depth: Any = None
        if self._ansi is False:
            from prompt_toolkit.output import ColorDepth
            color_depth = ColorDepth.DEPTH_1_BIT
        for session, is_main in ((self._session, True), (self._continuation, False)):
            if hasattr(session, "style"):
                session.style = self._style
            if hasattr(session, "color_depth") and self._ansi is not None:
                session.color_depth = color_depth
            if is_main:
                if hasattr(session, "bottom_toolbar"):
                    session.bottom_toolbar = self._bottom_toolbar
                if hasattr(session, "prompt_continuation"):
                    session.prompt_continuation = self._prompt_continuation
                if hasattr(session, "reserve_space_for_menu") and self._style is not None:
                    session.reserve_space_for_menu = 6

    def _suggestion_bindings(self) -> Any:
        """Tab or Right-arrow takes the suggestion into an empty default prompt buffer:
        gated on DEFAULT_BUFFER focus so Ctrl-R history search is never hijacked."""
        from prompt_toolkit.enums import DEFAULT_BUFFER
        from prompt_toolkit.filters import Condition, has_focus
        from prompt_toolkit.key_binding import KeyBindings

        bindings = KeyBindings()

        @Condition
        def offered() -> bool:
            buffer = getattr(self._session, "default_buffer", None)
            return bool(self.suggestion) and not getattr(buffer, "text", "")

        accept_filter = has_focus(DEFAULT_BUFFER) & offered

        @bindings.add("tab", filter=accept_filter)
        @bindings.add("right", filter=accept_filter)
        def _(event: Any) -> None:
            event.current_buffer.insert_text(self.suggestion or "")

        return bindings

    def reseed(self, seed: Sequence[str]) -> None:
        """Point the history at a different session's messages.

        A fresh prompt session: the editor's buffer builds its working lines
        from the history it was constructed with, and would still reach the old
        entries. Slash commands stay: they belong to the process, not to a
        session.
        """
        self._history = self._history_cls()
        for entry in [*seed, *self._commands]:
            self._history.append_string(entry)
        # Another session: the suggestion was for an answer in the one left.
        self.suggestion = None
        from prompt_toolkit.key_binding import merge_key_bindings

        self._session = self._prompt_session_cls(
            history=self._history,
            key_bindings=merge_key_bindings(
                [b for b in (self._key_bindings, self._suggestion_bindings()) if b is not None]),
            completer=self._completer)
        self._apply_ui_to_sessions()

    def remember(self, text: str) -> None:
        """Record a turn that never passed through the prompt."""
        stripped = (text or "").strip()
        if stripped:
            self._history.append_string(stripped)

    def remember_command(self, text: str) -> None:
        """Record that this line ran as a command, so a reseed keeps it."""
        stripped = (text or "").strip()
        if stripped and (not self._commands or self._commands[-1] != stripped):
            self._commands.append(stripped)

    def read(self, prompt: str) -> str:
        # Handed over as "" too: prompt_toolkit shows the last one until another replaces it.
        if self.suggestion:
            hint_text = f"{self.suggestion}   (Tab)"
            if self._ansi is False:
                placeholder: Any = hint_text
            else:
                cls = "class:placeholder" if self._style is not None else "fg:ansibrightblack"
                placeholder = [(cls, hint_text)]
        else:
            placeholder = ""
        draft, self.draft = self.draft, ""
        shown_prompt: Any = [("class:prompt", prompt)] if self._style is not None else prompt
        return self._ask(self._session, shown_prompt, placeholder=placeholder, default=draft)

    def read_continuation(self, prompt: str) -> str:
        shown_prompt: Any = [("class:prompt.cont", prompt)] if self._style is not None else prompt
        return self._ask(self._continuation, shown_prompt)

    def _ask(self, session: Any, prompt: str, **options: Any) -> str:
        """Wait for a line ON the REPL's event loop.

        ``PromptSession.prompt()`` starts a loop of its own and blocks this
        thread until Enter: a sub-agent running in the background would stand
        still between two turns, and never set the wake mark the prompt watches
        for. Without a loop (an editor built outside the REPL) it is called
        all the same.
        """
        if self._loop is None:
            return session.prompt(prompt, **options)
        return run_on(self._loop, session.prompt_async(prompt, **options))

    def typed_text(self) -> str:
        """What stands in the line being written -- wherever the focus is.

        Not ``app.current_buffer``: that one follows the focus, and during a
        Ctrl-R search it is the empty search line over a written message.
        """
        buffer = getattr(self._session, "default_buffer", None)
        return getattr(buffer, "text", "") or ""

    def app(self) -> Any:
        """The prompt_toolkit Application of the main prompt, or None. Asked for per use: ``reseed`` builds a new
        one."""
        return getattr(self._session, "app", None)


# Commands whose argument is the rest of the line, spaces and all (a path).
_WHOLE_LINE_ARGUMENT = ("attach", "export")


def _completion_word(line: str) -> str:
    """The part of *line* a Tab replaces.

    The last word, or for the commands that take one the whole path: split at
    a space, ``C:\\Program Fil`` would be continued with an entry of the
    current directory.
    """
    head, separator, payload = line.partition(" ")
    if separator and parse_chat_command(head)[0] in _WHOLE_LINE_ARGUMENT:
        return payload.lstrip()
    return line.rsplit(" ", 1)[-1]


#: What *suggest* answers: (value, hint), or (value, hint, spellings) for a
#: command reached by more than one name -- the value is what gets written,
#: the spellings are what the typed word is matched against.
Candidate = Union[tuple[str, str], tuple[str, str, Sequence[str]]]


def _build_completer(suggest: Callable[[str], Sequence[Candidate]]) -> Any:
    """A prompt_toolkit completer that asks *suggest* what fits the line.

    A command with aliases is one entry under its own name, found by any of
    its spellings (without case, as the parser reads command words): "/q"
    offers "/exit". Tab takes the first entry, so an exact spelling goes first
    ("/h" is /help, not /history), then the entries whose own name starts with
    the word, then those an alias reaches ("/res" is /resume, not /new with
    its alias /reset).

    Never raises: an exception thrown while completing takes the prompt down.
    Threaded: prompt_toolkit completes while the person types, and a path on
    an unreachable network share would freeze the prompt, Ctrl-C included.
    """
    from prompt_toolkit.completion import Completer, Completion, ThreadedCompleter

    class _ChatCompleter(Completer):  # type: ignore[misc]
        def get_completions(self, document: Any, complete_event: Any) -> Any:
            line = document.text_before_cursor
            if "\n" in line:
                return  # a pasted block is content, not a command
            if document.text_after_cursor.strip():
                # What is replaced ends at the cursor: in the middle of a word
                # "/res|ume abc" would become "/resumeume abc".
                return
            word = _completion_word(line)
            try:
                candidates = suggest(line)
            except Exception:
                logger.debug("Completion failed", exc_info=True)
                return
            lowered = word.lower()
            offered = []
            for candidate in candidates:
                value, hint = candidate[0], candidate[1]
                spellings = candidate[2] if len(candidate) > 2 else ()
                if spellings:
                    if not any(s.lower().startswith(lowered) for s in spellings):
                        continue
                    exact = any(s.lower() == lowered for s in spellings)
                    named = value.lower().startswith(lowered)
                elif value.startswith(word):
                    exact, named = value == word, True
                else:
                    continue
                offered.append(((not exact, not named), value, hint))
            for _rank, value, hint in sorted(offered, key=lambda o: o[0]):
                yield Completion(value, start_position=-len(word), display_meta=hint)

    return ThreadedCompleter(_ChatCompleter())


def _build_prompt_editor(
    seed: Sequence[str],
    suggest: Optional[Callable[[str], Sequence[Candidate]]] = None,
    loop: Optional[asyncio.AbstractEventLoop] = None,
) -> Optional[_PromptEditor]:
    """Line editing with an arrow-up history, or None to stay on input().

    prompt_toolkit drives the console on both platforms and raises the same
    KeyboardInterrupt and EOFError as input(). Stdlib readline would not do:
    see _posix_readline_fallback.
    """
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import InMemoryHistory
    except ImportError:
        logger.debug("prompt_toolkit missing; prompt falls back to input()")
        _posix_readline_fallback()
        return None
    try:
        return _PromptEditor(PromptSession, InMemoryHistory, seed,
                             key_bindings=_prompt_key_bindings(),
                             completer=_build_completer(suggest) if suggest else None,
                             loop=loop)
    except Exception:
        # No console to drive (MSYS, a stray pipe): input() still reads lines.
        logger.debug("Could not start prompt_toolkit", exc_info=True)
        _posix_readline_fallback()
        return None


def _skip_piped_bom() -> None:
    """Decode piped stdin as utf-8-sig, so a leading byte-order mark is dropped.

    Windows PowerShell 5.1 prefixes what it pipes into a native process with
    one, and ``'\\ufeff/compact'`` is no command but a billed message. Must run
    before the first read: a TextIOWrapper refuses a new encoding once it has
    decoded data. A pipe without the mark keeps its encoding (an ANSI file
    stays readable). ``errors`` is named because a new encoding resets it to
    strict.
    """
    stream: Any = sys.stdin
    try:
        # One peek: a producer that delivers the mark in pieces keeps its encoding.
        if stream.buffer.peek(len(codecs.BOM_UTF8))[:len(codecs.BOM_UTF8)] != codecs.BOM_UTF8:
            return
        stream.reconfigure(encoding="utf-8-sig", errors="replace")
    except Exception:
        logger.debug("Could not switch piped stdin to utf-8-sig", exc_info=True)


def _piped_reader() -> Callable[[str], str]:
    """``input()`` for a piped stdin: its first line drops a byte-order mark.

    There and not when the chat starts, because looking for the mark waits until
    the pipe delivers something -- the banner and a first task come before that.
    """
    looked = False

    def read(prompt: str) -> str:
        nonlocal looked
        print(prompt, end="", flush=True)
        if not looked:
            _skip_piped_bom()
            looked = True
        return input()

    return read


def _prompt_key_bindings() -> Any:
    """Prompt keybindings: Alt+Enter inserts a newline; Ctrl-Z on Windows undoes or exits on empty.

    On Windows, Ctrl-Z ends input on an empty line (as input() does) and undoes in a written one;
    unbound, prompt_toolkit inserts raw \\x1a, which survives .strip() and goes to the agent as a
    message. POSIX keeps the terminal's own SIGTSTP for Ctrl-Z.
    """
    from prompt_toolkit.enums import DEFAULT_BUFFER
    from prompt_toolkit.key_binding import KeyBindings

    bindings = KeyBindings()

    @bindings.add("escape", "enter")
    def _newline(event: Any) -> None:
        event.current_buffer.insert_text("\n")

    if os.name == "nt":
        @bindings.add("c-z", save_before=lambda event: False)
        def _(event: Any) -> None:
            # Not the focused buffer alone: in a Ctrl-R search that is the empty search line, over a written message.
            line = event.app.layout.get_buffer_by_name(DEFAULT_BUFFER) or event.current_buffer
            if line.text:
                event.current_buffer.undo()
            else:
                event.app.exit(exception=EOFError)

    return bindings


_FENCE = '"""'


def _read_input(prompt: str, cont_prompt: str = "... ", echo: bool = False,
                read_line: Optional[Callable[[str], str]] = None,
                read_cont: Optional[Callable[[str], str]] = None) -> str:
    """Read one message, which may span several lines.

    Typed line by line or piped, each line would be a turn of its own: a
    triple-quote fence around a block and a trailing backslash hold them
    together. ``read_line``/``read_cont`` are the editor's (_open_terminal in
    repl.py), None: input().
    """
    def _next() -> Optional[str]:
        try:
            line = (read_cont or read_line or input)(cont_prompt)
        except EOFError:
            return None
        if echo:
            print(line)
        return line

    first = (read_line or input)(prompt)
    if echo:
        print(first)

    if "\n" in first:
        # Already a whole message: a recalled multi-line entry, or a paste the
        # editor delivered in one piece. A fence or a trailing backslash in it
        # would open the continuation prompt and look like a hang.
        return first

    stripped = first.strip()
    if stripped.startswith(_FENCE):
        rest = stripped[len(_FENCE):]
        # Whole block on one line: \"\"\"text\"\"\"
        if rest.endswith(_FENCE) and len(rest) >= len(_FENCE):
            return rest[: -len(_FENCE)]
        lines = [rest] if rest else []
        while (line := _next()) is not None:
            if line.strip().endswith(_FENCE):
                head = line.strip()[: -len(_FENCE)]
                if head:
                    lines.append(head)
                break
            lines.append(line)
        return "\n".join(lines)

    if first.endswith("\\"):
        lines = [first[:-1]]
        while (line := _next()) is not None:
            if line.endswith("\\"):
                lines.append(line[:-1])
                continue
            lines.append(line)
            break
        return "\n".join(lines)

    return first


def _editor_command() -> list[str]:
    """What ``/edit`` starts, as argv.

    $VISUAL before $EDITOR, as every unix tool. The value is a command line
    ("code -w"), so it is split as a shell would.
    """
    import shlex

    raw = (os.environ.get("VISUAL") or os.environ.get("EDITOR") or "").strip()
    if not raw:
        return ["notepad"] if os.name == "nt" else ["vi"]
    if os.name != "nt":
        return shlex.split(raw)
    # Posix splitting eats the backslashes of a path, and the other one leaves
    # the quotes on the token: they come off here.
    return [token[1:-1] if len(token) > 1 and token[0] == token[-1] == '"'
            else token
            for token in shlex.split(raw, posix=False)]


def _editor_needs_a_terminal() -> bool:
    """Whether /edit has to refuse: an end that is not a terminal.

    The editor inherits this process's stdout. Redirected (``agent-cli chat >
    log.txt``) it would draw its screen into the file while reading keys from
    the tty: an invisible vim.
    """
    try:
        return not (sys.stdin.isatty() and sys.stdout.isatty())
    except Exception:
        return True


def _read_back(path: str) -> str:
    """What the editor saved, whatever it saves as: UTF-8, UTF-16 with its mark, else this machine's own encoding."""
    with open(path, "rb") as handle:
        data = handle.read()
    try:
        text = data.decode(text_encoding(data))
    except UnicodeDecodeError:
        text = data.decode(locale.getencoding(), errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def _holds_new_text(path: str, seed: str) -> bool:
    """Whether the file of an editor that did not end well holds something its person wrote."""
    try:
        return _read_back(path) not in ("", seed.strip())
    except OSError:
        return os.path.exists(path)


@contextmanager
def _ctrl_c_is_the_editors() -> Iterator[None]:
    """While the editor is open a Ctrl-C is not the chat's.

    The chat would prompt again beside the open editor and take its file away. A handler that does nothing, not
    SIG_IGN: that one the editor would inherit.
    """
    if threading.current_thread() is not threading.main_thread():
        yield   # only the main thread may set a handler, and only it gets the KeyboardInterrupt
        return
    before = signal.signal(signal.SIGINT, lambda signum, frame: None)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, signal.default_int_handler if before is None else before)


def _compose_in_editor(seed: str = "",
                       loop: Optional[asyncio.AbstractEventLoop] = None) -> Optional[str]:
    """Write the next message in $EDITOR.

    Returns the text, "" for an empty file, and None when the editor could not
    run or the person backed out, which it has printed. The file goes once its
    text is handed over; text that is not is kept, and its file named.
    """
    command = _editor_command()
    fd, path = tempfile.mkstemp(prefix="agent-chat-", suffix=".md")
    handed_over = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(seed)
        argv = [*command, path]
        print(f"(waiting for {argv[0]}: save and close the file to go on)", flush=True)
        try:
            # No capture: a console editor draws into the terminal it inherits.
            # In an executor, for the same reason the prompt runs on the loop
            # (_PromptEditor._ask): background work goes on while they write.
            with _ctrl_c_is_the_editors():
                if loop is None:
                    subprocess.run(argv, check=True)
                else:
                    run_on(loop, loop.run_in_executor(
                        None, lambda: subprocess.run(argv, check=True)))
        except FileNotFoundError:
            print(f"No editor: {argv[0]!r} was not found. "
                  "Set $EDITOR to the one you use.")
            return None
        except subprocess.CalledProcessError as e:
            # `vi` ends non-zero when the person aborted.
            print(f"{argv[0]} ended with {e.returncode} -- nothing sent.")
            return None
        text = _read_back(path)
        handed_over = True
        return text
    except OSError as e:
        display._say(f"Could not compose the message: {e}")
        return None
    finally:
        if not handed_over and _holds_new_text(path, seed):
            display._say(f"What you wrote is kept in {path}")
        else:
            try:
                os.unlink(path)
            except OSError:
                logger.debug("Could not remove %s", path, exc_info=True)


def _on_edit(repl: _Repl, payload: str) -> Optional[str]:
    """`/edit [text]`: the next message, written in $EDITOR. Returns it, or None."""
    if _editor_needs_a_terminal():
        print("/edit needs a terminal at both ends -- the "
              "editor would draw its screen into the "
              "redirect. Use \"\"\" for a multi-line message.")
        return None
    composed = _compose_in_editor(payload, loop=repl.loop)
    if composed is None:
        return None            # _compose_in_editor said why
    if not composed:
        print("Empty -- nothing sent.")
        return None
    task = composed
    # It never passed the prompt, and arrow-up shall find it.
    if repl.editor:
        repl.editor.remember(task)
    print(f"{repl.prompt}{_one_line(task, 200)}")
    return task
