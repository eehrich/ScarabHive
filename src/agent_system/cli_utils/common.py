"""What agent-cli, its chat and agent-run print with: colour and the Windows console modes, status lines, times,
errors, an agent's answer."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
from contextlib import asynccontextmanager, suppress
from functools import lru_cache
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Optional

from ..utils.text import printable
from ..utils.timeutil import parse_iso_utc

logger = logging.getLogger(__name__)

# STD_OUTPUT_HANDLE / ENABLE_VIRTUAL_TERMINAL_PROCESSING (Windows console API)
_STD_OUTPUT_HANDLE = -11
_STD_INPUT_HANDLE = -10
_ENABLE_VT_PROCESSING = 0x0004
# Module-level so tests can flip the platform without patching os.name globally
_IS_WINDOWS = os.name == "nt"


@lru_cache(maxsize=1)
def _enable_windows_vt() -> bool:
    """Switch ANSI processing on for the attached Windows console, once.

    Only the SetConsoleMode side effect is cached, not the decision: that re-reads sys.stdout, which colorama
    replaces.
    """
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(_STD_OUTPUT_HANDLE)
        if not handle or handle == ctypes.c_void_p(-1).value:
            return False
        mode = ctypes.c_ulong()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        if mode.value & _ENABLE_VT_PROCESSING:
            return True
        return bool(kernel32.SetConsoleMode(handle, mode.value | _ENABLE_VT_PROCESSING))
    except Exception as e:
        logger.debug(f"Could not enable ANSI processing on this console: {e}")
        return False


def reassert_vt() -> None:
    """Re-enable VT processing if a child process switched it off.

    Console modes belong to the console, not to the process: a spawned shell (cmd.exe, MSYS bash) resets them, and
    whoever paints ANSI after a subprocess ran would print the escapes literally. So this is not cached.
    """
    if not _IS_WINDOWS:
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(_STD_OUTPUT_HANDLE)
        if not handle or handle == ctypes.c_void_p(-1).value:
            return
        mode = ctypes.c_ulong()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return
        if not (mode.value & _ENABLE_VT_PROCESSING):
            kernel32.SetConsoleMode(handle, mode.value | _ENABLE_VT_PROCESSING)
    except Exception as e:
        logger.debug(f"Could not re-assert ANSI processing: {e}")


def snapshot_console_input_mode() -> int | None:
    """The console's input mode while it is known to be good, for restore_console_input_mode before each prompt.

    A child shell can leave line input, echo and processed Ctrl-C switched off: Enter and Backspace stop working at
    the prompt, and Ctrl-C arrives as a character instead of a signal.
    """
    if not _IS_WINDOWS:
        return None
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(_STD_INPUT_HANDLE)
        if not handle or handle == ctypes.c_void_p(-1).value:
            return None
        mode = ctypes.c_ulong()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return None
        return int(mode.value)
    except Exception as e:
        logger.debug(f"Could not snapshot console input mode: {e}")
        return None


def restore_console_input_mode(mode: int | None) -> None:
    """Put the console input mode back to its snapshot (no-op for None)."""
    if mode is None or not _IS_WINDOWS:
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetStdHandle(_STD_INPUT_HANDLE)
        if not handle or handle == ctypes.c_void_p(-1).value:
            return
        current = ctypes.c_ulong()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(current)):
            return
        if current.value != mode:
            kernel32.SetConsoleMode(handle, mode)
    except Exception as e:
        logger.debug(f"Could not restore console input mode: {e}")


def ansi_capable_stdout() -> bool:
    """Whether stdout can render ANSI -- switching it on if it can.

    isatty() alone is not enough on Windows: a console prints escape sequences literally until
    ENABLE_VIRTUAL_TERMINAL_PROCESSING is set on it.
    """
    try:
        if not sys.stdout.isatty():
            return False
    except Exception as e:
        logger.debug(f"Failed to check if stdout is a TTY: {e}")
        return False

    if not _IS_WINDOWS:
        return True
    return _enable_windows_vt()


def dumb_terminal() -> bool:
    """Whether TERM says the terminal shows no escape codes (as Rich reads it)."""
    return os.environ.get("TERM", "").lower() in ("dumb", "unknown")


#: --color of this process (set_color_mode).
color_mode: str = "auto"


def set_color_mode(mode: str) -> None:
    """How this process prints: ``auto`` (ANSI where a terminal renders it, else plain), ``always``/``ansi``,
    ``never``/``text`` or ``html``."""
    global color_mode
    color_mode = mode


def apply_colour_flags(no_color: bool, color: str) -> None:
    """--color and --no-color for this process; an old Windows console draws ANSI codes only through colorama."""
    set_color_mode("never" if no_color else color)
    if _IS_WINDOWS and color_mode != "never" and sys.stdout is not None and sys.stdout.isatty():
        import colorama
        colorama.init()


def get_output_format() -> str:
    """What color_mode comes to on this stdout: 'ansi', 'html', 'text' or 'markdown'."""
    mode = color_mode
    if mode == "always":
        mode = "ansi"
    elif mode == "never":
        mode = "text"
    
    if mode in ("ansi", "html", "text", "markdown"):
        return mode
    
    # ANSI only where it renders as colour, and not under NO_COLOR (no-color.org) or on a dumb terminal; an explicit
    # --color wins over both.
    if mode == "auto":
        if os.environ.get("NO_COLOR") or dumb_terminal():
            return "text"
        capable = ansi_capable_stdout()  # first: it is what turns VT processing on in a Windows console
        return "ansi" if capable or os.environ.get("FORCE_COLOR") else "text"
    
    return "text"


def supports_color(stream: Any = None) -> bool:
    """Whether ANSI codes belong on *stream* (default: stdout), as --color says. Automatically, another stream
    than stdout takes them only on a terminal of its own: ``2> log`` beside a coloured terminal stays plain."""
    if get_output_format() != "ansi":
        return False
    if stream is None or color_mode != "auto" or os.environ.get("FORCE_COLOR"):
        return True
    try:
        return bool(stream.isatty())
    except Exception:
        return False


def colorize(text: str, color_code: str, stream: Any = None) -> str:
    """*text* in the ANSI colour *color_code* ('31' red, '32' green) where *stream* takes one (supports_color)."""
    if not supports_color(stream):
        return text
    return f"\x1b[{color_code}m{text}\x1b[0m"


_PHASE_COLOURS = {"start": "36", "progress": "94", "end": "32", "error": "31"}


def stream_supports_unicode(stream: Any = None, sample: str = "─│✓✗▸…·●") -> bool:
    """Whether *stream* (default: stdout) can encode *sample* without falling back to ASCII."""
    target = sys.stdout if stream is None else stream
    encoding = getattr(target, "encoding", None) or "utf-8"
    try:
        sample.encode(encoding)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def format_status_event(event: Any, stream: Any = None) -> str:
    """One status event as a line for *stream*: an error red, a warning yellow, else its phase in colour."""
    phase = printable(event.phase.value if hasattr(event.phase, "value") else str(event.phase))
    text = printable(f"{event.server}: {event.message}")
    level = getattr(event, "level", None)
    if phase == "error" or level == "error":
        return colorize(f"[{phase}] {text}", "31", stream)
    if level == "warning":
        return colorize(f"[{phase}] {text}", "33", stream)
    return f"[{colorize(phase, _PHASE_COLOURS.get(phase, '94'), stream)}] {text}"


@asynccontextmanager
async def status_lines(show: bool, write: Callable[[Any], None]) -> AsyncIterator[None]:
    """While the block runs, *write* gets every event of the status bus as it comes, the ones published
    just before its end included. Nothing without *show*."""
    if not show:
        yield
        return
    from ..tools.status import status_bus

    queue = await status_bus.subscribe()

    def write_one(event: Any) -> None:
        try:
            write(event)
        except Exception:   # a line that cannot be drawn ends neither the run nor the lines after it
            logger.debug("Failed to write a status line", exc_info=True)

    async def follow() -> None:
        while True:
            write_one(await queue.get())

    follower = asyncio.create_task(follow())
    try:
        yield
    finally:
        follower.cancel()
        status_bus.unsubscribe(queue)
        while not queue.empty():
            write_one(queue.get_nowait())
        await asyncio.gather(follower, return_exceptions=True)


def local_time(value: Any, pattern: str = "%Y-%m-%d %H:%M") -> str:
    """A stored time (a string or a datetime, UTC unless it names its zone) on this machine's clock; what is no
    time comes back as it stands."""
    moment = parse_iso_utc(value)
    with suppress(OSError, ValueError, OverflowError):   # Windows has no local time before 1970 or after 3000
        if moment is not None:
            return moment.astimezone().strftime(pattern)
    return str(value or "")[:16].replace("T", " ")


def format_error(message: str) -> str:
    """*message* as the error line for stderr, red where stderr takes colour."""
    message = printable(message, multiline=True)
    if not message.lower().startswith("error"):
        message = f"ERROR: {message}"
    return colorize(message, "31", sys.stderr)


_LINE_BREAK_TAG = re.compile(r"<br\s*/?>", re.IGNORECASE)
_URL_SCHEME = re.compile(r"([a-z][a-z0-9+.-]*):", re.IGNORECASE)

# Restrained ANSI-native Markdown styles: legible on both dark and light terminals,
# without Rich's centered H1 box or solid-black inline-code rectangles.
_MARKDOWN_THEME_STYLES = {
    "markdown.h1": "bold cyan underline",
    "markdown.h2": "bold cyan",
    "markdown.h3": "bold",
    "markdown.h4": "bold dim",
    "markdown.code": "bold cyan",
    "markdown.code_block": "default",
    "markdown.block_quote": "dim italic",
    "markdown.hr": "dim",
    "markdown.link": "cyan underline",
    "markdown.link_url": "dim cyan",
    "markdown.item.bullet": "cyan",
    "markdown.item.number": "cyan",
}


def render_with_rich(markdown_content: str, code_theme: str = "ansi_dark") -> None:
    """Render markdown content with Rich Console (for ANSI terminal display)."""
    try:
        from markdown_it import MarkdownIt
        from rich.console import Console
        from rich.markdown import CodeBlock, Heading, Markdown as RichMarkdown
        from rich.syntax import Syntax
        from rich.theme import Theme

        class _LeftHeading(Heading):
            # Override __rich_console__ directly (rather than only LEVEL_ALIGN) so H1 stays
            # left-aligned and unboxed on both Rich 13.x and Rich 14.x.
            def __rich_console__(self, console_obj: Any, options: Any) -> Any:
                text = self.text.copy()
                text.justify = "left"
                yield text

        class _TerminalCodeBlock(CodeBlock):
            def __rich_console__(self, console_obj: Any, options: Any) -> Any:
                code = str(self.text).rstrip()
                kwargs: dict[str, Any] = {"theme": self.theme, "word_wrap": True, "padding": (0, 2)}
                if self.theme in ("ansi_dark", "ansi_light"):
                    kwargs["background_color"] = "default"
                yield Syntax(code, self.lexer_name, **kwargs)

        class _TerminalMarkdown(RichMarkdown):
            elements = {
                **RichMarkdown.elements,
                "heading_open": _LeftHeading,
                "fence": _TerminalCodeBlock,
                "code_block": _TerminalCodeBlock,
            }

        # Only show_answer calls this, when --color asks for colours (auto: on a terminal, VT switched on):
        # ANSI codes then, into a pipe on Windows too (Rich would take the console API there, which a pipe
        # ignores) and under NO_COLOR or TERM=dumb, which only the automatic choice honours (get_output_format).
        # Under TERM=dumb Rich would detect no colours at all.
        console = Console(force_terminal=True, legacy_windows=False, no_color=False,
                          color_system="standard" if dumb_terminal() else "auto",
                          theme=Theme(_MARKDOWN_THEME_STYLES))
        # A dumb terminal shows a link's OSC 8 escape as junk: "text (url)" there.
        dumb = dumb_terminal()
        md = _TerminalMarkdown(markdown_content, code_theme=code_theme, hyperlinks=not dumb)
        # As the chat shows it: a single line break stays one, the model meant it (Rich joins the lines);
        # <br> is one too (a table cell's only line break); other HTML is text -- Rich drops it, and with it
        # "--agent <name>" or "List<T>". Rich's own parser without block HTML and images, which the chat has
        # none of: a line that starts with a tag stays a paragraph, its tags reach the loop below, and an
        # image is "!" and its link. Links as the chat allows them (a terminal's are clickable too): http(s),
        # mailto or relative; any other stays text.
        parser = MarkdownIt().enable("strikethrough").enable("table").disable(["html_block", "image"])
        parser.validateLink = lambda url: (not (scheme := _URL_SCHEME.match(url))
                                           or scheme[1].lower() in ("http", "https", "mailto"))
        md.parsed = parser.parse(markdown_content)
        on_terminal = sys.stdout.isatty()
        for token in md.parsed:
            children = token.children or []
            for i, child in enumerate(children):
                if on_terminal:  # an entity ("&#8238;") is the character it names only now
                    child.content = printable(child.content, multiline=True)
                if child.type == "softbreak":
                    child.type = "hardbreak"
                elif child.type == "html_inline":
                    child.type = "hardbreak" if _LINE_BREAK_TAG.fullmatch(child.content) else "text"
                elif (dumb and child.type == "link_open" and child.markup == "autolink"
                      and children[i + 1].content == child.attrs["href"]):  # its text is its url: once
                    for mark in (child, children[i + 2]):
                        mark.type, mark.content = "text", ""
                elif child.type == "link_open" and (local := _handed_over_file(child.attrs.get("href", ""))):
                    child.attrs["href"] = local.resolve().as_uri()  # a file an agent handed over: open it here
            # A <br> that ends a paragraph or a cell, behind closing marks too, draws no line in the chat.
            end = len(children)
            while end and (children[end - 1].type.endswith("_close")
                           or children[end - 1].type == "text" and not children[end - 1].content):
                end -= 1
            if end and children[end - 1].type == "hardbreak":
                del children[end - 1]
        console.print(md)
    except ImportError:
        print(markdown_content)
    except Exception as e:
        logger.warning(f"Failed to render with Rich: {e}")
        print(markdown_content)


def _handed_over_file(href: str) -> Optional[Path]:
    """The local file behind a handed-over file's address (/api/sessions/<id>/files/<name>), which the chat shows
    as the picture: in the terminal its link opens the file itself."""
    from agent_system.services import session_files
    if not session_files.URL_PATTERN.match(href):
        return None
    return session_files.find_by_url(session_files.default_root(), href)


def _is_json(text: str) -> bool:
    """A structured answer, or one a prompt asked to be JSON: Markdown drawing would join its lines."""
    stripped = text.strip()
    if stripped[:1] not in ("{", "["):
        return False
    try:
        json.loads(stripped)
    except ValueError:
        return False
    return True


def show_answer(text: str) -> None:
    """An agent's answer on stdout, as --color asks: its Markdown drawn with colours where they show
    (a terminal), HTML for ``--color html``, and the text as the model wrote it otherwise -- into a pipe,
    a file, under NO_COLOR or TERM=dumb. JSON is always printed as it is. A terminal shows the text and does
    nothing it says: an escape in it would clear the screen or write the clipboard."""
    on_terminal = sys.stdout.isatty()
    if on_terminal:
        text = printable(text, multiline=True)
    output_format = get_output_format()
    if _is_json(text) or output_format not in ("ansi", "html"):
        print(text, flush=True)
        return
    from agent_system.utils.markdown_render import extract_markdown_content, markdown_to_html
    try:
        if output_format == "html":
            html = markdown_to_html(text) or text
            print(printable(html, multiline=True) if on_terminal else html, flush=True)
        else:
            render_with_rich(extract_markdown_content(text))
    except Exception:
        logger.debug("Drawing the answer failed, printing it as it is", exc_info=True)
        print(text, flush=True)


def print_agent_response(text: str) -> None:
    """An agent's answer between rules, for agent-run (see show_answer)."""
    if supports_color():
        import shutil
        width = min(max(shutil.get_terminal_size((80, 20)).columns - 1, 20), 72)
        dash = "─" if stream_supports_unicode(sample="─") else "-"
        rule = colorize(dash * width, "90")
        print(f"\n{rule}")
        print(colorize("AGENT RESPONSE:", "1;36"))
        print(rule)
        show_answer(text)
        print(rule)
        return
    print("\n" + "=" * 50)
    print("AGENT RESPONSE:")
    print("=" * 50)
    show_answer(text)
    print("=" * 50)
