"""The chat's terminal display: the live region and the column arithmetic under it.

ChatRenderer is the front panel's display style in the terminal: one line per
operation, keyed like the WebUI (request_id or server), rewritten in place.
Thinking tokens become a live counter line rather than a token flood. All of
it is cursor arithmetic; nothing here knows about sessions, commands or the
agent.
"""
from __future__ import annotations

import logging
import shutil
import sys
import time
from contextlib import contextmanager
from typing import Any, Iterator, Optional, TextIO

from ...utils.text import cut_to_width, display_width, printable
from ..common import reassert_vt

logger = logging.getLogger(__name__)

# Line identity for the thinking counter -- never collides with request_ids.
_THINKING_KEY = "__thinking__"
# Repaint throttle for the counter line.
_PAINT_INTERVAL_S = 0.1

_UNICODE_SYMBOLS = {"run": "▸", "ok": "✓", "err": "✗", "think": "✻", "cut": "…",
                    "sep": " · ", "up": "↑", "down": "↓"}
_ASCII_SYMBOLS = {"run": ">", "ok": "+", "err": "x", "think": "*", "cut": "...",
                  "sep": ", ", "up": "in ", "down": "out "}
_UNICODE_THINK_FRAMES = ("✳", "✢", "✶", "✻")
_ASCII_THINK_FRAMES = ("|", "/", "-", "\\")


def _pick_symbols(out: TextIO) -> dict[str, str]:
    """Unicode symbols where the stream can encode them, ASCII otherwise."""
    encoding = getattr(out, "encoding", None) or "utf-8"
    try:
        "".join(_UNICODE_SYMBOLS.values()).encode(encoding)
        return _UNICODE_SYMBOLS
    except (UnicodeEncodeError, LookupError):
        return _ASCII_SYMBOLS


def _say(text: str, *, error: bool = False) -> None:
    """Print a message with words from elsewhere in it, an error's or a file's name: the terminal shows them and does
    nothing they say."""
    print(printable(text, multiline=True), file=sys.stderr if error else sys.stdout)


class ChatRenderer:
    """Live per-operation status display for the chat REPL.

    ANSI mode keeps a live region at the bottom of the output: every operation
    key owns one line in it, and an update moves the cursor up to that line and
    rewrites it in place. The cursor always rests at the start of the line below
    the region. commit() ends the region (its lines stay as printed), and a
    fresh one grows afterwards.

    Non-ANSI mode writes chronological lines, for a pipe or a dumb terminal.
    """

    def __init__(self, ansi: bool, out: Optional[TextIO] = None,
                 width_override: Optional[int] = None,
                 height_override: Optional[int] = None) -> None:
        self.ansi = ansi
        self.out = out if out is not None else sys.stdout
        self.sym = _pick_symbols(self.out)
        self._width_override = width_override
        self._height_override = height_override
        # Live region state: key -> absolute line index since region start.
        self._lines: dict[str, int] = {}
        self._total = 0
        # Width the region's lines were laid out at. A resize reflows them, and
        # the recorded offsets no longer match physical lines: the region ends.
        self._region_width: Optional[int] = None
        self._thinking_active = False
        self._thinking_tokens = 0
        self._thinking_t0 = 0.0
        self._thinking_frame = 0
        self._last_paint = 0.0
        # What the person is typing, shown on the cursor's resting line while a
        # turn runs. It carries no newline, so it never enters _total/_lines.
        self._input_row: Optional[str] = None

    def _width(self) -> int:
        if self._width_override:
            return self._width_override
        try:
            return max(shutil.get_terminal_size().columns, 20)
        except Exception:
            return 100

    def _fit(self, text: str, indent: str = "") -> str:
        """*text* on a single line, folded and without control sequences, capped to the terminal width.

        A wrapped line would break the rewrite in place: the cursor returns to
        the start of the last physical line. Colour goes around the capped
        string, so none of its sequences is cut.
        """
        single = indent + printable(text)
        limit = self._width() - 1
        if display_width(single) <= limit:
            return single
        cut = self.sym["cut"]
        return cut_to_width(single, max(limit - display_width(cut), 1)) + cut

    def _colored(self, text: str, color: Optional[str]) -> str:
        # Not colorize(): that one asks the global color_mode, and the REPL
        # decided this renderer's ansi flag once.
        if color and self.ansi:
            return f"\x1b[{color}m{text}\x1b[0m"
        return text

    def _usable_height(self) -> int:
        """How far up the cursor may travel and still hit its line, with a margin of two rows.

        ``ESC[nA`` clips at the top edge of the viewport: the rewrite of a line
        that scrolled out would land on another one.
        """
        if self._height_override:
            return self._height_override
        try:
            return max(shutil.get_terminal_size().lines - 2, 4)
        except Exception:
            return 20

    def _paint(self, key: str, text: str) -> None:
        """Write `text` onto `key`'s line in the live region.

        A new key, or one whose line scrolled out of reach, gets a new line at
        the bottom.
        """
        if not self.ansi:
            self._write_plain(text)
            return
        with self._region_write():
            offset = self._total - self._lines[key] if key in self._lines else None
            if offset is not None and offset <= self._usable_height():
                self.out.write(f"\x1b[{offset}A\r\x1b[K{text}\x1b[{offset}B\r")
            else:
                self._lines[key] = self._total
                self._total += 1
                self.out.write(text + "\n")

    def _write_plain(self, text: str) -> None:
        """Non-ANSI output: the line as it comes, chronologically."""
        self.out.write(text + "\n")
        self.out.flush()

    @contextmanager
    def _region_write(self) -> Iterator[None]:
        """Around every write into the live region (_paint, println): the input row is taken off and drawn again."""
        # A subprocess of a tool may have reset the console's VT flag (MSYS
        # bash does, on every start): escapes would show as text.
        reassert_vt()
        self._check_resize()
        self._erase_input_row()
        yield
        self._draw_input_row()
        self.out.flush()

    def set_input_row(self, text: Optional[str]) -> None:
        """Show (or clear with None) the live input line below the region."""
        if not self.ansi:
            return
        self._erase_input_row()
        self._input_row = text
        self._draw_input_row()
        self.out.flush()

    def _erase_input_row(self) -> None:
        """Blank the resting line so a region write starts from a clean row."""
        if self.ansi and self._input_row is not None:
            self.out.write("\r\x1b[K")

    def _draw_input_row(self) -> None:
        """Redraw the input line without a newline: it must not become a row."""
        if self.ansi and self._input_row is not None:
            self.out.write(self._colored(self._fit_the_end(self._input_row), "36"))

    def _fit_the_end(self, text: str) -> str:
        """The input line on one physical line -- a soft wrap would add one the region does not count -- with its
        end in it: the first word, which is the prompt mark, and as much of what was typed last as fits."""
        row = self._fit(text)
        if row == text:
            return row
        mark, _, typed = text.expandtabs(4).partition(" ")
        head = f"{mark} {self.sym['cut']}"
        room = max(self._width() - 1 - display_width(head), 1)
        return row if display_width(typed) <= room else head + cut_to_width(typed[::-1], room)[::-1]

    def _check_resize(self) -> None:
        """End the region when the terminal width changed under us."""
        width = self._width()
        if self._region_width is None:
            self._region_width = width
        elif width != self._region_width:
            self._commit_region()
            self._region_width = width

    def _commit_region(self) -> None:
        """Freeze the live region: lines stay as printed, tracking resets."""
        self._lines.clear()
        self._total = 0
        self._region_width = None

    def commit(self) -> None:
        """End the live region before output that bypasses this renderer: the offsets would not count it."""
        self._commit_region()

    def println(self, text: str = "", color: Optional[str] = None) -> None:
        """Print text inside the region, as lines no key owns; the rows above keep updating.

        Hard-wrapped, so that every physical line is counted in the offsets.
        Escapes in the text go: it is a model's or a tool's, and one that moves
        the cursor rewrites what stands above, an approval question too.
        """
        text = printable(text, multiline=True)
        if not self.ansi:
            self._write_plain(text)
            return
        with self._region_write():
            width = max(self._width() - 1, 10)
            for logical in text.splitlines() or [""]:
                for chunk in self._wrap(logical.expandtabs(4), width):
                    self.out.write(self._colored(chunk, color) if chunk else "")
                    self.out.write("\n")
                    self._total += 1

    @staticmethod
    def _wrap(line: str, width: int) -> list[str]:
        """Break `line` into chunks of at most `width` columns, on words, each with the line's indent.

        Not textwrap: it counts code points, and a CJK line would come back too
        wide and wrap again in the terminal.
        """
        if not line:
            return [""]
        body = line.lstrip(" ")
        indent = line[: len(line) - len(body)]
        if not body:
            return [line]
        if indent:
            inner = max(width - display_width(indent), 8)
            return [indent + chunk for chunk in ChatRenderer._wrap(body, inner)]
        chunks: list[str] = []
        current = ""
        used = 0
        for word in line.split(" "):
            piece = word if not current else " " + word
            if current and used + display_width(piece) > width:
                chunks.append(current)
                current, used, piece = "", 0, word
            # A single word wider than the line still has to be split.
            while display_width(piece) > width:
                head = cut_to_width(piece, width)
                chunks.append(head)
                piece = piece[len(head):]
            current += piece
            used += display_width(piece)
        if current or not chunks:
            chunks.append(current)
        return chunks

    def close(self) -> None:
        """End of turn: nothing may stay live or half-counted."""
        if self._thinking_active:
            self.thinking_done()
        if self.ansi and self._input_row is not None:
            self._erase_input_row()
            self._input_row = None
            self.out.flush()
        self._commit_region()

    def handle_status(self, event: Any) -> None:
        """Render a StatusEvent (duck-typed: phase/server/message/...)."""
        try:
            phase = event.phase.value if hasattr(event.phase, "value") else str(event.phase)
            server = str(event.server)
            message = str(event.message or "")
            key = getattr(event, "request_id", None) or server
            depth = getattr(event, "depth_level", 0) or 0
            level = getattr(event, "level", "info")
        except Exception:
            logger.debug("Malformed status event: %r", event, exc_info=True)
            return

        indent = "  " * min(depth, 4)

        if phase in ("start", "progress"):
            line = self._fit(f"{self.sym['run']} {server}: {message}", indent)
            self._paint(key, self._colored(line, "36"))
        elif phase == "end":
            line = self._fit(f"{self.sym['ok']} {server}: {message}", indent)
            if level == "warning":
                line = self._colored(line, "33")
            else:
                line = line.replace(self.sym["ok"], self._colored(self.sym["ok"], "32"), 1)
            self._paint(key, line)
        elif phase == "error":
            line = self._fit(f"{self.sym['err']} {server}: {message}", indent)
            self._paint(key, self._colored(line, "31"))
        # Unknown phases are dropped on purpose: display-only surface.

    def error_line(self, text: str) -> None:
        """Errors print in full, wrapped: what the person needs to act on (provider response, URL) often
        stands at the end of them."""
        for logical in str(text).splitlines() or [""]:
            self.println(logical, color="31")

    def thinking_delta(self) -> None:
        """One streamed delta arrived (~1 token on streaming providers)."""
        now = time.monotonic()
        if not self._thinking_active:
            self._thinking_active = True
            self._thinking_tokens = 0
            self._thinking_t0 = now
            self._thinking_frame = 0
            self._last_paint = 0.0
        self._thinking_tokens += 1
        if self.ansi and (now - self._last_paint) >= _PAINT_INTERVAL_S:
            self._paint_thinking(final=False)
            self._last_paint = now

    def thinking_tick(self) -> None:
        """Heartbeat: refresh the elapsed seconds while nothing streams."""
        if self._thinking_active and self.ansi:
            self._paint_thinking(final=False)

    def thinking_done(self) -> None:
        if not self._thinking_active:
            return
        self._paint_thinking(final=True)
        self._thinking_active = False
        # Unbound: the next thinking block gets a line of its own.
        self._lines.pop(_THINKING_KEY, None)

    def _paint_thinking(self, final: bool) -> None:
        secs = int(time.monotonic() - self._thinking_t0)
        if final:
            glyph = self.sym["think"]
            label = "Thought"
        else:
            frames = _UNICODE_THINK_FRAMES if self.sym is _UNICODE_SYMBOLS else _ASCII_THINK_FRAMES
            glyph = frames[self._thinking_frame % len(frames)]
            self._thinking_frame += 1
            label = "Thinking" + self.sym["cut"]
        text = self._fit(
            f"{glyph} {label} "
            f"(~{self._thinking_tokens} tokens{self.sym['sep']}{secs}s)"
        )
        self._paint(_THINKING_KEY, self._colored(text, "90"))

    def narration(self, text: str) -> None:
        """Intermediate assistant text between tool calls, dimmed."""
        cleaned = text.strip()
        if not cleaned:
            return
        for raw_line in cleaned.splitlines():
            self.println(raw_line, color="90" if raw_line.strip() else None)


def _silence_stdout_logging() -> list[tuple[Any, int]]:
    """Mute console log handlers writing to stdout, remembering their levels.

    Their lines land in the live region's stream without being counted, and
    every later rewrite would hit a foreign line. File handlers keep logging.
    """
    silenced: list[tuple[Any, int]] = []
    for handler in list(logging.getLogger().handlers):
        if isinstance(handler, logging.FileHandler):
            continue
        if not isinstance(handler, logging.StreamHandler):
            continue
        if getattr(handler, "stream", None) not in (sys.stdout, sys.stderr):
            continue
        silenced.append((handler, handler.level))
        handler.setLevel(logging.CRITICAL + 1)
    return silenced


def _restore_logging(silenced: list[tuple[Any, int]]) -> None:
    for handler, level in silenced:
        try:
            handler.setLevel(level)
        except Exception:
            logger.debug("Could not restore log handler level", exc_info=True)
