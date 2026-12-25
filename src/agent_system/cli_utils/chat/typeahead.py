"""What the person types while a turn runs.

The prompt is gone while the agent works, the keyboard is not: _KeyReader
reads keys without blocking (msvcrt on Windows, cbreak and select() on
POSIX), _poll_typed_input shows the line being typed below the live region
and hands every finished one to the running agent -- or to the question the
run asked -- and _stop_typing gives the terminal back on every way out of the
turn and hands on a half-typed line, which goes on at the next prompt.
"""
from __future__ import annotations

import asyncio
import codecs
import logging
import os
import sys
from typing import TYPE_CHECKING, Optional

from agent_system.chat_commands import resolve as resolve_chat_input

from ...llm.text_sanitizer import whole_characters
from ..event_loop import run_on

if TYPE_CHECKING:
    from .context import _ChatContext
    from .display import ChatRenderer

logger = logging.getLogger(__name__)


# Key polling cadence while a turn runs.
_KEY_POLL_S = 0.05

#: What the C runtime's getwch() hands out after "\xe0" for an arrow or function key. "\xe0" is the letter "à" too:
#: with nothing behind it, or with anything else, it was typed.
_KEY_CODES = frozenset("GHIKMOPQRSstuvw") | frozenset(map(chr, (*range(0x85, 0x8E), *range(0x91, 0x94))))


class _KeyReader:
    """Non-blocking keyboard reader for the duration of one turn.

    Windows uses msvcrt, which leaves the console mode alone: every child shell
    a tool spawns resets that mode (common.reassert_vt), and a reader that
    needs one would lose it mid-turn. POSIX uses select() on stdin, which needs
    cbreak and noecho to deliver keys before Enter; close() puts the terminal
    back. Any failure disables the reader, not the turn.
    """

    def __init__(self, active: bool = True) -> None:
        self.buffer = ""
        self.enabled = False
        self._saved_attrs = None
        self._fd = None
        # One decoder across reads: a long paste splits a multi-byte character
        # between two of them.
        self._decoder = codecs.getincrementaldecoder(
            getattr(sys.stdin, "encoding", None) or "utf-8")(errors="replace")
        if not active:
            return
        try:
            if not sys.stdin.isatty():
                return  # piped input: kbhit never sees it, select would lie
        except Exception:
            return
        try:
            if os.name == "nt":
                import msvcrt  # noqa: F401
                self.enabled = True
            else:
                import termios
                import tty
                self._fd = sys.stdin.fileno()
                # POSIX-only; mypy runs against the Windows stubs of these.
                self._saved_attrs = termios.tcgetattr(self._fd)  # type: ignore[attr-defined]
                # Not its default TCSAFLUSH: that throws away what was typed since the prompt.
                tty.setcbreak(self._fd, termios.TCSADRAIN)  # type: ignore[attr-defined]
                self.enabled = True
        except KeyboardInterrupt:
            self.close()   # nobody has this reader yet to put the terminal back
            raise
        except Exception as e:
            logger.debug("Type-ahead disabled: %s", e)
            self.enabled = False

    def close(self) -> None:
        if self._saved_attrs is not None and self._fd is not None:
            try:
                import termios
                termios.tcsetattr(  # type: ignore[attr-defined]
                    self._fd, termios.TCSADRAIN, self._saved_attrs)  # type: ignore[attr-defined]
            except Exception:
                logger.debug("Could not restore terminal attributes", exc_info=True)
        self._saved_attrs = None
        self.enabled = False

    def _read_chars(self) -> str:
        """All characters available right now, without blocking."""
        if not self.enabled:
            return ""
        chars = []
        try:
            if os.name == "nt":
                import msvcrt
                while msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    # Arrow/function keys arrive as a two-call prefix; consume
                    # the second half so it does not land in the buffer.
                    if ch in ("\x00", "\xe0"):
                        code = msvcrt.getwch() if msvcrt.kbhit() else ""
                        if ch == "\x00" or code in _KEY_CODES:
                            continue
                        ch += code
                    chars.append(ch)
            else:
                import select
                # From the raw fd, not sys.stdin: a TextIOWrapper pulls more
                # into its own buffer than it hands back, and select(), which
                # polls the fd, would report "not ready" over the rest.
                fd = sys.stdin.fileno()
                while select.select([fd], [], [], 0)[0]:
                    data = os.read(fd, 1024)
                    if not data:
                        break
                    chars.append(self._decoder.decode(data))
        except Exception as e:
            logger.debug("Key read failed, disabling type-ahead: %s", e)
            self.enabled = False
        # getwch() hands out UTF-16 code units: an emoji arrives as two halves.
        return whole_characters("".join(chars))

    def poll(self) -> list[str]:
        """Consume pending keys. Returns the message finished in this batch.

        Lines finished together were pasted together -- nobody types a line and
        its Enter within one poll interval -- and become one message, as a paste
        at the prompt does.
        """
        lines: list[str] = []
        chars = self._read_chars()
        index = 0
        while index < len(chars):
            ch = chars[index]
            index += 1
            if ch == "\x1b":
                # CSI/SS3 escape sequence (arrow keys, Home, F-keys): skipped
                # whole, its rest ("[A") is printable text.
                if index < len(chars) and chars[index] in ("[", "O"):
                    index += 1
                    while index < len(chars) and not ("@" <= chars[index] <= "~"):
                        index += 1
                    index += 1  # the final byte terminates the sequence
                continue
            if ch in ("\r", "\n"):
                if ch == "\r" and index < len(chars) and chars[index] == "\n":
                    index += 1  # a pasted CRLF ends one line, not two
                lines.append(self.buffer)
                self.buffer = ""
            elif ch in ("\b", "\x7f"):
                self.buffer = self.buffer[:-1]
            elif ch == "\x15":            # Ctrl-U: clear the line
                self.buffer = ""
            elif ch == "\x03":
                # Ctrl-C as data, not a signal: a child shell left the console
                # without ENABLE_PROCESSED_INPUT. It discards what was typed.
                self.buffer = ""
                lines.clear()
            elif ch >= " " or ch == "\t":
                self.buffer += ch
        # A bare Enter is not a message; blank lines inside a pasted block are part of it.
        message = "\n".join(lines).strip()
        return [message] if message else []


async def _poll_typed_input(reader: _KeyReader, renderer: ChatRenderer,
                            ctx: "_ChatContext", state: dict) -> None:
    """Show what the user types mid-turn and hand finished lines to the agent.

    A line lands in the conversation at the agent's next step, as in the WebUI;
    it does not interrupt the running one.
    """
    from ..questions import NOT_AN_ANSWER

    prompt = "» "
    last_shown = None
    # Whether a line is being typed, and the question shown when it was begun:
    # the one it answers -- not one that came while it was typed, unread.
    typing, begun_for = False, None
    # The question shown at the last tick. One drawn since may have come after
    # the keys of this one, so it counts from the next tick on.
    readable = None
    try:
        while reader.enabled:
            questions = state.get("questions")
            shown, readable = readable, questions.current if questions is not None else None
            for submitted in reader.poll():
                meant_for = begun_for if typing else shown   # else begun and ended this tick
                typing = False
                # The prompt's own rule: a command is one line and a known word,
                # a path or a pasted block is a message. Commands are the REPL's
                # and wait for the prompt. No skills: there is no turn to expand
                # one into.
                resolution = resolve_chat_input(submitted, (), ctx.plugin_commands)
                if resolution.kind != "message":
                    renderer.println(
                        f"» {submitted}  (commands only work at the prompt)",
                        color="33")
                    continue
                # A question of the run is open: the line is its answer. Sent into the run it
                # would end the question unanswered (ask_user: the person wrote instead).
                taken = questions.answer(submitted, meant_for) if questions is not None else None
                if taken is not None:
                    if taken == NOT_AN_ANSWER and not reader.buffer and "\n" not in submitted:
                        reader.buffer = submitted   # back on the input line, to make it one
                        typing, begun_for = True, meant_for
                    last_shown = None
                    continue
                # Without the "//" escape. The raw line is what gets queued below:
                # the prompt unescapes that one.
                message = resolution.payload
                request_id = state.get("request_id")
                delivered = False
                if request_id:
                    try:
                        delivered = bool(
                            await ctx.agent.append_user_message(request_id, message)
                        )
                    except Exception:
                        logger.debug("append_user_message failed", exc_info=True)
                if delivered:
                    state["delivered"] = True
                    # It never passes the prompt, so nothing else would put it in the history.
                    editor = state.get("editor")
                    if editor is not None:
                        editor.remember(submitted)
                    renderer.println(f"» {submitted}", color="36")
                    renderer.println("  (queued -- the agent picks it up at its "
                                     "next step)", color="90")
                else:
                    # Nothing running to take it: it runs after this turn.
                    state.setdefault("typed_queue", []).append(submitted)
                    renderer.println(f"» {submitted}  (kept for the next turn)",
                                     color="36")
                last_shown = None
            if not reader.buffer:
                typing = False
            elif not typing:
                typing, begun_for = True, shown
            if reader.buffer != last_shown:
                renderer.set_input_row(prompt + reader.buffer if reader.buffer else None)
                last_shown = reader.buffer
            if state.get("questions") is not None:
                state["questions"].refresh()
            await asyncio.sleep(_KEY_POLL_S)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.debug("Type-ahead poller stopped", exc_info=True)
    # Ended without being stopped: the reader failed. Nothing typed reaches the
    # run any more, so what it asks must not wait for its timeout.
    from ...core.request_context import set_run_attended
    set_run_attended(state.get("request_id") or "", False)


def _stop_typing(loop: asyncio.AbstractEventLoop, reader: _KeyReader,
                 poller: Optional["asyncio.Task"], renderer: ChatRenderer,
                 state: dict) -> None:
    """End the type-ahead poller and hand a half-typed line to the next prompt. A Ctrl-C comes out; then it may run again."""
    # reader.close() restores the POSIX terminal: it must run even if a second
    # Ctrl-C lands in the teardown, or the shell stays in cbreak/noecho.
    try:
        if poller is not None:
            poller.cancel()
            run_on(loop, asyncio.gather(poller, return_exceptions=True))
        renderer.set_input_row(None)
        # A line never submitted has its own key: state["typed_queue"] runs by
        # itself. As typed, its last space included: the prompt goes on behind it.
        if reader.buffer.strip():
            state["typed_partial"] = reader.buffer
    finally:
        reader.close()
