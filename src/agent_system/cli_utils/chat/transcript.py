"""The conversation read back, taken back and handed on.

/history and /last read the session's messages back (tool calls and results
compact or in full), /undo and /retry cut the last exchange off -- /undo
files and /rewind put back the files it changed too -- and /export and /copy
hand the text to a file or the clipboard. repl.py's command table points each
command at its handler (_on_<command>).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
from typing import TYPE_CHECKING, Any, Optional

from agent_system.chat_actions import (
    last_answer,
    message_text,
    note_line,
    one_line,
    split_off_last_exchange,
    starts_a_turn,
    tool_call_summary,
    transcript_markdown,
    typed_text,
)
from agent_system.chat_commands import parse_undo
from ...llm.message_roles import is_injected_note
from ...paths import user_path
from ...utils.io import atomic_write_text
from . import context, display, interruptible

if TYPE_CHECKING:
    from .context import _ChatContext
    from .display import ChatRenderer
    from .repl import _Repl

logger = logging.getLogger(__name__)


def _decode(text: Any) -> Any:
    """Parse a JSON payload, or None when it is not JSON."""
    if not isinstance(text, str):
        return text if isinstance(text, dict) else None
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return None


def _render_tool_call(renderer: ChatRenderer, call: Any, full: bool) -> None:
    """One tool request: compact for /history, key-per-line for /last."""
    name, arguments = tool_call_summary(call)
    data = _decode(arguments)
    if not full:
        if isinstance(data, dict):
            inner = ", ".join(f"{k}={one_line(v, 40)}" for k, v in data.items())
        else:
            inner = one_line(arguments or "", 80)
        renderer.println(f"  → {name}({one_line(inner, 100)})", color="36")
        return

    renderer.println(f"→ {name}", color="36")
    if not isinstance(data, dict):
        for line in str(arguments or "").splitlines():
            renderer.println(f"    {line}", color="90")
        return
    _render_fields(renderer, data, "90")


def _render_fields(renderer: ChatRenderer, data: dict, color: str) -> None:
    """A tool call's arguments or its result in full: one key per line."""
    for key, value in data.items():
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        lines = text.splitlines()
        if len(lines) <= 1:
            # The line, not the raw text: a value ending in "\n" would leave a
            # blank line under it.
            renderer.println(f"    {key}: {lines[0] if lines else ''}", color=color)
        else:
            renderer.println(f"    {key}:", color=color)
            for line in lines:
                renderer.println(f"      {line}", color=color)


def _render_tool_result(renderer: ChatRenderer, message: Any, full: bool) -> None:
    """One tool result, mirroring _render_tool_call's two modes."""
    raw = message_text(message)
    data = _decode(raw)
    if not full:
        if isinstance(data, dict):
            status = data.get("status", "")
            body = data.get("content") or data.get("stdout") or data.get("changes") or ""
            renderer.println(f"  ← {status} {one_line(body, 70)}".rstrip(), color="32")
        else:
            renderer.println(f"  ← {one_line(raw, 90)}", color="32")
        return

    if isinstance(data, dict):
        _render_fields(renderer, data, "32")
    else:
        for line in raw.splitlines():
            renderer.println(f"    {line}", color="32")


def _show_history(ctx: "_ChatContext", renderer: ChatRenderer, payload: str) -> None:
    """Print the recent exchanges: what was asked, what came back."""
    try:
        limit = max(int(payload), 1) if payload else 6
    except ValueError:
        print(f"Usage: /history [count]   (got: {payload})")
        return

    messages = context._session_messages(ctx)
    if not messages:
        print("No messages in this session yet.")
        return

    # Counted in exchanges, not in messages.
    start = 0
    seen = 0
    for i in range(len(messages) - 1, -1, -1):
        if starts_a_turn(messages[i]):
            seen += 1
            if seen >= limit:
                start = i
                break
    if not seen:
        print("No agent exchanges in this session yet.")
        return

    print(renderer._colored(f"Last {seen} exchange(s) of session {ctx.session_id}:", "1;36"))
    for message in messages[start:]:
        role = getattr(message, "role", "?")
        text = message_text(message).strip()

        if role == "developer" or is_injected_note(message):
            # Not a turn anybody took. Hidden, the history would read as if the
            # agent knew things nobody had told it.
            line = note_line(message)
            if not line:
                continue
            renderer.println("")
            renderer.println(line, color="90")
        elif role == "user":
            if not text:
                continue
            renderer.println("")
            renderer.println(f"› {text}", color="1;36")
        elif role == "assistant":
            if text:
                renderer.println(text)
            for call in getattr(message, "tool_calls", None) or []:
                _render_tool_call(renderer, call, full=False)
        elif role == "tool":
            _render_tool_result(renderer, message, full=False)
    renderer.commit()
    print(renderer._colored("(/last shows the last turn's tool traffic in full)", "90"))


def _show_last(ctx: "_ChatContext", renderer: ChatRenderer) -> None:
    """Full tool calls and results of the most recent turn, what --show-tools prints for a one-shot run."""
    messages = context._session_messages(ctx)
    last_user = None
    for i in range(len(messages) - 1, -1, -1):
        if starts_a_turn(messages[i]):
            last_user = i
            break
    if last_user is None:
        print("No turn to show yet.")
        return

    shown = 0
    for message in messages[last_user + 1:]:
        role = getattr(message, "role", "?")
        if role == "assistant":
            for call in getattr(message, "tool_calls", None) or []:
                _render_tool_call(renderer, call, full=True)
                shown += 1
        elif role == "tool":
            _render_tool_result(renderer, message, full=True)
    renderer.commit()
    if not shown:
        print("The last turn used no tools.")


def _drop_last_exchange(ctx: "_ChatContext") -> Optional[Any]:
    """Remove the last question and everything that answered it from the agent's own message list; the session
    file follows on the next save.

    Returns the message, not its text: ``/retry`` has to send its parts again.
    """
    tracker = context._tracker(ctx)
    if tracker is None:
        return None
    kept, dropped = split_off_last_exchange(context._session_messages(ctx))
    if dropped is None:
        return None
    try:
        tracker.set_session_messages(ctx.session_id, kept)
    except Exception as e:
        logger.error("Could not drop the last exchange: %s", e, exc_info=True)
        display._say(f"Could not drop the last exchange: {e}")
        return None
    return dropped


def _file_rewinder_or_say() -> Any:
    from agent_system.file_rewind import file_rewinder

    rewinder = file_rewinder()
    if rewinder is None:
        print("File checkpoints are off -- the file_checkpoints plugin is not loaded.")
    return rewinder


def _put_files_back(loop: asyncio.AbstractEventLoop, ctx: "_ChatContext", rewinder: Any,
                    checkpoint: Optional[int], overwrite: bool) -> str:
    """The files as they were before *checkpoint* (None: before the last exchange); prints what came of it and
    returns its status. A worker thread puts them back, which no cancel stops: a Ctrl-C waits for it."""
    report = interruptible._run_to_the_end(loop, loop.create_task(rewinder.rewind(
        user_id=ctx.session_user, session_id=ctx.session_id, messages=context._session_messages(ctx),
        checkpoint=checkpoint, registry=getattr(ctx.agent, "registry", None), overwrite=overwrite)),
        "finishing -- files are being put back; Ctrl-C again to stop waiting")
    display._say(report["text"])
    return report["status"]


def _rewind_last_turn(loop: asyncio.AbstractEventLoop, ctx: "_ChatContext", overwrite: bool) -> bool:
    """`/undo files`: put back the files the last exchange changed, before it is
    dropped. False when the exchange has to stay -- nothing to take back, no
    rewinder, or a rewind that was refused or only partly went through."""
    from agent_system.file_rewind import NOTHING, REWOUND

    if split_off_last_exchange(context._session_messages(ctx))[1] is None:
        print("Nothing to take back in this session yet.")
        return False
    rewinder = _file_rewinder_or_say()
    if rewinder is None:
        return False
    if _put_files_back(loop, ctx, rewinder, None, overwrite) not in (REWOUND, NOTHING):
        print("(the exchange stays -- /undo without 'files' drops it and leaves the files)")
        return False
    return True


def _rewind_command(loop: asyncio.AbstractEventLoop, ctx: "_ChatContext", payload: str) -> None:
    """`/rewind` lists the file checkpoints, `/rewind <n> [overwrite]` puts the
    files back as they were before checkpoint n. The conversation stays."""
    request = parse_undo(payload, rewind=True)
    # force is the browser's word for a lock a crashed process left; this chat holds its session itself.
    if request.errors or request.force:
        print("Usage: /rewind lists the checkpoints, /rewind <n> puts the files back as they were "
              "before checkpoint n, /rewind <n> overwrite also the files changed outside the agent.")
        return
    rewinder = _file_rewinder_or_say()
    if rewinder is None:
        return
    if request.checkpoint is None:
        finished, listing = interruptible._run_interruptible(loop, rewinder.checkpoints(
            user_id=ctx.session_user, session_id=ctx.session_id, messages=context._session_messages(ctx)),
            "/rewind")
        if finished:
            display._say(listing["text"])
        return
    _put_files_back(loop, ctx, rewinder, request.checkpoint, request.overwrite)


def _export_transcript(ctx: "_ChatContext", payload: str) -> None:
    """Write the conversation to a markdown file.

    An existing file is never overwritten: without a path every export of one
    session has the same name.
    """
    messages = context._session_messages(ctx)
    if not messages:
        print("Nothing to export -- this session has no messages yet.")
        return
    # Where the person stands, not where the process runs: the chat runs from
    # the project (enter_project).
    path = user_path(payload.strip() or f"chat-{ctx.session_id}.md")
    if path.exists():
        display._say(f"{path} exists already -- /export <path> writes somewhere else.")
        return

    markdown = transcript_markdown(messages, agent_name=ctx.entry_name,
                                   session_id=ctx.session_id, llm=ctx.llm_label())
    try:
        # Atomic: a file left half written would make the next /export refuse. And a broken character must not
        # cost the copy: it also keeps a session from being saved.
        atomic_write_text(path, markdown.encode("utf-8", "replace").decode("utf-8"), mode=0o666)
    except OSError as e:
        display._say(f"Could not write {path}: {e}")
        return
    display._say(f"Written: {path.resolve()}")


def _clipboard_writers() -> list[list[str]]:
    """The clipboard commands of this platform, best first."""
    if os.name == "nt":
        return [["clip"]]
    if sys.platform == "darwin":
        return [["pbcopy"]]
    return [["wl-copy"], ["xclip", "-selection", "clipboard"],
            ["xsel", "--clipboard", "--input"]]


def _copy_to_clipboard(text: str) -> Optional[str]:
    """Put *text* on the system clipboard. Returns the error, or None on success.

    UTF-16LE for `clip` on Windows: anything else it reads in the console
    codepage, and an umlaut becomes a question mark.
    """
    encoding = "utf-16-le" if os.name == "nt" else "utf-8"
    payload = text.encode(encoding, errors="replace")
    writers = _clipboard_writers()
    refused = []
    for argv in writers:
        try:
            subprocess.run(argv, input=payload, check=True)
            return None
        except FileNotFoundError:
            continue
        except (subprocess.CalledProcessError, OSError) as e:
            # Installed is not usable: wl-copy exits non-zero on an X11
            # machine, where xclip takes the text.
            refused.append(f"{argv[0]}: {e}")
    if refused:
        return "; ".join(refused)
    return ("no clipboard tool found -- tried "
            + ", ".join(argv[0] for argv in writers))


def _copy_last_answer(ctx: "_ChatContext") -> None:
    """``/copy``: the agent's last answer onto the clipboard, as the model wrote it, not as the terminal wrapped it."""
    text = last_answer(context._session_messages(ctx))
    if not text:
        print("No answer to copy yet.")
        return
    error = _copy_to_clipboard(text)
    if error:
        display._say(f"Could not copy: {error}")
    else:
        lines = text.count("\n") + 1
        print(f"Copied the last answer ({len(text)} chars, {lines} line(s)).")


def _take_back(repl: _Repl, command: str, payload: str) -> Optional[Any]:
    """`/undo` and `/retry`: drop the last exchange, and for `/retry` ask it again.

    Returns the task the retry runs as a turn of its own, or None when the
    command is done -- an undo, or a take-back that did not happen.
    """
    ctx, renderer = repl.ctx, repl.renderer
    undo = parse_undo(payload)
    if undo.errors or undo.force:
        print(f"/{command} takes 'files' and 'overwrite' (with files): "
              f"/{command} files puts back the files the exchange changed too.")
        return None
    refused, ctx.refused_task = ctx.refused_task, None
    if refused is not None:
        asked = refused if isinstance(refused, str) else message_text(refused)
        if command == "undo":
            print(f"Nothing to take back: your last message never got into the session ({one_line(asked, 70)}).")
            return None
        print(f"{repl.prompt}{one_line(asked, 200)}")
        return refused
    if undo.files and not _rewind_last_turn(repl.loop, ctx, undo.overwrite):
        return None
    dropped = _drop_last_exchange(ctx)
    if dropped is None:
        print("Nothing to take back in this session yet.")
        return None
    if repl.editor:
        repl.editor.suggestion = None  # it answered the answer that is gone
    ctx.last_context = None
    asked = typed_text(dropped).strip()
    print(renderer._colored(f"(dropped: {one_line(asked, 70)})", "90"))
    # The record has to match what the agent now holds, or the
    # next `--session <id>` brings the dropped turn back; a
    # session emptied by /undo is written empty (SessionTracker.emptied).
    if not ctx.was_new_session and not context._save_now(repl.loop, ctx):
        print(f"(the shortened session was NOT written -- "
              f"--session {ctx.session_id} still brings the "
              f"dropped turn back)", file=sys.stderr)
    if command == "undo":
        return None
    # The message, with the parts it was sent with (an image, an audio
    # file): the agent takes a str or a ChatMessage, not a bare list of parts.
    task = dropped if getattr(dropped, "content", None) else asked
    if not isinstance(task, str) and ctx.attachments:
        print("(/attach stays queued: this retry sends the parts "
              "the dropped message carried)")
    print(f"{repl.prompt}{one_line(asked, 200)}")
    return task


def _on_undo(repl: _Repl, payload: str) -> None:
    _take_back(repl, "undo", payload)


def _on_retry(repl: _Repl, payload: str) -> Optional[Any]:
    return _take_back(repl, "retry", payload)


def _on_rewind(repl: _Repl, payload: str) -> None:
    _rewind_command(repl.loop, repl.ctx, payload)


def _on_history(repl: _Repl, payload: str) -> None:
    _show_history(repl.ctx, repl.renderer, payload)


def _on_last(repl: _Repl, payload: str) -> None:
    _show_last(repl.ctx, repl.renderer)


def _on_export(repl: _Repl, payload: str) -> None:
    _export_transcript(repl.ctx, payload)


def _on_copy(repl: _Repl, payload: str) -> None:
    _copy_last_answer(repl.ctx)
