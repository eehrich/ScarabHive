"""What a Claude Code run saw before it compacted its own context, searchable again from inside the run.

Claude Code and agy compact a long conversation; the details before it -- a tool's output, a file it read -- are
gone from the context, and a run without file tools cannot read its own log. This run-scoped tool on its gateway
grant reads the run's conversation and that of the runs it resumes (``prior``), with the tasks they were given, as
entries numbered oldest first: for Claude Code its stream log (``runs/<run_id>.jsonl``); for agy, whose stream
carries no tool result, the steps of its stream with their text from agy's own conversation store. Read-only, and
only that conversation.
"""
from __future__ import annotations

import asyncio
import json
from contextlib import closing
import re
import sqlite3
from pathlib import Path
from typing import Any, Iterator, Optional

from plugins.mcp_gateway.grants import LocalTool

from .cli_claude import GATEWAY_SERVER

#: The tool's name on the run's grant (Claude Code calls it mcp__gateway__coding_cli_transcript).
TOOL_NAME = "coding_cli_transcript"


def note(called: str) -> str:
    """What the run is told of the tool, *called* the name its CLI calls it by. Measured: told by the tool's
    description alone, a Claude Code run whose context was compacted answered from the summary and said it no longer
    had the rest."""
    return (f"Your context may be compacted during long work; a summary then stands in for the earlier turns. When "
            f"you need an exact earlier value, output or text the summary does not give word for word, search for it "
            f"with {called} before you say you do not have it. It also returns the whole of a tool result you were "
            f"shown only as a preview because its output was saved to a file.")

#: One answer's text at most: below the gateway's result cap and Claude Code's MCP output limit.
ANSWER_CHARS = 20_000
#: Text around a hit, on each side.
_AROUND = 400
#: Entries the overview lists (the newest).
_OVERVIEW = 150
#: Claude Code keeps a long tool result (about 20 KB and more) in a file of its session and shows a preview in its
#: place; a run without file tools cannot open it. Measured: <session folder>/tool-results/<id>.txt, before 2.1.341
#: an MCP result as <id>.json (its content blocks).
_PERSISTED = re.compile(r"\A<persisted-output>\s*Output too large [^\n]*?saved to: ([^\n]+?\.(?:txt|json))\s*$", re.M)


def agy_note() -> str:
    """The note as agy reads it, before its task with the others: agy takes no system prompt of its own."""
    return note(f"mcp_{GATEWAY_SERVER}_{TOOL_NAME}") + "\n\n"


def _text(content: Any) -> str:
    """A message content's text: a string, or the text of its blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_text(b.get("text", b.get("content", ""))) for b in content if isinstance(b, dict))
    return ""


def _task_entries(path: Path) -> Iterator[tuple[str, str]]:
    """The task a run was given: stream-json user messages, else plain text."""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return
    lines = [line for line in raw.splitlines() if line.strip()]
    try:
        messages = [json.loads(line) for line in lines]
    except ValueError:
        messages = None
    if messages and all(isinstance(m, dict) and isinstance(m.get("message"), dict) for m in messages):
        for message in messages:
            text = _text(message["message"].get("content"))
            if text.strip():
                yield "task", text
    elif raw.strip():
        yield "task", raw


def _log_entries(path: Path) -> Iterator[tuple[str, str]]:
    """The model's text and tool calls, and the tools' results, from a run's stream log -- this tool's own left
    out: an earlier answer of it would be the newest hit of every search after it."""
    own: set[str] = set()
    try:
        lines = path.open(encoding="utf-8", errors="replace")
    except OSError:
        return
    with lines:
        for line in lines:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict) or event.get("type") not in ("assistant", "user"):
                continue
            content = (event.get("message") or {}).get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                kind = block.get("type")
                if kind == "text" and str(block.get("text") or "").strip():
                    yield "assistant", block["text"]
                elif kind == "tool_use" and str(block.get("name")).endswith(TOOL_NAME):
                    own.add(str(block.get("id")))
                elif kind == "tool_use":
                    yield f"call {block.get('name')}", json.dumps(block.get("input"), ensure_ascii=False)
                elif kind == "tool_result" and str(block.get("tool_use_id")) not in own:
                    yield "result", _text(block.get("content"))


def _stream_session(path: Path) -> str:
    """The CLI's session as the run's stream names it at its start: the record has it only once the run ended."""
    try:
        with path.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict) and event.get("type") == "system" and event.get("subtype") == "init":
                    return str(event.get("session_id") or "")
                if isinstance(event, dict) and event.get("event") == "init":
                    return str(event.get("conversation_id") or "")
    except OSError:
        pass
    return ""


def _agy_steps(path: Path) -> list[tuple[int, str, str]]:
    """agy's steps as a run's stream gives them, in order: index, kind, and the text the stream carries -- the
    model's words, a tool's parameters; no tool result."""
    steps: dict[int, list[str]] = {}
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            step = json.loads(line).get("step_update")
        except (ValueError, AttributeError):
            continue
        if not isinstance(step, dict) or not isinstance(step.get("step_index"), int):
            continue
        kind = str(step.get("step_type") or "step") + (f" {step['tool_name']}" if step.get("tool_name") else "")
        entry = steps.setdefault(step["step_index"], [kind, ""])
        if isinstance(step.get("text_delta"), str):
            entry[1] += step["text_delta"]
        elif isinstance(step.get("tool_info"), dict) and not entry[1]:
            entry[1] = json.dumps(step["tool_info"].get("parameters"), ensure_ascii=False)
    return [(index, kind, text) for index, (kind, text) in sorted(steps.items())]


def _varint(data: bytes, i: int) -> tuple[int, int]:
    shift = value = 0
    while True:
        byte = data[i]
        i += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return value, i


def _strings(data: bytes, depth: int = 0) -> Optional[list[str]]:
    """The text in a protobuf message, read without its schema: each length-delimited field that is printable
    UTF-8, the others as messages of their own. None when *data* is no message."""
    out: list[str] = []
    i = 0
    try:
        while i < len(data):
            key, i = _varint(data, i)
            wire = key & 7
            if wire == 0:
                _, i = _varint(data, i)
            elif wire in (1, 5):
                i += 8 if wire == 1 else 4
            elif wire == 2:
                size, i = _varint(data, i)
                field, i = data[i:i + size], i + size
                if i > len(data):
                    return None
                try:
                    text: Optional[str] = field.decode("utf-8")
                except UnicodeDecodeError:
                    text = None
                if text is not None and all(c.isprintable() or c in "\n\r\t" for c in text):
                    out.append(text)
                elif depth < 16:
                    out += _strings(field, depth + 1) or []
            else:
                return None
    except IndexError:
        return None
    return out


def _agy_store(path: Path) -> dict[int, str]:
    """Each step's text from agy's conversation store (a SQLite file of its own, read-only): what a tool returned
    too. Its payloads are protobuf without a published schema; the text in them is read, not their fields."""
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            rows = db.execute("SELECT idx, step_payload FROM steps").fetchall()
    except (sqlite3.Error, OSError, ValueError):
        return {}
    texts = {}
    for index, payload in rows:
        if isinstance(index, int) and isinstance(payload, bytes):
            # Ids (uuids, call ids) are of no use to search: a string without a blank needs some length to stay.
            texts[index] = "\n".join(dict.fromkeys(t for t in (_strings(payload) or [])
                                                     if t.strip() and (len(t) > 40 or " " in t.strip())))
    return texts


def _whole(text: str, session: str) -> str:
    """A result Claude Code kept in a file, read from it: only from this session's own folder of results on a local
    drive -- the path comes from a result's text, which any tool's output can imitate."""
    found = _PERSISTED.match(text)
    if not found or not session:
        return text
    path = Path(found.group(1).strip())
    if (not path.is_absolute() or str(path).startswith(("\\\\", "//"))
            or path.parent.name != "tool-results" or path.parent.parent.name != session):
        return text
    try:
        whole = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return text
    if path.suffix == ".json":
        try:
            return _text(json.loads(whole)) or text
        except ValueError:
            return text
    return whole


def entries(runs_dir: Path, run_id: str, conversations: Optional[Path] = None) -> list[tuple[str, str]]:
    """The conversation of ``run_id``'s session, oldest first: each run of the chain, its task then what followed --
    for Claude Code its log, a result it kept in a file whole; for agy (*conversations*: its folder of conversation
    stores) the steps of the run's stream, each with its text from the store where the store has it."""
    chain, seen, current = [], set(), run_id
    while current and current not in seen:
        seen.add(current)
        try:
            record = json.loads((runs_dir / f"{current}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = {}
        chain.append((current, str(record.get("claude_session") or "")
                       or _stream_session(runs_dir / f"{current}.jsonl")))
        current = record.get("prior") or ""
    out: list[tuple[str, str]] = []
    if conversations is not None:
        stores: dict[str, dict[int, str]] = {}
        for run, conversation in reversed(chain):
            # Each run's own conversation: agy may begin a new one for a resume (ending.py), whose step numbers
            # start over -- a store read for another run's steps would give them a stranger's text.
            if conversation not in stores:
                stores[conversation] = (_agy_store(conversations / f"{conversation}.db")
                                        if re.fullmatch(r"[\w-]+", conversation) else {})
            stored = stores[conversation]
            out += _task_entries(runs_dir / f"{run}.task")
            # The stream has the model's words clean; a tool's result only the store has.
            steps = [(kind, (stored.get(index) if kind.startswith("tool") else "") or text)
                     for index, kind, text in _agy_steps(runs_dir / f"{run}.jsonl")]
            # The task is the run's own entry; its step, like one of thought alone, carries no text here. This
            # tool's own answers stay out, as in _log_entries.
            out += [(kind, text) for kind, text in steps if text.strip() and not kind.endswith(TOOL_NAME)]
        return out
    for run, session in reversed(chain):
        out += _task_entries(runs_dir / f"{run}.task")
        out += [(kind, _whole(text, session) if kind == "result" else text)
                for kind, text in _log_entries(runs_dir / f"{run}.jsonl")]
    return out


def read(runs_dir: Path, run_id: str, args: dict[str, Any], conversations: Optional[Path] = None) -> dict[str, Any]:
    """The tool's answer: hits for ``find``, one ``entry`` from ``offset``, or an overview."""
    find = str(args.get("find") or "").strip()
    entry, offset = args.get("entry"), args.get("offset") or 0
    if (entry is not None and (isinstance(entry, bool) or not isinstance(entry, int))) or (
            isinstance(offset, bool) or not isinstance(offset, int) or offset < 0):
        return {"status": "error", "error": "entry and offset are whole numbers, offset >= 0"}
    found = entries(runs_dir, run_id, conversations)
    if entry is not None:
        if not 1 <= entry <= len(found):
            return {"status": "error", "error": f"entry: 1 to {len(found)}"}
        kind, text = found[entry - 1]
        piece = text[offset:offset + ANSWER_CHARS]
        answer: dict[str, Any] = {"status": "success", "entry": entry, "kind": kind, "chars": len(text),
                                  "text": piece}
        if offset + ANSWER_CHARS < len(text):
            answer["next_offset"] = offset + ANSWER_CHARS
        return answer
    if find:
        needle, hits, budget = find.lower(), [], ANSWER_CHARS
        matching = [(i, kind, text) for i, (kind, text) in enumerate(found, start=1) if needle in text.lower()]
        for i, kind, text in reversed(matching):  # the newest first: what was compacted last is likeliest wanted
            at = text.lower().index(needle)
            snippet = text[max(0, at - _AROUND):at + len(find) + _AROUND]
            if len(snippet) > budget:
                break
            budget -= len(snippet)
            hits.append({"entry": i, "kind": kind, "chars": len(text), "text": snippet})
        return {"status": "success", "matches": len(matching), "shown": len(hits), "hits": hits,
                "hint": "entry=<n> reads one entry whole"}
    listed = [f"{i} {kind}: {' '.join(text.split())[:80]}"
              for i, (kind, text) in enumerate(found, start=1)][-_OVERVIEW:]
    return {"status": "success", "entries": len(found), "newest": listed,
            "hint": "find=<text> searches every entry, entry=<n> reads one"}


def local_tool(runs_dir: Path, run_id: str, conversations: Optional[Path] = None) -> LocalTool:
    """The run's tool on its gateway grant; *conversations*: agy's folder of conversation stores, for an agy run."""
    async def handler(args: Any) -> dict[str, Any]:
        # Off the event loop: the gateway awaits a local tool in the API's loop, and a long conversation takes a
        # good part of a second to read (an agy store of some 10 MB).
        return await asyncio.to_thread(read, runs_dir, run_id, args if isinstance(args, dict) else {}, conversations)

    return LocalTool(
        description=(
            "Search and read this conversation as it was before your context was compacted: your earlier messages, "
            "tool calls and their full results, and the task you were given. Use it when a summary says something "
            "happened but you need the exact output, value or text, and for the whole of a result shown only as a "
            "preview because its output was saved to a file. find=<text> returns the matching entries, "
            "newest first; entry=<n> reads one whole (offset for the rest); without either, the newest entries."
        ),
        parameters={
            "type": "object",
            "properties": {
                "find": {"type": "string", "description": "Text to search for, case-insensitive"},
                "entry": {"type": "integer", "minimum": 1, "description": "Number of the entry to read whole"},
                "offset": {"type": "integer", "minimum": 0, "description": "Character offset within the entry"},
            },
            "additionalProperties": False,
        },
        handler=handler,
    )
