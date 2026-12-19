"""Reading a run's stream: its events from the file (agy's read in Claude Code's shape), the messages,
actions and tool lines in it, and the outcome it ended with."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional

CAP_ACTION = 100


# agy's tool parameters under the names tool_line looks for.
_AGY_ARGS = {"Path": "path", "AbsolutePath": "path", "TargetFile": "path", "CommandLine": "command",
             "query": "pattern", "Query": "pattern"}


def _agy_error(error: Any) -> str:
    """A failed step's reason: measured as {"type", "message"}; anything else as it stands."""
    return str(error.get("message") or "") if isinstance(error, dict) else str(error or "")


def _from_agy(event: dict) -> Optional[dict]:
    """An agy stream event in Claude Code's shape, so outcome, actions and the live view read both; None for what
    they need not see -- the answer's text deltas: the result carries it whole."""
    kind = event.get("event")
    if kind == "init":
        init = event.get("init") if isinstance(event.get("init"), dict) else {}
        return {"type": "system", "subtype": "init", "session_id": event.get("conversation_id"),
                "model": init.get("model")}
    if kind == "result":
        result = event.get("result") if isinstance(event.get("result"), dict) else {}
        ok = result.get("status") == "SUCCESS"
        denied = result.get("denied_actions") if isinstance(result.get("denied_actions"), list) else []
        return {"type": "result", "subtype": "success" if ok else "error", "is_error": not ok,
                "result": result.get("response") if ok else (result.get("error") or result.get("response")),
                "num_turns": result.get("num_turns"),
                "duration_ms": 1000 * float(result.get("duration_seconds") or 0),
                "permission_denials": [{"tool_name": d.get("display_name") or d.get("action")}
                                       for d in denied if isinstance(d, dict)],
                "structured_output": result.get("structured_output"), "usage": result.get("usage")}
    step = event.get("step_update")
    if kind != "step_update" or not isinstance(step, dict):
        return None
    stype = step.get("step_type")
    call = f"{step.get('conversation_id')}-{step.get('step_index')}"
    if stype == "agent_response" and step.get("state") == "DONE":
        # One model turn precedes each batch of tool calls in agy's stream:
        # LiveRun groups the following tool calls under this turn id instead of
        # opening a separate step for every parallel tool call.
        return {"type": "turn", "id": call}
    if stype != "tool":
        return None
    info = step.get("tool_info") if isinstance(step.get("tool_info"), dict) else {}
    if step.get("state") == "ACTIVE":
        params = info.get("parameters") if isinstance(info.get("parameters"), dict) else {}
        args = {_AGY_ARGS.get(k, k): v for k, v in params.items()}
        return {"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": call, "name": step.get("tool_name"), "input": args}]}}
    if step.get("state") in ("DONE", "ERROR"):
        return {"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": call, "is_error": step.get("state") == "ERROR",
             "content": str(info.get("output") or _agy_error(info.get("error")))}]}}
    return None


def events(path: Path) -> list[dict]:
    return events_from(path, 0)[0]


def events_from(path: Path, offset: int) -> tuple[list[dict], int]:
    """The stream's complete JSON lines from a byte offset on, and the offset
    after them; a torn or foreign line is skipped."""
    try:
        with open(path, "rb") as stream:
            stream.seek(offset)
            chunk = stream.read()
    except OSError:
        return [], offset
    end = chunk.rfind(b"\n") + 1
    found = []
    for line in chunk[:end].decode("utf-8", errors="replace").splitlines():
        try:
            event = json.loads(line)
            if isinstance(event, dict) and _SURROGATE_ESCAPE.search(line):
                event = _text(event)
        except (ValueError, RecursionError):
            # No JSON, or nested past what the parser takes (the model's deep tool arguments): no event.
            continue
        if isinstance(event, dict) and "event" in event and "type" not in event:
            event = _from_agy(event)
        if isinstance(event, dict):
            found.append(event)
    return found, offset + end


# How deep the model's objects (json_schema, the structured output, a tool call's arguments) may nest where
# Python's own code walks them -- the record's encoder (indent=...), the live view -- which recursed out at
# about 1,000 levels; the parser takes about 3,000.
MAX_NESTING = 100


def nesting(value: Any) -> int:
    """How deep lists and objects nest in value, counted without recursion: a
    model can nest them deeper than Python's own encoder (indent=...) recurses."""
    depth, level = 0, [value]
    while True:
        level = [x for x in level if isinstance(x, (dict, list))]
        if not level:
            return depth
        depth += 1
        level = [v for x in level for v in (x.values() if isinstance(x, dict) else x)]


# A \ud800-\udfff escape: alone (a broken emoji the model wrote) json.loads makes it a lone surrogate, which no
# UTF-8 writer takes -- the record, the live view, the framework's stream of the answer.
_SURROGATE_ESCAPE = re.compile(r"\\u[dD][89a-fA-F]")


def _text(value: Any) -> Any:
    """value with every lone surrogate replaced by U+FFFD, as a decoder replaces a broken byte."""
    return json.loads(json.dumps(value, ensure_ascii=False).encode("utf-16", "surrogatepass")
                      .decode("utf-16", "replace"))


def message(event: dict) -> dict:
    """A stream event's message -- {} where it has none that is an object: Claude Code's system
    and error events carry text there."""
    found = event.get("message")
    return found if isinstance(found, dict) else {}


def content(event: dict) -> list:
    """The content blocks of a stream event's message; [] where they are no list."""
    found = message(event).get("content")
    return found if isinstance(found, list) else []


def actions(event: dict, root: Path, tools: bool = True) -> list[str]:
    """What an assistant event did, one short line per tool call or text --
    the text only with tools=False."""
    if event.get("type") != "assistant":
        return []
    lines = []
    for block in content(event):
        if not isinstance(block, dict):
            continue
        if block.get("type") == "tool_use" and tools:
            lines.append(tool_line(str(block.get("name") or "?"), block.get("input"), root))
        elif block.get("type") == "text":
            first = next((ln.strip() for ln in str(block.get("text") or "").splitlines() if ln.strip()), "")
            if first:
                lines.append(first)
    return [line[:CAP_ACTION] for line in lines]


def tool_line(name: str, args: Any, root: Path) -> str:
    args = args if isinstance(args, dict) else {}
    target = str(args.get("file_path") or args.get("path") or args.get("pattern") or args.get("command") or "")
    try:
        target = Path(target).relative_to(root).as_posix()
    except ValueError:
        pass
    return f"{name} {' '.join(target.split())}".strip()


def outcome(stream: Iterable[dict]) -> dict:
    """The parts of a finished stream the plugin keeps (M-CC-1, M-CC-2)."""
    found: dict[str, Any] = {"session": None, "result": None, "rate_limit": None, "model": None, "answered": False,
                             "streamed_usage": None}
    # Per model answer of the run itself (not of a sub-agent it ran, as its result counts them), the last usage it
    # streamed: an answer comes once per content block, under one id.
    streamed: dict[str, dict] = {}
    for event in stream:
        kind = event.get("type")
        if kind == "assistant":
            # The model answered at least once: what a run killed before its result shows of having reached it.
            # Claude Code's own words (an API error, the session limit) come as "<synthetic>".
            message = event.get("message")
            found["answered"] |= isinstance(message, dict) and message.get("model") != "<synthetic>"
            if (isinstance(message, dict) and isinstance(message.get("usage"), dict) and message.get("id")
                    and not event.get("parent_tool_use_id")):
                streamed[str(message["id"])] = message["usage"]
        elif kind == "system" and event.get("subtype") == "init":
            found["session"] = event.get("session_id")
            found["model"] = event.get("model")     # the run's model (a helper model may answer parts of it)
        elif kind == "rate_limit_event" and isinstance(event.get("rate_limit_info"), dict):
            found["rate_limit"] = event["rate_limit_info"]
        elif kind == "result":
            found["result"] = event
    if streamed:
        # What a run killed before its result spent: its input and cache counts are the result's exactly (measured
        # against finished runs); its output is a lower bound -- the stream says an answer's count before it ends.
        total: dict[str, int] = {}
        for usage in streamed.values():
            for key, value in usage.items():
                if isinstance(value, int) and not isinstance(value, bool):
                    total[key] = total.get(key, 0) + value
        found["streamed_usage"] = total or None
    return found
