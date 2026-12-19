"""What a tool answer may hold and how it is cut to that: texts, journal rows, frames, files, and a run's
summary with what to do next."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .engine.journal import resumable_failure
from .service_common import ServiceError

# a tool answer bounds itself (plugin rules): texts in journal rows, frames and errors, and in a run's output
ROW_CHARS = 2000
OUTPUT_CHARS = 20000
ANSWER_CHARS = 200000  # a whole tool answer: many short texts add up too
FILE_CHARS = 30000  # get_machine: a file of the tree larger than this is left out unless asked for by name


#: What a run's state asks of whoever reads it next (tool answers carry it as ``next``).
NEXT = {
    "running": "it goes on by itself: stategraph_get_run(run_id, wait='finish') waits for its end, a pause or a wait",
    "waiting": "it waits for an event: stategraph_send_event(run_id, name, data) with one of `accepts`",
    "paused": "the debugger holds it: stategraph_control_run(run_id, action='continue' or 'step')",
    "interrupted": "its process stopped: stategraph_control_run(run_id, action='resume') goes on from its journal",
}
#: A run that ended on a resumable failure (docs/stategraph_design.md §5.3): a resume runs that activity again.
NEXT_RESUMABLE = ("it stopped on a resumable failure (its error says why, e.g. a budget used up): once that has changed, "
                  "stategraph_control_run(run_id, action='resume') runs that activity again and replays the rest")
NEXT_INTERNAL = ("it stopped on an engine error (error.type internal): once that is fixed, "
                 "stategraph_control_run(run_id, action='resume') replays its journal and goes on where it stopped")
#: A wait for a semaphore slot (the acquire kind): it goes on by itself once another run gives one back.
NEXT_SLOT = ("it waits for a semaphore slot (view.slot_waits names it) and goes on by itself once a holder gives one "
             "back: stategraph_get_run(run_id, wait='finish') waits for its end, a pause or a wait")
#: A wait that takes no event -- a timer state (after): it goes on by itself.
NEXT_TIMER = ("it waits out a timer (after) and goes on by itself: stategraph_get_run(run_id, wait='finish') waits "
              "for its end, a pause or a wait")


def _capped(value: Any, limit: int) -> Any:
    """Every text in ``value`` of more than ``limit`` characters cut, saying how long it was."""
    if isinstance(value, str):
        return value if len(value) <= limit else f"{value[:limit]}... ({len(value)} characters)"
    if isinstance(value, dict):
        return {key: _capped(item, limit) for key, item in value.items()}
    if isinstance(value, list):
        return [_capped(item, limit) for item in value]
    return value


def _size(value: Any) -> int:
    return len(json.dumps(value, default=str))


def _too_large(value: Any) -> dict[str, int]:
    return {"$too_large": _size(value)}


def _bounded(answer: dict[str, Any], *, keep: tuple[str, ...] = (), forward: bool = False) -> dict[str, Any]:
    """A tool answer of at most ANSWER_CHARS, budgeted once (API-1/API-8/DBG-2). While the answer without its
    journal is over its share (half the budget when there are journal rows, else all of it), the frames' largest ctx
    values become {'$too_large': size} first, then the largest top-level values but ``keep`` (output with
    full_output) -- each said in ``cut``. The journal fills what is left: the newest rows first (``forward``: the
    oldest, a page after ``after``), its cut said in ``journal_cut`` with how to read on."""
    answer = dict(answer)
    journal = answer.pop("journal", None)
    share = ANSWER_CHARS // 2 if journal else ANSWER_CHARS
    total = _size(answer)
    cut: list[str] = []
    if total > share and answer.get("frames"):
        frames = [{**frame, "ctx": dict(frame["ctx"])} if isinstance(frame.get("ctx"), dict) else frame
                  for frame in answer["frames"]]
        values = sorted(((_size(value), index, key) for index, frame in enumerate(frames)
                         if isinstance(frame.get("ctx"), dict) for key, value in frame["ctx"].items()), reverse=True)
        replaced = 0
        for size, index, key in values:
            if total <= share:
                break
            frames[index]["ctx"][key] = {"$too_large": size}
            total -= size - _size({"$too_large": size})
            replaced += 1
        if replaced:
            answer["frames"] = frames
            cut.append(f"{replaced} ctx value(s) of the frames replaced by {{'$too_large': size}}: read one with "
                       "control_run(action=evaluate, expr='ctx.<key>') while the run is paused; kinds=['activity'] "
                       "shows what each activity answered")
            total = _size(answer)
    if total > share:  # many short texts (an output, a debug watch, a long inbox): the largest values go whole
        for size, key in sorted(((_size(value), key) for key, value in answer.items() if key not in keep),
                                reverse=True):
            if total <= share or size < 1000:
                break
            answer[key] = {"$too_large": size}
            total -= size - _size(answer[key])
            cut.append(f"{key} replaced by its size" + (": read it whole with full_output=true" if key == "output"
                                                       else ""))
    if cut:
        answer["cut"] = cut
    if journal is not None:
        room = ANSWER_CHARS - _size(answer) - len(', "journal": [], "journal_cut": ""') - 200
        kept: list[dict[str, Any]] = []
        for row in (journal if forward else reversed(journal)):
            size = _size(row) + 2
            if size > ANSWER_CHARS // 10:  # one row of very many short texts: its data by its size
                row = {**row, "data": _too_large(row.get("data"))}
                size = _size(row) + 2
            if size > room:
                break
            kept.append(row)
            room -= size
        if not forward:
            kept.reverse()
        answer["journal"] = kept
        dropped = len(journal) - len(kept)
        if dropped and forward:
            answer["journal_cut"] = (f"{dropped} later row(s) left out to keep the answer small: go on with "
                                     f"after={kept[-1]['seq'] if kept else journal[0]['seq'] - 1}")
        elif dropped:
            first = journal[0].get("seq")
            answer["journal_cut"] = (f"{dropped} older row(s) left out to keep the answer small: read them with "
                                     f"after={first - 1 if isinstance(first, int) else '<seq>'} and a smaller steps, "
                                     "or narrow with kinds or state")
    return answer


def _small(value: Any) -> Any:
    """A value the debugger shows (a paused activity's out, a watch's value): its texts cut at ROW_CHARS, and the
    whole by its size when many short texts still make it large (DBG-2)."""
    capped = _capped(value, ROW_CHARS)
    return capped if _size(capped) <= 10 * ROW_CHARS else _too_large(value)


def _held(paused: Any) -> Any:
    """Where the debugger holds a run, its out and error as _small shows them -- read whole with
    control_run(action=evaluate, expr='out')."""
    if not isinstance(paused, dict):
        return paused
    return {key: _small(value) if key in ("out", "error") else value for key, value in paused.items()}


def _debug(debug: Any) -> dict[str, Any]:
    """get_run's debug: no ``paused`` (the answer has it at the top), each watch's value as _small shows it."""
    debug = {key: value for key, value in (debug or {}).items() if key != "paused"}
    if isinstance(debug.get("watch"), dict):
        debug["watch"] = {point: {key: _small(value) if key == "value" else value for key, value in shown.items()}
                          if isinstance(shown, dict) else shown for point, shown in debug["watch"].items()}
    return _capped(debug, ROW_CHARS)


def _identity(row: dict[str, Any]) -> dict[str, Any]:
    """Which run it is and where it stands in its life (DBG-7): machine, times, who holds it, who started it and
    how, what it was forked from, the mocks it runs with -- the fields it has."""
    found = {key: row.get(key) for key in ("machine_id", "created_at", "updated_at", "finished_at", "owner",
                                           "lease_until", "run_key", "parent_run", "fork_step", "user_id")
             if row.get(key) not in (None, "")}
    options = row.get("mocks") or {}
    if options.get("mocks") or options.get("mock_only"):
        found["mocks"] = _capped(options, ROW_CHARS)
    found.update({key: row[key] for key in ("children", "started_by", "tags") if row.get(key)})
    return found


def _once(rows: list[dict[str, Any]], error: Any) -> list[dict[str, Any]]:
    """The run's error said once (DBG-7): a trace row (``failed``, ``end``) that repeats it points to ``error``."""
    if not error:
        return rows
    found = []
    for row in rows:
        data = row.get("data")
        if row.get("kind") == "trace" and isinstance(data, dict) and data.get("error") == error:
            row = {**row, "data": {**data, "error": "(the run's error, above)"}}
        found.append(row)
    return found


def _for_reader(value: Any) -> Any:
    """``value`` for a reader who may not save or run machines (API-3): no traceback, and a ``file`` or a machine
    ``root`` (a folder) as its name only -- no absolute server path."""
    if isinstance(value, dict):
        return {key: (Path(item).name if key in ("file", "root") and isinstance(item, str) else _for_reader(item))
                for key, item in value.items() if key != "traceback"}
    if isinstance(value, list):
        return [_for_reader(item) for item in value]
    return value


#: keys every engine error has (ActivityError.as_dict), and a guard's record (Frame.guards)
_ENGINE_ERROR = frozenset(("type", "message", "data", "cause"))
_GUARD_RECORD = frozenset(("at", "guard"))


def _run_for_reader(value: Any) -> Any:
    """A run's ``value`` for a reader who may not save or run machines (API-3): in the engine's errors and guard
    records -- wherever they sit, a machine may keep one in ctx -- no traceback and a ``file`` as its name only. A
    machine's own data (output, ctx) keeps its keys: a ``file`` there is the machine's, not a server path."""
    if isinstance(value, list):
        return [_run_for_reader(item) for item in value]
    if not isinstance(value, dict):
        return value
    found = {key: _run_for_reader(item) for key, item in value.items()}
    if _ENGINE_ERROR <= found.keys() or _GUARD_RECORD <= found.keys():
        if isinstance(found.get("file"), str):
            found["file"] = Path(found["file"]).name
        if isinstance(found.get("data"), dict) and "traceback" in found["data"]:
            found["data"] = {key: item for key, item in found["data"].items() if key != "traceback"}
    return found


def _one_file(machine: dict[str, Any], rel: Any) -> dict[str, Any]:
    """get_machine's answer with only the file ``rel`` of its tree, whole (API-9); versions of every file."""
    files = machine.get("files") or {}
    if not isinstance(rel, str) or rel not in files:
        raise ServiceError(404, f"{rel!r} is no file of machine {machine.get('id')}: one of {', '.join(sorted(files))}")
    return {**machine, "files": {rel: files[rel]}}


def _small_files(machine: dict[str, Any]) -> dict[str, Any]:
    """get_machine's answer within its bound (API-9): the root file always; every other file larger than
    FILE_CHARS, or past the budget (the largest first), left out with its size -- ``file=<path>`` reads it."""
    files = dict(machine.get("files") or {})
    root = machine.get("root_file")
    total = _size({**machine, "files": files})
    left: dict[str, int] = {}
    for rel in sorted((rel for rel in files if rel != root), key=lambda rel: -len(files[rel])):
        if len(files[rel]) <= FILE_CHARS and total <= ANSWER_CHARS:
            break
        total -= _size(files[rel])
        left[rel] = len(files.pop(rel))
    if not left:
        return machine
    return {**machine, "files": files, "left_out": left,
            "left_out_hint": "large files left out (characters): get_machine(machine_id, file=<path>) reads one; "
                             "save_machine takes only the files you change"}


def _hidden(value: Any, tokens: set[str]) -> Any:
    """``value`` with every one of ``tokens`` replaced by <hidden>, wherever a text holds it."""
    if not tokens:
        return value
    if isinstance(value, str):
        for token in tokens:
            value = value.replace(token, "<hidden>")
        return value
    if isinstance(value, dict):
        return {(_hidden(key, tokens) if isinstance(key, str) else key): _hidden(item, tokens)
                for key, item in value.items()}
    if isinstance(value, list):
        return [_hidden(item, tokens) for item in value]
    return value


def _choice(params: dict[str, Any], key: str, choices: tuple[str, ...]) -> str:
    """One of ``choices``; the first when the argument is missing."""
    value = params.get(key) or choices[0]
    if value not in choices:
        raise ServiceError(422, f"{key} must be one of {', '.join(choices)}, not {value!r}")
    return value


def _counts(problems: list[dict[str, Any]]) -> str:
    errors = sum(1 for p in problems if p["level"] == "error")
    return f"{errors} error(s), {len(problems) - errors} warning(s)"


def _summary(row: dict[str, Any], *, full_output: bool = False) -> dict[str, Any]:
    view = row.get("view") or {}
    frames = view.get("frames") or []
    root = frames[0] if frames else {}
    debug = row.get("debug") or {}
    return {"run_status": row.get("status"), "state": row.get("final_state") or root.get("state"),
            "output": row.get("output") if full_output else _capped(row.get("output"), OUTPUT_CHARS),
            "error": _capped(row.get("error"), ROW_CHARS),
            # what the debugger holds: its out and error cut like a journal row's (DBG-2)
            "paused": _held(debug.get("paused")),
            **({"next": NEXT_SLOT if row.get("status") == "waiting" and view.get("slot_waits")
                else NEXT_TIMER if _timed(row) else NEXT[row["status"]]} if row.get("status") in NEXT
               else {"next": NEXT_RESUMABLE if (row.get("error") or {}).get("resumable") else NEXT_INTERNAL}
               if row.get("status") == "failed" and resumable_failure(row.get("error"))
               else {}),
            "accepts": [{"frame": f.get("prefix", ""), "events": f.get("accepts")} for f in frames if f.get("accepts")],
            **({"mocks_unused": view["mocks_unused"]} if view.get("mocks_unused") else {})}


def _timed(row: dict[str, Any]) -> bool:
    """Whether a run waits without taking an event: in a timer state (after), it goes on by itself."""
    frames = (row.get("view") or {}).get("frames") or []
    return row.get("status") == "waiting" and not any(frame.get("accepts") for frame in frames)
