"""Reading what Godot prints: errors with their locations, load failures once, add-on noise out."""

from __future__ import annotations

import re
from typing import Any

#: How Godot starts an error block on stderr. Everything indented after it
#: belongs to that block: an ``at:`` line and, for script errors, a backtrace.
#: Four logger types (error, warning, script, shader), each with a USER
#: variant for push_error/push_warning from GDScript.
_ERROR_HEAD = re.compile(
    r"^(USER SHADER ERROR|SHADER ERROR|USER SCRIPT ERROR|SCRIPT ERROR|"
    r"USER ERROR|ERROR|USER WARNING|WARNING): (.*)$")


#: ``(res://main.gd:4)`` at the end of an ``at:`` or backtrace line.
_LOCATION = re.compile(r"\(([^()]+):(\d+)\)\s*$")


#: Resource loader messages carry their own location up front:
#: ``res://enemy.tscn:4 - ext_resource, invalid UID: …``. That is the place
#: the agent needs, not the frame that called load().
_MESSAGE_LOCATION = re.compile(r"^((?:res|user)://[^\s:]+):(\d+) - ")


_BANNER = re.compile(r"^Godot Engine v\S+ - https://godotengine\.org\s*$")


def parse_godot_stderr(text: str) -> list[dict[str, Any]]:
    """Godot's stderr as a list of error blocks (see ``split_godot_stderr``)."""
    return split_godot_stderr(text)[0]


def split_godot_stderr(text: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Godot's stderr as error blocks, plus every line that belongs to none.

    Each block is ``kind`` (ERROR / SCRIPT ERROR / SHADER ERROR / WARNING …),
    ``message``, and where it happened: ``file``/``line`` prefer the first
    *script* location in the backtrace over the C++ ``at:`` line, because
    ``push_error`` always reports ``variant_utility.cpp`` as its ``at:`` and
    the line the agent needs is ``res://main.gd:4`` one frame below.

    The second element is what the block parser did NOT consume: a crash
    handler's backtrace, ``printerr()`` output, anything unprefixed. A
    crashed game prints no ``ERROR:`` at all, so dropping these lines would
    turn a crash into "exit -1073741819, 0 errors" and nothing else.
    """
    blocks: list[dict[str, Any]] = []
    rest: list[str] = []
    current: dict[str, Any] | None = None
    for raw in text.splitlines():
        head = _ERROR_HEAD.match(raw)
        if head:
            current = {"kind": head.group(1), "message": head.group(2).strip(),
                       "file": None, "line": None, "at": None}
            own = _MESSAGE_LOCATION.match(current["message"])
            if own:
                current["file"], current["line"] = own.group(1), int(own.group(2))
                current["_message_location"] = True
            blocks.append(current)
            continue
        if current is None or not raw[:1].isspace():
            # An unindented line ends the block it follows.
            current = None
            if raw.strip():
                rest.append(raw.rstrip())
            continue
        stripped = raw.strip()
        loc = _LOCATION.search(stripped)
        if stripped.startswith("at:") and current["at"] is None:
            current["at"] = stripped[3:].strip()
        if current.get("_message_location"):
            continue
        if loc and current["file"] is None and _is_script(loc.group(1)):
            current["file"], current["line"] = loc.group(1), int(loc.group(2))
        elif loc and current["file"] is None and stripped.startswith("at:"):
            # No script frame yet; keep the engine location so the block is
            # not silent, and let a later script frame replace it.
            current["file"], current["line"] = loc.group(1), int(loc.group(2))
            current["_engine_location"] = True
        elif loc and current.get("_engine_location") and _is_script(loc.group(1)):
            current["file"], current["line"] = loc.group(1), int(loc.group(2))
            current.pop("_engine_location")
    for block in blocks:
        block.pop("_engine_location", None)
        block.pop("_message_location", None)
    return blocks, rest


def _is_script(path: str) -> bool:
    return path.endswith((".gd", ".tscn", ".tres", ".cs"))


_LOAD_FAILED = re.compile(r'^Failed to load script "([^"]+)"')


def dedupe_load_failures(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One parse error, one block.

    Measured: a script that does not parse produces TWO blocks -- the
    ``SCRIPT ERROR`` with the line, and right after it an ``ERROR: Failed to
    load script "res://x.gd"`` whose backtrace points at whoever called
    ``load()``. The second carries nothing the first does not, and counting
    it reports "2 errors" for one mistake. Dropped when its file already has
    a SCRIPT ERROR block.
    """
    parse_failed = {b["file"] for b in blocks if b["kind"].endswith("SCRIPT ERROR") and b["file"]}
    kept = []
    for block in blocks:
        match = _LOAD_FAILED.match(block["message"]) if block["kind"] == "ERROR" else None
        if match and match.group(1) in parse_failed:
            continue
        kept.append(block)
    return kept


#: Editor-mode runs (--import, --export-*) print a progress bar per step,
#: with ANSI colour codes. Noise for the agent, dropped from ``output``.
_PROGRESS = re.compile(r"^\[\s*\d+% \]")


def _is_addon_noise(block: dict[str, Any]) -> bool:
    """Our own addon complaining that the port is taken.

    Every run that loads the project in EDITOR mode -- ``--import`` and
    ``--export-*`` -- starts the bundled EditorPlugin, which tries to bind
    the port a running editor already holds and pushes an error. It says
    nothing about the project, but it lands in the same stderr as real
    errors, so it failed exports outright and made clean imports look
    broken. Kept as a warning; nothing is dropped.
    """
    return block["message"].startswith("[godot-mcp] Failed to start server on ")


def _clean_stdout(stdout: str) -> str:
    lines = [ln for ln in stdout.splitlines()
             if not _BANNER.match(ln) and not _PROGRESS.match(ln)]
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines).rstrip()
