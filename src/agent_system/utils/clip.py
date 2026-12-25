"""Bounding what goes back to a model or onto a status line, for plugins that front another program."""
from __future__ import annotations

import json
from typing import Any

__all__ = ["STATUS_LINE_LIMIT", "clip_value", "middle_cut"]

#: What the status bus shows of one line (agent_system/tools/base.py caps there).
STATUS_LINE_LIMIT = 140


def middle_cut(line: str, limit: int = STATUS_LINE_LIMIT) -> str:
    """``line`` at most ``limit`` characters, cut in the middle: the reason of a failure is at the end."""
    if len(line) <= limit:
        return line
    keep = limit - 5
    return line[: keep // 2] + " … " + line[-(keep - keep // 2):]


def _size(value: Any) -> int:
    return len(json.dumps(value, default=str))


def _cut(text: str, budget: int) -> str:
    """The head of ``text`` whose JSON is at most ``budget`` characters: an ``ü`` counts six."""
    text = text[:budget]
    while text and _size(text) > budget:
        text = text[: len(text) * budget // _size(text)]
    return text


def clip_value(value: Any, limit: int) -> tuple[Any, str]:
    """``value`` within ``limit`` characters of JSON, and a note of what was dropped (``""``: nothing).

    A dict stays a dict: its longest lists are halved until the whole fits (``<key>_omitted`` counts the dropped
    entries), then long strings are cut, then the biggest nested values serialised and cut, then the biggest fields
    dropped; scalars stay. A list is halved; a string, or anything else, is cut.
    """
    marker = f"…[truncated at {limit} characters]"
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    if len(text) <= limit:
        return value, ""
    if isinstance(value, str):
        return value[:limit] + "\n" + marker, f"string cut to {limit} characters"
    if isinstance(value, dict):
        trimmed = dict(value)
        notes = []
        lists = sorted((k for k, v in trimmed.items() if isinstance(v, list)),
                       key=lambda k: len(trimmed[k]), reverse=True)
        for key in lists:
            items = trimmed[key]
            # Halved, down to none: one entry at a time would serialise the mapping thousands of times.
            while items and _size(trimmed) > limit:
                items = items[: len(items) // 2]
                trimmed[key] = items
                trimmed[f"{key}_omitted"] = len(value[key]) - len(items)
            if f"{key}_omitted" in trimmed:
                notes.append(f"{key}: {trimmed[f'{key}_omitted']} of {len(value[key])} entries omitted")
            if _size(trimmed) <= limit:
                return trimmed, "; ".join(notes)
        budget = limit // 4
        for key, item in trimmed.items():
            if isinstance(item, str) and _size(item) > budget:
                trimmed[key] = _cut(item, budget) + marker
                notes.append(f"{key}: string cut to at most {budget} characters")
        # Still over: a nested structure (a scene tree is a dict of dicts). Its biggest values become cut JSON strings;
        # that changes their type, but nothing else bounds them.
        for key in sorted(trimmed, key=lambda k: _size(trimmed[k]), reverse=True):
            if _size(trimmed) <= limit:
                break
            if isinstance(trimmed[key], (dict, list)) and trimmed[key]:
                trimmed[key] = _cut(json.dumps(trimmed[key], default=str), budget) + marker
                notes.append(f"{key}: serialised and cut to {budget} characters")
        # Still over: many fields, none big on its own. The biggest go; scalars stay, a caller reads them (a count, a
        # flag). Sizes are counted per field, not by serialising the mapping again.
        size, omitted, fields = _size(trimmed), 0, len(trimmed)
        droppable = [k for k, v in trimmed.items() if v and isinstance(v, (str, dict, list))]
        for key in sorted(droppable, key=lambda k: _size(trimmed[k]), reverse=True):
            if size <= limit:
                break
            size -= _size(str(key)) + _size(trimmed.pop(key)) + len(": , ")
            omitted += 1
        if omitted:
            notes.append(f"{omitted} of {fields} fields omitted")
        return trimmed, "; ".join(notes) or "oversized scalars kept as they are"
    if isinstance(value, list):
        items = list(value)
        while items and _size(items) > limit:
            items = items[: len(items) // 2]
        return items, f"{len(value) - len(items)} of {len(value)} entries omitted"
    return text[:limit] + "\n" + marker, f"value cut to {limit} characters"
