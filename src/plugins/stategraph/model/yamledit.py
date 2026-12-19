"""Comment-preserving edits of a machine file: the operations behind the panel's graph editor.

``apply_op(text, op)`` returns the new text of the root machine file. Every operation first changes the round-trip
document; the new text must then read back as exactly that document, or the operation refuses. How the text is
written, in order of preference:

- **Lines.** Removing or moving a whole node (a state, a transition) cuts and pastes its lines, together with the
  comment lines right above it at its own column; replacing a state's body puts the text the author typed there,
  indented to its place. Everything else stays byte-exact.
- **Splice.** Other edits render the document with ruamel and take from that rendering only the lines the edit
  changed (``agent_editor.yaml_text.splice``, the same three-way merge its editor writes config files with).
- **ruamel's rendering** of the whole document, when neither of the above reads back right (an unusual layout,
  a flow-style list). Comments survive it, the file's spacing may not.

An invalid operation raises ``EditError`` with a message for the author; the file text is never half-edited.
Operations keep the machine loadable, not valid: a transition to a state that is removed later, or an ``initial``
that names a removed state, is left to the validator, which says so where the author can see it.

The operations are here; finding states and transitions in the document and writing an edit back into the
text (``_Edit``, the renderings, the read-back) are in ``yamledit_text``.
"""

from __future__ import annotations

import ast
import textwrap
from typing import Any, Callable, Optional

from ruamel.yaml.comments import CommentedMap, CommentedSeq, merge_attrib
from ruamel.yaml.error import CommentMark
from ruamel.yaml.tokens import CommentToken

from .code import CodeError, scan_template, state_literals
from .loader import to_plain
from .yamledit_text import (
    _NAME,
    EditError,
    _beyond,
    _check_target,
    _Edit,
    _like,
    _new_name,
    _node,
    _parse,
    _plain_lines,
    _shared,
    _State,
    _state_body,
    _states,
    _transition,
    _transitions,
)

STATE_TYPES = ("state", "choice", "junction", "final")
TRANSITION_FIELDS = ("trigger", "target", "guard", "effect", "description")
#: What the inspector's forms set with update_state / update_machine; structure (states, transitions, initial) has
#: its own operations, and a machine's id is its file name.
STATE_FIELDS = ("type", "description", "entry", "exit", "max_visits", "timeout", "after", "status", "output", "finally",
                "do")
MACHINE_FIELDS = ("title", "description", "group", "vars_from", "limits", "resume", "params", "events", "context",
                  "vars", "imports", "machines", "resources", "finally", "agent")
#: The edits one batch may hold (a batch of 100 removes on a 1000-line machine takes about 10 s).
MAX_BATCH = 100


def apply_op(text: str, op: dict[str, Any]) -> str:
    """The machine file ``text`` with the edit ``op`` (``{"op": "add_state", ...}``) applied."""
    if not isinstance(op, dict):
        raise EditError("an edit is an object {op: <operation>, ...}")
    name = op.get("op")
    handler = _OPS.get(name) if isinstance(name, str) else None
    if handler is None:
        raise EditError(f"unknown edit {name!r}; one of: {', '.join(_OPS)}")
    return handler(_Edit(text), op)


# ------------------------------------------------------------------ operations

def _add_state(edit: "_Edit", op: dict[str, Any]) -> str:
    name = _new_name(edit, op.get("name"))
    state_type = op.get("type") or "state"
    if state_type not in STATE_TYPES:
        raise EditError(f"type {state_type!r}: one of {', '.join(STATE_TYPES)}")
    activity = op.get("do")
    if activity is not None and (not isinstance(activity, dict) or state_type != "state"):
        raise EditError("do is a mapping with one activity kind, and only a simple state has one")
    body = CommentedMap()
    if state_type != "state":
        body["type"] = state_type
    if activity is not None:
        body["do"] = _node(activity)
    parent = op.get("parent")
    if parent is None:
        edit.untied(f"add state {name!r}", edit.doc["states"])
        edit.doc["states"][name] = body
        return edit.result()
    holder = _state_body(edit.state(parent))
    if holder.get("type", "state") != "state" or "do" in holder:
        raise EditError(f"{parent!r} cannot hold states: only a simple state without do becomes a composite")
    region = holder.get("states")
    edit.untied(f"add state {name!r} to {parent!r}", holder, region)
    if isinstance(region, CommentedMap) and region:
        region[name] = body
    else:
        # the first child makes the state a composite; its keys go before the transitions, where readers look
        for stale in ("initial", "states"):  # an empty region and its initial, left from an earlier removal
            holder.pop(stale, None)
        at = list(holder).index("transitions") if "transitions" in holder else len(holder)
        holder.insert(at, "initial", name)
        holder.insert(at + 1, "states", CommentedMap([(name, body)]))
    return edit.result()


def _remove_state(edit: "_Edit", op: dict[str, Any]) -> str:
    found = edit.state(op.get("name"))
    gone = {found.name} | {inner.name for inner in _states(found.body)}
    removals: list[tuple[Any, Any]] = []
    for state in edit.states():
        if state.name in gone:
            continue
        seq = _transitions(state.body)
        doomed = [index for index, item in enumerate(seq) if isinstance(item, dict) and item.get("target") in gone]
        if doomed and len(doomed) == len(seq):
            removals.append((state.body, "transitions"))
        else:
            removals.extend((seq, index) for index in doomed)
    _keeps_one(found)
    removals.append((found.region, found.name))
    edit.untied(f"remove state {found.name!r}", *(container for container, _ in removals))
    blocks = [edit.block(container, key) for container, key in removals]
    for container, key in sorted(removals, key=lambda pair: pair[1] if isinstance(pair[1], int) else 0, reverse=True):
        del container[key]
    return edit.result(cut=blocks)


def _keeps_one(found: _State) -> None:
    """Refuse to take the last state out of its region: a machine needs one, and a composite would turn into a
    simple state -- one that waits, where the author drew a composite."""
    if len(found.region) > 1:
        return
    if found.parent is None:
        raise EditError("a machine needs at least one state: this is its last one")
    raise EditError(f"{found.name!r} is the last state in {found.parent!r}, and a composite keeps one: add or move "
                    f"another state into it first, or remove {found.parent!r}")


def _move_state(edit: "_Edit", op: dict[str, Any]) -> str:
    """State ``name`` into the state ``into`` -- a composite, or a simple state without do, which becomes one -- as
    its last state; ``into`` null: to the top level. Transitions keep their targets: names are unique within a
    machine. When it was its region's initial, the initial follows it into the composite it went into, if that
    lies in the region, else names the first state left there that is no final (``_successor``). Only planned
    lines write it: a rendering would take the state's comments along wrongly, and reads back all the same."""
    found = edit.state(op.get("name"))
    into = op.get("into")
    target = None
    if into is None:
        holder, place = edit.doc, "the top level"
    else:
        target = edit.state(into)
        if target.name == found.name or target.name in {inner.name for inner in _states(found.body)}:
            raise EditError(f"{found.name!r} cannot go into itself or a state inside it")
        holder, place = _state_body(target), repr(target.name)
        if holder.get("type", "state") != "state" or "do" in holder:
            raise EditError(f"{target.name!r} cannot hold states: only a simple state without do becomes a composite")
    region = holder.get("states")
    if region is found.region:
        raise EditError(f"{found.name!r} is in {place} already")
    _keeps_one(found)
    what = f"move state {found.name!r} into {place}"
    edit.untied(what, found.region, found.owner, holder, *([region] if isinstance(region, CommentedMap) else []))
    if edit.tied(found.body, whole=True):
        raise EditError(_shared(what))
    body = found.region[found.name]
    successor = _successor(edit, found, target) if found.owner.get("initial") == found.name else None
    lines = edit.relocate(found, target, holder, successor)
    del found.region[found.name]
    if successor is not None:
        found.owner["initial"] = _like(found.owner["initial"], successor)
    if isinstance(region, CommentedMap) and region:
        region[found.name] = body
    else:
        # the first state makes it a composite; its keys go before the transitions, where readers look
        for stale in ("initial", "states"):
            holder.pop(stale, None)
        at = list(holder).index("transitions") if "transitions" in holder else len(holder)
        holder.insert(at, "initial", found.name)
        holder.insert(at + 1, "states", CommentedMap([(found.name, body)]))
    return edit.result(lines=lines, render=False)


def _successor(edit: "_Edit", found: _State, target: Optional[_State]) -> Optional[str]:
    """The region's new initial when its initial state ``found`` moves into ``target``: the state of the region
    that now holds it (the composite it went into, as group_states does), else the first state left there that is
    no final -- a final as initial would end the region the moment it is entered. None (the initial keeps naming
    the moved state, and SG002 asks the author) when only finals are left."""
    node = target
    while node is not None and node.region is not found.region:
        node = edit.state(node.parent) if node.parent is not None else None
    if node is not None:
        return node.name
    return next((key for key, body in found.region.items()
                 if key != found.name and not (isinstance(body, dict) and body.get("type") == "final")), None)


def _rename_state(edit: "_Edit", op: dict[str, Any]) -> str:
    found = edit.state(op.get("old"))
    new = _new_name(edit, op.get("new"))
    edit.untied(f"rename state {found.name!r}", found.region)
    position = list(found.region).index(found.name)
    comment = found.region.ca.items.get(found.name)
    del found.region[found.name]
    found.region.insert(position, new, found.body)
    if comment is not None:
        found.region.ca.items[new] = comment
    for owner in [edit.doc] + [state.body for state in edit.states() if isinstance(state.body, CommentedMap)]:
        if owner.get("initial") == found.name:
            owner["initial"] = _like(owner["initial"], new)
    for state in edit.states():
        for item in _transitions(state.body):
            if isinstance(item, CommentedMap) and item.get("target") == found.name:
                item["target"] = _like(item["target"], new)
    # code that names it (run.visits["x"], run.state == "x"); a machine of `machines:` has states of its own
    _rename_in_code(edit.doc, found.name, new, skip=("machines",))
    return edit.result()


def _rename_in_code(node: Any, old: str, new: str, skip: tuple[str, ...] = ()) -> None:
    """Rewrite the state name ``old`` where code fields and templates below ``node`` compare with it (``skip``:
    keys of ``node`` left alone)."""
    items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
    for key, value in list(items):
        if key in skip or (isinstance(node, CommentedMap) and not node._unmerged_contains(key)):
            continue  # merged in (<<): renamed where the mapping it comes from stands
        if isinstance(value, str):
            text = _renamed_code(value, old, new)
            if text != value:
                node[key] = _like(value, text)
        elif isinstance(value, (dict, list)):
            _rename_in_code(value, old, new)


def _renamed_code(text: str, old: str, new: str) -> str:
    """``text`` with every state-name literal ``old`` in its code renamed: the whole text as Python, or each
    ``{{ }}`` of a template."""
    if "{{" in text:
        try:
            parts = [(start + 2, text[start + 2:end - 2]) for start, end, _ in scan_template(text)]
        except CodeError:
            return text
    else:
        parts = [(0, text)]
    spans = [(offset + start, offset + end) for offset, source in parts
             for start, end, name in state_literals(source) if name == old]
    for start, end in sorted(spans, reverse=True):
        token = text[start:end]
        quote = min(at for at in (token.find("'"), token.find('"')) if at >= 0)  # after a prefix (r, u)
        text = text[:start] + token[:quote] + token[quote:].replace(old, new, 1) + text[end:]
    return text


def companion_mentions(source: str, name: str) -> list[int]:
    """Lines of a companion module with the string ``name`` -- what a rename of the state ``name`` leaves as it
    was (code there may read run.visits under another name): the rename's answer lists them."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    return sorted({node.lineno for node in ast.walk(tree) if isinstance(node, ast.Constant) and node.value == name})


def _set_state(edit: "_Edit", op: dict[str, Any]) -> str:
    found = edit.state(op.get("name"))
    source = op.get("yaml")
    if not isinstance(source, str):
        raise EditError("yaml: the state's mapping as YAML text")
    shown = edit.value_text(found.region, found.name)
    fragment = textwrap.dedent(source).strip("\n")
    lines = edit.replace_body(found.region, found.name, fragment)
    if lines is not None:
        # read in its place in the file: an alias of an anchor elsewhere resolves, an anchor of its own reaches the
        # aliases after it; the typed lines are then the result as they stand
        try:
            doc = _parse(edit._join(lines), "the state's YAML")
        except EditError as exc:  # a state tied to another place: most likely an anchor it held is gone
            if edit.tied(found.body, whole=True):
                raise EditError(f"{_shared(f'state {found.name!r}')} ({exc.message})") from None
            raise
        if not isinstance(doc, CommentedMap) or not isinstance(doc.get("states"), CommentedMap):
            raise EditError("the state's YAML breaks the file around it (check its indentation)")
        bodies = {state.name: state.body for state in _states(doc)}
        if found.name not in bodies:  # a quote or an indentation ran past it and took it
            raise EditError(_beyond(found.name))
        body = bodies[found.name]
        if body is None:  # a typed null: the machine would not load
            raise EditError("the state's YAML must be a mapping (type, do, transitions, ...)")
    else:  # a layout the lines cannot stand in for: the text alone, rendered into the file
        doc = None
        # with its final newline, as replace_body writes it: a `|` block at the end keeps the newline it ends with
        body = _parse(fragment + "\n", "the state's YAML") if fragment.strip() else None
    if body is None:
        body = CommentedMap()
    if not isinstance(body, CommentedMap):
        raise EditError("the state's YAML must be a mapping (type, do, transitions, ...)")
    current = to_plain(found.body) if found.body is not None else {}
    if to_plain(body) == current and _plain_lines(fragment) in [_plain_lines(text) for text in shown]:
        return edit.text  # applied as shown: the file stays byte-exact, an inline comment included
    # an anchor or alias in it: the typed lines keep them, or the edit is refused
    tied = f"state {found.name!r}" if edit.tied(found.body, whole=True) else ""
    found.region[found.name] = body  # the old document with this state's value new, nothing else
    if doc is not None:
        # the typed lines read as a new file; it must be that document: an anchor the text keeps or reuses
        # reaches other states, a quote or an indentation can run past the state
        if to_plain(edit.doc) != to_plain(doc):
            raise EditError(_shared(tied) if tied else _beyond(found.name))
        edit.doc = doc
    return edit.result(lines=lines, tied=tied)


def _add_transition(edit: "_Edit", op: dict[str, Any]) -> str:
    found = edit.state(op.get("source"))
    fields = {key: op.get(key) for key in TRANSITION_FIELDS if op.get(key) not in (None, "")}
    _check_target(edit, fields.get("target"))
    item = CommentedMap((key, _node(fields[key])) for key in TRANSITION_FIELDS if key in fields)
    body = _state_body(found)
    seq = body.get("transitions")
    edit.untied(f"state {found.name!r}", seq)
    edit.untied_key(f"state {found.name!r}", body, "transitions")
    if isinstance(seq, CommentedSeq):
        seq.append(item)
    else:
        body["transitions"] = CommentedSeq([item])
    return edit.result()


def _update_transition(edit: "_Edit", op: dict[str, Any]) -> str:
    found, seq, index = _transition(edit, op)
    fields = op.get("fields")
    if not isinstance(fields, dict) or not fields:
        raise EditError("fields: an object of transition keys to set (null removes one)")
    unknown = sorted(set(fields) - set(TRANSITION_FIELDS))
    if unknown:
        raise EditError(f"unknown transition keys {', '.join(unknown)}; they are {', '.join(TRANSITION_FIELDS)}")
    item = seq[index]
    if not isinstance(item, CommentedMap):
        raise EditError(f"transition {index} of {found.name!r} is not a mapping; fix it in the YAML tab")
    if fields.get("target") is not None:
        _check_target(edit, fields["target"])
    merged_from = list(getattr(item, merge_attrib, None) or [])  # the mappings it merges
    for key, value in fields.items():  # an item that merges another: its own keys only
        edit.untied_key(f"state {found.name!r}", item, key)
        if value in (None, "") and key in item and any(key in source for source in merged_from):
            raise EditError(f"state {found.name!r}: without its own {key}, the transition takes the one it merges; "
                            "edit it in the YAML tab")
    for key, value in fields.items():
        if value is None or value == "":
            item.pop(key, None)
        elif key in item:
            item[key] = _like(item[key], value) if isinstance(value, str) and "\n" not in value else _node(value)
        else:
            item[key] = _node(value)
    return edit.result()


def _remove_transition(edit: "_Edit", op: dict[str, Any]) -> str:
    found, seq, index = _transition(edit, op)
    container, key = (found.body, "transitions") if len(seq) == 1 else (seq, index)
    blocks = [edit.block(container, key)]
    del container[key]
    return edit.result(cut=blocks)


def _move_transition(edit: "_Edit", op: dict[str, Any]) -> str:
    found, seq, index = _transition(edit, op)
    to = op.get("to")
    if not isinstance(to, int) or isinstance(to, bool) or not 0 <= to < len(seq):
        raise EditError(f"to: a position from 0 to {len(seq) - 1}")
    if to == index:
        return edit.text
    lines = edit.move_item(seq, index, to)
    # an anchor or a merge in the list: only the moved lines keep them where they are (an alias above its anchor
    # does not read; a rendering would move the anchor into another item)
    tied = f"state {found.name!r}" if edit.tied(seq, whole=True) else ""
    item = seq[index]
    del seq[index]
    seq.insert(to, item)
    return edit.result(lines=lines, tied=tied)


def _set_initial(edit: "_Edit", op: dict[str, Any]) -> str:
    found = edit.state(op.get("name"))
    parent = op.get("parent")
    if parent is not None and parent != found.parent:
        raise EditError(f"{found.name!r} is not a direct child of {parent!r}; initial names a direct child")
    owner = found.owner
    edit.untied(f"initial {found.name!r}", owner)
    if "initial" in owner:
        owner["initial"] = _like(owner["initial"], found.name)
    else:
        owner.insert(list(owner).index("states"), "initial", found.name)
    return edit.result()


def _group_states(edit: "_Edit", op: dict[str, Any]) -> str:
    """States side by side into a new composite ``name`` at the first one's place, in their order there. An initial
    that named one of them names the composite, whose own initial is that state (else the first of them).
    Transitions keep their targets: names are unique within a machine, and a transition may cross composites."""
    names = op.get("names")
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names) \
            or len(set(names)) != len(names):
        raise EditError("names: the states to group, each once")
    found = [edit.state(n) for n in names]
    name = _new_name(edit, op.get("name"))
    region, owner = found[0].region, found[0].owner
    if any(state.region is not region for state in found):
        raise EditError("the states to group sit side by side: all at the top level, or all in one composite")
    what = f"group into {name!r}"
    edit.untied(what, region)
    if edit.tied(*(state.body for state in found), whole=True):
        raise EditError(_shared(what))
    keys = [key for key in region if key in names]
    entered = owner.get("initial") in keys
    if entered:  # the owner's initial follows (set_initial below): refused here, under this edit's name
        edit.untied(what, owner)
    first = str(owner["initial"]) if entered else str(keys[0])
    lines = edit.regroup(region, keys, name, first)  # planned on the unedited document
    inner = CommentedMap((key, region[key]) for key in keys)
    at = list(region).index(keys[0])
    for key in keys:
        del region[key]
    region.insert(at, name, CommentedMap([("initial", first), ("states", inner)]))
    text = edit.result(lines=lines)
    return apply_op(text, {"op": "set_initial", "name": name}) if entered else text


def _update_state(edit: "_Edit", op: dict[str, Any]) -> str:
    """Keys of a state and of its activity: ``fields`` {key: value}, ``do`` {key: value}; null or "" removes one,
    ``{"$yaml": text}`` is a value typed as YAML (an object). Another activity kind is its key set and the old one's
    removed: ``{"agent": null, "task": null, "decide": "noul", ...}``."""
    found = edit.state(op.get("name"))
    fields, activity = op.get("fields") or {}, op.get("do")
    if not isinstance(fields, dict) or not (activity is None or isinstance(activity, dict)) or not (fields or activity):
        raise EditError("fields: state keys to set (null removes one); do: keys of its activity to set")
    unknown = sorted(set(fields) - set(STATE_FIELDS))
    if unknown:
        raise EditError(f"unknown state keys {', '.join(unknown)}; they are {', '.join(STATE_FIELDS)}")
    if fields.get("type") not in (None, "", *STATE_TYPES):
        raise EditError(f"type {fields['type']!r}: one of {', '.join(STATE_TYPES)}")
    what = f"state {found.name!r}"
    body = _state_body(found)
    for key, value in fields.items():
        if key == "type" and value == "state":
            value = None  # the default: no key
        _put(edit, what, body, key, _value(value, key), before=("transitions", "states"))
    if activity:
        from plugins.stategraph.kinds.base import REGISTRY  # the kind keys go first, where readers look

        do = body.get("do")
        if do is None:
            do = CommentedMap()
        elif not isinstance(do, CommentedMap):
            raise EditError(f"{what}: its do is not a mapping; fix it in the YAML tab")
        else:  # an activity another state aliases: _put refuses each key (untied_key)
            edit.untied_key(what, body, "do")
        for key, value in activity.items():
            _put(edit, what, do, str(key), _value(value, f"do.{key}"), first=key in REGISTRY)
        if not do:
            _put(edit, what, body, "do", None)
        elif body.get("do") is not do:  # a new activity (also where `do:` stood empty)
            _put(edit, what, body, "do", do, before=("transitions", "states"))
    return edit.result()


def _update_machine(edit: "_Edit", op: dict[str, Any]) -> str:
    """Top-level keys of the machine, as update_state sets a state's."""
    fields = op.get("fields")
    if not isinstance(fields, dict) or not fields:
        raise EditError("fields: machine keys to set (null removes one)")
    unknown = sorted(set(fields) - set(MACHINE_FIELDS))
    if unknown:
        raise EditError(f"unknown machine keys {', '.join(unknown)}; they are {', '.join(MACHINE_FIELDS)}")
    for key, value in fields.items():
        _put(edit, "the machine", edit.doc, key, _value(value, key), before=("initial", "states"))
    return edit.result()


def _set_note(edit: "_Edit", op: dict[str, Any]) -> str:
    """One note of ``notes:`` -- its text, or none ("" or null removes it; the last one takes ``notes:`` along)."""
    name, text = op.get("name"), op.get("text")
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise EditError(f"name: a note name (lowercase letters, digits and _), not {name!r}")
    if text is not None and not isinstance(text, str):
        raise EditError("text: the note's text")
    text = (text or "").rstrip()
    notes = edit.doc.get("notes")
    if notes is not None and not isinstance(notes, CommentedMap):
        raise EditError("notes: is not a mapping of names to texts: change it in the YAML tab")
    if not text:
        if notes is None or name not in notes:
            raise EditError(f"there is no note {name!r}")
        _put(edit, "notes", notes, name, None)
        if not notes:
            _put(edit, "the machine", edit.doc, "notes", None)
        return edit.result()
    if notes is None:
        _put(edit, "the machine", edit.doc, "notes", CommentedMap(), before=("initial", "states"))
        notes = edit.doc["notes"]
    _put(edit, "notes", notes, name, text)
    return edit.result()


def _value(value: Any, where: str) -> Any:
    """A form's value: "" is none, {"$yaml": text} the nodes the text reads as (its comments kept)."""
    if isinstance(value, dict) and set(value) == {"$yaml"}:
        text = value["$yaml"]
        if not isinstance(text, str):
            raise EditError(f"{where}: $yaml is YAML text")
        return _parse(text, where) if text.strip() else None
    return None if value == "" else value


def _put(edit: "_Edit", what: str, mapping: CommentedMap, key: str, value: Any, *, before: tuple[str, ...] = (),
         first: bool = False) -> None:
    """Set or (None) remove one key of ``mapping``; a new key goes first or before the first of ``before``."""
    edit.untied_key(what, mapping, key)
    old = mapping.get(key)
    if isinstance(old, (CommentedMap, CommentedSeq)) and edit.tied(old, whole=True):
        raise EditError(_shared(f"{what}: {key}"))  # its anchor, or a merge in it: other places see it
    if value is None:
        mapping.pop(key, None)
        return
    node = value if isinstance(value, (CommentedMap, CommentedSeq)) else (
        _like(old, value) if key in mapping and isinstance(value, str) and "\n" not in value else _node(value))
    if key in mapping:
        mapping[key] = node
    else:
        keys = list(mapping)
        at = 0 if first else min((keys.index(name) for name in before if name in mapping), default=len(keys))
        mapping.insert(at, key, node)
    if isinstance(node, (CommentedMap, CommentedSeq)):
        _lead(mapping, key, node, edit.indent)
        edit.typed_comments = True


def _lead(mapping: CommentedMap, key: str, node: Any, indent: tuple[int, int, int]) -> None:
    """The comment lines above the first entry of ``node`` (typed or none) where a file read puts them for a nested
    value: in ``mapping``'s slot of ``key`` -- [2] with the comment on the key's line (the inspector shows it as the
    text's first line, indented to where it stands), else [3]. A text read on its own keeps them only in the node
    itself, which ruamel does not write there, and the slot would keep the old value's comments."""
    first, tokens = (node.ca.comment or [None, None])[0], list((node.ca.comment or [None, None])[1] or [])
    slot = mapping.ca.items.get(key)
    if first is None and not tokens and slot is None:
        return
    if slot is None:
        slot = mapping.ca.items[key] = [None, None, None, None]
    while len(slot) < 4:
        slot.append(None)
    old = slot[2] if isinstance(slot[2], CommentToken) else None
    if (first is None and old is not None and tokens and tokens[0].start_mark.line == 0
            and tokens[0].value.strip() == old.value.split("\n")[0].strip()):
        first = tokens.pop(0)  # a block value: the key line's comment, shown as the text's first line
    column = _value_column(mapping, key, indent[0] if isinstance(node, CommentedMap) else indent[2])
    if first is not None:  # one token: the key line's comment (a flow value's own), then the lines below it
        text = first.value + "".join(" " * (column or 0) + token.value.lstrip(" ") for token in tokens)
        slot[2] = CommentToken(text, (old or first).start_mark, None)
        slot[3] = None
        node.ca.comment = [slot[2], None]
        return
    slot[2] = None  # the typed text has no comment on the key line (or another one: it goes above the first entry)
    slot[3] = [CommentToken(token.value.lstrip(" "), CommentMark(column), None) if column is not None else token
               for token in tokens] or None


def _value_column(mapping: CommentedMap, key: str, step: int) -> Optional[int]:
    """The column of a nested value's first line under ``key``: ``step`` deeper than the key (a key of the mapping
    where ``key`` is new)."""
    try:
        column = mapping.lc.key(key)[1] if key in mapping.lc.data else mapping.lc.key(next(iter(mapping.lc.data)))[1]
    except (KeyError, AttributeError, TypeError, StopIteration):
        return None
    return column + step


def _batch(edit: "_Edit", op: dict[str, Any]) -> str:
    """Several edits as one (one undo step in the panel): each on the text the one before it left, all or none.
    Each renders the file anew, so a batch holds at most MAX_BATCH of them."""
    ops = op.get("ops")
    if not isinstance(ops, list) or not ops:
        raise EditError("ops: a list of edits")
    if len(ops) > MAX_BATCH:
        raise EditError(f"a batch holds at most {MAX_BATCH} edits, not {len(ops)}")
    text = edit.text
    for number, sub in enumerate(ops, 1):
        if isinstance(sub, dict) and sub.get("op") == "batch":
            raise EditError("a batch holds no batch")
        try:
            text = apply_op(text, sub)
        except EditError as exc:
            raise EditError(f"edit {number} of {len(ops)}: {exc.message}") from None
    return text


_OPS: dict[str, Callable[["_Edit", dict[str, Any]], str]] = {
    "batch": _batch,
    "add_state": _add_state,
    "remove_state": _remove_state,
    "rename_state": _rename_state,
    "set_state": _set_state,
    "add_transition": _add_transition,
    "update_transition": _update_transition,
    "remove_transition": _remove_transition,
    "move_transition": _move_transition,
    "set_initial": _set_initial,
    "group_states": _group_states,
    "move_state": _move_state,
    "update_state": _update_state,
    "update_machine": _update_machine,
    "set_note": _set_note,
}
