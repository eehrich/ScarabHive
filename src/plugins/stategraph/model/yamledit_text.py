"""How an edit reaches the file's text: the states and transitions found in it, blocks moved and replaced line by
line, the rendering closest to the file -- comments, order and style kept."""

from __future__ import annotations

import difflib
import io
import re
import textwrap
import warnings
from dataclasses import dataclass
from typing import Any, Iterator, Optional

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq, merge_attrib
from ruamel.yaml.error import ReusedAnchorWarning, YAMLError
from ruamel.yaml.scalarstring import FoldedScalarString, LiteralScalarString, ScalarString

from plugins.agent_editor.yaml_text import splice

from .loader import to_plain, yaml_bounds
from .spec import NAME_PATTERN, check_state_name

#: (mapping, sequence, offset) indentation tried per file; the rendering closest to the file wins.
INDENTS = ((2, 4, 2), (2, 2, 0))
_NAME = re.compile(NAME_PATTERN)


class EditError(ValueError):
    """An operation that cannot be applied; ``message`` says why, for the author."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


@dataclass
class _State:
    name: str
    body: Any                 # the state's mapping (or whatever a broken file holds there)
    region: CommentedMap      # the ``states`` mapping it is a key of
    owner: CommentedMap       # the mapping that holds that region: the machine, or the composite state
    parent: Optional[str]     # the composite's name; None at the top level


def _states(owner: Any, parent: Optional[str] = None) -> Iterator[_State]:
    """Every state below ``owner``, a composite before its children."""
    region = owner.get("states") if isinstance(owner, CommentedMap) else None
    if not isinstance(region, CommentedMap):
        return
    for key, body in region.items():
        yield _State(str(key), body, region, owner, parent)
        yield from _states(body, str(key))


def _transitions(body: Any) -> CommentedSeq:
    seq = body.get("transitions") if isinstance(body, CommentedMap) else None
    return seq if isinstance(seq, CommentedSeq) else CommentedSeq()


def _state_body(found: _State) -> CommentedMap:
    if isinstance(found.body, CommentedMap):
        return found.body
    if found.body is None:  # `name:` with nothing after it
        found.region[found.name] = CommentedMap()
        return found.region[found.name]
    raise EditError(f"state {found.name!r} is not a mapping; fix it in the YAML tab first")


def _transition(edit: "_Edit", op: dict[str, Any]) -> tuple[_State, CommentedSeq, int]:
    found = edit.state(op.get("source"))
    seq = _transitions(found.body)
    index = op.get("index")
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(seq):
        raise EditError(f"{found.name!r} has no transition {index!r}" + (f" (0 to {len(seq) - 1})" if seq else ""))
    item = seq[index]
    edit.untied(f"state {found.name!r}", seq)
    if edit.reached.get(id(item), 0) > 1 or getattr(item, "_ref", None):  # aliased, or merged into another item
        raise EditError(_shared(f"state {found.name!r}"))
    edit.untied_key(f"state {found.name!r}", found.body, "transitions")
    return found, seq, index


def _new_name(edit: "_Edit", name: Any) -> str:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise EditError(f"state name {name!r} must match {NAME_PATTERN} (lowercase, digits, underscore)")
    try:
        check_state_name(name)
    except ValueError as exc:  # finally, resources: the machine would not load
        raise EditError(str(exc)) from None
    if any(state.name == name for state in edit.states()):
        raise EditError(f"a state {name!r} exists already; state names are unique within a machine")
    return name


def _check_target(edit: "_Edit", target: Any) -> None:
    if target is None:
        return
    if not isinstance(target, str) or not any(state.name == target for state in edit.states()):
        raise EditError(f"target {target!r} is no state of this machine")


def _beyond(name: str) -> str:
    return (f"state {name!r}: the typed YAML changes more than this state (an anchor used elsewhere, or a quote or an "
            "indentation that runs past it); edit it in the YAML tab")


def _key_line(name: str) -> re.Pattern:
    """A state's key line: its name plain or quoted, then the rest."""
    key = re.escape(name)
    return re.compile(rf"^( *)(?:{key}|\"{key}\"|'{key}') *:(?P<rest>.*)$")


def _shared(what: str) -> str:
    return (f"{what}: this changes YAML that is shared with another place (an anchor and its alias, or a merge key "
            "<<); edit it in the YAML tab")


def _reached(doc: Any) -> dict[int, int]:
    """How many ways lead to each mapping and sequence of ``doc``; more than one: an alias or a merge shares it
    (everything below a shared node too). The walk expands aliases: ``yaml_bounds`` has bounded that."""
    counts: dict[int, int] = {}

    def walk(node: Any) -> None:
        if isinstance(node, (CommentedMap, CommentedSeq)):
            counts[id(node)] = counts.get(id(node), 0) + 1
            for child in node.values() if isinstance(node, CommentedMap) else node:
                walk(child)

    walk(doc)
    return counts


def _below(node: Any) -> Iterator[Any]:
    """``node`` and every mapping and sequence below it, each once."""
    seen: set[int] = set()
    todo = [node]
    while todo:
        item = todo.pop()
        if isinstance(item, (CommentedMap, CommentedSeq)) and id(item) not in seen:
            seen.add(id(item))
            yield item
            todo.extend(item.values() if isinstance(item, CommentedMap) else item)


def _parse(text: str, what: str) -> Any:
    """Typed YAML as round-trip nodes, bounded like a file; what does not read is an EditError naming ``what``."""
    try:
        with warnings.catch_warnings():
            # a typed anchor under a name the file has already would rebind the aliases after it
            warnings.simplefilter("error", ReusedAnchorWarning)
            doc = _yaml().load(text)
    except ReusedAnchorWarning as exc:
        raise EditError(f"{what} names an anchor the file has already: {exc}") from None
    except YAMLError as exc:
        raise EditError(f"{what} does not parse: {exc}") from None
    except RecursionError:
        raise EditError(f"{what} is nested too deeply to read") from None
    except Exception as exc:  # ruamel's constructor: a merge key that names its own anchor
        raise EditError(f"{what} does not read as YAML: {exc}") from None
    too_big = yaml_bounds(doc)
    if too_big:
        raise EditError(f"{what}: {too_big.removeprefix('YAML: ')}")
    return doc


def _node(value: Any) -> Any:
    """Plain data as round-trip nodes; text over several lines as a ``|`` block."""
    if isinstance(value, dict):
        return CommentedMap((str(key), _node(item)) for key, item in value.items())
    if isinstance(value, list):
        return CommentedSeq(_node(item) for item in value)
    if isinstance(value, str) and "\n" in value:
        return LiteralScalarString(value)
    return value


def _like(old: Any, new: Any) -> Any:
    """``new`` in the quoting ``old`` was written with; a folded text (``>``) folded again at its width."""
    if isinstance(old, FoldedScalarString) and isinstance(new, str):
        return _refold(old, new)
    return type(old)(new) if isinstance(old, ScalarString) and isinstance(new, str) else _node(new)


def _refold(old: FoldedScalarString, new: str) -> FoldedScalarString:
    """``new`` as a folded text broken at spaces no wider than ``old``'s longest line."""
    text = str(old)
    cuts = [0, *(getattr(old, "fold_pos", None) or []), len(text)]
    width = max(b - a for a, b in zip(cuts, cuts[1:]))
    folded = FoldedScalarString(new)
    positions, start = [], 0
    while len(new) - start > width:
        cut = new.rfind(" ", start, start + width + 1)
        if cut <= start:  # a word longer than the line: it stays whole
            cut = new.find(" ", start + width)
            if cut < 0:
                break
        positions.append(cut)
        start = cut + 1
    folded.fold_pos = positions
    return folded


def _yaml(indent: tuple[int, int, int] = INDENTS[0]) -> YAML:
    yaml = YAML(typ="rt")
    yaml.allow_duplicate_keys = False
    yaml.preserve_quotes = True
    yaml.width = 4096  # a long guard stays on its line
    yaml.indent(mapping=indent[0], sequence=indent[1], offset=indent[2])
    return yaml


def _dump(doc: Any, indent: tuple[int, int, int]) -> str:
    buffer = io.StringIO()
    _yaml(indent).dump(doc, buffer)
    return buffer.getvalue()


def _reads_as(text: str, expected: Any) -> bool:
    try:
        doc = _yaml().load(text)
    except Exception:  # YAMLError, RecursionError, or ruamel's constructor
        return False
    return not yaml_bounds(doc) and to_plain(doc) == expected  # a typed anchor may enlarge the aliases after it


def _distance(a: str, b: str) -> int:
    matcher = difflib.SequenceMatcher(None, a.split("\n"), b.split("\n"), autojunk=False)
    return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _split(text: str) -> tuple[list[str], bool]:
    """The lines as ruamel counts them: broken at a newline only (str.splitlines also breaks at U+2028, U+0085)."""
    lines = _LINES.findall(text)
    open_end = bool(lines) and not lines[-1].endswith("\n")
    if open_end:
        lines[-1] += "\n"
    return lines, open_end


def _comment_places(text: str) -> list[tuple[str, str]]:
    """Every whole-line comment with the key (or list item) of the line below it: where a comment stands."""
    places, pending = [], []
    for line in text.split("\n"):
        body = line.strip()
        if body.startswith("#"):
            pending.append(body)
        elif body:
            places.extend((comment, f"{_indent(line)}:{body.split(':')[0]}") for comment in pending)
            pending = []
    return places + [(comment, "") for comment in pending]


_LINES = re.compile(r"[^\n]*\n|[^\n]+\Z")


def _plain_lines(text: str) -> list[str]:
    """A fragment's lines as compared for a no-op: without trailing spaces and the blank lines around them."""
    return [line.rstrip() for line in textwrap.dedent(text).strip("\n").split("\n")]


def _body_end(lines: list[str], line: int, column: int) -> int:
    """End (exclusive) of the lines below ``line`` that sit deeper than ``column``; blank lines after them excluded."""
    end = line + 1
    for index in range(line + 1, len(lines)):
        if not lines[index].strip():
            continue
        if _indent(lines[index]) <= column:
            break
        end = index + 1
    return end


class _Edit:
    """One operation on one file: the document, the file's layout, and the ways to write the result."""

    def __init__(self, text: str):
        self.text = text
        try:
            self.doc = _yaml().load(text)
        except YAMLError as exc:
            raise EditError(f"the file does not parse as YAML ({exc}); fix it in the YAML tab first") from None
        except RecursionError:
            raise EditError("the file is nested too deeply to read as YAML; fix it in the YAML tab first") from None
        except Exception as exc:  # ruamel's constructor: a merge key that names its own anchor
            raise EditError(f"the file does not read as YAML ({exc}); fix it in the YAML tab first") from None
        too_big = yaml_bounds(self.doc)
        if too_big:
            raise EditError(f"{too_big}; fix it in the YAML tab first")
        if not isinstance(self.doc, CommentedMap) or not isinstance(self.doc.get("states"), CommentedMap):
            raise EditError("the file is no machine with states; fix it in the YAML tab first")
        renderings: dict[tuple[int, int, int], str] = {}
        for indent in INDENTS:
            renderings[indent] = _dump(self.doc, indent)
            if renderings[indent] == text:
                break
        else:
            indent = min(renderings, key=lambda setting: _distance(text, renderings[setting]))
        self.indent = indent
        self.base = renderings[indent]  # the unedited document as ruamel writes it: splice's common ancestor
        self.lines, self.open_end = _split(text)
        self.reached = _reached(self.doc)
        self.typed_comments = False  # an edit put typed YAML (with or without comments) in

    def tied(self, *nodes: Any, whole: bool = False) -> bool:
        """Whether YAML ties ``nodes`` to another place of the file: a node reached twice (an anchor and its alias)
        or a mapping in a merge (``<<: *base``). ``whole``: or anything below them."""
        for node in nodes:
            for part in _below(node) if whole else [node]:
                merged = getattr(part, merge_attrib, None) or getattr(part, "_ref", None)  # it merges, or is merged
                if merged or self.reached.get(id(part), 0) > 1:
                    return True
        return False

    def untied(self, what: str, *nodes: Any) -> None:
        """Refuse to change ``nodes`` where YAML ties them to another place: the edit would change that place as
        well, or fail inside ruamel."""
        if self.tied(*nodes):
            raise EditError(_shared(what))

    def untied_key(self, what: str, mapping: Any, key: str) -> None:
        """Refuse to set or remove ``key`` of ``mapping`` where another place sees it: the mapping is reached twice,
        its ``key`` comes through its own merge (``<<: *base``), or a mapping that merges it inherits ``key``. A
        mapping's own key beside a merge is its own business."""
        if not isinstance(mapping, CommentedMap):
            return
        inherited = key in mapping and not mapping._unmerged_contains(key)
        heirs = [other for other in getattr(mapping, "_ref", ()) if not other._unmerged_contains(key)]
        if inherited or heirs or self.reached.get(id(mapping), 0) > 1:
            raise EditError(_shared(what))

    # -- finding
    def states(self) -> Iterator[_State]:
        return _states(self.doc)

    def state(self, name: Any) -> _State:
        for state in self.states():
            if state.name == name:
                return state
        raise EditError(f"no state {name!r} in this machine")

    # -- line work, planned on the unedited text; None where the layout is not plain block style
    def block(self, container: Any, key: Any) -> Optional[tuple[int, int]]:
        """Lines of a mapping entry or a sequence item: the comment lines right above it at its column, its line,
        the deeper lines below."""
        try:
            line, column = container.lc.item(key) if isinstance(container, CommentedSeq) else container.lc.key(key)
        except (KeyError, AttributeError, TypeError):
            return None
        if line >= len(self.lines):
            return None
        if isinstance(container, CommentedSeq):
            head = self.lines[line][:column].rstrip()
            if not head.endswith("-"):
                return None
            column = len(head) - 1
        if self.lines[line][:column].strip():
            return None  # shares its line with something else (a flow collection, a first key after a dash)
        start = line
        while start > 0 and self.lines[start - 1].lstrip().startswith("#") and _indent(self.lines[start - 1]) == column:
            start -= 1
        return start, _body_end(self.lines, line, column)

    def move_item(self, seq: CommentedSeq, index: int, to: int) -> Optional[list[str]]:
        blocks = [self.block(seq, i) for i in range(len(seq))]
        if any(block is None for block in blocks):
            return None
        (start, end), target = blocks[index], blocks[to]
        chunk, rest = self.lines[start:end], self.lines[:start] + self.lines[end:]
        at = target[0] if to < index else target[1] - (end - start)  # type: ignore[index]
        return rest[:at] + chunk + rest[at:]

    def regroup(self, region: CommentedMap, keys: list[str], name: str, initial: str) -> Optional[list[str]]:
        """The lines with the entries ``keys`` of ``region`` (in its order) cut out and put, two levels deeper, under
        a new entry ``name`` -- its initial, then its states -- at the first one's place."""
        blocks = [self.block(region, key) for key in keys]
        if any(block is None for block in blocks):
            return None
        pad, step = " " * region.lc.key(keys[0])[1], " " * self.indent[0]
        chunk = [f"{pad}{name}:\n", f"{pad}{step}initial: {initial}\n", f"{pad}{step}states:\n"]
        for number, (start, end) in enumerate(blocks):  # type: ignore[misc]
            if number and not self.lines[start - 1].strip():
                chunk.append("\n")  # the blank line that parted them
            chunk.extend(f"{step}{step}{line}" if line.strip() else line for line in self.lines[start:end])
        start, end = blocks[0]  # type: ignore[misc]
        lines = self._cut(blocks[1:]) if len(blocks) > 1 else list(self.lines)  # type: ignore[arg-type]
        return lines[:start] + chunk + lines[end:]  # the cut blocks all lie below the first one

    def relocate(self, found: "_State", target: Optional["_State"], holder: CommentedMap,
                 initial: Optional[str]) -> Optional[list[str]]:
        """The lines with ``found``'s entry cut out and put, indented to its new depth, into ``holder`` (the machine,
        or ``target``'s mapping): after its region's last entry -- parted from it by a blank line where that region
        parts its states so --, or, where it has no states yet, as its ``initial`` and ``states`` before its
        transitions. The initial line of the region it leaves names ``initial`` when that is given."""
        moved = self.block(found.region, found.name)
        if moved is None:
            return None
        start, end = moved
        region, head, apart = holder.get("states"), [], False
        try:
            if isinstance(region, CommentedMap) and region:
                last = list(region)[-1]
                after = self.block(region, last)
                if after is None:
                    return None
                column, at = region.lc.key(last)[1], after[1]
                apart = after[0] > 0 and not self.lines[after[0] - 1].strip()
            else:  # a simple state becomes a composite
                keys = list(holder)
                line, column = target.region.lc.key(target.name)  # type: ignore[union-attr]
                if not keys or holder.lc.key(keys[0])[0] == line:
                    return None  # nothing below its key, or a flow mapping on it
                pad = holder.lc.key(keys[0])[1]
                if "transitions" in holder:
                    block = self.block(holder, "transitions")
                    if block is None:
                        return None
                    at = block[0]
                else:
                    at = _body_end(self.lines, line, column)
                head = [f"{' ' * pad}initial: {found.name}\n", f"{' ' * pad}states:\n"]
                column = pad + self.indent[0]
        except (KeyError, AttributeError, TypeError):
            return None  # no line numbers there: not plain block style
        shift = column - found.region.lc.key(found.name)[1]
        chunk = []
        for text in self.lines[start:end]:
            if not text.strip():
                chunk.append(text)
            elif shift >= 0:
                chunk.append(" " * shift + text)
            elif text[:-shift].strip():
                return None  # a line (a block scalar's) shallower than the shift: not plain block style
            else:
                chunk.append(text[-shift:])
        lines = list(self.lines)
        if initial is not None:
            number = found.owner.lc.key("initial")[0]
            match = re.fullmatch(rf"(\s*initial:\s*)(['\"]?){re.escape(found.name)}\2(\s*(?:#.*)?\n?)", lines[number])
            if match is None:
                return None
            lines[number] = f"{match.group(1)}{match.group(2)}{initial}{match.group(2)}{match.group(3)}"
        if start > 0 and not lines[start - 1].strip():  # as _cut: one blank line goes with the entry
            if end < len(lines) and not lines[end].strip():
                end += 1
            elif end == len(lines):
                start -= 1
        # where it goes once it is out: its own place when it was the tail of the entry it now follows
        at = start if start < at < end else at - (end - start) if at >= end else at
        rest = lines[:start] + lines[end:]
        if not head:
            while at > 0 and not rest[at - 1].strip():  # right after that entry, before the blank lines ending it
                at -= 1
        return rest[:at] + head + (["\n"] if apart else []) + chunk + rest[at:]

    def value_text(self, region: CommentedMap, name: str) -> list[str]:
        """The texts a state's value is shown as (the panel's stateFragment): the lines below its key, dedented; or
        the value on the key line, with and without its trailing comment. A key line the inspector cannot stand in
        for is refused: an anchor, a tag or an alias there, or a flow collection that goes on over the next lines."""
        try:
            line, column = region.lc.key(name)
        except (KeyError, AttributeError):
            return []
        own = self.lines[line] if line < len(self.lines) else ""
        head = _key_line(name).match(own.rstrip("\n"))
        if head is None or len(head.group(1)) != column:
            return []
        rest = head.group("rest").strip()
        if rest[:1] in ("&", "!", "*"):
            raise EditError(f"state {name!r} has an anchor, a tag or an alias on its key line; edit it in the YAML tab")
        if rest and not rest.startswith("#"):
            try:
                _yaml().load(rest + "\n")
            except YAMLError:
                raise EditError(f"state {name!r} starts on its key line and goes on below it; "
                                "edit it in the YAML tab") from None
            return [rest] + [rest[:at.start()] for at in re.finditer(r"\s#", rest)]
        return ["".join(self.lines[line + 1:_body_end(self.lines, line, column)])]

    def replace_body(self, region: CommentedMap, name: str, fragment: str) -> Optional[list[str]]:
        """The lines with the state's value replaced by ``fragment``, indented under its key."""
        try:
            line, column = region.lc.key(name)
        except (KeyError, AttributeError):
            return None
        own = self.lines[line] if line < len(self.lines) else ""
        head = _key_line(name).match(own.rstrip("\n"))
        if head is None or len(head.group(1)) != column:
            return None
        rest = head.group("rest").strip()
        inline = bool(rest) and not rest.startswith("#")
        end = line + 1 if inline else _body_end(self.lines, line, column)
        pad = " " * (column + self.indent[0])
        if all(not text.strip() or text.lstrip().startswith("#") for text in fragment.split("\n")):
            # nothing but comments (or nothing): an empty mapping, not a null the machine would not load
            key_line = f"{' ' * column}{name}: {{}}\n"
            body: list[str] = [f"{pad}{text.strip()}\n" for text in fragment.split("\n") if text.strip()]
        else:
            key_line = f"{' ' * column}{name}:\n" if inline else own
            body = [f"{pad}{text}\n" if text.strip() else "\n" for text in fragment.split("\n")]
        return self.lines[:line] + [key_line] + body + self.lines[end:]

    # -- writing
    def result(self, *, cut: Optional[list[Optional[tuple[int, int]]]] = None,
               lines: Optional[list[str]] = None, tied: str = "", render: bool = True) -> str:
        """The edited document as text: planned lines first, then the splice, then ruamel's own rendering.

        ``tied`` (what the edit is about): the edit touches an anchor or an alias, so only the planned lines may
        write it -- a rendering would expand the alias into a copy or drop the anchor. ``render=False``: only the
        planned lines either, for an edit a rendering would get wrong while it reads back right."""
        expected = to_plain(self.doc)
        # typed YAML brings its own comments: a candidate must place them as ruamel's rendering does (a splice
        # keeps the old ones where only the comments changed, or moves them below a changed first key)
        placed = _comment_places(_dump(self.doc, self.indent)) if self.typed_comments else None
        for candidate in self._candidates(cut, lines, render=render and not tied):
            if _reads_as(candidate, expected) and (placed is None or _comment_places(candidate) == placed):
                return candidate
        if tied:
            raise EditError(_shared(tied))
        raise EditError("the edit cannot be written so that the file reads back as intended; "
                        "change it in the YAML tab")

    def _candidates(self, cut: Optional[list[Optional[tuple[int, int]]]],
                    lines: Optional[list[str]], render: bool = True) -> Iterator[str]:
        if cut and all(block is not None for block in cut):
            yield self._join(self._cut(cut))  # type: ignore[arg-type]
        if lines is not None:
            yield self._join(lines)
        if not render:
            return
        new = _dump(self.doc, self.indent)
        yield splice(self.text, self.base, new, True)
        yield splice(self.text, self.base, new, False)
        yield new

    def _cut(self, blocks: list[tuple[int, int]]) -> list[str]:
        ordered = sorted(set(blocks), reverse=True)
        # a block inside another one (a transition of a removed state) goes with the outer one
        kept = [b for b in ordered if not any(o != b and o[0] <= b[0] and b[1] <= o[1] for o in ordered)]
        lines = list(self.lines)
        for start, end in kept:
            if start > 0 and not lines[start - 1].strip():
                if end < len(lines) and not lines[end].strip():
                    end += 1  # blank above and below: one of them goes with the node
                elif end == len(lines):
                    start -= 1
            del lines[start:end]
        return lines

    def _join(self, lines: list[str]) -> str:
        text = "".join(lines)
        return text[:-1] if self.open_end and text.endswith("\n") else text
