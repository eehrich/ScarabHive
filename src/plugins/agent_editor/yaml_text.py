"""YAML text in place: dump and load with ruamel, data to comment-keeping nodes, and a rendering that takes
from ruamel only the lines an edit changed (`render`, `splice`), checked against the loader's parser."""
from __future__ import annotations

import difflib
import io
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Optional

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.representer import RoundTripRepresenter
from ruamel.yaml.scalarstring import (
    DoubleQuotedScalarString,
    LiteralScalarString,
    SingleQuotedScalarString,
)
from ruamel.yaml.tokens import CommentToken

from agent_system.utils import yaml_io

from .errors import StoreError

#: ruamel indent settings (mapping, sequence, offset) tried per file; the one closest to the file is used.
INDENTS = ((2, 4, 2), (2, 2, 0))


CREATED_HEADER = "Created with the Agent Editor."


def _represent_float(representer: RoundTripRepresenter, value: float) -> Any:
    """`1e-05` is a string for the loader's YAML 1.1 parser; `1.0e-05` is a float for both."""
    if not math.isfinite(value):
        return RoundTripRepresenter.represent_float(representer, value)
    mantissa, _, exponent = repr(value).partition("e")
    text = f"{mantissa}.0e{exponent}" if exponent and "." not in mantissa else repr(value)
    return representer.represent_scalar("tag:yaml.org,2002:float", text)


class _Representer(RoundTripRepresenter):
    """A subclass, so the float rule does not change ruamel for other plugins."""


_Representer.add_representer(float, _represent_float)


def _yaml(indent: tuple[int, int, int]) -> YAML:
    yaml = YAML()
    yaml.Representer = _Representer
    yaml.preserve_quotes = True
    yaml.width = 4096
    yaml.indent(mapping=indent[0], sequence=indent[1], offset=indent[2])
    return yaml


def dump(doc: Any, indent: tuple[int, int, int] = INDENTS[0]) -> str:
    buffer = io.StringIO()
    _yaml(indent).dump(doc, buffer)
    return buffer.getvalue()


def load(text: str) -> Any:
    return _yaml(INDENTS[0]).load(text)


def _key(key: Any) -> Any:
    """A key the loader would read as something else (`on`, `yes`, `null`) is quoted."""
    return SingleQuotedScalarString(key) if isinstance(key, str) and not _plain_string(key) else key


def to_node(value: Any, old: Any = None) -> Any:
    """Plain data as ruamel nodes that the loader reads back as the same values."""
    if isinstance(value, dict):
        return CommentedMap((_key(key), to_node(item)) for key, item in value.items())
    if isinstance(value, list):
        return _to_seq(value, old if isinstance(old, CommentedSeq) else None)
    if isinstance(value, str):
        if isinstance(old, (DoubleQuotedScalarString, SingleQuotedScalarString)):
            return type(old)(value)
        if "\n" in value:
            return LiteralScalarString(value)
        if not _plain_string(value):
            return SingleQuotedScalarString(value)  # `yes`, `on`: strings in YAML 1.2, booleans for the loader
    return value


def _to_seq(values: list, old: Optional[CommentedSeq]) -> CommentedSeq:
    """A new sequence that reuses the old items it still holds, with their quoting and comments.

    The comment token of the old last item also carries the comment block after the list; unless that item stays
    last, only its own line's comment goes with it, and the splice keeps the block where it was.
    """
    pool = list(enumerate(old)) if old is not None else []
    last = len(old) - 1 if old is not None else -1
    items, reused = [], []
    for value in values:
        match = next((n for n, (_, item) in enumerate(pool) if item == value), None)
        if match is None:
            items.append(to_node(value))
            continue
        index, item = pool.pop(match)
        reused.append((len(items), index))
        items.append(item)
    seq = CommentedSeq(items)
    if old is None:
        return seq
    # after filling: CommentedSeq.append shifts the comments it already holds
    for position, index in reused:
        comment = old.ca.items.get(index)
        if comment and index == last and position != len(items) - 1:
            comment = _own_line(comment)
        if comment:
            seq.ca.items[position] = comment
    seq.ca.comment = old.ca.comment  # the comment between the key and the first item; without it ruamel breaks the list
    if old.fa.flow_style():
        seq.fa.set_flow_style()
    return seq


def _own_line(comment: list) -> Optional[list]:
    token = comment[0]
    if token is None or not token.value.startswith("#"):
        return None
    return [CommentToken(token.value.split("\n", 1)[0] + "\n", token.start_mark, token.end_mark), *comment[1:]]


def _plain_string(value: str) -> bool:
    if value.lower() in ("y", "n"):  # booleans in the YAML 1.1 spec, though not for PyYAML
        return False
    try:
        return isinstance(yaml_io.safe_load(value), str)
    except Exception:
        return False


def update_node(parent: Any, key: Any, old: Any, new: Any) -> None:
    """Change `parent[key]` from `old` to `new` touching only what differs; dicts recurse, missing keys go."""
    node = parent[key]
    if old == new:
        return
    if not (isinstance(node, CommentedMap) and isinstance(old, dict) and isinstance(new, dict)):
        parent[key] = to_node(new, node)
        return
    for gone in [k for k in node if k not in new]:
        del node[gone]
    for k, value in new.items():
        if k in node and k in old:
            update_node(node, k, old[k], value)
        else:
            node[_key(k)] = to_node(value)


def render(src: str, edit: Callable[[CommentedMap], None], expected: Any) -> str:
    """`src` with `edit` applied: ruamel's rendering where the edit changed lines, `src` verbatim elsewhere."""
    try:
        doc = load(src)
    except Exception as error:
        raise StoreError(400, f"The file cannot be read for a round-trip: {error}")
    if doc is None:
        doc = CommentedMap()
        edit(doc)
        new = dump(doc, INDENTS[0])
        if src.strip() and all(not line.strip() or line.lstrip().startswith("#") for line in src.splitlines()):
            prefix = src if src.endswith("\n") else src + "\n"
            text = prefix + new
            if _parses_to(text, expected):
                return text
        _check_parse(new, expected)  # as below: a value that does not read back is refused, not written
        return new
    renderings = {}
    for indent in INDENTS:
        renderings[indent] = dump(doc, indent)
        if renderings[indent] == src:
            break
    else:
        indent = min(renderings, key=lambda setting: _distance(src, renderings[setting]))
    base = renderings[indent]
    edit(doc)
    new = dump(doc, indent)
    for tidy in (True, False):
        text = splice(src, base, new, tidy)
        if _parses_to(text, expected):
            return text
    _check_parse(new, expected)  # names the value that cannot be written at all
    raise StoreError(400, "The edit cannot be written in place without changing other parts of the file "
                          "(its layout is unusual here); change the file by hand")


def _distance(a: str, b: str) -> int:
    matcher = difflib.SequenceMatcher(None, a.splitlines(), b.splitlines(), autojunk=False)
    return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal")


def _parses_to(text: str, expected: Any) -> bool:
    try:
        return (yaml_io.safe_load(text) or {}) == expected
    except Exception:
        return False


def _check_parse(text: str, expected: Any) -> None:
    """Raise naming the first value that does not read back as it was meant."""
    try:
        got = yaml_io.safe_load(text) or {}
    except Exception as error:
        raise StoreError(400, f"The entry cannot be written as YAML: {error}")
    if got == expected:
        return
    path, value = _difference(got, expected)
    raise StoreError(400, f"{'.'.join(map(str, path))}: the value {value!r} cannot be written so that it reads back the same")


def _difference(got: Any, want: Any, path: tuple = ()) -> tuple[tuple, Any]:
    if isinstance(got, dict) and isinstance(want, dict):
        for key in [*want, *(k for k in got if k not in want)]:
            if key not in got or key not in want or got[key] != want[key]:
                return _difference(got.get(key), want.get(key), (*path, key))
    if isinstance(got, list) and isinstance(want, list) and len(got) == len(want):
        for index, (a, b) in enumerate(zip(got, want)):
            if a != b:
                return _difference(a, b, (*path, index))
    return path, want


def _line_map(a: list[str], b: list[str]) -> dict[int, int]:
    blocks = difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    return {i + d: j + d for i, j, size in blocks for d in range(size)}


def _decor(line: str) -> bool:
    stripped = line.strip()
    return not stripped or stripped.startswith("#")


def _tail(lines: list[str]) -> int:
    """Length of the trailing run of blank and comment lines."""
    n = 0
    while n < len(lines) and _decor(lines[len(lines) - 1 - n]):
        n += 1
    return n


def _missing_decor(old: list[str], new: list[str]) -> list[str]:
    """The blank and comment lines of `old` that `new` does not have (blank lines count alike)."""
    pending = Counter(line.strip() for line in new if _decor(line))
    kept = []
    for line in old:
        if _decor(line):
            if pending[line.strip()]:
                pending[line.strip()] -= 1
            else:
                kept.append(line)
    return kept


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def splice(src: str, base: str, new: str, tidy: bool = True) -> str:
    """Three-way merge: `base` is ruamel's rendering of `src`, `new` of the edited data.

    Between lines all three share, a stretch the edit left alone is copied from `src`, an edited one from `new`.
    With `tidy` (the caller falls back to without when the result does not read back right), comments stay where
    they were: ruamel hangs the comment above the next key on the last value before it, so replacing that value drops
    the comment and a key added after it lands below it.
    """
    s, b, n = (text.splitlines(keepends=True) for text in (src, base, new))
    open_end = bool(s) and not s[-1].endswith("\n")  # ruamel always ends the file with a newline
    if open_end:
        s[-1] += "\n"
    to_src, to_new = _line_map(b, s), _line_map(b, n)
    anchors = [(i, to_src[i], to_new[i]) for i in range(len(b)) if i in to_src and i in to_new]
    out: list[str] = []
    pi, pj, pk = -1, -1, -1
    for i, j, k in anchors + [(len(b), len(s), len(n))]:
        s_part, b_part, n_part = s[pj + 1:j], b[pi + 1:i], n[pk + 1:k]
        if b_part == n_part:
            out += s_part
        elif not tidy:
            out += n_part
        elif not b_part:
            # An added key belongs to the block above: put it before the comments that open the next one.
            out += s_part
            at = len(out) - _tail(out) if _indent(n_part[0]) > (_indent(b[i]) if i < len(b) else 0) else len(out)
            out[at:at] = n_part
        elif len(s_part) == len(b_part):
            # A line-for-line reformat: the lines the edit left alone come from `src`, and so do the comments of the
            # lines it replaced, unless the new rendering has them itself.
            for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, b_part, n_part, autojunk=False).get_opcodes():
                out += s_part[i1:i2] if tag == "equal" else n_part[j1:j2] + _missing_decor(s_part[i1:i2], n_part[j1:j2])
        else:
            out += n_part[:len(n_part) - _tail(n_part)] + s_part[len(s_part) - _tail(s_part):] if _tail(s_part) else n_part
        if i < len(b):
            out.append(s[j])
        pi, pj, pk = i, j, k
    if open_end and out and out[-1] == s[-1]:
        out[-1] = out[-1][:-1]
    return "".join(out)


def _remove_entry(src: str, name: str) -> Optional[tuple[str, bool]]:
    """`src` without the server `name`: its lines, the comment block right above it and the comments inside it.

    Answers the text and whether the file then holds nothing but the structure (and the editor's header), or None
    when the entry cannot be cut out as lines (the caller falls back to ruamel).
    """
    try:
        doc = load(src)
        line = doc["plugins"]["servers"].lc.key(name)[0]
        servers_line = doc["plugins"].lc.key("servers")[0]
        last = len(doc["plugins"]["servers"]) == 1
    except Exception:
        return None
    if line <= servers_line:  # `servers: {a: …}` on one line: not a block of lines
        return None
    lines = src.splitlines(keepends=True)
    open_end = bool(lines) and not lines[-1].endswith("\n")
    if open_end:
        lines[-1] += "\n"
    indent = _indent(lines[line])
    end = line
    for index in range(line + 1, len(lines)):
        if not lines[index].strip():
            continue
        if _indent(lines[index]) <= indent:
            break
        end = index
    start = line
    # Only comments at the key's own indentation: a deeper one is the end of the previous entry's body.
    while start - 1 > servers_line and lines[start - 1].lstrip().startswith("#") and _indent(lines[start - 1]) == indent:
        start -= 1
    if start > 0 and not lines[start - 1].strip():  # one blank line separated the entry: take one along
        if end + 1 < len(lines) and not lines[end + 1].strip():
            end += 1
        elif end + 1 == len(lines):
            start -= 1
    kept = lines[:start] + lines[end + 1:]
    if open_end and end + 1 < len(lines):  # the old last line is still the last one
        kept[-1] = kept[-1][:-1]
    if last:
        match = re.fullmatch(r"(\s*servers:)([ \t]+#.*)?\n", kept[servers_line])
        if match is None:
            return None
        kept[servers_line] = f"{match.group(1)} {{}}{match.group(2) or ''}\n"
    structure = {"plugins:", "servers: {}", f"# {CREATED_HEADER}"}
    empty = last and all(not text.strip() or text.strip() in structure for text in kept)
    return "".join(kept), empty


def unified_diff(old: str, new: str, rel: str) -> str:
    lines = difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True), f"a/{rel}", f"b/{rel}")
    return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n" for line in lines)


def _rebase_templates(entry: Any, source_dir: Path, target_dir: Path) -> None:
    """`./`/`../` system_template paths, written relative to the source file, made relative to the new one.
    Where no relative path leads there (another drive), the absolute one -- what the loader makes of it anyway."""
    if isinstance(entry, dict):
        for key, value in entry.items():
            if key == "system_template" and isinstance(value, str) and value.startswith(("./", "../")):
                template = (source_dir / value).resolve()
                try:
                    moved = Path(os.path.relpath(template, target_dir)).as_posix()
                except ValueError:
                    entry[key] = template.as_posix()
                    continue
                entry[key] = moved if moved.startswith("../") else f"./{moved}"
            else:
                _rebase_templates(value, source_dir, target_dir)
    elif isinstance(entry, list):
        for item in entry:
            _rebase_templates(item, source_dir, target_dir)
