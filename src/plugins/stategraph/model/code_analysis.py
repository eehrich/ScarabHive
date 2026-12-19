"""What machine code reads, writes and calls: the scope names, the name analysis of a code
field, its state literals, and the misuse and impurity checks (docs/stategraph_design.md
§2.6, §3.6)."""

from __future__ import annotations

import ast
import builtins
import functools
import itertools
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Iterable, Optional

#: Names the engine binds (depending on where the code runs; see BINDINGS).
SCOPE_NAMES = frozenset({"ctx", "params", "out", "error", "event", "run", "activity", "sg", "resources", "ending",
                         "fork_source"})
BUILTIN_NAMES = frozenset(dir(builtins))


#: Which scope names are bound for which trigger of a transition (§2.6).
BINDINGS = {
    "done": frozenset({"ctx", "params", "run", "sg", "out", "activity"}),
    "error": frozenset({"ctx", "params", "run", "sg", "error", "activity"}),
    "event": frozenset({"ctx", "params", "run", "sg", "event"}),
    "state": frozenset({"ctx", "params", "run", "sg"}),          # entry, exit, do templates, map, output
    "any": SCOPE_NAMES,
}


_IMPURE_CALLS = {
    "random", "time", "uuid", "secrets",                   # modules: any attribute call
}
_IMPURE_ATTRS = {("datetime", "now"), ("datetime", "utcnow"), ("datetime", "today"), ("date", "today"),
                 ("os", "getenv"), ("os", "urandom")}
_IMPURE_NAMES = {"open", "input", "hash", "set", "frozenset", "id"}


#: What Python's parser and compiler raise for code nested too deeply (``1+1+...``, ``not not ...``).
_TOO_DEEP = (RecursionError, MemoryError)


@dataclass(frozen=True)
class NameUse:
    """What a piece of code reads and writes, for the validator."""

    loads: frozenset[str]
    unknown: tuple[str, ...]
    ctx_reads: frozenset[str]
    ctx_writes: frozenset[str]
    impure: tuple[str, ...]
    params_reads: frozenset[str] = frozenset()
    misuse: tuple[str, ...] = ()
    resources_reads: frozenset[str] = frozenset()
    state_refs: frozenset[str] = frozenset()


def _is_run_field(node: ast.AST, field: str) -> bool:
    """``run.<field>``."""
    return (isinstance(node, ast.Attribute) and node.attr == field and isinstance(node.value, ast.Name)
            and node.value.id == "run")


def _texts_of(node: ast.AST) -> Iterator[ast.Constant]:
    """A string constant, or the string constants of a literal tuple, list or set."""
    items = node.elts if isinstance(node, (ast.Tuple, ast.List, ast.Set)) else [node]
    for item in items:
        if isinstance(item, ast.Constant) and isinstance(item.value, str):
            yield item


def _by_state(node: ast.AST) -> bool:
    """``run.visits`` or ``run.entered``: the run fields keyed by state name."""
    return _is_run_field(node, "visits") or _is_run_field(node, "entered")


def _state_constants(tree: ast.AST) -> Iterator[ast.Constant]:
    """The string constants code compares with state names: ``run.visits["x"]``, ``run.visits.get("x", 0)``,
    ``"x" in run.visits`` (``run.entered`` alike), ``run.state == "x"`` (also ``!=``, ``in ("x", "y")``, and the
    other way round)."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and _by_state(node.value):
            yield from _texts_of(node.slice)
        elif (isinstance(node, ast.Call) and node.args and isinstance(node.func, ast.Attribute)
              and node.func.attr == "get" and _by_state(node.func.value)):
            yield from _texts_of(node.args[0])
        elif isinstance(node, ast.Compare):
            sides = [node.left, *node.comparators]
            for op, left, right in zip(node.ops, sides, sides[1:]):
                if isinstance(op, (ast.In, ast.NotIn)) and _by_state(right):
                    yield from _texts_of(left)
                elif isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)) and _is_run_field(left, "state"):
                    yield from _texts_of(right)
                elif isinstance(op, (ast.Eq, ast.NotEq)) and _is_run_field(right, "state"):
                    yield from _texts_of(left)


def state_literals(source: str) -> list[tuple[int, int, str]]:
    """``(start, end, name)`` of every state name ``source`` compares with (see ``_state_constants``): the span of
    its string literal in ``source``. Python statements or one expression; what does not parse has none."""
    text = source.strip()
    shift = source.index(text) if text else 0
    tree = None
    for candidate, offset in ((source, 0), (text, shift)):  # statements as written; an expression without its blanks
        try:
            tree = ast.parse(candidate, mode="exec")
            break
        except (SyntaxError, ValueError, *_TOO_DEEP):
            continue
    if tree is None:
        return []
    lines = (source if offset == 0 else text).split("\n")
    starts = list(itertools.accumulate([0] + [len(line) + 1 for line in lines]))

    def char(lineno: int, col: int) -> int:  # ast columns count UTF-8 bytes
        line = lines[lineno - 1]
        return offset + starts[lineno - 1] + len(line.encode("utf-8")[:col].decode("utf-8", "ignore"))

    return sorted((char(node.lineno, node.col_offset), char(node.end_lineno, node.end_col_offset), node.value)
                  for node in _state_constants(tree) if node.end_lineno is not None)


def analyse(source: str, *, mode: str, allowed: Iterable[str]) -> NameUse:
    """Names ``source`` loads that nothing defines, the ``ctx`` fields it touches, impure calls."""
    return _analysed(source, mode, frozenset(allowed))


@functools.lru_cache(maxsize=8192)  # a machine holds hundreds of pieces of code, and every start validates them
def _analysed(source: str, mode: str, allowed: frozenset[str]) -> NameUse:
    """``analyse``: frozen, so one answer for all who ask.

    Approximate on purpose: it is typo protection, not a type checker. A name
    counts as defined if it is assigned anywhere in the snippet, is an argument,
    a comprehension target, an import, or one of ``allowed``.
    """
    tree = ast.parse(source.strip() if mode == "eval" else source, mode=mode)
    stores: set[str] = set()
    loads: list[str] = []
    reads: set[str] = set()
    writes: set[str] = set()
    impure: list[str] = []
    params_reads: set[str] = set()
    resources_reads: set[str] = set()
    misuse: list[str] = []
    frozen: list[str] = []
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        misuse.extend(_misuse(node, called))
        if isinstance(node, ast.Name):
            (loads.append(node.id) if isinstance(node.ctx, ast.Load) else stores.add(node.id))
        elif isinstance(node, ast.arg):
            stores.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stores.add(node.name)
        elif isinstance(node, ast.alias):
            stores.add((node.asname or node.name).split(".")[0])
        elif isinstance(node, ast.ExceptHandler) and node.name:
            stores.add(node.name)
        elif isinstance(node, _CAPTURES):
            stores.update(_captured(node))
        elif isinstance(node, (ast.Set, ast.SetComp)):
            impure.append("a set (its iteration order changes between processes)")
        elif isinstance(node, ast.Call):
            impure.extend(_impure_call(node))
        elif (isinstance(node, ast.Attribute) and node.attr == "environ" and isinstance(node.value, ast.Name)
              and node.value.id == "os"):
            impure.append("os.environ")
        param = _ctx_field(node, "params")
        if param is not None:
            params_reads.add(param)
        resource = _ctx_field(node, "resources")
        if resource is not None:
            resources_reads.add(resource)
        field = _ctx_field(node)
        if field is not None:
            if isinstance(getattr(node, "ctx", None), (ast.Store, ast.Del)):
                writes.add(field)
            else:
                reads.add(field)
        if isinstance(node, ast.AugAssign):
            target = _ctx_field(node.target)
            if target is not None:
                reads.add(target)
        if (isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del))
                and isinstance(node.value, ast.Name) and node.value.id in _READ_ONLY):
            frozen.append(node.value.id)
    # a local `for error in ...` is the code's own
    misuse.extend(f"{name} is read-only: only ctx takes assignments" for name in frozen if name not in stores)
    known = set(allowed) | SCOPE_NAMES | BUILTIN_NAMES | stores
    unknown = tuple(sorted({name for name in loads if name not in known}))
    free = frozenset(name for name in loads if name not in stores)  # a local `for event in ...` is not the scope's
    return NameUse(free, unknown, frozenset(reads), frozenset(writes), tuple(dict.fromkeys(impure)),
                   frozenset(params_reads), tuple(dict.fromkeys(misuse)), frozenset(resources_reads),
                   frozenset(node.value for node in _state_constants(tree)))


#: Patterns of a ``match`` statement that bind names (``case {"kind": k, **rest}``, ``case [first, *others]``).
_CAPTURES = (ast.MatchAs, ast.MatchStar, ast.MatchMapping)


def _captured(node: ast.AST) -> Iterator[str]:
    name = node.rest if isinstance(node, ast.MatchMapping) else node.name  # type: ignore[attr-defined]
    if name:
        yield name


_NAMESPACES = ("ctx", "params", "error", "event", "run", "activity", "resources", "ending")
#: Namespaces the engine binds frozen everywhere: assigning a field of one always fails.
_READ_ONLY = ("params", "error", "event", "run", "activity", "resources", "ending")
_DICT_METHODS = {"get", "keys", "items", "values", "pop", "update", "setdefault", "copy", "clear"}
#: Methods of JSON values: passing one as a value (``max(out, key=out.get)``) is valid Python.
_DATA_METHODS = frozenset(name for kind in (dict, list, str, int, float) for name in dir(kind)
                          if not name.startswith("_"))


#: The fields of the engine's fixed namespaces; code reading another field fails at run time (§2.6).
NAMESPACE_FIELDS = {
    "activity": ("instance_id", "request_id", "attempts", "duration_s", "mocked", "agent", "feedback_rounds",
                 "model", "cost"),
    "error": ("type", "message", "state", "data", "cause", "branch", "index", "visits", "where"),
    "event": ("name", "data"),
    "run": ("id", "origin", "step", "machine", "state", "visits", "entered", "frame", "cost", "output_tokens"),
    "ending": ("reason", "state", "error"),
}


def _misuse(node: ast.AST, called: set[int]) -> list[str]:
    """Slips that compile but always fail at run time (§2.6 access rules)."""
    if isinstance(node, ast.Set) and len(node.elts) == 1 and isinstance(node.elts[0], (ast.Set, ast.Dict)):
        return ["code fields are plain Python: remove the {{ }}"]
    if not isinstance(node, ast.Attribute) or not isinstance(node.ctx, ast.Load):
        return []
    base = node.value
    if isinstance(base, ast.Name) and base.id in NAMESPACE_FIELDS and node.attr not in NAMESPACE_FIELDS[base.id]:
        return [f"{base.id} has no field {node.attr!r} (it has: {', '.join(NAMESPACE_FIELDS[base.id])})"]
    if isinstance(base, ast.Name) and base.id == "out" and id(node) not in called and node.attr not in _DATA_METHODS:
        return [f"out is plain data: write out[{node.attr!r}], not out.{node.attr}"]
    if isinstance(base, ast.Name) and base.id in _NAMESPACES and node.attr in _DICT_METHODS and id(node) in called:
        return [f"{base.id} has no dict methods: use '{node.attr == 'get' and 'x' or node.attr}' in {base.id} and "
                f"{base.id}['x'] (it is a namespace of fields)"]
    if (isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name)
            and base.value.id in _NAMESPACES  # error.cause, event.data, run.visits, ending.error: plain data too
            and id(node) not in called and node.attr not in _DATA_METHODS):
        return [f"{base.value.id}.{base.attr}.{node.attr}: below the top level values are plain data -- write "
                f"{base.value.id}.{base.attr}[{node.attr!r}]"]
    return []


def _impure_call(node: ast.Call) -> list[str]:
    func = node.func
    if isinstance(func, ast.Name) and func.id in _IMPURE_NAMES:
        return [f"{func.id}()"]
    if isinstance(func, ast.Attribute):
        base = func.value
        while isinstance(base, ast.Attribute):
            base = base.value
        root = base.id if isinstance(base, ast.Name) else None
        if root in _IMPURE_CALLS:
            return [f"{root}.{func.attr}()"]
        owner = func.value.attr if isinstance(func.value, ast.Attribute) else root
        if (owner, func.attr) in _IMPURE_ATTRS:
            return [f"{owner}.{func.attr}()"]
    return []


def _ctx_field(node: ast.AST, root: str = "ctx") -> Optional[str]:
    """``ctx.name`` or ``ctx["name"]`` -> ``name`` (``root`` names the namespace)."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == root:
        return node.attr
    if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == root
            and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)):
        return node.slice.value
    return None


#: Values that are data, never callable: a name assigned one of these is no function.
_DATA_VALUES = (ast.Constant, ast.JoinedStr, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.ListComp, ast.SetComp,
                ast.DictComp, ast.GeneratorExp, ast.Compare)
#: Operators whose result is data when all their operands are (``-1``, ``60 * 60``); ``fast or json.dumps`` or a
#: parser combinator ``a | b`` may be a function.
_OPERATORS = (ast.BoolOp, ast.BinOp, ast.UnaryOp)


def _is_data(value: ast.expr) -> bool:
    todo = [value]  # iterative: ``"a" + "b" + ...`` over a thousand terms is one expression
    while todo:
        node = todo.pop()
        if isinstance(node, _OPERATORS):
            todo.extend(child for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr))
        elif not isinstance(node, _DATA_VALUES):
            return False
    return True


def _assigned(target: ast.expr, value: Optional[ast.expr]) -> Iterator[tuple[str, bool]]:
    """``(name, may be a function)`` for every name ``target = value`` binds.

    A tuple or list unpacked from one of the same length pairs up element by element; unpacked from anything else,
    its names are of unknown kind and count as functions (the scan must not refuse what the run accepts).
    """
    if isinstance(target, ast.Name):
        yield target.id, value is None or not _is_data(value)
    elif isinstance(target, ast.Starred):
        yield from _assigned(target.value, None)
    elif isinstance(target, (ast.Tuple, ast.List)):
        pairs = (isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts)
                 and not any(isinstance(item, ast.Starred) for item in target.elts + value.elts))
        for index, item in enumerate(target.elts):
            yield from _assigned(item, value.elts[index] if pairs else None)  # type: ignore[union-attr]
