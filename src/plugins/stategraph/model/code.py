"""Python in machines: compile, check, evaluate; templates; scopes (docs/stategraph_design.md §2.6, §3.6).

* **Code fields** (``guard``, ``effect``, ``entry``, ``exit``, ``map``, ``error_if``)
  hold plain Python.
* **Template fields** are literal unless they contain ``{{ }}``; a value that is
  exactly one ``{{ expr }}`` keeps the expression's type.

Machine code is trusted code (saving and running machines is admin-only). What
this module enforces is not a sandbox but typo protection and determinism:
unknown names are reported at validation time, read-only code that mutates the
context is refused, and impure calls are flagged.

Layout: this module compiles, renders templates, holds the scopes and evaluates;
``code_analysis`` says what a code field reads, writes and calls, ``code_modules`` what a
companion module defines and how its functions are called.
"""

from __future__ import annotations

import ast
import builtins
import copy
import dataclasses
import functools
import hashlib
import itertools
import json
import linecache
import posixpath
import re
import sys
import threading
import types
import weakref
from collections.abc import ItemsView, Iterator, KeysView, ValuesView
from typing import Any, Callable, Iterable, Mapping, Optional

from . import code_modules
from .code_analysis import _TOO_DEEP
from .code_modules import STAR
# Re-exported: callers import these from here; they live in code_analysis and code_modules.
from .code_analysis import (  # noqa: F401
    BINDINGS, NAMESPACE_FIELDS, SCOPE_NAMES, analyse, state_literals,
)
from .code_modules import (  # noqa: F401
    DecoratedSignature, call_problems, module_function_signature, signature_in,
)
from .spec import GUARD_ELSE


class CodeError(Exception):
    """Machine code failed to compile or raised while running.

    ``where`` names the code field (``one.exit``, ``use.do.args.x``). For code that raised, ``file`` and ``line``
    say where it raised -- ``where`` itself and the line within the field, or the companion module's file and line
    when the error came from a function of it -- and ``code`` is that line's text. ``message`` stays the bare
    error: the journal hashes it.
    """

    def __init__(self, where: str, message: str, *, cause: Optional[BaseException] = None,
                 file: Optional[str] = None, line: Optional[int] = None, code: Optional[str] = None):
        super().__init__(f"{where}: {message}")
        self.where = where
        self.message = message
        self.cause = cause
        self.file = file
        self.line = line
        self.code = code

    @property
    def location(self) -> dict[str, Any]:
        """``where``, and ``file``/``line``/``code`` where known: the fields an engine error carries."""
        found = {"where": self.where, "file": self.file, "line": self.line, "code": self.code}
        return {key: value for key, value in found.items() if value is not None}


def _raised(where: str, source: str, exc: BaseException) -> CodeError:
    """A CodeError for ``exc`` raised by the code field ``where`` (compiled from ``source``): the innermost frame of
    the field or of a companion module names the file, the line and its text."""
    file = line = code = None
    tb = exc.__traceback__
    while tb is not None:
        name = tb.tb_frame.f_code.co_filename
        if name == where:
            lines = source.split("\n")
            file, line = where, tb.tb_lineno
            code = lines[line - 1].strip() if 0 < line <= len(lines) else None
        elif name in _MODULE_FILES:
            file, line = _MODULE_FILES[name], tb.tb_lineno
            code = linecache.getline(name, line).strip() or None
        tb = tb.tb_next
    return CodeError(where, f"{type(exc).__name__}: {exc}", cause=exc, file=file, line=line, code=code)


# --------------------------------------------------------------------- compile

_TOO_DEEP_MESSAGE = "nested too deeply for Python's parser"


@functools.lru_cache(maxsize=4096)
def compile_expression(source: str, where: str = "<expression>") -> types.CodeType:
    try:
        return compile(source.strip(), where, "eval")  # noqa: S307 -- machine code is trusted (§8.3)
    except SyntaxError as exc:
        raise CodeError(where, f"not a Python expression: {exc.msg} ({source.strip()!r})", cause=exc) from None
    except _TOO_DEEP as exc:
        raise CodeError(where, f"not a Python expression: {_TOO_DEEP_MESSAGE}", cause=exc) from None


#: What an expression may call and still only read: no builtin here changes its arguments, no method here changes
#: its object. The list holds the calls machines write; anything else takes the guarded way (Namespace.evaluate).
_READING_BUILTINS = frozenset({"abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance", "len",
                               "list", "max", "min", "range", "repr", "reversed", "round", "set", "sorted", "str",
                               "sum", "tuple", "zip"})
_READING_METHODS = frozenset({"capitalize", "count", "endswith", "find", "format", "get", "index", "items", "join",
                              "keys", "lower", "lstrip", "replace", "rstrip", "split", "splitlines", "startswith",
                              "strip", "title", "upper", "values"})
_READING_NODES = (ast.Expression, ast.Name, ast.expr_context, ast.Constant, ast.Attribute, ast.Subscript, ast.Slice,
                  ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.List, ast.Tuple, ast.Dict, ast.Set,
                  ast.JoinedStr, ast.FormattedValue, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
                  ast.comprehension, ast.Starred, ast.keyword, ast.operator, ast.unaryop, ast.boolop, ast.cmpop)


@functools.lru_cache(maxsize=4096)
def _only_reads(source: str) -> Optional[tuple[frozenset[str], frozenset[str]]]:
    """(the names it uses, the builtins it calls) of an expression that cannot change what it reads; None for any
    other. Whether those names mean what they seem to depends on the scope: ``Namespace.evaluate`` asks."""
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except (SyntaxError, ValueError, *_TOO_DEEP):
        return None
    names, called = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _READING_BUILTINS:
                called.add(node.func.id)
            elif not (isinstance(node.func, ast.Attribute) and node.func.attr in _READING_METHODS):
                return None
        elif isinstance(node, ast.keyword) and node.arg in ("key", None):
            return None  # calls what it is given, a bound method of ctx's data too: sorted(x, key=ctx.notes.append),
            # also out of a mapping: sorted(x, **{'key': ctx.notes.append})
        elif isinstance(node, (ast.Attribute, ast.Subscript)) and not isinstance(node.ctx, ast.Load):
            return None  # a comprehension's target writes: [0 for ctx.notes[0] in ['x']]
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store) and node.id in _READING_BUILTINS:
                return None  # a comprehension rebinds the name: [len('x') for len in [ctx.notes.append]]
            names.add(node.id)
        elif not isinstance(node, _READING_NODES):
            return None
    return frozenset(names), frozenset(called)


@functools.lru_cache(maxsize=4096)
def compile_statements(source: str, where: str = "<statements>") -> types.CodeType:
    try:
        return compile(source, where, "exec")  # noqa: S102 -- machine code is trusted (§8.3)
    except SyntaxError as exc:
        raise CodeError(where, f"not Python statements: {exc.msg} (line {exc.lineno})", cause=exc) from None
    except _TOO_DEEP as exc:
        raise CodeError(where, f"not Python statements: {_TOO_DEEP_MESSAGE}", cause=exc) from None


def braced(source: str) -> bool:
    """A code field written like a template (``{{ ... }}``): an authoring slip, never valid."""
    text = source.strip()
    return text.startswith("{{") and text.endswith("}}")


# ------------------------------------------------------------------- templates

def scan_template(text: str) -> list[tuple[int, int, str]]:
    """``(start, end, expression)`` for every ``{{ expr }}`` in ``text``.

    An expression ends at the first ``}}`` that closes a parseable Python
    expression, so dict literals inside work. An unclosed or unparseable
    ``{{`` raises CodeError.
    """
    found: list[tuple[int, int, str]] = []
    position = 0
    while True:
        start = text.find("{{", position)
        if start < 0:
            return found
        cursor = start + 2
        while True:
            end = text.find("}}", cursor)
            if end < 0:
                raise CodeError("template", f"unclosed '{{{{' in {text[start:start + 40]!r}")
            candidate = text[start + 2:end]
            try:
                ast.parse(candidate.strip(), mode="eval")
            except SyntaxError:
                cursor = end + 1
                continue
            except _TOO_DEEP:
                raise CodeError("template", f"{{{{ {candidate.strip()[:40]} ... }}}}: {_TOO_DEEP_MESSAGE}") from None
            found.append((start, end + 2, candidate))
            position = end + 2
            break


def template_expressions(value: Any) -> Iterator[str]:
    """Every ``{{ expr }}`` source in a (nested) template value."""
    if isinstance(value, str):
        for _, _, expression in scan_template(value):
            yield expression
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from template_expressions(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from template_expressions(item)


# ------------------------------------------------------------------- namespaces

class Scope:
    """A namespace over a JSON dict: attribute access at the top level, item access everywhere.

    Values are the plain JSON data themselves (``ctx.critique["notes"]``). There
    are no dict methods, so a field named ``items`` or ``keys`` is simply a field.
    A frozen scope refuses top-level writes; nested mutation in read-only code is
    caught by the engine's hash check (``Namespace.evaluate(readonly=True)``), which
    code that can only read does not need.
    """

    __slots__ = ("_data", "_frozen", "_label")

    def __init__(self, data: dict, *, frozen: bool = False, label: str = "ctx"):
        object.__setattr__(self, "_data", data)
        object.__setattr__(self, "_frozen", frozen)
        object.__setattr__(self, "_label", label)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(f"{self._label} has no field {name!r}") from None

    def __getitem__(self, key: str) -> Any:
        try:
            return self._data[key]
        except KeyError:
            raise KeyError(f"{self._label} has no field {key!r}") from None

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __iter__(self) -> Iterator[str]:
        return iter(list(self._data))

    def __len__(self) -> int:
        return len(self._data)

    def __bool__(self) -> bool:
        return True

    def __eq__(self, other: object) -> bool:
        return self._data == (other._data if isinstance(other, Scope) else other)

    def __repr__(self) -> str:
        return f"{self._label}({json.dumps(self._data, default=str)[:200]})"

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __setitem__(self, key: str, value: Any) -> None:
        if self._frozen:
            raise TypeError(f"{self._label} is read-only here")
        self._data[key] = plain(value)

    def __delattr__(self, name: str) -> None:
        del self[name]

    def __delitem__(self, key: str) -> None:
        if self._frozen:
            raise TypeError(f"{self._label} is read-only here")
        self._data.pop(key, None)


def namespace_of(value: Optional[Mapping[str, Any]], label: str) -> Optional[Scope]:
    """A frozen namespace for error/event/run/activity (None stays None)."""
    return None if value is None else Scope(dict(value), frozen=True, label=label)


def plain(value: Any) -> Any:
    """A deep, independent, JSON-like copy (scopes, tuples, views, iterators, dataclasses, pydantic models resolved)."""
    if isinstance(value, Scope):
        return copy.deepcopy(value._data)
    if isinstance(value, (KeysView, ValuesView, ItemsView, Iterator, range)):
        return [plain(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return plain(dataclasses.asdict(value))
    if hasattr(value, "model_dump") and callable(value.model_dump):
        try:
            return plain(value.model_dump(mode="json"))
        except TypeError:
            pass
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    return copy.deepcopy(value)


def jsonable(value: Any) -> Any:
    """The canonical JSON round trip every boundary value goes through (§3.6)."""
    return json.loads(json.dumps(plain(value), ensure_ascii=False, default=str))


def fingerprint(value: Any) -> str:
    """sha256 of canonical JSON (sorted keys): input and context hashes of the journal."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


# ------------------------------------------------------------------- evaluation

_ATOMS = frozenset({str, int, float, bool, type(None)})


def _data_copy(value: Any, memo: Optional[dict[int, Any]] = None) -> Any:
    """An independent copy of plain data; TypeError for anything else in it (deepcopy keeps a bound method, and with it
    the object it is bound to). A part it holds twice is copied once, as deepcopy does: [[0] * 100] * 100 stays small."""
    kind = type(value)
    if kind in _ATOMS:
        return value
    memo = {} if memo is None else memo
    if id(value) in memo:
        return memo[id(value)]
    if kind is list:
        copied = memo[id(value)] = []
        copied.extend(_data_copy(item, memo) for item in value)
    elif kind is tuple:
        copied = memo[id(value)] = tuple(_data_copy(item, memo) for item in value)
    elif kind is dict:
        copied = memo[id(value)] = {}
        copied.update((_data_copy(key, memo), _data_copy(item, memo)) for key, item in value.items())
    else:
        raise TypeError(kind.__name__)
    return copied


class Namespace:
    """The code environment of one machine file: its companion module's public names."""

    def __init__(self, module_globals: Optional[Mapping[str, Any]] = None, *,
                 names: Iterable[str] = (), functions: Iterable[str] = ()):
        self.module = dict(module_globals or {})
        self.public = {k: v for k, v in self.module.items() if not k.startswith("_")}
        self.open = STAR in names  # a scanned star import: any name may be the module's, the run decides
        self._names = (frozenset(self.public) | frozenset(names)) - {STAR}
        self._functions = (frozenset(k for k, v in self.public.items() if callable(v)) | frozenset(functions)) - {STAR}

    def names(self) -> frozenset[str]:
        return self._names

    def has_function(self, name: str) -> bool:
        return self.open or name in self._functions

    def function(self, name: str, where: str) -> Callable[..., Any]:
        fn = self.public.get(name)
        if not callable(fn):
            raise CodeError(where, f"the companion module defines no function {name!r}")
        return fn

    def _globals(self, scope: Mapping[str, Any]) -> dict[str, Any]:
        env = dict(self.public)
        env.update(scope)
        env["sg"] = types.SimpleNamespace(**scope)
        env["__builtins__"] = builtins
        return env

    def _reads_only(self, source: str, scope: Mapping[str, Any]) -> bool:
        """Nothing here can change ctx: no call but reading ones, no name of the companion module (whose objects could
        do anything, whatever a method is called), no builtin the scope has rebound."""
        found = _only_reads(source)
        return found is not None and found[0].isdisjoint(self.public) and found[1].isdisjoint(scope)

    def evaluate(self, source: str, scope: Mapping[str, Any], where: str, *, readonly: bool = True) -> Any:
        code = compile_expression(source, where)
        if readonly and isinstance(scope.get("ctx"), Scope) and self._reads_only(source, scope):
            # The guard below copies and hashes all of ctx for every expression, seconds on a replay. Code that only
            # reads needs neither; its answer is copied, as an answer out of the guard's copy never is ctx itself.
            reading = {**scope, "ctx": Scope(scope["ctx"]._data, frozen=True, label="ctx")}
            try:
                value = eval(code, self._globals(reading))  # noqa: S307 -- machine code is trusted (§8.3)
            except CodeError:
                raise
            except Exception as exc:
                raise _raised(where, source.strip(), exc) from exc
            try:
                return _data_copy(value)
            except (TypeError, RecursionError):
                pass  # a view, an iterator, a scope, a bound method: tied to what it reads, so to a copy after all
                # (it ran read-only), on the guarded way
        if readonly and isinstance(scope.get("ctx"), Scope):
            # a copy: a mutation read-only code attempts is refused AND leaves the real ctx untouched
            scope = {**scope, "ctx": Scope(copy.deepcopy(scope["ctx"]._data), frozen=True, label="ctx")}
        before = _ctx_hash(scope) if readonly else None
        try:
            value = eval(code, self._globals(scope))  # noqa: S307 -- machine code is trusted (§8.3)
        except CodeError:
            raise
        except Exception as exc:
            raise _raised(where, source.strip(), exc) from exc
        if readonly and _ctx_hash(scope) != before:
            raise CodeError(where, "ctx mutated in read-only code (guards, templates and conditions must not "
                                   "change ctx; do it in an effect)")
        return value

    def execute(self, source: str, scope: Mapping[str, Any], where: str) -> None:
        code = compile_statements(source, where)
        try:
            exec(code, self._globals(scope))  # noqa: S102 -- machine code is trusted (§8.3)
        except CodeError:
            raise
        except Exception as exc:
            raise _raised(where, source, exc) from exc

    def guard(self, source: Optional[str], scope: Mapping[str, Any], where: str) -> bool:
        if source is None or source.strip() == GUARD_ELSE:
            return True
        return bool(self.evaluate(source, scope, where))

    def render(self, value: Any, scope: Mapping[str, Any], where: str) -> Any:
        """Resolve a template value: literal unless it contains ``{{ }}``; the result is plain JSON-like data."""
        if isinstance(value, str):
            try:
                found = scan_template(value)
            except CodeError as exc:
                raise CodeError(where, exc.message) from None
            if not found:
                return value
            if len(found) == 1 and value.strip() == value[found[0][0]:found[0][1]]:
                return plain(self.evaluate(found[0][2], scope, where))
            parts, last = [], 0
            for start, end, expression in found:
                parts.append(value[last:start])
                parts.append(_text(self.evaluate(expression, scope, where)))
                last = end
            parts.append(value[last:])
            return "".join(parts)
        if isinstance(value, Mapping):
            return {key: self.render(item, scope, f"{where}.{key}") for key, item in value.items()}
        if isinstance(value, list):
            return [self.render(item, scope, f"{where}[{i}]") for i, item in enumerate(value)]
        return value


def _ctx_hash(scope: Mapping[str, Any]) -> Optional[str]:
    ctx = scope.get("ctx")
    return fingerprint(ctx._data) if isinstance(ctx, Scope) else None


def _text(value: Any) -> str:
    value = plain(value)
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return "" if value is None else str(value)


_MODULE_NUMBERS = itertools.count(1)


def load_module(source: str, filename: str) -> Namespace:
    """Execute a companion module's source as a new module of its own.

    Every load is a fresh module under a name of its own (``stategraph_machine_<n>_<stem>``), so a changed file is
    picked up on the next load, two machines -- or two versions of one machine -- never shadow each other, and a
    run's snapshot source is what runs. The module sits in ``sys.modules`` for as long as its ``Namespace`` lives:
    what looks a module up there (dataclasses, pydantic's forward references, ``typing.get_type_hints``, pickle)
    works as in any module, and a finished run leaves nothing behind.
    """
    stem = re.sub(r"\W", "_", posixpath.splitext(posixpath.basename(filename.replace("\\", "/")))[0])
    name = f"stategraph_machine_{next(_MODULE_NUMBERS)}_{stem}"  # no dots: pickle imports the name
    # the code's file name is this source's own: linecache then gives a traceback this source's lines (the snapshot
    # that runs, not today's file), and two versions of one machine never show each other's
    shown = f"stategraph_source_{hashlib.sha256(source.encode('utf-8')).hexdigest()[:16]}/{filename}"
    try:
        code = _compiled_module(source, shown)
    except SyntaxError as exc:
        raise CodeError(filename, f"companion module does not compile: {exc.msg} (line {exc.lineno})",
                        cause=exc) from None
    except _TOO_DEEP as exc:
        raise CodeError(filename, f"companion module does not compile: {_TOO_DEEP_MESSAGE}", cause=exc) from None
    module = types.ModuleType(name)
    module.__file__ = filename
    module.__builtins__ = builtins  # type: ignore[attr-defined]
    sys.modules[name] = module
    with _SOURCES_LOCK:
        _SOURCES_LOADED[shown] = _SOURCES_LOADED.get(shown, 0) + 1
        linecache.cache[shown] = (len(source), None, source.splitlines(True), shown)  # mtime None: never checked
        _MODULE_FILES[shown] = filename
    try:
        exec(code, module.__dict__)  # noqa: S102 -- machine code is trusted (§8.3)
    except BaseException as exc:
        _forget(name, shown)
        if not isinstance(exc, Exception):
            raise
        raise CodeError(filename, f"companion module raised on import: {type(exc).__name__}: {exc}",
                        cause=exc) from exc
    namespace = Namespace(module.__dict__)
    weakref.finalize(namespace, _forget, name, shown)
    return namespace


#: The code file names of the loaded companion modules -> their file names in the machine's tree.
_MODULE_FILES: dict[str, str] = {}
#: How many loaded modules run each source: the last one gone takes its lines along.
_SOURCES_LOADED: dict[str, int] = {}
_SOURCES_LOCK = threading.RLock()  # reentrant: _forget also runs from the garbage collector, on any thread, also in here


@functools.lru_cache(maxsize=16)
def _compiled_module(source: str, shown: str) -> types.CodeType:
    """One compilation per source: a machine's files share a large companion module, and each load of a run loads it
    for each of them, holding the GIL for a tenth of a second every time. Every load still executes it anew."""
    return compile(source, shown, "exec")


def _forget(name: str, shown: str) -> None:
    sys.modules.pop(name, None)
    with _SOURCES_LOCK:
        left = _SOURCES_LOADED.get(shown, 0) - 1
        if left > 0:
            _SOURCES_LOADED[shown] = left
            return
        _SOURCES_LOADED.pop(shown, None)
        linecache.cache.pop(shown, None)
        _MODULE_FILES.pop(shown, None)


@functools.lru_cache(maxsize=16)
def _scanned_names(source: str) -> tuple[frozenset[str], frozenset[str]]:
    names, functions = code_modules.module_names(source)
    return frozenset(names), frozenset(functions)


def scan_module(source: str, filename: str) -> Namespace:
    """The companion module's names for validation, without executing it."""
    try:
        names, functions = _scanned_names(source)
    except SyntaxError as exc:
        raise CodeError(filename, f"companion module does not compile: {exc.msg} (line {exc.lineno})",
                        cause=exc) from None
    except _TOO_DEEP as exc:
        raise CodeError(filename, f"companion module does not compile: {_TOO_DEEP_MESSAGE}", cause=exc) from None
    return Namespace(names=names, functions=functions)
