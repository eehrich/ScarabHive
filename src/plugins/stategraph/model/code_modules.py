"""A companion module seen from outside: the names it defines and binds, its functions' signatures,
and the problems of a call to one of them."""

from __future__ import annotations

import ast
import functools
import importlib.util
import inspect
import os
from collections.abc import Iterator
from typing import Any, Iterable, Optional

from .code_analysis import _CAPTURES, _TOO_DEEP, _assigned, _captured

#: A star import's mark in module_names' sets: the names it brings are unknown to a scan.
STAR = "*"


@functools.lru_cache(maxsize=256)  # pure AST analysis, frozen answer: every tree that imports a module scans it again
def module_names(source: str) -> tuple[frozenset[str], frozenset[str]]:
    """Public names and public function names a companion module defines -- without executing it.

    What the module binds at its top level, inside top-level ``if``/``try``/``with``/``for`` blocks too (an import
    with a fallback). A function is a ``def``, a class, a name imported from a module, or a name assigned anything
    but data -- literals and operators over them (``build = partial(...)``, a lambda, ``a | b``): the scan cannot
    tell those apart, the run can. So is a name a loop, a ``with`` or a walrus binds. A star import's names are
    unknown to a scan: it adds ``STAR`` to both sets, and the namespace then takes any name.
    """
    names: set[str] = set()
    functions: set[str] = set()
    _bind(ast.parse(source).body, names, functions)
    public = frozenset(n for n in names if not n.startswith("_"))
    return public, frozenset(n for n in functions if not n.startswith("_"))


def _bind(body: list[ast.stmt], names: set[str], functions: set[str]) -> None:
    """The module-level names ``body`` binds (not the ones inside functions and classes)."""
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            functions.add(node.name)
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    names.add(STAR)
                    functions.add(STAR)
                else:
                    name = alias.asname or alias.name.split(".")[0]
                    names.add(name)
                    if isinstance(node, ast.ImportFrom):
                        functions.add(name)
            continue
        if isinstance(node, ast.AnnAssign) and node.value is None:
            continue  # `x: int` binds nothing
        stored = set(_stored(node))
        names.update(stored)
        data: set[str] = set()
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):  # `n += 1` over data is data
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                for name, function in _assigned(target, node.value):
                    (functions if function else data).add(name)
        functions.update(stored - data)  # a loop's, a with's or a walrus's name: whatever the run binds there
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.stmt):
                _bind([child], names, functions)
            elif isinstance(child, (ast.ExceptHandler, ast.match_case)):
                if isinstance(child, ast.match_case):  # its pattern's captures: whatever the subject holds
                    captured = {name for part in ast.walk(child.pattern) if isinstance(part, _CAPTURES)
                                for name in _captured(part)}
                    names.update(captured)
                    functions.update(captured)
                _bind(child.body, names, functions)


#: Below a statement, what binds no module name: nested statements (``_bind`` has them) and scopes of their own.
_NOT_STORED = (ast.stmt, ast.ExceptHandler, ast.match_case, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
               ast.GeneratorExp)


def _stored(node: ast.AST) -> Iterator[str]:
    """Names a statement assigns itself: targets, ``as`` names, walrus names -- not nested statements' or scopes'.

    Iterative: a value of a thousand ``+`` terms compiles, and must not exhaust the recursion limit here.
    """
    todo = [child for child in ast.iter_child_nodes(node) if not isinstance(child, _NOT_STORED)]
    while todo:
        child = todo.pop()
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
            yield child.id
        todo.extend(inner for inner in ast.iter_child_nodes(child) if not isinstance(inner, _NOT_STORED))


@functools.lru_cache(maxsize=256)
def function_signatures(source: str) -> dict[str, Any]:
    """The top-level functions of a module, read from its AST -- without executing it: name -> its signature, or
    ``"package.module:name"`` for a name it imports from another module (``from a.b import f``).

    Only a name whose last top-level binding is a ``def`` or an absolute ``from ... import`` has an entry: what an
    assignment or a nested block binds may be anything at run time, and the run decides. A decorated ``def``
    counts with its own parameters, as ``inspect.signature`` sees a ``functools.wraps`` wrapper, as a
    ``DecoratedSignature``: its wrapper may take more than they name.
    """
    try:
        body = ast.parse(source).body
    except (SyntaxError, ValueError, *_TOO_DEEP):
        return {}
    found: dict[str, Any] = {}
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found[node.name] = _signature(node.args, DecoratedSignature if node.decorator_list else inspect.Signature)
            continue
        bound: set[str] = set()
        _bind([node], bound, set())
        for name in bound:
            found.pop(name, None)
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.update((alias.asname or alias.name, f"{node.module}:{alias.name}") for alias in node.names
                         if alias.name != "*")
    return found


def signature_in(source: str, name: str, *, hops: int = 3) -> Optional[inspect.Signature]:
    """The signature of the function ``name`` of a module's ``source``, following imports ``hops`` modules on."""
    found = function_signatures(source).get(name)
    if isinstance(found, str):
        return module_function_signature(found, hops=hops - 1) if hops > 0 else None
    return found


class _Default:
    """A default the AST holds as code: shown as ``...`` in a signature."""

    def __repr__(self) -> str:
        return "..."


_DEFAULT = _Default()


class DecoratedSignature(inspect.Signature):
    """The parameters of a decorated ``def``: a keyword they do not name may still be taken by the wrapper."""

    __slots__ = ()


def _signature(args: ast.arguments, cls: type[inspect.Signature] = inspect.Signature) -> inspect.Signature:
    kind = inspect.Parameter
    positional = args.posonlyargs + args.args
    defaults = [False] * (len(positional) - len(args.defaults)) + [True] * len(args.defaults)
    params = [kind(a.arg, kind.POSITIONAL_ONLY if i < len(args.posonlyargs) else kind.POSITIONAL_OR_KEYWORD,
                   default=_DEFAULT if defaults[i] else kind.empty) for i, a in enumerate(positional)]
    if args.vararg:
        params.append(kind(args.vararg.arg, kind.VAR_POSITIONAL))
    params.extend(kind(a.arg, kind.KEYWORD_ONLY, default=kind.empty if d is None else _DEFAULT)
                  for a, d in zip(args.kwonlyargs, args.kw_defaults))
    if args.kwarg:
        params.append(kind(args.kwarg.arg, kind.VAR_KEYWORD))
    return cls(params)


def module_function_signature(ref: str, *, hops: int = 3) -> Optional[inspect.Signature]:
    """The signature of ``package.module:function`` from the module's source, or None when it cannot be told
    (no such module, no source, not a top-level def). Locating the module imports its parent packages, as
    any import does; the module itself is only read. A parent package that fails on import (whatever it raises)
    leaves the signature untold: the validator must not fall over it, the run start reports it."""
    module_name, _, attr = ref.partition(":")
    try:
        spec = importlib.util.find_spec(module_name)
    except (Exception, SystemExit):  # parent __init__ code runs here
        return None
    origin = getattr(spec, "origin", None)
    if not origin or not origin.endswith(".py"):
        return None
    try:
        source = _read_module(origin, os.stat(origin).st_mtime_ns)
    except OSError:
        return None
    return signature_in(source, attr, hops=hops)


@functools.lru_cache(maxsize=256)
def _read_module(path: str, mtime_ns: int) -> str:  # mtime: a changed file is read again
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def call_problems(signature: inspect.Signature, use: str, keys: Iterable[str] = ()) -> list[tuple[str, Optional[str]]]:
    """Why a call of a function with ``signature`` fails: ``(message, the arg it is about or None)``, none when it
    works. ``use``: ``call`` (keyword args ``keys``), ``parse`` (one value), ``check`` (one value); a first
    parameter named ``sg`` gets the engine's scope."""
    params = list(signature.parameters.values())
    sg = params[:1] and params[0].name == "sg" and use in ("call", "check")
    if use != "call":
        try:
            signature.bind(*([object()] if sg else []), None)
        except TypeError as exc:
            return [(str(exc), None)]
        return []
    kind = inspect.Parameter
    params = params[1:] if sg else params
    named = {p.name for p in params if p.kind in (kind.POSITIONAL_OR_KEYWORD, kind.KEYWORD_ONLY)}
    keys = list(keys)
    problems: list[tuple[str, Optional[str]]] = []
    if not any(p.kind is kind.VAR_KEYWORD for p in params):
        problems.extend((f"it takes no argument {key!r}", key) for key in keys if key not in named)
    problems.extend((f"argument {p.name!r} is required" if p.kind is not kind.POSITIONAL_ONLY
                     else f"{p.name!r} is positional-only: args cannot give it", None)
                    for p in params if p.default is kind.empty and p.name not in keys
                    and p.kind not in (kind.VAR_POSITIONAL, kind.VAR_KEYWORD))
    return problems
