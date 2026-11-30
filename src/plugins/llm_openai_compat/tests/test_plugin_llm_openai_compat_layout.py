"""Layout guards for the split llm_openai_compat HTTPX client package.

1. Single-home guard: a test that replaces a module attribute (``monkeypatch.setattr`` or
   ``unittest.mock.patch``) reaches only the code reading that module's binding. Every name
   patched by tests must be bound in its single home module alone; sibling modules read it as
   ``<home>.<name>``.
2. HTTPX import discipline guard: ``httpx_client.py`` must keep top-level ``import httpx``
   (so module-level patches on ``httpx_client.httpx`` reach every call site), and no sibling
   module may ``from httpx import AsyncClient`` or ``AsyncHTTPTransport``.
3. Mixin MRO disjointness & contract guard: the 4 domain mixins composed into
   ``HTTPXOpenAIClient`` ahead of ``LLMClient`` must inherit directly from ``object``, have
   disjoint members (no ``__init__``/``__new__``/``__slots__``), never shadow ``LLMClient`` or
   ``HTTPXOpenAIClient``, keep ``_parse_retry_after`` as a plain instance method, and preserve
   backwards-compatible re-exports without re-exporting single-home patched symbols.
"""

from __future__ import annotations

import ast
import builtins
import types
from pathlib import Path

import httpx

from agent_system.llm.models import LLMClient
from plugins.llm_openai_compat import (
    httpx_client,
    httpx_config,
    openrouter_routing,
)
from plugins.llm_openai_compat.httpx_client import HTTPXOpenAIClient
from plugins.llm_openai_compat.httpx_recovery import HTTPXRecoveryMixin

PACKAGE = Path(httpx_client.__file__).resolve().parent
PACKAGE_PREFIX = "plugins.llm_openai_compat."
_REPO_ROOT = Path(__file__).resolve().parents[4]
TEST_ROOTS = (_REPO_ROOT / "src" / "plugins", _REPO_ROOT / "tests")
_CLASS_METADATA_DUNDERS = frozenset({
    "__module__", "__doc__", "__dict__", "__weakref__",
    "__annotations__", "__firstlineno__", "__static_attributes__",
})
_FORBIDDEN_HTTPX_FROM_IMPORTS = frozenset({
    "AsyncClient", "Client", "AsyncHTTPTransport", "HTTPTransport", "*",
})


def _package_modules() -> set[str]:
    return {p.stem for p in PACKAGE.glob("*.py") if p.stem != "__init__"}


def _iter_test_files() -> list[Path]:
    files: list[Path] = []
    for root in TEST_ROOTS:
        if root.exists():
            files.extend(p for p in root.rglob("test_*.py") if p.is_file())
            files.extend(p for p in root.rglob("conftest.py") if p.is_file())
    return sorted(files)


def _call_arg(node: ast.Call, pos: int, kw: str) -> ast.expr | None:
    if len(node.args) > pos:
        return node.args[pos]
    for k in node.keywords:
        if k.arg == kw:
            return k.value
    return None


def _is_raising_false(node: ast.Call) -> bool:
    for k in node.keywords:
        if k.arg == "raising" and isinstance(k.value, ast.Constant) and k.value.value is False:
            return True
    return False


def _module_aliases(tree: ast.AST, modules: set[str]) -> tuple[dict[str, set[str]], set[str]]:
    """Map local variable names to candidate ``llm_openai_compat`` module stems."""
    mod_aliases: dict[str, set[str]] = {}
    pkg_aliases: set[str] = set()

    def record(alias: str, mod: str) -> None:
        mod_aliases.setdefault(alias, set()).add(mod)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == "plugins.llm_openai_compat" and a.asname:
                    pkg_aliases.add(a.asname)
                elif a.name.startswith(PACKAGE_PREFIX):
                    rest = a.name[len(PACKAGE_PREFIX):]
                    if "." not in rest and rest in modules and a.asname:
                        record(a.asname, rest)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "plugins.llm_openai_compat":
                for a in node.names:
                    if a.name in modules:
                        record(a.asname or a.name, a.name)
            elif node.module == "plugins":
                for a in node.names:
                    if a.name == "llm_openai_compat":
                        pkg_aliases.add(a.asname or a.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute):
            attr = node.value
            if isinstance(attr.value, ast.Name) and attr.value.id in pkg_aliases and attr.attr in modules:
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        record(t.id, attr.attr)
    return mod_aliases, pkg_aliases


def _resolve_module_expr(
    expr: ast.expr,
    mod_aliases: dict[str, set[str]],
    pkg_aliases: set[str],
    modules: set[str],
) -> set[str]:
    if isinstance(expr, ast.Name):
        return set(mod_aliases.get(expr.id, ()))
    if isinstance(expr, ast.Attribute):
        if isinstance(expr.value, ast.Name) and expr.value.id in pkg_aliases and expr.attr in modules:
            return {expr.attr}
        parts: list[str] = []
        cur: ast.expr = expr
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            dotted = ".".join(reversed(parts))
            if dotted.startswith(PACKAGE_PREFIX):
                rest = dotted[len(PACKAGE_PREFIX):]
                if rest in modules:
                    return {rest}
    return set()


def _parse_dotted_target(target: str, modules: set[str]) -> tuple[str, str] | None:
    if not target.startswith(PACKAGE_PREFIX):
        return None
    rest = target[len(PACKAGE_PREFIX):]
    parts = rest.split(".")
    # Ignore multi-hop paths such as ``httpx_client.httpx.AsyncClient`` (external module)
    # or ``HTTPXOpenAIClient._method`` (class attribute).
    if len(parts) == 2 and parts[0] in modules and parts[1]:
        return parts[0], parts[1]
    return None


def _is_patch_object(func: ast.expr) -> bool:
    if not isinstance(func, ast.Attribute) or func.attr != "object":
        return False
    base = func.value
    return ((isinstance(base, ast.Name) and base.id == "patch")
            or (isinstance(base, ast.Attribute) and base.attr == "patch"))


def _replaced(modules: set[str]) -> set[tuple[str, str]]:
    """(module, name) of every test monkeypatch/patch targeting a module of ``plugins.llm_openai_compat``."""
    found: set[tuple[str, str]] = set()
    for path in _iter_test_files():
        text = path.read_text(encoding="utf-8")
        if "llm_openai_compat" not in text:
            continue
        tree = ast.parse(text)
        mod_aliases, pkg_aliases = _module_aliases(tree, modules)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "setattr":
                target = _call_arg(node, 0, "target")
                attr = _call_arg(node, 1, "name")
                if isinstance(target, ast.Constant) and isinstance(target.value, str):
                    parsed = _parse_dotted_target(target.value, modules)
                    if parsed is not None:
                        if _is_raising_false(node) and hasattr(builtins, parsed[1]):
                            continue
                        found.add(parsed)
                elif target is not None and isinstance(attr, ast.Constant) and isinstance(attr.value, str):
                    if _is_raising_false(node) and hasattr(builtins, attr.value):
                        continue
                    for mod in _resolve_module_expr(target, mod_aliases, pkg_aliases, modules):
                        found.add((mod, attr.value))
            elif ((isinstance(func, ast.Name) and func.id == "patch")
                  or (isinstance(func, ast.Attribute) and func.attr == "patch")):
                target = _call_arg(node, 0, "target")
                if isinstance(target, ast.Constant) and isinstance(target.value, str):
                    parsed = _parse_dotted_target(target.value, modules)
                    if parsed is not None:
                        found.add(parsed)
            elif _is_patch_object(func):
                target = _call_arg(node, 0, "target")
                attr = _call_arg(node, 1, "attribute")
                if target is not None and isinstance(attr, ast.Constant) and isinstance(attr.value, str):
                    for mod in _resolve_module_expr(target, mod_aliases, pkg_aliases, modules):
                        found.add((mod, attr.value))
    return found


def _is_type_checking_if(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    return ((isinstance(test, ast.Name) and test.id == "TYPE_CHECKING")
            or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"))


def _bound(module: Path) -> set[str]:
    """Top-level and function-local runtime bindings in ``module`` (excluding ``if TYPE_CHECKING:``)."""
    tree = ast.parse(module.read_text(encoding="utf-8"))
    names: set[str] = set()

    def scan_stmts(stmts: list[ast.stmt], *, top_level: bool) -> None:
        for stmt in stmts:
            if _is_type_checking_if(stmt):
                if isinstance(stmt, ast.If) and stmt.orelse:
                    scan_stmts(stmt.orelse, top_level=top_level)
                continue
            if isinstance(stmt, ast.Import):
                names.update((a.asname or a.name).split(".")[0] for a in stmt.names)
            elif isinstance(stmt, ast.ImportFrom):
                importing_sibling_module = (
                    stmt.module == "plugins.llm_openai_compat"
                    or (stmt.level > 0 and stmt.module is None)
                )
                for a in stmt.names:
                    names.add((a.asname or a.name).split(".")[0])
                    if not importing_sibling_module:
                        names.add(a.name)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if top_level:
                    names.add(stmt.name)
                scan_stmts(stmt.body, top_level=False)
            elif top_level and isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                names.update(
                    n.id
                    for t in targets
                    for n in ast.walk(t)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                )
            else:
                for child_list_name in ("body", "orelse", "finalbody"):
                    child_list = getattr(stmt, child_list_name, None)
                    if isinstance(child_list, list):
                        scan_stmts(child_list, top_level=top_level)
                if isinstance(stmt, (ast.Try, ast.TryStar)):
                    for handler in stmt.handlers:
                        scan_stmts(handler.body, top_level=top_level)

    scan_stmts(tree.body, top_level=True)
    return names


def test_every_name_a_test_replaces_is_bound_in_its_module_alone() -> None:
    modules = _package_modules()
    replaced = _replaced(modules)
    expected_fixtures = {
        ("openrouter_routing", "_provider_slugs"),
        ("openrouter_routing", "_provider_slugs_loaded_at"),
        ("openrouter_routing", "_provider_slug"),
        ("openrouter_routing", "routing_pinned_to_last_backend"),
    }
    missing_fixtures = expected_fixtures - replaced
    assert not missing_fixtures, f"fixture scan missed expected test patches: {sorted(missing_fixtures)}"

    bound_by_module = {path.stem: _bound(path) for path in PACKAGE.glob("*.py")}
    wrong: list[str] = []
    for module, name in sorted(replaced):
        if name in ("os", "shutil", "time", "asyncio", "httpx"):
            continue  # shared stdlib / external module objects
        if name not in bound_by_module.get(module, set()):
            wrong.append(f"{module}.{name}: not bound there")
        wrong.extend(
            f"{module}.{name}: also bound in {other}.py, which reads its own"
            for other, names in sorted(bound_by_module.items())
            if other != module and name in names
        )
    assert not wrong, "\n".join(wrong)


def test_httpx_imported_as_module_never_from_imported() -> None:
    assert getattr(httpx_client, "httpx", None) is httpx
    offenders: list[str] = []
    for py in sorted(PACKAGE.glob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "httpx":
                for alias in node.names:
                    if alias.name in _FORBIDDEN_HTTPX_FROM_IMPORTS:
                        offenders.append(f"{py.name}:{node.lineno}: from httpx import {alias.name}")
    assert not offenders, "\n".join(offenders)


def test_httpx_client_mixins_are_disjoint_and_preserve_contracts() -> None:
    bases = list(HTTPXOpenAIClient.__bases__)
    assert bases[-1] is LLMClient, f"LLMClient must be last in __bases__, got {[b.__name__ for b in bases]}"
    mixins = bases[:-1]
    assert len(mixins) == 4, f"expected 4 domain mixins, got {[m.__name__ for m in mixins]}"

    client_own_members = {
        name for name in HTTPXOpenAIClient.__dict__
        if name not in _CLASS_METADATA_DUNDERS
    }
    llm_client_members = {
        name
        for base in LLMClient.__mro__
        if base is not object
        for name in base.__dict__
        if name not in _CLASS_METADATA_DUNDERS
    }
    seen: dict[str, str] = {}
    collisions: list[str] = []
    for mixin in mixins:
        assert mixin.__bases__ == (object,), f"{mixin.__name__} must inherit only from object, got {mixin.__bases__}"
        for name in mixin.__dict__:
            if name in _CLASS_METADATA_DUNDERS:
                continue
            if name in ("__init__", "__new__", "__slots__"):
                collisions.append(f"{name}: forbidden on mixin {mixin.__name__}")
            if name in seen:
                collisions.append(f"{name}: defined in both {seen[name]} and {mixin.__name__}")
            else:
                seen[name] = mixin.__name__
            if name in client_own_members:
                collisions.append(f"{name}: {mixin.__name__} is shadowed by HTTPXOpenAIClient")
            if name in llm_client_members:
                collisions.append(f"{name}: {mixin.__name__} shadows LLMClient.{name}")
    assert not collisions, "\n".join(collisions)

    # test_httpx_retry_after_cap.py invokes HTTPXOpenAIClient._parse_retry_after(None, ...) unbound.
    assert isinstance(HTTPXRecoveryMixin.__dict__["_parse_retry_after"], types.FunctionType)

    # Backwards-compat re-exports keep exact identity; single-home patched symbols stay out of httpx_client.
    assert httpx_client.HTTPXTimeoutConfig is httpx_config.HTTPXTimeoutConfig
    assert httpx_client.MAX_RETRY_AFTER_SECONDS == httpx_config.MAX_RETRY_AFTER_SECONDS
    assert httpx_client.PREFERRED_MAX_PRICE == openrouter_routing.PREFERRED_MAX_PRICE
    assert httpx_client.openrouter_routing_info is openrouter_routing.openrouter_routing_info
    assert httpx_client.routing_on_the_wire is openrouter_routing.routing_on_the_wire
    assert httpx_client.is_price_wish_refusal is openrouter_routing.is_price_wish_refusal
    assert httpx_client.release_provider_pin is openrouter_routing.release_provider_pin
    for single_home_only in (
        "_provider_slugs",
        "_provider_slugs_loaded_at",
        "_provider_slug",
        "routing_pinned_to_last_backend",
    ):
        assert not hasattr(httpx_client, single_home_only), (
            f"single-home symbol {single_home_only} must not be re-exported on httpx_client"
        )
