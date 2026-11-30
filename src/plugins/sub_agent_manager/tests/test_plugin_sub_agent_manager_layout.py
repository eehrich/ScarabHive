"""Layout guards for the split sub_agent_manager package.

1. Single-home guard: a test that replaces a module attribute (``monkeypatch.setattr`` or
   ``unittest.mock.patch``) reaches only the code reading that module's binding. If another module
   in the package also binds that name locally (via ``from ... import name`` or assignment), it
   silently bypasses the replacement. Every name patched by tests must be bound in its single home
   module alone; sibling modules access it as ``<home>.<name>``.
2. Mixin MRO disjointness guard: no two mixins composed into ``SubAgentManagerServer`` may define
   the same member (including dunders like ``__init__``), no mixin may shadow
   ``SchemaBasedHookToolServer`` or be shadowed by ``SubAgentManagerServer``, and each mixin must
   inherit directly from ``object`` ahead of ``SchemaBasedHookToolServer`` in the MRO.
"""

from __future__ import annotations

import ast
from pathlib import Path

from agent_system.tools.hook_tool_server import SchemaBasedHookToolServer
from plugins.sub_agent_manager import server
from plugins.sub_agent_manager.server import SubAgentManagerServer

PACKAGE = Path(server.__file__).resolve().parent
PACKAGE_PREFIX = "plugins.sub_agent_manager."
_REPO_ROOT = Path(__file__).resolve().parents[4]
TEST_ROOTS = (_REPO_ROOT / "src" / "plugins", _REPO_ROOT / "tests")
_CLASS_METADATA_DUNDERS = frozenset({
    "__module__", "__doc__", "__dict__", "__weakref__",
    "__annotations__", "__qualname__", "__firstlineno__", "__static_attributes__",
})


def _package_modules() -> set[str]:
    return {path.stem for path in PACKAGE.glob("*.py")}


def _module_aliases(tree: ast.AST, modules: set[str]) -> tuple[dict[str, set[str]], set[str]]:
    """Return ``(mod_aliases, pkg_aliases)`` bound in ``tree``.

    ``mod_aliases`` maps a local module name/alias to the set of ``plugins.sub_agent_manager``
    module stems it refers to. ``pkg_aliases`` holds local aliases of ``plugins.sub_agent_manager``
    itself (for attribute chains like ``sam.waking``).
    """
    mod_aliases: dict[str, set[str]] = {}
    pkg_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == "plugins.sub_agent_manager":
                for name in node.names:
                    if name.name in modules:
                        mod_aliases.setdefault(name.asname or name.name, set()).add(name.name)
            elif node.module == "plugins":
                for name in node.names:
                    if name.name == "sub_agent_manager":
                        pkg_aliases.add(name.asname or name.name)
        elif isinstance(node, ast.Import):
            for name in node.names:
                if name.name == "plugins.sub_agent_manager" and name.asname:
                    pkg_aliases.add(name.asname)
                elif name.name.startswith(PACKAGE_PREFIX) and name.asname:
                    stem = name.name[len(PACKAGE_PREFIX):]
                    if stem in modules:
                        mod_aliases.setdefault(name.asname, set()).add(stem)
    return mod_aliases, pkg_aliases


def _dotted_parts(expr: ast.expr) -> list[str] | None:
    parts: list[str] = []
    cur: ast.expr = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return parts
    return None


def _resolve_module_expr(
    expr: ast.expr,
    mod_aliases: dict[str, set[str]],
    pkg_aliases: set[str],
    modules: set[str],
) -> set[str]:
    if isinstance(expr, ast.Name):
        return set(mod_aliases.get(expr.id, ()))
    parts = _dotted_parts(expr)
    if parts is not None and len(parts) == 3 and parts[:2] == ["plugins", "sub_agent_manager"] and parts[2] in modules:
        return {parts[2]}
    if parts is not None and len(parts) == 2 and parts[0] in pkg_aliases and parts[1] in modules:
        return {parts[1]}
    return set()


def _parse_dotted_target(target: str, modules: set[str]) -> tuple[str, str] | None:
    if not target.startswith(PACKAGE_PREFIX):
        return None
    rest = target[len(PACKAGE_PREFIX):]
    mod, sep, attr = rest.partition(".")
    if sep and mod in modules and attr and "." not in attr:
        return mod, attr
    return None


def _call_arg(node: ast.Call, pos: int, *kw_names: str) -> ast.expr | None:
    if len(node.args) > pos:
        return node.args[pos]
    for kw in node.keywords:
        if kw.arg in kw_names:
            return kw.value
    return None


def _is_patch_object(func: ast.expr) -> bool:
    if not (isinstance(func, ast.Attribute) and func.attr == "object"):
        return False
    owner = func.value
    return ((isinstance(owner, ast.Name) and owner.id == "patch")
            or (isinstance(owner, ast.Attribute) and owner.attr == "patch"))


def _iter_test_files() -> list[Path]:
    files: list[Path] = []
    for root in TEST_ROOTS:
        if not root.is_dir():
            continue
        files.extend(root.rglob("test_*.py"))
        files.extend(root.rglob("conftest.py"))
    return sorted(set(files))


def _replaced(modules: set[str]) -> set[tuple[str, str]]:
    """(module, name) of every test monkeypatch/patch targeting a module of ``plugins.sub_agent_manager``."""
    found: set[tuple[str, str]] = set()
    for path in _iter_test_files():
        text = path.read_text(encoding="utf-8")
        if "sub_agent_manager" not in text:
            continue
        tree = ast.parse(text)
        mod_aliases, pkg_aliases = _module_aliases(tree, modules)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            # monkeypatch.setattr(mod_expr, "name", ...) or monkeypatch.setattr("plugins.sub_agent_manager.m.x", ...)
            if isinstance(func, ast.Attribute) and func.attr == "setattr":
                target = _call_arg(node, 0, "target")
                attr = _call_arg(node, 1, "name")
                if target is not None and isinstance(attr, ast.Constant) and isinstance(attr.value, str):
                    for mod in _resolve_module_expr(target, mod_aliases, pkg_aliases, modules):
                        found.add((mod, attr.value))
                elif isinstance(target, ast.Constant) and isinstance(target.value, str):
                    parsed = _parse_dotted_target(target.value, modules)
                    if parsed is not None:
                        found.add(parsed)
            # patch("plugins.sub_agent_manager.m.x", ...) or mock.patch("...")
            elif ((isinstance(func, ast.Name) and func.id == "patch")
                  or (isinstance(func, ast.Attribute) and func.attr == "patch")):
                target = _call_arg(node, 0, "target")
                if isinstance(target, ast.Constant) and isinstance(target.value, str):
                    parsed = _parse_dotted_target(target.value, modules)
                    if parsed is not None:
                        found.add(parsed)
            # patch.object(mod_expr, "name", ...)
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
                continue
            if isinstance(stmt, ast.Import):
                names.update((a.asname or a.name).split(".")[0] for a in stmt.names)
            elif isinstance(stmt, ast.ImportFrom):
                importing_sibling_module = (
                    stmt.module == "plugins.sub_agent_manager"
                    or (stmt.level > 0 and stmt.module is None)
                )
                for a in stmt.names:
                    names.add((a.asname or a.name).split(".")[0])
                    if not importing_sibling_module:
                        # `from x import presence_for as pf` still snapshots `presence_for` at import time.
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
        ("execution", "presence_for"),
        ("waking", "wake_session"),
        ("waking", "wake_blocked"),
        ("manager", "message_counts"),
        ("manager", "_first_counter"),
        ("web_endpoints", "get_session_service"),
        ("web_endpoints", "context_of"),
    }
    missing_fixtures = expected_fixtures - replaced
    assert not missing_fixtures, f"fixture scan missed expected test patches: {sorted(missing_fixtures)}"

    bound_by_module = {path.stem: _bound(path) for path in PACKAGE.glob("*.py")}
    wrong: list[str] = []
    for module, name in sorted(replaced):
        if name in ("os", "shutil", "time", "asyncio"):
            continue  # shared stdlib module objects
        if name not in bound_by_module.get(module, set()):
            wrong.append(f"{module}.{name}: not bound there")
        wrong.extend(
            f"{module}.{name}: also bound in {other}.py, which reads its own"
            for other, names in sorted(bound_by_module.items())
            if other != module and name in names
        )
    assert not wrong, "\n".join(wrong)


def test_server_mixins_have_disjoint_members_and_do_not_shadow_base() -> None:
    mixins = [base for base in SubAgentManagerServer.__bases__ if base is not SchemaBasedHookToolServer]
    assert len(mixins) == 7, f"expected 7 domain mixins, got {[m.__name__ for m in mixins]}"
    assert SubAgentManagerServer.__bases__[-1] is SchemaBasedHookToolServer
    assert SubAgentManagerServer.__mro__.index(SchemaBasedHookToolServer) == len(mixins) + 1

    base_members = {
        name for cls in SchemaBasedHookToolServer.__mro__
        if cls is not object
        for name in cls.__dict__
        if name not in _CLASS_METADATA_DUNDERS
    }
    server_own_members = {
        name for name in SubAgentManagerServer.__dict__
        if name not in _CLASS_METADATA_DUNDERS
    }
    seen: dict[str, str] = {}
    collisions: list[str] = []
    for mixin in mixins:
        assert mixin.__bases__ == (object,), f"{mixin.__name__} must inherit only from object, got {mixin.__bases__}"
        for name in mixin.__dict__:
            if name in _CLASS_METADATA_DUNDERS:
                continue
            if name in seen:
                collisions.append(f"{name}: defined in both {seen[name]} and {mixin.__name__}")
            else:
                seen[name] = mixin.__name__
            if name in base_members:
                collisions.append(f"{name}: {mixin.__name__} shadows SchemaBasedHookToolServer")
            if name in server_own_members:
                collisions.append(f"{name}: {mixin.__name__} is shadowed by SubAgentManagerServer")
    assert not collisions, "\n".join(collisions)
