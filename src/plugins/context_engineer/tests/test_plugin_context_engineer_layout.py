"""Layout guards for the split context_engineer package (compaction and hooks).

1. Single-home guard: a test that replaces a module attribute (``monkeypatch.setattr`` or
   ``unittest.mock.patch``) reaches only the code reading that module's binding. Every name
   patched by tests must be bound in its single home module alone; sibling modules read it as
   ``<home>.<name>``. A shared stdlib module (``os``, ``shutil``, ``time``, ``asyncio``) may be
   bound elsewhere too, but must still be bound in the module the test patches.
2. Shared mutable object identity guard: ``_TRIAL`` and ``_index_slots`` re-exported on
   ``compaction``, and the process-wide shared-store and sweep state re-exported on ``hooks``,
   must reference the exact same objects as their single homes.
3. Mixin MRO disjointness & contract guard: the 4 domain mixins composed into
   ``LayeredCompactionStrategy`` must inherit directly from ``object``, have disjoint members
   (including dunders like ``__init__``/``__new__``/``__slots__``), not be shadowed by
   ``LayeredCompactionStrategy``, and keep ``_estimate_item_bytes`` as a plain instance method.
4. The same for the 6 mixins composed into ``ContextEngineerPlugin`` ahead of
   ``SchemaBasedPluginHook``; in addition no mixin member may share a name with an instance
   attribute (``apply_config`` sets one per CompactionConfig field) or with the base class.
5. No ``hooks_*`` module imports ``hooks`` at runtime (``if TYPE_CHECKING:`` only): the facade
   imports them, so a runtime import back would be a cycle.
6. The layers composed into ``ArchivalMemory`` define disjoint members, and the composed class
   adds none of its own: a method defined twice would be resolved by the MRO without a word.
"""

from __future__ import annotations

import ast
import builtins
import types
from dataclasses import fields
from pathlib import Path

from plugins.context_engineer import (
    compaction,
    compaction_archive,
    compaction_config,
    compaction_media,
    compaction_tool_results,
    hooks,
    hooks_context_tools,
    hooks_session_sweep,
    hooks_shared_vectors,
)
from plugins.context_engineer.archival_memory import ArchivalMemory
from plugins.context_engineer.compaction import CompactionConfig, LayeredCompactionStrategy
from plugins.context_engineer.compaction_media import MediaCompaction
from plugins.context_engineer.hooks import ContextEngineerPlugin

from agent_system.hooks import SchemaBasedPluginHook

PACKAGE = Path(compaction.__file__).resolve().parent
PACKAGE_PREFIX = "plugins.context_engineer."
_REPO_ROOT = Path(__file__).resolve().parents[4]
TEST_ROOTS = (_REPO_ROOT / "src" / "plugins", _REPO_ROOT / "tests")
_CLASS_METADATA_DUNDERS = frozenset({
    "__module__", "__doc__", "__dict__", "__weakref__",
    "__annotations__", "__qualname__", "__firstlineno__", "__static_attributes__",
})


def _package_modules() -> set[str]:
    return {path.stem for path in PACKAGE.glob("*.py")}


def _module_aliases(tree: ast.AST, modules: set[str]) -> tuple[dict[str, set[str]], set[str]]:
    mod_aliases: dict[str, set[str]] = {}
    pkg_aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == "plugins.context_engineer":
                for name in node.names:
                    if name.name in modules:
                        mod_aliases.setdefault(name.asname or name.name, set()).add(name.name)
            elif node.module == "plugins":
                for name in node.names:
                    if name.name == "context_engineer":
                        pkg_aliases.add(name.asname or name.name)
        elif isinstance(node, ast.Import):
            for name in node.names:
                if name.name == "plugins.context_engineer" and name.asname:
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
    if parts is not None and len(parts) == 3 and parts[:2] == ["plugins", "context_engineer"] and parts[2] in modules:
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


def _is_raising_false(node: ast.Call) -> bool:
    for kw in node.keywords:
        if kw.arg == "raising" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
            return True
    return False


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
    """(module, name) of every test monkeypatch/patch targeting a module of ``plugins.context_engineer``."""
    found: set[tuple[str, str]] = set()
    for path in _iter_test_files():
        text = path.read_text(encoding="utf-8")
        if "context_engineer" not in text:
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
                        continue  # e.g. monkeypatch.setattr(atomic_json, "open", ..., raising=False)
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
                    stmt.module == "plugins.context_engineer"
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
        ("compaction_archive", "_SEMANTIC_INDEX_MAX_BATCH"),
        ("compaction_config", "SUMMARY_MIN_CALL_S"),
        ("compaction_config", "SUMMARY_ROUND_S"),
        ("checkpoint", "CHECKPOINT_BUDGET_S"),
        ("hooks_engineer", "StatusScope"),
        ("hooks_engineer", "_MAX_HYSTERESIS_MARKS"),
        ("hooks_tokens", "time"),
    }
    missing_fixtures = expected_fixtures - replaced
    assert not missing_fixtures, f"fixture scan missed expected test patches: {sorted(missing_fixtures)}"

    bound_by_module = {path.stem: _bound(path) for path in PACKAGE.glob("*.py")}
    wrong: list[str] = []
    for module, name in sorted(replaced):
        if name not in bound_by_module.get(module, set()):
            wrong.append(f"{module}.{name}: not bound there")
        if name in ("os", "shutil", "time", "asyncio"):
            continue  # shared stdlib module objects: bound elsewhere too, the patch reaches all
        wrong.extend(
            f"{module}.{name}: also bound in {other}.py, which reads its own"
            for other, names in sorted(bound_by_module.items())
            if other != module and name in names
        )
    assert not wrong, "\n".join(wrong)


def test_shared_mutable_objects_keep_identity() -> None:
    assert compaction._TRIAL is compaction_config._TRIAL
    assert compaction_media._TRIAL is compaction_config._TRIAL
    assert compaction_tool_results._TRIAL is compaction_config._TRIAL
    assert compaction_archive._TRIAL is compaction_config._TRIAL
    assert compaction._index_slots is compaction_archive._index_slots
    assert compaction._index_slot is compaction_archive._index_slot


def test_hooks_reexports_the_process_wide_state_itself() -> None:
    """Tests mutate this state through ``hooks``; a copy would split it in two."""
    for name in ("_SHARED_VECTOR_STORES", "_SHARED_VECTOR_STORES_LOCK", "_SHARED_STORE_FAILED_AT",
                 "_shared_vector_store"):
        assert getattr(hooks, name) is getattr(hooks_shared_vectors, name), name
    for name in ("_SWEEP_LOCK", "_SWEEP_LAST_RUN", "_SWEEP_RUNNING"):
        assert getattr(hooks, name) is getattr(hooks_session_sweep, name), name
    assert hooks_session_sweep._shared_vector_store is hooks_shared_vectors._shared_vector_store


def test_hooks_mixins_are_disjoint_and_never_shadowed() -> None:
    bases = ContextEngineerPlugin.__bases__
    assert len(bases) == 7, f"expected 6 mixins and the hook base, got {[b.__name__ for b in bases]}"
    assert bases[-1] is SchemaBasedPluginHook
    mixins = bases[:-1]

    own = {name for name in ContextEngineerPlugin.__dict__ if name not in _CLASS_METADATA_DUNDERS}
    assert own <= {"__init__", "apply_config", "__abstractmethods__", "_abc_impl"}, sorted(own)
    base_names = set(dir(SchemaBasedPluginHook)) - _CLASS_METADATA_DUNDERS
    instance_names = set(vars(ContextEngineerPlugin(PACKAGE)))
    instance_names |= {f.name for f in fields(CompactionConfig)}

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
            if name in own:
                collisions.append(f"{name}: {mixin.__name__} is shadowed by ContextEngineerPlugin")
            if name in instance_names:
                collisions.append(f"{name}: {mixin.__name__} is shadowed by an instance attribute")
            if name in base_names:
                collisions.append(f"{name}: {mixin.__name__} collides with SchemaBasedPluginHook")
    assert not collisions, "\n".join(collisions)

    # Called as self._is_within(path, root): it must stay a staticmethod.
    assert isinstance(hooks_context_tools.ContextTools.__dict__["_is_within"], staticmethod), (
        "ContextTools._is_within must stay a staticmethod (called as self._is_within(path, root))")


def _imports_the_facade(node: ast.AST) -> bool:
    if isinstance(node, ast.ImportFrom):
        module = node.module or ""
        if node.level:
            # from .hooks / from ..context_engineer.hooks / from . import hooks
            if module.split(".")[-1:] == ["hooks"]:
                return True
            return module in ("", "context_engineer") and any(a.name == "hooks" for a in node.names)
        if module == "plugins.context_engineer.hooks":
            return True
        return module == "plugins.context_engineer" and any(a.name == "hooks" for a in node.names)
    if isinstance(node, ast.Import):
        return any(a.name == "plugins.context_engineer.hooks" for a in node.names)
    return False


def test_no_hooks_module_imports_the_facade_at_runtime() -> None:
    offenders: list[str] = []
    for path in sorted(PACKAGE.glob("hooks_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        # Only the body of `if TYPE_CHECKING:` is exempt -- its else branch runs.
        guarded = {id(n) for stmt in ast.walk(tree) if _is_type_checking_if(stmt)
                   for body_stmt in stmt.body for n in ast.walk(body_stmt)}
        offenders.extend(f"{path.name}:{node.lineno}" for node in ast.walk(tree)
                         if id(node) not in guarded and _imports_the_facade(node))
    assert not offenders, f"runtime import of the hooks facade: {offenders}"


def test_archival_layers_are_disjoint_and_the_composed_class_adds_nothing() -> None:
    layers = [cls for cls in ArchivalMemory.__mro__[1:] if cls is not object]
    assert len(layers) == 4, f"expected 4 archival layers, got {[cls.__name__ for cls in layers]}"
    own = {name for name in ArchivalMemory.__dict__ if name not in _CLASS_METADATA_DUNDERS}
    assert not own, f"ArchivalMemory defines {sorted(own)} itself"
    seen: dict[str, str] = {}
    collisions = []
    for layer in layers:
        for name in layer.__dict__:
            if name in _CLASS_METADATA_DUNDERS:
                continue
            if name in seen:
                collisions.append(f"{name}: defined in both {seen[name]} and {layer.__name__}")
            seen[name] = layer.__name__
    assert not collisions, "\n".join(collisions)


def test_compaction_mixins_are_disjoint_and_preserve_unbound_contracts() -> None:
    mixins = list(LayeredCompactionStrategy.__bases__)
    assert len(mixins) == 4, f"expected 4 domain mixins, got {[m.__name__ for m in mixins]}"

    strategy_own_members = {
        name for name in LayeredCompactionStrategy.__dict__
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
            if name in strategy_own_members:
                collisions.append(f"{name}: {mixin.__name__} is shadowed by LayeredCompactionStrategy")
    assert not collisions, "\n".join(collisions)

    # tests/config/test_data_dir.py invokes LayeredCompactionStrategy._estimate_item_bytes(None, item) unbound.
    assert isinstance(MediaCompaction.__dict__["_estimate_item_bytes"], types.FunctionType)
