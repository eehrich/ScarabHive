"""coding_cli is split into modules; a test that replaces a module's name (monkeypatch.setattr) reaches only the
code that reads that module's binding. A name another module of the package binds itself -- imported by name,
or defined anew -- is read there past the replacement: the test runs against the real value (the data root,
the wake), and stays green. So every name a test replaces is bound in one module of the package, its home; the
others read it as ``<home>.<name>``.
"""
from __future__ import annotations

import ast
from pathlib import Path

from plugins.coding_cli import server

#: The package as it is imported: the code the tests run, wherever it lies.
PACKAGE = Path(server.__file__).resolve().parent
_HERE = Path(__file__).resolve().parents[1]
TESTS = [_HERE / "tests", _HERE.parent / "llm_coding_cli" / "tests"]


def _module_aliases(tree: ast.AST) -> dict[str, str]:
    """alias -> module of the package, for ``from plugins.coding_cli import x as alias`` anywhere in a file."""
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "plugins.coding_cli":
            for name in node.names:
                aliases[name.asname or name.name] = name.name
    return aliases


def _replaced() -> set[tuple[str, str]]:
    """(module, name) of every monkeypatch.setattr(<package module>, "<name>", ...) in the tests."""
    found = set()
    for folder in TESTS:
        for path in folder.glob("test_*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            aliases = _module_aliases(tree)
            for node in ast.walk(tree):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "setattr"
                        and len(node.args) >= 2 and isinstance(node.args[0], ast.Name)
                        and node.args[0].id in aliases and isinstance(node.args[1], ast.Constant)):
                    found.add((aliases[node.args[0].id], node.args[1].value))
    return found


def _bound(module: Path) -> set[str]:
    """The names a module binds at its top level: imported by name, defined, assigned."""
    names = set()
    for node in ast.parse(module.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names |= {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    return names


def _read(module: Path) -> set[str]:
    """The names a module reads somewhere in its code. A name it only binds -- a re-export for a caller
    outside the package -- is never read past a replacement here."""
    return {node.id for node in ast.walk(ast.parse(module.read_text(encoding="utf-8")))
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}


def test_every_name_a_test_replaces_is_bound_in_its_module_alone():
    replaced = _replaced()
    assert ("constants", "POLL_S") in replaced, "fixture: the scan finds the tests' replacements"
    modules = {path.stem: _bound(path) for path in PACKAGE.glob("*.py")}
    readers = {path.stem: _read(path) for path in PACKAGE.glob("*.py")}
    wrong = []
    for module, name in sorted(replaced):
        if name in ("os", "shutil", "time", "asyncio"):
            continue  # a standard module: a test replaces its attribute, the module object is shared
        if name not in modules.get(module, set()):
            wrong.append(f"{module}.{name}: not bound there")
        wrong += [f"{module}.{name}: also bound in {other}.py, which reads its own"
                  for other, names in modules.items()
                  if other != module and name in names and name in readers[other]]
    assert not wrong, "\n".join(wrong)
