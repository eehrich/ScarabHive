"""A yes/no setting is read by as_bool, not by its truth: "false", which a ${VAR} brings as text, is true in Python.

It left the capture of conversations on that an operator had switched off so.
"""
import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
FILES = sorted(p for part in ("agent_system", "plugins") for p in (SRC / part).rglob("*.py") if "tests" not in p.parts)
#: What a plugin calls the settings it was given.
CONFIGS = {"config", "config_dict", "cfg", "merged", "server_config", "plugin_config", "phase_config"}
#: What reads a setting right. BoundRoot reads the require_root it is handed itself.
READERS = {"as_bool", "_as_bool", "as_restriction"}


def _name(node: ast.AST) -> str:
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""


def _is_switch(node: ast.AST) -> bool:
    """<config>.get("x", True) or getattr(server_config, "x", False): a setting whose default is a yes or no."""
    if not (isinstance(node, ast.Call) and node.args and isinstance(node.args[-1], ast.Constant)
            and isinstance(node.args[-1].value, bool)):
        return False
    by_get = isinstance(node.func, ast.Attribute) and node.func.attr == "get" and _name(node.func.value) in CONFIGS
    return by_get or (_name(node.func) == "getattr" and _name(node.args[0]) == "server_config")


def bare_switches(source: str) -> list[int]:
    """The lines that take such a setting as it is. `is True` may: on takes a real true there, text leaves it off."""
    tree = ast.parse(source)
    read_right = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _name(node.func) in READERS:
            read_right.update(node.args)
        elif isinstance(node, ast.keyword) and node.arg == "require_root":
            read_right.add(node.value)
        elif isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.Is) and ast.unparse(node.comparators[0]) == "True":
            read_right.add(node.left)
    return [node.lineno for node in ast.walk(tree) if _is_switch(node) and node not in read_right]


@pytest.mark.parametrize("source, found", [
    ("x = bool(config.get('a', True))", [1]), ("if self.config.get('a', True): pass", [1]),
    ("x = bool(getattr(server_config, 'a', False))", [1]), ("x = as_bool(config.get('a', True))", []),
    ("x = getattr(server_config, 'a', True) is not False", [1]), ("x = getattr(server_config, 'a', False) is True", []),
    ("x = BoundRoot(require_root=cfg.get('require_root', False))", []), ("x = bool(answer.get('a', True))", [])])
def test_the_search_finds_what_it_is_for(source, found):
    assert bare_switches(source) == found


def test_no_setting_is_taken_by_its_truth():
    assert len(FILES) > 300, "fixture: the sources were not found"
    found = [f"{path.relative_to(SRC).as_posix()}:{line}" for path in FILES
             for line in bare_switches(path.read_text(encoding="utf-8-sig"))]
    assert not found, f"read these with as_bool (agent_system.utils.params): {found}"
