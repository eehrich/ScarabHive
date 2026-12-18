"""Every third-party import a plugin makes must be declared somewhere.

The failure this guards against reached production on 2026-08-20:
image_compose imported svglib/reportlab (lazy, at render time), declared
nothing, and the local venv happened to have both transitively — so every
test was green. A fresh server venv did not, and every SVG layer failed at
render time with a pip hint in the error message.

"Declared somewhere" means: in requirements/core.txt (framework-owned) or in
the plugin's own plugin.toml `dependencies` or `optional_dependencies` (an
optional import has to cope with its absence, but it is declared all the
same). Transitive availability does not count — it is exactly what made the
gap invisible.
"""
from __future__ import annotations

import ast
import importlib.util
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib

#: import name -> pip distribution name, where they differ.
IMPORT_TO_DIST = {
    "pil": "pillow", "yaml": "pyyaml", "cv2": "opencv-python",
    "bs4": "beautifulsoup4", "dotenv": "python-dotenv",
    "dateutil": "python-dateutil", "fitz": "pymupdf",
    "tavily": "tavily-python", "ruamel": "ruamel.yaml",
    # Coarse: `google` is a namespace shared by many dists (google-cloud-*,
    # google-auth). Today the only google import in any plugin is genai; a
    # plugin importing e.g. google.cloud would slip past this mapping and
    # needs its own entry then.
    "google": "google-genai",
    # Same shape: `opentelemetry` is the namespace of the api, sdk and every
    # exporter dist. The otel plugin declares all it imports; the api stands
    # for the namespace here.
    "opentelemetry": "opentelemetry-api",
}

#: (plugin, import) pairs that are deliberately undeclared, each with a reason. A plugin may name its own in its
#: plugin.toml instead -- ``undeclared_imports = [...]`` under [plugin], the reason in a comment beside it -- so a
#: plugin root this list does not know keeps its exceptions to itself.
KNOWN_OPTIONAL = {
    # Dev-layout absolute import (`from src.plugins...`) in __main__/cli —
    # not a package.
    ("sqlite_query", "src"),
    # reportlab 4's old raster backend (dist rl_renderPM): accepted where an
    # older install has it, since reportlab 4 falls back to it; never
    # installed by us -- it has no wheel for current Pythons on macOS.
    ("image_compose", "_rl_renderPM"),
}


def _norm(name: str) -> str:
    return name.lower().replace("-", "_").replace(".", "_")


def _core_dists() -> set[str]:
    out = set()
    for req in (REPO_ROOT / "requirements").glob("*.txt"):
        # all.txt and optional.txt are aggregates of the manifests; private.txt
        # is the private roots' own declarations, not something a public
        # plugin may lean on.
        if req.name in ("all.txt", "optional.txt", "private.txt"):
            continue
        for line in req.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.split("#")[0].strip()
            if line:
                out.add(_norm(re.split(r"[<>=\[\s]", line)[0]))
    return out


#: Every root scripts/aggregate_plugin_deps.py collects from — read FROM the
#: aggregator, not copied. A root the aggregator reads but this guard does not
#: is a package whose undeclared imports reach a fresh install unchecked, which
#: is how a whole plugin root stayed unscanned while its manifests fed
#: requirements/all.txt. A second hand-kept list would drift the same way.
def _aggregator_roots() -> tuple[str, ...]:
    spec = importlib.util.spec_from_file_location(
        "_aggregate_plugin_deps", REPO_ROOT / "scripts" / "aggregate_plugin_deps.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # import-safe: main() is behind __main__
    return tuple(p.name for p in (*module.PLUGIN_DIRS, *module.PRIVATE_PLUGIN_DIRS))


PLUGIN_ROOTS = _aggregator_roots()


def _plugin_dirs() -> list[Path]:
    """Every package under a plugin root — with or without a manifest.

    A missing plugin.toml is not a reason to skip: it means the package
    declares nothing, so its third-party imports are exactly the ones at risk
    (one package imported numpy with no manifest at all). Scanning it with
    an empty declaration set is what makes "no manifest" safe rather than
    invisible.
    """
    roots = [REPO_ROOT / "src" / name for name in PLUGIN_ROOTS]
    return sorted(d for root in roots if root.is_dir()
                  for d in root.iterdir()
                  # Same skip rule as the aggregator (startswith "." or "_"):
                  # two lists that must agree about which packages exist may
                  # not disagree about which ones to ignore.
                  if d.is_dir() and not d.name.startswith((".", "_")))


def _declared(plugin_dir: Path) -> set[str]:
    manifest = plugin_dir / "plugin.toml"
    if not manifest.exists():
        return set()
    data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    deps = [*data.get("plugin", {}).get("dependencies", []),
            *data.get("plugin", {}).get("optional_dependencies", [])]
    reqs = data.get("plugin", {}).get("requires", {})
    names = {re.split(r"[<>=\[\s]", d)[0] for d in deps}
    names |= {k for k in reqs if k != "agent_system"}
    return {_norm(n) for n in names}


def _undeclared_on_purpose(plugin_dir: Path) -> set[str]:
    """The imports a plugin's manifest names as left undeclared on purpose (``undeclared_imports``)."""
    manifest = plugin_dir / "plugin.toml"
    if not manifest.exists():
        return set()
    names = tomllib.loads(manifest.read_text(encoding="utf-8")).get("plugin", {}).get("undeclared_imports", [])
    assert isinstance(names, list) and all(isinstance(n, str) for n in names), (
        f"{plugin_dir.name}: undeclared_imports must be a list of import names")
    return set(names)


def _third_party_imports(plugin_dir: Path) -> set[str]:
    stdlib = set(sys.stdlib_module_names)
    found = set()
    # Script folders (no __init__.py, an eval's build and check scripts) import each other by name, from their own
    # folder or a neighbour put on sys.path: a module the plugin carries as a script is no pip name.
    scripts = {py.stem for py in plugin_dir.rglob("*.py") if not (py.parent / "__init__.py").exists()}
    # Likewise a package the plugin carries at the top of such a folder (an eval's template project): its tests
    # import it by name, from wherever the eval puts it on sys.path.
    scripts |= {init.parent.name for init in plugin_dir.rglob("__init__.py")
                if init.parent != plugin_dir and not (init.parent.parent / "__init__.py").exists()}
    for py in plugin_dir.rglob("*.py"):
        # tests/ and test_suite/ are dev tooling: they never ship to a server
        # venv, and their sibling imports (`from run import ...`) are local
        # modules that no pip name could satisfy. Measured 2026-09-01: the
        # three test_suite dirs import stdlib and siblings only, so excluding
        # them hides no real dependency.
        if "tests" in py.parts or "test_suite" in py.parts:
            continue
        # utf-8-sig: a BOM survives plain utf-8 reading as ﻿ and makes
        # ast.parse throw — which the old `except SyntaxError: continue`
        # swallowed, silently blinding this guard for the file (that is how
        # llm_openai/openai_client.py escaped the scan once). Parse failures
        # are now loud: a plugin file the guard cannot read is a finding,
        # not a skip.
        try:
            tree = ast.parse(py.read_text(encoding="utf-8-sig", errors="replace"))
        except SyntaxError as e:
            raise AssertionError(
                f"{py} is unparseable ({e}) — the dependency guard cannot "
                f"scan it, so its imports would go unchecked") from e
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                mods = [node.module]
            for mod in mods:
                top = mod.split(".")[0]
                if top.lower() in stdlib:
                    continue
                # The framework, src/plugins and the plugin's own root. Another
                # root is NOT skipped: a public plugin must not import a
                # package the open-source checkout does not carry.
                if top in ("agent_system", "plugins", plugin_dir.parent.name):
                    continue
                if top in scripts:
                    continue
                found.add(top)
    return found


def test_a_plugin_names_the_imports_it_leaves_undeclared_on_purpose(tmp_path):
    plugin = tmp_path / "src" / "plugins_extra" / "probe"
    plugin.mkdir(parents=True)
    (plugin / "plugin.toml").write_text('[plugin]\nname = "probe"\nundeclared_imports = ["kernels"]\n',
                                        encoding="utf-8")
    (tmp_path / "src" / "plugins" / "plain").mkdir(parents=True)

    assert _undeclared_on_purpose(plugin) == {"kernels"}
    assert _undeclared_on_purpose(tmp_path / "src" / "plugins" / "plain") == set(), "no manifest: nothing"


def test_an_import_from_another_plugin_root_is_a_finding(tmp_path):
    """Only a plugin's own root counts as internal: a public plugin importing a
    package the open-source checkout does not carry would break there."""
    plugin = tmp_path / "src" / "plugins" / "probe"
    plugin.mkdir(parents=True)
    (plugin / "mod.py").write_text(
        "import plugins.other\nimport plugins_extra.thing\nimport agent_system\n", encoding="utf-8")

    assert _third_party_imports(plugin) == {"plugins_extra"}


def test_a_script_folder_importing_its_neighbours_is_no_finding(tmp_path):
    """An eval's scripts import each other by name, from a neighbouring folder too; a pip name beside them still
    counts. In a package folder a bare name is no local module and stays a finding."""
    plugin = tmp_path / "src" / "plugins" / "probe"
    (plugin / "evals" / "one").mkdir(parents=True)
    (plugin / "evals" / "two").mkdir()
    (plugin / "evals" / "one" / "build.py").write_text("import yaml\n", encoding="utf-8")
    (plugin / "evals" / "two" / "check.py").write_text("from build import x\nimport numpy\n", encoding="utf-8")
    (plugin / "pkg").mkdir()
    (plugin / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (plugin / "pkg" / "helper.py").write_text("", encoding="utf-8")
    (plugin / "pkg" / "use.py").write_text("import helper\n", encoding="utf-8")

    assert _third_party_imports(plugin) == {"yaml", "numpy", "helper"}


def test_a_package_the_plugin_carries_is_no_finding(tmp_path):
    """An eval's template project is a package of its own, imported by name from tests beside it; a package nested
    in another is reached through its parent, and a bare import of its name stays a finding."""
    plugin = tmp_path / "src" / "plugins" / "probe"
    (plugin / "evals" / "template" / "ledger" / "inner").mkdir(parents=True)
    (plugin / "evals" / "template" / "ledger" / "__init__.py").write_text("", encoding="utf-8")
    (plugin / "evals" / "template" / "ledger" / "inner" / "__init__.py").write_text("", encoding="utf-8")
    (plugin / "evals" / "hidden").mkdir()
    (plugin / "evals" / "hidden" / "check_it.py").write_text(
        "from ledger.parse import x\nimport inner\nimport numpy\n", encoding="utf-8")

    assert _third_party_imports(plugin) == {"inner", "numpy"}


def test_scan_covers_packages_without_a_manifest(tmp_path, monkeypatch):
    """A package with no plugin.toml must be scanned, not skipped.

    The enumeration used to require a manifest, so a package without one was
    invisible — a package imported numpy at module level for years and no
    guard saw it. It has a manifest now, which is exactly why this needs its
    own test: with every offender declared, reverting the enumeration would
    leave the suite green and the hole open.

    The test builds its own plugin roots. Whether a real root still holds a
    package without a manifest depends on which roots a checkout has, and
    tells nothing about the enumeration: with every package declared, the
    test would fail in every checkout that has a further root.
    """
    for root, name, manifest in (("plugins", "declared", True), ("plugins", "bare", False),
                                 ("plugins_extra", "also_bare", False), ("plugins", "_private", False),
                                 ("plugins", ".hidden", False)):
        package = tmp_path / "src" / root / name
        package.mkdir(parents=True)
        if manifest:
            (package / "plugin.toml").write_text(
                '[plugin]\nname = "declared"\ndependencies = ["numpy>=2"]\n', encoding="utf-8")
    (tmp_path / "src" / "plugins" / "loose.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sys.modules[__name__], "PLUGIN_ROOTS", ["plugins", "plugins_extra", "plugins_absent"])

    dirs = _plugin_dirs()

    assert [(d.parent.name, d.name) for d in dirs] == [
        ("plugins", "bare"), ("plugins", "declared"), ("plugins_extra", "also_bare")]
    manifestless = [d for d in dirs if not (d / "plugin.toml").exists()]
    assert [d.name for d in manifestless] == ["bare", "also_bare"]
    for d in manifestless:
        assert _declared(d) == set(), f"{d.name}: expected an empty declaration set"
    assert _declared(tmp_path / "src" / "plugins" / "declared") == {"numpy"}


def test_every_import_is_declared_in_core_or_the_plugins_toml():
    core = _core_dists()
    assert len(core) >= 20, "core requirements did not load — test would be vacuous"
    plugins = _plugin_dirs()
    assert len(plugins) >= 65, f"only {len(plugins)} plugins found — scan went blind"
    assert "plugins" in PLUGIN_ROOTS, (
        f"aggregator reports only {PLUGIN_ROOTS} — root list did not load")
    scanned_roots = {d.parent.name for d in plugins}
    present_roots = {r for r in PLUGIN_ROOTS if (REPO_ROOT / "src" / r).is_dir()}
    assert scanned_roots == present_roots, (
        f"scan covers {sorted(scanned_roots)}, aggregator collects from "
        f"{sorted(PLUGIN_ROOTS)} — a root only the aggregator sees is unguarded")

    offenders = []
    scanned_imports = 0
    for plugin_dir in plugins:
        declared = _declared(plugin_dir)
        on_purpose = _undeclared_on_purpose(plugin_dir)
        for imp in sorted(_third_party_imports(plugin_dir)):
            scanned_imports += 1
            if (plugin_dir.name, imp) in KNOWN_OPTIONAL or imp in on_purpose:
                continue
            dist = _norm(IMPORT_TO_DIST.get(imp.lower(), imp))
            if dist in core or dist in declared or _norm(imp) in declared:
                continue
            offenders.append(f"{plugin_dir.name}: imports {imp!r} "
                             f"(dist {dist!r}) — not in core.txt, not in its "
                             f"plugin.toml dependencies")

    assert scanned_imports >= 50, "no imports collected — scanner broken"
    assert not offenders, (
        "Undeclared third-party imports. They may work locally through "
        "TRANSITIVE installs and fail on a fresh server (that is how "
        "image_compose lost SVG rendering in production):\n  "
        + "\n  ".join(offenders))


#: Core llm/ imports that deliberately live on a PLUGIN-declared dist, each
#: with the reason. EMPTY since 2026-08-26: GeminiTTSClient (the last SDK
#: import, google-genai in tts.py) moved to plugins/llm_gemini — core
#: llm/ is fully SDK-free. Anything new here needs a written justification.
CORE_LLM_KNOWN_PLUGIN_DEPS: set = set()


def test_core_llm_imports_stay_provider_free():
    """The provider split's core invariant: src/agent_system/llm/ must not
    grow imports of plugin-owned SDKs. The SDKs left requirements/core.txt,
    so a new core import of one works locally (all.txt installs everything)
    and fails exactly on installs that trim plugins — invisible to every
    other test."""
    core = _core_dists()
    llm_dir = REPO_ROOT / "src" / "agent_system" / "llm"
    assert llm_dir.is_dir()

    imports = _third_party_imports(llm_dir)
    assert len(imports) >= 3, f"scanner collected only {imports} — went blind"

    offenders = [
        imp for imp in sorted(imports)
        if imp not in CORE_LLM_KNOWN_PLUGIN_DEPS
        and _norm(IMPORT_TO_DIST.get(imp.lower(), imp)) not in core
    ]
    assert not offenders, (
        f"core llm/ imports third-party packages that core.txt does not "
        f"declare: {offenders} — either the dep belongs back in core.txt or "
        f"the code belongs in a plugin (documented exceptions: "
        f"{sorted(CORE_LLM_KNOWN_PLUGIN_DEPS)})")


def test_plugin_modules_use_no_parent_relative_imports():
    """Review finding (moved code class): code moved from agent_system into a
    plugin keeps its `from ..hooks import ...` — which now resolves inside the
    plugin root, fails, and (in hook paths wrapped in except Exception) dies
    SILENTLY. Level-1 relative imports (same plugin package) are fine;
    anything above must be absolute.

    src/plugins only. A further plugin root may do the opposite on purpose:
    its plugins reach a shared package of that root through `from ..<shared>`,
    and discovery pre-registers that module for them. The guard used to sit on the LLM providers' own root; they
    live under src/plugins now, and the rule was never about them in
    particular.

    A folder with its own pytest.ini is a project of its own that a plugin carries as an example (sample
    code a seed script copies into a project's repository): it is never imported as part of the plugins
    package, and its tests import their siblings relatively from that folder as root -- not looked at."""
    root = REPO_ROOT / "src" / "plugins"
    standalone = [ini.parent for ini in root.rglob("pytest.ini")]
    offenders = []
    scanned = 0
    for py in root.rglob("*.py"):
        if any(project in py.parents for project in standalone):
            continue
        scanned += 1
        tree = ast.parse(py.read_text(encoding="utf-8-sig", errors="replace"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level >= 2:
                offenders.append(
                    f"{py.relative_to(root)}:{node.lineno}: "
                    f"from {'.' * node.level}{node.module or ''} import ...")
    assert scanned >= 400, f"the scan walked only {scanned} modules — it went blind"
    assert not offenders, (
        "parent-relative imports inside src/plugins resolve against the "
        "plugins package, not agent_system — make them absolute:\n  "
        + "\n  ".join(offenders))


def _plugin_imports(plugin_dir: Path, plugins: dict[str, set[str]]) -> set[str]:
    """The other plugins this plugin imports from, in any plugin root (``plugins.<name>``, ``plugins_x.<name>``,
    ``src.plugins.<name>``; ``plugins``: root -> its plugins); tests and test suites excluded, as for the pip scan."""
    found = set()
    for py in plugin_dir.rglob("*.py"):
        if "tests" in py.parts or "test_suite" in py.parts:
            continue
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8-sig", errors="replace"))):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                mods = [node.module]
            for mod in mods:
                parts = mod.split(".")
                if parts[0] == "src":
                    parts = parts[1:]
                if len(parts) > 1 and parts[1] in plugins.get(parts[0], ()):
                    found.add(parts[1])
    found.discard(plugin_dir.name)
    return found


def test_every_import_of_another_plugin_is_declared_in_plugins():
    """A plugin that imports another names it in ``plugins = [...]`` of its plugin.toml, and names nothing it does not
    import. A plugin that read another's store with nothing saying so failed at the first import when shipped alone or
    with the other left out of an install -- a lazy import only when the feature ran. The
    runtime reports a declared plugin that is not installed when it starts (Runtime._check_required_plugins)."""
    from agent_system.plugins.plugin_manifest import plugin_requirements

    offenders = []
    edges = 0
    roots = {d.parent for d in _plugin_dirs()}
    plugins = {root.name: {d.name for d in root.iterdir() if (d / "plugin.toml").is_file()} for root in roots}
    for root in sorted(roots):
        for name in sorted(plugins[root.name]):
            plugin_dir = root / name
            meta = tomllib.loads((plugin_dir / "plugin.toml").read_text(encoding="utf-8")).get("plugin", {})
            declared = set(plugin_requirements(meta))
            imported = _plugin_imports(plugin_dir, plugins)
            edges += len(imported)
            for missing in sorted(imported - declared):
                offenders.append(f"{root.name}/{name}: imports plugin {missing!r}, not in its plugins = [...]")
            for stale in sorted(declared - imported):
                offenders.append(f"{root.name}/{name}: declares plugin {stale!r} in plugins = [...] but imports nothing "
                                 f"from it")
    assert edges >= 15, f"only {edges} imports between plugins found — the scan went blind"
    assert not offenders, "plugin.toml `plugins` out of step with the imports:\n  " + "\n  ".join(offenders)
