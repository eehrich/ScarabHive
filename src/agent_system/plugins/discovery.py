"""Plugin discovery: the plugin types that a set of directories and the installed entry points provide, each with its
factory.

A plugin is a folder with an entrypoint module (``plugin.py``, or the one its ``plugin.toml`` names) or a single
``.py`` file. Its module exports ``PLUGIN_FACTORY`` (or the factory the manifest names) and is called like the folder
or file, unless it has a ``PLUGIN_NAME`` or a ``register()`` that answers ``(name, factory)``.
"""

from __future__ import annotations

import importlib.util
import inspect
import logging
import sys
import types
from importlib import metadata as installed_metadata
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator

from ..tools.base import ToolServer
from .plugin_manifest import load_plugin_metadata, parse_entrypoint, single_file_plugins

logger = logging.getLogger(__name__)


def _record(failures: dict[str, str] | None, name: str, error: BaseException) -> None:
    """Note in *failures* (plugin name -> why, one line) that a plugin did not load; logged already."""
    if failures is None:
        return
    text = str(error).strip().splitlines()[0] if str(error).strip() else ""
    failures[name] = f"{type(error).__name__}: {text}" if text else type(error).__name__


def _held_elsewhere(taken: dict[str, str] | None, name: str, root: str) -> bool:
    """Whether another root of the same package name claimed ``name`` earlier in
    this discovery (see _ModuleNames); warned about when so."""
    holder = taken.get(name, root) if taken is not None else root
    if holder != root:
        logger.warning(
            "'%s' in %s is not loaded: %s, an earlier plugin directory of the same name, "
            "has one, and both would be the same module", name, root, holder)
        return True
    return False


def _hold(taken: dict[str, str] | None, name: str, root: str) -> None:
    if taken is not None:
        taken.setdefault(name, root)


def _ensure_package(name: str, folder: Path) -> None:
    """A package ``name`` for relative imports to resolve against; its ``__init__.py`` is not run."""
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(folder.resolve())]
        sys.modules[name] = package


def _already_loaded(module_name: str, file: Path) -> types.ModuleType | None:
    """The module ``module_name`` if it was loaded from this ``file``, else None.

    Discovery runs several times per process; executed again, a module gives its classes a second identity and
    ``isinstance`` fails between the two. By file, not by name: two directories may have the same name.
    """
    module = sys.modules.get(module_name)
    try:
        return module if Path(module.__file__).resolve() == file.resolve() else None
    except (AttributeError, TypeError, OSError):  # not loaded, or a package of _ensure_package
        return None


def _execute(module_name: str, file: Path) -> types.ModuleType:
    """The module of ``file`` under ``module_name``, executed unless it was before.

    When its code raises, ``sys.modules`` is as it was: the half-executed module would pass for a loaded one at the
    next discovery, and another directory's module of that name would be executed afresh.
    """
    if (loaded := _already_loaded(module_name, file)) is not None:
        return loaded
    spec = importlib.util.spec_from_file_location(module_name, str(file))
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(module_name)
    # A single file x.py beside a plugin folder x/ runs, but must not replace the folder's package.
    claims = file.name == "__init__.py" or not hasattr(previous, "__path__")
    if claims:
        sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:  # sys.exit() in a module too
        if claims and previous is None:
            sys.modules.pop(module_name, None)
        elif claims:
            sys.modules[module_name] = previous
        raise
    return module


def _register_shared_modules(path: Path, package: str, taken: dict[str, str] | None = None) -> None:
    """Load a root's library packages (folders with an ``__init__.py`` that are no plugin), so that
    ``from ..shared import x`` works in its plugins."""
    root = str(path.resolve())
    for folder in sorted(path.iterdir()):
        init_file = folder / "__init__.py"
        if not init_file.exists() or (folder / "plugin.py").exists() or load_plugin_metadata(folder):
            continue
        if _held_elsewhere(taken, folder.name, root):
            continue
        _hold(taken, folder.name, root)
        module_name = f"{package}.{folder.name}"
        try:
            _execute(module_name, init_file)  # first, as an import does: its modules import from it
            for file in sorted(folder.glob("*.py")):
                if file != init_file and f"{module_name}.{file.stem}" not in sys.modules:
                    _execute(f"{module_name}.{file.stem}", file)
        except Exception as e:
            logger.warning("Failed to register shared module %s: %s", module_name, e, exc_info=True)


def _candidates(path: Path, failures: dict[str, str] | None) -> Iterator[tuple[str, Path, str, dict[str, Any]]]:
    """What may be a plugin in a directory: ``(name, module file, factory name, manifest)``.

    A folder without the module is a library, unless its manifest names an entrypoint: that is a failure.
    """
    for folder in sorted(path.iterdir()):
        if not folder.is_dir():
            continue
        manifest = load_plugin_metadata(folder)
        module, factory = parse_entrypoint(manifest)
        file = folder / f"{module}.py"
        if file.exists():
            yield folder.name, file, factory, manifest
        elif manifest.get("entrypoint"):
            logger.warning("Plugin %s is not loaded: its entrypoint '%s' names %s, which does not exist",
                           folder.name, manifest["entrypoint"], file)
            _record(failures, folder.name, FileNotFoundError(f"no {file.name} for the entrypoint of plugin.toml"))
    for file in single_file_plugins(path):
        yield file.stem, file, "PLUGIN_FACTORY", {}


def _factory_of(module: types.ModuleType, factory_name: str, name: str) -> tuple[str, Any] | None:
    """The plugin type a module provides and its factory; None when it exports none."""
    if inspect.isfunction(getattr(module, "register", None)):
        name, factory = module.register()
        return name, factory
    factory = getattr(module, factory_name, None) or getattr(module, "PLUGIN_FACTORY", None)
    return (getattr(module, "PLUGIN_NAME", None) or name, factory) if factory else None


def _attach_manifest(factory: Any, manifest: dict[str, Any]) -> None:
    """Keep the manifest on the factory, where the runtime and the CLI read it."""
    if not manifest:
        return
    try:
        factory._plugin_metadata = manifest
    except (AttributeError, TypeError) as e:  # a bound method, a builtin: it works without
        logger.debug("No manifest attached to %s: %s", factory, e)


def discover_plugins(path: Path, taken: dict[str, str] | None = None,
                     failures: dict[str, str] | None = None) -> Dict[str, Callable[..., ToolServer]]:
    """The plugins of one directory: type -> factory (see the module docstring for what counts as a plugin).

    ``taken``: module name -> the root that claimed it, over the roots of one package name (see _ModuleNames). A name
    another root claimed is skipped here; the names tried here are added, loaded or not. ``failures``: as in
    ``discover_all_plugins``.
    """
    out: Dict[str, Callable[..., ToolServer]] = {}
    if not (path and path.is_dir()):
        return out
    # The package is called like the directory: under one fixed name, a relative import in one root's plugins would
    # read another root's files.
    package, root = path.name, str(path.resolve())
    _ensure_package(package, path)
    _register_shared_modules(path, package, taken)

    for name, file, factory_name, manifest in _candidates(path, failures):
        if _held_elsewhere(taken, name, root):
            continue
        _hold(taken, name, root)
        module_name = f"{package}.{name}"
        if file.parent != path:
            _ensure_package(module_name, file.parent)
            module_name = f"{module_name}.{file.stem}"
        try:
            found = _factory_of(_execute(module_name, file), factory_name, name)
            if found is None and manifest.get("entrypoint"):
                raise AttributeError(f"{file.name} has no {factory_name} and no PLUGIN_FACTORY")
        except Exception as e:
            logger.warning("Failed to load plugin %s: %s", file, e, exc_info=True)
            _record(failures, name, e)
            continue
        if found is None:
            logger.debug("%s exports no plugin factory", file)
            continue
        plugin_type, factory = found
        _attach_manifest(factory, manifest)
        _add_plugins(out, {plugin_type: factory}, str(file))
    return out


#: Entry point group a packaged plugin declares to be discovered.
ENTRYPOINT_GROUP = "agent_system.tool_plugins"
#: The group's earlier name: a plugin installed from elsewhere may still declare it.
LEGACY_ENTRYPOINT_GROUP = "agent_system.mcp_plugins"


def _packaged_manifest(factory: Any) -> dict[str, Any]:
    """The ``plugin.toml`` in the top-level package a factory comes from, or beside its module when it has none."""
    try:
        spec = importlib.util.find_spec(factory.__module__.split(".")[0])
        places = list(spec.submodule_search_locations or [])
        return load_plugin_metadata(Path(places[0]) if places else Path(spec.origin).parent)
    except (AttributeError, ImportError, TypeError, ValueError) as e:  # built elsewhere: no module, or one without a spec
        logger.debug("No manifest found for %s: %s", factory, e)
        return {}


def discover_entrypoint_plugins(group: str = ENTRYPOINT_GROUP,
                                failures: dict[str, str] | None = None) -> Dict[str, Callable[..., ToolServer]]:
    """The plugins of installed packages: entry point name -> factory.

    An entry point names a factory called with ``(name, system_config, server_config)`` -- plus ``registry=`` when it
    carries ``_accepts_registry`` -- that returns a ToolServer (``runtime._construct``).
    """
    out: Dict[str, Callable[..., ToolServer]] = {}
    groups = (group, LEGACY_ENTRYPOINT_GROUP) if group == ENTRYPOINT_GROUP else (group,)
    installed = installed_metadata.entry_points()
    for entry_point in [ep for name in groups for ep in installed.select(group=name)]:
        try:
            factory = entry_point.load()
            if not callable(factory):
                raise TypeError(f"{entry_point.name} is no factory but a {type(factory).__name__}")
        except Exception as e:
            logger.warning("Failed to load entrypoint plugin %s: %s", entry_point, e, exc_info=True)
            _record(failures, entry_point.name, e)
            continue
        _attach_manifest(factory, _packaged_manifest(factory))
        _add_plugins(out, {entry_point.name: factory}, str(entry_point))
    return out


def default_plugin_dirs() -> list[Path]:
    """Where discovery looks when no directories are given: the ``plugins`` package, imported, left there by an
    earlier discovery, or importable. ONE directory -- ``config.plugins.plugin_dirs`` may list more, and callers that
    want all of them pass them."""
    package = sys.modules.get("plugins") or importlib.util.find_spec("plugins")
    places = getattr(package, "__path__", None) or getattr(package, "submodule_search_locations", None)
    return [Path(place) for place in places or []]


class _ModuleNames:
    """``discover_plugins`` over several roots, without two of them loading the same module name.

    Two roots called ``plugins`` with a folder, file or shared module of the same name would both be the module
    ``plugins.<name>``: the second would replace the first in ``sys.modules`` and run its relative imports against the
    first root's files. So the first root that has the name claims it, whether its module loads or not -- freed by a
    failure, the name would go back and forth between discoveries. By resolved root: a directory listed twice loads
    and warns about nothing twice.

    Only roots discovered together are kept apart; two of the same name one after the other share the module names.
    """

    def __init__(self, failures: dict[str, str] | None = None) -> None:
        self._taken: dict[str, dict[str, str]] = {}
        self._failures = failures

    def discover(self, path: Path) -> dict[str, Callable[..., ToolServer]]:
        return discover_plugins(path, taken=self._taken.setdefault(path.name, {}), failures=self._failures)


def _add_plugins(plugins: Dict[str, Callable[..., ToolServer]],
                 found: Dict[str, Callable[..., ToolServer]], source: str) -> None:
    """Add *found* to *plugins*. A type already there keeps its first source, with a warning: ``type:`` in
    plugins.yaml names a plugin by it, and which one that is must not depend on the order of discovery."""
    for name, factory in found.items():
        if plugins.setdefault(name, factory) is not factory:
            logger.warning(
                "Plugin type '%s' is provided twice; keeping the first, ignoring the one from %s",
                name, source)


def discover_all_plugins(dirs: Iterable[Path | str] | None = None, group: str = ENTRYPOINT_GROUP,
                         failures: dict[str, str] | None = None) -> Dict[str, Callable[..., ToolServer]]:
    """The plugins of ``dirs`` (default: ``default_plugin_dirs()``) and of the entry point ``group``: type -> factory.

    failures: filled with the plugins of this discovery whose module did not load (name -> why, one
    line) -- not the ones another root or an entry point provided after all. The runtime keeps them
    for the System panel and for the "unknown type" of a server whose plugin they are.
    """
    plugins: Dict[str, Callable[..., ToolServer]] = {}
    collected: dict[str, str] = {}
    module_names = _ModuleNames(collected)
    for root in [Path(d) for d in dirs] if dirs else default_plugin_dirs():
        try:
            _add_plugins(plugins, module_names.discover(root.absolute()), str(root))
        except Exception as e:
            logger.warning("Error discovering plugins in %s: %s", root, e, exc_info=True)
    try:
        _add_plugins(plugins, discover_entrypoint_plugins(group=group, failures=collected),
                     f"entry point group '{group}'")
    except Exception as e:
        logger.warning("Error discovering entrypoint plugins from group '%s': %s", group, e, exc_info=True)
    if failures is not None:
        failures.update({name: why for name, why in collected.items() if name not in plugins})
    return plugins


# Hook registration lives in agent_system.hooks.plugin_registration; the names
# stay importable from here for the plugins and tests that use them.
from ..hooks.plugin_registration import (  # noqa: E402,F401
    register_bootstrapped_plugin_hooks,
    register_plugin_hooks,
    warn_unknown_hook_overrides,
)
