"""Read a plugin's manifest, ``plugin.toml``: its metadata (the ``[plugin]`` table) with the Python requirements in it
(``dependencies``, and ``optional_dependencies`` for those an install may lack).

Stdlib only: the build aggregator (``scripts/aggregate_plugin_deps.py``) and the config validation (through the LLM
provider registry) read manifests without the tool runtime.
"""
from __future__ import annotations

import logging
import tomllib
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MANIFEST_TOML = "plugin.toml"


def load_plugin_metadata(plugin_dir: Path) -> dict[str, Any]:
    """The ``[plugin]`` table of a plugin's manifest (name, entrypoint, type, category, tags, ...); the whole document
    when there is no such table.

    ``{}`` when there is no manifest, and with a warning when it cannot be read: a broken manifest that reads as "no
    metadata" makes a plugin go missing without a word.
    """
    path = plugin_dir / MANIFEST_TOML
    if not path.exists():
        return {}
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except (OSError, ValueError) as e:
        logger.warning("Failed to parse %s: %s", path, e)
        return {}
    metadata = data.get("plugin", data)
    if not isinstance(metadata, dict):
        logger.warning("%s: [plugin] is a %s, not a table — plugin ignored", path, type(metadata).__name__)
        return {}
    return metadata


#: The LLM provider registry's name for it.
read_manifest_table = load_plugin_metadata

DEFAULT_ENTRYPOINT = ("plugin", "PLUGIN_FACTORY")


def parse_entrypoint(metadata: dict[str, Any]) -> tuple[str, str]:
    """``(module, factory)`` from the manifest's ``entrypoint = "module:FACTORY"``; ``DEFAULT_ENTRYPOINT`` unless the
    value is a string with a colon."""
    entrypoint = metadata.get("entrypoint") if isinstance(metadata, dict) else None
    if isinstance(entrypoint, str) and ":" in entrypoint:
        module, factory = entrypoint.split(":", 1)
        return module, factory
    return DEFAULT_ENTRYPOINT


def single_file_plugins(directory: Path) -> list[Path]:
    """The ``.py`` files of a plugin directory that are plugins of their own; its ``conftest.py`` belongs to the tests
    and imports pytest."""
    return sorted(p for p in directory.glob("*.py") if p.name not in ("__init__.py", "conftest.py"))


def plugin_pip_dependencies(plugin_dir: Path) -> list[str]:
    """A plugin's pip requirements; without the framework constraint ``requires``, which is no pip dependency."""
    return _strings(load_plugin_metadata(plugin_dir), "dependencies")


def plugin_optional_pip_dependencies(plugin_dir: Path) -> list[str]:
    """A plugin's ``optional_dependencies``: pip specs whose install may fail
    without breaking the install -- each one switches a feature on.

    They go to ``requirements/optional.txt``, which ``pip install -e .`` does
    not read; the install scripts and the Dockerfile install it on their own.
    """
    return _strings(load_plugin_metadata(plugin_dir), "optional_dependencies")


def plugin_requirements(metadata: dict[str, Any]) -> list[str]:
    """The other plugins a plugin imports from: ``plugins = [...]`` in its manifest, by folder name. They have to be
    installed beside it, enabled or not -- ``llm_common`` is a library and never runs. The runtime checks it when it
    starts."""
    return _strings(metadata, "plugins")


def _strings(metadata: Any, key: str) -> list[str]:
    values = metadata.get(key) if isinstance(metadata, dict) else None
    return [text for v in values if (text := str(v).strip())] if isinstance(values, list) else []
