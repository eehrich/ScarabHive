"""Reads a plugin's ``schema.yaml``: a Jinja template of a YAML document."""
from __future__ import annotations

import functools
import logging
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from agent_system.utils import yaml_io

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=None)
def _environment(dir_path: str) -> Environment:
    """One Jinja environment per plugin directory: it keeps the compiled template, which hundreds of instances of one
    plugin render, and compiles a changed file again (``auto_reload``, on by default)."""
    return Environment(loader=FileSystemLoader(dir_path), autoescape=select_autoescape())


def load_schema_from_dir(
    dir_path: str | Path,
    template_vars: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """The schema in ``dir_path/schema.yaml``, rendered with ``template_vars`` (e.g. ``{"name": "web_scraper"}``).

    None when there is no such file, or no mapping in it; ``RuntimeError`` when it does not render or parse.
    """
    schema_file = Path(dir_path) / "schema.yaml"
    if not schema_file.exists():
        return None
    try:
        template = _environment(str(schema_file.parent.resolve())).get_template(schema_file.name)
        text = template.render(**(template_vars or {}))
    except Exception as e:
        logger.error("Jinja2 template rendering failed for %s: %s", schema_file, e)
        raise RuntimeError(f"Failed to render schema template {schema_file}: {e}") from e
    try:
        data = yaml_io.safe_load(text)
    except Exception as e:  # a YAMLError, or a ValueError for a date that does not exist
        logger.error("YAML syntax error in %s: %s", schema_file, e)
        raise RuntimeError(f"Invalid YAML syntax in {schema_file}: {e}") from e
    if not isinstance(data, dict):
        logger.error("Schema file %s did not parse to a dictionary, got %s", schema_file, type(data))
        return None
    return data
