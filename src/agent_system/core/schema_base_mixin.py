"""Loading a plugin's schema.yaml, with nothing about tools: SchemaBasedToolMixin (tools/schema_mixin.py) builds
on it.
"""
from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Any

from agent_system.paths import relocate_data_paths

logger = logging.getLogger(__name__)


class SchemaBaseMixin:
    """Loads the schema.yaml beside the module that defines the class, once per instance.

    A subclass has a ``name`` and calls _init_schema_base() in its __init__.
    """

    name: str
    
    def _init_schema_base(self) -> None:
        """To be called in ``__init__``."""
        self._schema_cache: dict[str, Any] | None = None
    
    def _get_plugin_directory(self) -> Path:
        """The directory of the module this object's class is defined in."""
        return Path(inspect.getfile(type(self))).parent
    
    def get_template_vars(self) -> dict[str, Any]:
        """The variables schema.yaml is rendered with (Jinja); a subclass may add its own."""
        return {"name": self.name}
    
    def _load_schema(self) -> dict[str, Any]:
        """The parsed schema.yaml; ``RuntimeError`` when it is missing or invalid."""
        if self._schema_cache is not None:
            return self._schema_cache
        
        try:
            from agent_system.plugins.schema_loader import load_schema_from_dir
            
            plugin_dir = self._get_plugin_directory()
            template_vars = self.get_template_vars()
            
            schema_data = load_schema_from_dir(
                plugin_dir,
                template_vars=template_vars
            )
            
            if not schema_data:
                raise RuntimeError(
                    f"Missing or invalid schema.yaml for {self.name} in {plugin_dir}"
                )
            
            self._schema_cache = schema_data
            logger.debug(
                f"Loaded schema for {self.name} from {plugin_dir} "
                f"with template_vars={template_vars}"
            )
            return schema_data
            
        except Exception as e:
            raise RuntimeError(
                f"Failed to load schema for {self.name}: {e}"
            ) from e
    
    def get_schema_data(self) -> dict[str, Any]:
        """The whole schema, not only its tools."""
        return self._load_schema()
    
    def clear_schema_cache(self) -> None:
        """The next access reads the file again."""
        self._schema_cache = None
        logger.debug(f"Cleared schema cache for {self.name}")


def config_defaults_from_schema(schema_config: dict[str, Any] | None) -> dict[str, Any]:
    """The values behind a schema's ``config:`` block.

    A schema writes each key as ``{type, default, description}``, a plugin wants ``{key: default}``. A plain value
    is taken as it is.

    Here, because the hook base (``hooks.schema_based``) and the base of a plugin that is tool server and hook
    (``tools.hook_tool_server``) both need it and neither may import the other.

    A default under ``data/`` moves with the data directory, as the same value
    in plugins.yaml would (paths.py).
    """
    values: dict[str, Any] = {}
    for key, value in (schema_config or {}).items():
        if isinstance(value, dict) and "default" in value:
            values[key] = value["default"]
        else:
            values[key] = value
    return relocate_data_paths(values)
