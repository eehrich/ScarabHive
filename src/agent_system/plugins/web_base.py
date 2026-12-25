"""The base class of a plugin with web pages and no tools."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from agent_system.core.schema_base_mixin import SchemaBaseMixin

if TYPE_CHECKING:
    from agent_system.config.models import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


class SchemaBasedPluginWebInterface(SchemaBaseMixin):
    """A web-only plugin, or one with hooks and web pages: ``get_schema_data()`` answers its ``schema.yaml``, whose
    ``web_ui:`` names the panel and its routes.

    The subclass adds ``get_web_router()`` and, where it needs them, the other methods of
    ``plugins.web_adapter.PluginWebInterface``.
    """

    def __init__(self, name: str, system_config: AgentSystemConfig, server_config: ToolServerConfig):
        self.name = name
        self.system_config = system_config
        self.server_config = server_config
        
        self._init_schema_base()
