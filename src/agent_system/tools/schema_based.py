"""The base class of a plugin whose tools are defined in its ``schema.yaml``."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from .base import ToolServer
from .schema_mixin import SchemaBasedToolMixin

if TYPE_CHECKING:
    from agent_system.config.models import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


class SchemaBasedToolServer(SchemaBasedToolMixin, ToolServer):
    """A tool server with its tools in the ``tools:`` of ``schema.yaml``, beside its module.

    Each tool runs the method named like it, without the ``{name}_`` prefix; a tool called exactly like the server
    runs ``execute``. Only declared tools are callable::

        class MyServer(SchemaBasedToolServer):
            async def search(self, params: dict) -> Any:      # the tool my_server_search
                return {"result": params["query"]}
    """

    def __init__(self, name: str, system_config: AgentSystemConfig, server_config: ToolServerConfig):
        super().__init__(name, system_config, server_config)
        self._init_schema_mixin()
