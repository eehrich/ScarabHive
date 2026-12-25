"""The factory of a plugin whose server is an agent: ``PLUGIN_FACTORY = make_agent_plugin_factory(MyAgent)``."""
from __future__ import annotations
from typing import Callable, Type
import logging

from agent_system.tools.base import ToolServerRegistry
from agent_system.servers.agent.server import Agent
from agent_system.config.models import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


def make_agent_plugin_factory(agent_cls: Type[Agent]) -> Callable[..., Agent]:
    """A PLUGIN_FACTORY for an Agent subclass: ``(name, system_config, server_config, registry=None) -> Agent``.

    It carries ``_accepts_registry = True``: the runtime passes its shared registry only to a factory that does.
    """
    def _factory(name: str, system_config: AgentSystemConfig, server_config: ToolServerConfig,
                 registry: ToolServerRegistry | None = None) -> Agent:
        """``registry``: the shared one; without it the agent gets an empty one of its own. Given to the constructor,
        which hands it on: replaced afterwards, the agent's parts would keep the first."""
        inst = agent_cls(name, system_config, server_config, registry if registry is not None else ToolServerRegistry())

        logger.debug(
            "Instantiated agent plugin %s (type=%s) via generic factory",
            name, server_config.type
        )
        return inst

    _factory._accepts_registry = True
    return _factory


__all__ = ["make_agent_plugin_factory"]
