"""The agent a run starts on, by name: the registered one, or a fresh build from its merged server config.

One rule for the API, both command lines, the chat's /agent and the plugins that build helper agents. Each caller keeps
only its own answer to NotAnAgent (exit, HTTP error, a generic fallback).
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from ...config.settings import get_tool_server_config
from .server import Agent

logger = logging.getLogger(__name__)


class NotAnAgent(ValueError):
    """The name cannot run as an agent here; the message lists the names that can."""

    def __init__(self, reason: str, available: list[str]) -> None:
        self.available = available
        if available:
            listing = "\n\nAvailable agents:\n  " + "\n  ".join(available)
        else:
            listing = "\n\nNo agents are configured. Check your config files."
        super().__init__(reason + listing)


def agent_entry_names(config: Any) -> list[str]:
    """Names this configuration can build an entry agent for, sorted: what entry_agent accepts and the chat's /agent
    offers. An entry counts by its raw ``agent_config``: merged, every tool server has the one of default_config."""
    servers = getattr(getattr(config, "plugins", None), "servers", None) or {}
    return sorted(name for name, entry in servers.items()
                  if getattr(entry, "agent_config", None))


def entry_agent(name: Optional[str], config: Any, registry: Any, session_service: Any = None) -> Agent:
    """The agent for *name*: the registered one, or a fresh build, registered.

    A registered agent is rewired to this registry and, when one is given, this session service: one picked up later
    (the chat's /agent) would otherwise save into the service that built it. A fresh build uses the merged server
    config, as bootstrap does.

    Raises NotAnAgent when there is no name (default_agent_name found none), when it is registered as something else --
    building one would push that server out of the registry -- or has no agent_config of its own.
    """
    names = agent_entry_names(config)
    if not name:
        raise NotAnAgent("No agent named: set default_agent in the config, or ask for one.", names)
    if name in registry.list():
        existing = registry.get(name)
        if not isinstance(existing, Agent):
            raise NotAnAgent(f"'{name}' is registered as {type(existing).__name__}, not an Agent.", names)
        existing.registry = registry
        if session_service is not None:
            existing._session_service = session_service
        return existing
    if name not in names:
        servers = getattr(getattr(config, "plugins", None), "servers", None) or {}
        reason = (f"'{name}' is a tool server, not an agent." if name in servers
                  else f"Agent '{name}' not found in configuration.")
        raise NotAnAgent(reason, names)
    agent = Agent(name, config, get_tool_server_config(name, config), registry,
                  session_service=session_service)
    registry.register(name, agent)
    logger.info("Built agent '%s' (%s)", name, agent.agent_config.llm_profile if agent.agent_config else "-")
    return agent
