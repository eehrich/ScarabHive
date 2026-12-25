"""Starts the configured tool servers in one call, for callers that keep no Runtime (runtime.py)."""
from __future__ import annotations

import logging

from ..config.models import AgentSystemConfig
from ..tools.base import ToolServerRegistry
from ..runtime import Runtime, configure_process_singletons

logger = logging.getLogger(__name__)


def bootstrap_servers(config: AgentSystemConfig, registry: ToolServerRegistry) -> None:
    """Build every enabled tool server and register it in *registry*."""
    configure_process_singletons(config)
    Runtime(config, registry=registry).start()
