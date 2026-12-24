"""The one start of every entry point (API, agent-cli, agent-run): the Runtime with every configured server built,
and the SessionManager and SessionService its agents use."""
from __future__ import annotations

import logging
from typing import Optional

from ..config.models import AgentSystemConfig
from ..core.session_presence import sessions_dir
from ..tools.base import ToolServerRegistry
from .session_manager import SessionManager
from .session_service import SessionService

logger = logging.getLogger(__name__)


class InitializationService:
    """Starts one process on *config*."""

    def __init__(self, config: AgentSystemConfig):
        self.config = config
        self._session_manager: Optional[SessionManager] = None
        self._session_service: Optional[SessionService] = None
        self._runtime = None  # agent_system.runtime.Runtime, created on bootstrap
        # The attachment gate goes by the models of this config, the one --config named.
        from ..llm.capabilities import init_capabilities_registry
        init_capabilities_registry(config=config)

    @property
    def session_manager(self) -> SessionManager:
        if self._session_manager is None:
            # One rule for every process: a woken run has to find the session of the process that woke it.
            storage_path = sessions_dir()
            self._session_manager = SessionManager(storage_path=str(storage_path))
            logger.debug("SessionManager initialized at %s", storage_path)
        return self._session_manager

    @property
    def session_service(self) -> SessionService:
        if self._session_service is None:
            self._session_service = SessionService(self.session_manager)
            logger.debug("SessionService initialized")
        return self._session_service

    def bootstrap_and_inject(
        self,
        registry: Optional[ToolServerRegistry] = None,
        inject_sessions: bool = True
    ) -> ToolServerRegistry:
        """Build every configured server into *registry* (a new one when None) and return it.

        ``inject_sessions=False`` leaves the agents without a session service.
        """
        from ..runtime import Runtime, configure_process_singletons

        if registry is None:
            registry = ToolServerRegistry()
            logger.debug("Created new ToolServerRegistry")

        logger.info("Bootstrapping tool servers from config")
        configure_process_singletons(self.config)
        self._runtime = Runtime(
            self.config, registry=registry,
            session_service=self.session_service if inject_sessions else None,
        )
        self._runtime.start()
        logger.info("Servers registered: %s", ", ".join(registry.list()))

        return registry

    def initialize_for_cli(self) -> tuple[ToolServerRegistry, SessionService]:
        """The start of agent-cli and agent-run: ``(registry, session_service)``."""
        logger.info("[InitializationService] Initializing for CLI context")
        registry = self.bootstrap_and_inject(inject_sessions=True)
        # This process's agents are built in it: a plugin finds its siblings here (app_registry stays the API's).
        from .. import app_state
        app_state.registry = registry

        logger.info("[InitializationService] CLI initialization complete")
        return registry, self.session_service

    @property
    def runtime(self):
        """The Runtime this service bootstrapped with, None before: it says what a server is (``describe``) and builds
        one on demand (``materialize``) without a second discovery."""
        return self._runtime
