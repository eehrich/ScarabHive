"""The configuration an API process loads and reloads (app.state.config_service)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from agent_system.config.models import AgentSystemConfig
from agent_system.config.settings import load_settings

logger = logging.getLogger(__name__)


class ConfigService:
    """Loads the configuration once and keeps it."""

    def __init__(self):
        self._config: Optional[AgentSystemConfig] = None
        self._config_path: Optional[Path] = None

    def load_config(self, config_path: Optional[str] = None, force_reload: bool = False) -> AgentSystemConfig:
        """The configuration at *config_path* (load_settings says where without one): the one loaded last where that
        path was the same, unless *force_reload* -- then every file has to load, and the one before stays where one
        does not; one that was broken before may be broken still. Raises what load_settings raises."""
        path_obj = Path(config_path) if config_path else None
        if not force_reload and self._config is not None and path_obj == self._config_path:
            return self._config

        logger.info(f"Loading config from {config_path or 'default location'}")
        try:
            config = load_settings(config_path, reload=force_reload,
                                   skipped_before=self._config.skipped_files if self._config else ())
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            raise
        self._config = config
        self._config_path = path_obj
        return config

    def get_config(self) -> Optional[AgentSystemConfig]:
        """The configuration loaded last; None before the first load."""
        return self._config
