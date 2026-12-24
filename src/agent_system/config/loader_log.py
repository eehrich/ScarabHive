"""The config loader's logger, and what it reported before logging was configured: every entry point loads the config
first, so its reports would reach stderr and never the log file. They are kept and logged again once it is there."""
from __future__ import annotations

import logging
from collections import deque

#: One logger for all modules of the loader, by the name of settings.py: a filter on load_settings.__module__ (the
#: agent editor's quiet_loader) has to catch all of it.
logger = logging.getLogger("agent_system.config.settings")

_early: deque[logging.LogRecord] = deque(maxlen=200)


def _keep_early(record: logging.LogRecord) -> bool:
    if not logging.getLogger().handlers:
        _early.append(record)
    return True


logger.addFilter(_keep_early)


def flush_deferred_config_errors() -> int:
    """Log what the loader reported before logging was configured; setup_logging calls it. Returns how many."""
    records = list(_early)
    _early.clear()
    for record in records:
        logger.handle(record)
    return len(records)
