import logging

import pytest


@pytest.fixture(autouse=True)
def no_config_left_behind(monkeypatch):
    """``agent-cli --config`` in this process names it for all that follows (paths.use_config), the next tests too."""
    monkeypatch.setenv("AGENT_CONFIG_PATH", "")  # so that it is taken back, whatever a test makes of it
    monkeypatch.delenv("AGENT_CONFIG_PATH")


@pytest.fixture(autouse=True)
def no_log_handlers_left_behind():
    """``cli.main()`` in this process puts handlers on the test's captured stream, which closes with the test: every
    warning of a later test would then print "--- Logging error ---" into what that one reads."""
    loggers = [logging.getLogger(), logging.getLogger("uvicorn.access")]
    before = [list(logger.handlers) for logger in loggers]
    yield
    for logger, kept in zip(loggers, before, strict=True):
        for handler in [h for h in logger.handlers if h not in kept]:
            logger.removeHandler(handler)
