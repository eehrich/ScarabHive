import pytest


@pytest.fixture(autouse=True)
def no_config_left_behind(monkeypatch):
    """``agent-cli --config`` in this process names it for all that follows (paths.use_config), the next tests too."""
    monkeypatch.setenv("AGENT_CONFIG_PATH", "")  # so that it is taken back, whatever a test makes of it
    monkeypatch.delenv("AGENT_CONFIG_PATH")
