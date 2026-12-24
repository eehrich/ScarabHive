"""Process start shared by the API and the command line: the role's log file."""
from types import SimpleNamespace

import pytest

from agent_system.utils import logging as logging_utils


def _logging_config(**overrides):
    values = dict(enabled=True, level="DEBUG", file="logs/agent.log", file_api=None, file_cli=None,
                  rotation_enabled=False, max_bytes=123, backup_count=4)
    return SimpleNamespace(**{**values, **overrides})


@pytest.fixture
def opened(monkeypatch):
    calls = []
    monkeypatch.setattr(logging_utils, "setup_logging",
                        lambda *args, **kwargs: calls.append((args, kwargs)) or args[2])
    return calls


@pytest.mark.parametrize("config, role, expected", [
    (_logging_config(), "cli", "logs/agent-cli.log"),
    (_logging_config(), "api", "logs/agent-api.log"),
    (_logging_config(file="var/log/hive.txt"), "api", "var/log/hive-api.txt"),
    (_logging_config(file=None), "cli", "logs/agent-cli.log"),
    (_logging_config(file_cli="own/cli.log"), "cli", "own/cli.log"),
    (_logging_config(file_api="own/api.log"), "cli", "logs/agent-cli.log"),
])
def test_each_role_gets_its_own_file(opened, config, role, expected):
    from pathlib import Path

    assert Path(logging_utils.setup_role_logging(config, role)) == Path(expected)
    (enabled, level, _path), kwargs = opened[0]
    assert (enabled, level) == (True, "DEBUG")
    assert kwargs == dict(rotation_enabled=False, max_bytes=123, backup_count=4), "a rotation setting was dropped"
