"""Tests run on the relative data directory, whatever the configuration says.

Twenty-one test files isolate their writes by chdir into a temporary
directory, which only holds while data paths are relative. A developer's
AGENT_DATA_DIR or a ``paths.data_dir`` in config/config.yaml would move them
into the real, configured directory. The root conftest pins it -- at import,
for loads outside any test (not measurable in-process: by the time a test
runs, the pin has long been set), and per test with ``relative_data_dir``,
which this file measures from a test that does NOT unsettle it.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from agent_system import paths
from agent_system.config.settings import load_settings


@pytest.fixture(scope="module")
def leaked_configuration(tmp_path_factory):
    """What an earlier load could leave behind: a configured, unsettled data
    directory. Module-scoped, so it is in place before the per-test pin runs."""
    saved = paths._config_data_dir, paths._settled
    paths._config_data_dir = str(tmp_path_factory.mktemp("configured"))
    paths._settled = False
    yield
    paths._config_data_dir, paths._settled = saved


def test_a_leaked_configuration_does_not_reach_a_test(leaked_configuration):
    assert paths.configured_data_dir() is None
    assert paths.data_path("json_store") == Path("data", "json_store")


def test_a_load_inside_a_test_does_not_configure_it(leaked_configuration, tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "config.yaml").write_text(
        yaml.safe_dump({"paths": {"data_dir": str(tmp_path / "configured")}}), encoding="utf-8")

    load_settings(str(config_dir / "config.yaml"))

    assert paths.configured_data_dir() is None


def test_configured_data_dir_refuses_real_data_directory(monkeypatch):
    """During tests, AGENT_TEST_FORBID_DATA_DIRS refuses pointing AGENT_DATA_DIR at the real data/ folder."""
    real_data = paths.PROJECT_ROOT / "data"
    for target in (real_data, real_data / "nested"):
        monkeypatch.setenv(paths.DATA_DIR_ENV, str(target))
        with pytest.raises(RuntimeError, match="Refusing to use real data directory"):
            paths.configured_data_dir()


def test_subprocess_guard_refuses_full_program_without_isolated_data_and_config(tmp_path):
    """conftest.py refuses spawning agent_system.app or agent_cli against the real data/ or config/ folders."""
    import subprocess
    import sys

    real_data = str(paths.PROJECT_ROOT / "data")
    real_cfg = str(paths.PROJECT_ROOT / "config" / "config.yaml")
    iso_data = str(tmp_path / "data")

    with pytest.raises(RuntimeError, match="AGENT_DATA_DIR"):
        subprocess.Popen([sys.executable, "-m", "agent_system.app"], env={})

    with pytest.raises(RuntimeError, match="real data directory"):
        subprocess.Popen([sys.executable, "-m", "agent_system.app"], env={"AGENT_DATA_DIR": real_data})

    with pytest.raises(RuntimeError, match="AGENT_CONFIG_PATH"):
        subprocess.Popen([sys.executable, "-m", "agent_system.app"], env={"AGENT_DATA_DIR": iso_data})

    with pytest.raises(RuntimeError, match="real config directory"):
        subprocess.Popen(
            [sys.executable, "-m", "agent_system.app"],
            env={"AGENT_DATA_DIR": iso_data, "AGENT_CONFIG_PATH": real_cfg},
        )

    with pytest.raises(RuntimeError, match="AGENT_DATA_DIR"):
        subprocess.Popen([sys.executable, "-m", "agent_system.agent_cli"], env={})
