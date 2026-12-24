"""A process started for a tool is held to processes.memory_limit_gb, and what it starts as well (Windows, Linux).

An objdump that ran away once committed 154 GB and stalled the whole machine. Each test lets a child allocate
twice a small limit: held, it fails with MemoryError; unheld, the same allocation goes through -- so a test that
went green without the limit would be measuring nothing.
"""
from __future__ import annotations

import subprocess
import sys

import pytest

from agent_system import own_console, process_limits

pytestmark = pytest.mark.skipif(not (sys.platform == "win32" or sys.platform.startswith("linux")),
                                reason="macOS enforces no such limit")

LIMIT = 256 * 2**20
# Waits a moment, so that the job is in place before the allocation; prints how it went.
ALLOCATE = (f"import time; time.sleep(0.5)\n"
            f"try:\n    b = bytearray({2 * LIMIT}); print('ALLOCATED')\n"
            f"except MemoryError:\n    print('REFUSED')")
# The same, one process further down: started by the held process after it was held.
GRANDCHILD = (f"import subprocess, sys, time; time.sleep(0.5); "
              f"print(subprocess.run([sys.executable, '-c', {ALLOCATE!r}], capture_output=True, text=True).stdout)")


@pytest.fixture
def small_limit(monkeypatch):
    monkeypatch.setattr(process_limits, "memory_limit_bytes", lambda: LIMIT)


def _outcome(process: subprocess.Popen) -> str:
    out = process.communicate(timeout=60)[0]
    return "REFUSED" if "REFUSED" in out else "ALLOCATED" if "ALLOCATED" in out else out


@pytest.mark.parametrize("script", [ALLOCATE, GRANDCHILD], ids=["child", "grandchild"])
def test_a_confined_process_and_what_it_starts_cannot_pass_the_limit(small_limit, script):
    free = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    assert _outcome(free) == "ALLOCATED"
    held = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    assert process_limits.confine(held.pid)
    assert _outcome(held) == "REFUSED"


@pytest.mark.parametrize("general", [0, 8 * LIMIT], ids=["no-general-limit", "higher-general-limit"])
def test_a_caller_may_set_a_lower_limit_but_never_a_higher_one(monkeypatch, general):
    monkeypatch.setattr(process_limits, "memory_limit_bytes", lambda: general)
    held = subprocess.Popen([sys.executable, "-c", ALLOCATE], stdout=subprocess.PIPE, text=True)
    assert process_limits.confine(held.pid, LIMIT / 2**30)
    assert _outcome(held) == "REFUSED"
    monkeypatch.setattr(process_limits, "memory_limit_bytes", lambda: LIMIT)
    held = subprocess.Popen([sys.executable, "-c", ALLOCATE], stdout=subprocess.PIPE, text=True)
    assert process_limits.confine(held.pid, 8 * LIMIT / 2**30)
    assert _outcome(held) == "REFUSED"


def test_a_coding_cli_is_held_and_an_agent_run_is_not(small_limit):
    """popen_outliving starts both: a coding CLI and its commands are held, a woken agent run is not."""
    cli = own_console.popen_outliving([sys.executable, "-c", ALLOCATE], stdout=subprocess.PIPE, text=True)
    run = own_console.popen_outliving([sys.executable, "-c", ALLOCATE], stdout=subprocess.PIPE, text=True,
                                      memory_limited=False)
    assert (_outcome(cli), _outcome(run)) == ("REFUSED", "ALLOCATED")


def test_what_a_process_started_before_is_held_on_linux(small_limit, monkeypatch, tmp_path):
    """bwrap has started the command by the time it is held: the limit of bwrap alone never reached it. Each before
    its children are asked for: one started in between inherits."""
    for pid, thread, started in ((10, 10, "20 "), (10, 11, "21"), (20, 20, "30"), (21, 21, ""), (30, 30, "")):
        folder = tmp_path / str(pid) / "task" / str(thread)
        folder.mkdir(parents=True)
        (folder / "children").write_text(started)
    order = []
    monkeypatch.setattr(process_limits, "_PROC", tmp_path)
    monkeypatch.setattr(process_limits, "_set_rlimit", lambda pid, limit: order.append((pid, limit)) or pid != 21)
    asked = process_limits.children
    monkeypatch.setattr(process_limits, "children", lambda pid: order.append(pid) or asked(pid))
    assert process_limits._confine_by_rlimit(10)
    assert {step for step in order if isinstance(step, tuple)} == {(pid, LIMIT) for pid in (10, 20, 21, 30)}
    assert all(order.index((pid, LIMIT)) < order.index(pid) for pid in (10, 20, 30))
    monkeypatch.setattr(process_limits, "_set_rlimit", lambda pid, limit: False)
    assert not process_limits._confine_by_rlimit(10), "a process that is gone is not held"


@pytest.fixture(autouse=True)
def nothing_loaded(monkeypatch):
    """No other test's load_settings decides here, and none of these outlasts its test."""
    monkeypatch.setattr(process_limits, "_loaded_gb", None)


@pytest.fixture
def config(tmp_path, monkeypatch):
    """A master config to write; the limit is read anew in each test and after it."""
    monkeypatch.setenv("AGENT_CONFIG_PATH", str(tmp_path / "config.yaml"))
    process_limits.memory_limit_bytes.cache_clear()
    yield tmp_path / "config.yaml"
    process_limits.memory_limit_bytes.cache_clear()


def test_a_limit_set_in_an_include_holds_once_the_configuration_is_loaded(config):
    """Reading the master file alone, it was shown in the loaded configuration and not in force."""
    from agent_system.config import load_settings

    (config.parent / "more.yaml").write_text("processes:\n  memory_limit_gb: 3\n", encoding="utf-8")
    config.write_text("includes: [more.yaml]\n", encoding="utf-8")
    assert load_settings(str(config)).processes.memory_limit_gb == 3, "fixture: the include is not read"
    assert process_limits.memory_limit_bytes() == 3 * 2**30


def test_infinity_is_refused_with_what_to_write_and_never_breaks_a_start(config):
    from agent_system.config import load_settings

    config.write_text("processes:\n  memory_limit_gb: .inf\n", encoding="utf-8")
    with pytest.raises(ValueError, match="memory_limit_gb must be .* write 0 for no limit"):
        load_settings(str(config))
    assert process_limits.memory_limit_bytes() == 0, "read from the file: a process that loaded nothing"


def test_the_limit_comes_from_the_config_and_zero_means_none(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    monkeypatch.setenv("AGENT_CONFIG_PATH", str(config))
    monkeypatch.setenv("HIVE_TEST_LIMIT", "3")
    try:
        for written, expected in (("processes:\n  memory_limit_gb: 2\n", 2 * 2**30),
                                  ("processes:\n  memory_limit_gb: ${HIVE_TEST_LIMIT}\n", 3 * 2**30),
                                  ("name: x\n", int(process_limits.DEFAULT_LIMIT_GB * 2**30)),
                                  ("processes:\n  memory_limit_gb: 0\n", 0)):
            config.write_text(written, encoding="utf-8")
            process_limits.memory_limit_bytes.cache_clear()
            assert process_limits.memory_limit_bytes() == expected, written
        assert not process_limits.confine(0)   # no limit: nothing is set up, not even for a bad pid
    finally:
        process_limits.memory_limit_bytes.cache_clear()
