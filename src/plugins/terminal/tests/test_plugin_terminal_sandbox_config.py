"""A ``sandbox:`` block that is not exactly valid must not become "no confinement".

The block once went through ``isinstance(..., dict)`` and anything else became
an empty block -- danger-full-access. ``sandbox: workspace-write`` (a bare value)
and ``sandbox: {mod: workspace-write}`` (a misspelled key) both ran every
command unconfined while the config said otherwise. Now the server refuses to
build; the runtime logs that and skips this server alone.
"""
from __future__ import annotations

import logging

import pytest

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from agent_system.utils import sandbox_bwrap, sandbox_core
from agent_system.utils import process_sandbox as ps
from plugins.terminal import server as server_module
from plugins.terminal.server import TerminalServer


def build(tmp_path, **sandbox):
    config = ToolServerConfig(
        type="terminal", enabled=True,
        security={"whitelist": None, "blacklist": [], "allow_command_chains": True},
        limits={}, platform={"bash_path": "auto", "initial_cwd": str(tmp_path)},
        **sandbox)
    return TerminalServer("terminal", AgentSystemConfig(), config)


@pytest.mark.parametrize("block", [
    "workspace-write",                      # a bare value
    ["workspace-write"],                    # a list
    {"mod": "workspace-write"},             # a misspelled key
    {"mode": "workspace-write", "workspace": "."},  # a known key beside an unknown one
], ids=["bare_value", "list", "misspelled_key", "extra_key"])
def test_a_block_that_is_not_exactly_valid_refuses_to_build(tmp_path, block):
    with pytest.raises(ValueError, match="sandbox"):
        build(tmp_path, sandbox=block)


@pytest.mark.parametrize("entry, named", [
    ({"config": {"sandbox": {"mode": "read-only"}}}, "config.sandbox"),
    ({"platform": {"Sandbox": {"mode": "read-only"}}}, "platform.Sandbox"),
    ({"sandox": {"mode": "read-only"}}, "sandox"), ({"sand_box": {}}, "sand_box")])
def test_a_block_nobody_reads_refuses_to_build(entry, named):
    """The runtime ignores unknown keys, and the terminal ran by the default instead."""
    with pytest.raises(ValueError, match=named):
        TerminalServer("terminal", AgentSystemConfig(), ToolServerConfig(type="terminal", enabled=True, **entry))


@pytest.mark.parametrize("name", ["pass_secrets_env", "allow_command_chains"])
def test_a_switch_given_as_text_is_not_on(name):
    """bool("false") is true: the secrets of the server reached every command."""
    with pytest.raises(ValueError, match=name):
        TerminalServer("terminal", AgentSystemConfig(), ToolServerConfig(
            type="terminal", enabled=True, security={name: "false"}))


def test_an_empty_start_directory_is_none():
    with pytest.raises(ValueError, match="initial_cwd"):
        TerminalServer("terminal", AgentSystemConfig(), ToolServerConfig(
            type="terminal", enabled=True, platform={"initial_cwd": ""}))


@pytest.mark.parametrize("cwd", [r"\\host\share", "//host/share/x", r"\\?\UNC\host\share"])
def test_a_confined_terminal_opens_no_share_of_another_computer(tmp_path, cwd):
    """The folder is opened as the server's user, before the sandbox starts."""
    confined = build(tmp_path, sandbox={"mode": "read-only"}).executor
    assert confined.refusal("dir", cwd)["error_type"] == "SecurityError"
    assert confined.refusal("dir", "sub") is None and confined.refusal("dir", str(tmp_path)) is None
    assert build(tmp_path, sandbox={"mode": "danger-full-access"}).executor.refusal("dir", cwd) is None


@pytest.fixture
def setting(monkeypatch):
    """processes.sandbox as the server reads it, and a Linux host with (or without) a working bubblewrap."""
    def install(value, backend=True):
        monkeypatch.setattr(server_module, "configured_default", lambda path=None: value)
        monkeypatch.setattr(ps, "_host", lambda: "linux")
        monkeypatch.setattr("agent_system.utils.sandbox_bwrap._is_out_of_the_question", lambda: False)
        monkeypatch.setattr(ps, "_select_backend", lambda: sandbox_bwrap._Bubblewrap("/usr/bin/bwrap") if backend else None)
        monkeypatch.setattr(sandbox_core, "_backend_problem", "" if backend else "bwrap is not installed")
        monkeypatch.setattr(ps, "_warned", set())
    return install


@pytest.mark.parametrize("sandbox", [{}, {"sandbox": None}, {"sandbox": {}}],
                         ids=["absent", "empty_value", "empty_block"])
def test_no_mode_is_confined_where_the_host_can(tmp_path, setting, sandbox):
    setting("auto")
    server = build(tmp_path, **sandbox)
    assert (server.sandbox.mode, server.sandbox.workspace_root) == ("workspace-write", tmp_path.resolve())


def test_no_mode_without_a_backend_runs_unconfined_and_warns_once(tmp_path, setting, caplog):
    setting("auto", backend=False)
    with caplog.at_level(logging.WARNING, logger=ps.__name__):
        first, second = build(tmp_path), build(tmp_path)
    assert first.sandbox.mode == second.sandbox.mode == "danger-full-access"
    warnings = [record.getMessage() for record in caplog.records if "bwrap is not installed" in record.getMessage()]
    assert len(warnings) == 1, warnings


def test_off_runs_unconfined_without_a_warning(tmp_path, setting, caplog):
    setting("off")
    with caplog.at_level(logging.WARNING, logger=ps.__name__):
        server = build(tmp_path)
    assert server.sandbox.mode == "danger-full-access"
    assert not [record for record in caplog.records if record.name == ps.__name__]


def test_a_valid_block_is_taken(tmp_path):
    server = build(tmp_path, sandbox={"mode": "read-only", "workspace_root": str(tmp_path)})
    assert (server.sandbox.mode, server.sandbox.workspace_root) == ("read-only", tmp_path.resolve())


def test_readable_roots_reach_the_sandbox(tmp_path):
    """The terminal's block is the sandbox's: a folder listed there is where its commands read."""
    server = build(tmp_path, sandbox={"mode": "read-only", "workspace_root": str(tmp_path),
                                      "readable_roots": [str(tmp_path / "docs")]})
    assert server.sandbox.readable_roots == ((tmp_path / "docs").resolve(),)


def test_network_access_reaches_the_sandbox(tmp_path):
    server = build(tmp_path, sandbox={"mode": "read-only", "workspace_root": str(tmp_path), "network_access": False})
    assert server.sandbox.network_access is False

def test_a_start_directory_over_a_link_reaches_the_sandbox_as_written(tmp_path):
    """The person's prompt names that path, and under readable_roots it only exists if the sandbox makes it."""
    real, link = tmp_path.resolve() / "real", tmp_path.resolve() / "link"
    real.mkdir()
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("this host may not create symlinks")
    server = build(link, sandbox={"mode": "workspace-write", "readable_roots": []})
    assert (server.sandbox.workspace_root, server.executor.initial_cwd) == (real, str(real))
    assert (str(link), str(real)) in server.sandbox.linked
