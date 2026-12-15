"""A ``sandbox:`` block that is not exactly valid must not become "no confinement".

The block once went through ``isinstance(..., dict)`` and anything else became
an empty block -- danger-full-access. ``sandbox: workspace-write`` (a bare value)
and ``sandbox: {mod: workspace-write}`` (a misspelled key) both ran every
command unconfined while the config said otherwise. Now the server refuses to
build; the runtime logs that and skips this server alone.
"""
from __future__ import annotations

import pytest

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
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


@pytest.mark.parametrize("sandbox", [{}, {"sandbox": None}, {"sandbox": {}}],
                         ids=["absent", "empty_value", "empty_block"])
def test_no_block_still_means_unconfined(tmp_path, sandbox):
    """Nothing set is today's behaviour on every shipped instance."""
    assert build(tmp_path, **sandbox).sandbox.mode == "danger-full-access"


def test_a_valid_block_is_taken(tmp_path):
    server = build(tmp_path, sandbox={"mode": "read-only", "workspace_root": str(tmp_path)})
    assert (server.sandbox.mode, server.sandbox.workspace_root) == ("read-only", tmp_path.resolve())


def test_readable_roots_reach_the_sandbox(tmp_path):
    """The terminal's block is the sandbox's: a folder listed there is where its commands read."""
    server = build(tmp_path, sandbox={"mode": "read-only", "workspace_root": str(tmp_path),
                                      "readable_roots": ["docs"]})
    assert server.sandbox.readable_roots == ((tmp_path / "docs").resolve(),)
