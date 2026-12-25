"""An allowed tool pattern that matches no tool is logged, not silently empty."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from agent_system.servers.agent import tool_schema_builder
from agent_system.servers.agent.components.tool_bindings import values_for
from agent_system.servers.agent.components.tool_scope import refusal, scope_of
from agent_system.servers.agent.tool_schema_builder import ToolSchemaBuilder

LOGGER = "agent_system.servers.agent.tool_schema_builder"


class _Integration:
    """Discovery found the tally server with one tool; comfyui is configured but off."""

    system_config = SimpleNamespace(
        plugins=SimpleNamespace(servers={"tally": SimpleNamespace(enabled=True),
                                         "comfyui": SimpleNamespace(enabled=False)}),
        external_servers=SimpleNamespace(remote_servers={"everything": SimpleNamespace(enabled=True)}),
    )

    async def build_tool_schemas(self, tools):
        return [{"type": "function", "function": {"name": "tally_count"}}], {"tally_count": "tally"}


class _Nothing(_Integration):
    async def build_tool_schemas(self, tools):
        return [], {}


@pytest.fixture(autouse=True)
def _fresh_reports(monkeypatch):
    monkeypatch.setattr(tool_schema_builder, "_REPORTED_UNMATCHED", set())
    monkeypatch.setattr(tool_schema_builder, "_REPORTED_SERVERS", set())


async def _build(allowed, agent="writer", blocked=None):
    builder = ToolSchemaBuilder(agent, _Integration(), lambda name: None)
    return await builder.build_schemas(["tally"], allowed_patterns=allowed, blocked_patterns=blocked)


def _messages(caplog, level):
    return [r.getMessage() for r in caplog.records if r.name == LOGGER and r.levelno == level]


async def test_a_pattern_without_the_instance_prefix_warns_with_the_prefixed_name(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        schemas, *_ = await _build(["tally/count"])

    assert schemas == []
    [warning] = _messages(caplog, logging.WARNING)
    assert "'writer'" in warning and "'tally/count'" in warning
    assert "tally/tally_count" in warning


async def test_a_typo_names_the_closest_tools_and_a_matching_pattern_stays_quiet(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        schemas, *_ = await _build(["tally/tally_cuont", "tally/*"])

    assert len(schemas) == 1
    [warning] = _messages(caplog, logging.WARNING)
    assert "'tally/tally_cuont'" in warning and "closest: tally/tally_count" in warning


async def test_it_is_logged_once_per_agent_and_pattern(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        await _build(["nosuch/*"])
        await _build(["nosuch/*"])
        await _build(["nosuch/*"], agent="other")

    assert len(_messages(caplog, logging.WARNING)) == 2


async def test_a_disabled_server_is_info_and_an_external_pattern_is_not_judged(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        await _build(["comfyui/*", "everything.echo", "ever*", "tally/*"])

    assert _messages(caplog, logging.WARNING) == []
    [info] = [m for m in _messages(caplog, logging.INFO) if "tools.allowed" in m]
    assert "'comfyui/*'" in info and "disabled" in info


async def test_a_glob_that_also_reaches_an_enabled_server_still_warns(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        await _build(["*/no_such_tool", "wether.get_forecast"])

    warnings = _messages(caplog, logging.WARNING)
    assert len(warnings) == 2, warnings


class TestCapitals:
    """Patterns are compared with case. One that differs from a tool in its capitals only does nothing, and a block
    that does nothing leaves the tool open."""

    @pytest.mark.parametrize("pattern", ["Tally/*", "Tally", "tally/Tally_Count", "*_Count", "tally/*_COUNT"])
    async def test_a_block_is_named_once(self, caplog, pattern):
        for _ in range(2):
            schemas, *_ = await _build(["tally/*"], blocked=[pattern])

        assert len(schemas) == 1, "fixture: the pattern must not match"
        [warning] = _messages(caplog, logging.WARNING)
        assert f"'{pattern}'" in warning and "tools.blocked" in warning and "tally/tally_count" in warning, warning

    @pytest.mark.parametrize("pattern", ["tally/*", "*_count", "Other/*", "nosuch", "tally/tally_Coun"])
    async def test_a_block_that_works_or_is_about_something_else_is_not(self, caplog, pattern):
        await _build(["tally/*"], blocked=[pattern])
        assert not [line for line in _messages(caplog, logging.WARNING) if "capitals" in line]

    @pytest.mark.parametrize("pattern, meant", [
        ("tally/Tally_Count", "'tally/tally_count'"), ("Tally/*", "'tally"), ("Everything.*", "'everything'")])
    async def test_an_allowed_pattern_is_told_what_it_misses(self, caplog, pattern, meant):
        await _build([pattern])
        [warning] = _messages(caplog, logging.WARNING)
        assert "capitals" in warning and meant in warning, warning

    @pytest.mark.parametrize("pattern", ["tally_count", "tally/count", "tally/tally_cuont"])
    async def test_what_is_wrong_in_another_way_is_not_put_on_the_capitals(self, caplog, pattern):
        await _build([pattern])
        assert not [line for line in _messages(caplog, logging.WARNING) if "capitals" in line]

    async def test_an_allowed_server_that_discovery_left_out_is_named_too(self, caplog):
        """`Tally/*` lets no server through: the build has no tool to compare it with."""
        await ToolSchemaBuilder("writer", _Nothing(), lambda name: None).build_schemas([], allowed_patterns=["Tally/*"])
        [warning] = _messages(caplog, logging.WARNING)
        assert "capitals" in warning and "'tally'" in warning, warning

    def test_a_binding_and_a_scope_are_named_at_the_call_they_miss(self, caplog):
        for _ in range(2):
            assert values_for({"Tally/*": {"unit": "m"}}, "tally_count", "tally") == ({}, None)
            assert refusal(scope_of([["tally_Count"]]), "tally_count", "tally")
        said = _messages(caplog, logging.WARNING)
        assert len(said) == 2 and all("tally/tally_count" in line for line in said), said
        assert "tool_bindings" in said[0] and "'Tally/*'" in said[0], said
        assert "tool_scope" in said[1] and "'tally_Count'" in said[1], said

        assert values_for({"other/*": {"unit": "m"}, "tally_count": {"unit": "m"}}, "tally_count", "tally")[0]
        assert not refusal(scope_of([["Other/*", "tally/*"]]), "tally_count", "tally")
        assert _messages(caplog, logging.WARNING) == said, "nothing is wrong with these"


async def test_an_enabled_server_without_tools_says_so(caplog):
    _Integration.system_config.plugins.servers["silent"] = SimpleNamespace(enabled=True)
    try:
        with caplog.at_level(logging.INFO, logger=LOGGER):
            await _build(["silent/*"])
    finally:
        del _Integration.system_config.plugins.servers["silent"]

    [warning] = _messages(caplog, logging.WARNING)
    assert "server 'silent' is enabled but offered this agent no tools" in warning
