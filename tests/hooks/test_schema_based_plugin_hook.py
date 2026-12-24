"""SchemaBasedPluginHook, the base of a hook-only plugin: what it makes of the instance's entry in plugins.yaml,
of its name, and of a schema with a broken entry. Driven as the server does it: built, registered, executed."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent_system.config.models import ToolServerConfig
from agent_system.hooks import HookContext, HookRegistry, HookResult, HookType, SchemaBasedPluginHook
from agent_system.hooks.plugin_registration import register_plugin_hooks

SCHEMA = """
hooks:
  - name: a_second
    type: pre_llm_call
  - name: b_first
    type: pre_llm_call
    order: {before: ["{{ name }}.a_second"]}
config:
  limit: {type: integer, default: 10}
  words: {type: array, default: [one]}
  plain: 3
"""


class _Plugin(SchemaBasedPluginHook):
    """Hands everything it is given to the base; notes which handlers ran."""

    def __init__(self, plugin_dir: Path, server_config: Any = None, name: str | None = None):
        super().__init__(plugin_dir, server_config, name)
        self.ran: list[str] = []

    async def a_second(self, context: HookContext) -> HookResult:
        self.ran.append("a_second")
        return HookResult(success=True)

    async def b_first(self, context: HookContext) -> HookResult:
        self.ran.append("b_first")
        return HookResult(success=True)


class _WrittenTheOldWay(_Plugin):
    """Tells the base only its folder and merges the instance's config itself, as the docs used to teach."""

    def __init__(self, plugin_dir: Path, server_config: Any = None):
        SchemaBasedPluginHook.__init__(self, plugin_dir)
        self.ran = []
        self.get_config().update(server_config.config)


def _folder(tmp_path: Path, schema: str = SCHEMA) -> Path:
    folder = tmp_path / "probe"
    folder.mkdir()
    (folder / "schema.yaml").write_text(schema, encoding="utf-8")
    return folder


async def _run(plugin: _Plugin, instance: str) -> list[str]:
    registry = HookRegistry()
    await register_plugin_hooks(instance, plugin, plugin.get_schema_data(), registry)
    await registry.execute_hooks(HookType.PRE_LLM_CALL, HookContext(
        hook_type=HookType.PRE_LLM_CALL, request_id="r", session_id="s"))
    return plugin.ran


def test_the_instances_config_lies_over_the_schema_defaults(tmp_path):
    folder = _folder(tmp_path)
    given = {"limit": 5, "extra": True}

    plugin = _Plugin(folder, ToolServerConfig(config=given), "second")

    assert plugin.config == plugin.get_config() == {"limit": 5, "words": ["one"], "plain": 3, "extra": True}
    assert given == {"limit": 5, "extra": True}
    assert _Plugin(folder, ToolServerConfig(), "third").config == {"limit": 10, "words": ["one"], "plain": 3}


async def test_an_instance_under_another_name_keeps_the_order_of_its_own_hooks(tmp_path):
    plugin = _Plugin(_folder(tmp_path), name="second")

    assert plugin.name == "second"
    assert await _run(plugin, "second") == ["b_first", "a_second"]


async def test_a_plugin_that_tells_the_base_only_its_folder_works_as_before(tmp_path):
    """Its literal braces stay as well: only a schema loaded for a named instance is a template."""
    folder = _folder(tmp_path, SCHEMA.replace("{{ name }}", "probe") + "  prompt: 'Judge {{ response }}'\n")

    plugin = _WrittenTheOldWay(folder, ToolServerConfig(config={"limit": 5}))

    assert plugin.name == "probe"
    assert plugin.config["limit"] == plugin.get_config()["limit"] == 5
    assert plugin.config["prompt"] == "Judge {{ response }}"
    assert await _run(plugin, "probe") == ["b_first", "a_second"]


async def test_a_broken_entry_does_not_stop_the_plugins_other_hooks(tmp_path):
    folder = _folder(tmp_path, "hooks:\n  - only_a_name\n  - name: b_first\n    type:\n"
                               "  - name: a_second\n    type: pre_llm_call\n")

    assert await _run(_Plugin(folder, name="probe"), "probe") == ["a_second"]


async def test_a_hook_declared_twice_runs_once(tmp_path):
    entry = "  - name: a_second\n    type: pre_llm_call\n"

    assert await _run(_Plugin(_folder(tmp_path, "hooks:\n" + 2 * entry), name="probe"), "probe") == ["a_second"]


@pytest.mark.parametrize("schema, error", [("- a list", ValueError), (None, FileNotFoundError)])
@pytest.mark.parametrize("name", [None, "probe"])
def test_a_folder_without_a_usable_schema_is_an_error(tmp_path, schema, error, name):
    folder = _folder(tmp_path, schema or "")
    if schema is None:
        (folder / "schema.yaml").unlink()

    with pytest.raises(error):
        _Plugin(folder, name=name) if name else SchemaBasedPluginHook(folder)
