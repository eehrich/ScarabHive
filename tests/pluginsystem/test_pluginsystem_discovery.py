import logging
import textwrap

import pytest

from agent_system.plugins import discover_plugins
from agent_system.tools.base import ToolServerRegistry, ToolServer
from agent_system.servers.bootstrap import bootstrap_servers
from agent_system.config.models import (
    AgentSystemConfig, PluginsConfig, ToolServerConfig,
    LLMSystemConfig, LLMModelConfig
)


def test_plugins_discovery_and_bootstrap(tmp_path, monkeypatch):
    # Create a fake plugin file
    plugin_code = textwrap.dedent('''
    from agent_system.tools.base import ToolServer

    class FakeServer(ToolServer):
        async def call(self, tool, params):
            return {"tool": tool, "params": params}
        def get_schema(self):
            return {"type": "function", "function": {"name": "fake"}}
        def get_default_action(self):
            return "test"

    def register():
        return ("fake_plugin", lambda name, cfg, ssl_verify=True: FakeServer(name, cfg, ssl_verify))
    ''')

    plugins_dir = tmp_path / "plugins"
    plugins_dir.mkdir()
    plugin_file = plugins_dir / "fake_plugin.py"
    plugin_file.write_text(plugin_code, encoding="utf-8")

    # Discover plugins from plugins dir
    plugins = discover_plugins(plugins_dir)
    assert "fake_plugin" in plugins

    # Bootstrap with a config that enables the plugin
    cfg = AgentSystemConfig(
        llm_system=LLMSystemConfig(
            models={"test-model": LLMModelConfig(provider="openai", model="test-model")},
            default_profile="normal",
            profiles={"normal": {"model_ref": "test-model"}}
        ),
        plugins=PluginsConfig(
            plugin_dirs=[str(plugins_dir)],  # Explicitly specify the plugin directory
            servers={"fake_plugin": ToolServerConfig(type="fake_plugin", enabled=True)}
        )
    )

    registry = ToolServerRegistry()
    # Temporarily change cwd so bootstrap finds plugin dir via relative path
    monkeypatch.chdir(tmp_path)
    bootstrap_servers(cfg, registry)

    assert registry.list() == ["fake_plugin"]
    srv = registry.get("fake_plugin")
    assert isinstance(srv, ToolServer)


@pytest.mark.parametrize(("entrypoint", "module", "missing"), [
    ("server:PLUGIN_FACTORY", "", "server.py"), ("server:BUILD", "VERSION = 1\n", "BUILD")])
def test_an_entrypoint_that_does_not_exist_is_a_failure_with_its_reason(tmp_path, caplog, entrypoint, module, missing):
    plugin = tmp_path / "plugins_dead" / "dead_probe"
    plugin.mkdir(parents=True)
    (plugin / "plugin.toml").write_text(f'[plugin]\nentrypoint = "{entrypoint}"\n', encoding="utf-8")
    if module:
        (plugin / "server.py").write_text(module, encoding="utf-8")
    failures = {}

    with caplog.at_level(logging.WARNING, logger="agent_system.plugins.discovery"):
        assert discover_plugins(tmp_path / "plugins_dead", failures=failures) == {}

    assert missing in failures["dead_probe"] and "dead_probe" in caplog.text


def test_a_library_folder_is_no_failure(tmp_path, caplog):
    for name, manifest, module in (("only_a_manifest", '[plugin]\ndescription = "d"\n', ""),
                                   ("no_factory", '[plugin]\ndescription = "d"\n', "VERSION = 1\n"), ("empty", "", "")):
        folder = tmp_path / "plugins_libs" / name
        folder.mkdir(parents=True)
        if manifest:
            (folder / "plugin.toml").write_text(manifest, encoding="utf-8")
        if module:
            (folder / "plugin.py").write_text(module, encoding="utf-8")
    failures = {}

    with caplog.at_level(logging.WARNING, logger="agent_system.plugins.discovery"):
        assert discover_plugins(tmp_path / "plugins_libs", failures=failures) == {}

    assert failures == {} and not caplog.records


def test_plugins_discovery_respects_plugin_dirs(tmp_path, monkeypatch):
    # create a plugins dir at a custom path
    custom_dir = tmp_path / "my_plugins"
    custom_dir.mkdir()
    plugin_code = textwrap.dedent('''
    from agent_system.tools.base import ToolServer

    class CustomServer(ToolServer):
        async def call(self, tool, params):
            return {"ok": True}
        def get_schema(self):
            return {}
        def get_default_action(self):
            return "run"

    def register():
        return ("custom_plugin", lambda name, cfg, ssl_verify=True: CustomServer(name, cfg, ssl_verify))
    ''')
    (custom_dir / "custom_plugin.py").write_text(plugin_code, encoding="utf-8")

    cfg = AgentSystemConfig(
        llm_system=LLMSystemConfig(
            models={"test-model": LLMModelConfig(provider="openai", model="test-model")},
            default_profile="normal",
            profiles={"normal": {"model_ref": "test-model"}}
        ),
        plugins=PluginsConfig(
            plugin_dirs=[str(custom_dir)],
            servers={"custom_plugin": ToolServerConfig(type="custom_plugin", enabled=True)}
        )
    )

    registry = ToolServerRegistry()
    bootstrap_servers(cfg, registry)
    assert registry.list() == ["custom_plugin"]
