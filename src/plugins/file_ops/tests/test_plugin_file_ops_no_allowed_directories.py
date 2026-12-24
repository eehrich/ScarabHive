"""An instance without allowed_directories opens nothing.

The missing key used to open src, docs, tests and tmp of the project, writable:
an instance an operator or a plugin defined without it let the agent write a
plugin under src/plugins/, which the next start loads (plugin_dirs: src/plugins*).
"""
from __future__ import annotations

import gc
from unittest.mock import Mock

import pytest

from agent_system.config import AgentSystemConfig, ToolServerConfig
from agent_system.config.settings import get_tool_server_config, load_settings
from plugins.file_ops.security import SecurityError
from plugins.file_ops.server import FileOpsServer


@pytest.fixture
async def unconfigured(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src" / "plugins").mkdir(parents=True)
    config = ToolServerConfig(type="file_ops", enabled=True)
    config.search = {"enable_indexing": False, "enable_semantic_search": False}
    assert getattr(config, "allowed_directories", None) is None
    server = FileOpsServer("file_ops", Mock(spec=AgentSystemConfig), config)
    yield server, tmp_path
    await server.search_engine.stop()
    gc.collect()


async def test_no_folder_is_allowed(unconfigured):
    server, _ = unconfigured
    assert server.validator.allowed_dirs == []


async def test_nothing_is_written_into_src(unconfigured):
    server, root = unconfigured
    with pytest.raises(SecurityError):
        server.validator.validate_path(str(root / "src" / "plugins" / "planted" / "plugin.py"))
    assert not (root / "src" / "plugins" / "planted").exists()


@pytest.mark.parametrize("written", ["./src", "[./src]"], ids=["bare", "list"])
async def test_a_single_folder_may_stand_there_bare(tmp_path, monkeypatch, written):
    """``allowed_directories: ./src`` without the dash, from the file an operator writes: read letter by letter it
    is ``.``, ``/`` ... -- the project and the whole drive, writable."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir()
    (tmp_path / "beside.txt").write_text("outside")
    config = tmp_path / "config.yaml"
    config.write_text("plugins:\n  servers:\n    fs:\n      type: file_ops\n      enabled: true\n"
                      f"      allowed_directories: {written}\n"
                      "      search: {enable_indexing: false, enable_semantic_search: false}\n", encoding="utf-8")
    settings = load_settings(str(config))
    server = FileOpsServer("fs", settings, get_tool_server_config("fs", settings))
    try:
        read = await server.call("fs_read_file", {"filePath": str(tmp_path / "beside.txt")})
        written_outside = await server.call("fs_manage", {
            "operation": "create", "path": str(tmp_path / "new.txt"), "content": "x"})
        inside = await server.call("fs_manage", {"operation": "create", "path": "src/new.txt", "content": "x"})
    finally:
        await server.search_engine.stop()
        gc.collect()
    assert read["status"] == "error" and written_outside["status"] == "error"
    assert not (tmp_path / "new.txt").exists()
    assert inside["status"] == "success", inside
