"""The framework's stop releases the vector store.

`capabilities.stop_plugin` looks up one attribute, `stop_plugin`, on what
PLUGIN_FACTORY hands back, and has no fallback. Without it the store's chroma
client stayed open for as long as the process lived: on a plugin reload, and
for every server a test made. The test goes through the real
`capabilities.stop_plugin` on the factory's object, so a hook on the wrong
object or under another name stays red. A stopped plugin stays startable
(PluginToolRegistry.shutdown_all), so a store used again after the stop is
released by the next one too.
"""
from __future__ import annotations

from pathlib import Path

import psutil

from agent_system.config import AgentSystemConfig, ToolServerConfig
from agent_system.plugins import capabilities
from plugins.lessons_learned.plugin import PLUGIN_FACTORY


def _open_under(folder: Path) -> list[str]:
    root = str(folder.resolve()).lower()
    return [f.path for f in psutil.Process().open_files() if f.path.lower().startswith(root)]


async def test_stopping_the_plugin_closes_its_vector_store(tmp_path):
    plugin = PLUGIN_FACTORY("lessons_learned", AgentSystemConfig(data_dir=tmp_path),
                            ToolServerConfig(name="lessons_learned", database_path=str(tmp_path / "lessons" / "lessons.db")))
    folder = plugin.server.vector_store_path
    for round_ in ("first", "after a restart"):
        plugin.server.vector_store.add(collection="probe", ids=["a"], documents=["probe"],
                                       embeddings=[[0.1, 0.2, 0.3]])
        assert _open_under(folder), "the store holds no file open -- this test would be vacuous"

        await capabilities.stop_plugin(plugin)

        assert _open_under(folder) == [], f"the framework's stop left the vector store open ({round_})"
