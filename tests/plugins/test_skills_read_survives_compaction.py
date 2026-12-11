"""A skill the agent read and context_engineer stored away leaves the way back in its placeholder."""
import json

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from plugins.context_engineer.archival_memory import ArchivalMemory
from plugins.context_engineer.compaction import CompactionConfig, LayeredCompactionStrategy
from plugins.context_engineer.core_memory import CoreMemory
from plugins.context_engineer.tool_result_store import ToolResultStore
from plugins.skills.server import SkillsServer


class _Status:
    async def progress(self, *a, **k): ...
    async def end(self, *a, **k): ...
    async def error(self, *a, **k): ...


async def test_a_stored_skill_read_names_the_call_that_reads_it_again(tmp_path, monkeypatch):
    from agent_system.skills.registry import SkillRegistry

    skill = tmp_path / "skills" / "coding"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("---\nname: coding\ndescription: d\n---\n\n" + "Write tests first. " * 800,
                                    encoding="utf-8")
    monkeypatch.setattr("agent_system.skills.registry.get_skill_registry", lambda *a, **k: SkillRegistry())
    server = SkillsServer("kb", AgentSystemConfig(skills={"skill_dirs": [str(tmp_path / "skills")]}),
                          ToolServerConfig(type="skills", enabled=True))
    answer = await server.read({"name": "coding", "_status": _Status()})

    def call(i, name, content):
        return [{"role": "assistant", "content": "", "tool_calls": [{"id": i, "type": "function",
                 "function": {"name": name, "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": i, "name": name, "content": content}]

    messages = [{"role": "system", "content": "You are a coder."}, {"role": "user", "content": "Fix it."},
                *call("s1", "kb_read", json.dumps(answer))]
    for i in range(4):  # the skill falls out of the last three results Layer 1 keeps
        messages += call(f"c{i}", "file_read", "x " * 1500)
    strategy = LayeredCompactionStrategy(
        tool_store=ToolResultStore(tmp_path / "t.db", session_id="t"),
        core_memory=CoreMemory(storage_path=tmp_path / "m.json"),
        archival_memory=ArchivalMemory(tmp_path / "a.db", session_id="t"),
        config=CompactionConfig(layer1_threshold=8000, layer2_threshold=10**9, layer3_threshold=10**9,
                                target_tokens=4000))
    result = await strategy.compact(messages, session_id="t")

    placeholder = json.loads(next(m for m in result.modified_messages if m.get("tool_call_id") == "s1")["content"])
    assert placeholder["type"] == "tool_result_ref"
    assert placeholder["reread"] == 'kb_read({"name": "coding"})'
