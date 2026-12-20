"""Tool scope and skills of a run (servers/agent/components/tool_scope.py, run_events(tool_scope=, skills=)).

Through the real path -- Agent.run_events, the tool execution manager, dispatch_tool_call, the prompt renderer --
against a real tool server; only the LLM is scripted. What is pinned:

* a call of a tool outside the scope does not run and is answered with the scope; a tool inside it runs;
* every layer must let a tool through: a layer on top only takes tools away;
* the scope is the run's: none in a run without, its caller's back after it;
* dispatch_tool_call (scripts, hooks, the gateway) is held to it as well;
* a run's skills are appended to its system prompt after the configured ones, and an unknown one is refused.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from agent_system.config.models import (
    AgentConfig,
    AgentSystemConfig,
    LLMModelConfig,
    LLMProfile,
    LLMSystemConfig,
    ToolConfig,
    ToolServerConfig,
)
from agent_system.config.models.system import SkillsSystemConfig
from agent_system.core.request_context import current_tool_scope
from agent_system.servers.agent.components.tool_execution import ToolDispatchError
from agent_system.servers.agent.components.tool_scope import admits, form_problem
from agent_system.servers.agent.server import Agent
from agent_system.tools.base import ToolServer, ToolServerRegistry


class _Files(ToolServer):
    def __init__(self):
        super().__init__("files", AgentSystemConfig(), ToolServerConfig(type="files", enabled=True))
        self.received: list[str] = []

    def get_tools(self):
        return [{"type": "function", "function": {"name": name, "description": name, "parameters": {
            "type": "object", "properties": {"text": {"type": "string"}}}}} for name in ("files_write", "files_note")]

    async def files_write(self, params):
        self.received.append("write")
        return {"status": "ok"}

    async def files_note(self, params):
        self.received.append("note")
        return {"status": "ok"}


def _call(call_id: str, name: str) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps({"text": "x"})}}


class _Model:
    """One round of tool calls, then an answer; records the scope it saw, the system prompt and the tool results."""

    model = "test/model"

    def __init__(self, *calls: dict[str, Any]):
        self._calls = list(calls)
        self.requests: list[list[Any]] = []
        self.scopes: list[Any] = []

    def supports_streaming(self):
        return True

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        self.requests.append(list(messages))
        self.scopes.append(current_tool_scope.get())
        if len(self.requests) == 1 and self._calls:
            yield {"type": "final", "assistant": {"role": "assistant", "content": None, "tool_calls": self._calls}}
            return
        yield {"type": "final", "assistant": {"role": "assistant", "content": "done"}}

    def tool_results(self) -> dict[str, dict[str, Any]]:
        return {m.tool_call_id: json.loads(m.content) for m in self.requests[1] if m.role == "tool"}

    def system_prompt(self) -> str:
        return next(m.content for m in self.requests[0] if m.role == "system")


def _agent(files: _Files, skill_dirs=(), always=()) -> Agent:
    llm_system = LLMSystemConfig(
        models={"m": LLMModelConfig(provider="openai", model="m", api_key="fake")},
        profiles={"normal": LLMProfile(model_ref="m")}, default_profile="normal")
    registry = ToolServerRegistry()
    registry.register("files", files)
    agent_config = AgentConfig(max_steps=4, llm_profile="normal", tools=ToolConfig(allowed=["files/*"]),
                               skills={"always": list(always)})
    system = AgentSystemConfig(llm_system=llm_system, skills=SkillsSystemConfig(skill_dirs=[str(d) for d in skill_dirs]))
    return Agent("scoped_agent", system, ToolServerConfig(type="agent", enabled=True, agent_config=agent_config),
                 registry)


async def _run(*calls, agent=None, **run):
    files = _Files()
    agent = agent or _agent(files)  # a given agent brings its own server: then no tool calls are scripted
    model = _Model(*calls)
    agent.llm = model
    [event async for event in agent.run_events("go", session_id="scoped-1", **run)]
    return files, model


def test_a_scope_lets_through_what_every_layer_matches():
    assert admits(None, "files_write", "files")
    assert admits((("files/*",),), "files_write", "files")
    assert admits((("files_write",),), "files_write", "files"), "the bare tool name"
    assert not admits((("files/*",), ("files/files_note",)), "files_write", "files")
    assert admits((("files/*",), ("files/files_note",)), "files_note", "files")
    assert form_problem([]) and form_problem([["files/*", ""]]) and form_problem("files/*")
    assert form_problem([["files/*"]]) is None


class TestTheModelsCalls:
    async def test_a_tool_outside_the_scope_does_not_run_and_one_inside_it_does(self):
        files, model = await _run(_call("c1", "files_write"), _call("c2", "files_note"),
                                  tool_scope=[["files/files_note"]])
        assert files.received == ["note"]
        refused = model.tool_results()["c1"]
        assert refused["status"] == "error" and "narrowed to the tools matching [files/files_note]" in refused["error"]

    async def test_a_layer_on_top_only_takes_tools_away(self):
        files, model = await _run(_call("c1", "files_write"), _call("c2", "files_note"),
                                  tool_scope=[["files/*"], ["files_note"]])
        assert files.received == ["note"]

    async def test_the_scope_is_the_runs_own(self):
        _, model = await _run(_call("c1", "files_note"), tool_scope=[["files/*"]])
        assert model.scopes == [(("files/*",),), (("files/*",),)]
        assert current_tool_scope.get() is None, "the caller's scope (none) is back after the run"
        files, model = await _run(_call("c1", "files_write"))
        assert files.received == ["write"] and model.scopes == [None, None]
        # a run started inside a narrowed one (a sub-agent, an agent called as a tool) runs with its own allowlist
        outer = current_tool_scope.set((("files/files_note",),))
        try:
            files, model = await _run(_call("c1", "files_write"))
        finally:
            current_tool_scope.reset(outer)
        assert files.received == ["write"] and model.scopes == [None, None]

    async def test_a_scope_that_is_no_list_of_layers_is_refused(self):
        with pytest.raises(ValueError, match="tool_scope"):
            await _run(tool_scope=["files/*"])


async def test_dispatch_tool_call_is_held_to_the_scope():
    files = _Files()
    agent = _agent(files)
    token = current_tool_scope.set((("files/files_note",),))
    try:
        with pytest.raises(ToolDispatchError, match="narrowed"):
            await agent.dispatch_tool_call("files_write", {"text": "x"})
        await agent.dispatch_tool_call("files_note", {"text": "x"})
    finally:
        current_tool_scope.reset(token)
    assert files.received == ["note"]


def _skill(root, name, body):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: d\n---\n\n{body}\n", encoding="utf-8")


class TestSkills:
    async def test_the_runs_skills_follow_the_configured_ones_in_the_system_prompt(self, tmp_path):
        root = tmp_path / "plugins" / "norms" / "skills"
        _skill(root, "house-style", "HOUSE STYLE BODY")
        _skill(root, "clause-rules", "CLAUSE RULES BODY")
        files = _Files()
        agent = _agent(files, skill_dirs=[root], always=["house-style"])
        _, model = await _run(agent=agent, skills=["norms/clause-rules"])
        prompt = model.system_prompt()
        assert prompt.index("HOUSE STYLE BODY") < prompt.index("CLAUSE RULES BODY")
        _, model = await _run(agent=agent)
        assert "CLAUSE RULES BODY" not in model.system_prompt(), "a run without them does not have them"

    async def test_a_skill_that_is_not_installed_is_refused(self, tmp_path):
        root = tmp_path / "plugins" / "norms" / "skills"
        _skill(root, "clause-rules", "CLAUSE RULES BODY")
        agent = _agent(_Files(), skill_dirs=[root])
        (_skill(root, "mine", "BODY") or root / "mine" / "SKILL.md").write_text(
            "---\nname: mine\ndescription: d\ndisable-model-invocation: true\n---\nBODY", encoding="utf-8")
        # a skill only the user starts is not named to the model as one to take instead
        with pytest.raises(ValueError, match=r"'missing' is not installed \(known: clause-rules\)"):
            await _run(agent=agent, skills=["missing"])
        with pytest.raises(ValueError, match="'other/clause-rules' is not installed"):
            await _run(agent=agent, skills=["other/clause-rules"])
