"""The tier a sub-agent runs on: what the caller asks for, what the instance keeps, and what the answer says ran.

Driven through a real Agent, a real SessionService on a temporary store and the server's tool call; only the model
clients are stand-ins that record which model answered. The calling run and the choice of its session
(llm/model_tiers.py) are set the way Agent.run_events sets them.
"""
from __future__ import annotations

import pytest
from test_plugin_sub_agent_manager_history_release import PARENT, USER, _World

from agent_system.config.models import (
    AgentConfig, AgentSystemConfig, LLMModelConfig, LLMProfile, LLMSystemConfig, ToolServerConfig,
)
from agent_system.core.request_context import current_run_session
from agent_system.llm import registry as llm_registry
from agent_system.llm.model_tiers import current_llm_tiers
from agent_system.servers.agent.server import Agent
from agent_system.tools.base import ToolServerRegistry

PROFILES = ("own", "cheap", "strong", "own_advanced")
CONFIG = AgentSystemConfig(llm_system=LLMSystemConfig(
    models={name: LLMModelConfig(provider="openai", model=name, api_key="fake-key") for name in PROFILES},
    profiles={name: LLMProfile(model_ref=name) for name in PROFILES}, default_profile="own"))
CHOSEN = {"worker": {"profile": "cheap"}, "advanced": {"profile": "strong"}}


class _Client:
    def __init__(self, model, answered):
        self.model, self.answered = model, answered

    def supports_streaming(self):
        return True

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        self.answered.append(self.model)
        yield {"type": "final", "assistant": {"role": "assistant", "content": f"by {self.model}"}}


class _Tiers(_World):
    def use(self, inherit_parent_llm=True, **agent_config) -> None:
        """The spawnable agent, with these settings."""
        config = ToolServerConfig(type="agent", enabled=True, agent_config=AgentConfig(
            max_steps=1, llm_profile=["own"], llm_profile_advanced=["own_advanced"],
            inherit_parent_llm=inherit_parent_llm, **agent_config))
        self.agent = Agent("worker_agent", CONFIG, config, ToolServerRegistry())
        self.agent._session_service = self.service
        self.registry = ToolServerRegistry()
        self.registry.register("worker_agent", self.agent)

    async def create(self, **params):
        answer = await self.call(operation="create", agent_type="worker_agent", task="go", **params)
        assert answer.get("instance_id"), answer
        return answer

    async def goes_on(self, instance, **params):
        return await self.call(operation="continue", instance_id=instance, message="on", **params)


@pytest.fixture
async def tiers(tmp_path, monkeypatch):
    answered: list[str] = []
    monkeypatch.setattr(llm_registry, "build_client", lambda spec, ssl_verify=None, **_: _Client(spec.model, answered))
    world = _Tiers(tmp_path)
    world.answered = answered
    world.use(model_tier="worker")
    world.server.max_sub_agents_per_type = 9
    await world.sessions.create_session(user_id=USER, session_id=PARENT, title="parent", agent_name="coordinator",
                                        llm_profile="own")
    caller, chosen = current_run_session.set(PARENT), current_llm_tiers.set(CHOSEN)
    yield world
    current_llm_tiers.reset(chosen)
    current_run_session.reset(caller)


async def test_the_agents_own_tier_runs_unless_the_call_names_one(tiers):
    for params in ({}, {"model_tier": "normal"}, {"model_tier": "advanced"}, {"use_advanced_model": True},
                   {"model_tier": " Worker ", "use_advanced_model": True}):
        await tiers.create(**params)
    assert tiers.answered == ["cheap", "own", "strong", "strong", "cheap"]


async def test_what_ran_is_in_the_answer_and_shown_in_info_list_and_panel(tiers):
    answer = await tiers.create()
    assert answer["ran_on"] == ["cheap"]
    info = await tiers.call(operation="info", instance_id=answer["instance_id"])
    assert (info["model_tier"], info["ran_on"]) == ("worker", ["cheap"])
    again = await tiers.goes_on(answer["instance_id"], model_tier="advanced")
    assert again["ran_on"] == ["strong"]
    info = await tiers.call(operation="info", instance_id=answer["instance_id"])
    assert (info["model_tier"], info["ran_on"]) == ("advanced", ["strong"]), "it shows an earlier run's model"

    started = await tiers.create(blocking=False)
    ended = await tiers.call(operation="wait", instance_id=started["instance_id"])
    assert ended["ran_on"] == ["cheap"], ended


async def test_a_worker_stays_one_and_advanced_counts_once(tiers):
    tiers.use(model_tier="normal")
    worker = (await tiers.create(model_tier="worker"))["instance_id"]
    await tiers.goes_on(worker)
    await tiers.goes_on(worker, model_tier="advanced")
    await tiers.goes_on(worker)
    assert tiers.answered == ["cheap", "cheap", "strong", "cheap"]

    tiers.answered.clear()
    strong = (await tiers.create(model_tier="advanced"))["instance_id"]
    await tiers.goes_on(strong)
    assert tiers.answered == ["strong", "own"], "advanced was bought once, not for the rest of the instance"


@pytest.mark.parametrize("guard", [{"allow_advanced_model": False}, {"advanced_create_only_agents": {"worker_agent"}}])
async def test_the_guards_of_the_advanced_model_hold_for_the_tier_too(tiers, guard):
    for name, value in guard.items():
        setattr(tiers.server, name, value)
    first = await tiers.create()
    await tiers.goes_on(first["instance_id"], model_tier="advanced")
    assert tiers.answered == ["cheap", "own"], "refused, it is a normal run -- not one on the cheap model"


@pytest.mark.parametrize("guard, answered", [
    ({"allow_advanced_model": False}, ["own", "own"]),
    ({"advanced_create_only_agents": {"worker_agent"}}, ["strong", "own"]),
    ({"advanced_continue_only_agents": {"worker_agent"}}, ["own", "strong"]),
])
async def test_the_guards_hold_for_an_agent_whose_own_tier_is_advanced(tiers, guard, answered):
    tiers.use(model_tier="advanced")
    for name, value in guard.items():
        setattr(tiers.server, name, value)
    await tiers.goes_on((await tiers.create())["instance_id"])
    assert tiers.answered == answered


async def test_a_sub_agent_started_outside_any_run_is_on_its_own_tier_as_shown(tiers):
    """A pipeline that calls the manager itself: no run above, so the sub-agent's own run cannot tell it is one."""
    tiers.use(model_tier="worker", llm_profile_worker=["cheap"])
    current_run_session.set(None), current_llm_tiers.set(None)
    answer = await tiers.create()
    info = await tiers.call(operation="info", instance_id=answer["instance_id"])
    assert (tiers.answered, info["model_tier"]) == (["cheap"], "worker")


async def test_a_continued_instance_shows_no_model_until_one_answered(tiers):
    instance = (await tiers.create())["instance_id"]
    shown = []
    answer = _Client.chat_tools_streaming

    async def looks(self, *args, **kwargs):
        parent = await tiers.sessions.load_session(USER, PARENT)
        shown.append(parent["metadata"]["sub_agents"][instance].get("ran_on"))
        async for event in answer(self, *args, **kwargs):
            yield event

    _Client.chat_tools_streaming = looks
    try:
        await tiers.goes_on(instance, model_tier="advanced")
    finally:
        _Client.chat_tools_streaming = answer
    assert shown == [None], "it runs under the model of its last run"


async def test_an_unknown_tier_starts_nothing(tiers):
    answer = await tiers.call(operation="create", agent_type="worker_agent", task="go", model_tier="cheap")
    assert answer["status"] == "error" and "worker, normal, advanced" in answer["error"]
    listed = await tiers.call(operation="list")
    assert not tiers.answered and listed["count"] == 0, "refused, yet an instance was left behind"


async def test_an_agent_off_its_parents_models_keeps_its_own(tiers):
    tiers.use(inherit_parent_llm=False, model_tier="worker")
    await tiers.create()
    await tiers.create(model_tier="worker")
    await tiers.create(model_tier="advanced")
    assert tiers.answered == ["own", "own", "own_advanced"]
