"""override_for_profile: the one way every entry point builds a switch.

The API's llm_profile, the CLI's --llm, the chat's /model, use_advanced_model
and a caller's switch a sub-agent follows all build (client, label) here.
Driven through the real factory; only registry.build_client is replaced, and it
records the resolved spec, so what the client would carry is what is checked.
"""
from types import SimpleNamespace

import pytest

from agent_system.config.models import (AgentConfig, AgentSystemConfig, LLMModelConfig, LLMProfile,
                                        LLMSystemConfig)
from agent_system.llm import registry as llm_registry
from agent_system.llm.factory import UnknownLLMProfile, override_for_profile

CONFIG = AgentSystemConfig(llm_system=LLMSystemConfig(
    models={"m": LLMModelConfig(provider="openai", model="gpt-x", api_key="fake-key"),
            "n": LLMModelConfig(provider="openai", model="gpt-y", api_key="fake-key")},
    profiles={"picked": LLMProfile(model_ref="m"), "other": LLMProfile(model_ref="n")},
    default_profile="picked",
))


@pytest.fixture
def built(monkeypatch):
    """The specs the factory built clients from, in order."""
    specs = []

    def build(spec, ssl_verify=None, **_):
        specs.append(spec)
        return SimpleNamespace(model=spec.model)

    monkeypatch.setattr(llm_registry, "build_client", build)
    return specs


def test_the_label_names_the_profile_and_the_model_it_runs(built):
    client, label = override_for_profile(CONFIG, AgentConfig(llm_profile="other"), "picked")

    assert label == "picked:openai/gpt-x"
    assert client.model == "gpt-x"


def test_the_agents_own_params_apply_and_typed_ones_win_over_them(built):
    agent = AgentConfig(llm_profile="other",
                        llm_params={"*": {"context_window": 4242, "max_tokens": 100}})

    _, label = override_for_profile(CONFIG, agent, "picked", {"max_tokens": 7})

    spec = built[-1]
    assert spec.context_window == 4242, "the agent's own params did not reach the switch"
    assert spec.max_tokens == 7, "what was typed for this run did not win"
    # The label names what was typed, not the agent's own params.
    assert label == "picked:openai/gpt-x +params(max_tokens=7)"


def test_a_profile_the_config_does_not_have_is_refused_with_the_ones_it_has(built):
    with pytest.raises(UnknownLLMProfile) as caught:
        override_for_profile(CONFIG, AgentConfig(llm_profile="picked"), "gone")

    assert isinstance(caught.value, ValueError), "callers catch it as the ValueError it was"
    assert caught.value.available == ["other", "picked"]
    assert "'gone'" in str(caught.value) and "other" in str(caught.value)
    assert not built, "a refused profile still built a client"


@pytest.mark.asyncio
async def test_run_events_closes_owned_override_and_keeps_caller_override(monkeypatch):
    from agent_system.config.models import ToolServerConfig
    from agent_system.servers.agent.server import Agent
    from agent_system.tools.base import ToolServerRegistry

    closed = []

    class _ClosableClient:
        model = "m"

        def __init__(self, tag):
            self.tag = tag

        def supports_streaming(self):
            return False

        async def chat_tools(self, messages, tools, **kwargs):
            return {"assistant": {"role": "assistant", "content": f"hi-{self.tag}"}}

        async def close(self):
            closed.append(self.tag)

    owned_client = _ClosableClient("owned")
    caller_client = _ClosableClient("caller")
    monkeypatch.setattr(
        "agent_system.llm.factory.override_for_profile",
        lambda *_a, **_kw: (owned_client, "other:openai/gpt-y"),
    )

    agent = Agent("a", CONFIG, ToolServerConfig(
        type="agent", enabled=True,
        agent_config=AgentConfig(max_steps=2, llm_profile="picked", inherit_parent_llm=True)),
        ToolServerRegistry())

    # Caller-supplied override must NOT be closed by run_events (caller owns it)
    [e async for e in agent.run_events("hello", session_id="s-caller", llm_override=caller_client)]
    assert closed == []

    # Tier override created internally by run_events MUST be closed when the run ends
    [e async for e in agent.run_events("hello", session_id="s-owned", llm_tiers={"normal": {"profile": "other"}})]
    assert closed == ["owned"]


@pytest.mark.asyncio
async def test_basic_agent_closes_profile_override_on_early_refusal(monkeypatch):
    from agent_system.config.models import ToolServerConfig
    from agent_system.tools.base import ToolServerRegistry
    from plugins.basic_agent.server import BasicAgent

    closed = []

    class _ClosableClient:
        model = "m"

        async def close(self):
            closed.append(True)

    monkeypatch.setattr(
        "plugins.basic_agent.server.override_for_profile",
        lambda *_a, **_kw: (_ClosableClient(), "other:openai/gpt-y"),
    )
    agent = BasicAgent("ba", CONFIG, ToolServerConfig(
        type="basic_agent", enabled=True,
        agent_config=AgentConfig(max_steps=2, llm_profile=["picked", "other"])),
        ToolServerRegistry())

    async def refuse_session(*_a, **_kw):
        return None, {"error": "refused"}

    monkeypatch.setattr(agent, "tool_session", refuse_session)
    res = await agent.execute_task({"task": "hi", "llm_profile": "other"})
    assert res["status"] == "error" and closed == [True]


@pytest.mark.asyncio
async def test_api_run_closes_llm_override_on_open_failure():
    from agent_system.api.run_start import ApiRun

    closed = []

    class _ClosableClient:
        async def close(self):
            closed.append(True)

    tracker = SimpleNamespace(last_opened=lambda _sid: 0)
    agent = SimpleNamespace(name="a", _session_tracker=tracker)
    run = ApiRun(
        agent=agent, user_id="u", request_id="req12345", session_id="s1", task="hi",
        llm_choice={"profile": "other", "params": {}, "tiers": {}},
        llm_override=_ClosableClient(),
    )
    # open() fails when session_service is missing / open_session_for_run raises
    with pytest.raises(Exception):
        await run.open()
    assert closed == [True] and run.llm_override is None
