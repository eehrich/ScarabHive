"""The model a session chose for a tier (worker, advanced, or the chat's own as normal) reaches its sub-agents.

agent_config.model_tier is a sub-agent's consent: one that names a tier follows the session's choice for it, one
that names none keeps its own models. The choice travels in a ContextVar the run sets (llm/model_tiers.py), so the
tests start the children the way a sub-agent manager does, from inside a tool call, through no plugin at all.

Real Agents, the real factory and loop; only registry.build_client hands out scripted clients that record which
model answered, with which thinking level.
"""
from types import SimpleNamespace

import pytest

from agent_system.chat_actions import profile_context_window
from agent_system.config.models import (AgentConfig, AgentSystemConfig, LLMModelConfig, LLMProfile,
                                        LLMSystemConfig, ToolServerConfig)
from agent_system.llm import registry as llm_registry
from agent_system.llm.factory import override_for_profile
from agent_system.llm.model_tiers import (current_llm_tiers, llm_tiers_problem, parse_tier_choice, run_tiers,
                                          settled_tier, usable_tiers, START_TIERS, StartTiers)
from agent_system.llm.models import LLMServerError
from agent_system.servers.agent.server import Agent
from agent_system.tools.base import ToolServerRegistry

PROFILES = ("own", "picked", "cheap", "strong", "own_worker", "own_advanced")
CONFIG = AgentSystemConfig(llm_system=LLMSystemConfig(
    models={name: LLMModelConfig(provider="openai", model=f"{name}-model", api_key="fake-key") for name in PROFILES},
    profiles={name: LLMProfile(model_ref=name) for name in PROFILES},
    default_profile="own",
))
CHOSEN = {"worker": {"profile": "cheap", "thinking_level": "low"}, "advanced": {"profile": "strong"},
          "normal": {"profile": "picked"}}


class _Scripted:
    """Answers on one model; calls the tool `spawn` first when its agent has it. A model in *down* fails."""

    def __init__(self, model, answered, level=None, down=()):
        self.model, self.answered, self.level, self.down = model, answered, level, down

    def supports_streaming(self):
        return True

    def set_app_title(self, name):
        """A fallback client is built through it."""

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        if self.model in self.down:
            raise LLMServerError("down", provider="openai", model=self.model, status_code=503)
        self.answered.append((self.model.removesuffix("-model"), self.level))
        offered = any(t.get("function", {}).get("name") == "spawn" for t in tools or [])
        if offered and messages[-1].role == "user":
            answer = {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "spawn", "arguments": "{}"}}]}
        else:
            answer = {"role": "assistant", "content": f"done on {self.model}"}
        yield {"type": "final", "assistant": answer}


class _Log(list):
    """What answered, in order; *down*: the models that fail."""

    def __init__(self):
        super().__init__()
        self.down = set()

    def models(self):
        return [model for model, _ in self]


@pytest.fixture
def answered(monkeypatch):
    log = _Log()
    monkeypatch.setattr(llm_registry, "build_client", lambda spec, ssl_verify=None, **_: _Scripted(
        spec.model, log, getattr(spec, "thinking_level", None), log.down))
    return log


class _SpawnTool:
    """Starts a child inside its call, the way a sub-agent manager does."""

    def __init__(self, start):
        self.name, self.start = "spawn", start

    def get_default_action(self):
        return "call"

    async def list_tools(self):
        return [SimpleNamespace(name="spawn", description="Starts the child.",
                                input_schema={"type": "object", "properties": {}})]

    async def call(self, action, params):
        await self.start(params["request_id"])
        return {"ok": True}


def _agent(name, answered, *, spawns=None, **config):
    config = AgentConfig(**{"max_steps": 3, "llm_profile": "own", **config})
    registry = ToolServerRegistry()
    if spawns is not None:
        registry.register("spawn", _SpawnTool(spawns))
        config.tools.allowed = ["*"]
    return Agent(name, CONFIG, ToolServerConfig(type="agent", enabled=True, agent_config=config), registry,
                 llm=_Scripted("own-model", answered, down=answered.down))


def _child_run(child, **kwargs):
    async def start(request_id):
        [e async for e in child.run_events("child task", request_id=f"{request_id}_async_c",
                                           session_id=f"s-{child.name}", **kwargs)]
    return start


async def _run(parent, tiers=CHOSEN, **kwargs):
    return [e async for e in parent.run_events("parent task", request_id="prt", session_id="s-parent",
                                               llm_tiers=tiers, **kwargs)]


async def _child_on(answered, *, tiers=CHOSEN, asked=None, parent_tier=None, **config):
    """The model the child answered on, below a parent that runs with *tiers*."""
    child = _agent("child", answered, **config)
    parent = _agent("parent", answered, spawns=_child_run(child, **(asked or {})), model_tier=parent_tier)
    await _run(parent, tiers)
    models = answered.models()
    assert len(models) == 3, f"fixture: parent call, child, parent answer expected, got {models}"
    assert models[0] == models[2] == "own", "the choice for the sub-agents moved the person's own run"
    return answered[1]


@pytest.mark.parametrize("tier, model", [("worker", ("cheap", "low")), ("advanced", ("strong", None)),
                                         ("normal", ("picked", None))])
async def test_a_sub_agent_on_its_parents_models_runs_on_what_the_session_chose_for_its_tier(answered, tier, model):
    assert await _child_on(answered, model_tier=tier, inherit_parent_llm=True) == model


async def test_the_tier_is_the_default_only_and_no_consent_to_the_sessions_models(answered):
    """An artist tuned to its model named a tier and lost it to what was picked in the chat."""
    own = {"llm_profile_worker": ["own_worker"], "llm_profile_advanced": ["own_advanced"]}
    for tier, model in (("worker", "own_worker"), ("normal", "own"), ("advanced", "own_advanced")):
        assert (await _child_on(answered, model_tier=tier, **own))[0] == model
        answered.clear()
        assert (await _child_on(answered, asked={"model_tier": tier}, **own))[0] == model
        answered.clear()
    assert (await _child_on(answered, asked={"model_tier": "worker"}))[0] == "own"


async def test_without_a_tier_named_anywhere_it_is_the_normal_one(answered):
    assert (await _child_on(answered, inherit_parent_llm=True))[0] == "picked"


async def test_the_caller_names_another_tier_for_one_run(answered):
    assert (await _child_on(answered, asked={"model_tier": "worker"}, model_tier="normal", inherit_parent_llm=True))[0] == "cheap"
    answered.clear()
    assert (await _child_on(answered, asked={"use_advanced_model": True}, model_tier="worker", inherit_parent_llm=True))[0] == "strong"
    answered.clear()
    assert (await _child_on(answered, asked={"model_tier": "normal"}, model_tier="worker", inherit_parent_llm=True))[0] == "picked"


async def test_without_a_choice_the_agents_own_chain_for_the_tier_runs(answered):
    assert (await _child_on(answered, tiers={}, model_tier="worker", inherit_parent_llm=True,
                            llm_profile_worker=["own_worker"]))[0] == "own_worker"
    answered.clear()
    assert (await _child_on(answered, tiers={}, model_tier="worker", inherit_parent_llm=True))[0] == "own"


async def test_advanced_without_any_advanced_model_is_the_normal_tier_not_a_weaker_one(answered):
    tiers = {"normal": {"profile": "picked"}}
    assert (await _child_on(answered, tiers=tiers, asked={"model_tier": "advanced"}, model_tier="worker",
                            inherit_parent_llm=True))[0] == "picked"


async def test_advanced_off_holds_for_every_agent_its_fallbacks_included(answered):
    tiers = {"advanced": "off"}
    config = {"llm_profile_advanced": ["own_advanced"]}
    assert (await _child_on(answered, tiers=tiers, asked={"use_advanced_model": True}, **config))[0] == "own"

    answered.clear()
    answered.down.add("own-model")
    child = _agent("child", answered, **config)
    await _run(child, tiers)
    assert answered.models() == [], "the advanced chain is no safety net while it is off"
    await _run(child, {})
    assert answered.models() == ["own_advanced"], "fixture: without 'off' the chain is the fallback"


async def test_an_override_for_this_very_run_wins(answered):
    client, info = override_for_profile(CONFIG, None, "own_advanced", None)
    asked = {"llm_override": client, "llm_profile_info_override": info, "model_tier": "worker"}
    assert (await _child_on(answered, asked=asked, model_tier="worker", inherit_parent_llm=True))[0] == "own_advanced"


async def test_a_worker_model_that_fails_falls_back_to_the_agents_own_worker_chain(answered):
    answered.down.add("cheap-model")
    model = await _child_on(answered, model_tier="worker", inherit_parent_llm=True, llm_profile_worker=["own_worker"])
    assert model[0] == "own_worker"


async def test_a_worker_run_with_an_override_keeps_the_worker_fallbacks(answered):
    """A workflow step's llm_params: the caller builds the worker's model itself, its fallbacks are the tier's."""
    answered.down.add("cheap-model")
    client, info = override_for_profile(CONFIG, None, "cheap", None)
    asked = {"llm_override": client, "llm_profile_info_override": info, "model_tier": "worker"}
    assert (await _child_on(answered, asked=asked, llm_profile_worker=["cheap", "own_worker"]))[0] == "own_worker"


async def _below(answered, *, tier, between=None, asked=None):
    """The model of a grandchild on its parent's models, below a child with the settings *between*."""
    answered.clear()
    grandchild = _agent("grandchild", answered, model_tier=tier, inherit_parent_llm=True)
    child = _agent("child", answered, spawns=_child_run(grandchild), **(between or {}))
    await _run(_agent("parent", answered, spawns=_child_run(child, **(asked or {}))))
    assert len(answered) == 5, f"fixture: {answered.models()}"
    return answered.models()[2]


async def test_the_models_of_the_other_tiers_hold_for_the_whole_session(answered):
    assert await _below(answered, tier="worker") == "cheap"


async def test_a_grandchild_follows_its_parent_not_the_chat_above_it(answered):
    """The chat's own model goes down as far as it is followed: below one that keeps its own, or that was put on
    another for this run, there is nothing of the chat's to follow."""
    assert await _below(answered, tier="normal", between={"inherit_parent_llm": True}) == "picked"
    assert await _below(answered, tier="normal") == "own"
    client, info = override_for_profile(CONFIG, None, "own_advanced", None)
    asked = {"llm_override": client, "llm_profile_info_override": info}
    assert await _below(answered, tier="normal", between={"inherit_parent_llm": True}, asked=asked) == "own_advanced"


async def test_the_agents_own_tier_is_no_rule_for_a_run_a_person_starts(answered):
    await _run(_agent("child", answered, model_tier="worker", inherit_parent_llm=True), {"worker": {"profile": "cheap"}})
    assert answered.models() == ["own"]


async def test_the_choice_ends_with_the_run(answered):
    seen = []

    async def look(_request_id):
        seen.append(current_llm_tiers.get())

    await _run(_agent("parent", answered, spawns=look))
    assert seen == [CHOSEN] and current_llm_tiers.get() is None
    # a run that names no choice of its own below one that does (a woken one): {} is "none", not "the caller's"
    token = current_llm_tiers.set(CHOSEN)
    try:
        await _run(_agent("parent", answered, spawns=look), {})
    finally:
        current_llm_tiers.reset(token)
    assert seen[1:] == [None]


async def test_an_unknown_tier_is_refused(answered):
    with pytest.raises(ValueError, match="model_tier"):
        await _run(_agent("child", answered), model_tier="cheap")


@pytest.mark.parametrize("raw, problem", [
    ({"worker": {"profile": "cheap", "thinking_level": "low"}, "advanced": "off"}, None),
    ({}, None),
    ([], "object"),
    ({"normal": {"profile": "own"}}, "llm_profile"),
    ({"worker": "off"}, "only advanced"),
    ({"worker": {"profile": ""}}, "profile is required"),
    ({"worker": {"profile": "cheap", "base_url": "http://elsewhere"}}, "base_url"),
    ({"worker": {"profile": "gone"}}, "not configured"),
    ({"worker": {"profile": "cheap", "thinking_level": "ultra"}}, "thinking_level"),
    ({"worker": {"profile": "cheap", "thinking_level": ["low"]}}, "thinking_level"),
])
def test_what_a_request_may_choose(raw, problem):
    found = llm_tiers_problem(raw, PROFILES)
    assert found is None if problem is None else problem in (found or ""), found


def test_a_stored_choice_whose_profile_is_gone_is_dropped_alone():
    stored = {"worker": {"profile": "gone"}, "advanced": "off"}
    assert usable_tiers(stored, PROFILES) == {"advanced": "off"}
    assert usable_tiers("junk", PROFILES) == {}


def test_the_chats_own_pick_is_the_normal_tier():
    choice = {"profile": "picked", "params": {"thinking_level": "high", "max_tokens": 5}, "tiers": {"advanced": "off"}}
    assert run_tiers(choice) == {"advanced": "off", "normal": {"profile": "picked", "thinking_level": "high"}}
    assert run_tiers({"profile": None, "params": {"thinking_level": "high"}}) == {}


@pytest.mark.parametrize("text, choice", [
    ("cheap", {"profile": "cheap"}), ("cheap:High", {"profile": "cheap", "thinking_level": "high"}),
    ("cheap  high", {"profile": "cheap", "thinking_level": "high"}), ("OFF", "off"), ("default", None),
    (" cheap: high ", {"profile": "cheap", "thinking_level": "high"})])
def test_a_choice_as_typed(text, choice):
    assert parse_tier_choice(text) == choice


def test_the_settled_tier():
    assert settled_tier(None, None, None) == "normal"
    assert settled_tier(None, "worker", {}) == "worker"
    assert settled_tier("advanced", "worker", {}) == "advanced"
    assert settled_tier("advanced", "worker", {"advanced": "off"}) == "normal"


async def test_the_choice_ends_with_a_run_nobody_reads_to_its_end(answered):
    events = _agent("parent", answered).run_events("task", request_id="r", session_id="s", llm_tiers=CHOSEN)
    async for _ in events:
        assert current_llm_tiers.get() == CHOSEN, "fixture: the run holds nothing yet"
        break
    await events.aclose()
    assert current_llm_tiers.get() is None


def test_llm_params_may_name_the_worker_chain():
    params = {"cheap": {"temperature": 0.1}}
    assert AgentConfig(llm_profile="own", llm_profile_worker=["cheap"], llm_params=params).llm_params == params
    # a chain that merges into the inherited one is judged once it is whole
    assert AgentConfig(llm_profile="own", llm_profile_worker=["+strong"], llm_params=params).llm_params == params
    with pytest.raises(ValueError, match="cheap"):
        AgentConfig(llm_profile="own", llm_params=params)


@pytest.mark.parametrize("tiers, second_step", [({}, "own_advanced"), ({"advanced": "off"}, "own")])
async def test_a_stuck_agent_escalates_unless_advanced_is_off(answered, tiers, second_step):
    async def fails(_request_id):
        raise RuntimeError("no")

    stuck = _agent("stuck", answered, spawns=fails, llm_profile_advanced=["own_advanced"],
                   auto_escalate_on_stuck=True, escalate_error_streak=1)
    await _run(stuck, tiers)
    assert answered.models() == ["own", second_step]


async def test_a_persons_run_on_the_agents_own_profile_is_no_pick_for_its_sub_agents(answered):
    """--llm with the profile the agent runs on anyway: a continued session drops it, so the first run does too."""
    handed_down = []

    async def look(_request_id):
        handed_down.append(current_llm_tiers.get())

    for profile in ("own", "picked"):
        await _run(_agent("parent", answered, spawns=look), {"normal": {"profile": profile}, "advanced": "off"})
    assert handed_down == [{"advanced": "off"}, {"advanced": "off", "normal": {"profile": "picked"}}]


@pytest.mark.parametrize("profile, params, window", [
    ("small", None, 1000),                       # another model than its own: never more than that one has
    ("small", {"context_window": 5000}, 5000),   # typed for this run
    ("large", None, 4000),                       # the agent keeps the window small
    ("own", None, 4000),                         # its own chain: what its configuration says
])
def test_an_agents_context_window_claims_no_more_than_a_picked_model_has(answered, monkeypatch, profile, params, window):
    built = []
    monkeypatch.setattr(llm_registry, "build_client", lambda spec, ssl_verify=None, **_: built.append(spec))
    windows = {"own": 2000, "small": 1000, "large": 9000}
    config = AgentSystemConfig(llm_system=LLMSystemConfig(
        models={name: LLMModelConfig(provider="openai", model=name, api_key="fake-key", context_window=size)
                for name, size in windows.items()},
        profiles={name: LLMProfile(model_ref=name) for name in windows}, default_profile="own"))
    agent = AgentConfig(llm_profile="own", llm_params={"*": {"context_window": 4000}})
    override_for_profile(config, agent, profile, params)
    assert built[-1].context_window == window
    if params is None:  # what the context view of a session on that profile says
        shown = SimpleNamespace(system_config=config, agent_config=agent)
        assert profile_context_window(shown, profile) == window


async def test_work_that_goes_on_outside_a_run_reads_the_tiers_of_the_persons_session(tmp_path, caplog):
    """Through the real SessionManager: from a sub-agent's session up to the one a person chats in."""
    from agent_system.cli_utils.session_defaults import load_top_session_tiers
    from agent_system.services.session_manager import SessionManager

    config = AgentSystemConfig(llm_system=CONFIG.llm_system, plugins={"servers": {
        "coder": {"type": "agent", "enabled": True, "agent_config": {"llm_profile": "own"}},
        "follower": {"type": "agent", "enabled": True, "agent_config": {"llm_profile": "own",
                                                                        "inherit_parent_llm": True}}}})
    sessions = SessionManager(tmp_path)
    for session, above, agent in (("top", None, "coder"), ("sub", "top", "follower"), ("subsub", "sub", "follower"),
                                  ("off", "sub", "coder"), ("below_off", "off", "follower")):
        await sessions.create_session(user_id="ann", session_id=session, title=session, agent_name=agent,
                                      llm_profile="own", parent_session_id=above)

    async def stored(**changes):
        data = await sessions.load_session("ann", "top")
        await sessions.save_session({**data, **changes})
        return await load_top_session_tiers(sessions, "ann", "subsub", config)

    assert await stored(llm_profile_override="picked", llm_params={"thinking_level": "high"},
                        llm_tiers={"worker": {"profile": "cheap"}, "advanced": {"profile": "gone"}}) == {
        "worker": {"profile": "cheap"}, "normal": {"profile": "picked", "thinking_level": "high"}}
    # a sub-agent that keeps its own model hands the chat's on to nobody, nor does one further up
    for session in ("off", "below_off"):
        assert await load_top_session_tiers(sessions, "ann", session, config) == {"worker": {"profile": "cheap"}}
    with caplog.at_level("INFO"):
        assert await stored(llm_profile_override="own", llm_tiers={"advanced": {"profile": "gone"}}) == {}
    assert "gone" in caplog.text, "a pick that no longer holds went without a word"
    assert await load_top_session_tiers(None, "ann", "subsub", config) == {}


START = {"worker": {"profile": "cheap", "thinking_level": "low"}, "normal": {"profile": "picked"},
         "advanced": {"profile": "strong"}}


@pytest.mark.parametrize("tier, model", [("worker", ("cheap", "low")), ("normal", ("picked", None)),
                                         ("advanced", ("strong", None)), (None, ("picked", None))])
async def test_an_agent_started_with_tiers_of_its_own_runs_on_the_one_it_is_on(answered, tier, model):
    """Without inherit_parent_llm: they were chosen for this very agent (model_tiers.StartTiers)."""
    await _run(_agent("started", answered, model_tier=tier), run_tiers({"start_tiers": START}))
    assert answered == [model]


async def test_started_with_no_choice_the_agent_is_on_its_own_tier_and_chain(answered):
    await _run(_agent("started", answered, model_tier="worker", llm_profile_worker=["own_worker"]),
               run_tiers({"start_tiers": {}}))
    assert answered.models() == ["own_worker"]


async def test_a_profile_picked_for_the_run_goes_before_its_tiers(answered):
    picked = _Scripted("picked-model", answered)
    await _run(_agent("started", answered, model_tier="worker"),
               run_tiers({"profile": "picked", "start_tiers": START}), llm_override=picked,
               llm_profile_info_override="picked")
    assert answered.models() == ["picked"]


async def test_a_picked_profile_that_fails_falls_back_to_the_normal_chain_not_the_tiers(answered):
    answered.down.add("picked-model")
    await _run(_agent("started", answered, model_tier="worker", llm_profile_worker=["own_worker"]),
               run_tiers({"profile": "picked", "start_tiers": START}),
               llm_override=_Scripted("picked-model", answered, down=answered.down), llm_profile_info_override="picked")
    assert answered.models() == ["own"]


@pytest.mark.parametrize("inherits, model", [(False, "own"), (True, "cheap")])
async def test_what_a_started_agent_starts_follows_its_tiers_only_where_it_asks_to(answered, inherits, model):
    child = _agent("child", answered, model_tier="worker", inherit_parent_llm=inherits)
    await _run(_agent("started", answered, spawns=_child_run(child)), run_tiers({"start_tiers": START}))
    assert answered.models() == ["picked", model, "picked"]


def test_start_tiers_name_all_three_and_the_field_they_came_in():
    assert llm_tiers_problem(START, PROFILES, tiers=START_TIERS, name="start_tiers") is None
    problem = llm_tiers_problem({"normal": {"profile": "gone"}}, PROFILES, tiers=START_TIERS, name="start_tiers")
    assert problem == "start_tiers.normal: LLM profile 'gone' is not configured"
    assert usable_tiers({**START, "normal": {"profile": "gone"}}, PROFILES, tiers=START_TIERS) == {
        "worker": START["worker"], "advanced": START["advanced"]}


async def test_the_start_tiers_of_the_top_session_reach_work_outside_a_run(tmp_path):
    """Whole only through workflows: any other agent hands them on as a session's choice."""
    from agent_system.cli_utils.session_defaults import load_top_session_tiers
    from agent_system.services.session_manager import SessionManager

    config = AgentSystemConfig(llm_system=CONFIG.llm_system, plugins={"servers": {
        "flow": {"type": "agent", "enabled": True, "agent_config": {"llm_profile": "own", "inherit_parent_llm": True}}}})
    sessions = SessionManager(tmp_path)
    for session, above in (("top", None), ("sub", "top")):
        await sessions.create_session(user_id="ann", session_id=session, title=session, agent_name="flow",
                                      llm_profile="own", parent_session_id=above)
    await sessions.save_session({**await sessions.load_session("ann", "top"), "start_tiers": START})
    for workflows, whole in (({"top", "sub"}, True), ({"sub"}, False), (set(), False)):
        found = await load_top_session_tiers(sessions, "ann", "sub", config, lambda sid, agent: sid in workflows)
        assert found == START and isinstance(found, StartTiers) is whole, (workflows, type(found))
