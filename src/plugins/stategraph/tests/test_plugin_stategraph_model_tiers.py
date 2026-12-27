"""The models of a workflow's agents by tier: a step's ``model_tier``, a parameter of ``type: llm_profile``, and the
tiers a panel started the workflow with (agent_system.llm.model_tiers.StartTiers), which hold for every step."""
from __future__ import annotations

import textwrap

import pytest

from agent_system.llm.model_tiers import StartTiers, current_llm_tiers
from plugins.stategraph.engine.backend import ScarabHiveBackend
from plugins.stategraph.tests.stategraph_testkit import (
    FASTAPI_PY314, AgentHost, FakeAgent, FakeBackend, Harness, errors, runnable, settle, tool_config, until, validate)

pytestmark = pytest.mark.filterwarnings(FASTAPI_PY314)

DECIDE = "decide: choice, by: writer, question: Ready?, criteria: {yes: it is, no: it is not}, input: text"


def machine(step: str, head: str = "") -> dict[str, str]:
    return {"m.yaml": f"stategraph: 1\nid: m\n{textwrap.dedent(head)}initial: a\nstates:\n"
                      f"  a:\n    do: {{{step}}}\n    transitions: [{{target: done}}]\n  done: {{type: final}}\n"}


PROFILE_PARAM = 'params: {llm: {type: llm_profile}}\n'
BY_PARAM = 'agent: writer, task: t, llm_profile: "{{ params.llm }}"'


@pytest.fixture
async def harness(tmp_path):
    made = Harness(tmp_path)
    yield made
    await made.close()


# ------------------------------------------------------------------ a step's tier

@pytest.mark.parametrize("step", ["agent: writer, task: t", DECIDE])
@pytest.mark.parametrize("asked, passed", [("model_tier: worker", {"model_tier": "worker"}),
                                           ("model_tier: normal", {"model_tier": "normal"}),
                                           ("model_tier: advanced", {"advanced": True}),
                                           ("advanced: true", {"advanced": True}),
                                           ("advanced: true, model_tier: advanced", {"advanced": True}),
                                           ("timeout: 5m", {})])
async def test_a_steps_tier_reaches_the_backend_only_when_it_names_one(harness, step, asked, passed):
    backend = FakeBackend({"a": '{"decision": "yes"}'})
    row = await harness.run(machine(f"{step}, {asked}"), backend=backend)
    assert row["status"] == "succeeded", row["error"]
    assert [{key: call[key] for key in ("model_tier", "advanced") if key in call} for call in backend.calls] == [passed]


@pytest.mark.parametrize("step, why", [
    ("agent: writer, task: t, advanced: true, model_tier: worker", "each names the tier"),
    (f"{DECIDE}, advanced: true, model_tier: normal", "each names the tier"),
    ("agent: writer, task: t, llm_profile: cheap, model_tier: worker", "llm_profile or model_tier"),
    ("agent: writer, task: t, model_tier: expert", "worker"),
    ("decide: noul, question: Ready?, input: text, model_tier: worker", "only with by:")])
def test_a_step_names_one_tier(step, why):
    problems = errors(validate(machine(step)))
    assert problems and any(why in problem.message for problem in problems), problems


def _real(tmp_path, *agents):
    host = AgentHost(tmp_path / "sessions", *agents)
    return host, lambda run_id: ScarabHiveBackend(runner=host, system_config=None, session_id=f"sg_{run_id}",
                                                  user_id="ann")


async def _run(harness, files, factory, **start):
    manager = harness.manager()
    run_id = await manager.start(runnable(files), backend_factory=factory, **start)
    row = await settle(manager, run_id)
    assert row["status"] == "succeeded", row["error"]
    return row


async def test_the_steps_tier_goes_before_the_agents_own_in_feedback_rounds_too(harness, tmp_path, monkeypatch):
    from agent_system.llm import factory as llm_factory

    built = []
    monkeypatch.setattr(llm_factory, "override_for_profile", lambda config, agent_config, profile, params: (
        built.append(profile) or (f"client-{profile}", profile)))
    writer = FakeAgent("writer", lambda call: '{"ok": true}' if len(writer.calls) > 1 else "not json")
    writer.agent_config.model_tier, writer.agent_config.worker_llm_profile = "normal", "small"
    host, backend = _real(tmp_path, writer)
    await _run(harness, machine("agent: writer, task: t, model_tier: worker, schema: {type: object}"), backend)
    assert [call["model_tier"] for call in writer.calls] == ["worker", "worker"]
    # with llm_params the backend builds the client itself: on the step's tier as well
    await _run(harness, machine("agent: writer, task: t, model_tier: worker, llm_params: {service_tier: flex}"), backend)
    assert built == ["small"]


async def test_a_deciding_agents_tier_holds_in_its_feedback_rounds(harness):
    answers = iter(["not json", '{"decision": "yes"}'])
    backend = FakeBackend({"a": lambda call: next(answers)})
    row = await harness.run(machine(f"{DECIDE}, model_tier: worker"), backend=backend)
    assert row["status"] == "succeeded", row["error"]
    assert [(call["kind"], call.get("model_tier")) for call in backend.calls] == [
        ("agent_create", "worker"), ("agent_continue", "worker")]


async def test_a_continue_without_a_tier_is_on_the_agents_own_again(harness, tmp_path):
    """The tier is the call's: unlike a tool scope it is not kept with the instance."""
    writer = FakeAgent("writer")
    writer.agent_config.model_tier = "normal"
    _, backend = _real(tmp_path, writer)
    files = {"m.yaml": """
stategraph: 1
id: m
context: {inst: null}
initial: a
states:
  a:
    do: {agent: writer, task: t, model_tier: worker}
    transitions: [{target: b, effect: "ctx.inst = activity.instance_id"}]
  b:
    do: {agent: writer, continue: "{{ ctx.inst }}", task: t}
    transitions: [{target: done}]
  done: {type: final}
"""}
    await _run(harness, files, backend)
    assert [call["model_tier"] for call in writer.calls] == ["worker", "normal"]


# ------------------------------------------------------------------ a parameter that is an LLM profile

def test_a_profile_parameter_needs_no_enum_and_its_default_is_checked():
    def configured(what, name, extra):
        return f"LLM profile {name!r} is not configured" if (what, name) == ("llm_profile", "gone") else None

    def problems(head, step=BY_PARAM):
        return [(p.code, p.message) for p in errors(validate(machine(step, head), config_check=configured))]

    for fine in ("{type: llm_profile}", "{type: llm_profile, default: ''}", "{type: llm_profile, default: cheap}",
                 "{type: llm_profile, required: true}", "{type: llm_profile, enum: ['', cheap]}"):
        assert problems(f"params: {{llm: {fine}}}\n") == [], fine
    assert problems("params: {llm: {type: llm_profile, default: gone}}\n") == [
        ("SG007", "LLM profile 'gone' is not configured")]
    assert problems("params: {llm: {type: llm_profile, default: 3}}\n"), "a number is no profile's name"
    # an agent's name still needs its enum: the check has to see every agent a step may run
    found = problems(PROFILE_PARAM, 'agent: "{{ params.llm }}", task: t')
    assert [code for code, _ in found] == ["SG005"] and "llm_profile" not in found[0][1].split("enum")[1], found


@pytest.mark.parametrize("params", [{}, {"llm": ""}, {"llm": None}])
async def test_an_empty_profile_parameter_leaves_the_step_its_tier(harness, params):
    backend = FakeBackend({"a": "done"})
    row = await harness.run(machine(f"{BY_PARAM}, model_tier: worker", PROFILE_PARAM), backend=backend, params=params)
    assert row["status"] == "succeeded", row["error"]
    assert "llm_profile" not in backend.calls[0] and backend.calls[0]["model_tier"] == "worker", backend.calls


async def test_a_chosen_profile_goes_before_the_steps_tier(harness):
    backend = FakeBackend({"a": "done"})
    await harness.run(machine(f"{BY_PARAM}, model_tier: advanced", PROFILE_PARAM), backend=backend,
                      params={"llm": "cheap"})
    call = backend.calls[0]
    assert call["llm_profile"] == "cheap" and "model_tier" not in call and "advanced" not in call, call


def _server(tmp_path, files):
    from agent_system.config.models import AgentSystemConfig, LLMModelConfig, LLMProfile, LLMSystemConfig
    from plugins.stategraph.server import StateGraphServer

    system = AgentSystemConfig(llm_system=LLMSystemConfig(
        models={"cheap": LLMModelConfig(provider="openai", model="m", api_key="fake")},
        profiles={"cheap": LLMProfile(model_ref="cheap")}, default_profile="cheap"), plugins={"servers": {
            "flow": {"type": "stategraph_machine", "enabled": True, "machine": "m", "agent_config": {}},
            "chatter": {"type": "agent", "enabled": True, "agent_config": {}}}})
    server = StateGraphServer("stategraph", system, tool_config(tmp_path))
    for name, text in files.items():
        (tmp_path / "machines" / name).write_text(text, encoding="utf-8")
    return server


WAITS = """
stategraph: 1
id: m
params: {llm: {type: llm_profile}, sub: {type: boolean, default: false}}
machines:
  inner:
    params: {llm: {type: llm_profile}}
    initial: x
    states: {x: {type: final}}
initial: a
states:
  a:
    transitions:
      - {target: b, guard: "params.sub"}
      - {target: hold}
  b:
    do: {machine: inner, params: {llm: "gone"}}
    transitions: [{target: hold}]
  hold:
    transitions: [{trigger: go, target: done}]
  done: {type: final}
events: {go: {}}
"""


async def test_a_run_starts_only_with_a_profile_the_running_configuration_has(tmp_path):
    """Asked as the run starts, of the server's configuration: a profile added since the machine was saved counts."""
    from plugins.stategraph.service_base import ServiceError

    server = _server(tmp_path, {"m.yaml": WAITS})
    try:
        with pytest.raises(ServiceError) as refused:
            await server.service.start_run("m", {"llm": "later"})
        assert refused.value.status == 422
        assert "m.llm: LLM profile 'later' is not configured (known: cheap)" in str(refused.value)
        assert server.run_store.list_runs() == [], "a refused start left a run"

        profiles = server.system_config.llm_system.profiles
        profiles["later"] = profiles["cheap"]
        run_id = (await server.service.start_run("m", {"llm": "later"}))["run_id"]
        with pytest.raises(ServiceError, match="'gone' is not configured"):
            server.service._check_param(run_id, "llm", "gone")
        server.service._check_param(run_id, "llm", "")
        assert server.service.get_machine("m")["llm_profiles"] == ["cheap", "later"], "what the start form offers"

        # what a machine hands its submachine is checked as that one starts
        failed = (await server.service.start_run("m", {"sub": True}))["run_id"]
        row = await settle(server.run_manager, failed)
        assert row["status"] == "failed" and "inner.llm: LLM profile 'gone'" in str(row["error"]), row["error"]
    finally:
        await server.stop_plugin()


# ------------------------------------------------------------------ the tiers a panel started it with

async def test_the_tiers_a_workflow_was_started_with_hold_for_its_steps(tmp_path):
    """Through the machine agent: whole, so that a step's agent follows them without inherit_parent_llm."""
    from agent_system.config.models import AgentConfig, ToolServerConfig
    from agent_system.tools.base import ToolServerRegistry
    from plugins.stategraph.facade import MachineAgent

    server = _server(tmp_path, {
        "m.yaml": machine("call: tiers, args: {}")["m.yaml"].replace(
            "transitions: [{target: done}]", "transitions: [{target: done, effect: 'ctx.seen = out'}]").replace(
            "initial:", "python: m.py\nparams: {task: {type: string}}\ncontext: {seen: null}\ninitial:").replace("{type: final}", "{type: final, output: '{{ ctx.seen }}'}"),
        "m.py": "from agent_system.llm.model_tiers import current_llm_tiers\n\n\n"
                "def tiers():\n    found = current_llm_tiers.get()\n    return [type(found).__name__, dict(found)]\n"})
    registry = ToolServerRegistry()
    registry.register("stategraph", server)
    # the machine agent's own profile is the tier's choice here: chosen for the steps, not dropped as the chat's own is
    chosen = StartTiers({"normal": {"profile": "cheap"}, "worker": {"profile": "cheap"}})
    agent = MachineAgent("flow", server.system_config, ToolServerConfig(
        type="stategraph_machine", enabled=True, machine="m", agent_config=AgentConfig(llm_profile="cheap")), registry)
    try:
        events = [event async for event in agent.run_events("go", request_id="r", session_id="s", llm_tiers=chosen)]
        assert server.run_store.list_runs() and server.run_store.list_runs()[0]["status"] == "succeeded", events
        run = server.run_store.get_run(server.run_store.list_runs()[0]["id"])
        assert run["output"] == ["StartTiers", dict(chosen)]
        assert current_llm_tiers.get() is None
    finally:
        await server.stop_plugin()


@pytest.mark.parametrize("tiers, profile", [(StartTiers({"worker": {"profile": "cheap"}}), "cheap"),
                                            ({"worker": {"profile": "cheap"}}, "normal")])
async def test_a_step_on_params_of_its_own_takes_the_started_tiers_model(harness, tmp_path, monkeypatch, tiers, profile):
    from agent_system.llm import factory as llm_factory

    built = []
    monkeypatch.setattr(llm_factory, "override_for_profile", lambda config, agent_config, name, params: (
        built.append(name) or (f"client-{name}", name)))
    writer = FakeAgent("writer")
    writer.agent_config.model_tier = "worker"   # and no inherit_parent_llm
    _, backend = _real(tmp_path, writer)
    before = current_llm_tiers.set(tiers)
    try:
        await _run(harness, machine("agent: writer, task: t, llm_params: {service_tier: flex}"), backend)
    finally:
        current_llm_tiers.reset(before)
    assert built == [profile]


@pytest.mark.parametrize("above, kind", [("flow", StartTiers), ("chatter", dict)])
async def test_a_run_resumed_outside_a_turn_reads_the_tiers_its_workflow_was_started_with(tmp_path, monkeypatch, above,
                                                                                         kind):
    """After a restart, from the panel. Below an ordinary agent they are a session's choice like any other."""
    server = _server(tmp_path, {"m.yaml": WAITS})
    host = AgentHost(tmp_path / "sessions")
    monkeypatch.setattr(server, "resolve_runner", lambda name=None: host)
    started = {"worker": {"profile": "cheap"}}
    try:
        await host.sessions.create_session(user_id="ann", session_id="top", title="t", agent_name=above,
                                           llm_profile="normal")  # the agent's own: no pick
        await host.sessions.save_session({**await host.sessions.load_session("ann", "top"), "start_tiers": started})
        run_id = (await server.service.start_run("m", user_id="ann", caller_session="top"))["run_id"]
        await until(lambda: server.run_manager.live[run_id].ctx.status == "waiting", what="the wait")
        await server.run_manager.shutdown()  # the process stops
        server.run_manager._stopping = False
        await server.service.control_run(run_id, "resume", user_id="ann")
        tiers = server.run_manager.live[run_id].ctx.llm_tiers
        assert tiers == started and type(tiers) is kind
    finally:
        await server.stop_plugin()
