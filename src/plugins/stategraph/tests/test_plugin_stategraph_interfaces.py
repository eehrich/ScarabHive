"""Interfaces, machines chosen at run time, output schemas and an agent call's tools and skills.

A machine declares ``implements: <ref>`` and the validator checks the fit (SG008); a ``machine`` activity may name
its machine with a template bound to an interface, checked when it runs (``machine_rejected``) and recorded in the
journal so a resume, a replay and a fork run the definition the run first chose; a ``type: machine`` param is checked
before any state runs; ``output_schema`` holds a machine's root final; an agent activity's ``tools`` narrow its call
and ``skills`` add skills to it. Machines run through the real loader, validator and ``RunManager``; a run finds a
chosen machine through ``machine_finder`` -- here a finder over in-memory trees, in production the service's
(tested at the end).
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

import pytest

from plugins.stategraph.tests.stategraph_testkit import (FakeBackend, Harness, activity_rows, errors, found, held,
                                                         runnable, settle, until, validate)

IFACE = """\
stategraph: 1
id: iface
params: {q: {type: string}}
output_schema: {type: object, required: [answer], properties: {answer: {type: string}}}
initial: done
states:
  done: {type: final, output: {answer: ""}}
"""


def implementor(mid: str, answer: str = "A {{ params.q }}", *, head: str = "implements: ./iface.yaml\n",
                states: str = "") -> str:
    return (f"stategraph: 1\nid: {mid}\n{head}params: {{q: {{type: string}}}}\ninitial: "
            f"{'w' if states else 'done'}\nstates:\n{states}"
            f"  done: {{type: final, output: {{answer: \"{answer}\"}}}}\n")


CALLER = """\
stategraph: 1
id: m
params: {flow: {type: string, default: impl_a, required: false}}
context: {got: null}
initial: pick
states:
  pick:
    do: {machine: "{{ params.flow }}", implements: ./iface.yaml, params: {q: hi}}
    transitions: [{target: done, effect: ctx.got = out}]
  done: {type: final, output: "{{ ctx.got }}"}
"""


def caller(text: str = CALLER, iface_q: str = "") -> dict[str, str]:
    return {"m.yaml": text, "iface.yaml": IFACE.replace("q: {type: string}", iface_q) if iface_q else IFACE}


class Finder:
    """``RunManager.machine_finder`` over in-memory machines: id -> machine text (with the interface beside it)."""

    def __init__(self, **machines: str):
        self.machines = dict(machines)
        self.asked: list[tuple[str, Optional[str]]] = []

    def __call__(self, machine_id: str, runner: Optional[str]) -> tuple[Any, Optional[str]]:
        self.asked.append((machine_id, runner))
        text = self.machines.get(machine_id)
        if text is None:
            return None, "no machine has this id"
        return runnable({f"{machine_id}.yaml": text, "iface.yaml": IFACE}, f"{machine_id}.yaml"), None


@pytest.fixture
async def harness(tmp_path):
    h = Harness(tmp_path)
    yield h
    await h.close()


async def start(harness: Harness, files: dict[str, str], finder: Optional[Finder], **kw: Any) -> tuple[Any, str]:
    manager = harness.manager()
    manager.machine_finder = finder
    run_id = await manager.start(runnable(files), **kw)
    return manager, run_id


def machine_defs(harness: Harness, run_id: str) -> list[dict[str, Any]]:
    return [row["data"] for row in harness.store.rows(run_id, kinds=("trace",)) if row["status"] == "machine_def"]


# ------------------------------------------------------------------ the validator

@pytest.mark.parametrize("case, expected", [
    ("fits", None),
    ("lacks a param", "lacks parameter 'q'"),
    ("other type", "parameter 'q' is integer"),
    ("extra required", "requires parameter 'extra'"),
    ("output lacks a key", "it lacks 'answer'"),
    ("literal of the wrong type", "answer:"),
])
def test_implements_checks_the_fit_with_the_interface(case, expected):
    text = {"fits": implementor("impl_a"),
            "lacks a param": implementor("impl_a").replace("params: {q: {type: string}}", "params: {}"),
            "other type": implementor("impl_a").replace("q: {type: string}", "q: {type: integer}"),
            "extra required": implementor("impl_a").replace("q: {type: string}}",
                                                            "q: {type: string}, extra: {type: string, required: true}}"),
            "output lacks a key": implementor("impl_a").replace("{answer: ", "{other: "),
            "literal of the wrong type": implementor("impl_a").replace('{answer: "A {{ params.q }}"}',
                                                                       "{answer: 7}")}[case]
    tree = validate({"impl_a.yaml": text, "iface.yaml": IFACE}, "impl_a.yaml")
    problems = found(tree, "SG008")
    if expected is None:
        assert not errors(tree), [p.as_dict() for p in errors(tree)]
    else:
        assert len(problems) == 1 and expected in problems[0].message, [p.as_dict() for p in tree.problems]
        assert problems[0].level == "error"


def test_an_interface_lends_no_states():
    """implements copies nothing: a machine without states of its own does not validate."""
    text = "stategraph: 1\nid: impl_a\nimplements: ./iface.yaml\nparams: {q: {type: string}}\n"
    assert errors(validate({"impl_a.yaml": text, "iface.yaml": IFACE}, "impl_a.yaml"))


def test_an_output_schema_that_is_no_schema_is_sg001():
    tree = validate({"m.yaml": implementor("m", head="output_schema: {type: nonsense}\n")})
    assert [p.path for p in found(tree, "SG001")] == ["output_schema.type"], [p.as_dict() for p in tree.problems]


def test_a_chosen_machine_is_bound_to_an_interface_its_params_fit():
    no_interface = CALLER.replace(", implements: ./iface.yaml", "")
    assert errors(validate(caller(no_interface)))
    wrong_params = validate(caller(CALLER.replace("params: {q: hi}", "params: {z: hi}"), iface_q="q: {type: string, required: true}"))
    messages = [p.message for p in found(wrong_params, "SG006")]
    assert any("no parameter 'z'" in m for m in messages) and any("requires parameter 'q'" in m for m in messages), \
        messages
    assert not errors(validate(caller()))


def test_an_import_bound_to_an_interface_must_implement_it():
    files = {"m.yaml": CALLER.replace('"{{ params.flow }}"', "sub").replace(
                 "params: {flow:", "imports: {sub: ./sub.yaml}\nparams: {flow:"),
             "iface.yaml": IFACE, "sub.yaml": implementor("sub", head="")}
    assert [p.path for p in found(validate(files), "SG008")] == ["states.pick.do.implements"]
    files["sub.yaml"] = implementor("sub")
    assert not errors(validate(files)), [p.as_dict() for p in errors(validate(files))]


def test_a_machine_param_names_its_interface():
    bare = CALLER.replace("flow: {type: string,", "flow: {type: machine,")
    assert errors(validate(caller(bare)))
    bound = bare.replace("flow: {type: machine,", "flow: {type: machine, implements: ./iface.yaml,")
    assert not errors(validate(caller(bound))), [p.as_dict() for p in errors(validate(caller(bound)))]


def test_a_tools_pattern_no_allowed_tool_matches_is_a_warning():
    files = {"m.yaml": "stategraph: 1\nid: m\ninitial: a\nstates:\n"
                       "  a:\n    do: {agent: writer, task: t, tools: [files/read, 'files/*']}\n"
                       "    transitions: [{target: done}]\n  done: {type: final}\n"}
    asked = []

    def check(what: str, name: str, extra: dict[str, Any]) -> Optional[str]:
        if what == "tool_scope":
            asked.append((name, extra["pattern"]))
            return "no such tool" if extra["pattern"] == "files/read" else None
        return None

    tree = validate(files, config_check=check)
    assert asked == [("writer", "files/read"), ("writer", "files/*")]
    assert [(p.level, p.path) for p in found(tree, "SG007")] == [("warning", "states.a.do.tools[0]")]


def test_scope_pattern_problem_reads_the_allowlist():
    from types import SimpleNamespace

    from plugins.stategraph.engine.backend_config import scope_pattern_problem

    config = SimpleNamespace(agent_config=SimpleNamespace(tools=SimpleNamespace(allowed=["files/*", "web", "notes_add"])))
    assert "reaches no server 'store'" in scope_pattern_problem("w", "store/*", config)
    assert "server's prefix" in scope_pattern_problem("w", "files/read", config)
    assert scope_pattern_problem("w", "files/files_read", config) is None
    assert scope_pattern_problem("w", "web/*", config) is None
    assert scope_pattern_problem("w", "notes/notes_add", config) is None  # allowed by the tool's name alone
    assert scope_pattern_problem("w", "read", config) is None  # a bare name: nothing to see before the servers run


# ------------------------------------------------------------------ a machine chosen at run time

async def test_a_chosen_machine_runs_in_its_own_frame_and_its_definition_is_recorded(harness):
    finder = Finder(impl_a=implementor("impl_a"))
    manager, run_id = await start(harness, caller(), finder)
    row = await settle(manager, run_id)
    assert row["status"] == "succeeded", row["error"]
    assert row["output"] == {"answer": "A hi"}
    assert [mid for mid, _ in finder.asked] == ["impl_a"]
    pick = activity_rows(harness.store, run_id)["s0"]
    assert pick["data"]["meta"].get("machine") == "impl_a", pick
    recorded = machine_defs(harness, run_id)
    assert [(d["id"], d["local"]) for d in recorded] == [("impl_a", None)]
    assert "impl_a.yaml" in recorded[0]["definition"]["files"], recorded[0]["definition"].keys()
    assert [(f["prefix"], f["machine"]) for f in harness.store.frames(run_id)] == [("s0/m/", "impl_a")]


async def test_an_empty_slot_runs_nothing_and_the_journal_says_so(harness):
    finder = Finder(impl_a=implementor("impl_a"))
    text = CALLER.replace("default: impl_a, required: false", "default: null, required: false")
    manager, run_id = await start(harness, caller(text), finder)
    row = await settle(manager, run_id)
    assert row["status"] == "succeeded", row["error"]
    assert row["output"] is None and finder.asked == []
    pick = activity_rows(harness.store, run_id)["s0"]
    assert "machine" in pick["data"]["meta"] and \
        pick["data"]["meta"]["machine"] is None, pick
    assert machine_defs(harness, run_id) == []


@pytest.mark.parametrize("case", ["unknown", "not implementing", "no finder", "not text"])
async def test_a_machine_that_cannot_run_here_is_rejected_by_id_and_reason(harness, case):
    finder = None if case == "no finder" else Finder(impl_a=implementor("impl_a"), plain=implementor("plain", head=""))
    flow = {"unknown": "nope", "not implementing": "plain", "no finder": "impl_a", "not text": None}[case]
    text = CALLER if case != "not text" else CALLER.replace('"{{ params.flow }}"', '"{{ [1] }}"')
    manager, run_id = await start(harness, caller(text), finder, params={"flow": flow} if flow else None)
    row = await settle(manager, run_id)
    assert row["status"] == "failed"
    assert row["error"]["type"] == "machine_rejected", row["error"]
    reason = {"unknown": "no machine has this id", "not implementing": "does not implement iface",
              "no finder": "finds no machines by id", "not text": "not a machine id"}[case]
    assert reason in row["error"]["message"] or reason in str(row["error"].get("data")), row["error"]
    if case != "not text":
        assert row["error"]["data"]["machine"] == flow, row["error"]
    assert machine_defs(harness, run_id) == []


IMPL_WITH_WORK = implementor("impl_a", "{{ ctx.v }}", states=(
    "  w:\n    do: {tool: work, idempotent: true}\n    transitions: [{target: done, effect: ctx.v = out}]\n")).replace(
    "initial: w", "context: {v: null}\ninitial: w")


async def test_a_resume_runs_the_recorded_definition_not_the_current_one(harness):
    finder = Finder(impl_a=IMPL_WITH_WORK)
    backend = FakeBackend()
    backend.handlers["pick/w"] = held(asyncio.Event())
    manager, run_id = await start(harness, caller(), finder, backend=backend)
    await until(lambda: backend.calls, what="the chosen machine's tool in flight")
    path = backend.calls[0]["path"]
    await manager.shutdown()
    assert harness.store.get_run(run_id)["status"] == "interrupted"

    finder.machines["impl_a"] = IMPL_WITH_WORK.replace("{{ ctx.v }}", "edited {{ ctx.v }}")
    again = harness.manager()
    again.machine_finder = finder
    await again.resume(run_id, backend=FakeBackend({path: "v1"}))
    row = await settle(again, run_id)
    assert row["status"] == "succeeded", row["error"]
    assert row["output"] == {"answer": "v1"}, "the resume ran the edited machine, not the one the run chose"
    assert [mid for mid, _ in finder.asked] == ["impl_a"], "the resume looked the machine up again"


async def test_a_fork_runs_the_recorded_definition(harness):
    finder = Finder(impl_a=implementor("impl_a"))
    manager, run_id = await start(harness, caller(), finder)
    assert (await settle(manager, run_id))["status"] == "succeeded"
    finder.machines["impl_a"] = implementor("impl_a", "edited")
    fork_id = await manager.fork(run_id, at_step=0)  # from pick on: the fork starts the chosen machine anew
    row = await settle(manager, fork_id)
    assert row["status"] == "succeeded", row["error"]
    assert row["output"] == {"answer": "A hi"}, "the fork ran the edited machine, not the one the run chose"
    assert [mid for mid, _ in finder.asked] == ["impl_a"]
    assert "s0" not in activity_rows(harness.store, fork_id) or         activity_rows(harness.store, fork_id)["s0"]["data"]["meta"]["machine"] == "impl_a"


async def test_the_same_machine_bound_to_an_interface_it_does_not_implement_is_rejected_from_the_record(harness):
    """A recorded machine is checked again on each start: the record keeps its definition, not a pass."""
    finder = Finder(impl_a=implementor("impl_a"))
    text = CALLER.replace("  done: {type: final", "  again:\n"
                          "    do: {machine: \"{{ params.flow }}\", implements: ./other.yaml, params: {}}\n"
                          "    transitions: [{target: done}]\n  done: {type: final").replace(
        "transitions: [{target: done, effect: ctx.got = out}]", "transitions: [{target: again, effect: ctx.got = out}]")
    files = {**caller(text), "other.yaml": IFACE.replace("id: iface", "id: other").replace(
        "params: {q: {type: string}}\n", "")}
    manager, run_id = await start(harness, files, finder)
    row = await settle(manager, run_id)
    assert row["status"] == "failed" and row["error"]["type"] == "machine_rejected", row["error"]
    assert "does not implement other" in row["error"]["message"]


# ------------------------------------------------------------------ type: machine params

MACHINE_PARAM = CALLER.replace("flow: {type: string,", "flow: {type: machine, implements: ./iface.yaml,")


@pytest.mark.parametrize("flow, reason", [("nope", "no machine has this id"),
                                          ("plain", "does not implement iface")])
async def test_a_machine_param_is_checked_before_any_state_runs(harness, flow, reason):
    finder = Finder(impl_a=implementor("impl_a"), plain=implementor("plain", head=""))
    manager, run_id = await start(harness, caller(MACHINE_PARAM), finder, params={"flow": flow})
    row = await settle(manager, run_id)
    assert row["status"] == "failed" and row["error"]["type"] == "params_invalid", row["error"]
    assert "m.flow" in row["error"]["message"] and reason in row["error"]["message"], row["error"]
    assert activity_rows(harness.store, run_id) == {}, "a state ran before the param was checked"


async def test_a_machine_param_that_fits_runs(harness):
    finder = Finder(impl_a=implementor("impl_a"))
    manager, run_id = await start(harness, caller(MACHINE_PARAM), finder, params={"flow": "impl_a"})
    row = await settle(manager, run_id)
    assert row["status"] == "succeeded" and row["output"] == {"answer": "A hi"}, row["error"]


# ------------------------------------------------------------------ output_schema

SCHEMA_SUB = """\
stategraph: 1
id: sub
params: {n: {type: integer}}
output_schema: {type: object, properties: {result: {type: object, properties: {count: {type: string}}}}}
initial: done
states:
  done: {type: final, output: {result: {count: "{{ params.n }}"}}}
"""


async def test_an_output_that_does_not_fit_fails_the_machine_naming_the_path(harness):
    files = {"m.yaml": "stategraph: 1\nid: m\nimports: {sub: ./sub.yaml}\ninitial: a\nstates:\n"
                       "  a:\n    do: {machine: sub, params: {n: 3}}\n    transitions: [{target: done}]\n"
                       "  done: {type: final}\n", "sub.yaml": SCHEMA_SUB}
    row = await harness.run(files)
    assert row["status"] == "failed" and row["error"]["type"] == "submachine_failed", row["error"]
    assert "result/count" in row["error"]["message"] or "result/count" in str(row["error"].get("data")), row["error"]

    row = await harness.run({"sub.yaml": SCHEMA_SUB.replace("count: {type: string}", "count: {type: integer}")},
                            root="sub.yaml", params={"n": 1})
    assert row["status"] == "succeeded", row["error"]
    row = await harness.run({"sub.yaml": SCHEMA_SUB}, root="sub.yaml", params={"n": 1})
    assert row["status"] == "failed" and row["error"]["type"] == "schema_invalid", row["error"]
    assert "result/count" in row["error"]["message"]


async def test_a_failed_final_is_not_held_to_the_output_schema(harness):
    text = SCHEMA_SUB.replace("{type: final, output:", "{type: final, status: failed, output:")
    row = await harness.run({"sub.yaml": text}, root="sub.yaml", params={"n": 1})
    assert row["status"] == "failed" and row["error"]["type"] == "final", row["error"]


# ------------------------------------------------------------------ an agent call's tools and skills

AGENT_TOOLS = """\
stategraph: 1
id: m
params: {area: {type: string, default: files}}
initial: a
states:
  a:
    do: {agent: writer, task: t, tools: ["{{ params.area }}/*"], skills: [docs/style]}
    transitions: [{target: b, effect: ctx.inst = activity.instance_id}]
  b:
    do: {agent: writer, continue: "{{ ctx.inst }}", task: again, tools: "{{ [params.area + '/' + params.area + '_read'] }}"}
    transitions: [{target: c}]
  c:
    do: {agent: writer, task: plain}
    transitions: [{target: done}]
  done: {type: final}
context: {inst: null}
"""


async def test_an_agent_activity_hands_its_tools_and_skills_rendered_to_the_backend(harness):
    backend = FakeBackend({"a": "x", "b": "y", "c": "z"})
    row = await harness.run({"m.yaml": AGENT_TOOLS}, backend=backend)
    assert row["status"] == "succeeded", row["error"]
    got = [(call["path"], call.get("tools"), call.get("skills")) for call in backend.calls]
    assert got == [("a", ["files/*"], ["docs/style"]), ("b", ["files/files_read"], None), ("c", None, None)]


async def test_tools_that_render_to_no_list_fail_the_call_before_the_agent(harness):
    backend = FakeBackend({"a": "x"})
    text = AGENT_TOOLS.replace('tools: ["{{ params.area }}/*"]', 'tools: "{{ params.area }}"')
    row = await harness.run({"m.yaml": text}, backend=backend)
    assert row["status"] == "failed" and row["error"]["type"] == "config", row["error"]
    assert "a.tools" in row["error"]["message"] and backend.calls == []


async def test_the_backend_narrows_the_instance_and_a_continue_narrows_further(harness, tmp_path):
    from plugins.stategraph.tests.stategraph_testkit import AgentHost, FakeAgent
    from plugins.stategraph.tests.test_plugin_stategraph_agents import backend_for

    writer = FakeAgent("writer")
    writer._run_skills = lambda refs: [ref.partition("/")[2] or ref for ref in refs]
    host = AgentHost(tmp_path / "sessions", writer)
    manager = harness.manager()
    run_id = await manager.start(runnable({"m.yaml": AGENT_TOOLS.replace(
        "  c:\n", "  c2:\n").replace("transitions: [{target: c}]", "transitions: [{target: c3}]").replace(
        "  c2:\n    do: {agent: writer, task: plain}", "  c3:\n    do: {agent: writer, continue: \"{{ ctx.inst }}\", "
        "task: third, skills: [docs/more]}")}), backend_factory=backend_for(host))
    row = await settle(manager, run_id)
    assert row["status"] == "succeeded", row["error"]
    assert [call["tool_scope"] for call in writer.calls] == [
        [["files/*"]], [["files/*"], ["files/files_read"]], [["files/*"]]]
    assert [call["skills"] for call in writer.calls] == [["style"], ["style"], ["style", "more"]]


async def test_an_unknown_skill_fails_the_call_naming_it(harness, tmp_path):
    from plugins.stategraph.tests.stategraph_testkit import AgentHost, FakeAgent
    from plugins.stategraph.tests.test_plugin_stategraph_agents import backend_for

    def known(refs: list[str]) -> list[str]:
        for ref in refs:
            if ref != "docs/style":
                raise ValueError(f"skill {ref!r} is not installed")
        return ["style"]

    writer = FakeAgent("writer")
    writer._run_skills = known
    host = AgentHost(tmp_path / "sessions", writer)
    manager = harness.manager()
    text = AGENT_TOOLS.replace("skills: [docs/style]", "skills: [docs/gone]")
    run_id = await manager.start(runnable({"m.yaml": text}), backend_factory=backend_for(host))
    row = await settle(manager, run_id)
    assert row["status"] == "failed" and "docs/gone" in row["error"]["message"], row["error"]
    assert writer.calls == []


@pytest.mark.parametrize("workflow, refused", [({"caller": "coder"}, True), ({}, False)])
def test_a_workflow_a_model_wrote_hands_out_no_skill_only_the_user_starts(tmp_path, workflow, refused):
    from types import SimpleNamespace

    from agent_system.config.models import AgentSystemConfig
    from plugins.stategraph.engine.backend import ActivityError, ScarabHiveBackend

    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "SKILL.md").write_text(
        "---\nname: mine\ndescription: d\ndisable-model-invocation: true\n---\nBODY", encoding="utf-8")
    backend = SimpleNamespace(workflow=workflow, system_config=AgentSystemConfig(
        skills={"skill_dirs": [str(tmp_path)]}))
    agent = SimpleNamespace(name="writer", _run_skills=list)
    if refused:
        with pytest.raises(ActivityError, match="'mine' is only started by the user"):
            ScarabHiveBackend._skills(backend, agent, ["mine"])
    else:  # a machine an operator wrote and saved
        assert ScarabHiveBackend._skills(backend, agent, ["mine"]) == ["mine"]


# ------------------------------------------------------------------ the service finds the machine

async def test_the_service_finds_a_chosen_machine_by_id_and_says_why_not(tmp_path):
    from agent_system.config.models import AgentSystemConfig
    from plugins.stategraph.server import StateGraphServer
    from plugins.stategraph.tests.stategraph_testkit import tool_config

    server = StateGraphServer("stategraph", AgentSystemConfig(), tool_config(tmp_path))
    try:
        machines = tmp_path / "machines"
        (machines / "iface.yaml").write_text(IFACE, encoding="utf-8")
        (machines / "impl_a.yaml").write_text(implementor("impl_a"), encoding="utf-8")
        (machines / "broken.yaml").write_text(implementor("broken").replace("initial: done", "initial: gone"),
                                              encoding="utf-8")
        (machines / "m.yaml").write_text(CALLER, encoding="utf-8")
        service = server.service
        tree, why = service.find_chosen_machine("impl_a", None)
        assert why is None and tree.root.endswith("impl_a.yaml"), why
        assert service.find_chosen_machine("nope", None) == (None, "no machine has this id")
        assert "error" in service.find_chosen_machine("broken", None)[1]
        assert "has no machine 'x'" in service.find_chosen_machine("impl_a.x", None)[1]
        assert service.find_chosen_machine("../etc", None)[0] is None

        started = await service.start_run("m")
        row = await settle(server.run_manager, started["run_id"])
        assert row["status"] == "succeeded" and row["output"] == {"answer": "A hi"}, row["error"]
    finally:
        await server.stop_plugin()


# ------------------------------------------------------------------ review round: what a chosen machine reaches

WAITER = implementor("impl_a", states="  w:\n    transitions: [{trigger: go, target: done}]\n").replace(
    "initial: w", "events: {go: {}}\ninitial: w")


async def test_an_event_only_the_chosen_machine_declares_reaches_it_before_and_after_a_resume(harness):
    finder = Finder(impl_a=WAITER)
    manager, run_id = await start(harness, caller(), finder)
    await until(lambda: harness.store.get_run(run_id)["status"] == "waiting", what="the chosen machine's wait")
    manager.set_points(run_id, breakpoints=["w"])  # a state of the chosen machine: the live run knows it
    manager.set_points(run_id, breakpoints=[])
    await manager.shutdown()

    again = harness.manager()
    again.machine_finder = finder
    again.set_points(run_id, breakpoints=["w"])  # the stopped run knows it from its machine_def row
    again.set_points(run_id, breakpoints=[])
    await again.resume(run_id)
    await until(lambda: harness.store.get_run(run_id)["status"] == "waiting", what="the wait after the resume")
    sent = again.send_event(run_id, "go")
    assert sent["accepted"], sent
    row = await settle(again, run_id)
    assert row["status"] == "succeeded" and row["output"] == {"answer": "A hi"}, row["error"]


def test_the_wait_question_describes_the_chosen_machine_s_events(harness):
    from plugins.stategraph.wait_questions import declared

    described = WAITER.replace("events: {go: {}}", "events: {go: {description: say go}}")
    store = harness.store
    store.create_run("r1", "m", runnable(caller()).snapshot())
    store.record("r1", "trace", "machine_def:impl_a", status="machine_def",
                 data={"id": "impl_a", "local": None,
                       "definition": runnable({"impl_a.yaml": described, "iface.yaml": IFACE},
                                              "impl_a.yaml").snapshot()})
    events, _ = declared(store.get_run("r1"), [("impl_a", "w")], store)
    assert events["impl_a"]["go"]["description"] == "say go", events


async def test_tools_or_skills_for_a_machine_behind_an_agent_name_are_a_config_error(harness, tmp_path):
    from plugins.stategraph.facade import MachineAgent
    from plugins.stategraph.tests.stategraph_testkit import AgentHost
    from plugins.stategraph.tests.test_plugin_stategraph_agents import backend_for

    class Facade(MachineAgent):
        def __init__(self) -> None:  # the facade as the registry holds it, without its plugin
            self.name, self._session_tracker = "flow", object()

    host = AgentHost(tmp_path / "sessions", Facade())
    for grant in ("tools: ['files/*']", "skills: [docs/style]"):
        manager = harness.manager()
        text = ("stategraph: 1\nid: m\ninitial: a\nstates:\n  a:\n"
                f"    do: {{agent: flow, task: t, {grant}}}\n    transitions: [{{target: done}}]\n  done: {{type: final}}\n")
        run_id = await manager.start(runnable({"m.yaml": text}), backend_factory=backend_for(host))
        row = await settle(manager, run_id)
        assert row["status"] == "failed" and row["error"]["type"] == "config", row["error"]
        assert "is a machine" in row["error"]["message"], row["error"]


async def test_a_run_started_inside_a_scoped_agent_run_drops_its_scope_and_skills_but_keeps_its_bindings(harness):
    from agent_system.core.request_context import current_run_skills, current_tool_bindings, current_tool_scope

    seen = []
    backend = FakeBackend({"a": lambda call: seen.append(
        (current_tool_scope.get(), current_tool_bindings.get(), current_run_skills.get())) or "x"})
    held_vars = [(var, var.set(value)) for var, value in ((current_tool_scope, (("stategraph/*",),)),
                                                          (current_tool_bindings, {"x": {"y": 1}}),
                                                          (current_run_skills, ("docs",)))]
    try:
        row = await harness.run({"m.yaml": "stategraph: 1\nid: m\ninitial: a\nstates:\n  a:\n    do: {tool: work}\n"
                                           "    transitions: [{target: done}]\n  done: {type: final}\n"},
                                backend=backend)
    finally:
        for var, token in reversed(held_vars):
            var.reset(token)
    assert row["status"] == "succeeded", row["error"]
    assert seen == [(None, {"x": {"y": 1}}, None)], seen


def test_data_shaped_like_a_chosen_machine_is_no_interface_ref():
    text = ("stategraph: 1\nid: m\ninitial: a\nstates:\n  a:\n"
            "    do: {tool: work, args: {machine: impl_a, implements: nowhere}}\n    transitions: [{target: done}]\n"
            "  done: {type: final, output: {machine: impl_a, implements: nowhere_either}}\n")
    tree = validate({"m.yaml": text})
    assert not found(tree, "SG006"), [p.as_dict() for p in tree.problems]


def test_an_interface_ref_is_found_in_a_branch_and_a_map():
    nested = CALLER.replace(
        '    do: {machine: "{{ params.flow }}", implements: ./iface.yaml, params: {q: hi}}',
        '    do:\n      parallel:\n        one: {machine: "{{ params.flow }}", implements: ./gone.yaml, params: {q: hi}}\n'
        '        two:\n          map: [1]\n          each: {machine: "{{ params.flow }}", implements: ./gone2.yaml, '
        'params: {q: hi}}')
    paths = sorted(p.path for p in found(validate(caller(nested)), "SG006") if "implements" in p.message)
    assert paths == ["states.pick.do.parallel.one.implements", "states.pick.do.parallel.two.each.implements"], paths


def test_a_bare_wildcard_in_the_allowlist_reaches_every_server():
    from types import SimpleNamespace

    from plugins.stategraph.engine.backend_config import scope_pattern_problem

    config = SimpleNamespace(agent_config=SimpleNamespace(tools=SimpleNamespace(allowed=["*_read"])))
    assert scope_pattern_problem("w", "files/files_read", config) is None


ENDED_IMPL = implementor("impl_a", states="  w:\n    transitions: [{target: x}]\n  x:\n    transitions: [{target: done}]\n"
                         ).replace("initial: w", "events: {poke: {}}\ninitial: w")
HOLDS_AFTER = CALLER.replace("events: {}", "").replace("context: {got: null}", "events: {again: {}}\ncontext: {got: null}"
                                                     ).replace("transitions: [{target: done, effect: ctx.got = out}]",
                                                               "transitions: [{target: hold, effect: ctx.got = out}]"
                                                               ).replace("  done: {type: final, output: \"{{ ctx.got }}\"}\n",
                                                                         "  hold:\n    transitions: [{trigger: again, target: pick}]\n")


async def test_a_chosen_machine_that_ended_before_a_resume_is_still_known_to_the_run(harness):
    finder = Finder(impl_a=ENDED_IMPL)
    manager, run_id = await start(harness, caller(HOLDS_AFTER), finder)
    await until(lambda: harness.store.get_run(run_id)["status"] == "waiting", what="hold")
    await manager.shutdown()

    again = harness.manager()
    again.machine_finder = finder
    await again.resume(run_id)  # pick is replayed from the journal: the chosen machine does not start again
    await until(lambda: harness.store.get_run(run_id)["status"] == "waiting", what="hold after the resume")
    again.set_points(run_id, breakpoints=["x"])  # a state only the chosen machine has
    again.set_points(run_id, breakpoints=[])
    sent = again.send_event(run_id, "poke")
    assert sent["accepted"] and sent["queued"], sent  # declared by a machine of the run, taken by no frame now
    assert [mid for mid, _ in finder.asked] == ["impl_a"], "the run looked the machine up again"


def test_an_interface_ref_in_a_resource_is_loaded():
    text = CALLER.replace("context: {got: null}", "context: {got: null}\nresources:\n  r:\n"
                          "    open: {machine: \"{{ params.flow }}\", implements: ./gone.yaml, params: {q: hi}}")
    assert [p.path for p in found(validate(caller(text)), "SG006") if "gone" in p.message] == \
        ["resources.r.open.implements"]


async def test_a_record_that_no_longer_loads_leaves_a_stopped_run_s_named_points_checked(harness):
    from plugins.stategraph.engine.debugger import UnknownState

    finder = Finder(impl_a=WAITER)
    manager, run_id = await start(harness, caller(), finder)
    await until(lambda: harness.store.get_run(run_id)["status"] == "waiting", what="the chosen machine's wait")
    await manager.shutdown()
    harness.store.record(run_id, "trace", "machine_def:broken", status="machine_def",
                         data={"id": "broken", "local": None, "definition": {"files": {"x.yaml": ":"}}})
    again = harness.manager()
    again.set_points(run_id, breakpoints=["anything"])  # may name a state of the broken record: kept unchecked
    with pytest.raises(UnknownState):
        again.set_points(run_id, breakpoints=[{"state": "nowhere", "machine": "m"}])
