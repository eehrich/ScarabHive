"""The agent facade (design §10): a machine addressed as an agent.

The machines here use call activities and pure states only, so the StateGraphServer needs no
runner agent; everything else is real -- the server, its service and RunManager, the
MachineAgent's run_events, the SubAgentManagerServer and AgentCaller's checks, and a caller's own
record_id extraction on the answer text.
"""

from __future__ import annotations

import asyncio
import json
from functools import partial
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from plugins.stategraph.tests.stategraph_testkit import FASTAPI_PY314, tool_config, until

pytestmark = pytest.mark.filterwarnings(FASTAPI_PY314)

RECORD = """\
stategraph: 1
id: m
python: m.py
params: {task: {type: string, required: true}}
context: {record: null}
finally: {call: note_end, args: {reason: "{{ ending.reason }}"}}
initial: design
states:
  design:
    do: {call: design, args: {task: "{{ params.task }}"}}
    transitions:
      - target: gate
        effect: ctx.record = out
  gate:
    transitions:
      - {target: hold, guard: "'hold' in params.task"}
      - {target: broken, guard: "'fail' in params.task"}
      - {target: done, guard: else}
  hold:
    transitions: [{trigger: go, target: done}]
  broken: {type: final, status: failed}
  done: {type: final, output: "{{ ctx.record }}"}
events: {go: {}}
"""

COMPANION = """\
ENDINGS = []


def design(task):
    return {"record_id": 812, "title": task.split("|")[0]}


def note_end(reason):
    ENDINGS.append(reason)
    return reason
"""


class Env:
    """A StateGraphServer with machine m, a registry, and the facade agent over it."""

    def __init__(self, tmp_path, **config: Any):
        from agent_system.config.models import AgentConfig, AgentSystemConfig, ToolServerConfig
        from agent_system.tools.base import ToolServerRegistry
        from plugins.stategraph.facade import MachineAgent
        from plugins.stategraph.server import StateGraphServer

        self.server = StateGraphServer("stategraph", AgentSystemConfig(), tool_config(tmp_path))
        (tmp_path / "machines" / "m.yaml").write_text(RECORD, encoding="utf-8")
        (tmp_path / "machines" / "m.py").write_text(COMPANION, encoding="utf-8")
        self.registry = ToolServerRegistry()
        self.registry.register("stategraph", self.server)
        settings = {"machine": "m", "promote": ["record_id"], **config}
        self.agent = MachineAgent("record_machine", AgentSystemConfig(), ToolServerConfig(
            type="stategraph_machine", enabled=True, agent_config=AgentConfig(llm_profile="normal"), **settings),
            self.registry)

    async def ask(self, task: str, request_id: str = "req1", session_id: str = "sess1") -> list[dict[str, Any]]:
        return [event async for event in self.agent.run_events(task, request_id=request_id, session_id=session_id)]

    def runs(self) -> list[dict[str, Any]]:
        return self.server.run_store.list_runs()

    def fresh_agent(self, **config: Any) -> Any:
        """Another process's agent: same server and runs.db, nothing in memory from this one."""
        from agent_system.config.models import AgentConfig, AgentSystemConfig, ToolServerConfig
        from plugins.stategraph.facade import MachineAgent

        settings = {"machine": "m", "promote": ["record_id"], **config}
        return MachineAgent("record_machine", AgentSystemConfig(), ToolServerConfig(
            type="stategraph_machine", enabled=True, agent_config=AgentConfig(llm_profile="normal"), **settings),
            self.registry)

    async def close(self) -> None:
        await self.server.stop_plugin()


@pytest.fixture
async def env(tmp_path):
    made = Env(tmp_path)
    yield made
    await made.close()


def final_of(events: list[dict[str, Any]]) -> dict[str, Any]:
    kinds = [event["type"] for event in events if event["type"] != "status"]
    assert kinds[0] == "start" and kinds[-1] == "end", kinds
    return events[[e["type"] for e in events].index(kinds[-2])]


# ------------------------------------------------------------------ the answer and a caller's contract

async def test_the_answer_is_the_output_as_json_and_a_caller_finds_the_record_id(env):
    answer = final_of(await env.ask("Quarterly|a report"))

    assert answer["type"] == "final", answer
    assert json.loads(answer["summary"]) == {"record_id": 812, "title": "Quarterly"}
    assert answer["record_id"] == 812, "promoted onto the final event for a job queue"
    assert answer["run_id"].startswith("req1_sg"), "cost, status and cancel stay under the caller's request id"


async def test_a_failed_run_is_an_error_event_never_a_final(env):
    answer = final_of(await env.ask("fail please"))

    assert answer["type"] == "error", answer
    assert answer["run_id"] in answer["message"] and "failed in broken" in answer["message"]


async def test_the_same_request_again_answers_the_succeeded_run_without_a_second_one(env):
    first = final_of(await env.ask("Quarterly", request_id="job-7", session_id="s1"))
    again = final_of(await env.ask("Quarterly", request_id="job-7", session_id="s2"))

    assert again["summary"] == first["summary"] and again["run_id"] == first["run_id"]
    assert len(env.runs()) == 1


async def test_a_continue_answers_the_stored_output_and_starts_nothing(env):
    first = final_of(await env.ask("Quarterly", request_id="r1", session_id="s1"))
    follow = final_of(await env.ask("Wie lautet die record_id? Antworte NUR mit: record_id=<ZAHL>",
                                    request_id="r2", session_id="s1"))

    assert follow["summary"] == first["summary"], follow
    assert len(env.runs()) == 1


async def test_a_continue_of_an_interrupted_run_resumes_it(env):
    task = asyncio.ensure_future(env.ask("hold on", request_id="r1", session_id="s1"))
    await until(lambda: any(r["status"] == "waiting" for r in env.runs()), what="the run waits")
    run_id = env.runs()[0]["id"]
    task.cancel()  # the client went away: the run stays
    await asyncio.gather(task, return_exceptions=True)
    await env.server.run_manager.shutdown()  # the process stops
    env.server.run_manager._stopping = False
    assert env.server.run_store.get_run(run_id)["status"] == "interrupted"

    follow = asyncio.ensure_future(env.ask("again", request_id="r2", session_id="s1"))
    await until(lambda: run_id in env.server.run_manager.live
                and env.server.run_manager.live[run_id].ctx.status == "waiting", what="the resumed wait")
    env.server.service.send_event(run_id, "go")
    answer = final_of(await follow)

    assert answer["type"] == "final" and answer["run_id"] == run_id, answer
    assert len(env.runs()) == 1


# ------------------------------------------------------------------ cancel and the process

async def test_a_cancel_of_the_request_terminates_the_run_and_its_finally_runs(env):
    from agent_system.core.cancellation import get_cancellation_manager

    task = asyncio.ensure_future(env.ask("hold on", request_id="job-9_sub_ab12", session_id="s1"))
    await until(lambda: any(r["status"] == "waiting" for r in env.runs()), what="the run waits")
    run_id = env.runs()[0]["id"]

    get_cancellation_manager().cancel_request("job-9")  # the job above the machine is cancelled
    answer = final_of(await asyncio.wait_for(task, 10))

    assert answer["type"] == "cancelled", answer
    row = env.server.run_store.get_run(run_id)
    assert row["status"] == "cancelled"
    finals = [r for r in env.server.run_store.rows(run_id, kinds=("activity",)) if r["key"] == "end.cancelled.finally"]
    assert [r["data"]["out"] for r in finals] == ["cancelled"], "the machine's finally ran"


async def test_a_shutdown_cancel_interrupts_the_run_and_the_answer_names_it(env):
    """The process stops and cancels every token with SHUTDOWN: the run is interrupted (the next dispatch resumes
    it), not terminated, and the answer says why -- a job queue resumes the job instead of booking a failure."""
    from agent_system.core.cancellation import SHUTDOWN, get_cancellation_manager

    task = asyncio.ensure_future(env.ask("hold on", request_id="job-10_sub_ab12", session_id="s1"))
    await until(lambda: any(r["status"] == "waiting" for r in env.runs()), what="the run waits")
    run_id = env.runs()[0]["id"]

    get_cancellation_manager().cancel_all(SHUTDOWN)
    answer = final_of(await asyncio.wait_for(task, 10))

    assert answer.get("cancel_reason") == SHUTDOWN, answer
    row = env.server.run_store.get_run(run_id)
    assert row["status"] == "interrupted", row
    finals = [r for r in env.server.run_store.rows(run_id, kinds=("activity",)) if "finally" in r["key"]]
    assert finals == [], "a stop of the process ran the machine's finally"



SLOW_TO_STOP = """\
stategraph: 1
id: slow
python: slow.py
params: {task: {type: string, required: true}}
context: {out: null}
finally: {call: note_end, args: {reason: "{{ ending.reason }}"}}
initial: work
states:
  work:
    do: {call: work, args: {flag: "{{ params.task }}"}}
    transitions: [{target: done, effect: ctx.out = out}]
  done: {type: final, output: "{{ ctx.out }}"}
"""

SLOW_TO_STOP_PY = """\
import asyncio
from pathlib import Path


async def work(flag):
    try:
        while not Path(flag).exists():
            await asyncio.sleep(0.05)
    except asyncio.CancelledError:
        await asyncio.sleep(1.5)  # it takes a while to stop -- an agent activity's stop grace
        raise
    return "worked"


def note_end(reason):
    return reason
"""


async def test_a_shutdown_cancel_of_a_run_slow_to_stop_never_terminates_it(env, tmp_path):
    """The run is still live a second after the stop -- past the facade's wait for it -- so the facade's own reaction
    to its cancelled request runs: an interrupt, never a terminate (journaled, the resume would carry it out and end
    the run for good)."""
    from agent_system.core.cancellation import SHUTDOWN, get_cancellation_manager

    (tmp_path / "machines" / "slow.yaml").write_text(SLOW_TO_STOP, encoding="utf-8")
    (tmp_path / "machines" / "slow.py").write_text(SLOW_TO_STOP_PY, encoding="utf-8")
    flag = tmp_path / "go"
    agent = env.fresh_agent(machine="slow")

    async def ask() -> list[dict[str, Any]]:
        return [event async for event in agent.run_events(str(flag), request_id="job-14_sub_ab12", session_id="s14")]

    task = asyncio.ensure_future(ask())
    await until(lambda: any(live.ctx.busy for live in env.server.run_manager.live.values()), what="the call works")
    run_id = next(iter(env.server.run_manager.live))
    loop = asyncio.get_running_loop()
    stopped_at = loop.time()

    get_cancellation_manager().cancel_all(SHUTDOWN)
    answer = final_of(await asyncio.wait_for(task, 10))

    assert loop.time() - stopped_at > 1.0, "fixture: the run stopped within the facade's wait, its reaction never ran"
    assert answer.get("cancel_reason") == SHUTDOWN, answer
    assert env.server.run_store.get_run(run_id)["status"] == "interrupted"
    terminates = [r for r in env.server.run_store.rows(run_id, kinds=("trace",)) if r["status"] == "cancel"]
    assert terminates == [], "the stop of the process journaled a terminate"

    flag.write_text("go", encoding="utf-8")  # the process is back: the resume goes on where the run stopped
    await env.server.service.control_run(run_id, "resume")
    await until(lambda: env.server.run_store.get_run(run_id)["status"] != "running", timeout=10, what="the resume")
    assert env.server.run_store.get_run(run_id)["status"] == "succeeded"


async def test_the_answer_of_a_machine_the_stop_cut_short_names_the_reason_for_its_caller(env):
    """A machine's run ends as an error (interrupted), not as a cancelled event: its caller's /run answer -- the
    body collect_final_result builds -- still names the reason, and the job is resumed, not booked failed."""
    from agent_system.core.cancellation import SHUTDOWN, get_cancellation_manager
    from agent_system.servers.agent.result_utils import collect_final_result

    task = asyncio.ensure_future(collect_final_result(env.agent, "hold on", request_id="job-15_sub_ab12",
                                                      session_id="s15"))
    await until(lambda: any(r["status"] == "waiting" for r in env.runs()), what="the run waits")

    get_cancellation_manager().cancel_all(SHUTDOWN)
    result = await asyncio.wait_for(task, 10)

    assert result.get("errors") and not result.get("cancelled"), f"fixture: not the error outcome: {result}"
    assert result.get("cancel_reason") == SHUTDOWN, result

async def test_a_bare_task_cancel_leaves_the_run_running(env):
    task = asyncio.ensure_future(env.ask("hold on", request_id="r1", session_id="s1"))
    await until(lambda: any(r["status"] == "waiting" for r in env.runs()), what="the run waits")
    run_id = env.runs()[0]["id"]

    task.cancel()  # a lost SSE client, a process shutdown -- not a cancel of the request
    await asyncio.gather(task, return_exceptions=True)
    await asyncio.sleep(0.1)

    assert run_id in env.server.run_manager.live
    assert env.server.run_store.get_run(run_id)["status"] == "waiting"


# ------------------------------------------------------------------ input and refusals

async def test_json_input_is_the_params_object(tmp_path):
    made = Env(tmp_path, input="json")
    try:
        answer = final_of(await made.ask(json.dumps({"task": "Quarterly"})))
        refused = final_of(await made.ask("[1, 2]", request_id="req2", session_id="sess2"))
    finally:
        await made.close()

    assert json.loads(answer["summary"])["title"] == "Quarterly"
    assert refused["type"] == "error" and "JSON object of params" in refused["message"], refused


async def test_an_agent_without_a_machine_answers_the_config_error(tmp_path):
    made = Env(tmp_path, machine="")
    try:
        answer = final_of(await made.ask("x"))
    finally:
        await made.close()

    assert answer["type"] == "error" and "no machine configured" in answer["message"], answer
    assert made.runs() == []


async def test_an_unknown_machine_is_an_error_event(tmp_path):
    made = Env(tmp_path, machine="nope")
    try:
        answer = final_of(await made.ask("x"))
    finally:
        await made.close()

    assert answer["type"] == "error" and "did not start" in answer["message"], answer


# ------------------------------------------------------------------ through a real SAM and AgentCaller's checks

async def test_a_machine_refuses_tool_bindings_it_could_not_hold(env):
    """Its steps run agents of their own: bindings would hold nothing, so the run says so instead of starting."""
    events = [e async for e in env.agent.run_events("go", request_id="bound1", session_id="sb1",
                                                    tool_bindings={"files/*": {"path": "out.md"}})]
    assert [e["type"] for e in events] == ["error", "end"]
    assert "cannot hold tool bindings" in events[0]["message"]
    plain = [e async for e in env.agent.run_events("go", request_id="bound2", session_id="sb2", tool_bindings=None)]
    assert plain[0]["type"] == "start", "a run without bindings was refused"


async def test_a_sam_spawn_gets_the_json_answer(env):
    from agent_system.config.models import ToolServerConfig
    from plugins.sub_agent_manager.manager import SubAgentManager
    from plugins.sub_agent_manager.server import SubAgentManagerServer

    config = Mock(spec=ToolServerConfig)
    config.max_sub_agents_per_session, config.max_nesting_depth, config.max_sub_agents_per_type = 10, 5, 3
    config.allowed_agents, config.blocked_agents = ["record_machine"], []
    sam = SubAgentManagerServer(name="some_sam", system_config=Mock(), server_config=config)
    session_service = Mock(save_session=AsyncMock(), session_manager=Mock())

    async def load_session(user_id, session_id, *args, **kwargs):
        if session_id == "parent1":
            return {"agent_name": "coordinator", "context_vars": {}}
        return {"agent_name": "record_machine", "parent_session": {"session_id": "parent1"}, "context_vars": {}}

    session_service.session_manager.load_session = AsyncMock(side_effect=load_session)
    manager = Mock(_extract_user_id=Mock(return_value="u1"), _session_service=session_service,
                   create_sub_session=AsyncMock(return_value="sub_record_machine_1"),
                   update_sub_session_metadata=AsyncMock(), refresh_sub_context_vars=AsyncMock(return_value={}),
                   update_sub_agent_activity=AsyncMock())
    manager.reopen_sub_session = partial(SubAgentManager.reopen_sub_session, manager)
    manager._write_sub_agent = manager.update_sub_session_metadata
    sam._extract_registry = Mock(return_value=Mock(get=Mock(return_value=env.agent)))
    sam._extract_session_service = Mock(return_value=session_service)
    sam._get_manager = Mock(return_value=manager)

    result = await sam.manage_sub_agent({"operation": "create", "agent_type": "record_machine",
                                          "task": "Quarterly", "blocking": True, "_session_id": "parent1",
                                          "_agent": Mock(), "_request_id": "jobreq"})

    assert result["status"] == "completed", result
    text = result["result"]
    assert isinstance(text, str) and not text.startswith(("Error: ", "Cancelled: ")), text  # AgentCaller's checks
    assert json.loads(text)["record_id"] == 812
    assert env.runs()[0]["id"].startswith("jobreq_sub_"), "the run sits under the caller request's prefix"


# ------------------------------------------------------------------ review of the facade (findings B2-B9)

async def ask_agent(agent: Any, task: str, request_id: str, session_id: str) -> dict[str, Any]:
    return final_of([event async for event in agent.run_events(task, request_id=request_id, session_id=session_id)])


async def test_a_continue_in_a_fresh_process_finds_the_failed_run_and_starts_none(env):
    """B2: the session's run is in runs.db, not only in this process's memory."""
    first = final_of(await env.ask("fail please", request_id="r1", session_id="s1"))
    follow = await ask_agent(env.fresh_agent(), "Wie lautet die record_id?", "r2", "s1")

    assert first["type"] == "error" and follow["type"] == "error", follow
    assert "does not start a new run" in follow["message"]
    assert len(env.runs()) == 1


async def test_a_continue_in_a_fresh_process_resumes_the_interrupted_run(env):
    task = asyncio.ensure_future(env.ask("hold on", request_id="r1", session_id="s1"))
    await until(lambda: any(r["status"] == "waiting" for r in env.runs()), what="the run waits")
    run_id = env.runs()[0]["id"]
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    await env.server.run_manager.shutdown()
    env.server.run_manager._stopping = False

    follow = asyncio.ensure_future(ask_agent(env.fresh_agent(), "again", "r2", "s1"))
    await until(lambda: run_id in env.server.run_manager.live
                and env.server.run_manager.live[run_id].ctx.status == "waiting", what="the resumed wait")
    env.server.service.send_event(run_id, "go")
    answer = await follow

    assert answer["type"] == "final" and answer["run_id"] == run_id and len(env.runs()) == 1, answer


async def test_as_another_agent_s_tool_every_call_is_a_run_of_its_own(env):
    """B3: two different tasks from one caller session get two answers."""
    first = await env.agent.call("record_machine", {"task": "Quarterly", "_session_id": "caller",
                                                   "_request_id": "parent"})
    second = await env.agent.call("record_machine", {"task": "Morgenrot", "_session_id": "caller",
                                                    "_request_id": "parent"})

    titles = {env.server.run_store.get_run(r["id"])["output"]["title"] for r in env.runs()}
    assert titles == {"Quarterly", "Morgenrot"}, (first, second)
    assert all(r["id"].startswith("parent_") for r in env.runs()), "still under the caller's prefix"


async def test_a_request_cancelled_before_its_run_starts_starts_none(env):
    """B4: the SAM's early cancel reaches the facade before the start."""
    from agent_system.core.cancellation import get_cancellation_manager

    agen = env.agent.run_events("Quarterly", request_id="late", session_id="s9")
    started = await agen.__anext__()
    assert started["type"] == "start"
    get_cancellation_manager().cancel_request("late")
    rest = [event async for event in agen]

    assert [e["type"] for e in rest if e["type"] != "status"] == ["cancelled", "end"], rest
    assert env.runs() == []


async def test_a_request_stopped_before_it_had_a_token_starts_no_run(env, monkeypatch):
    """Its user stopped it while its session was being opened: there was nothing to cancel yet, only the note."""
    from agent_system.core.session_presence import note_stop, presence

    monkeypatch.setattr(presence, "_stops", set())
    note_stop("early")
    events = await env.ask("Quarterly", request_id="early", session_id="s9")

    assert [e["type"] for e in events if e["type"] != "status"] == ["start", "cancelled", "end"], events
    assert env.runs() == []


async def test_a_machine_that_begins_below_a_stopped_request_still_runs(env, monkeypatch):
    """A finally that calls this machine starts it after the stop, and a run that waited goes on in a later request:
    both under ids below the stopped one."""
    from agent_system.core.session_presence import note_stop, presence

    monkeypatch.setattr(presence, "_stops", set())
    note_stop("stopped")
    answer = final_of(await env.ask("Quarterly", request_id="stopped_sg1_001", session_id="s9"))

    assert answer["type"] == "final", answer


async def test_another_user_s_request_id_gets_nothing_of_the_run(env):
    """B5: a known request id is no key to someone else's run."""
    env.agent._session_tracker.set_session_metadata("alice_s", {"user_id": "alice"})
    await env.ask("Quarterly", request_id="shared", session_id="alice_s")
    env.agent._session_tracker.set_session_metadata("bob_s", {"user_id": "bob"})
    answer = final_of(await env.ask("Quarterly", request_id="shared", session_id="bob_s"))

    assert answer["type"] == "error" and "another user" in answer["message"], answer
    assert len(env.runs()) == 1


async def test_an_error_answer_has_an_error_status_line(tmp_path):
    """B6: not the scope's default 'completed' -- and the line reaches the stream."""
    made = Env(tmp_path, machine="")
    try:
        events = await made.ask("x")
    finally:
        await made.close()

    lines = [e for e in events if e["type"] == "status" and e.get("level") == "error"]
    assert lines and "no machine configured" in lines[0]["message"], events


async def test_a_failed_final_s_output_is_in_the_error_message(env):
    """B7: a machine's failed final says why in its output; the caller sees it."""
    from pathlib import Path

    path = next(Path(d) for d in env.server.machine_dirs if (Path(d) / "m.yaml").exists()) / "m.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace(
        "  broken: {type: final, status: failed}", '  broken: {type: final, status: failed, output: {reason: "no brief"}}'),
        encoding="utf-8")
    answer = final_of(await env.ask("fail please"))

    assert answer["type"] == "error" and '"reason": "no brief"' in answer["message"], answer


async def test_a_sweep_of_the_live_run_is_not_taken_for_its_end(env):
    """B8: the owner's heartbeat undoes a sweep; the facade waits for the task, not for the row."""
    task = asyncio.ensure_future(env.ask("hold on", request_id="r1", session_id="s1"))
    await until(lambda: any(r["status"] == "waiting" for r in env.runs()), what="the run waits")
    run_id = env.runs()[0]["id"]
    env.server.run_store.update_run(run_id, status="interrupted")  # what a sweep writes
    await asyncio.sleep(1.5)
    assert not task.done(), "the facade answered on a sweep of a run that still lives"

    env.server.service.send_event(run_id, "go")
    answer = final_of(await asyncio.wait_for(task, 10))
    assert answer["type"] == "final", answer


@pytest.mark.parametrize("config", [{"params": ["a", "b"]}, {"promote": "record_id"}])
async def test_a_config_of_the_wrong_type_is_the_answer_not_a_crash(tmp_path, config):
    """B9: the lazy build succeeds; every request is told what is wrong."""
    made = Env(tmp_path, **config)
    try:
        answer = final_of(await made.ask("x"))
    finally:
        await made.close()

    assert answer["type"] == "error" and next(iter(config)) in answer["message"], answer


async def test_the_service_refuses_a_run_key_of_another_user_s_live_run(env):
    """B5, service side: attaching by run_key is for the user who started the run."""
    from plugins.stategraph.service import ServiceError

    started = await env.server.service.start_run("m", params={"task": "hold on"}, user_id="alice", run_key="k1")
    await until(lambda: env.server.run_manager.live[started["run_id"]].ctx.status == "waiting", what="the wait")

    with pytest.raises(ServiceError) as refused:
        await env.server.service.start_run("m", params={"task": "hold on"}, user_id="bob", run_key="k1")
    assert refused.value.status == 409 and len(env.runs()) == 1


async def test_a_run_id_is_no_longer_than_the_session_it_names_can_be(env):
    """The run's session is sg_<run id>: accepted longer than that session's id may be, the run failed on its way in."""
    from agent_system.core.session_ids import is_session_id
    from plugins.stategraph.service import ServiceError

    with pytest.raises(ServiceError) as refused:
        await env.server.service.start_run("m", params={"task": "hold on"}, user_id="alice", run_id="r" * 126)
    assert refused.value.status == 422 and env.runs() == []

    started = await env.server.service.start_run("m", params={"task": "hold on"}, user_id="alice", run_id="r" * 125)
    assert is_session_id(f"sg_{started['run_id']}")


async def test_a_call_as_another_agent_s_tool_runs_under_the_caller_s_user(env):
    """C10: the suffixed request id is registered under the caller's user, so the run is theirs."""
    from agent_system.core.request_context import register_request_user, release_request_user_tree

    register_request_user("parent_007", "alice")
    try:
        result = await env.agent.call("record_machine", {"task": "Quarterly", "_request_id": "parent_007"})
    finally:
        release_request_user_tree("parent_007")

    assert result["status"] == "success", result
    assert [row["user_id"] for row in env.runs()] == ["alice"]


async def test_a_cancelled_request_whose_run_no_process_runs_ends_it_with_its_finally(env):
    """C11: the run's owner died mid-run (its lease ran out, no sweep yet) and the caller cancels: the facade
    resumes the run into its termination -- the panel's path -- instead of marking it cancelled unfinished."""
    from agent_system.core.cancellation import get_cancellation_manager
    from plugins.stategraph.tests.stategraph_testkit import runnable, utc_at

    tree = runnable({"m.yaml": RECORD, "m.py": COMPANION})
    env.server.run_store.create_run("r9_sgdead1", "m", tree.snapshot(), params={"task": "hold on"}, mocks={},
                                    owner="gone:1:abc", lease_until=utc_at(-5), run_key="record_machine:r9",
                                    session_id="sg_r9_sgdead1")
    env.server.run_store.set_caller("record_machine:s9", "r9_sgdead1")
    task = asyncio.ensure_future(env.ask("hold on", request_id="r9", session_id="s9"))
    await asyncio.sleep(0.2)
    get_cancellation_manager().cancel_request("r9")
    answer = final_of(await asyncio.wait_for(task, 15))

    assert answer["type"] == "cancelled", answer
    finals = [r for r in env.server.run_store.rows("r9_sgdead1", kinds=("activity",))
              if r["key"] == "end.cancelled.finally"]
    assert [r["data"]["out"] for r in finals] == ["cancelled"], "the machine's finally ran"


async def test_a_gated_machine_refuses_a_plain_users_run_before_it_starts(env, tmp_path, monkeypatch):
    """The role gate (metadata.min_role) -- asked by this run_events itself, which does not call
    Agent.run_events: a plain user's request starts no run, an admin's does."""
    from agent_system.auth import database
    from agent_system.auth.models import UserCreate, UserRole
    from agent_system.config.models import AgentMetadata, AuthConfig
    from agent_system.core.request_context import register_request_user, release_request_user_tree

    users = database.UserDatabase(tmp_path / "users.db")
    monkeypatch.setattr(database, "_db", users)
    for name, role in (("root", UserRole.ADMIN), ("bob", UserRole.USER)):
        users.create_user(UserCreate(username=name, email=f"{name}@example.com", password="correct-horse", role=role))
    agent = env.fresh_agent(metadata=AgentMetadata(min_role="admin"))
    agent.system_config.auth = AuthConfig(enabled=True, database_path=str(tmp_path / "absent.db"))

    register_request_user("rq_bob", "bob")
    register_request_user("rq_root", "root")
    try:
        refused = [event async for event in agent.run_events("Quarterly", request_id="rq_bob", session_id="s_bob")]
        assert [event["type"] for event in refused] == ["error", "end"], refused
        assert refused[0]["error_type"] == "agent_role_gate", refused
        assert env.runs() == [], "a refused request started a machine run"
        assert "rq_bob" not in agent._request_manager._active_requests, "the refused request stayed registered"

        answer = final_of([event async for event in agent.run_events("Quarterly", request_id="rq_root",
                                                                      session_id="s_root")])
    finally:
        release_request_user_tree("rq_bob")
        release_request_user_tree("rq_root")
    assert answer["type"] == "final", answer
    assert len(env.runs()) == 1


async def test_a_run_in_a_session_held_for_another_user_starts_no_machine_run(env):
    """The session metadata can be what an earlier run under the same id left: a run whose registered owner
    is not that user is refused before it starts anything (Agent._foreign_session). The check looks at no
    role -- this env runs with auth off, so "root" is just another name here."""
    from agent_system.core.request_context import register_request_user, release_request_user_tree

    agent = env.fresh_agent()
    agent._session_tracker.set_session_metadata("s_held", {"user_id": "alice", "agent_name": agent.name})
    register_request_user("rq_owner", "root")
    try:
        events = [event async for event in agent.run_events("Quarterly", request_id="rq_owner", session_id="s_held")]
    finally:
        release_request_user_tree("rq_owner")

    assert [event["type"] for event in events] == ["error", "end"], events
    assert events[0]["error_type"] == "foreign_session", events
    assert env.runs() == []


async def test_a_run_refused_at_the_session_lock_says_so(env):
    """Another request has the session's lock: refused before anything ran, with the error_type the callers
    read (SESSION_LOCKED) -- they save nothing after such a refusal."""
    agent = env.fresh_agent()
    assert await agent._session_tracker.acquire_session_lock("s_busy", "rq_other"), "fixture: no lock"
    try:
        events = [event async for event in agent.run_events("Quarterly", request_id="rq_busy", session_id="s_busy")]
    finally:
        await agent._session_tracker.release_session_lock("s_busy", "rq_other")

    assert [(event["type"], event.get("error_type")) for event in events] == [("error", "session_locked"),
                                                                             ("end", None)], events
    assert env.runs() == []


async def test_a_run_cancelled_while_it_waits_for_the_session_lock_is_no_longer_at_work(env):
    """Cancelled while it waits (its caller gone): registered before the wait, it is let go of again -- left,
    it would stand at work for the process's life and keep its owner entries past every release."""
    from agent_system.core import request_context

    agent = env.fresh_agent()
    # a writer holds it (an append): a run waits for that, where it is refused at once by another run
    assert await agent._session_tracker.acquire_session_lock("s_wait", "rq_other", writer=True), "fixture: no lock"
    try:
        async def drive():
            return [event async for event in agent.run_events("Quarterly", request_id="rq_wait", session_id="s_wait")]
        run = asyncio.ensure_future(drive())
        for _ in range(200):
            if "rq_wait" in agent._request_manager.get_active_requests():
                break
            await asyncio.sleep(0.01)
        assert "rq_wait" in request_context._at_work, "fixture: the run did not reach the wait"
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
    finally:
        await agent._session_tracker.release_session_lock("s_wait", "rq_other")

    assert "rq_wait" not in agent._request_manager.get_active_requests()
    assert "rq_wait" not in request_context._at_work


async def test_a_registered_owners_run_in_a_session_held_for_anonymous_starts_no_machine_run(env):
    """"anonymous" is what a run with no registered owner wrote: another user's session like any other."""
    from agent_system.core.request_context import register_request_user, release_request_user_tree

    agent = env.fresh_agent()
    agent._session_tracker.set_session_metadata("s_unowned", {"user_id": "anonymous", "agent_name": agent.name})
    register_request_user("rq_unowned", "root")
    try:
        events = [event async for event in agent.run_events("Quarterly", request_id="rq_unowned",
                                                            session_id="s_unowned")]
    finally:
        release_request_user_tree("rq_unowned")

    assert [event["type"] for event in events] == ["error", "end"], events
    assert env.runs() == []


async def test_the_machine_run_stays_the_owners_when_the_sessions_metadata_is_rewritten(env):
    """The session's metadata is state of the session id, shared by every run of it -- here rewritten after the
    start event, when the run asks for its user. The registered owner is this run's."""
    from agent_system.core.request_context import register_request_user, release_request_user_tree

    agent = env.fresh_agent()
    agent._session_tracker.set_session_metadata("s_run", {"user_id": "root", "agent_name": agent.name})
    register_request_user("rq_run", "root")
    events = []
    try:
        async for event in agent.run_events("Quarterly", request_id="rq_run", session_id="s_run"):
            events.append(event)
            if event["type"] == "start":
                agent._session_tracker.set_session_metadata("s_run", {"user_id": "alice", "agent_name": agent.name})
    finally:
        release_request_user_tree("rq_run")

    assert final_of(events)["type"] == "final", events
    assert [row["user_id"] for row in env.runs()] == ["root"]


# ------------------------------------------------------------------ told as a run (core/turn_runs.py)

@pytest.fixture
def told(tmp_path):
    """Run events of their own, in a process that tells its turns as runs -- those a person started, as the
    requests of these tests are marked."""
    from agent_system import run_events
    from agent_system.core import turn_runs
    from agent_system.core.request_context import release_run_attended, set_run_attended
    from agent_system.run_events import RunEventBus, RunEventStore

    store = RunEventStore(tmp_path / "run_events.db")
    run_events.use_run_events(store, RunEventBus())
    turn_runs.report_turns()
    for request_id in ("req1", "req2", "job-9_sub_ab12"):
        set_run_attended(request_id, True)
    yield store
    for request_id in ("req1", "req2", "job-9_sub_ab12"):
        release_run_attended(request_id)
    turn_runs.settle()
    turn_runs._ENDING.clear()
    run_events.use_run_events(None)


def _settled(store, session_id="sess1"):
    from agent_system.core import turn_runs

    turn_runs.settle()
    return store.run(session_id)


def _opened(env, tmp_path, session_id="sess1"):
    """The session as its caller opens it before the run (the API, the chat): a service that writes it, and whose
    it is. What the service holds on disk comes back as the roles and words of its messages."""
    from agent_system.services.session_manager import SessionManager
    from agent_system.services.session_service import SessionService

    (tmp_path / "sessions").mkdir(exist_ok=True)
    service = SessionService(session_manager=SessionManager(storage_path=str(tmp_path / "sessions")))
    service.checkpoint_interval_seconds = 60  # never fires during a test
    env.agent._session_service = service
    env.agent._session_tracker.set_session_metadata(
        session_id, {"user_id": "alice", "agent_name": "record_machine", "llm_profile": "normal"})

    async def on_disk():
        session = await service.session_manager.load_session("alice", session_id)
        return [(message["role"], message["content"]) for message in session["messages"]]

    return on_disk


async def test_a_machines_told_turn_is_written_as_it_begins(env, told, tmp_path):
    """A machine addressed as an agent skips the agent's loop, and with it the save at the turn's start: what
    works now listed the turn, and its session could not be opened until the machine's outcome."""
    on_disk = _opened(env, tmp_path)

    assert final_of(await env.ask("Quarterly|a report"))["type"] == "final"
    # nobody saved after the run here (its caller does): what is on disk is what the turn wrote as it began
    assert await on_disk() == [("user", "Quarterly|a report")]
    held = env.agent._session_tracker.get_session_messages("sess1")
    assert [message.role for message in held] == ["user", "assistant"], "the question kept early stands twice"

    # a later turn, a request of its own (under the first one's id it is that request again, and a new run)
    from agent_system.core import turn_runs
    turn_runs.settle()
    await env.ask("and again", request_id="req2")
    assert len(env.runs()) == 1, "fixture: the later turn started a run of its own"
    assert [role for role, _ in await on_disk()] == ["user", "assistant", "user"]
    assert (await on_disk())[-1] == ("user", "and again")
    held = env.agent._session_tracker.get_session_messages("sess1")
    assert [message.role for message in held] == ["user", "assistant", "user", "assistant"]


async def test_a_machines_turn_in_a_session_it_creates_is_written_as_it_begins(env, told, tmp_path):
    """A new chat names no session: the turn creates it, and its caller says whose it is at the start event --
    which a stream reads some time later. Written as it begins, the turn does not wait for that."""
    from agent_system.core.request_context import get_request_user

    _opened(env, tmp_path, session_id="another")   # the service; this turn's session is not opened by anybody
    events = [event async for event in env.agent.run_events("Quarterly|a report", request_id="req1")]
    session_id = events[0]["session_id"]
    assert final_of(events)["type"] == "final" and session_id not in ("another", None)
    session = await env.agent._session_service.session_manager.load_session(get_request_user("req1"), session_id)
    assert [(message["role"], message["content"]) for message in session["messages"]] == [("user", "Quarterly|a report")]


async def test_a_machines_turn_kept_early_in_another_process_keeps_what_is_stored(env, told, tmp_path):
    """The save replaces what is stored: kept before the session's transcript was loaded -- by a process that
    never held it -- the question would stand alone on disk, the exchange before it gone."""
    from agent_system.core import turn_runs

    on_disk = _opened(env, tmp_path)
    await env.ask("Quarterly|a report")
    assert await env.agent._save_session_to_disk("sess1")  # the caller's save after the run
    assert [role for role, _ in await on_disk()] == ["user", "assistant"], "fixture: the exchange is not stored"
    turn_runs.settle()

    other = env.fresh_agent()
    other._session_service = env.agent._session_service
    other._session_tracker.set_session_metadata("sess1", env.agent._session_tracker.get_session_metadata("sess1"))
    assert not other._session_tracker.get_session_messages("sess1"), "fixture: the other process holds the session"
    [event async for event in other.run_events("and again", request_id="req2", session_id="sess1")]
    assert len(env.runs()) == 1, "fixture: the later turn started a run of its own"
    assert await on_disk() == [("user", "Quarterly|a report"), (await on_disk())[1], ("user", "and again")]


async def test_a_continue_whose_transcript_cannot_be_read_runs_nothing(env, told, tmp_path, monkeypatch):
    """The turn went on without the stored exchange, and the save after it put the new one in its place."""
    from agent_system.services import session_store

    on_disk = _opened(env, tmp_path)
    await env.ask("Quarterly|a report")
    assert await env.agent._save_session_to_disk("sess1")
    before = await on_disk()
    assert len(before) == 2, "fixture: the exchange is not stored"

    other = env.fresh_agent()
    service = other._session_service = env.agent._session_service
    other._session_tracker.set_session_metadata("sess1", env.agent._session_tracker.get_session_metadata("sess1"))
    service.session_manager.clear_cache()

    def held(path, *args, **kwargs):
        raise PermissionError(13, "held by another program", str(path))

    with monkeypatch.context() as unreadable:
        unreadable.setattr(session_store, "read_json_retrying", held)
        answer = await ask_agent(other, "and again", "req2", "sess1")

    assert answer["type"] == "error" and "could not be read" in answer["message"], answer
    await other._save_session_to_disk("sess1")   # the caller's save after the turn
    assert await on_disk() == before


async def test_a_machines_turn_nobody_is_told_of_is_left_to_its_caller(env, tmp_path):
    """A program's machine runs write as they did: the caller's save after the outcome, nothing before."""
    from agent_system.services.session_store import SessionNotFoundError

    on_disk = _opened(env, tmp_path)

    assert final_of(await env.ask("Quarterly|a report"))["type"] == "final"
    with pytest.raises(SessionNotFoundError):
        await on_disk()


async def test_a_machines_turn_is_a_run_with_its_states_as_its_steps(env, told):
    """A machine addressed as an agent skips the agent's own turn: what works in its session, and at which state
    it stands, was told nowhere but in the machine's own panel."""
    from agent_system.core.cancellation import get_cancellation_manager

    assert final_of(await env.ask("Quarterly|a report"))["type"] == "final"
    run = _settled(told)
    assert (run["state"], run["agent"], run["source"]) == ("done", "record_machine", "chat")
    assert run["title"] == "Quarterly|a report" and run["parent_session"] == ""

    def steps():
        return [e["step"]["label"] for e in told.events("s2") if e["type"] == "run.step"]

    task = asyncio.ensure_future(env.ask("hold on", request_id="job-9_sub_ab12", session_id="s2"))
    await until(lambda: "m: hold" in steps(), what="the state it waits in is its step")
    assert told.run("s2")["state"] == "working"
    get_cancellation_manager().cancel_request("job-9")
    assert final_of(await asyncio.wait_for(task, 10))["type"] == "cancelled"
    assert _settled(told, "s2")["state"] == "cancelled"


async def test_a_machine_that_failed_ends_its_run_failed(env, told):
    final_of(await env.ask("fail please"))
    failed = _settled(told)
    assert failed["state"] == "failed" and "failed in broken" in told.events("sess1")[-1]["payload"]["reason"]


async def test_what_a_machine_starts_knows_the_session_it_works_in(env, tmp_path):
    """An agent a step runs is told as a run below the machine's: the session the context names while the machine
    works is the machine's, and the caller's again once it is through."""
    from agent_system.core.request_context import current_run_session

    (tmp_path / "machines" / "m.py").write_text(COMPANION.replace(
        'return {"record_id": 812, "title": task.split("|")[0]}',
        'from agent_system.core.request_context import current_run_session\n'
        '    return {"record_id": 812, "title": current_run_session.get()}'), encoding="utf-8")
    answer = final_of(await env.ask("Quarterly|a report"))
    assert json.loads(answer["summary"])["title"] == "sess1", answer
    assert current_run_session.get() is None


async def test_the_agents_a_machine_runs_get_the_models_its_session_chose(env, tmp_path):
    """llm_tiers and a sub-agent manager's model_tier arrive as at any agent: the machine has no model, its steps'
    agents do. Called inside another run it names none and keeps that run's."""
    from agent_system.llm.model_tiers import current_llm_tiers

    (tmp_path / "machines" / "m.py").write_text(COMPANION.replace(
        'return {"record_id": 812, "title": task.split("|")[0]}',
        'from agent_system.llm.model_tiers import current_llm_tiers\n'
        '    return {"record_id": 812, "title": current_llm_tiers.get()}'), encoding="utf-8")
    chosen = {"advanced": "off"}

    async def seen(request_id, **kwargs):
        answer = final_of([event async for event in env.agent.run_events(
            "Quarterly|a report", request_id=request_id, session_id=request_id, model_tier="worker", **kwargs)])
        return json.loads(answer["summary"])["title"]

    assert await seen("own", llm_tiers=chosen) == chosen and current_llm_tiers.get() is None
    # its own profile named is no pick, as at any agent
    assert await seen("named", llm_tiers={"normal": {"profile": "normal"}, **chosen}) == chosen
    token = current_llm_tiers.set(chosen)
    try:
        assert await seen("inherited") == chosen
        assert await seen("a_persons_run", llm_tiers={}) is None and current_llm_tiers.get() == chosen
    finally:
        current_llm_tiers.reset(token)


TOLD_TWICE = """\
stategraph: 1
id: m
python: m.py
params: {task: {type: string}}
context: {seen: []}
initial: first
states:
  first:
    do: {call: tiers, args: {}}
    transitions: [{target: hold, effect: "ctx.seen = ctx.seen + [out]"}]
  hold:
    transitions: [{trigger: go, target: second}]
  second:
    do: {call: tiers, args: {}}
    transitions: [{target: done, effect: "ctx.seen = ctx.seen + [out]"}]
  done: {type: final, output: {seen: "{{ ctx.seen }}"}}
events: {go: {}}
"""
TIERS_PY = """\
from agent_system.llm.model_tiers import current_llm_tiers


def tiers():
    return current_llm_tiers.get()
"""


async def test_a_waiting_run_goes_on_with_what_the_turn_that_answers_it_chose(tmp_path):
    env = Env(tmp_path, on_wait="ask")
    (tmp_path / "machines" / "m.yaml").write_text(TOLD_TWICE, encoding="utf-8")
    (tmp_path / "machines" / "m.py").write_text(TIERS_PY, encoding="utf-8")

    async def turn(text, request_id, tiers):
        return final_of([event async for event in env.agent.run_events(
            text, request_id=request_id, session_id="s1", llm_tiers=tiers)])

    try:
        assert "waiting" in await turn("start", "r1", {})
        answer = await turn("go", "r2", {"advanced": "off"})
        assert json.loads(answer["summary"])["seen"] == [None, {"advanced": "off"}]
    finally:
        await env.close()


@pytest.mark.parametrize("in_a_turn", [True, False])
@pytest.mark.parametrize("by", ["send_event", "continue"])
async def test_a_live_run_takes_the_choice_of_a_turn_that_reaches_it_another_way(tmp_path, by, in_a_turn):
    """The agent sends the event or the continue itself. From the panel -- no turn -- the run keeps what it holds."""
    from agent_system.core.request_context import current_run_session
    from agent_system.llm.model_tiers import current_llm_tiers

    env = Env(tmp_path, on_wait="ask")
    (tmp_path / "machines" / "m.yaml").write_text(TOLD_TWICE, encoding="utf-8")
    (tmp_path / "machines" / "m.py").write_text(TIERS_PY, encoding="utf-8")
    launched, later = {"worker": {"profile": "cheap"}}, {"advanced": "off"}
    service = env.server.service
    try:
        final_of([event async for event in env.agent.run_events(
            "start", request_id="r1", session_id="s1", llm_tiers=launched)])
        run_id = env.runs()[0]["id"]
        if by == "continue":
            await service.control_run(run_id, "pause")
            service.send_event(run_id, "go")
        session, tiers = current_run_session.set("s1" if in_a_turn else None), current_llm_tiers.set(
            later if in_a_turn else None)
        try:
            if by == "continue":
                await service.control_run(run_id, "continue")
            else:
                await service.deliver_event(run_id, "go")
        finally:
            current_run_session.reset(session)
            current_llm_tiers.reset(tiers)
        await until(lambda: env.server.run_store.get_run(run_id)["status"] == "succeeded", what="the end")
        assert env.server.run_store.get_run(run_id)["output"]["seen"] == [launched, later if in_a_turn else launched]
    finally:
        await env.close()


async def test_a_message_that_answers_no_question_hands_its_choice_on_too(tmp_path):
    """One that finds the run at work, or waits along with it: nothing is sent to the run, its next steps follow."""
    env = Env(tmp_path, on_wait="ask")
    (tmp_path / "machines" / "m.yaml").write_text(TOLD_TWICE, encoding="utf-8")
    (tmp_path / "machines" / "m.py").write_text(TIERS_PY, encoding="utf-8")
    later = {"advanced": "off"}

    async def turn(agent, request_id, tiers):
        return final_of([event async for event in agent.run_events(
            "go on", request_id=request_id, session_id="s1", llm_tiers=tiers)])

    try:
        await turn(env.agent, "r1", {})
        run_id = env.runs()[0]["id"]
        waits_along = asyncio.create_task(turn(env.fresh_agent(on_wait="block"), "r2", later))
        await until(lambda: env.server.run_manager.live[run_id].ctx.llm_tiers == later, what="the turn's choice")
        env.server.service.send_event(run_id, "go")
        assert json.loads((await waits_along)["summary"])["seen"] == [None, later]
    finally:
        await env.close()


async def test_a_run_resumed_outside_any_turn_reads_its_sessions_choice(tmp_path, monkeypatch):
    """After a restart, from the panel: the models the session chose come from its record, through the session of
    the machine up to the person's."""
    from agent_system.llm.model_tiers import current_llm_tiers
    from plugins.stategraph.tests.stategraph_testkit import AgentHost

    env = Env(tmp_path, on_wait="ask")
    (tmp_path / "machines" / "m.yaml").write_text(TOLD_TWICE, encoding="utf-8")
    (tmp_path / "machines" / "m.py").write_text(TIERS_PY, encoding="utf-8")
    host = AgentHost(tmp_path / "sessions")
    monkeypatch.setattr(env.server, "resolve_runner", lambda name=None: host)
    for session, above in (("chat", None), ("s1", "chat")):
        await host.sessions.create_session(user_id="anonymous", session_id=session, title=session, agent_name="x",
                                           llm_profile="normal", parent_session_id=above)
    chat = await host.sessions.load_session("anonymous", "chat")
    await host.sessions.save_session({**chat, "llm_tiers": {"advanced": "off"}})
    try:
        final_of(await env.ask("start", request_id="r1", session_id="s1"))
        run_id = env.runs()[0]["id"]
        await env.server.run_manager.shutdown()  # the process stops
        env.server.run_manager._stopping = False
        assert env.server.run_store.get_run(run_id)["status"] == "interrupted", "fixture: nothing to resume"

        await env.server.service.control_run(run_id, "resume")
        await until(lambda: env.server.run_manager.live[run_id].ctx.status == "waiting", what="the resumed wait")
        env.server.service.send_event(run_id, "go")
        await until(lambda: env.server.run_store.get_run(run_id)["status"] == "succeeded", what="the end")
        assert env.server.run_store.get_run(run_id)["output"]["seen"] == [None, {"advanced": "off"}]

        # a fork from the panel too -- read as the user who forks: another one's reads no session of theirs
        for user, expected in ((None, {"advanced": "off"}), ("somebody", None)):
            fork = (await env.server.service._fork(run_id, {"at_step": 0}, user))["run_id"]
            await until(lambda: env.server.run_manager.live[fork].ctx.status == "waiting", what="the fork's wait")
            assert env.server.run_manager.live[fork].ctx.llm_tiers == expected
        assert current_llm_tiers.get() is None
    finally:
        await env.close()


async def test_a_machine_another_turn_called_runs_below_it(env, told):
    from agent_system.core import turn_runs
    from agent_system.core.request_context import current_run_session

    above = await turn_runs.started(agent="coder", system_config=None, session_id="the-caller", user_id="alice",
                                    task="draft a report", parent="", attended=True)
    current_run_session.set("the-caller")
    try:
        final_of(await env.ask("Quarterly|a report", request_id="tool-call-7"))   # no person's own request
        assert current_run_session.get() == "the-caller"
    finally:
        current_run_session.set(None)
        turn_runs.ended(above, "the-caller", {"summary": "ok"}, False)
    run = _settled(told)
    assert (run["source"], run["parent_session"]) == ("sub_agent", "the-caller")


async def test_a_machine_that_broke_ends_its_run_failed(env, told, monkeypatch):
    """Not an answer that says "failed": the facade itself raised. The run is not left at work, nor called
    cancelled."""
    async def broken(*args, **kwargs):
        raise RuntimeError("the store is gone")
        yield  # pragma: no cover - makes this an async generator

    monkeypatch.setattr(env.agent, "_drive", broken)
    with pytest.raises(RuntimeError):
        await env.ask("Quarterly|a report")
    run = _settled(told)
    assert run["state"] == "failed" and "the store is gone" in told.events("sess1")[-1]["payload"]["reason"]


async def test_a_machine_agents_run_is_listed_under_the_chat_session_and_request_that_asked(env):
    answer = final_of(await env.ask("Quarterly|a report", request_id="req7", session_id="chat-7"))

    assert [r["id"] for r in env.server.service.list_runs(session="chat-7")] == [answer["run_id"]]
    assert [r["id"] for r in env.server.service.list_runs(request="req7")] == [answer["run_id"]]


def test_a_machine_says_that_a_message_to_its_waiting_caller_does_not_pause_it():
    """The sub-agent manager asks before it frees a queued run for such a message (RunExecution._run_in_turn)."""
    from plugins.stategraph.facade import MachineAgent
    assert MachineAgent.pauses_for_callers is False
