"""The person writes to the conversation while it waits for a sub-agent: the caller is free to read it at once.

A blocking create or continue hands the caller's call id to the run (pauses_for), which pauses at its next step
(Agent.run_events) and comes back "Paused: ..." -- outcome "paused", the instance open for a continue. A background
job is nobody's wait and gets none. A `wait` stops waiting and answers that the job runs on.

Real are the server, the manager, the session store on disk and the session tracker the message waits in; the agent
is a stand-in that records what its runs were given.
"""
import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from agent_system.config.models import AgentConfig, AgentSystemConfig, ToolServerConfig
from agent_system.core.agent_caller import AgentCaller
from agent_system.servers.agent.components.session_tracking import SessionTracker
from agent_system.servers.agent.components.session_tree import written_above
from agent_system.services.session_manager import SessionManager
from agent_system.services.session_service import SessionService
from agent_system.tools.base import ToolServerRegistry
from plugins.sub_agent_manager.manager import SubAgentManager
from plugins.sub_agent_manager.server import SubAgentManagerServer

USER, PARENT, CALL = "testuser", "coord_1", "main_007"
PAUSED = {"summary": "Paused: stopped before step 3 because the user wrote to the conversation this run was started "
                      "from.", "paused": True}


@pytest.fixture
async def setup(tmp_path):
    sessions = SessionManager(storage_path=str(tmp_path))
    service = SessionService(session_manager=sessions)
    service.save_session = AsyncMock()         # the agent is a stand-in: nothing of a real run to save
    await sessions.create_session(user_id=USER, session_id=PARENT, title="c", agent_name="coord",
                                  llm_profile="normal")
    runs, answers, release = [], [], asyncio.Event()

    async def run_events(*args, **kwargs):
        runs.append(kwargs)
        yield {"type": "start"}
        if kwargs["request_id"].rsplit("_", 2)[-2] == "async":
            await release.wait()             # a background job at work until the test lets it end
        answer = answers.pop(0) if answers else "done"
        if kwargs.get("pauses_for") and written_above(kwargs["pauses_for"]):   # as the step loop asks
            answer = PAUSED
        if isinstance(answer, dict) and "type" in answer:
            yield answer
            return
        # a paused run's final says so (Agent.run_events(pauses_for=...)); a plain string is an answer of the model
        yield {"type": "final", **(answer if isinstance(answer, dict) else {"summary": answer})}

    agent = Mock()
    agent.name = "worker"
    agent.agent_config = AgentConfig(llm_profile="normal")
    agent._session_service = None
    agent._session_tracker = Mock(wraps=SessionTracker())
    agent._session_tracker.set_session_metadata = Mock()
    agent.run_events = run_events
    registry = ToolServerRegistry()
    registry.register("worker", agent)
    manager = SubAgentManager(service, registry)
    server = SubAgentManagerServer("sam", Mock(spec=AgentSystemConfig),
                                   ToolServerConfig(type="sub_agent_manager", enabled=True, allowed_agents=["worker"]))
    server._extract_registry = Mock(return_value=registry)
    server._extract_session_service = Mock(return_value=service)
    server._get_manager = Mock(return_value=manager)
    yield server, sessions, runs, answers, release
    release.set()


def call(server, **params):
    return server.manage_sub_agent({**params, "_session_id": PARENT, "_user_id": USER, "_request_id": CALL})


async def _written_to(run_id: str) -> SessionTracker:
    """The person wrote into the active run ``run_id``; the message waits for its next step."""
    tracker = SessionTracker({run_id: {"appended": []}})
    assert await tracker.append_user_message(run_id, "stop, look at this first")
    return tracker


async def test_a_blocking_run_is_handed_its_callers_call_and_a_background_job_is_not(setup):
    server, _, runs, _, release = setup
    created = await call(server, operation="create", agent_type="worker", task="build")
    assert created["status"] == "completed", created
    await call(server, operation="continue", instance_id=created["instance_id"], message="more")
    assert [run.get("pauses_for") for run in runs] == [CALL, CALL]
    background = await call(server, operation="create", agent_type="worker", task="render", blocking=False)
    assert background["status"] == "running", background
    for _ in range(100):
        if len(runs) == 3:
            break
        await asyncio.sleep(0.01)
    assert "pauses_for" not in runs[2]       # nobody waits on it: the person writing must not stop it
    release.set()


async def test_a_run_started_by_code_answers_although_the_person_wrote(setup):
    """The message waits for the caller's next step, and code that calls agents has none: each run it started stopped
    before its first step, and each retry of it again."""
    server, _, runs, _, _ = setup

    host = Mock(call_tool=lambda tool, params: server.manage_sub_agent(params))
    kept = await _written_to("main")
    caller = AgentCaller(host, sam_instance="sam", session_id=PARENT, user_id=USER, request_id=CALL, retries=0)
    assert await caller.call_text("worker", "build") == "done"
    assert await caller.follow_up_text(caller.last_instance_id, "more") == "done"
    assert ["pauses_for" in run for run in runs] == [False, False]
    del kept


@pytest.mark.parametrize("said, outcome, stored_status", [
    ("Error: 429 is what the log says, twice.", "completed", "active"),
    ("Cancelled: three of the orders.", "completed", "active"),
    ({"type": "error", "message": "no model answered"}, "error", "failed"),
    ({"type": "cancelled"}, "cancelled", "cancelled"),
])
@pytest.mark.parametrize("how", ["create", "continue", "background"])
async def test_the_outcome_is_the_runs_not_its_first_word(setup, how, said, outcome, stored_status):
    server, sessions, _, answers, release = setup
    release.set()
    if how == "continue":
        first = await call(server, operation="create", agent_type="worker", task="read the log")
        answers.append(said)
        ended = await call(server, operation="continue", instance_id=first["instance_id"], message="go on")
    else:
        answers.append(said)
        ended = await call(server, operation="create", agent_type="worker", task="read the log",
                           blocking=how != "background")
        if how == "background":
            ended = await call(server, operation="wait", instance_id=ended["instance_id"])
    assert ended["outcome"] == outcome, ended
    stored = (await sessions.load_session(USER, PARENT))["metadata"]["sub_agents"][ended["instance_id"]]
    assert stored["status"] == stored_status, stored


async def test_a_paused_run_comes_back_paused_with_its_instance_open(setup):
    server, sessions, _, answers, _ = setup
    answers.append(PAUSED)
    created = await call(server, operation="create", agent_type="worker", task="build")
    assert (created["status"], created["outcome"]) == ("completed", "paused"), created
    stored = await sessions.load_session(USER, PARENT)
    entry = stored["metadata"]["sub_agents"][created["instance_id"]]
    assert entry["status"] == "active"       # not failed, not cancelled: a continue takes it on
    answers.append(PAUSED)
    again = await call(server, operation="continue", instance_id=created["instance_id"], message="go on")
    assert again["outcome"] == "paused", again


async def test_an_answer_that_only_starts_with_paused_is_an_answer(setup):
    server, _, _, answers, _ = setup
    answers.append("Paused: the game, as you asked -- here is the save state.")
    created = await call(server, operation="create", agent_type="worker", task="pause the game")
    assert created["outcome"] == "completed", created


async def test_a_wait_stops_when_the_person_wrote_and_the_job_runs_on(setup):
    server, _, _, _, release = setup
    background = await call(server, operation="create", agent_type="worker", task="render", blocking=False)
    kept = await _written_to("main")
    answer = await asyncio.wait_for(call(server, operation="wait", instance_id=background["instance_id"]), 10)
    assert answer["status"] == "running" and "user wrote" in answer["message"], answer
    assert server._async_jobs[background["instance_id"]]["status"] == "running"
    release.set()
    del kept


async def test_a_wait_without_a_message_waits_for_the_ending(setup):
    server, _, _, _, release = setup
    background = await call(server, operation="create", agent_type="worker", task="render", blocking=False)
    waiting = asyncio.ensure_future(call(server, operation="wait", instance_id=background["instance_id"]))
    await asyncio.sleep(0.7)                 # past a turn of the wait's loop
    assert not waiting.done()
    release.set()
    answer = await asyncio.wait_for(waiting, 10)
    assert answer["status"] == "completed", answer
