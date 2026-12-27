"""AI tasks of a plugin panel (agent_system/plugins/agent_tasks.py): the person's choice per task, and the start of
the chosen agent on /run as the person who asked.

The app's /run is a stub here: it records what it was sent and answers at once, or refuses as the real one does;
an agent named "slow" runs until the test lets it end. /api/sessions/{id} is a stub as well, answering the messages
the test put there -- what the panel shows of a run.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from agent_system.llm.tls import httpx_verify
from agent_system.plugins import agent_tasks
from agent_system.plugins.agent_tasks import AgentTask, AiSettings, AiTaskRoutes, PersonOnly, steps
from agent_system.run_events import RunEventStore, run_event_store
from agent_system.services import user_data

TASKS = (AgentTask("assess", "Assessing", "Proposes an assessment.", "assessor", target="finding", batch=True),
         AgentTask("plan", "Planning", "Plans one item.", "planner", target="item"))
PERSON = (PersonOnly("decide", "Deciding", "A person decides."),)


class Server:
    PERSON_ONLY = PERSON
    name = "p"

    def __init__(self, path: Path):
        self.settings = AiSettings(path, TASKS)

    def ai(self) -> AiSettings:
        return self.settings

    @staticmethod
    def now() -> str:
        return "2026-10-27T12:00:00+00:00"

    @staticmethod
    def ai_prompt(task: str, target: str, agent: str) -> tuple[str, str]:
        if target == "missing":
            raise LookupError("No item missing")
        return f"{task} {target}".strip(), f"Do {task} on {target or 'everything'} (by {agent})"


class Routes(AiTaskRoutes):
    def __init__(self, server):
        self.server = server


SESSION = [
    {"role": "system", "content": "You are the assessor."},
    {"role": "user", "content": "Do assess on VULN-1"},
    {"role": "assistant", "content": "I read the finding first.",
     "tool_calls": [{"id": "c1", "function": {"name": "tracker_finding", "arguments": '{"id": "VULN-1"}'}}]},
    {"role": "tool", "name": "tracker_finding", "content": '{"status": "success", "finding": {"id": "VULN-1"}}'},
    {"role": "assistant", "content": "",
     "tool_calls": [{"id": "c2", "function": {"name": "tracker_assess", "arguments": '{"id": "VULN-1"}'}}]},
    {"role": "tool", "name": "tracker_assess", "content": '{"status": "error", "error": "not_affected needs a justification"}'},
    {"role": "assistant", "content": "VULN-1 proposed as affected: requests 2.31.0 is used."},
]


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_tasks, "START_WAIT", 0.2)
    # The shared TLS context costs ~0.2 s once per process (measured, cached after): built here, not inside the window
    httpx_verify(True)
    routes = Routes(Server(tmp_path / "plugin.db"))
    app = FastAPI()
    app.state.config = SimpleNamespace(auth=SimpleNamespace(enabled=False))
    app.state.store = routes.server.settings
    app.state.runs, app.state.sessions, app.state.result = [], {}, {"status": "success", "summary": "Assessed."}
    app.get("/p/ai")(routes.get_ai)
    app.post("/p/ai/{task}")(routes.post_ai)
    app.post("/p/ai/{task}/run")(routes.post_ai_run)
    app.get("/p/ai/runs")(routes.get_ai_runs)
    app.get("/p/ai/runs/{session_id}")(routes.get_ai_run)
    app.post("/p/ai/runs/{session_id}/reply")(routes.post_ai_reply)

    @app.post("/run")
    async def run(request: Request):
        body = await request.json()
        app.state.runs.append({**body, "cookie": request.headers.get("cookie"), "other": request.headers.get("x-other"),
                               "host": request.headers.get("host")})
        if body["agent_name"] == "ghost":
            raise HTTPException(status_code=404, detail="Agent 'ghost' not found")
        if body["agent_name"] == "slow":
            app.state.release = asyncio.Event()
            await app.state.release.wait()
        return app.state.result

    @app.get("/api/sessions/{session_id}")
    async def session(session_id: str, request: Request):
        app.state.read_with = request.headers.get("cookie")
        if session_id not in app.state.sessions:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"session_id": session_id, "messages": app.state.sessions[session_id]}

    return app


def test_every_task_starts_with_a_person_and_its_default_agent(tmp_path):
    settings = AiSettings(tmp_path / "x.db", TASKS)
    assert [(t["id"], t["mode"], t["agent"]) for t in settings.all()] == [("assess", "person", "assessor"),
                                                                         ("plan", "person", "planner")]


def test_the_choice_is_kept_with_who_made_it(tmp_path):
    settings = AiSettings(tmp_path / "x.db", TASKS)
    settings.set("assess", "ai", "other_agent", "2026-10-27T12:00:00+00:00", "alice")
    again = AiSettings(tmp_path / "x.db", TASKS).get("assess")
    assert (again["mode"], again["agent"], again["default_agent"], again["changed_by"]) == ("ai", "other_agent", "assessor", "alice")


def test_the_panel_routes_show_and_change_the_choice(app):
    client = TestClient(app)
    data = client.get("/p/ai").json()
    assert [t["id"] for t in data["tasks"]] == ["assess", "plan"] and data["person_only"][0]["id"] == "decide"
    assert client.post("/p/ai/assess", json={"mode": "ai"}).json()["changed_by"] == "local"
    assert client.post("/p/ai/assess", json={"mode": "robot"}).status_code == 422
    assert client.post("/p/ai/nothing", json={"mode": "ai"}).status_code == 404


def with_profiles(app, profiles=("fast", "think"), default="fast"):
    """The app as it runs with these LLM profiles (its live configuration, as build_app sets it)."""
    llm_system = SimpleNamespace(profiles={name: object() for name in profiles}, default_profile=default)
    app.state.context = SimpleNamespace(live_config=lambda: SimpleNamespace(llm_system=llm_system))
    return app


def test_a_task_runs_on_the_llm_chosen_for_it(app):
    client = TestClient(with_profiles(app))
    offered = client.get("/p/ai").json()
    assert offered["llms"] == {"choices": ["fast", "think"], "default": "fast"}
    assert offered["tasks"][0]["llm"] == ""  # the agent's own until one is chosen
    chosen = client.post("/p/ai/assess", json={"mode": "ai", "llm": "think"}).json()
    assert (chosen["mode"], chosen["agent"], chosen["llm"]) == ("ai", "assessor", "think")
    # a change of the agent keeps the LLM; one the app does not have is refused
    assert client.post("/p/ai/assess", json={"agent": "other"}).json()["llm"] == "think"
    assert client.post("/p/ai/assess", json={"llm": "nonesuch"}).status_code == 422
    client.post("/p/ai/assess", json={"agent": "assessor"})
    client.post("/p/ai/assess/run", json={"target": "VULN-1"})
    assert app.state.runs[-1]["llm_profile"] == "think"
    # back to the agent's own: no profile goes to /run
    assert client.post("/p/ai/assess", json={"llm": ""}).json()["llm"] == ""
    client.post("/p/ai/assess/run", json={"target": "VULN-1"})
    assert "llm_profile" not in app.state.runs[-1]


def test_an_llm_the_app_no_longer_has_runs_on_the_agents_own(app):
    client = TestClient(with_profiles(app))
    client.post("/p/ai/assess", json={"mode": "ai", "llm": "think"})
    with_profiles(app, profiles=("fast",))  # a reload took "think" away
    client.post("/p/ai/assess/run", json={"target": "VULN-1"})
    assert "llm_profile" not in app.state.runs[-1]
    assert client.get("/p/ai").json()["tasks"][0]["llm"] == "think"  # still shown, as not available


def test_an_app_without_profiles_offers_no_llm_choice(app):
    assert TestClient(app).get("/p/ai").json()["llms"] == {"choices": [], "default": ""}


def test_a_table_from_before_the_llm_choice_gets_its_column(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE ai_tasks (task TEXT PRIMARY KEY, mode TEXT NOT NULL, agent TEXT NOT NULL, "
                   "changed TEXT, changed_by TEXT)")
        db.execute("INSERT INTO ai_tasks VALUES ('assess', 'ai', 'other', '2026-10-01', 'alice')")
    settings = AiSettings(path, TASKS)
    assert (settings.get("assess")["agent"], settings.get("assess")["llm"]) == ("other", "")
    settings.set("assess", None, None, "2026-10-27", "bob", "think")
    assert AiSettings(path, TASKS).get("assess")["llm"] == "think"


def test_an_agent_starts_only_when_a_person_chose_it(app):
    client = TestClient(app)
    assert client.post("/p/ai/assess/run", json={"target": "VULN-1"}).status_code == 409
    assert app.state.runs == []


def test_the_run_goes_to_run_as_the_person_who_asked(app):
    client = TestClient(app)
    client.post("/p/ai/assess", json={"mode": "ai"})
    answer = client.post("/p/ai/assess/run", json={"target": "VULN-1"},
                         headers={"cookie": "session=abc", "x-other": "not passed on", "host": "hive.example"})
    assert answer.status_code == 200 and answer.json()["state"] == "done" and answer.json()["agent"] == "assessor"
    run = app.state.runs[0]
    assert (run["agent_name"], run["task"], run["session_title"]) == ("assessor", "Do assess on VULN-1 (by assessor)", "assess VULN-1")
    assert run["session_id"] == answer.json()["session_id"]
    # the host too: the app's guard refuses a name nobody gave this server (auth/cross_site.py)
    assert (run["cookie"], run["host"], run["other"]) == ("session=abc", "hive.example", None)


def test_a_batch_task_runs_without_a_target_and_a_targeted_one_does_not(app):
    client = TestClient(app)
    client.post("/p/ai/assess", json={"mode": "ai"})
    client.post("/p/ai/plan", json={"mode": "ai"})
    assert client.post("/p/ai/assess/run", json={}).status_code == 200
    assert client.post("/p/ai/plan/run", json={}).status_code == 422
    assert client.post("/p/ai/plan/run", json={"target": "missing"}).status_code == 404


def test_a_run_refused_at_once_is_answered_as_that_refusal(app):
    client = TestClient(app)
    client.post("/p/ai/assess", json={"mode": "ai", "agent": "ghost"})
    answer = client.post("/p/ai/assess/run", json={"target": "VULN-1"})
    assert answer.status_code == 404 and "ghost could not start" in answer.json()["detail"]


# ── following a run in the panel ─────────────────────────────────────────────

def test_a_run_is_followed_in_the_panel_with_what_the_agent_said_and_did(app):
    client = TestClient(app)
    client.post("/p/ai/assess", json={"mode": "ai"})
    started = client.post("/p/ai/assess/run", json={"target": "VULN-1"}, headers={"cookie": "session=abc"}).json()
    app.state.sessions[started["session_id"]] = SESSION
    listed = client.get("/p/ai/runs").json()["runs"]
    assert [(r["session_id"], r["agent"], r["title"], r["state"]) for r in listed] == [
        (started["session_id"], "assessor", "assess VULN-1", "done")]
    run = client.get(f"/p/ai/runs/{started['session_id']}", headers={"cookie": "session=abc"}).json()
    assert app.state.read_with == "session=abc"           # read as the person may read it
    assert [s["kind"] for s in run["steps"]] == ["task", "text", "tool", "result", "tool", "error", "text"]
    assert run["steps"][2] == {"kind": "tool", "name": "tracker_finding", "text": '{"id": "VULN-1"}'}
    assert "justification" in run["steps"][5]["text"]
    assert run["answer"] == "VULN-1 proposed as affected: requests 2.31.0 is used."


def test_a_later_user_message_is_shown_as_the_persons_answer():
    shown = steps([{"role": "user", "content": "Do it"}, {"role": "assistant", "content": "Which one?"},
                   {"role": "user", "content": "VULN-1"}])
    assert [s["kind"] for s in shown] == ["task", "text", "reply"]


def test_the_steps_leave_the_system_prompt_out_and_cut_long_texts():
    shown = steps([{"role": "system", "content": "secret prompt"}, {"role": "assistant", "content": "x" * 9000}])
    assert shown == [{"kind": "text", "text": "x" * agent_tasks.MAX_TEXT}]


def test_a_run_still_running_is_shown_as_running_and_then_as_done(app):
    with TestClient(app) as client:                # one event loop for the whole test: the run goes on in it
        client.post("/p/ai/assess", json={"mode": "ai", "agent": "slow"})
        started = client.post("/p/ai/assess/run", json={"target": "VULN-1"}).json()
        assert started["state"] == "running"
        run = client.get(f"/p/ai/runs/{started['session_id']}").json()
        assert (run["state"], run["steps"], run["answer"]) == ("running", [], "")   # not saved yet: nothing to show
        app.state.sessions[started["session_id"]] = SESSION[:3]
        run = client.get(f"/p/ai/runs/{started['session_id']}").json()
        assert [s["kind"] for s in run["steps"]] == ["task", "text", "tool"] and run["answer"] == ""
        client.portal.call(app.state.release.set)
        for _ in range(200):
            if client.get("/p/ai/runs").json()["runs"][0]["state"] != "running":
                break
            time.sleep(0.01)
        run = client.get(f"/p/ai/runs/{started['session_id']}").json()
        assert (run["state"], run["answer"]) == ("done", "I read the finding first.")


@pytest.mark.parametrize("result, state, error", [
    ({"errors": ["LLM unreachable"]}, "failed", "LLM unreachable"),
    ({"refused": "permission", "errors": ["No LLM permission"]}, "refused", "No LLM permission"),
    ({"cancelled": True}, "cancelled", ""),
])
def test_a_run_that_ends_badly_says_how(app, result, state, error):
    app.state.result = result
    client = TestClient(app)
    client.post("/p/ai/assess", json={"mode": "ai"})
    started = client.post("/p/ai/assess/run", json={"target": "VULN-1"}).json()
    run = client.get(f"/p/ai/runs/{started['session_id']}").json()
    assert (run["state"], run["error"]) == (state, error)


def test_a_run_refused_at_once_is_kept_as_refused(app):
    client = TestClient(app)
    client.post("/p/ai/assess", json={"mode": "ai", "agent": "ghost"})
    client.post("/p/ai/assess/run", json={"target": "VULN-1"})
    run = client.get("/p/ai/runs").json()["runs"][0]
    assert (run["state"], run["error"]) == ("refused", "Agent 'ghost' not found")


OTHERS = {"session_id": "other", "task": "assess", "agent": "a", "title": "t", "who": "bob", "started": "2026-10-30T09:00:00+00:00",
          "ended": "2026-10-30T09:01:00+00:00", "state": "done", "error": "", "summary": "", "process": "x", "turns": 1}


def test_a_person_sees_only_their_own_runs(app):
    app.state.store.save_run(OTHERS)      # bob's; without auth the asking person is "local"
    client = TestClient(app)
    assert client.get("/p/ai/runs").json() == {"runs": []}
    assert client.get("/p/ai/runs/other").status_code == 404
    assert client.post("/p/ai/runs/other/reply", json={"text": "go on"}).status_code == 404


def test_the_runs_outlast_a_restart_and_one_cut_off_reads_as_interrupted(app, tmp_path, monkeypatch):
    client = TestClient(app)
    client.post("/p/ai/assess", json={"mode": "ai"})
    done = client.post("/p/ai/assess/run", json={"target": "VULN-1"}).json()["session_id"]
    app.state.store.save_run({**OTHERS, "session_id": "cut", "who": "local", "state": "running", "ended": None,
                              "process": agent_tasks.PROCESS, "started": "2026-10-30T11:00:00+00:00"})
    monkeypatch.setattr(agent_tasks, "PROCESS", "the-next-process")       # the server started again
    again = AiSettings(tmp_path / "plugin.db", TASKS)
    assert {r["session_id"]: r["state"] for r in again.runs("local")} == {done: "done", "cut": "interrupted"}
    assert again.run(done)["summary"] == "Assessed." and again.run(done)["turns"] == 1


def test_a_run_marked_running_that_no_run_of_this_process_holds_is_interrupted(app):
    app.state.store.save_run({**OTHERS, "who": "local", "state": "running", "process": agent_tasks.PROCESS})
    assert app.state.store.run("other")["state"] == "interrupted"


def test_a_start_that_could_not_be_kept_leaves_the_session_free(app, monkeypatch):
    client = TestClient(app, raise_server_exceptions=False)
    client.post("/p/ai/assess", json={"mode": "ai"})
    sid = client.post("/p/ai/assess/run", json={"target": "VULN-1"}).json()["session_id"]
    store, asked = app.state.store, []

    def locked(run):
        asked.append(run)
        raise sqlite3.OperationalError("database is locked")

    with monkeypatch.context() as busy:
        busy.setattr(store, "save_run", locked)
        assert client.post(f"/p/ai/runs/{sid}/reply", json={"text": "more"}).status_code == 500 and asked
    assert client.post(f"/p/ai/runs/{sid}/reply", json={"text": "more"}).status_code == 200


def _launch(app, agent, session_id, **kwargs):
    request = Request({"type": "http", "method": "POST", "path": "/", "headers": [], "query_string": b"", "app": app})
    return asyncio.create_task(agent_tasks.launch(request, agent, "Do it", "A title", store=app.state.store,
                                                  task_id="assess", who="local", session_id=session_id, **kwargs))


async def _until(holds, what):
    for _ in range(3000):
        if holds():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(what)


async def test_a_start_cancelled_while_it_is_written_is_written_and_then_ended(app, monkeypatch):
    """The end must not overtake the start: an end of a run nobody knows is dropped, and the run would stand at work
    for as long as the process lives. Until it is written the session is taken: the end would end the next run too."""
    writing, go_on, ending, end = (threading.Event() for _ in range(4))
    real = RunEventStore.append

    def slow(self, run_id, type_, **fields):
        begun, wait = (writing, go_on) if type_ == "run.started" else (ending, end)
        begun.set()
        assert wait.wait(30)
        return real(self, run_id, type_, **fields)

    monkeypatch.setattr(RunEventStore, "append", slow)
    start = _launch(app, "assessor", "left")
    await _until(writing.is_set, "the start was not written")
    start.cancel()
    await asyncio.wait({start})
    assert start.cancelled()
    await asyncio.sleep(0.05)
    assert not ending.is_set() and "left" in agent_tasks._LIVE
    go_on.set()
    await _until(ending.is_set, "the run was not ended")
    assert "left" in agent_tasks._LIVE
    end.set()
    await _until(lambda: "left" not in agent_tasks._LIVE, "the session was not freed")
    assert [event["type"] for event in run_event_store().events("left")] == ["run.started", "run.cancelled"]


async def test_a_start_cancelled_while_the_run_is_kept_leaves_the_session_free(app, monkeypatch):
    saving, go_on = threading.Event(), threading.Event()
    monkeypatch.setattr(app.state.store, "save_run", lambda run: (saving.set(), go_on.wait(30)))
    start = _launch(app, "assessor", "early")
    await _until(saving.is_set, "the run was not kept")
    assert "early" in agent_tasks._LIVE
    start.cancel()
    await asyncio.wait({start})
    go_on.set()
    assert start.cancelled() and "early" not in agent_tasks._LIVE
    assert run_event_store().events("early") == []


async def test_a_run_cancelled_while_its_start_still_waits_is_answered_as_cancelled(app):
    start = _launch(app, "slow", "stopped", wait=30)
    await _until(lambda: app.state.runs, "the run did not begin")
    assert await agent_tasks.cancel_run("stopped", "local")
    answer = await asyncio.wait_for(start, 30)
    assert answer == {"session_id": "stopped", "agent": "slow", "state": "cancelled"}
    assert app.state.store.run("stopped")["state"] == "cancelled"


def test_an_end_that_could_not_be_kept_leaves_the_session_free(app, monkeypatch):
    def locked(run):
        raise sqlite3.OperationalError("database is locked")

    with TestClient(app) as client:
        client.post("/p/ai/assess", json={"mode": "ai"})
        with monkeypatch.context() as busy:
            busy.setattr(app.state.store, "save_end", locked)
            sid = client.post("/p/ai/assess/run", json={"target": "VULN-1"}).json()["session_id"]
            for _ in range(500):
                if (state := client.get("/p/ai/runs").json()["runs"][0]["state"]) != "running":
                    break
                time.sleep(0.01)
            assert state == "interrupted"       # no run works there, and how it ended is not known
        assert client.post(f"/p/ai/runs/{sid}/reply", json={"text": "more"}).status_code == 200
    assert not {sid} & (agent_tasks._LIVE | set(agent_tasks._JOBS) | set(agent_tasks._REQUESTS))


def test_a_run_reads_as_running_until_its_end_is_kept_and_the_server_goes_on_meanwhile(app, monkeypatch):
    kept, store = threading.Event(), app.state.store
    real, asked = store.save_end, threading.Event()

    def slow(run):
        asked.set()
        assert kept.wait(30)
        real(run)

    monkeypatch.setattr(store, "save_end", slow)
    with TestClient(app) as client:
        client.post("/p/ai/assess", json={"mode": "ai"})
        started = client.post("/p/ai/assess/run", json={"target": "VULN-1"}).json()
        assert asked.is_set() and started["state"] == "running"
        assert client.get("/p/ai/runs").json()["runs"][0]["state"] == "running"
        kept.set()
        for _ in range(500):
            if (state := client.get("/p/ai/runs").json()["runs"][0]["state"]) != "running":
                break
            time.sleep(0.01)
        assert state == "done"


async def test_a_deleted_users_runs_go_and_a_run_that_ends_later_does_not_come_back(app):
    store = app.state.store
    store.save_run({**OTHERS, "session_id": "theirs"})
    store.save_run({**OTHERS, "session_id": "another", "who": "bobby"})
    store.set("assess", "ai", None, "2026-10-30T09:00:00+00:00", "bob")
    assert store in user_data.user_data_holders().values()
    assert await store.remove_user_data("BOB", []) == 1        # one name, however it is spelled
    assert store.run("theirs") is None and store.run("another") is not None
    assert (store.get("assess")["mode"], store.get("assess")["changed_by"]) == ("ai", None)
    store.save_end({**OTHERS, "session_id": "theirs"})
    assert store.run("theirs") is None


async def test_a_removal_made_up_for_later_leaves_what_the_kept_account_did_since(app):
    store = app.state.store
    for session_id, ended in (("old", "2026-10-30T09:01:00+00:00"), ("new", "2026-10-30T11:01:00+00:00")):
        store.save_run({**OTHERS, "session_id": session_id, "ended": ended})
    assert await store.remove_user_data("bob", [], before=1793354400.0) == 1     # 2026-10-30 10:00 UTC
    assert store.run("old") is None and store.run("new")["state"] == "done"


def test_a_person_answers_the_agent_and_the_same_session_goes_on(app):
    client = TestClient(app)
    client.post("/p/ai/assess", json={"mode": "ai"})
    started = client.post("/p/ai/assess/run", json={"target": "VULN-1"}, headers={"cookie": "session=abc"}).json()
    sid = started["session_id"]
    answered = client.post(f"/p/ai/runs/{sid}/reply", json={"text": "Take requests 2.32.0 as the fix."},
                           headers={"cookie": "session=abc"})
    assert answered.status_code == 200 and answered.json()["session_id"] == sid
    again = app.state.runs[-1]
    assert (again["session_id"], again["agent_name"], again["task"], again["cookie"]) == (
        sid, "assessor", "Take requests 2.32.0 as the fix.", "session=abc")
    run = client.get("/p/ai/runs").json()["runs"]
    assert len(run) == 1 and (run[0]["turns"], run[0]["state"]) == (2, "done")
    app.state.sessions[sid] = [*SESSION, {"role": "user", "content": "Take requests 2.32.0 as the fix."},
                               {"role": "assistant", "content": "Noted: fixed by requests 2.32.0."}]
    shown = client.get(f"/p/ai/runs/{sid}").json()
    assert [s["kind"] for s in shown["steps"]][-2:] == ["reply", "text"] and shown["answer"] == "Noted: fixed by requests 2.32.0."


def test_an_answer_waits_for_the_agent_to_stop_and_for_the_task_to_be_an_agents(app):
    with TestClient(app) as client:
        client.post("/p/ai/assess", json={"mode": "ai", "agent": "slow"})
        sid = client.post("/p/ai/assess/run", json={"target": "VULN-1"}).json()["session_id"]
        assert client.post(f"/p/ai/runs/{sid}/reply", json={"text": "more"}).status_code == 409   # still at work
        client.portal.call(app.state.release.set)
        for _ in range(200):
            if client.get("/p/ai/runs").json()["runs"][0]["state"] != "running":
                break
            time.sleep(0.01)
        client.post("/p/ai/assess", json={"mode": "person"})
        refused = client.post(f"/p/ai/runs/{sid}/reply", json={"text": "more"})
        assert refused.status_code == 409 and "person" in refused.json()["detail"]
        assert client.post(f"/p/ai/runs/{sid}/reply", json={"text": ""}).status_code == 422


# ── target and place on ai_runs ──────────────────────────────────────────────

def test_runs_store_target_and_place_and_filter_by_them(app):
    """ai_place(task, target) populates place; get_ai_runs/get_ai_run return both and filter by them."""
    places = {
        ("assess", "VULN-1"): {"project": "alpha", "phase": "triage"},
        ("assess", "VULN-2"): {"project": "alpha", "phase": "fix"},
        ("plan", "ITEM-9"): {"project": "beta", "phase": "triage"},
    }
    routes_server = app.state.store
    # Attach ai_place hook to the Server instance behind the FastAPI routes
    route = next(r for r in app.routes if getattr(r, "path", None) == "/p/ai/{task}/run")
    server = route.endpoint.__self__.server
    server.ai_place = lambda task, target: places.get((task, target), {})

    client = TestClient(app)
    client.post("/p/ai/assess", json={"mode": "ai"})
    client.post("/p/ai/plan", json={"mode": "ai"})

    sid1 = client.post("/p/ai/assess/run", json={"target": "VULN-1"}).json()["session_id"]
    sid2 = client.post("/p/ai/assess/run", json={"target": "VULN-2"}).json()["session_id"]
    sid3 = client.post("/p/ai/plan/run", json={"target": "ITEM-9"}).json()["session_id"]

    # Single run returns both fields
    r1 = client.get(f"/p/ai/runs/{sid1}").json()
    assert r1["target"] == "VULN-1" and r1["place"] == {"project": "alpha", "phase": "triage"}

    # Reply keeps target and place intact
    assert client.post(f"/p/ai/runs/{sid1}/reply", json={"text": "continue"}).status_code == 200
    r1_after = client.get(f"/p/ai/runs/{sid1}").json()
    assert r1_after["target"] == "VULN-1" and r1_after["place"] == {"project": "alpha", "phase": "triage"}

    # Filter via HTTP query params (target, place.<key>, place=<json>, combined, task)
    assert [r["session_id"] for r in client.get("/p/ai/runs?target=VULN-2").json()["runs"]] == [sid2]
    assert {r["session_id"] for r in client.get("/p/ai/runs?place.project=alpha").json()["runs"]} == {sid1, sid2}
    assert [r["session_id"] for r in client.get("/p/ai/runs?place.project=alpha&place.phase=fix").json()["runs"]] == [sid2]
    assert {r["session_id"] for r in client.get('/p/ai/runs?place={"phase":"triage"}').json()["runs"]} == {sid1, sid3}
    assert [r["session_id"] for r in client.get("/p/ai/runs?task=plan&place.project=beta").json()["runs"]] == [sid3]
    assert client.get("/p/ai/runs?place=not-json").status_code == 422

    # Direct Python filtering on AiSettings.runs
    assert [r["session_id"] for r in routes_server.runs("local", target="ITEM-9")] == [sid3]
    assert [r["session_id"] for r in routes_server.runs("local", place={"project": "alpha", "phase": "triage"})] == [sid1]


@pytest.mark.parametrize("is_async", [False, True])
def test_a_target_the_place_hook_does_not_find_is_a_404_and_starts_nothing(app, is_async):
    def gone(task, target):
        raise LookupError(f"no {target}")

    async def gone_async(task, target):
        gone(task, target)

    route = next(r for r in app.routes if getattr(r, "path", None) == "/p/ai/{task}/run")
    route.endpoint.__self__.server.ai_place = gone_async if is_async else gone
    client = TestClient(app, raise_server_exceptions=False)
    client.post("/p/ai/assess", json={"mode": "ai"})
    refused = client.post("/p/ai/assess/run", json={"target": "VULN-7"})
    assert (refused.status_code, refused.json()) == (404, {"detail": "no VULN-7"})
    assert client.get("/p/ai/runs").json()["runs"] == []


def test_without_ai_place_hook_target_is_kept_and_place_is_empty(app):
    client = TestClient(app)
    client.post("/p/ai/assess", json={"mode": "ai"})
    sid = client.post("/p/ai/assess/run", json={"target": "VULN-7"}).json()["session_id"]
    run = client.get(f"/p/ai/runs/{sid}").json()
    assert run["target"] == "VULN-7" and run["place"] == {}


def test_two_openers_of_an_old_database_migrate_it_once(tmp_path, monkeypatch):
    """The API and a CLI run may open it at the same moment: the second has to wait, not add the columns again."""
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as db:
        # complete, or creating it takes the write lock before anybody looks at ai_runs
        db.execute("CREATE TABLE ai_tasks (task TEXT PRIMARY KEY, mode TEXT, agent TEXT, changed TEXT, changed_by TEXT, "
                   "llm TEXT NOT NULL DEFAULT '')")
        db.execute("CREATE TABLE ai_runs (session_id TEXT PRIMARY KEY, task TEXT, agent TEXT, title TEXT, who TEXT, "
                   "started TEXT, ended TEXT, state TEXT, error TEXT, summary TEXT, process TEXT, turns INTEGER)")
    looked, errors, real = [], [], agent_tasks.connection

    class Slow:
        """A connection that takes its time between looking at the columns and adding what is missing."""
        def __init__(self, db):
            self.db = db

        def execute(self, sql, *args):
            answer = self.db.execute(sql, *args)
            if sql == "PRAGMA table_info(ai_runs)":
                answer = answer.fetchall()
                looked.append(len(answer))
                time.sleep(0.3)
            return answer

    @contextmanager
    def slow(where):
        with real(where) as db:
            yield Slow(db)

    monkeypatch.setattr(agent_tasks, "connection", slow)

    def open_it():
        try:
            AiSettings(path, TASKS)
        except Exception as exc:  # noqa: BLE001 - whatever it is, the test names it
            errors.append(exc)

    openers = [threading.Thread(target=open_it) for _ in range(2)]
    for opener in openers:
        opener.start()
    for opener in openers:
        opener.join(20)
    assert errors == [] and looked == [12, 14]


def test_existing_ai_runs_table_migrates_and_can_be_backfilled(tmp_path):
    """Old SQLite databases without target/place columns migrate automatically and accept one-time backfill."""
    path = tmp_path / "legacy.db"
    with sqlite3.connect(path) as db:
        db.execute(
            "CREATE TABLE ai_runs (session_id TEXT PRIMARY KEY, task TEXT NOT NULL, "
            "agent TEXT NOT NULL, title TEXT NOT NULL, who TEXT NOT NULL, started TEXT NOT NULL, ended TEXT, "
            "state TEXT NOT NULL, error TEXT NOT NULL DEFAULT '', summary TEXT NOT NULL DEFAULT '', "
            "process TEXT NOT NULL, turns INTEGER NOT NULL DEFAULT 1)"
        )
        db.execute(
            "INSERT INTO ai_runs VALUES ('old-1', 'assess', 'assessor', 'Old 1', 'alice', "
            "'2026-10-01T10:00:00+00:00', '2026-10-01T10:01:00+00:00', 'done', '', 'ok', 'p0', 1)"
        )
        db.execute(
            "INSERT INTO ai_runs VALUES ('old-2', 'plan', 'planner', 'Old 2', 'alice', "
            "'2026-10-02T10:00:00+00:00', '2026-10-02T10:01:00+00:00', 'done', '', 'ok', 'p0', 1)"
        )

    store = AiSettings(path, TASKS)
    old1 = store.run("old-1")
    assert old1 is not None and old1["target"] == "" and old1["place"] == {}

    # Single-run update and bulk backfill
    assert store.set_run_context("old-1", target="VULN-1", place={"project": "alpha"}) is True
    assert store.set_run_context("old-1", place={"project": "alpha", "phase": "review"}) is True
    assert store.run("old-1")["target"] == "VULN-1"  # untouched when target=None
    assert store.run("old-1")["place"] == {"project": "alpha", "phase": "review"}
    assert store.set_run_context("nonexistent", target="X") is False

    updated = store.backfill_run_context({
        "old-2": {"target": "ITEM-2", "place": {"project": "beta"}},
        "missing-id": {"target": "NOPE", "place": {"project": "ghost"}},
    })
    assert updated == 1
    assert [r["session_id"] for r in store.runs("alice", place={"project": "beta"})] == ["old-2"]
    assert store.run("missing-id") is None


async def test_max_runs_and_user_removal_cover_target_and_place(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_tasks, "MAX_RUNS", 3)
    store = AiSettings(tmp_path / "limits.db", TASKS)
    for i in range(5):
        store.save_run({
            **OTHERS,
            "session_id": f"s-{i}",
            "who": "alice",
            "started": f"2026-10-30T09:0{i}:00+00:00",
            "ended": f"2026-10-30T09:0{i}:30+00:00",
            "target": f"T-{i}",
            "place": {"project": f"p-{i}"},
        })

    kept = store.runs("alice", limit=10)
    assert [r["session_id"] for r in kept] == ["s-4", "s-3", "s-2"]
    assert store.runs("alice", target="T-0") == []
    assert store.runs("alice", place={"project": "p-1"}) == []

    # User data removal deletes runs along with their target and place
    assert await store.remove_user_data("alice", []) == 3
    assert store.runs("alice", place={"project": "p-4"}) == []
    assert store.set_run_context("s-4", target="T-4") is False


def test_place_validation_rejects_nested_or_non_string_values(tmp_path):
    store = AiSettings(tmp_path / "val.db", TASKS)
    for bad in (
        {"project": {"nested": "no"}},
        {"project": ["list"]},
        {"project": 42},
        {"": "empty-key"},
        {f"k{i}": "v" for i in range(agent_tasks.MAX_PLACE_KEYS + 1)},
    ):
        with pytest.raises(ValueError):
            agent_tasks.normalize_place(bad)
        with pytest.raises(ValueError):
            store.save_run({**OTHERS, "place": bad})


# ── ai_llm_tiers: the models of a run by tier ────────────────────────────────

TIERS = {"worker": {"profile": "cheap", "thinking_level": "low"}, "normal": {"profile": "good"}, "advanced": "off"}


def _with_tiers(app, hook):
    llm_system = SimpleNamespace(profiles={"cheap": object(), "good": object()}, default_profile="good")
    app.state.context = SimpleNamespace(live_config=lambda: SimpleNamespace(llm_system=llm_system))
    route = next(r for r in app.routes if getattr(r, "path", None) == "/p/ai/{task}/run")
    route.endpoint.__self__.server.ai_llm_tiers = hook
    client = TestClient(app, raise_server_exceptions=False)
    assert client.post("/p/ai/assess", json={"mode": "ai"}).status_code == 200
    return client


@pytest.mark.parametrize("is_async", [False, True])
def test_the_tiers_the_server_names_for_a_target_start_the_run(app, is_async):
    asked = []

    def tiers(task, target):
        asked.append((task, target))
        return TIERS

    async def tiers_async(task, target):
        return tiers(task, target)

    client = _with_tiers(app, tiers_async if is_async else tiers)
    sid = client.post("/p/ai/assess/run", json={"target": "VULN-1"}).json()["session_id"]
    assert asked == [("assess", "VULN-1")] and app.state.runs[0]["start_tiers"] == TIERS
    # the session keeps them (/run): a reply names none
    assert client.post(f"/p/ai/runs/{sid}/reply", json={"text": "more"}).status_code == 200
    assert "start_tiers" not in app.state.runs[1]


@pytest.mark.parametrize("answer, sent", [(None, None), ({}, {}), ({"worker": {"profile": "gone"}, "advanced": "off"},
                                                                    {"advanced": "off"})])
def test_what_the_server_does_not_choose_or_no_longer_has_is_not_sent(app, answer, sent):
    client = _with_tiers(app, lambda task, target: answer)
    assert client.post("/p/ai/assess/run", json={"target": "VULN-1"}).status_code == 200
    assert app.state.runs[0].get("start_tiers") == sent and ("start_tiers" in app.state.runs[0]) is (sent is not None)


def test_a_tiers_hook_that_finds_nothing_or_answers_nonsense_starts_nothing(app):
    def gone(task, target):
        raise LookupError(f"no {target}")

    client = _with_tiers(app, gone)
    refused = client.post("/p/ai/assess/run", json={"target": "VULN-7"})
    assert (refused.status_code, refused.json()) == (404, {"detail": "no VULN-7"})
    client = _with_tiers(app, lambda task, target: {"expert": {"profile": "good"}})
    refused = client.post("/p/ai/assess/run", json={"target": "VULN-7"})
    assert refused.status_code == 500 and "unknown tier 'expert'" in refused.json()["detail"], refused.text
    assert app.state.runs == []


def test_a_profile_chosen_in_the_panel_is_sent_beside_the_tiers(app):
    client = _with_tiers(app, lambda task, target: TIERS)
    assert client.post("/p/ai/assess", json={"mode": "ai", "llm": "good"}).status_code == 200
    client.post("/p/ai/assess/run", json={"target": "VULN-1"})
    assert (app.state.runs[0]["llm_profile"], app.state.runs[0]["start_tiers"]) == ("good", TIERS)
