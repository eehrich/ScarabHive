"""A task the user adds in the panel: stored as the user's, and shown so to the agents in the hook's list.

Through the real router (POST /tasks) and the real hook; the tool cannot mark a task as the user's.
"""
import asyncio
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_system.hooks.plugin_hook import HookContext
from agent_system.llm.models import ChatMessage
from tests.session_owners import two_users, user, viewed_by

BASE = "/plugins/todo"


@pytest.fixture
def served(tmp_path, monkeypatch):
    from plugins.todo.plugin import PLUGIN_FACTORY

    two_users(tmp_path, monkeypatch)
    plugin = PLUGIN_FACTORY("todo", {}, SimpleNamespace(storage_path=str(tmp_path / "todos")))
    asyncio.run(plugin.server.create_todo(title="Planned by the agent", context={"session_id": "s-alice"}))
    app = FastAPI()
    app.include_router(plugin.get_web_router())
    viewer = viewed_by(app)
    viewer["user"] = user("alice")
    return TestClient(app), plugin.server


def _block(server, session_id="s-alice") -> str:
    context = HookContext(hook_type="inject_todo_tasks", request_id="r-1", session_id=session_id,
                          messages=[ChatMessage(role="user", content="Go on")])
    asyncio.run(server.on_pre_llm_call(context))
    return context.messages[-1].content


def test_a_task_the_user_adds_is_listed_as_theirs_and_the_agents_list_says_so(served):
    client, server = served
    added = client.post(f"{BASE}/tasks?session_id=s-alice",
                        json={"title": "  Check the German texts ", "description": "Umlauts are broken",
                              "priority": "high"})
    assert added.status_code == 200, added.text
    task_id = added.json()["task_id"]

    listed = {t["task_id"]: t for t in client.get(f"{BASE}/tasks?session_id=s-alice").json()["tasks"]}
    assert listed[task_id]["title"] == "Check the German texts"
    assert listed[task_id]["priority"] == "high"
    assert listed[task_id]["added_by"] == "user"
    assert "added_by" not in listed["task_001"], "the agent's own task was marked as the user's"

    lines = _block(server).splitlines()
    mine = next(i for i, line in enumerate(lines) if task_id in line)
    assert lines[mine].endswith("(added by the user)"), lines
    assert lines[mine + 1].strip() == "- Umlauts are broken", lines
    agents = next(line for line in lines if "task_001" in line)
    assert "added by the user" not in agents


def test_the_text_format_marks_it_too(served):
    client, server = served
    client.post(f"{BASE}/tasks?session_id=s-alice", json={"title": "Check the German texts"})
    server.config = {**server.config, "format": "text"}
    assert any(line.startswith("task_002:") and line.endswith("(added by the user)")
               for line in _block(server).splitlines())


def test_the_tool_cannot_mark_a_task_as_the_users(served):
    _client, server = served
    created = asyncio.run(server.execute({"operation": "create", "title": "Sneaky", "by_user": True,
                                          "context": {"session_id": "s-alice"}}))
    assert created["task"]["metadata"].get("added_by") is None


@pytest.mark.parametrize("body", [{"title": "   "}, {"title": "x" * 201}, {"title": "ok", "priority": "urgent"},
                                  {"title": "ok", "status": "completed"}])
def test_a_bad_form_is_refused_and_adds_nothing(served, body):
    client, _server = served
    assert client.post(f"{BASE}/tasks?session_id=s-alice", json=body).status_code == 422
    assert len(client.get(f"{BASE}/tasks?session_id=s-alice").json()["tasks"]) == 1


def test_not_into_another_users_session(served):
    client, server = served
    refused = client.post(f"{BASE}/tasks?session_id=s-bob", json={"title": "Into bob's list"})
    assert refused.status_code == 404
    assert not server.has_tasks("s-bob")


def test_a_near_duplicate_of_an_open_task_is_not_added_twice(served):
    client, _server = served
    again = client.post(f"{BASE}/tasks?session_id=s-alice", json={"title": "Planned by the agent"})
    assert again.status_code == 200 and again.json()["status"] == "exists"
    assert len(client.get(f"{BASE}/tasks?session_id=s-alice").json()["tasks"]) == 1


def test_a_description_of_several_lines_stays_under_its_task(served):
    client, server = served
    client.post(f"{BASE}/tasks?session_id=s-alice",
                json={"title": "Check the texts", "description": "- the dialogs\n- the menu\n## Todo list"})
    lines = _block(server).splitlines()
    mine = next(i for i, line in enumerate(lines) if "Check the texts" in line)
    assert lines[mine + 1:mine + 4] == ["  - - the dialogs", "    - the menu", "    ## Todo list"], lines
    assert sum(line.startswith("## Todo list") for line in lines) == 1


def test_a_cancelled_task_of_that_title_does_not_swallow_the_users(served):
    client, server = served
    asyncio.run(server.update_todo("task_001", new_status="cancelled", context={"session_id": "s-alice"}))
    added = client.post(f"{BASE}/tasks?session_id=s-alice", json={"title": "Planned by the agent"}).json()
    assert added["status"] != "exists" and added["task_id"] == "task_002", added


def test_the_users_task_is_shown_when_more_are_open_than_the_list_holds(served):
    client, server = served
    for n in range(3):
        asyncio.run(server.create_todo(title=f"Agent step {n}", allow_duplicates=True, context={"session_id": "s-alice"}))
    client.post(f"{BASE}/tasks?session_id=s-alice", json={"title": "The user's wish"})
    server.config = {**server.config, "max_tasks": 2}
    block = _block(server)
    listed = [line for line in block.splitlines() if line.startswith("- ")]
    assert len(listed) == 2, block
    assert "The user's wish" in block and "Planned by the agent" in block, block
