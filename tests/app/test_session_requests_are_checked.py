"""What the session routes make of a request that names a session they cannot serve, or changes it as it must not.

The real build_app, with authentication off and on; on, signed in against a user store of the test's own.
"""
from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from agent_system.auth.security import create_access_token
from agent_system.config.models import AuthConfig
from live_accounts import signing_key

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


class _Off:
    def __get__(self, obj, objtype=None):
        return False

    def __set__(self, obj, value):
        pass


@pytest.fixture(params=["auth off", "auth on"])
def api(request, tmp_path, monkeypatch):
    from agent_system import app as app_mod
    from agent_system.auth import database
    from agent_system.auth.models import UserCreate, UserRole

    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path / "sessions"))
    user, headers = "anonymous", {}
    if request.param == "auth off":
        monkeypatch.setattr(AuthConfig, "enabled", _Off(), raising=False)
    else:
        users = database.UserDatabase(tmp_path / "users.db")
        monkeypatch.setattr(database, "_db", users)
        monkeypatch.setattr(database, "setup_database", lambda db_path=None: users)
        user = "bob"
        users.create_user(UserCreate(username=user, email="bob@example.com", password="correct-horse",
                                     role=UserRole.USER))
        token = create_access_token({"sub": user, "user_id": users.get_user_by_username(user).id, "role": "user"},
                                    secret_key=signing_key(), algorithm="HS256")
        headers = {"Authorization": f"Bearer {token}"}
    app = app_mod.build_app()
    assert app.state.auth_config.enabled is (request.param == "auth on"), "fixture"
    return SimpleNamespace(app=app, user=user, headers=headers, manager=app.state.session_manager)


def _client(api):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://test",
                             headers=api.headers, timeout=60.0)


async def _stored(api, session_id="s1", **more):
    session = await api.manager.create_session(user_id=api.user, session_id=session_id, agent_name="chat_agent",
                                               llm_profile="default", **more)
    session["messages"] = [{"role": "user", "content": "hello"}]
    await api.manager.save_session(session)


NO_ID = "my chat 1"


@pytest.mark.parametrize("method, path, body", [
    ("GET", "/api/sessions/{id}", None),
    ("PATCH", "/api/sessions/{id}", {"title": "x"}),
    ("PUT", "/api/sessions/{id}", {"title": "x"}),
    ("DELETE", "/api/sessions/{id}", None),
    ("GET", "/api/sessions/{id}/children", None),
    ("GET", "/api/sessions/{id}/files/notes.md", None),
    ("POST", "/api/sessions", {"session_id": "{id}"}),
    ("POST", "/sessions/{id}/append", {"content": "x"}),
    ("GET", "/chat/transcript?session_id={id}", None),
    ("GET", "/chat/context?session_id={id}", None),
    ("GET", "/chat/checkpoints?session_id={id}", None),
    ("GET", "/chat/vars?session_id={id}", None),
    ("POST", "/chat/undo", {"session_id": "{id}"}),
])
async def test_what_is_no_session_id_is_a_bad_request(api, monkeypatch, method, path, body):
    """It was a 500, a 404 or an empty answer, depending on the route."""
    from agent_system.api import chat_routes

    monkeypatch.setattr(chat_routes, "file_rewinder_or_503", object)     # with or without its plugin
    if body is not None:
        body = {key: value.format(id=NO_ID) for key, value in body.items()}
    async with _client(api) as client:
        response = await client.request(method, path.format(id=NO_ID), json=body)

    assert response.status_code == 400, response.text


@pytest.mark.parametrize("method", ["PATCH", "PUT"])
async def test_an_update_that_changes_nothing_says_updated_only_of_a_session_there_is(api, method):
    await _stored(api)
    async with _client(api) as client:
        there = await client.request(method, "/api/sessions/s1", json={})
        unknown = await client.request(method, "/api/sessions/nobodys", json={})

    assert there.status_code == 200, there.text
    assert unknown.status_code == 404, unknown.text


@pytest.mark.parametrize("field, value", [("parent_session", "other"), ("sub_agents", "x"), ("message_count", "many"),
                                          ("tags", 5)])
async def test_an_update_sets_no_metadata_the_server_keeps(api, field, value):
    """Set by a caller, they broke the session list or moved the session out of it."""
    await _stored(api)
    async with _client(api) as client:
        response = await client.patch("/api/sessions/s1", json={"metadata": {field: value, "mine": 1}})
        listed = await client.get("/api/sessions")

    assert response.status_code == 400 and field in response.text, response.text
    assert [row["session_id"] for row in listed.json()] == ["s1"], listed.text
    assert "mine" not in (await api.manager.load_session(api.user, "s1", bypass_cache=True)).get("metadata", {})


async def test_a_session_created_without_an_agent_belongs_to_the_entry_agent(api):
    async with _client(api) as client:
        created = await client.post("/api/sessions", json={"session_id": "bare"})

    assert created.status_code == 201, created.text
    stored = await api.manager.load_session(api.user, "bare", bypass_cache=True)
    entry = api.app.state.agent
    assert stored["agent_name"] == entry.name
    assert stored["llm_profile"] == entry.agent_config.default_llm_profile


@pytest.mark.parametrize("method, path", [("GET", "/api/requests/{id}/status"), ("POST", "/api/requests/{id}/cancel"),
                                          ("POST", "/events/{id}/append")])
async def test_an_endless_request_id_is_refused_unread(api, monkeypatch, method, path):
    """Each prefix of it is looked up for the run it belongs to."""
    from agent_system.services.background_job_manager import BackgroundJobManager

    looked_up = []

    async def get_job(self, request_id):
        looked_up.append(request_id)

    monkeypatch.setattr(BackgroundJobManager, "get_job", get_job)
    async with _client(api) as client:
        response = await client.request(method, path.format(id="a_" * 5000),
                                        json={"content": "x"} if "append" in path else None)

    assert response.status_code == 400, response.text[:200]
    assert len(looked_up) <= 1, "each of its prefixes was looked up"
