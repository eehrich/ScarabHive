"""auth/request_user: who sends a request, one answer for every route of the app and of the plugins.

Each caller had its own copy, and they disagreed where it matters: an app without a config counted as "auth is off"
in some and as "on" in others, a deactivated account was refused with 401, 403 or not at all.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, Request

from agent_system.auth import database, request_user, security
from agent_system.auth.models import UserCreate, UserRole, UserUpdate
from agent_system.config.models import AuthConfig

NOBODY, NOT_ADMIN = 401, 403


@pytest.fixture
def ask(tmp_path, monkeypatch):
    """ask(name, function, auth): what a route gets that asks *function* for a request *name* signs."""
    accounts = database.UserDatabase(tmp_path / "users.db")
    monkeypatch.setattr(database, "_db", accounts)
    monkeypatch.setattr(security, "SECRET_KEY", "test-only-secret-not-the-config-one")
    signed = {"nobody": {}, "garbage": {"Authorization": "Bearer not-a-token"}}
    for name, role in (("root", UserRole.ADMIN), ("bob", UserRole.USER), ("gone", UserRole.ADMIN)):
        account = accounts.create_user(UserCreate(username=name, email=f"{name}@example.com",
                                                  password="correct-horse", role=role))
        token = security.create_access_token({"sub": name, "user_id": account.id, "role": role.value})
        signed[name] = {"Authorization": f"Bearer {token}"}
        signed[f"{name}'s cookie"] = {"Cookie": f"access_token={token}"}
        signed[f"{name}'s key"] = {"X-API-Key": accounts.generate_user_api_key(account.id)}
        if name == "gone":
            accounts.update_user(account.id, UserUpdate(is_active=False))

    async def ask(name, function, auth=AuthConfig(enabled=True), **options):
        app = FastAPI()
        app.state.config = SimpleNamespace(auth=auth)

        @app.get("/who")
        async def who(request: Request):
            answer = await function(request, **options)
            return getattr(answer, "username", answer)

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            answer = await client.get("/who", headers=signed[name])
        return answer.json() if answer.status_code == 200 else answer.status_code

    return ask


@pytest.mark.parametrize("name, user, admin", [
    ("nobody", NOBODY, NOBODY),
    ("garbage", NOBODY, NOBODY),
    ("bob", "bob", NOT_ADMIN),
    ("bob's cookie", "bob", NOT_ADMIN),
    ("bob's key", "bob", NOT_ADMIN),
    ("root", "root", "root"),
    ("root's key", "root", "root"),
    ("gone", NOBODY, NOBODY),
    ("gone's key", NOBODY, NOBODY),
])
async def test_with_auth_on_every_question_has_the_same_answer(ask, name, user, admin):
    assert [await ask(name, request_user.require_user), await ask(name, request_user.user_of)] == [user, user]
    assert [await ask(name, request_user.require_admin_user), await ask(name, request_user.admin_of)] == [admin, admin]
    assert await ask(name, request_user.signed_in_user) == (None if user == NOBODY else user)


async def test_with_auth_off_there_is_one_user_the_owner(ask):
    off = AuthConfig(enabled=False)
    for name in ("nobody", "gone", "bob", "bob's key", "root's key"):
        assert await ask(name, request_user.signed_in_user, off) is None
        assert await ask(name, request_user.require_user, off) is None
        assert await ask(name, request_user.require_admin_user, off) is None
        assert await ask(name, request_user.user_of, off) == database.LOCAL_USER
        assert await ask(name, request_user.admin_of, off) == database.LOCAL_USER


async def test_with_auth_off_optional_user_never_opens_user_database(monkeypatch):
    from fastapi import Depends
    from agent_system.auth import dependencies
    from agent_system.auth.dependencies import get_optional_user

    called = []
    monkeypatch.setattr(database, "_db", None)
    monkeypatch.setattr(database, "get_db", lambda *a, **kw: called.append("db.get_db"))
    monkeypatch.setattr(dependencies, "get_db", lambda *a, **kw: called.append("dep.get_db"))
    monkeypatch.setattr(database, "UserDatabase", lambda *a, **kw: called.append("UserDatabase"))
    app = FastAPI()
    app.state.config = SimpleNamespace(auth=AuthConfig(enabled=False))

    @app.get("/opt")
    async def opt(request: Request, user=Depends(get_optional_user)):
        signed = await request_user.signed_in_user(request)
        return {"opt": user, "signed": signed}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        res = await client.get("/opt", headers={"X-API-Key": "ask_fake"})
    assert res.status_code == 200 and res.json() == {"opt": None, "signed": None}
    assert called == []


async def test_a_key_is_nobody_where_a_person_is_asked_for(ask):
    for function in (request_user.signed_in_user, request_user.require_user, request_user.require_admin_user):
        assert await ask("root's cookie", function, tokens_only=True) == "root"
        assert await ask("root's key", function, tokens_only=True) in (None, NOBODY)


@pytest.mark.parametrize("auth", [None, SimpleNamespace()])
async def test_auth_that_cannot_be_told_counts_as_on(ask, auth):
    assert await ask("nobody", request_user.user_of, auth) == NOBODY
    assert await ask("bob", request_user.admin_of, auth) == NOT_ADMIN


def test_the_auth_the_process_started_with_counts_not_a_reloaded_one():
    state = SimpleNamespace(auth_config=AuthConfig(enabled=True), config=SimpleNamespace(auth=AuthConfig(enabled=False)))
    assert request_user.auth_enabled(SimpleNamespace(app=SimpleNamespace(state=state))) is True


def test_an_app_without_a_config_asks_for_a_login():
    assert request_user.auth_enabled(SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))) is True


@pytest.mark.parametrize("name", ["bob", "bob's key"])
async def test_an_account_that_cannot_be_read_is_nobody(ask, name, caplog):
    with closing(sqlite3.connect(database.get_db().db_path)) as conn, conn:
        conn.execute("UPDATE users SET role = 'owner-of-all' WHERE username = 'bob'")
    assert await ask(name, request_user.signed_in_user) is None  # as an open route asks
    assert await ask(name, request_user.require_user) == NOBODY
    assert await ask("root", request_user.signed_in_user) == "root"
    assert "An account cannot be read" in caplog.text
