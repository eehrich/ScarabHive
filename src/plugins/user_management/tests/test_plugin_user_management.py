"""The Users API against a real users database under tmp_path: who may call it, what it answers, what it refuses.

The plugin's router is mounted bare (no route security from the config), so every refusal here is the plugin's own.
"""
from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_system.auth import database
from agent_system.auth.models import UserCreate, UserRole, UserUpdate
from agent_system.auth.security import create_access_token, verify_password
from agent_system.config.models import AgentSystemConfig, AuthConfig, ToolServerConfig
from plugins.user_management.plugin import PLUGIN_FACTORY

PUBLIC = {"id", "username", "email", "full_name", "role", "is_active", "created_at", "last_login", "has_api_key"}
PASSWORD = "correct-horse"


@pytest.fixture
def db(tmp_path, monkeypatch):
    users = database.UserDatabase(tmp_path / "users.db")
    monkeypatch.setattr(database, "_db", users)
    monkeypatch.setenv("AGENT_DATA_DIR", str(tmp_path))  # what is removed with a user is not this checkout's
    for name, role, active in [("root", UserRole.ADMIN, True), ("ada", UserRole.ADMIN, True), ("bob", UserRole.USER, True),
                               ("idle", UserRole.ADMIN, False)]:
        users.create_user(UserCreate(username=name, email=f"{name}@example.com", password=PASSWORD, role=role, is_active=active))
    users.generate_user_api_key(users.get_user_by_username("ada").id)
    return users


def client(auth_enabled: bool = True) -> TestClient:
    plugin = PLUGIN_FACTORY("user_management", AgentSystemConfig(auth=AuthConfig(enabled=auth_enabled)), ToolServerConfig())
    app = FastAPI()
    app.include_router(plugin.get_web_router())
    return TestClient(app)


def token_claims(name: str) -> dict:
    """What login signs: the name and the account's id (None for a name without an account)."""
    account = database.get_db().get_user_by_username(name)
    return {"sub": name, "user_id": account.id if account else None, "role": "admin"}


def as_user(name: str, **claims) -> dict:
    token = create_access_token({**token_claims(name), **claims}, expires_delta=timedelta(minutes=5))
    return {"Authorization": f"Bearer {token}"}


def ids(db) -> SimpleNamespace:
    return SimpleNamespace(**{name: db.get_user_by_username(name).id for name in ("root", "ada", "bob", "idle")})


def snapshot(db) -> list:
    return [(u.username, u.email, u.full_name, u.role, u.is_active, u.hashed_password) for u in db.list_users(limit=100)]


def test_an_admin_lists_every_account_without_credentials(db):
    answer = client().get("/plugins/user_management/users", headers=as_user("root"))
    assert answer.status_code == 200
    body = answer.json()
    assert body["me"] == ids(db).root
    assert sorted(user["username"] for user in body["users"]) == ["ada", "bob", "idle", "root"]
    assert all(set(user) == PUBLIC for user in body["users"])
    assert {user["username"]: user["has_api_key"] for user in body["users"]} == {"root": False, "ada": True, "bob": False, "idle": False}
    assert "$2b$" not in answer.text


@pytest.mark.parametrize("who, status", [
    ("nobody", 401),
    ("a user", 403),
    ("a user whose token claims admin", 403),
    ("an inactive admin", 401),
    ("a refresh token", 401),
    ("a deleted admin", 401),
    ("an admin's API key", 401),
])
def test_the_plugin_refuses_everyone_but_an_active_admin(db, who, status):
    headers = {
        "nobody": {},
        "a user": as_user("bob", role="user"),
        "a user whose token claims admin": as_user("bob"),
        "an inactive admin": as_user("idle"),
        "a refresh token": {"Authorization": "Bearer " + create_access_token(token_claims("root"), token_type="refresh")},
        "a deleted admin": as_user("gone"),
        "an admin's API key": {"X-API-Key": db.generate_user_api_key(ids(db).root)} if who == "an admin's API key" else {},
    }[who]
    web = client()
    target = ids(db).ada
    before = snapshot(db)
    answers = [
        web.get("/plugins/user_management/users", headers=headers),
        web.post("/plugins/user_management/users", headers=headers,
                 json={"username": "mallory", "email": "m@example.com", "password": PASSWORD, "role": "admin"}),
        web.put(f"/plugins/user_management/users/{target}", headers=headers, json={"role": "guest", "password": "taken-over"}),
        web.delete(f"/plugins/user_management/users/{target}", headers=headers),
        web.delete(f"/plugins/user_management/users/{target}/data", headers=headers),
    ]
    assert [answer.status_code for answer in answers] == [status] * 5
    assert snapshot(db) == before


def test_with_authentication_off_the_api_refuses_and_the_page_says_so(db):
    web = client(auth_enabled=False)
    before = snapshot(db)
    assert web.get("/plugins/user_management/users", headers=as_user("root")).status_code == 403
    assert web.delete(f"/plugins/user_management/users/{ids(db).bob}", headers=as_user("root")).status_code == 403
    assert snapshot(db) == before
    page = web.get("/plugins/user_management/")
    assert page.status_code == 200 and "Authentication is off" in page.text
    assert "panel.js" not in page.text and 'id="users"' not in page.text
    enabled = client().get("/plugins/user_management/")
    assert "Authentication is off" not in enabled.text and "/plugins/user_management/static/panel.js" in enabled.text


def test_an_admin_cannot_lock_themselves_out(db):
    web = client()
    root = ids(db).root
    refusals = [
        web.put(f"/plugins/user_management/users/{root}", headers=as_user("root"), json={"role": "user"}),
        web.put(f"/plugins/user_management/users/{root}", headers=as_user("root"), json={"role": "guest", "email": "r@example.com"}),
        web.put(f"/plugins/user_management/users/{root}", headers=as_user("root"), json={"is_active": False}),
        web.delete(f"/plugins/user_management/users/{root}", headers=as_user("root")),
    ]
    assert [answer.status_code for answer in refusals] == [409] * 4
    me = db.get_user_by_id(root)
    assert (me.role, me.is_active, me.email) == (UserRole.ADMIN, True, "root@example.com")
    kept = web.put(f"/plugins/user_management/users/{root}", headers=as_user("root"),
                   json={"role": "admin", "is_active": True, "full_name": "Root"})
    assert kept.status_code == 200 and db.get_user_by_id(root).full_name == "Root"


def test_a_new_password_ends_that_accounts_logins_but_keeps_the_admin_who_set_their_own(db):
    web = client()
    users = "/plugins/user_management/users"
    bob, root, before = ids(db).bob, ids(db).root, as_user("root")

    others = web.put(f"{users}/{bob}", headers=before, json={"password": "for-bob-123"})
    own = web.put(f"{users}/{root}", headers=before, json={"password": "for-root-123"})

    assert others.status_code == own.status_code == 200
    assert "access_token" not in others.cookies  # bob's logins end; the admin gets none of his
    assert web.get(users, headers=before).status_code == 401  # the token from before the own change
    fresh = own.cookies.get("access_token")
    assert fresh and web.get(users, headers={"Authorization": f"Bearer {fresh}"}).status_code == 200


def test_an_admin_whose_own_password_is_reset_meanwhile_does_not_overwrite_it(db, monkeypatch):
    """As PATCH /auth/me: a reset from another process landing after the admin's login was checked stands, and the
    login it ended gets no fresh cookie."""
    root = ids(db).root
    real = db.update_user

    def overtaken(user_id, update, **kwargs):
        real(user_id, UserUpdate(password="set-elsewhere-1"))  # another process's reset, just before this change
        return real(user_id, update, **kwargs)

    monkeypatch.setattr(db, "update_user", overtaken)
    answer = client().put(f"/plugins/user_management/users/{root}", headers=as_user("root"),
                          json={"password": "for-root-123"})

    assert answer.status_code == 409, answer.text
    assert "access_token" not in answer.cookies
    assert verify_password("set-elsewhere-1", db.get_user_by_id(root).hashed_password)


def test_another_admin_can_be_demoted_deactivated_and_deleted(db, tmp_path, monkeypatch):
    from agent_system.services import user_data
    sessions = tmp_path / "sessions"
    (sessions / "ada").mkdir(parents=True)
    (sessions / "ada" / "s1.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(user_data, "_sessions_root", lambda root=None: sessions)
    web = client()
    ada = ids(db).ada
    assert web.put(f"/plugins/user_management/users/{ada}", headers=as_user("root"), json={"role": "user"}).status_code == 200
    assert web.put(f"/plugins/user_management/users/{ada}", headers=as_user("root"), json={"is_active": False}).status_code == 200
    assert (db.get_user_by_id(ada).role, db.get_user_by_id(ada).is_active) == (UserRole.USER, False)
    deleted = web.delete(f"/plugins/user_management/users/{ada}", headers=as_user("root")).json()
    assert deleted["deleted"] == ada and deleted["removed"]["sessions"] == 1
    assert deleted["summary"].startswith("Removed 1 sessions")
    assert db.get_user_by_id(ada) is None and not (sessions / "ada").exists()  # her sessions went with her
    assert web.delete(f"/plugins/user_management/users/{ada}", headers=as_user("root")).status_code == 404
    assert web.put(f"/plugins/user_management/users/{ada}", headers=as_user("root"), json={"full_name": "x"}).status_code == 404


def test_an_admin_removes_a_users_data_and_the_account_stays(db, tmp_path, monkeypatch):
    from agent_system import paths
    from agent_system.services import user_data

    class Locked:
        def remove_user_data(self, username, session_ids):
            raise RuntimeError("store locked")

    locked = Locked()
    monkeypatch.setattr(user_data, "_holders", {"locked": locked})
    monkeypatch.setattr(paths, "data_path", tmp_path.joinpath)
    sessions = tmp_path / "sessions"
    (sessions / "ada").mkdir(parents=True)
    (sessions / "ada" / "s1.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(user_data, "_sessions_root", lambda root=None: sessions)
    web = client()
    ada, root = ids(db).ada, ids(db).root

    answer = web.delete(f"/plugins/user_management/users/{ada}/data", headers=as_user("root"))

    assert answer.status_code == 200, answer.text
    assert answer.json()["removed"]["sessions"] == 1 and answer.json()["summary"].startswith("Removed 1 sessions")
    assert db.get_user_by_id(ada) is not None and not (sessions / "ada").exists()
    assert [entry["kept"] for entry in user_data.pending_removals()] == [True]   # what comes later is not removed
    assert web.delete(f"/plugins/user_management/users/{root}/data", headers=as_user("root")).status_code == 409
    assert web.delete("/plugins/user_management/users/9999/data", headers=as_user("root")).status_code == 404


def test_creating_validates_and_answers_without_credentials(db):
    web = client()
    new = {"username": "carol", "email": "carol@example.com", "password": PASSWORD, "full_name": "Carol", "role": "guest",
           "is_active": False}
    created = web.post("/plugins/user_management/users", headers=as_user("root"), json=new)
    assert created.status_code == 200 and set(created.json()) == PUBLIC and created.json()["has_api_key"] is False
    carol = db.get_user_by_username("carol")
    assert (carol.role, carol.is_active, carol.api_key) == (UserRole.GUEST, False, None)
    assert verify_password(PASSWORD, carol.hashed_password)
    refused = {
        "duplicate username": ({**new, "email": "other@example.com"}, 409),
        "duplicate email": ({**new, "username": "carol2"}, 409),
        "short password": ({**new, "username": "dave", "email": "d@example.com", "password": "seven77"}, 422),
        "password over 72 bytes": ({**new, "username": "dave", "email": "d@example.com", "password": "€" * 25}, 422),
        "unknown role": ({**new, "username": "dave", "email": "d@example.com", "role": "superuser"}, 422),
        "role in capitals": ({**new, "username": "dave", "email": "d@example.com", "role": "ADMIN"}, 422),
        "bad email": ({**new, "username": "dave", "email": "not-an-email"}, 422),
        "bad username": ({**new, "username": "da ve", "email": "d@example.com"}, 422),
        "a hash of its own": ({**new, "username": "dave", "email": "d@example.com", "hashed_password": "$2b$12$forged"}, 422),
        "a key of its own": ({**new, "username": "dave", "email": "d@example.com", "api_key": "forged"}, 422),
    }
    for name, (body, status) in refused.items():
        assert web.post("/plugins/user_management/users", headers=as_user("root"), json=body).status_code == status, name
    assert db.get_user_by_username("dave") is None and db.count_users() == 5


def test_updating_changes_only_what_is_sent_and_validates_it(db):
    web = client()
    bob = ids(db).bob
    url = f"/plugins/user_management/users/{bob}"
    changed = web.put(url, headers=as_user("root"), json={"full_name": "Bob B"})
    assert changed.status_code == 200 and set(changed.json()) == PUBLIC and "$2b$" not in changed.text
    after = db.get_user_by_id(bob)
    assert (after.full_name, after.email, after.role, after.is_active) == ("Bob B", "bob@example.com", UserRole.USER, True)
    assert verify_password(PASSWORD, after.hashed_password)
    for body, status in [({"password": "seven77"}, 422), ({"password": "€" * 25}, 422), ({"role": "owner"}, 422),
                         ({"email": "ada@example.com"}, 409), ({"email": "nope"}, 422)]:
        assert web.put(url, headers=as_user("root"), json=body).status_code == status, body
    assert verify_password(PASSWORD, db.get_user_by_id(bob).hashed_password)
    assert db.get_user_by_id(bob).email == "bob@example.com"
    assert web.put(url, headers=as_user("root"), json={"password": "a-new-secret"}).status_code == 200
    assert verify_password("a-new-secret", db.get_user_by_id(bob).hashed_password)


def test_state_changes_take_json_only(db):
    web = client()
    before = snapshot(db)
    body = '{"username": "mallory", "email": "m@example.com", "password": "correct-horse", "role": "admin"}'
    plain = web.post("/plugins/user_management/users", headers={**as_user("root"), "Content-Type": "text/plain"}, content=body)
    untyped = web.post("/plugins/user_management/users", headers=as_user("root"), content=body)
    form = web.post("/plugins/user_management/users", headers=as_user("root"),
                    data={"username": "mallory", "email": "m@example.com", "password": PASSWORD, "role": "admin"})
    put = web.put(f"/plugins/user_management/users/{ids(db).bob}", headers={**as_user("root"), "Content-Type": "text/plain"},
                  content='{"role": "admin"}')
    # untyped: fastapi refuses a body without a Content-Type itself since 0.13x (strict_content_type); before, it read
    # it as JSON and only create_user's own check answered, with 415
    assert [plain.status_code, untyped.status_code, form.status_code, put.status_code] == [422, 422, 422, 422]
    assert snapshot(db) == before
