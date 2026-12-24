"""A user takes what is kept for them along as one zip, and an admin removes it while the account stays
(services/user_data.py)."""
from __future__ import annotations

import io
import json
import weakref
import zipfile

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_system import app_state, paths
from agent_system.api.admin_endpoints import router as admin_router
from agent_system.api.auth_endpoints import router as auth_router
from agent_system.auth import database, security
from agent_system.auth.models import UserCreate, UserRole
from agent_system.run_events import RunEventStore
from agent_system.services import background_job_manager, user_data
from agent_system.services.session_manager import SessionManager

PASSWORD = "correct-horse"
CHAT = [{"role": "user", "content": "Where is the release plan?"},
        {"role": "assistant", "content": "In docs/release.md."}]


class Part:
    """A plugin's export: what it hands over, and who it was asked for."""

    def __init__(self, answer=None, fail: bool = False) -> None:
        self.answer = answer if answer is not None else {"lists.json": {"tasks": ["ship"]}}
        self.fail = fail
        self.calls: list[tuple[str, list[str]]] = []

    def remove_user_data(self, username, session_ids):  # every holder can remove
        return 0

    async def export_user_data(self, username, session_ids):
        self.calls.append((username, sorted(session_ids)))
        if self.fail:
            raise RuntimeError("store locked")
        return self.answer


@pytest.fixture(autouse=True)
def holders(monkeypatch, tmp_path):
    monkeypatch.setattr(user_data, "_holders", weakref.WeakValueDictionary())
    monkeypatch.setattr(paths, "data_path", tmp_path.joinpath)  # not the data directory of this checkout


@pytest.fixture
def store(tmp_path):
    """Eve: a session with a conversation, an empty one, a backup, an archived conversation, a handed-over
    file. Bob: a session of his own, which no export of Eve's may carry."""
    eve = tmp_path / "sessions" / "Eve"
    eve.mkdir(parents=True)
    (eve / "s1.json").write_text(json.dumps({"session_id": "s1", "agent_name": "coder", "messages": CHAT}),
                                 encoding="utf-8")
    (eve / "s2.json").write_text(json.dumps({"session_id": "s2", "messages": []}), encoding="utf-8")
    (eve / ".backup_s0_1700000000.json").write_text("{}", encoding="utf-8")
    (eve / "index.json").write_text("{}", encoding="utf-8")
    bob = tmp_path / "sessions" / "bob"
    bob.mkdir()
    (bob / "b1.json").write_text(json.dumps({"session_id": "b1", "messages": [{"role": "user", "content": "secret"}]}),
                                 encoding="utf-8")
    month = tmp_path / "session_archive" / "Eve" / "2026-10"
    month.mkdir(parents=True)
    with zipfile.ZipFile(month / "a1.zip", "w") as archive:
        archive.writestr("a1.json", "{}")
    files = tmp_path / "session_files" / "Eve" / "s1"
    files.mkdir(parents=True)
    (files / "plan.pdf").write_bytes(b"%PDF")
    return tmp_path


async def export(store, name="eve"):
    target = io.BytesIO()
    result = await user_data.export_user_data(name, {"username": name}, target, sessions_root=store / "sessions")
    target.seek(0)
    return result, zipfile.ZipFile(target)


async def test_the_export_holds_the_account_sessions_transcripts_archive_files_and_plugin_parts(store):
    part = Part()
    user_data.register_user_data_holder("todo", part)

    result, zipped = await export(store)

    names = set(zipped.namelist())
    assert {"account.json", "README.txt", "sessions/s1.json", "sessions/s2.json", "sessions/.backup_s0_1700000000.json",
            "sessions/s1.md", "archive/2026-10/a1.zip", "files/s1/plan.pdf", "plugins/todo/lists.json"} <= names
    assert "sessions/s2.md" not in names  # no conversation, no transcript
    assert not any("b1" in name for name in names)
    assert "docs/release.md" in zipped.read("sessions/s1.md").decode()
    assert json.loads(zipped.read("plugins/todo/lists.json")) == {"tasks": ["ship"]}
    assert part.calls == [("eve", ["a1", "s0", "s1", "s2"])]
    assert (result.transcripts, result.handed_files, result.plugins, result.errors) == (1, 1, {"todo": 1}, [])


async def test_a_plugin_that_fails_or_names_a_path_out_of_its_folder_is_named_in_the_readme(store):
    failing, sneaky = Part(fail=True), Part({"../account.json": "{}", "fine.txt": "ok"})  # held: the registry is weak
    user_data.register_user_data_holder("memory", failing)
    user_data.register_user_data_holder("sneaky", sneaky)

    result, zipped = await export(store)

    readme = zipped.read("README.txt").decode()
    assert "plugin memory: store locked" in readme and "'../account.json' is no file name" in readme
    assert zipped.read("plugins/sneaky/fine.txt") == b"ok"
    assert [name for name in zipped.namelist() if name == "account.json"] == ["account.json"]
    assert len(result.errors) == 2


# -- through the API ---------------------------------------------------------------------------------


@pytest.fixture
def web(store, tmp_path, monkeypatch):
    users = database.UserDatabase(tmp_path / "users.db")
    monkeypatch.setattr(database, "_db", users)
    monkeypatch.setattr(security, "SECRET_KEY", "test-only-secret-not-the-config-one")
    monkeypatch.setattr(user_data, "_sessions_root", lambda root=None: store / "sessions")
    for name, role in [("root", UserRole.ADMIN), ("eve", UserRole.USER), ("bob", UserRole.USER)]:
        users.create_user(UserCreate(username=name, email=f"{name}@example.com", password=PASSWORD, role=role))
    app = FastAPI()
    app.include_router(admin_router)
    app.include_router(auth_router)
    return app, users


def signed_in(app, name: str) -> TestClient:
    client = TestClient(app, raise_server_exceptions=False)
    token = client.post("/auth/login", json={"username": name, "password": PASSWORD}).json()["access_token"]
    client.headers["Authorization"] = f"Bearer {token}"
    return client


def test_a_user_downloads_their_own_data_and_nobody_elses(web):
    app, _ = web
    answer = signed_in(app, "eve").get("/auth/me/export")
    assert answer.status_code == 200, answer.text
    assert answer.headers["content-type"] == "application/zip"
    assert 'filename="scarabhive-eve-' in answer.headers["content-disposition"]
    zipped = zipfile.ZipFile(io.BytesIO(answer.content))
    account = json.loads(zipped.read("account.json"))
    assert account["username"] == "eve" and "preferences" in account
    assert not any("password" in key for key in account)
    assert "sessions/s1.md" in zipped.namelist()
    assert not any("b1" in name for name in zipped.namelist())

    bobs = zipfile.ZipFile(io.BytesIO(signed_in(app, "bob").get("/auth/me/export").content))
    assert "sessions/b1.json" in bobs.namelist() and "sessions/s1.json" not in bobs.namelist()


def test_without_signing_in_there_is_no_export(web):
    app, _ = web
    assert TestClient(app).get("/auth/me/export").status_code == 401


def test_an_admin_removes_a_users_data_and_the_account_stays(web, store):
    app, users = web
    client = signed_in(app, "root")
    eve = users.get_user_by_username("eve")

    answer = client.post(f"/admin/users/{eve.id}/remove-data")

    assert answer.status_code == 200, answer.text
    assert "2 sessions" in answer.json()["message"] and "the account eve stays" in answer.json()["message"]
    assert not (store / "sessions" / "Eve").exists() and not (store / "session_archive" / "Eve").exists()
    assert users.get_user_by_username("eve") is not None
    assert (store / "sessions" / "bob" / "b1.json").exists()


def test_an_admin_cannot_remove_their_own_data_there_nor_anyone_elses_without_being_admin(web, store):
    app, users = web
    root = users.get_user_by_username("root")
    assert signed_in(app, "root").post(f"/admin/users/{root.id}/remove-data").status_code == 400
    eve = users.get_user_by_username("eve")
    assert signed_in(app, "bob").post(f"/admin/users/{eve.id}/remove-data").status_code == 403
    assert (store / "sessions" / "Eve" / "s1.json").exists()


async def test_a_file_that_cannot_be_read_is_named_and_the_rest_is_exported(store, monkeypatch):
    (store / "sessions" / "Eve" / ".index.json.mutex").write_bytes(b"")
    real_write = zipfile.ZipFile.write

    def write(self, filename, *args, **kwargs):
        if str(filename).endswith(("s2.json", ".mutex")):
            raise PermissionError(13, "open in another process")
        return real_write(self, filename, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "write", write)
    result, exported = await export(store)

    assert [error.split(":")[0] for error in result.errors] == ["sessions/s2.json"]
    assert "sessions/s1.json" in exported.namelist() and "files/s1/plan.pdf" in exported.namelist()
    assert "sessions/s2.json" in exported.read("README.txt").decode("utf-8")


async def test_the_export_holds_what_the_users_agent_runs_said_and_nobody_elses(store):
    runs = RunEventStore(store / "run_events" / "run_events.db")
    for who, run_id in (("Eve", "s1"), ("bob", "b1")):
        runs.append(run_id, "run.started", agent="a", who=who, title=f"asked by {who}", source="chat")
        runs.append(run_id, "run.done", payload={"summary": f"told {who}"})

    result, exported = await export(store)

    [run] = json.loads(exported.read("runs.json"))
    assert result.runs == 1 and run["title"] == "asked by Eve"
    assert run["events"][-1]["payload"] == {"summary": "told Eve"}
    assert "bob" not in exported.read("runs.json").decode("utf-8")


async def test_no_plugin_is_asked_for_a_session_that_is_another_users_now(store):
    """Eve archived "a1"; the id was free, and Bob has it since."""
    (store / "sessions" / "bob" / "a1.json").write_text('{"messages": []}', encoding="utf-8")
    part = Part()
    user_data.register_user_data_holder("todo", part)

    await export(store)

    assert part.calls == [("eve", ["s0", "s1", "s2"])]


async def test_no_plugin_is_asked_for_a_session_another_user_has_just_begun(store, monkeypatch):
    """Eve deleted "s0"; Bob's first run under the id has no file yet."""
    class Jobs:
        async def active_sessions(self):
            return {"s0": {"user_id": "bob"}, "s1": {"user_id": "eve"}}

    monkeypatch.setattr(app_state, "session_manager", SessionManager(str(store / "sessions")))
    monkeypatch.setattr(background_job_manager, "get_background_job_manager", Jobs)
    part = Part()
    user_data.register_user_data_holder("todo", part)

    await export(store)

    assert part.calls == [("eve", ["a1", "s1", "s2"])]
