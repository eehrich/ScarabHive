"""Deleting an account deletes what was kept under it (services/user_data.py, CRA Annex I part I (2)(m)):
sessions with their backups, the archive, handed-over files and what plugins hold -- and a new account of the
same name does not open the old one's sessions. The session copies a delete keeps go after their retention.
"""
from __future__ import annotations

import json
import os
import time
import weakref
import zipfile

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_system.api.admin_endpoints import router as admin_router
from agent_system.api.auth_endpoints import router as auth_router
from agent_system.auth import database, security
from agent_system.auth.models import UserCreate, UserRole
from agent_system.services import user_data
from agent_system.services.session_archive import SessionArchive
from agent_system.services.session_manager import SessionManager

PASSWORD = "correct-horse"


class Holder:
    """A plugin's part: what it was asked to remove."""

    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[str, list[str]]] = []
        self.fail = fail

    async def remove_user_data(self, username: str, session_ids: list[str]) -> int:
        self.calls.append((username, sorted(session_ids)))
        if self.fail:
            raise RuntimeError("store locked")
        return 3


@pytest.fixture(autouse=True)
def holders(monkeypatch):
    """No plugin some other test built takes part."""
    monkeypatch.setattr(user_data, "_holders", weakref.WeakValueDictionary())


@pytest.fixture
def store(tmp_path):
    """A data directory: sessions, archive, handed-over files -- for Eve, and for Bob who must keep his."""
    sessions = tmp_path / "sessions"
    for user, ids in (("Eve", ["s1", "s2"]), ("bob", ["b1"])):
        folder = sessions / user
        folder.mkdir(parents=True)
        for sid in ids:
            (folder / f"{sid}.json").write_text(json.dumps({"session_id": sid, "user_id": user}), encoding="utf-8")
        (folder / "index.json").write_text("{}", encoding="utf-8")
    (sessions / "Eve" / ".backup_s0_1700000000.json").write_text("{}", encoding="utf-8")
    month = tmp_path / "session_archive" / "Eve" / "2026-10"
    month.mkdir(parents=True)
    with zipfile.ZipFile(month / "a1.zip", "w") as archive:
        archive.writestr("a1.json", "{}")
        archive.writestr("a1_sub.json", "{}")
        archive.writestr("_manifest.json", "{}")
    files = tmp_path / "session_files" / "Eve" / "s1"
    files.mkdir(parents=True)
    (files / "picture.png").write_bytes(b"png")
    return tmp_path


async def remove(store, name="eve", **options):
    return await user_data.remove_user_data(name, sessions_root=store / "sessions", data_dir=store, **options)


async def test_removing_a_user_takes_sessions_backups_archive_and_files_and_leaves_others(store):
    holder = Holder()
    user_data.register_user_data_holder("debugger", holder)

    removal = await remove(store)  # the account's name in another case: one name, as the account database has it

    assert (removal.sessions, removal.backups, removal.archived, removal.handed_files) == (2, 1, 2, 1)
    assert not (store / "sessions" / "Eve").exists()
    assert not (store / "session_archive" / "Eve").exists()
    assert not (store / "session_files" / "Eve").exists()
    assert (store / "sessions" / "bob" / "b1.json").exists()
    assert holder.calls == [("eve", ["a1", "a1_sub", "s1", "s2"])]
    assert removal.plugins == {"debugger": 3} and not removal.pending and not removal.errors
    assert not (store / user_data.LEDGER_NAME).exists()


async def test_a_plugin_that_fails_is_asked_again_at_the_next_start_and_the_others_are_not(store):
    done, failing = Holder(), Holder(fail=True)
    user_data.register_user_data_holder("done", done)
    user_data.register_user_data_holder("failing", failing)

    removal = await remove(store)

    assert removal.pending == ["failing"] and removal.plugins == {"done": 3}
    [entry] = user_data.pending_removals(store)
    assert entry["username"] == "eve" and entry["done"] == ["done"]

    failing.fail = False
    assert await user_data.finish_pending_removals(store) == 1
    assert len(done.calls) == 1 and len(failing.calls) == 2
    assert failing.calls[-1] == ("eve", ["a1", "a1_sub", "s1", "s2"])
    assert not (store / user_data.LEDGER_NAME).exists()


async def test_where_no_plugin_was_built_the_app_removes_their_part_when_it_starts(store):
    removal = await remove(store, plugins_here=False)  # agent-cli users delete
    assert removal.pending == ["plugins"]
    assert not (store / "sessions" / "Eve").exists()

    holder = Holder()
    user_data.register_user_data_holder("todo", holder)
    assert await user_data.finish_pending_removals(store) == 1
    assert holder.calls == [("eve", ["a1", "a1_sub", "s1", "s2"])]
    assert user_data.pending_removals(store) == []


async def test_the_session_manager_forgets_what_was_removed_and_a_late_save_does_not_bring_it_back(store, monkeypatch):
    from agent_system import app_state
    manager = SessionManager(str(store / "sessions"))
    monkeypatch.setattr(app_state, "session_manager", manager)
    await remove(store)
    assert manager.is_deleted("s1") and manager.is_deleted("a1_sub")
    assert not manager.is_deleted("b1")


def test_a_name_that_still_holds_a_deleted_accounts_data_is_refused(store, monkeypatch):
    monkeypatch.setattr(user_data, "_sessions_root", lambda root=None: store / "sessions")
    with pytest.raises(user_data.NameHoldsData, match="agent-cli users purge"):
        user_data.refuse_name_with_data("EVE")
    user_data.refuse_name_with_data("carol")


# -- through the API ---------------------------------------------------------------------------------


@pytest.fixture
def web(store, tmp_path, monkeypatch):
    users = database.UserDatabase(tmp_path / "users.db")
    monkeypatch.setattr(database, "_db", users)
    monkeypatch.setattr(security, "SECRET_KEY", "test-only-secret-not-the-config-one")
    monkeypatch.setattr(user_data, "_sessions_root", lambda root=None: store / "sessions")
    for name, role in [("root", UserRole.ADMIN), ("eve", UserRole.USER)]:
        users.create_user(UserCreate(username=name, email=f"{name}@example.com", password=PASSWORD, role=role))
    app = FastAPI()
    app.include_router(admin_router)
    app.include_router(auth_router)
    client = TestClient(app, raise_server_exceptions=False)
    token = client.post("/auth/login", json={"username": "root", "password": PASSWORD}).json()["access_token"]
    client.headers["Authorization"] = f"Bearer {token}"
    return client, users


def test_the_admin_delete_removes_the_accounts_data_and_says_what_went(web, store):
    client, users = web
    answer = client.delete(f"/admin/users/{users.get_user_by_username('eve').id}")
    assert answer.status_code == 200, answer.text
    assert "2 sessions, 2 archived, 1 backups" in answer.json()["message"]
    assert not (store / "sessions" / "Eve").exists()
    assert (store / "sessions" / "bob").exists()


def test_a_new_account_of_a_name_with_old_data_is_refused_until_the_data_is_gone(web, store):
    client, users = web
    users.delete_user(users.get_user_by_username("eve").id)  # deleted before deleting removed data
    body = {"username": "Eve", "email": "eve2@example.com", "password": PASSWORD}
    refused = client.post("/admin/users", json=body)
    assert refused.status_code == 400 and "purge" in refused.json()["detail"]
    # The data stays where it lies -- under "Eve"; on Windows "eve" names the same folder, on Linux it is none.
    assert (store / "sessions" / "Eve").exists()


async def test_a_name_stays_taken_until_the_plugins_removed_the_deleted_accounts_part(store, monkeypatch):
    monkeypatch.setattr(user_data, "_ledger_path", lambda data_dir: store / user_data.LEDGER_NAME)
    monkeypatch.setattr(user_data, "user_data_left", lambda name, **_: [])
    await remove(store, "Eve", plugins_here=False)  # agent-cli users delete: the plugins' part waits
    with pytest.raises(user_data.NameHoldsData):
        user_data.refuse_name_with_data("eve")
    user_data.refuse_name_with_data("adam")
    await user_data.finish_pending_removals(store)  # the app's next start
    user_data.refuse_name_with_data("eve")


def test_self_registration_on_such_a_name_learns_nothing_about_the_deleted_account(web):
    from agent_system.api.auth_endpoints import registration_settings
    from agent_system.config.models.auth import RegistrationConfig
    client, users = web
    users.delete_user(users.get_user_by_username("eve").id)
    client.app.dependency_overrides[registration_settings] = lambda: RegistrationConfig(enabled=True)
    answer = client.post("/auth/register", json={"username": "eve", "email": "e@example.com", "password": PASSWORD})
    assert answer.status_code == 400
    assert answer.json()["detail"] == "Username 'eve' is not available"


# -- the copies a session delete keeps ---------------------------------------------------------------


def archive_of(store, days: int) -> SessionArchive:
    return SessionArchive(SessionManager(str(store / "sessions")), backup_retention_days=days)


def test_backups_older_than_the_retention_go_and_younger_ones_stay(store):
    folder = store / "sessions" / "bob"
    now = time.time()
    old = folder / f".backup_b0_{int(now - 8 * 86400)}.json"
    young = folder / f".backup_b9_{int(now - 86400)}.json"
    for path in (old, young):
        path.write_text("{}", encoding="utf-8")
        os.utime(path, (now - 30 * 86400, now - 30 * 86400))  # copy2 kept the session's old mtime: not the age

    assert archive_of(store, 7).prune_backups(now=now) == 2  # Eve's from 2023 too
    assert not old.exists() and young.exists()
    assert (folder / "b1.json").exists()


def test_without_a_retention_no_backup_is_touched(store):
    assert archive_of(store, 0).prune_backups() == 0
    assert (store / "sessions" / "Eve" / ".backup_s0_1700000000.json").exists()


def test_the_shipped_configuration_keeps_backups():
    from agent_system.config.settings import load_settings
    from agent_system.config.models.system import SessionArchiveConfig
    assert load_settings().session_archive.backup_retention_days == 0
    assert SessionArchiveConfig().backup_retention_days == 0


async def test_a_second_removal_before_the_restart_keeps_the_sessions_the_first_one_named(store):
    await remove(store, plugins_here=False)
    first = user_data.pending_removals(store)[0]["session_ids"]
    await remove(store, plugins_here=False)  # finds nothing any more
    assert first and user_data.pending_removals(store)[0]["session_ids"] == first


async def test_a_removal_made_up_for_later_says_from_when_it_is(store):
    class Late(Holder):
        before = "never asked"

        async def remove_user_data(self, username, session_ids, before=None):
            self.before = before
            return await super().remove_user_data(username, session_ids)

    late = Late(fail=True)
    user_data.register_user_data_holder("late", late)
    earlier = time.time()
    await remove(store)
    assert late.before is None  # at once: all of it
    late.fail = False
    assert await user_data.finish_pending_removals(store) == 1
    assert earlier - 1 < late.before <= time.time()


async def test_an_entry_without_a_time_removes_nothing_and_stays(store):
    holder = Holder()
    user_data.register_user_data_holder("todo", holder)
    (store / user_data.LEDGER_NAME).write_text('[{"username": "eve", "session_ids": ["s1"]}]', encoding="utf-8")
    assert await user_data.finish_pending_removals(store) == 0
    assert holder.calls == [] and len(user_data.pending_removals(store)) == 1


@pytest.mark.parametrize("name, account, all_of_it", [
    ("eve", False, True),         # deleted: a run the CLI could not stop wrote on, and that is hers too
    ("eve", True, False),         # kept, and may have been used since
    ("cli_user", False, False),   # works without an account
])
async def test_what_is_younger_goes_only_with_a_deleted_account(store, monkeypatch, name, account, all_of_it):
    from agent_system.auth import database
    users = database.UserDatabase(store / "users.db")
    monkeypatch.setattr(database, "_db", users)
    if account:
        users.create_user(UserCreate(username="Eve", email="eve@example.com", password=PASSWORD))

    class Late(Holder):
        async def remove_user_data(self, username, session_ids, before=None):
            self.before = before
            return 0

    late = Late()
    user_data.register_user_data_holder("late", late)
    await remove(store, name, plugins_here=False)
    assert await user_data.finish_pending_removals(store) == 1
    assert (late.before is None) is all_of_it
