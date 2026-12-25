"""Deleting an account deletes what was kept under it (services/user_data.py, CRA Annex I part I (2)(m)):
sessions with their backups, the archive, handed-over files and what plugins hold -- and a new account of the
same name does not open the old one's sessions. The session copies a delete keeps go after their retention.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sqlite3
import threading
import time
import weakref
import zipfile

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent_system import paths
from agent_system.api.admin_endpoints import router as admin_router
from agent_system.api.auth_endpoints import router as auth_router
from agent_system.auth import database, security
from agent_system.auth.models import UserCreate, UserRole
from agent_system import app_state
from agent_system.core import background_runs
from agent_system.core.cancellation import get_cancellation_manager
from agent_system.core.session_presence import SessionPresence
from agent_system.run_events import RunEventStore
from agent_system.services import background_job_manager, session_store, user_data
from agent_system.services.background_job_manager import get_background_job_manager
from agent_system.services.session_archive import SessionArchive
from agent_system.services.session_archive_store import ArchiveStore
from agent_system.services.session_manager import SessionManager
from agent_system.services.session_store import SessionDeletedError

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
def holders(monkeypatch, tmp_path):
    """No plugin some other test built takes part, and nothing is looked for in the data directory of this checkout."""
    monkeypatch.setattr(user_data, "_holders", weakref.WeakValueDictionary())
    monkeypatch.setattr(paths, "data_path", tmp_path.joinpath)
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path / "sessions"))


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
    assert holder.calls == [("eve", ["a1", "a1_sub", "s0", "s1", "s2"])]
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
    assert failing.calls[-1] == ("eve", ["a1", "a1_sub", "s0", "s1", "s2"])
    assert not (store / user_data.LEDGER_NAME).exists()


async def test_where_no_plugin_was_built_the_app_removes_their_part_when_it_starts(store):
    removal = await remove(store, plugins_here=False)  # agent-cli users delete
    assert removal.pending == ["plugins"]
    assert not (store / "sessions" / "Eve").exists()

    holder = Holder()
    user_data.register_user_data_holder("todo", holder)
    assert await user_data.finish_pending_removals(store) == 1
    assert holder.calls == [("eve", ["a1", "a1_sub", "s0", "s1", "s2"])]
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


# -- whose session it is, and what is left when a removal stops half way ------------------------------


async def test_a_session_another_user_has_under_the_same_id_is_left_to_them(store, monkeypatch):
    """Archiving a session frees its id: Bob took "a1" since."""
    from agent_system import app_state
    from agent_system.services import background_job_manager
    (store / "sessions" / "bob" / "a1.json").write_text("{}", encoding="utf-8")
    stopped: list[str] = []

    class Jobs:
        async def cancel_session(self, session_id: str) -> None:
            stopped.append(session_id)

    monkeypatch.setattr(app_state, "session_manager", SessionManager(str(store / "sessions")))
    monkeypatch.setattr(background_job_manager, "get_background_job_manager", Jobs)
    holder = Holder()
    user_data.register_user_data_holder("todo", holder)

    await remove(store)

    assert holder.calls == [("eve", ["a1_sub", "s0", "s1", "s2"])]
    assert sorted(stopped) == ["a1_sub", "s0", "s1", "s2"]


async def test_the_runs_of_a_users_agents_go_with_them(store):
    runs = RunEventStore(store / "run_events" / "run_events.db")
    for who, run_id in (("Eve", "s1"), ("bob", "b1")):
        runs.append(run_id, "run.started", agent="a", who=who, title=f"asked by {who}", source="chat")
        runs.append(run_id, "run.done", payload={"summary": f"told {who}"})

    removal = await remove(store)

    assert removal.runs == 1 and "1 agent runs" in removal.summary()
    assert [run["who"] for run in runs.runs(None)] == ["bob"]
    assert runs.events("s1") == [] and len(runs.events("b1")) == 2


def test_a_name_whose_runs_are_still_kept_is_refused(store, monkeypatch):
    RunEventStore(store / "run_events" / "run_events.db").append(
        "r1", "run.started", agent="a", who="Zoe", title="hers", source="chat")
    with pytest.raises(user_data.NameHoldsData, match="agent-cli users purge"):
        user_data.refuse_name_with_data("zoe")
    user_data.refuse_name_with_data("carol")


async def test_a_removal_that_ends_half_way_is_finished_at_the_next_start(store, monkeypatch):
    """The process ends after the files went and before the plugins were asked."""
    async def ends(*_args, **_kwargs):
        raise KeyboardInterrupt

    holder = Holder()
    user_data.register_user_data_holder("todo", holder)
    with monkeypatch.context() as cut:
        cut.setattr(user_data, "_ask_holders", ends)
        with pytest.raises(KeyboardInterrupt):
            await remove(store)
    assert not (store / "sessions" / "Eve").exists() and holder.calls == [], "fixture: it stopped in between"

    assert await user_data.finish_pending_removals(store) == 1
    assert holder.calls == [("eve", ["a1", "a1_sub", "s0", "s1", "s2"])]


@pytest.mark.parametrize("plugins_here", [True, False])
async def test_a_ledger_that_cannot_be_read_costs_no_plugin_its_part(store, plugins_here):
    """The app asks the plugins at once; the command line, which cannot, removes nothing rather than lose the names."""
    (store / user_data.LEDGER_NAME).write_text("{ cut off", encoding="utf-8")
    holder = Holder()
    user_data.register_user_data_holder("todo", holder)
    if plugins_here:
        removal = await remove(store)
        assert holder.calls and any(user_data.LEDGER_NAME in error for error in removal.errors)
        assert not (store / "sessions" / "Eve").exists()
    else:
        with pytest.raises(ValueError):
            await remove(store, plugins_here=False)
        assert (store / "sessions" / "Eve" / "s1.json").exists()


@pytest.fixture
def no_accounts(store, monkeypatch):
    monkeypatch.setattr(database, "_db", database.UserDatabase(store / "users.db"))


async def _saves_on(store, *sessions: tuple[str, str | None]) -> None:
    """The run of another process, which the command line could not stop, saves these sessions (id, parent) of Eve's."""
    elsewhere = SessionManager(str(store / "sessions"))
    for sid, parent in sessions:
        await elsewhere.create_session("Eve", session_id=sid, parent_session_id=parent)


async def test_a_session_a_run_saved_after_the_command_line_removed_its_user_goes_too(store, no_accounts, caplog):
    caplog.set_level("INFO")
    await remove(store, plugins_here=False)
    await _saves_on(store, ("s1", None), ("worker", "s1"), ("helper", "worker"))
    holder = Holder()
    user_data.register_user_data_holder("todo", holder)

    assert await user_data.finish_pending_removals(store) == 1

    assert not (store / "sessions" / "Eve").exists()
    assert holder.calls == [("eve", ["a1", "a1_sub", "helper", "s0", "s1", "s2", "worker"])]
    assert "the rest is done (Removed 3 sessions" in caplog.text


async def test_a_first_run_the_command_line_could_not_stop_is_known_by_its_presence_file(store, no_accounts):
    """The app held the session when its user was deleted; it had no file yet."""
    app_process = SessionPresence(store / "sessions")
    assert app_process.hold("first", "Eve", "chat")
    try:
        await remove(store, plugins_here=False)
    finally:
        app_process.release("first", "Eve")
    await _saves_on(store, ("first", None))

    assert await user_data.finish_pending_removals(store) == 1
    assert not (store / "sessions" / "Eve").exists()


async def test_what_is_written_under_the_name_of_a_deleted_account_since_stays(store, no_accounts, caplog):
    """``agent-cli --session-user`` and a job take any name. Its sessions are not the deleted account's."""
    class Late(Holder):
        async def remove_user_data(self, username, session_ids, before=None):
            self.before = before
            return await super().remove_user_data(username, session_ids)

    late = Late()
    user_data.register_user_data_holder("todo", late)
    await remove(store, "Eve", plugins_here=False)
    await _saves_on(store, ("s1", None), ("nightly", None), ("report", "nightly"))
    runs = RunEventStore(store / "run_events" / "run_events.db")
    for run_id in ("s1", "nightly"):
        runs.append(run_id, "run.started", agent="a", who="Eve", title=run_id, source="chat")

    assert await user_data.finish_pending_removals(store) == 1

    assert _left(store) == ["nightly.json", "report.json"]
    listed = SessionManager(str(store / "sessions"))
    assert [row["session_id"] for row in await listed.list_root_sessions("Eve")] == ["nightly"]
    assert late.calls == [("Eve", ["a1", "a1_sub", "s0", "s1", "s2"])]
    assert late.before is not None, "a plugin that removes by user has to leave what is younger too"
    assert [run["run_id"] for run in runs.runs(None)] == ["nightly"]
    assert "2 sessions stay" in caplog.text


async def test_a_name_purged_while_its_deleted_accounts_removal_is_unfinished_stays_a_deleted_accounts(store, no_accounts):
    await remove(store, plugins_here=False)                        # users delete
    await _saves_on(store, ("s1", None))
    await remove(store, plugins_here=False, account_stays=True)    # users purge
    await _saves_on(store, ("s1", None))                           # the run is still going

    assert [entry["kept"] for entry in user_data.pending_removals(store)] == [False]
    assert await user_data.finish_pending_removals(store) == 1
    assert not (store / "sessions" / "Eve").exists()


async def test_a_removal_stays_pending_while_a_file_of_the_deleted_account_cannot_go(store, no_accounts, monkeypatch):
    await remove(store, plugins_here=False)
    (store / "sessions" / "Eve").mkdir()
    monkeypatch.setattr(user_data, "_remove_tree", lambda path, errors: errors.append(f"{path}: open elsewhere"))

    assert await user_data.finish_pending_removals(store) == 0
    assert [entry["username"] for entry in user_data.pending_removals(store)] == ["eve"]


async def test_a_session_saved_while_its_users_files_are_removed_does_not_stay(store, monkeypatch):
    """The files go in a thread; a run that was just stopped still saves."""
    real_to_thread = user_data.asyncio.to_thread
    saved = []

    async def with_a_late_save(function, *args, **kwargs):
        result = await real_to_thread(function, *args, **kwargs)
        if not (store / "sessions" / "Eve").exists() and not saved:
            (store / "sessions" / "Eve").mkdir()
            (store / "sessions" / "Eve" / "s1.json").write_text("{}", encoding="utf-8")
            saved.append(True)
        return result

    monkeypatch.setattr(user_data.asyncio, "to_thread", with_a_late_save)
    await remove(store)

    assert saved and not (store / "sessions" / "Eve").exists()


# -- a removal that is cut off before the files are gone -----------------------------------------------


@pytest.fixture
async def used(store):
    """Eve's store as it is used: the sessions "talk" with "worker" and "late" below it and "young" with "helper",
    listed; runs of both conversations; "a1" in the archive's index."""
    manager = SessionManager(str(store / "sessions"))
    for sid in ("s1", "s2"):
        (store / "sessions" / "Eve" / f"{sid}.json").unlink()
    for sid, parent in (("talk", None), ("worker", "talk"), ("young", None), ("helper", "young"), ("late", "talk")):
        await manager.create_session("Eve", session_id=sid, parent_session_id=parent)
    archive = store / "session_archive" / "Eve"
    (archive / "index.json").write_text(
        json.dumps({"a1": {"session_id": "a1", "archive": "2026-10/a1.zip"}}), encoding="utf-8")
    runs = RunEventStore(store / "run_events" / "run_events.db")
    for run_id in ("talk", "young"):
        runs.append(run_id, "run.started", agent="a", who="Eve", title=run_id, source="chat")
    return manager


def _grow_old(store, *young: str) -> None:
    """Everything of Eve's was last written a day ago, but the files of these sessions."""
    day_ago = time.time() - 86400
    for kind in ("sessions", "session_archive", "session_files"):
        for path in (store / kind / "Eve").rglob("*"):
            if path.is_file() and path.stem not in young:
                os.utime(path, (day_ago, day_ago))


def _left(store) -> list[str]:
    """What is left of Eve's files, without indexes and locks."""
    return sorted(path.name for kind in ("sessions", "session_archive", "session_files")
                  for path in (store / kind / "Eve").rglob("*")
                  if path.is_file() and path.suffix not in (".lock", ".mutex") and not path.name.endswith("index.json")
                  and path.name != ".list_changed")


async def _cut_off(store, monkeypatch, **options) -> None:
    """The process ends right after it wrote down what it is about to remove."""
    async def ends(*_args, **_kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as cut:
        cut.setattr(user_data, "_remove_stored", ends)
        with pytest.raises(KeyboardInterrupt):
            await remove(store, "Eve", **options)
    assert _left(store), "fixture: it stopped before the first file went"


def _an_hour_ago(store) -> None:
    """The removal was asked for an hour ago."""
    [entry] = json.loads((store / user_data.LEDGER_NAME).read_text(encoding="utf-8"))
    entry["removed_at"] = user_data.datetime.fromtimestamp(time.time() - 3600, user_data.timezone.utc).isoformat()
    (store / user_data.LEDGER_NAME).write_text(json.dumps([entry]), encoding="utf-8")


def _no_login(store, monkeypatch) -> None:
    monkeypatch.setattr(database, "_db", None)


def _lookup_fails(store, monkeypatch) -> None:
    class Locked:
        RESERVED_USERNAMES = database.UserDatabase.RESERVED_USERNAMES

        def get_user_in_any_case(self, username):
            raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(database, "_db", Locked())


def _another_database(store, monkeypatch) -> None:
    """Empty: it knows the account no more than one that was deleted."""
    monkeypatch.setattr(database, "_db", database.UserDatabase(store / "users.db"))


@pytest.mark.parametrize("accounts, kept", [
    (_no_login, False), (_lookup_fails, False), (_another_database, True),
], ids=["login-off", "lookup-failed", "kept"])
async def test_the_next_start_removes_what_a_kept_account_had_and_leaves_what_came_since(
        store, used, monkeypatch, accounts, kept):
    accounts(store, monkeypatch)
    holder = Holder()
    user_data.register_user_data_holder("todo", holder)
    await _cut_off(store, monkeypatch, account_stays=kept)
    _an_hour_ago(store)
    _grow_old(store, "young", "helper")
    with sqlite3.connect(store / "run_events" / "run_events.db") as runs:
        runs.execute("UPDATE agent_runs SET updated = '2026-10-01T00:00:00.000Z' WHERE run_id = 'talk'")
    runs.close()

    assert await user_data.finish_pending_removals(store) == 1

    assert _left(store) == ["helper.json", "young.json"]
    assert user_data.pending_removals(store) == []
    again = SessionManager(str(store / "sessions"))
    assert [row["session_id"] for row in await again.list_root_sessions("Eve")] == ["young"]
    assert [row["session_id"] for row in await again.list_child_sessions("Eve", "young")] == ["helper"]
    assert await again.list_child_sessions("Eve", "talk") == []
    assert await ArchiveStore(store / "session_archive").manifest("Eve") == {}
    assert [run["run_id"] for run in RunEventStore(store / "run_events" / "run_events.db").runs(None)] == ["young"]
    [(_, asked_for)] = holder.calls
    assert {"talk", "worker", "late", "a1", "a1_sub", "s0"} <= set(asked_for)


@pytest.mark.parametrize("accounts", [_no_login, _lookup_fails], ids=["login-off", "lookup-failed"])
async def test_a_removal_that_was_through_takes_nothing_that_came_since(store, used, monkeypatch, accounts):
    """The command line removed it; the plugins' part waited for the app. Whether the account is gone is not known."""
    accounts(store, monkeypatch)
    await remove(store, "Eve", plugins_here=False)
    since = SessionManager(str(store / "sessions"))
    await since.create_session("Eve", session_id="anew")
    holder = Holder()
    user_data.register_user_data_holder("todo", holder)

    assert await user_data.finish_pending_removals(store) == 1

    assert _left(store) == ["anew.json"]
    assert "anew" not in holder.calls[0][1]


async def test_a_deleted_account_goes_whole_at_the_next_start(store, used, monkeypatch, no_accounts):
    await _cut_off(store, monkeypatch)

    assert await user_data.finish_pending_removals(store) == 1
    assert user_data.user_data_left("Eve", sessions_root=store / "sessions", data_dir=store) == []


async def test_a_file_that_cannot_go_keeps_the_kept_accounts_removal_pending(store, used, monkeypatch):
    await _cut_off(store, monkeypatch, account_stays=True)
    _an_hour_ago(store)
    _grow_old(store)
    real_unlink = os.unlink
    held = store / "sessions" / "Eve" / "talk.json"

    def unlink(path, *args, **kwargs):
        if not isinstance(path, int) and os.fspath(path) == str(held):
            raise PermissionError("open in another process")
        real_unlink(path, *args, **kwargs)

    with monkeypatch.context() as open_elsewhere:
        open_elsewhere.setattr(os, "unlink", unlink)
        assert await user_data.finish_pending_removals(store) == 0
    assert _left(store) == ["talk.json"]

    assert await user_data.finish_pending_removals(store) == 1
    assert _left(store) == []


async def test_sessions_that_cannot_be_listed_are_removed_at_the_next_start_with_the_plugins_part(
        store, monkeypatch, no_accounts):
    """Removed all the same, they would be gone before anybody could name them to the plugins."""
    holder = Holder()
    user_data.register_user_data_holder("todo", holder)

    def no_answer(user_dir):
        raise OSError(5, "no answer")

    with monkeypatch.context() as share:
        share.setattr(user_data, "_live_sessions", no_answer)
        removal = await remove(store)
    assert any("no answer" in error for error in removal.errors) and "everything" in removal.summary()
    assert (store / "sessions" / "Eve" / "s1.json").exists() and holder.calls == []

    assert await user_data.finish_pending_removals(store) == 1
    assert not (store / "sessions" / "Eve").exists()
    assert holder.calls == [("eve", ["a1", "a1_sub", "s0", "s1", "s2"])]


async def test_a_plugin_is_asked_again_for_a_session_that_came_since(store, no_accounts):
    class Fails(Holder):
        pass

    done, failing = Holder(), Fails(fail=True)
    user_data.register_user_data_holder("done", done)
    user_data.register_user_data_holder("failing", failing)
    await remove(store)
    await _saves_on(store, ("s1", None), ("worker", "s1"))
    failing.fail = False

    assert await user_data.finish_pending_removals(store) == 1

    assert [asked_for[-1] for _, asked_for in done.calls] == ["s2", "worker"]


# -- whose a session is, again -------------------------------------------------------------------------


async def test_a_session_named_by_an_earlier_removal_that_is_another_users_by_now_is_left_to_them(store):
    await remove(store, plugins_here=False)
    (store / "sessions" / "bob" / "a1.json").write_text("{}", encoding="utf-8")   # its id was free again

    await remove(store, plugins_here=False)

    [entry] = user_data.pending_removals(store)
    assert sorted(entry["session_ids"]) == ["a1_sub", "s0", "s1", "s2"]


async def test_a_conversation_another_user_has_archived_under_the_same_id_is_left_to_them(store):
    bobs = store / "session_archive" / "bob"
    bobs.mkdir()
    (bobs / "index.json").write_text(json.dumps({"s0": {"session_id": "s0"}}), encoding="utf-8")
    holder = Holder()
    user_data.register_user_data_holder("todo", holder)

    await remove(store)

    assert holder.calls == [("eve", ["a1", "a1_sub", "s1", "s2"])]


# -- what goes on while a user is removed --------------------------------------------------------------


@pytest.fixture
async def app(store, monkeypatch):
    """The app over that store: its session manager and its runs."""
    manager = SessionManager(str(store / "sessions"))
    monkeypatch.setattr(app_state, "session_manager", manager)
    background_job_manager.reset_background_job_manager()

    async def runs(session_id: str, user_id: str) -> str:
        """A run of a new session, in its first turn: the session has no file yet."""
        request_id = f"r-{session_id}"
        get_cancellation_manager().create_token(request_id)

        async def turn():
            yield {"type": "start", "session_id": session_id}
            await asyncio.Event().wait()

        job = await get_background_job_manager().create_job(
            request_id=request_id, user_id=user_id, agent_name="chat", session_id=None, agent_runner=turn)
        job.actual_session_id = session_id
        return request_id

    manager.runs = runs
    yield manager
    for job in list(get_background_job_manager()._jobs.values()):
        job.task.cancel()
        await asyncio.gather(job.task, return_exceptions=True)
        get_cancellation_manager().unregister_request(job.request_id)
    background_job_manager.reset_background_job_manager()


async def test_a_run_in_a_session_that_has_no_file_yet_is_stopped_and_writes_none(store, app):
    hers, bobs = await app.runs("fresh", "eve"), await app.runs("bobs", "bob")
    holder = Holder()
    user_data.register_user_data_holder("todo", holder)

    await remove(store)

    token = get_cancellation_manager().get_token
    assert token(hers).is_cancelled and not token(bobs).is_cancelled
    with pytest.raises(SessionDeletedError):   # its last save
        await app.create_session("eve", session_id="fresh")
    assert "fresh" in holder.calls[0][1]
    assert user_data.user_data_left("eve", sessions_root=store / "sessions", data_dir=store) == []
    await app.create_session("bob", session_id="bobs")


async def test_the_background_runs_of_a_removed_users_sessions_are_stopped(store, app, monkeypatch):
    stopped = []

    async def cancel(session_id):
        stopped.append(session_id)

    monkeypatch.setattr(background_runs, "cancel", cancel)
    await remove(store)
    assert {"s1", "s2"} <= set(stopped)


async def test_a_removal_waits_for_the_archive_pass_over_the_user(store):
    """The pass goes on writing what it had read: entries with the titles of conversations that are gone."""
    archives = ArchiveStore(store / "session_archive")
    with archives.moving("Eve"):
        removal = asyncio.create_task(remove(store))
        while (store / "sessions" / "Eve").exists():
            await asyncio.sleep(0.01)
        assert (store / "session_archive" / "Eve" / "2026-10" / "a1.zip").exists() and not removal.done()
        await archives.remember("Eve", "s1", {"session_id": "s1", "title": "her conversation"})

    assert (await removal).errors == []
    assert not (store / "session_archive" / "Eve").exists()


async def test_a_pass_that_does_not_end_leaves_the_archive_to_the_next_start(store, no_accounts, monkeypatch):
    monkeypatch.setattr(user_data, "_PASS_WAIT", 0.0)
    with ArchiveStore(store / "session_archive").moving("Eve"):
        removal = await remove(store)
    assert any("already running" in error for error in removal.errors)
    assert not (store / "sessions" / "Eve").exists() and (store / "session_archive" / "Eve").exists()
    assert user_data.pending_removals(store)[0]["stored"] is False

    assert await user_data.finish_pending_removals(store) == 1
    assert not (store / "session_archive" / "Eve").exists()


@pytest.mark.parametrize("path, method, kept", [("", "delete", False), ("/remove-data", "post", True)])
def test_the_ledger_says_whether_the_account_stays(web, store, path, method, kept):
    client, users = web
    user_data.register_user_data_holder("todo", failing := Holder(fail=True))

    answer = client.request(method, f"/admin/users/{users.get_user_by_username('eve').id}{path}")

    assert answer.status_code == 200 and failing.calls, answer.text
    assert [entry["kept"] for entry in user_data.pending_removals()] == [kept]


async def test_a_first_run_of_another_user_under_a_deleted_sessions_id_is_left_alone(store, app):
    """The backup of Eve's deleted "s0" still names the id; Bob's new session has no file yet."""
    bobs = await app.runs("s0", "bob")
    holder = Holder()
    user_data.register_user_data_holder("todo", holder)

    await remove(store)

    assert not get_cancellation_manager().get_token(bobs).is_cancelled
    await app.create_session("bob", session_id="s0")   # its first save
    assert holder.calls == [("eve", ["a1", "a1_sub", "s1", "s2"])]


class Gates:
    """Saves of this process wait where they are about to replace the session's file: in their thread, past the look
    at the tombstones. One gate per save, in their order; None lets one through."""

    def __init__(self, monkeypatch, *gates: threading.Event | None) -> None:
        self.reached = [threading.Event() for _ in gates]
        self._gates = iter(zip(gates, self.reached))
        real = session_store._files_locked

        @contextlib.contextmanager
        def files_locked(user_dir):
            gate, reached = next(self._gates, (None, None))
            if reached is not None:
                reached.set()
            if gate is not None:
                gate.wait(20)
            with real(user_dir):
                yield

        monkeypatch.setattr(session_store, "_files_locked", files_locked)


async def _until(true, seconds: float = 10.0) -> None:
    for _ in range(int(seconds / 0.02)):
        if true():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("it did not come to that")


@pytest.mark.parametrize("first_save", [False, True])
async def test_a_save_under_way_does_not_bring_the_conversation_back(store, app, monkeypatch, first_save):
    if first_save:
        await app.runs("talk", "Eve")
    else:
        await app.create_session("Eve", session_id="talk", title="hers")
    gate = threading.Event()
    gates = Gates(monkeypatch, gate)
    save = asyncio.create_task(
        app.create_session("Eve", session_id="talk", title="hers") if first_save else
        app.change_session("Eve", "talk", lambda record: None, messages=[{"role": "user", "content": "secret"}]))
    await asyncio.to_thread(gates.reached[0].wait, 10)

    removal = asyncio.create_task(remove(store))
    await _until(lambda: not (store / "sessions" / "Eve").exists())
    await asyncio.wait({removal}, timeout=1)   # through, or waiting for the save
    gate.set()
    await asyncio.gather(save, return_exceptions=True)

    assert (await removal).errors == []
    assert not (store / "sessions" / "Eve").exists()
    assert app.is_deleted("talk") and user_data.pending_removals(store) == []


async def test_a_session_created_while_the_removal_waits_for_a_save_is_waited_for_too(store, app, monkeypatch):
    await app.create_session("Eve", session_id="talk", title="hers")
    first, second = threading.Event(), threading.Event()
    gates = Gates(monkeypatch, first, None, second)

    async def another() -> None:
        await app.create_session("Eve", session_id="zz", title="hers too")
        await app.change_session("Eve", "zz", lambda record: None, messages=[{"role": "user", "content": "secret"}])

    save = asyncio.create_task(app.change_session("Eve", "talk", lambda record: None, messages=[]))
    await asyncio.to_thread(gates.reached[0].wait, 10)
    removal = asyncio.create_task(remove(store))
    await _until(lambda: not (store / "sessions" / "Eve").exists())
    late = asyncio.create_task(another())
    await asyncio.to_thread(gates.reached[2].wait, 10)
    first.set()
    await asyncio.wait({removal}, timeout=1)
    second.set()
    await asyncio.gather(save, late, return_exceptions=True)

    assert (await removal).errors == []
    assert not (store / "sessions" / "Eve").exists() and app.is_deleted("zz")


async def test_a_save_that_does_not_end_leaves_the_removal_to_the_next_start(store, app, no_accounts, monkeypatch):
    monkeypatch.setattr(user_data, "_PASS_WAIT", 0.05)
    async with await app._get_session_lock("s1"):
        removal = await asyncio.wait_for(remove(store), 20)

    assert ["still being saved" in error for error in removal.errors] == [True]
    assert not (store / "sessions" / "Eve").exists()
    assert user_data.pending_removals(store)[0]["stored"] is False
    async with app._lock:   # nothing stays locked
        pass


async def test_a_directory_that_cannot_be_listed_stops_nobodys_removal(store, monkeypatch, caplog):
    """The lost+found of a volume, in the store and in the archive."""
    real = os.scandir
    for kind in ("sessions", "session_archive"):
        (store / kind / "lost+found").mkdir()

    def scandir(path="."):
        if not isinstance(path, int) and os.path.basename(os.fspath(path)) == "lost+found":
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    removal = await remove(store)

    assert removal.errors == [] and not (store / "sessions" / "Eve").exists()
    assert (removal.sessions, removal.backups, removal.archived, removal.handed_files) == (2, 1, 2, 1)
    assert caplog.text.count("which sessions are in") == 1


async def test_what_could_not_go_is_not_counted_as_removed(store, monkeypatch):
    real_unlink = os.unlink

    def unlink(path, *args, **kwargs):
        if not isinstance(path, int) and os.path.basename(os.fspath(path)) in ("s2.json", "a1.zip"):
            raise PermissionError(13, "open in another process", os.fspath(path))
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)
    removal = await remove(store)

    assert removal.errors
    assert (removal.sessions, removal.backups, removal.archived, removal.handed_files) == (1, 1, 0, 1)


# -- odd names and odd data in what the next start makes up for ----------------------------------------


async def test_handed_over_files_go_whatever_their_name(store, used, monkeypatch):
    """Only the store's own files are indexes and locks."""
    handed = store / "session_files" / "Eve" / "s1"
    for name in ("index.json", ".subs.x.index.json", "poetry.lock", "data.mutex"):
        (handed / name).write_text("private", encoding="utf-8")
    await _cut_off(store, monkeypatch, account_stays=True)
    _an_hour_ago(store)
    _grow_old(store)

    assert await user_data.finish_pending_removals(store) == 1
    assert [path.name for path in handed.rglob("*")] == []


async def test_an_odd_entry_of_the_archive_index_keeps_no_other_title_there(store, used, monkeypatch):
    manifest = store / "session_archive" / "Eve" / "index.json"
    manifest.write_text(json.dumps({
        "outside": {"session_id": "outside", "archive": "../../x.zip"},
        "nul": {"session_id": "nul", "archive": "2026-10/\0.zip"},
        "odd": "no entry",
        "a1": {"session_id": "a1", "title": "secret", "archive": "2026-10/a1.zip"},
    }), encoding="utf-8")
    await _cut_off(store, monkeypatch, account_stays=True)
    _an_hour_ago(store)
    _grow_old(store)

    assert await user_data.finish_pending_removals(store) == 1
    assert json.loads(manifest.read_text(encoding="utf-8")) == {}


async def test_a_sub_index_of_an_id_no_session_can_have_goes(store, used, monkeypatch):
    odd = store / "sessions" / "Eve" / f".subs.{'x' * 130}.index.json"
    odd.write_text(json.dumps({"kid": {"session_id": "kid", "title": "secret"}}), encoding="utf-8")
    await _cut_off(store, monkeypatch, account_stays=True)
    _an_hour_ago(store)
    _grow_old(store)

    assert await user_data.finish_pending_removals(store) == 1
    assert not odd.exists()


async def test_a_broken_entry_of_the_ledger_does_not_stop_the_others(store, caplog):
    await remove(store, plugins_here=False)
    ledger = store / user_data.LEDGER_NAME
    broken = {"username": "zoe", "session_ids": 5, "removed_at": "2026-10-01T00:00:00+00:00"}
    ledger.write_text(json.dumps([{"username": 7}, broken, *json.loads(ledger.read_text(encoding="utf-8"))]),
                      encoding="utf-8")
    holder = Holder()
    user_data.register_user_data_holder("todo", holder)

    assert await user_data.finish_pending_removals(store) == 1

    assert holder.calls == [("eve", ["a1", "a1_sub", "s0", "s1", "s2"])]
    assert user_data.pending_removals(store) == [broken]
    assert "user data of zoe" in caplog.text
