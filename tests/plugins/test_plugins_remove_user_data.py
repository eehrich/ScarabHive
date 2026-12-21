"""The plugins that keep data by user or by session delete a deleted user's (agent_system/services/user_data.py):
their rows and the rows of the user's sessions go, another user's stay. Store by store, on tmp_path.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import closing

import pytest

SESSIONS = ["s1", "s2"]


def put(conn: sqlite3.Connection, table: str, **values) -> None:
    """A row with the values given; every other NOT NULL column without a default gets an empty value."""
    for _, name, kind, notnull, default, primary in conn.execute(f"PRAGMA table_info({table})"):
        if name not in values and notnull and default is None and not (primary and kind.upper() == "INTEGER"):
            values[name] = 0 if kind.upper() in ("INTEGER", "REAL") else ""
    names = ", ".join(values)
    conn.execute(f"INSERT INTO {table} ({names}) VALUES ({', '.join('?' * len(values))})", tuple(values.values()))


def left(conn: sqlite3.Connection, table: str, column: str) -> list:
    return sorted(row[0] for row in conn.execute(f"SELECT {column} FROM {table}"))


def test_message_debugger_deletes_the_users_and_their_sessions_captures(tmp_path):
    from plugins.message_debugger.database import MessageDebuggerDB
    db = MessageDebuggerDB(tmp_path / "debugger.db")
    try:
        conn = db._get_conn()
        put(conn, "turns", id=1, user_id="eve", session_id="x")
        put(conn, "turns", id=2, user_id=None, session_id="s1")  # auth off: no user, but the session
        put(conn, "turns", id=3, user_id="bob", session_id="b1")
        put(conn, "llm_requests", id=1, user_id="eve", session_id="x")
        put(conn, "llm_requests", id=2, user_id="bob", session_id="b1")
        for request in (1, 2):
            put(conn, "llm_payloads", id=request)
        conn.commit()

        assert db.call(lambda: db.delete_user("eve", SESSIONS)) == 3

        assert left(conn, "turns", "id") == [3]
        assert left(conn, "llm_requests", "id") == [2]
        assert left(conn, "llm_payloads", "id") == [2]
    finally:
        db.close()


def test_stategraph_deletes_the_users_runs_with_their_journal(tmp_path):
    from plugins.stategraph.engine.journal import RunStore
    store = RunStore(tmp_path / "runs.db")
    try:
        conn = store._db()
        put(conn, "runs", id="mine", user_id="eve")
        put(conn, "runs", id="started_here", user_id=None, caller_session="s2")
        put(conn, "runs", id="his", user_id="bob", session_id="b1")
        for run in ("mine", "started_here", "his"):
            put(conn, "journal", run_id=run, seq=1)
            put(conn, "run_tags", run_id=run, name="tag")

        ids = store.user_run_ids("eve", SESSIONS)
        assert sorted(ids) == ["mine", "started_here"]
        assert store.delete_runs(ids) == 2

        assert left(conn, "runs", "id") == ["his"]
        assert left(conn, "journal", "run_id") == ["his"]
        assert left(conn, "run_tags", "run_id") == ["his"]
    finally:
        store.close()


def test_forge_deletes_the_users_bindings_messages_and_outcomes(tmp_path):
    from plugins.forge.events import Store
    store = Store(tmp_path / "events.db")
    store.bind("repo", "issue", "1", "eve", "s1")
    store.bind("repo", "issue", "2", "bob", "b1")
    with closing(store._db()) as conn, conn:
        put(conn, "inbox", session_id="s2", user_id="eve", text="private")
        put(conn, "inbox", session_id="b1", user_id="bob", text="his")
        put(conn, "outcomes", user_id="eve", session_id="s1")

    assert store.delete_user("eve", SESSIONS) == 3

    with closing(store._db()) as conn:
        assert left(conn, "bindings", "user_id") == ["bob"]
        assert left(conn, "inbox", "user_id") == ["bob"]
        assert left(conn, "outcomes", "user_id") == []


def test_openai_api_deletes_the_users_responses_and_their_conversations(tmp_path):
    from plugins.openai_api.store import ResponseStore
    store = ResponseStore(tmp_path / "responses.db")
    try:
        conn = store._db
        with conn:
            put(conn, "responses", id="r1", user="eve", session_id="api1", agent="a", created=1)
            put(conn, "responses", id="r2", user="bob", session_id="b1", agent="a", created=1)
            for session in ("api1", "s1", "b1"):
                put(conn, "conversations", session_id=session, latest="r")
                put(conn, "instructions", session_id=session, text="be brief")

        assert store.delete_user("eve", SESSIONS) == 5

        assert left(conn, "responses", "id") == ["r2"]
        assert left(conn, "conversations", "session_id") == ["b1"]
        assert left(conn, "instructions", "session_id") == ["b1"]
    finally:
        store.close()


def test_openai_api_exports_the_users_responses_and_instructions_and_no_one_elses(tmp_path):
    from plugins.openai_api.store import ResponseStore
    store = ResponseStore(tmp_path / "responses.db")
    try:
        conn = store._db
        with conn:
            put(conn, "responses", id="r1", user="eve", session_id="api1", agent="a", created=1)
            put(conn, "responses", id="r2", user="bob", session_id="b1", agent="a", created=2)
            for session in ("api1", "b1"):
                put(conn, "instructions", session_id=session, text=f"be brief in {session}")

        exported = store.export_user("eve", SESSIONS)

        assert [row["id"] for row in exported["responses.json"]] == ["r1"]
        assert exported["instructions.json"] == [{"session_id": "api1", "text": "be brief in api1"}]
        assert left(conn, "responses", "id") == ["r1", "r2"]  # an export removes nothing
    finally:
        store.close()


@pytest.mark.parametrize("module, cls, folder", [
    ("plugins.todo.server", "TodoServer", "_storage_path"),
    ("plugins.memory.server", "MemoryServer", "storage_path"),
])
def test_todo_and_memory_export_the_files_of_the_users_sessions(tmp_path, module, cls, folder):
    import importlib
    server = object.__new__(getattr(importlib.import_module(module), cls))  # only its storage is needed
    storage = tmp_path / "storage"
    storage.mkdir()
    setattr(server, folder, storage)
    (storage / "s1.json").write_text('{"session": "s1"}', encoding="utf-8")
    (storage / "b1.json").write_text('{"session": "b1"}', encoding="utf-8")
    (tmp_path / "outside.json").write_text('{"session": "outside"}', encoding="utf-8")  # where ../outside leads

    assert server.export_sessions(["s1", "s2", "../outside"]) == {"s1.json": b'{"session": "s1"}'}


def test_context_usage_tracker_deletes_the_snapshots_of_the_users_sessions(tmp_path):
    from plugins.context_usage_tracker.database import UsageDatabase
    db = UsageDatabase(tmp_path / "usage.db")
    try:
        conn = db._get_conn()
        with conn:
            for session in ("s1", "s2", "b1"):
                put(conn, "usage_snapshots", timestamp=1.0, agent_id="a", session_id=session)

        assert db.delete_sessions(SESSIONS) == 2

        assert left(conn, "usage_snapshots", "session_id") == ["b1"]
    finally:
        db.close()


@pytest.mark.parametrize("module, cls", [
    ("plugins.message_debugger.plugin", "MessageDebuggerHybridPlugin"),
    ("plugins.stategraph.server", "StateGraphServer"),
    ("plugins.forge.server", "ForgeServer"),
    ("plugins.openai_api.plugin", "OpenAIApiPlugin"),
    ("plugins.coding_cli.server", "CodingCliServer"),
    ("plugins.comfyui.server", "ComfyUIServer"),
    ("plugins.file_checkpoints.hooks", "FileCheckpointsPlugin"),
    ("plugins.todo.plugin", "TodoManagementHybridPlugin"),
    ("plugins.memory.plugin", "MemoryManagementHybridPlugin"),
    ("plugins.context_usage_tracker.plugin", "ContextUsageTrackerPlugin"),
    ("plugins.context_engineer.plugin", "ContextEngineerHybridPlugin"),
])
def test_every_plugin_keeping_user_data_registers_its_removal(module, cls):
    import importlib
    import inspect
    plugin = getattr(importlib.import_module(module), cls)
    assert inspect.iscoroutinefunction(plugin.remove_user_data)
    assert "register_user_data_holder(" in inspect.getsource(plugin.__init__)


@pytest.mark.parametrize("module, cls", [
    ("plugins.openai_api.plugin", "OpenAIApiPlugin"),
    ("plugins.todo.plugin", "TodoManagementHybridPlugin"),
    ("plugins.memory.plugin", "MemoryManagementHybridPlugin"),
])
def test_the_plugins_keeping_what_a_user_gave_offer_it_for_their_export(module, cls):
    import importlib
    import inspect
    plugin = getattr(importlib.import_module(module), cls)
    assert inspect.iscoroutinefunction(plugin.export_user_data)


def test_comfyui_deletes_the_jobs_of_the_users_sessions(tmp_path):
    from plugins.comfyui.job_tracker import ComfyUIJobTracker
    tracker = ComfyUIJobTracker(tmp_path / "jobs.db")
    for job, session in (("mine", "s1"), ("his", "b1"), ("nobodys", None)):
        tracker.register_job(job, "w", "w", {"prompt": "a cat"}, session_id=session)

    assert tracker.remove_sessions(SESSIONS) == 1

    with closing(sqlite3.connect(tmp_path / "jobs.db")) as conn:
        assert left(conn, "jobs", "prompt_id") == ["his", "nobodys"]


async def test_coding_cli_deletes_the_users_agy_home_and_no_other(tmp_path, monkeypatch):
    from plugins.coding_cli.server import CodingCliServer
    server = CodingCliServer.__new__(CodingCliServer)
    monkeypatch.setattr(server, "_root", lambda: tmp_path, raising=False)
    monkeypatch.setattr(server, "_records", lambda: [], raising=False)
    for name in ("eve", "bob", "a_b"):
        (tmp_path / "agy_home" / name).mkdir(parents=True)
        (tmp_path / "agy_home" / name / "memories.db").write_bytes(b"x")

    for name in ("eve", "a.b", "..", ""):  # the last three are no account's name: they meet nobody's folder
        await server.remove_user_data(name, [])

    assert sorted(path.name for path in (tmp_path / "agy_home").iterdir()) == ["a_b", "bob"]


# -- made up for later: what the user did since the removal stays ------------------------------------

REMOVED_AT = 1_800_000_000.0
SINCE = REMOVED_AT + 60
OLD = REMOVED_AT - 60


def test_message_debugger_leaves_what_the_user_did_since(tmp_path):
    from plugins.message_debugger.database import MessageDebuggerDB
    db = MessageDebuggerDB(tmp_path / "debugger.db")
    try:
        conn = db._get_conn()
        for table in ("turns", "llm_requests"):
            put(conn, table, id=1, user_id="eve", session_id="x", timestamp_ms=OLD * 1000)
            put(conn, table, id=2, user_id="eve", session_id="new", timestamp_ms=SINCE * 1000)
            put(conn, table, id=3, user_id="eve", session_id="s1", timestamp_ms=SINCE * 1000)  # a removed session
        conn.commit()
        db.call(lambda: db.delete_user("eve", SESSIONS, REMOVED_AT))
        assert left(conn, "turns", "id") == left(conn, "llm_requests", "id") == [2]
    finally:
        db.close()


def test_forge_leaves_what_the_user_did_since(tmp_path):
    from plugins.forge.events import Store
    store = Store(tmp_path / "events.db")
    with closing(store._db()) as conn, conn:
        for table, at in (("bindings", "updated"), ("inbox", "created"), ("outcomes", "at")):
            for session, when in (("x", OLD), ("new", SINCE)):
                put(conn, table, user_id="eve", session_id=session, **{at: when},
                    **({} if table == "inbox" else {"repo": session}))
    assert store.delete_user("eve", SESSIONS, REMOVED_AT) == 3
    with closing(store._db()) as conn:
        assert [left(conn, table, "session_id") for table in ("bindings", "inbox", "outcomes")] == [["new"]] * 3


def test_openai_api_leaves_what_the_user_did_since_and_the_conversation_it_is_in(tmp_path):
    from plugins.openai_api.store import ResponseStore
    store = ResponseStore(tmp_path / "responses.db")
    try:
        with store._db as conn:
            for response, session, when in (("r1", "over", OLD), ("r2", "goes_on", OLD), ("r3", "goes_on", SINCE)):
                put(conn, "responses", id=response, user="eve", session_id=session, agent="a", created=when)
            for session in ("over", "goes_on", "s1"):
                put(conn, "conversations", session_id=session, latest="r")
        store.delete_user("eve", SESSIONS, REMOVED_AT)
        assert left(store._db, "responses", "id") == ["r3"]
        assert left(store._db, "conversations", "session_id") == ["goes_on"]
    finally:
        store.close()


def test_stategraph_leaves_the_runs_the_user_started_since(tmp_path):
    from datetime import datetime, timezone
    from plugins.stategraph.engine.journal import RunStore
    store = RunStore(tmp_path / "runs.db")
    try:
        for run, when in (("old", OLD), ("new", SINCE)):
            put(store._db(), "runs", id=run, user_id="eve",
                created_at=datetime.fromtimestamp(when, timezone.utc).isoformat(timespec="milliseconds"))
        assert store.user_run_ids("eve", SESSIONS, REMOVED_AT) == ["old"]
        assert sorted(store.user_run_ids("eve", SESSIONS)) == ["new", "old"]
    finally:
        store.close()


def written(path, when: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    os.utime(path, (when, when))


async def test_coding_cli_leaves_the_runs_and_the_agy_files_since(tmp_path, monkeypatch):
    from plugins.coding_cli.server import CodingCliServer
    server = CodingCliServer.__new__(CodingCliServer)
    removed = []
    monkeypatch.setattr(server, "_root", lambda: tmp_path, raising=False)
    monkeypatch.setattr(server, "_remove_run", lambda record, with_worktree: removed.append(
        (record["run_id"], with_worktree)), raising=False)
    monkeypatch.setattr(server, "_records", lambda: [
        {"run_id": "old", "user_id": "eve", "state": "done", "started_at": OLD, "worktree": "w1"},
        {"run_id": "resumed", "user_id": "eve", "state": "done", "started_at": OLD, "worktree": "w2"},
        {"run_id": "new", "user_id": "eve", "state": "running", "started_at": SINCE, "worktree": "w2"}],
        raising=False)
    home = tmp_path / "agy_home" / "eve"
    written(home / "a.db", OLD)
    written(home / "b.db", OLD)
    written(home / "b.db-wal", SINCE)  # b is in use: it stays whole
    written(home / "c.db", SINCE)
    agy = home / ".gemini" / "antigravity-cli"
    written(agy / "conversation_summaries.db", SINCE)  # the titles of all conversations, the removed ones' too
    written(agy / "conversation_summaries.db-wal", SINCE)
    written(agy / "cache" / "last_conversations.json", SINCE)
    written(agy / "builtin" / "tool.mjs", OLD)  # agy's own
    written(agy / "bin" / "encoder.exe", OLD)

    assert await server.remove_user_data("eve", [], before=REMOVED_AT) == 2

    assert removed == [("old", True), ("resumed", False)]  # the new run works on in the resumed one's worktree
    assert sorted(path.name for path in home.rglob("*") if path.is_file()) == [
        "b.db", "b.db-wal", "c.db", "encoder.exe", "tool.mjs"]


async def test_coding_cli_is_asked_again_for_an_agy_file_in_use(tmp_path, monkeypatch):
    from plugins.coding_cli.server import CodingCliServer
    written(tmp_path / "a.db", OLD)

    def in_use(path, missing_ok=False):
        raise PermissionError("in use")
    monkeypatch.setattr(type(tmp_path), "unlink", in_use)
    with pytest.raises(RuntimeError, match="1 files"):
        CodingCliServer._remove_agy_home(tmp_path, REMOVED_AT)


def test_coding_cli_removes_a_runs_worktree_unless_it_is_in_use(tmp_path, monkeypatch):
    import subprocess
    from plugins.coding_cli.server import CodingCliServer
    repo, worktree = tmp_path / "repo", tmp_path / "worktrees" / "w"

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=repo, check=True,
                       capture_output=True)
    repo.mkdir()
    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "first")
    git("worktree", "add", "-q", "-b", "run", str(worktree))
    server = CodingCliServer.__new__(CodingCliServer)
    monkeypatch.setattr(server, "_root", lambda: tmp_path, raising=False)
    record = {"run_id": "r", "worktree": str(worktree), "branch": "run", "repo": str(repo)}

    server._remove_run(record, False)
    assert worktree.exists()
    server._remove_run(record)
    assert not worktree.exists()


async def test_file_checkpoints_leaves_the_records_written_since(tmp_path):
    from plugins.file_checkpoints.hooks import FileCheckpointsPlugin
    plugin = FileCheckpointsPlugin.__new__(FileCheckpointsPlugin)
    plugin.root, plugin._caches = tmp_path, {}
    looks = tmp_path / ".snapshots" / "eve" / "loose"
    area = looks / "in_use" / "manifest.json"
    written(looks / "old" / "blobs" / "content", OLD)
    written(tmp_path / "eve" / "old" / "journal.db", OLD)
    written(tmp_path / "eve" / "new" / "journal.db", SINCE)
    written(area, SINCE)

    assert await plugin.remove_user_data("eve", [], before=REMOVED_AT) == 1
    assert [path.name for path in (tmp_path / "eve").iterdir()] == ["new"]
    assert [path.name for path in looks.iterdir()] == ["in_use"] and area.exists()

    assert await plugin.remove_user_data("eve", []) == 1  # asked at once: everything
    assert not (tmp_path / "eve").exists() and not area.exists()
