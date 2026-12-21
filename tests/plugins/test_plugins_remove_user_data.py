"""The plugins that keep data by user or by session delete a deleted user's (agent_system/services/user_data.py):
their rows and the rows of the user's sessions go, another user's stay. Store by store, on tmp_path.
"""
from __future__ import annotations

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
