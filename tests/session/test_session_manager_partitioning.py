"""Tests for the per-parent index partitioning in SessionManager.

The session index is split so that top-level (main) sessions land in
``<user>/index.json`` while sub-agent sessions land in
``<user>/.subs.<parent>.index.json``. With N parallel ``agent-cli``
processes — each running its own main session — sub-agents from
different processes write to different files, eliminating cross-process
contention on the main index.

These tests exercise routing, migration, listing across partitions,
deletion targeting and multi-parent scenarios.
"""
from __future__ import annotations

import asyncio
import json
import pytest
from pathlib import Path

from filelock import FileLock

from agent_system.services.session_index import extract_parent_id
from agent_system.services.session_manager import SessionManager


@pytest.fixture
def temp_storage(tmp_path):
    storage = tmp_path / "test_sessions"
    storage.mkdir()
    return str(storage)


@pytest.fixture
def sm(temp_storage):
    return SessionManager(storage_path=temp_storage)


def _user_dir(sm: SessionManager, user_id: str) -> Path:
    return sm.storage_path / user_id


def _main_index_path(sm: SessionManager, user_id: str) -> Path:
    return _user_dir(sm, user_id) / "index.json"


def _read_index(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Routing — where does an entry go on save?
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_main_session_goes_to_main_index(sm):
    """Top-level (no parent) session lands in <user>/index.json only."""
    await sm.create_session(user_id="u1", title="Main", session_id="main_one")

    ud = _user_dir(sm, "u1")
    main_idx = _read_index(ud / "index.json")
    assert "main_one" in main_idx

    # No sub-index files should exist for a user with only main sessions
    sub_indices = list(ud.glob(".subs.*.index.json"))
    assert sub_indices == []


@pytest.mark.asyncio
async def test_subagent_routes_to_sub_index_after_save(sm):
    """Sub-agent (with parent_session set) lands in per-parent sub-index."""
    main = await sm.create_session(user_id="u1", title="Parent", session_id="parent_a")

    # Sub-session is created top-level first (sub_agent_manager flow), then
    # parent_session is added on save.
    await sm.create_session(user_id="u1", title="Sub", session_id="sub_child_x")
    sub_data = await sm.load_session("u1", "sub_child_x")
    sub_data["parent_session"] = {
        "session_id": main["session_id"],
        "created_at": main["created_at"],
    }
    sub_data["depth"] = 1
    await sm.save_session(sub_data)

    ud = _user_dir(sm, "u1")
    sub_index_path = ud / f".subs.{main['session_id']}.index.json"
    assert sub_index_path.exists(), "sub-index file should exist after save"
    assert "sub_child_x" in _read_index(sub_index_path)


@pytest.mark.asyncio
async def test_save_with_parent_cleans_up_main_entry(sm):
    """Migration: when a sub-agent first saves with a parent, the stale
    main-index entry left behind by the initial create_session is removed."""
    main = await sm.create_session(user_id="u1", title="Parent", session_id="parent_b")
    await sm.create_session(user_id="u1", title="Sub", session_id="sub_migrate")
    # At this point sub_migrate is in main index
    main_idx = _read_index(_user_dir(sm, "u1") / "index.json")
    assert "sub_migrate" in main_idx

    # Now flip it to a sub-agent
    sub_data = await sm.load_session("u1", "sub_migrate")
    sub_data["parent_session"] = {"session_id": main["session_id"], "created_at": "x"}
    await sm.save_session(sub_data)

    main_idx = _read_index(_user_dir(sm, "u1") / "index.json")
    assert "sub_migrate" not in main_idx, (
        "stale main-index entry should have been cleaned up after the "
        "save_session that introduced parent_session"
    )
    sub_idx = _read_index(_user_dir(sm, "u1") / f".subs.{main['session_id']}.index.json")
    assert "sub_migrate" in sub_idx


@pytest.mark.asyncio
async def test_create_with_parent_id_skips_main_index(sm):
    """When create_session is called with parent_session_id, the entry must
    land directly in the sub-index — no temporary main-index entry, no
    migration cleanup. This is the fast path that prevents parallel
    sub-spawns from contending on the main index file."""
    main = await sm.create_session(user_id="u1", title="P", session_id="parent_fast")

    # Fast path: pass parent_session_id at create time
    await sm.create_session(
        user_id="u1",
        title="Sub",
        session_id="sub_fast",
        parent_session_id=main["session_id"],
    )

    ud = _user_dir(sm, "u1")
    main_idx = _read_index(ud / "index.json")
    assert "sub_fast" not in main_idx, (
        "sub-session created with parent_session_id must NOT appear in main "
        "index — that would re-introduce the contention this fix targets"
    )

    sub_idx = _read_index(ud / f".subs.{main['session_id']}.index.json")
    assert "sub_fast" in sub_idx
    assert sub_idx["sub_fast"]["parent_session"]["session_id"] == main["session_id"]

    # And the session file itself must carry parent_session
    sub_data = await sm.load_session("u1", "sub_fast")
    assert sub_data["parent_session"]["session_id"] == main["session_id"]


@pytest.mark.asyncio
async def test_parallel_sub_creates_with_parent_id_dont_touch_main(sm):
    """Many sub-agents spawning in parallel with parent_session_id set must
    leave the main index entirely untouched (only the parent itself is in
    main). Regression test for the contention bug."""
    main = await sm.create_session(user_id="u1", title="P", session_id="parent_par")

    # Spawn 20 subs concurrently — exercises lock paths even in single-process
    sub_ids = [f"sub_par_{i}" for i in range(20)]
    await asyncio.gather(*[
        sm.create_session(
            user_id="u1",
            title="S",
            session_id=sid,
            parent_session_id=main["session_id"],
        )
        for sid in sub_ids
    ])

    ud = _user_dir(sm, "u1")
    main_idx = _read_index(ud / "index.json")
    # Main holds the parent itself, nothing else
    assert set(main_idx.keys()) == {"parent_par"}, (
        f"main index must hold only the top-level parent, found: {sorted(main_idx.keys())}"
    )

    sub_idx = _read_index(ud / f".subs.{main['session_id']}.index.json")
    assert set(sub_idx.keys()) == set(sub_ids)


@pytest.mark.asyncio
async def test_two_parents_get_separate_sub_indices(sm):
    """Two parallel main sessions produce two distinct sub-index files."""
    await sm.create_session(user_id="u1", title="P1", session_id="parent_p1")
    await sm.create_session(user_id="u1", title="P2", session_id="parent_p2")

    for parent_id, sub_id in [("parent_p1", "sub_a"), ("parent_p2", "sub_b")]:
        await sm.create_session(user_id="u1", title="S", session_id=sub_id)
        d = await sm.load_session("u1", sub_id)
        d["parent_session"] = {"session_id": parent_id, "created_at": "x"}
        await sm.save_session(d)

    ud = _user_dir(sm, "u1")
    idx_p1 = _read_index(ud / ".subs.parent_p1.index.json")
    idx_p2 = _read_index(ud / ".subs.parent_p2.index.json")

    assert "sub_a" in idx_p1 and "sub_b" not in idx_p1
    assert "sub_b" in idx_p2 and "sub_a" not in idx_p2


# ---------------------------------------------------------------------------
# Listing — must merge across partitions
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_session_is_listed_in_its_own_partition_only(sm):
    """A sub-session is no root, a root no child, and neither shows for another user."""
    for user, root, kids in (("u1", "main_l1", ["sub_l1_a", "sub_l1_b"]), ("u2", "main_l2", ["sub_l2_a"])):
        await sm.create_session(user_id=user, title="Main", session_id=root)
        for sid in kids:   # its parent is known only at a later save
            await sm.create_session(user_id=user, title="S", session_id=sid)
            d = await sm.load_session(user, sid)
            d["parent_session"] = {"session_id": root, "created_at": "x"}
            await sm.save_session(d)

    async def listed(user, root):
        return ([s["session_id"] for s in await sm.list_root_sessions(user)],
                {s["session_id"] for s in await sm.list_child_sessions(user, root)})

    assert await listed("u1", "main_l1") == (["main_l1"], {"sub_l1_a", "sub_l1_b"})
    assert await listed("u2", "main_l2") == (["main_l2"], {"sub_l2_a"})
    assert await listed("u1", "main_l2") == (["main_l1"], set())


@pytest.mark.asyncio
async def test_the_session_list_heals_a_lost_main_index_and_reads_no_partition(sm, monkeypatch):
    """GET /api/sessions merged every partition to throw the sub-sessions away again -- and with one there, a lost
    main index did not read as lost: the list stayed empty for good."""
    from agent_system.api.session_endpoints import list_sessions
    from agent_system.services import session_index

    await sm.create_session(user_id="anonymous", title="Main", session_id="main_h1")
    await sm.create_session(user_id="anonymous", title="S", session_id="sub_h1", parent_session_id="main_h1")

    async def listed():
        return [s.session_id for s in await list_sessions(current_user=None, session_manager=sm)]

    read, partition = [], session_index._read_partition
    monkeypatch.setattr(session_index, "_read_partition",
                        lambda path, what: (read.append(path.name), partition(path, what))[1])
    assert await listed() == ["main_h1"]
    assert read == ["index.json"]

    _main_index_path(sm, "anonymous").unlink()
    assert await listed() == ["main_h1"]


@pytest.mark.asyncio
async def test_a_sub_session_an_older_store_filed_in_the_main_index_is_no_root(sm):
    await sm.create_session(user_id="u1", title="Main", session_id="main_o1")
    await sm.create_session(user_id="u1", title="S", session_id="sub_o1", parent_session_id="main_o1")
    path = _main_index_path(sm, "u1")
    index = _read_index(path)
    index["sub_o1"] = {**index["main_o1"], "session_id": "sub_o1", "parent_session": {"session_id": "main_o1"}}
    path.write_text(json.dumps(index), encoding="utf-8")

    assert [s["session_id"] for s in await sm.list_root_sessions("u1")] == ["main_o1"]


@pytest.mark.asyncio
async def test_a_later_save_of_a_sub_session_does_not_wait_for_the_main_index(sm, monkeypatch):
    """The partitions keep parallel processes apart; every save of a sub-session took the main index's lock all the
    same, to look for a row an older store may have left there. Once per session is enough."""
    from agent_system.services import session_index

    await sm.create_session(user_id="u1", title="Main", session_id="main_w1")
    session = await sm.create_session(user_id="u1", title="S", session_id="sub_w1", parent_session_id="main_w1")
    session["messages"] = [{"role": "user", "content": "hi"}]
    monkeypatch.setattr(session_index, "INDEX_LOCK_TIMEOUT", 0.2)

    with FileLock(str(sm._index.lock_path(_main_index_path(sm, "u1")))):   # another process is at it
        await sm.save_session(session)

    assert [s["message_count"] for s in await sm.list_child_sessions("u1", "main_w1")] == [1]


# ---------------------------------------------------------------------------
# Deletion — must target the right partition
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_delete_subagent_removes_from_sub_index(sm):
    """Deleting a sub-agent removes it from the per-parent index, not main."""
    main = await sm.create_session(user_id="u1", title="P", session_id="parent_d1")
    await sm.create_session(user_id="u1", title="X", session_id="sub_d_x")
    d = await sm.load_session("u1", "sub_d_x")
    d["parent_session"] = {"session_id": main["session_id"], "created_at": "x"}
    await sm.save_session(d)

    await sm.delete_session("u1", "sub_d_x", create_backup=False)

    sub_idx_path = _user_dir(sm, "u1") / f".subs.{main['session_id']}.index.json"
    sub_idx = _read_index(sub_idx_path) if sub_idx_path.exists() else {}
    assert "sub_d_x" not in sub_idx

    ids = {s["session_id"] for s in await sm.list_root_sessions("u1") + await sm.list_child_sessions("u1", "parent_d1")}
    assert "sub_d_x" not in ids


@pytest.mark.asyncio
async def test_delete_main_session_removes_from_main_only(sm):
    """Deleting a top-level session targets the main index, no sub-indices."""
    await sm.create_session(user_id="u1", title="Solo", session_id="solo_one")
    await sm.delete_session("u1", "solo_one", create_backup=False)

    ud = _user_dir(sm, "u1")
    main_idx = _read_index(ud / "index.json") if (ud / "index.json").exists() else {}
    assert "solo_one" not in main_idx


# ---------------------------------------------------------------------------
# Rebuild — partitioned reconstruction
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_rebuild_only_includes_matching_parent_partition(sm):
    """_rebuild_index with parent_session_id only includes sub-agents of that parent."""
    await sm.create_session(user_id="u1", title="P1", session_id="reb_p1")
    await sm.create_session(user_id="u1", title="P2", session_id="reb_p2")
    for parent_id, sub_id in [("reb_p1", "sub_r1"), ("reb_p2", "sub_r2")]:
        await sm.create_session(user_id="u1", title="S", session_id=sub_id)
        d = await sm.load_session("u1", sub_id)
        d["parent_session"] = {"session_id": parent_id, "created_at": "x"}
        await sm.save_session(d)

    # Wipe sub-indices, then rebuild for parent reb_p1
    ud = _user_dir(sm, "u1")
    for f in ud.glob(".subs.*.index.json"):
        f.unlink()

    rebuilt = await sm._rebuild_index("u1", parent_session_id="reb_p1")
    assert set(rebuilt.keys()) == {"sub_r1"}
    assert "sub_r2" not in rebuilt


@pytest.mark.asyncio
async def test_rebuild_main_only_includes_top_level(sm):
    """_rebuild_index without parent_session_id only includes top-level sessions."""
    await sm.create_session(user_id="u1", title="A", session_id="top_a")
    await sm.create_session(user_id="u1", title="B", session_id="top_b")
    await sm.create_session(user_id="u1", title="X", session_id="sub_skip")
    d = await sm.load_session("u1", "sub_skip")
    d["parent_session"] = {"session_id": "top_a", "created_at": "x"}
    await sm.save_session(d)

    # Force rebuild of main partition
    rebuilt = await sm._rebuild_index("u1", parent_session_id=None)
    assert set(rebuilt.keys()) == {"top_a", "top_b"}
    assert "sub_skip" not in rebuilt


# ---------------------------------------------------------------------------
# Helper smoke tests
# ---------------------------------------------------------------------------

def test_extract_parent_id_from_metadata():
    f = extract_parent_id
    assert f({"parent_session": {"session_id": "P1", "created_at": "x"}}) == "P1"
    assert f({"parent_session": None}) is None
    assert f({}) is None
    assert f({"parent_session": {"session_id": ""}}) is None  # empty string
    assert f({"parent_session": "not-a-dict"}) is None


def test_get_index_path_routing(sm):
    main = sm._index.path("u1")
    sub = sm._index.path("u1", parent_session_id="parent_xyz")
    assert main.name == "index.json"
    assert sub.name == ".subs.parent_xyz.index.json"
    assert main.parent == sub.parent  # same user dir


def test_get_index_path_validates_parent_id(sm):
    """Invalid parent_session_id (not alphanumeric/underscore/dash) is rejected
    so it can't escape the user dir via path traversal."""
    with pytest.raises(ValueError):
        sm._index.path("u1", parent_session_id="../escape")


# ---------------------------------------------------------------------------
# Cost of the first child — the partition is empty, opening it must be free
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_first_sub_agent_does_not_read_the_users_other_sessions(sm, monkeypatch):
    """Creating a parent's FIRST child must not cost one file read per session.

    Measured 20.09.2026 before the fix: 7 min 31 s for 60k session files,
    inside SessionManager's global lock, to produce a partition with one
    entry. A missing ``.subs.<parent>.index.json`` means the parent has no
    children yet -- the scan can only ever find what was just written.
    """
    await sm.create_session(user_id="u1", title="Parent", session_id="p_cost")
    for i in range(15):
        await sm.create_session(user_id="u1", title=f"Other {i}", session_id=f"other_{i}")

    reads: list[Path] = []
    original = sm._read_session_file_async

    async def counting(path):
        reads.append(Path(path))
        return await original(path)

    monkeypatch.setattr(sm, "_read_session_file_async", counting)
    monkeypatch.setattr(sm._index, "_read_session", counting)

    await sm.create_session(
        user_id="u1", title="Child", session_id="c_cost", parent_session_id="p_cost",
    )

    assert reads == [], (
        f"read {len(reads)} session files to open an empty partition: "
        f"{[p.name for p in reads[:5]]}"
    )

    # ...and the entry still lands where it belongs.
    sub_idx = _read_index(_user_dir(sm, "u1") / ".subs.p_cost.index.json")
    assert list(sub_idx) == ["c_cost"]


@pytest.mark.asyncio
async def test_second_sub_agent_keeps_the_first_one(sm):
    """Skipping the rebuild must not make the partition forget earlier children."""
    await sm.create_session(user_id="u1", title="Parent", session_id="p_two")
    await sm.create_session(
        user_id="u1", title="A", session_id="c_one", parent_session_id="p_two",
    )
    await sm.create_session(
        user_id="u1", title="B", session_id="c_two", parent_session_id="p_two",
    )

    sub_idx = _read_index(_user_dir(sm, "u1") / ".subs.p_two.index.json")
    assert sorted(sub_idx) == ["c_one", "c_two"]
