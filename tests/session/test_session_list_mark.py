"""The mark that says a user's session list changed (session_index.LIST_MARK), set by whichever process changes it.

The shell's list reads itself again when the run event stream says the mark moved. It moves with what the list
shows -- a session new, gone, renamed, moved, a root gaining or losing children, the order by ``updated_at`` --
and not with every saved message: the chat in front of the user saves on every turn, a pipeline's sub-sessions on
every step.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from agent_system.api.session_folders import SessionFolders, write_folders
from agent_system.services.session_index import LIST_MARK, _as_listed, list_version, mark_list_changed
from agent_system.services.session_manager import SessionManager

USER = "ann"


@pytest.fixture
def store(tmp_path):
    return tmp_path / "sessions"


@pytest.fixture
def manager(store):
    return SessionManager(storage_path=store)


def mark_of(store: Path) -> Path:
    return store / USER / LIST_MARK


def forget(store: Path) -> None:
    """Set the mark back to the epoch: whatever sets it next gives it a newer time, however fast the clock ticks."""
    mark = mark_of(store)
    if mark.exists():
        os.utime(mark, ns=(0, 0))


def marked(store: Path) -> bool:
    return mark_of(store).exists() and mark_of(store).stat().st_mtime_ns > 0


async def test_creating_renaming_moving_and_deleting_a_session_mark_the_list(manager, store):
    assert list_version(store, USER) == "0"
    await manager.create_session(user_id=USER, title="First", session_id="s1")
    assert marked(store), "a new session"
    assert list_version(store, USER) == str(mark_of(store).stat().st_mtime_ns)
    forget(store)
    await manager.rename_session(USER, "s1", "Renamed")
    assert marked(store), "a rename"
    forget(store)
    await manager.update_session_metadata(USER, "s1", {"folder": "work"}, touch=False)
    assert marked(store), "a move into a folder"
    forget(store)
    await manager.delete_session(USER, "s1", create_backup=False)
    assert marked(store), "a delete"


async def test_a_save_of_the_session_on_top_leaves_the_list_alone_and_one_further_down_marks_it(manager, store):
    await manager.create_session(user_id=USER, title="Older", session_id="s1")
    await manager.create_session(user_id=USER, title="Newer", session_id="s2")
    forget(store)
    on_top = await manager.load_session(USER, "s2")
    on_top["messages"].append({"role": "user", "content": "one more turn"})
    await manager.save_session(on_top)
    assert not marked(store), "a turn of the session already on top changed the list"
    below = await manager.load_session(USER, "s1")
    below["messages"].append({"role": "user", "content": "back to this one"})
    await manager.save_session(below)
    assert marked(store), "the session that went on top did not change the list"


async def test_sub_sessions_mark_the_list_only_when_their_parent_gains_or_loses_children(manager, store):
    await manager.create_session(user_id=USER, title="Pipeline", session_id="root")
    forget(store)
    await manager.create_session(user_id=USER, title="Step 1", session_id="c1", parent_session_id="root")
    assert marked(store), "the root got its first child: its expand toggle shows"
    forget(store)
    await manager.create_session(user_id=USER, title="Step 2", session_id="c2", parent_session_id="root")
    child = await manager.load_session(USER, "c2")
    child["messages"].append({"role": "assistant", "content": "working"})
    await manager.save_session(child)
    await manager.delete_session(USER, "c2", create_backup=False)
    assert not marked(store), "a child of a root that has children already changed the list"
    await manager.delete_session(USER, "c1", create_backup=False)
    assert marked(store), "the root lost its last child: its expand toggle goes"


async def test_a_rebuild_that_finds_nothing_new_leaves_the_list_alone(manager, store):
    await manager.create_session(user_id=USER, title="First", session_id="s1")
    forget(store)
    await manager.rebuild_index(USER)
    assert not marked(store)


def test_the_folders_mark_the_list(store):
    write_folders(store, USER, SessionFolders.model_validate(
        {"folders": [{"id": "mine", "name": "Mine", "icon": "star", "groups": []}]}), [])
    assert marked(store)


async def test_a_mark_that_cannot_be_set_stops_no_save(manager, store, monkeypatch, caplog):
    real = Path.touch

    def touch(self, *args, **kwargs):
        if self.name == LIST_MARK:
            raise PermissionError("read-only")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "touch", touch)
    await manager.create_session(user_id=USER, title="First", session_id="s1")
    assert [s["session_id"] for s in await manager.list_root_sessions(USER)] == ["s1"]
    assert "Failed to mark the session list" in caplog.text
    assert list_version(store, USER) == "0"


def test_the_version_only_rises_marks_within_one_tick_and_after_the_clock_was_set_back_too(store):
    """A page takes only a newer version for a change: two marks with one time lose the second change, a mark older
    than the last one is not taken at all."""
    (store / USER).mkdir(parents=True)
    versions = []
    for _ in range(50):  # far faster than a coarse file clock ticks
        mark_list_changed(store, USER)
        versions.append(int(list_version(store, USER)))
    assert all(later > earlier for earlier, later in zip(versions, versions[1:])), versions
    ahead = versions[-1] + 3600 * 10**9  # the mark written before the clock went back an hour
    os.utime(mark_of(store), ns=(ahead, ahead))
    mark_list_changed(store, USER)
    assert int(list_version(store, USER)) > ahead


def test_the_session_on_top_marks_the_list_once_its_hour_changes():
    """The list groups by the viewer's local day, which the server does not know: a turn in another hour of the
    session on top marks it, one in the same hour does not."""
    def listed(at):
        return _as_listed({"s1": {"title": "On top", "updated_at": at}, "s2": {"title": "Below", "updated_at": "2026-12-01"}})
    assert listed("2026-12-04T10:05:00") == listed("2026-12-04T10:55:00")
    assert listed("2026-12-04T10:55:00") != listed("2026-12-04T11:01:00")


def test_on_a_file_system_keeping_whole_seconds_the_version_still_rises(store, monkeypatch):
    """FAT keeps a file's time in steps of two seconds: a microsecond past the last mark is the last mark again."""
    from agent_system.services import session_index

    real = os.utime

    def coarse(path, times=None, *, ns=None):  # Path.touch calls it too, with None
        if ns is None:
            return real(path, times)
        return real(path, ns=tuple(t - t % (2 * 10**9) for t in ns))

    monkeypatch.setattr(session_index.os, "utime", coarse)
    (store / USER).mkdir(parents=True)
    versions = []
    for _ in range(3):
        mark_list_changed(store, USER)
        versions.append(int(list_version(store, USER)))
    assert versions[0] < versions[1] < versions[2], versions
