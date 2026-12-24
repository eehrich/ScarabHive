"""What counts as seen of a session's file: what this process wrote, and a load it read into a tracker.

SessionManager.changed_on_disk tells the claim of a session (api/session_writes._bring_the_copy_up_to_date) whether another
process wrote the file since this one last had it -- then the copy in memory is read again. A load only to show
or ask the session (the web UI opening it, a check of its record) used to count as seen as well: what another
process wrote before it was hidden, and the stale copy was saved over that turn.
"""
from __future__ import annotations

import os

import pytest

from agent_system.services.session_cache import SessionCache
from agent_system.services.session_manager import SessionManager
from agent_system.services.session_store import SessionNotFoundError


async def _saved(manager: SessionManager, messages: list[str]) -> dict:
    session = await manager.create_session(user_id="alice", session_id="s1", agent_name="coder", llm_profile="normal")
    session["messages"] = [{"role": "user", "content": text} for text in messages]
    await manager.save_session(session)
    return session


async def _written_by_another_process_since(manager: SessionManager, tmp_path) -> None:
    """The file is no longer the one this manager saw: another mtime, as a write by another process gives it."""
    path = tmp_path / "alice" / "s1.json"
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))


async def test_a_write_by_another_process_just_after_ours_is_seen_whatever_its_file_time(tmp_path):
    """A file's time advances in steps (~16 ms on Windows) and lags time.time(): held against the clock, a write by
    another process right after one of ours stamped no later than ours and went unseen -- the claim then kept the
    stale copy in memory."""
    ours, theirs = SessionManager(storage_path=str(tmp_path)), SessionManager(storage_path=str(tmp_path))
    await _saved(ours, ["first"])
    path = tmp_path / "alice" / "s1.json"
    our_write = path.stat()
    record = await theirs.load_session("alice", "s1")
    record["messages"].append({"role": "user", "content": "theirs"})
    await theirs.save_session(record)
    os.utime(path, ns=(our_write.st_atime_ns, our_write.st_mtime_ns))  # the same file time as our own write

    assert ours.changed_on_disk("alice", "s1") is True
    assert [m["content"] for m in (await ours.load_session("alice", "s1"))["messages"]] == ["first", "theirs"], \
        "the cached copy was served over the other process's write"


async def test_a_write_landing_during_a_load_is_read_on_the_next_one(tmp_path):
    """The load marks the file before it reads it: marked after, a write by another process landing in between gave
    the older copy the newer file's mark, and every later load was served that copy from the cache."""
    ours, theirs = SessionManager(storage_path=str(tmp_path)), SessionManager(storage_path=str(tmp_path))
    await _saved(theirs, ["first"])
    read = ours._read_session_file_async

    async def read_then_another_process_writes(path):
        data = await read(path)
        newer = await theirs.load_session("alice", "s1")
        newer["messages"].append({"role": "user", "content": "theirs"})
        await theirs.save_session(newer)
        return data

    ours._read_session_file_async = read_then_another_process_writes
    assert [m["content"] for m in (await ours.load_session("alice", "s1"))["messages"]] == ["first"], "fixture"
    ours._read_session_file_async = read

    assert [m["content"] for m in (await ours.load_session("alice", "s1"))["messages"]] == ["first", "theirs"]


async def test_a_write_landing_before_a_load_reads_is_no_change_once_read(tmp_path):
    """Marked only before the read, a write by another process landing before the read gave the copy -- already
    the newer file -- the older file's mark: read into a tracker, the next claim saw a change and read the file
    again, over what a run of this process had not saved yet."""
    ours, theirs = SessionManager(storage_path=str(tmp_path)), SessionManager(storage_path=str(tmp_path))
    await _saved(theirs, ["first"])
    read = ours._read_session_file_async

    async def another_process_writes_then_read(path):
        newer = await theirs.load_session("alice", "s1")
        newer["messages"].append({"role": "user", "content": "theirs"})
        await theirs.save_session(newer)
        return await read(path)

    ours._read_session_file_async = another_process_writes_then_read
    loaded = await ours.load_session("alice", "s1")
    ours.mark_seen("s1")

    assert [m["content"] for m in loaded["messages"]] == ["first", "theirs"], "fixture"
    assert ours.changed_on_disk("alice", "s1") is not True


async def test_a_load_that_only_shows_the_session_does_not_count_as_seen(tmp_path):
    manager = SessionManager(storage_path=str(tmp_path))
    await _saved(manager, ["first"])
    assert manager.changed_on_disk("alice", "s1") is False, "fixture: its own save is not seen"
    await _written_by_another_process_since(manager, tmp_path)

    await manager.load_session("alice", "s1")

    assert manager.changed_on_disk("alice", "s1") is True, "the load hid the other process's write"


async def test_a_load_read_into_a_tracker_counts_as_seen(tmp_path):
    manager = SessionManager(storage_path=str(tmp_path))
    await _saved(manager, ["first"])
    await _written_by_another_process_since(manager, tmp_path)

    await manager.load_session("alice", "s1")
    manager.mark_seen("s1")

    assert manager.changed_on_disk("alice", "s1") is False


async def test_what_was_seen_outlives_the_cache_and_is_bounded_on_its_own(tmp_path, monkeypatch):
    """Tied to the cache, sessions only browsed (the cache is an LRU of every load) pushed out the stamps of
    sessions that sit in a tracker -- whose next claim then fell back to guessing by length."""
    manager = SessionManager(storage_path=str(tmp_path))
    await _saved(manager, ["first"])
    manager._cache.max_size = 1
    await manager.create_session(user_id="alice", session_id="s2", agent_name="coder", llm_profile="normal")
    assert "s1" not in manager._cache.entries, "fixture: s1 was not evicted"
    assert manager.changed_on_disk("alice", "s1") is False, "the eviction took what was seen with it"

    monkeypatch.setattr(SessionCache, "SEEN_KEPT", 2)
    await manager.save_session(await manager.load_session("alice", "s1"))  # s1 seen again: the newest now
    await manager.create_session(user_id="alice", session_id="s3", agent_name="coder", llm_profile="normal")
    assert list(manager._cache.seen) == ["s1", "s3"], "not bounded, or not the one seen longest ago that went"

    manager.clear_cache()
    assert manager._cache.seen == {}


async def test_a_session_read_into_a_tracker_is_seen_as_it_was_read(tmp_path):
    """SessionService.load_and_restore_session marks what it put into the tracker as seen: the next claim does not
    read the file again -- over what a run of this process added and has not saved yet."""
    from types import SimpleNamespace

    from agent_system.servers.agent.components.session_tracking import SessionTracker
    from agent_system.services.session_service import SessionService

    manager = SessionManager(storage_path=str(tmp_path))
    await _saved(manager, ["first"])
    await _written_by_another_process_since(manager, tmp_path)
    agent = SimpleNamespace(agent_config=None, _session_tracker=SessionTracker({}))

    exists, _count = await SessionService(manager).load_and_restore_session(agent, "alice", "s1")

    assert exists
    assert manager.changed_on_disk("alice", "s1") is False, "what the tracker holds counts as unseen"


async def test_a_deleted_session_leaves_nothing_seen(tmp_path):
    manager = SessionManager(storage_path=str(tmp_path))
    await _saved(manager, ["first"])

    await manager.delete_session("alice", "s1", create_backup=False)

    assert "s1" not in manager._cache.seen


async def _renamed(manager: SessionManager) -> None:
    await manager.rename_session("alice", "s1", "a new title")


async def _metadata_updated(manager: SessionManager) -> None:
    await manager.update_session_metadata("alice", "s1", {"tags": ["pinned"]})


async def _vars_replaced(manager: SessionManager) -> None:
    await manager.replace_session_context_vars("alice", "s1", {"aufgabe": "World"})


async def _reinstated(manager: SessionManager) -> None:
    record = await manager.peek_session("alice", "s1")
    await manager.delete_session("alice", "s1", create_backup=False)
    manager._deleted.discard("s1")  # as the archive's restore finds it: gone from the store
    await manager.reinstate_session(record)


@pytest.mark.parametrize("write", [_renamed, _metadata_updated, _vars_replaced, _reinstated],
                         ids=["rename", "metadata", "vars", "reinstate"])
async def test_what_this_process_writes_is_seen(tmp_path, write):
    """A write of this manager is no change another process made: read back for it, the copy in memory lost what
    a run of this process has not saved yet (a rename in the web UI during a run's session-end hooks)."""
    manager = SessionManager(storage_path=str(tmp_path))
    await _saved(manager, ["first"])
    await _written_by_another_process_since(manager, tmp_path)  # so that only the write can make it seen

    await write(manager)

    assert manager.changed_on_disk("alice", "s1") is False


async def test_a_session_this_process_created_is_seen(tmp_path):
    manager = SessionManager(storage_path=str(tmp_path))

    await manager.create_session(user_id="alice", session_id="s1", agent_name="coder", llm_profile="normal")

    assert manager.changed_on_disk("alice", "s1") is False


async def test_an_empty_record_is_read_into_the_tracker_like_any_other(tmp_path):
    """A record with no messages was left out: the copy in memory stayed as it was -- one another process emptied
    since (/undo down to nothing) was saved back by the next save -- and nothing counted as seen."""
    from types import SimpleNamespace

    from agent_system.llm.models import ChatMessage
    from agent_system.servers.agent.components.session_tracking import SessionTracker
    from agent_system.services.session_service import SessionService

    manager = SessionManager(storage_path=str(tmp_path))
    await _saved(manager, [])
    tracker = SessionTracker({})
    tracker.set_session_messages("s1", [ChatMessage(role="user", content="a copy another process emptied since")])
    agent = SimpleNamespace(agent_config=None, _session_tracker=tracker)

    exists, count = await SessionService(manager).load_and_restore_session(agent, "alice", "s1")

    assert (exists, count) == (True, 0)
    assert tracker.get_session_messages("s1") == []
    assert tracker.emptied("s1"), "the next save would not write it empty"
    assert manager.changed_on_disk("alice", "s1") is False


async def test_a_stamp_that_cannot_be_set_does_not_undo_the_restore(tmp_path):
    """The restore has put the session into the tracker when it marks it seen: a failure there reported the whole
    restore as failed, and open_for_run took the session for a new one and dropped what it had just read."""
    from types import SimpleNamespace

    from agent_system.servers.agent.components.session_tracking import SessionTracker
    from agent_system.services.session_service import SessionService

    manager = SessionManager(storage_path=str(tmp_path))
    await _saved(manager, ["first"])

    def broken(session_id):
        raise RuntimeError("no stamp")

    manager.mark_seen = broken
    agent = SimpleNamespace(agent_config=None, _session_tracker=SessionTracker({}))

    assert await SessionService(manager).load_and_restore_session(agent, "alice", "s1") == (True, 1)


async def test_a_session_another_process_deleted_is_gone_here_too(tmp_path):
    """The copy in the cache was served for minutes, and a run that went on with it wrote the deleted session back."""
    ours, theirs = SessionManager(storage_path=str(tmp_path)), SessionManager(storage_path=str(tmp_path))
    await _saved(ours, ["first"])
    assert (await ours.load_session("alice", "s1"))["messages"], "fixture: not cached"
    await theirs.delete_session("alice", "s1")

    with pytest.raises(SessionNotFoundError):
        await ours.load_session("alice", "s1")
