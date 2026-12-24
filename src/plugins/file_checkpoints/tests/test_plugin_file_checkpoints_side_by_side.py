"""Calls side by side, processes side by side, a session deleted under a run -- and what a record lets go of.

What is pinned:

* calls of one step that see each other's changes do not make them "changed outside", a
  person's edit between two steps still is, also beside a command and after a stopped one;
* a sub-agent that writes for its turn after a later one did: its changes are not taken for
  taken back;
* a look that fails is let go of beside the event loop;
* the copies a running call may need outlast another process's clean-up, for a day at most;
* a run that outlives its session's deletion records nothing more, nor does a sub-agent of
  it; a new conversation under the same ids does;
* room is made only for contents the record does not hold yet;
* a record written while the retention sweep waited for it stays, the cache of a folder that
  is gone goes.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import threading
import time
from dataclasses import replace

import pytest

from agent_system.file_rewind import REFUSED, REWOUND, forget_session_files
from agent_system.services.session_manager import SessionManager
from agent_system.services.session_service import SessionService
from file_checkpoints_shell import agent_of, changed, listing, picture, rewind, run, shell_of
from file_rewind_rig import SESSION, USER, Rig, call, create
from file_rewind_rig import replace as edit
from plugins.file_checkpoints import base, cleanup, snapshot
from plugins.file_checkpoints.store import Journal


@pytest.fixture
async def rig(tmp_path):
    rig = await Rig(tmp_path).start()
    yield rig
    await rig.close()


@pytest.fixture
async def make_rig(tmp_path):
    made = []

    async def make(**config):
        made.append(await Rig(tmp_path).start(**config))
        return made[-1]

    yield make
    for rig in made:
        await rig.close()


async def _sub_session(rig: Rig, agent, session_id: str) -> None:
    """A sub-session as the sub-agent manager files it."""
    sessions = SessionManager(storage_path=str(rig.tmp_path / "sessions"))
    agent._session_service = SessionService(sessions)
    await sessions.create_session(user_id=USER, session_id=session_id, agent_name=agent.name,
                                  llm_profile="normal", parent_session_id=SESSION)


def _rows(rig: Rig) -> list:
    with Journal(rig.store, USER, SESSION).connect() as conn:
        return Journal.changes(conn, [turn.seq for turn in Journal.turns(conn)])


class TestSideBySide:

    async def test_a_command_beside_the_one_that_changed_the_file(self, rig):
        (rig.work / "a.txt").write_bytes(b"A")

        await run(rig, lambda: (rig.work / "a.txt").write_bytes(b"changed"), lambda: None)
        [row] = _rows(rig)
        report = await rewind(rig)

        assert row.outside == ""
        assert row.after_seq == 1, "written again by the call that only saw it"
        assert report["status"] == REWOUND, report["text"]
        assert picture(rig.work) == {"a.txt": b"A"}

    @pytest.mark.parametrize("edit_first", [True, False])
    async def test_a_command_beside_an_edit(self, rig, edit_first):
        path = rig.work / "a.txt"
        path.write_bytes(b"one")
        shell_of(rig).commands.append(lambda: None)
        step = [edit(path, "one", "two"), call("shell_execute")]

        await rig.turn("both", step if edit_first else step[::-1], agent=agent_of(rig))
        assert path.read_bytes() == b"two", "fixture: no edit"
        report = await rewind(rig)

        assert report["status"] == REWOUND, report["text"]
        assert path.read_bytes() == b"one"

    async def test_a_command_beside_a_sub_agent_that_edits_what_it_wrote(self, rig):
        path = rig.work / "a.txt"
        path.write_bytes(b"one")
        child = rig.agent("child")
        await _sub_session(rig, child, "child-s")

        async def command():
            path.write_bytes(b"three")
            await rig.turn("child task", [edit(path, "three", "four")], agent=child, session_id="child-s",
                           request_id="run-main_005_sub_x1")

        shell_of(rig).commands.append(command)
        await rig.turn("build", [edit(path, "one", "two")], [call("shell_execute")], agent=agent_of(rig),
                       request_id="run-main")
        assert path.read_bytes() == b"four", "fixture: the sub-agent did not edit"
        report = await rewind(rig)

        assert report["status"] == REWOUND, report["text"]
        assert path.read_bytes() == b"one"

    @pytest.mark.parametrize("left", [b"four", b"two"], ids=["another content", "the agent's own again"])
    async def test_a_persons_edit_between_two_steps_still_stops_the_rewind(self, rig, left):
        path = rig.work / "a.txt"
        path.write_bytes(b"one")
        shell_of(rig).commands.append(lambda: path.write_bytes(left))

        await rig.turn("build", [edit(path, "one", "two")], [call("shell_execute")], agent=agent_of(rig),
                       before_round={1: lambda: path.write_bytes(b"three, by the person")})
        report = await rewind(rig)

        assert report["status"] == REFUSED, report["text"]
        assert "changed outside" in report["conflicts"][0]["reason"]
        assert path.read_bytes() == left

    async def test_a_persons_edit_from_before_the_command_a_sub_agent_edits_beside(self, rig):
        path = rig.work / "a.txt"
        path.write_bytes(b"one")
        child = rig.agent("child")
        await _sub_session(rig, child, "child-s")

        async def command():
            await rig.turn("child task", [edit(path, "by the person", "by the agent")], agent=child,
                           session_id="child-s", request_id="run-main_005_sub_x1")

        shell_of(rig).commands.append(command)
        await rig.turn("build", [edit(path, "one", "two")], [call("shell_execute")], agent=agent_of(rig),
                       request_id="run-main", before_round={1: lambda: path.write_bytes(b"three, by the person")})
        assert path.read_bytes() == b"three, by the agent", "fixture: the sub-agent did not edit"
        report = await rewind(rig)

        assert report["status"] == REFUSED, report["text"]
        assert path.read_bytes() == b"three, by the agent"

    async def test_a_stopped_command_does_not_hide_a_persons_edit_from_the_next_turn(self, rig):
        """Its look is still held, and the file is as that look saw it when the person edits it."""
        path = rig.work / "a.txt"
        path.write_bytes(b"one")
        under_way = asyncio.Event()

        async def command():
            under_way.set()
            await asyncio.sleep(60)

        shell_of(rig).commands.append(command)
        stopped = asyncio.ensure_future(rig.turn("first", [call("shell_execute")], agent=agent_of(rig),
                                                 request_id="run-a"))
        await under_way.wait()
        stopped.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopped
        assert rig.plugin._snapshots, "fixture: the look is gone already"

        await rig.turn("second", [edit(path, "one", "two")], [edit(path, "two", "one")],
                       [edit(path, "by the person", "by the agent")], agent=agent_of(rig), request_id="run-b",
                       before_round={2: lambda: path.write_bytes(b"three, by the person")})
        report = await rewind(rig)

        assert report["status"] == REFUSED, report["text"]
        assert path.read_bytes() == b"three, by the agent"

    async def test_a_look_that_fails_is_let_go_of_beside_the_event_loop(self, rig, monkeypatch):
        """Letting go waits for the looks other calls take at the same folder."""
        for name in ("a.txt", "b.txt"):
            (rig.work / name).write_bytes(b"x")
        rig.plugin.snapshot_limits = replace(rig.plugin.snapshot_limits, files=1)
        release, threads = snapshot.Snapshot.release, []

        def watched(self):
            threads.append(threading.current_thread())
            release(self)

        monkeypatch.setattr(snapshot.Snapshot, "release", watched)
        await run(rig, lambda: None)

        assert "more than 1 files" in str(await listing(rig)), "fixture: the look did not fail"
        assert threads and threading.current_thread() not in threads


class TestASubAgentInTheBackground:
    """Started in the first turn, it changes a file for that turn after the second did."""

    @pytest.fixture
    async def turns(self, rig):
        path = rig.work / "a.txt"
        path.write_bytes(b"original")
        child = rig.agent("child")
        await _sub_session(rig, child, "child-s")
        await rig.turn("one", [create(rig.work / "x.txt", "x")], request_id="run-one")

        async def change(who: str, old: str, new: str) -> None:
            run_of = {"it": {"agent": child, "session_id": "child-s", "request_id": "run-one_003_async_x1"},
                      "turn two": {"request_id": "run-two"}}[who]
            await rig.turn(who, [edit(path, old, new)], **run_of)
            assert path.read_bytes() == new.encode(), "fixture: no edit"

        return change

    async def test_its_change_goes_on_from_the_later_turns(self, rig, turns):
        """In the order of the turns the changes read BBB -> CCC, original -> BBB."""
        await turns("turn two", "original", "BBB")
        await turns("it", "BBB", "CCC")

        report = await rig.rewind(checkpoint=1)

        assert report["status"] == REWOUND, report["text"]
        assert picture(rig.work) == {"a.txt": b"original"}

    async def test_changes_that_do_not_follow_on_are_not_taken_back(self, rig, turns):
        """Its record says original -> DDD, the later turn's BBB -> original."""
        await turns("it", "original", "BBB")
        await turns("turn two", "BBB", "original")
        await turns("it", "original", "DDD")

        report = await rig.rewind(checkpoint=1)

        assert report["status"] == REFUSED, report["text"]
        assert picture(rig.work)["a.txt"] == b"DDD"


class TestTwoProcesses:
    """Two of them share a user's cache of a folder; here each has caches of its own on it, as each process has."""

    @pytest.fixture
    def look(self, tmp_path):
        work = tmp_path / "work"
        work.mkdir()

        def take(process: str):
            caches = processes.setdefault(process, snapshot.Caches(tmp_path / "loose"))
            snap = snapshot.Snapshot([("fs", work)], snapshot.Limits(1000, 100, 10000),
                                     tmp_path / "calls" / os.urandom(4).hex(), caches)
            return snap.take()

        processes = {}
        self.work, self.blobs = work, lambda: sorted(p.read_bytes() for p in tmp_path.glob("loose/*/blobs/*"))
        return take

    def test_a_clean_up_leaves_what_a_call_of_the_other_may_need(self, look):
        path = self.work / "a.txt"
        path.write_bytes(b"one")
        running = look("first")
        path.write_bytes(b"two!")

        look("second").release()
        [found] = running.finish()

        assert found.source is not None and found.source.read_bytes() == b"one", found.before.note
        running.release()
        look("second").release()
        assert self.blobs() == [b"two!"], "nobody needs the first copy any more"

    def test_within_one_process_a_running_call_keeps_only_its_own_copies(self, look):
        path = self.work / "a.txt"
        path.write_bytes(b"one")
        look("first")
        path.write_bytes(b"two!")
        look("first").release()
        path.write_bytes(b"three")

        look("first").release()

        assert self.blobs() == [b"one", b"three"]

    def test_a_call_that_never_ended_holds_it_up_for_a_day(self, look, monkeypatch):
        path = self.work / "a.txt"
        path.write_bytes(b"one")
        look("ended mid-call")
        path.write_bytes(b"two!")
        look("second").release()
        assert self.blobs() == [b"one", b"two!"], "fixture: the lease did not hold"

        now = time.time()
        monkeypatch.setattr(cleanup, "time", type("Later", (), {"time": staticmethod(
            lambda: now + cleanup.LEASE_SECONDS + 60)}))
        look("second").release()

        assert self.blobs() == [b"two!"]

    def test_a_copy_the_other_cleaned_up_is_made_again(self, look):
        """The file is as this process saw it, its copy is not there: known by mtime alone it counted as kept."""
        path = self.work / "a.txt"
        path.write_bytes(b"one")
        os.utime(path, (time.time() - 3600,) * 2)
        look("first").release()
        path.rename(self.work.parent / "aside")
        look("second").release()
        assert self.blobs() == [], "fixture: the second kept the copy"
        (self.work.parent / "aside").rename(path)

        running = look("first")
        path.write_bytes(b"two!")
        [found] = running.finish()

        assert found.source is not None and found.source.read_bytes() == b"one", found.before.note


class TestADeletedSession:

    async def test_a_sub_agent_that_goes_on_records_nothing(self, rig):
        notes = rig.work / "notes.txt"
        notes.write_bytes(b"the person's text")
        await rig.turn("delegate", [create(rig.work / "parent.txt", "P")])
        child = agent_of(rig)
        await _sub_session(rig, child, "child-s")
        shell_of(rig).commands.append(lambda: forget_session_files(USER, SESSION))

        await rig.turn("work", [create(rig.work / "early.txt", "E")], [call("shell_execute")],
                       [edit(notes, "the person's", "the agent's")], agent=child, session_id="child-s",
                       request_id=f"{rig.request_ids[-1]}_003_async_x1")

        assert notes.read_bytes() == b"the agent's text", "fixture: the sub-agent did not go on"
        assert not list(rig.store.rglob("journal.db")), "the record came back"

    async def test_the_run_itself_records_nothing_and_a_new_conversation_under_its_ids_does(self, rig):
        shell_of(rig).commands.append(lambda: forget_session_files(USER, SESSION))
        await rig.turn("first", [create(rig.work / "a.txt", "A")], [call("shell_execute")],
                       [create(rig.work / "b.txt", "B")], agent=agent_of(rig), request_id="chat")
        assert (rig.work / "b.txt").exists() and not list(rig.store.rglob("journal.db"))

        rig.undo_conversation(agent=agent_of(rig))
        await rig.turn("a new one", [create(rig.work / "c.txt", "C")], agent=agent_of(rig), request_id="chat")

        assert changed(await listing(rig)) == {"c.txt": "created"}

    async def test_another_session_that_uses_its_request_id_goes_on(self, rig):
        """A client numbers its own requests: one id can stand for a run of each of its sessions."""
        await rig.turn("first", [create(rig.work / "a.txt", "A")], agent=agent_of(rig), request_id="chat")
        shell_of(rig).commands.append(lambda: forget_session_files(USER, SESSION))

        await rig.turn("other", [create(rig.work / "b.txt", "B")], [call("shell_execute")],
                       [create(rig.work / "c.txt", "C")], agent=agent_of(rig), session_id="other", request_id="chat")

        entries = (await rig.checkpoints(session_id="other", agent=agent_of(rig)))["checkpoints"]
        assert changed(entries) == {"b.txt": "created", "c.txt": "created"}

    async def test_a_command_looked_at_while_the_session_goes_makes_no_record(self, rig, monkeypatch):
        """The look gave up only after the delete: counted then, the call made the record again."""
        async def look_before(*args):
            await forget_session_files(USER, SESSION)
            return False, "more than 5000 files"

        monkeypatch.setattr(rig.plugin, "_look_before", look_before)
        await run(rig, lambda: None)

        assert not list(rig.store.rglob("journal.db"))


class TestRoom:

    async def test_a_command_on_a_file_the_turn_recorded_already_needs_none(self, make_rig):
        rig = await make_rig(max_session_bytes=260)
        a, b = rig.work / "a.txt", rig.work / "b.txt"
        a.write_bytes(b"a" * 100)
        b.write_bytes(b"b" * 150)
        await run(rig, lambda: a.write_bytes(b"A"), question="one")
        shell_of(rig).commands.extend([lambda: b.write_bytes(b"B" * 150), lambda: b.write_bytes(b"C" * 150)])
        await rig.turn("two", [call("shell_execute")], [call("shell_execute")], agent=agent_of(rig))

        assert [entry["question"] for entry in await listing(rig)] == ["one", "two"], "turn one gave way for nothing"

    @pytest.mark.parametrize("by_command", [True, False], ids=["command", "file tool"])
    async def test_a_content_an_older_turn_keeps_needs_none_and_is_put_back(self, make_rig, by_command):
        rig = await make_rig(max_session_bytes=150)
        a, b = rig.work / "a.txt", rig.work / "b.txt"
        for path in (a, b):
            path.write_bytes(b"x" * 100)
        await run(rig, lambda: a.write_bytes(b"A"), question="one")
        if by_command:
            await run(rig, lambda: b.write_bytes(b"B"), question="two")
        else:
            await rig.turn("two", [create(b, "B", overwrite=True)], agent=agent_of(rig))
        entries = await listing(rig)
        report = await rewind(rig, checkpoint=entries[0]["number"])

        assert [entry["question"] for entry in entries] == ["one", "two"], "turn one gave way for nothing"
        assert report["status"] == REWOUND, report["text"]
        assert picture(rig.work) == {"a.txt": b"x" * 100, "b.txt": b"x" * 100}


class TestTheDailySweep:

    async def test_a_record_written_while_the_sweep_waited_for_it_stays(self, make_rig, monkeypatch):
        rig = await make_rig(retention_days=5)
        await rig.turn("create", [create(rig.work / "a.txt", "A")])
        directory = rig.store / USER / SESSION
        monkeypatch.setattr(base, "journals_older_than", lambda *args: [directory])   # old when they were listed

        rig.plugin._apply_retention()
        assert (directory / "journal.db").exists()

        long_ago = time.time() - 6 * 86400
        os.utime(directory / "journal.db", (long_ago, long_ago))
        rig.plugin._apply_retention()
        assert not directory.exists(), "fixture: the sweep removes nothing"

    async def test_the_cache_of_a_folder_that_is_gone_goes(self, rig):
        (rig.work / "a.txt").write_bytes(b"A")
        await run(rig, lambda: (rig.work / "a.txt").write_bytes(b"changed"))
        caches = rig.store / ".snapshots" / USER / "loose"
        rig.plugin._last_retention = 0.0
        rig.plugin._maybe_apply_retention()
        assert len(list(caches.iterdir())) == 1, "the folder is there"

        shutil.rmtree(rig.work)
        rig.plugin._maybe_apply_retention()
        assert len(list(caches.iterdir())) == 1, "a sweep a day is enough"
        rig.plugin._last_retention = 0.0
        rig.plugin._maybe_apply_retention()

        assert list(caches.iterdir()) == []

    def test_a_cache_from_before_it_named_its_folder_is_told_by_its_files(self, tmp_path):
        for name, folder in (("there", tmp_path / "work"), ("gone", tmp_path / "removed")):
            cache = tmp_path / ".snapshots" / USER / "loose" / name
            cache.mkdir(parents=True)
            (tmp_path / "work").mkdir(exist_ok=True)
            files = ", ".join(f'"{(folder / f).as_posix()}": [1, 1, "file", "d", true, 420]' for f in ("a.txt", "b.txt"))
            (cache / "manifest.json").write_text(f'{{"version": 2, "looked_at": 1, "files": {{{files}}}}}')

        cleanup.clear_lost_caches(tmp_path / ".snapshots")

        assert [p.name for p in (tmp_path / ".snapshots" / USER / "loose").iterdir()] == ["there"]
