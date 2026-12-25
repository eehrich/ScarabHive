"""What a look around a command leaves out, gives up on or cannot tell -- and that it says so.

What is pinned:

* the installation's private files and the plugin's own store are never copied, nor by a
  delete, move or rename the tool refuses for them;
* a folder git could not list, a file another program holds, a bare repository: a rewind
  destroys nothing there, and what changed is named;
* a work tree that came inside a new one goes with it;
* over the limits nothing is read before the look gives up, the time is asked for at every
  file, and a look that ran out of it leaves the next one less to do;
* a call whose work goes on after it returned is counted, and so is a rename that changes
  no more than the case of a name;
* in a run held to one folder only that folder is recorded, by a look and by a call it refuses.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import plugins
from agent_system.file_rewind import NOTHING, REWOUND
from file_checkpoints_shell import (
    agent_of,
    changed,
    committed,
    copies,
    counted,
    git,
    listing,
    picture,
    repository,
    rewind,
    run,
    shell_of,
)
from file_rewind_rig import Rig, call, create, delete, move, rename
from file_rewind_rig import replace as put
from plugins.file_checkpoints import fs, limits, snapshot, work_tree
from plugins.file_checkpoints.targets import UNTRACKED
from plugins.file_ops import operations

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
in_and_outside_git = pytest.mark.parametrize("in_git", [pytest.param(True, marks=needs_git), False],
                                             ids=["work tree", "outside git"])
LONG_AGO = time.time() - 86400


@pytest.fixture
async def rig(tmp_path):
    rig = await Rig(tmp_path).start()
    yield rig
    await rig.close()


def _start(work: Path, in_git: bool) -> None:
    (work / "a.txt").write_bytes(b"A")
    if in_git:
        repository(work)
        committed(work)


class TestPrivatePlaces:

    @in_and_outside_git
    async def test_a_session_and_the_plugins_own_store_are_not_copied(self, tmp_path, monkeypatch, in_git):
        rig = Rig(tmp_path)
        rig.store = rig.work / "data" / "file_checkpoints"
        session = rig.work / "data" / "sessions" / "bob" / "s.json"
        session.parent.mkdir(parents=True)
        session.write_bytes(b"bob: my secret plan")
        monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(rig.work / "data" / "sessions"))
        await rig.start()
        try:
            _start(rig.work, in_git)
            if in_git:        # as if it had been told of none of this
                git(rig.work, "rm", "-rq", "--cached", "data")
                git(rig.work, "commit", "-qm", "without data")
            held = []

            def command(text):
                def work():
                    held.extend(copies(rig))
                    (rig.work / "a.txt").write_bytes(text)
                    session.write_bytes(b"bob: " + text)
                return work

            await run(rig, command(b"one"))
            await run(rig, command(b"two"), question="again")     # now the store holds a record of the first
            entries = await listing(rig)
            held.extend(copies(rig))
            report = await rewind(rig, checkpoint=entries[0]["number"])

            assert b"A" in held, "fixture: nothing was copied"
            assert not [copy for copy in held if copy.startswith(b"bob: ")], "a session was copied"
            assert [changed([entry]) for entry in entries] == [{"a.txt": "modified"}] * 2
            assert not _of_the_store(rig), "the look copied from the plugin's own store"
            assert report["status"] == REWOUND, report["text"]
            assert (rig.work / "a.txt").read_bytes() == b"A"
            assert session.read_bytes() == b"bob: two"
        finally:
            await rig.close()

    @pytest.mark.parametrize("operation", ["delete", "move", "rename"])
    async def test_a_folder_the_tool_refuses_for_them_is_not_copied_first(self, rig, monkeypatch, operation):
        data = rig.work / "data"
        session = data / "sessions" / "bob" / "s.json"
        session.parent.mkdir(parents=True)
        session.write_bytes(b"bob: my secret plan")
        monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(data / "sessions"))
        held = []
        refuse = operations._secrets_refused

        def in_the_tool(*paths):
            held.extend(copies(rig))
            return refuse(*paths)

        monkeypatch.setattr(operations, "_secrets_refused", in_the_tool)
        asked = {"delete": delete(data, recursive=True), "move": move(data, rig.work / "moved"),
                 "rename": rename(data, "renamed")}

        messages = await rig.turn(operation, [create(rig.work / "a.txt", "A")], [asked[operation]])

        assert "private files" in messages.results[-1].get("error", ""), "fixture: the tool did not refuse"
        assert held, "fixture: nothing was recorded before the tool ran"
        assert not [copy for copy in held if copy.startswith(b"bob: ")], "a session was copied"

    @needs_git
    def test_a_private_place_is_not_walked_for_what_else_lies_in_it(self, tmp_path, monkeypatch):
        """A work tree found there would be looked at through git."""
        work = (tmp_path / "work").resolve()
        monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(work / "sessions"))
        for folder in (work / "sessions" / "bob", work / "tree"):
            folder.mkdir(parents=True)
            repository(folder)
        (work / "a.txt").write_bytes(b"A")
        look = snapshot._Look(work)

        found = list(snapshot._walk(work, look, 10, snapshot.Clock(10), snapshot.Private()))

        assert found == [work / "a.txt"]
        assert look.nested == [work / "tree"]


def _of_the_store(rig: Rig) -> list:
    """The files of the plugin's own store that its caches of directories outside git know."""
    return [path for manifest in rig.store.glob(".snapshots/*/loose/*/manifest.json")
            for path in json.loads(manifest.read_text(encoding="utf-8"))["files"] if rig.store in Path(path).parents]


@contextmanager
def _closed(folder: Path):
    """``folder`` not to be listed, as a mode or a Windows permission does it. Yields what opens it."""
    if os.name == "nt":
        def icacls(*args):
            subprocess.run(["icacls", str(folder), *args], capture_output=True, check=True)
        icacls("/deny", "*S-1-1-0:(RD)")

        def reopen():
            icacls("/remove:d", "*S-1-1-0")
    else:
        folder.chmod(0o300)

        def reopen():
            folder.chmod(0o755)
    try:
        yield reopen
    finally:
        reopen()


class TestWhatCannotBeTold:

    @in_and_outside_git
    async def test_a_folder_that_could_not_be_listed_keeps_its_files(self, rig, in_git):
        _start(rig.work, in_git)
        folder = rig.work / "closed"
        folder.mkdir()
        (folder / "mine.txt").write_bytes(b"the person's work")
        with _closed(folder) as reopen:
            try:
                os.listdir(folder)
            except PermissionError:
                pass
            else:
                pytest.skip("this user lists it all the same")

            def command():
                reopen()
                (rig.work / "a.txt").write_bytes(b"changed")

            await run(rig, command)
        entries = await listing(rig)
        report = await rewind(rig)

        assert changed(entries) == {"a.txt": "modified"}, "a file that was there before was taken for the command's"
        assert snapshot.UNREADABLE_DIRS in counted(entries)[0], counted(entries)
        assert report["status"] == REWOUND, report["text"]
        assert picture(rig.work) == {"a.txt": b"A", "closed": "<dir>", "closed/mine.txt": b"the person's work"}

    @in_and_outside_git
    async def test_a_file_no_look_can_read_is_told_by_its_time_and_size(self, rig, monkeypatch, in_git):
        """Another program holds it open for itself: booked as changed at every call, it stopped every rewind."""
        _start(rig.work, in_git)
        held = rig.work / "held.db"
        held.write_bytes(b"db")
        real = fs._digest_file

        def digest(path, limit):
            if path == held:
                raise PermissionError(13, "another program is using it")
            return real(path, limit)

        monkeypatch.setattr(fs, "_digest_file", digest)
        await run(rig, lambda: None)
        assert await listing(rig) == [], "nobody changed anything"

        await run(rig, lambda: (rig.work / "a.txt").write_bytes(b"changed"), question="second")
        report = await rewind(rig)
        assert report["status"] == REWOUND, report["text"]

        await run(rig, lambda: held.write_bytes(b"db, longer"), question="third")
        assert changed(await listing(rig)) == {"held.db": "modified"}

    @needs_git
    @pytest.mark.parametrize("in_git", [True, False], ids=["work tree", "outside git"])
    async def test_a_bare_repository_keeps_its_history_and_is_named(self, rig, tmp_path, in_git):
        _start(rig.work, in_git)
        store = rig.work / "store.git"
        git(rig.work, "init", "-q", "--bare", "store.git")
        clone = tmp_path / "clone"
        git(tmp_path, "clone", "-q", str(store), str(clone))

        def push(text):
            (clone / "f.txt").write_text(text)
            committed(clone)
            git(clone, "push", "-q", "origin", "HEAD")

        push("1")
        kept = []
        await run(rig, lambda: kept.extend(copies(rig)))
        assert await listing(rig) == [], "a command that leaves the repository alone names it"

        await run(rig, lambda: push("2"), lambda: (rig.work / "a.txt").write_bytes(b"changed"))
        entries = await listing(rig)
        head = git(store, "log", "--all", "--oneline")
        report = await rewind(rig)

        assert len(head.splitlines()) == 2, "fixture: the push did not arrive"
        assert changed(entries) == {"a.txt": "modified"}, "the repository's own files were recorded"
        assert all(snapshot.GIT_DATA in tool for tool in counted(entries)) and counted(entries), counted(entries)
        assert report["status"] == REWOUND, report["text"]
        assert git(store, "log", "--all", "--oneline") == head
        assert not [copy for copy in kept if copy.startswith(b"ref: ")], "its files were copied"

    @needs_git
    @pytest.mark.parametrize("in_git", [True, False], ids=["work tree", "outside git"])
    async def test_a_work_tree_inside_a_new_one_goes_with_it(self, rig, in_git):
        _start(rig.work, in_git)

        def clone():
            inner = rig.work / "outer" / "libs" / "inner"
            inner.mkdir(parents=True)
            for tree in (rig.work / "outer", inner):
                repository(tree)
                (tree / f"{tree.name}.txt").write_text("cloned")
            (inner / "node_modules").mkdir()

        await run(rig, clone)
        entries = await listing(rig)
        report = await rewind(rig)

        assert changed(entries) == {"outer.txt": "created", "inner.txt": "created"}
        assert ["node_modules directories" in tool for tool in counted(entries)] == [True], "left there, not named"
        assert report["status"] == REWOUND, report["text"]
        assert not [name for name in picture(rig.work) if name.endswith(".txt") and name != "a.txt"]

    @needs_git
    @pytest.mark.parametrize("in_another", [False, True], ids=["alone", "inside another work tree"])
    async def test_after_its_git_is_gone_the_next_command_is_looked_at_all_the_same(self, rig, tmp_path, in_another):
        """Which work tree a directory lies in is kept for a minute."""
        if in_another:
            (tmp_path / ".gitignore").write_text("*\n!work\n!work/a.txt\n")
            repository(tmp_path)
        _start(rig.work, True)

        def without_git():
            for path in sorted((rig.work / ".git").rglob("*"), key=lambda p: -len(p.parts)):
                path.chmod(0o700)
                path.rmdir() if path.is_dir() else path.unlink()
            (rig.work / ".git").rmdir()

        await run(rig, without_git)
        await run(rig, lambda: (rig.work / "a.txt").write_bytes(b"changed"), question="second")
        entries = await listing(rig)
        report = await rewind(rig)

        assert changed(entries[-1:]) == {"a.txt": "modified"}, entries
        assert report["status"] == REWOUND, report["text"]
        assert (rig.work / "a.txt").read_bytes() == b"A"

    @needs_git
    async def test_a_tracked_file_in_a_folder_git_could_not_list_is_not_taken_for_unchanged(self, rig, monkeypatch):
        """On POSIX git names such a folder and says nothing of the edited file in it; Windows' calls it deleted."""
        folder = rig.work / "locked"
        folder.mkdir()
        (folder / "t.txt").write_bytes(b"committed")
        _start(rig.work, True)
        (folder / "t.txt").write_bytes(b"three hours of work, by the person")
        status, asked = work_tree.status, []

        def as_on_posix(view, spec):
            said = status(view, spec)
            asked.append(view)
            return said if len(asked) > 1 else said._replace(
                paths=[p for p in said.paths if folder not in p.parents], unlisted=[*said.unlisted, folder])

        monkeypatch.setattr(work_tree, "status", as_on_posix)
        await run(rig, lambda: (rig.work / "a.txt").write_bytes(b"changed"))
        entries = await listing(rig)
        report = await rewind(rig, overwrite=True)

        assert len(asked) == 2, "fixture: the look asked git some other way"
        assert changed(entries) == {"a.txt": "modified"}
        assert "could not tell from before" in counted(entries)[0]
        assert report["status"] == REWOUND, report["text"]
        assert (folder / "t.txt").read_bytes() == b"three hours of work, by the person"


class TestTheLimits:

    @pytest.fixture
    def reads(self, monkeypatch):
        """The files a look read."""
        found = []
        real = snapshot.read_state

        def read_state(path, limit):
            found.append(path.name)
            return real(path, limit)

        for module in (snapshot, work_tree):
            monkeypatch.setattr(module, "read_state", read_state)
        return found

    @staticmethod
    def _files(work: Path, count: int) -> None:
        for number in range(count):
            (work / f"f{number:02}.txt").write_bytes(b"%02d" % number * 50)
            os.utime(work / f"f{number:02}.txt", (LONG_AGO, LONG_AGO))

    @pytest.mark.parametrize("limit", [{"snapshot_max_files": 9}, {"snapshot_max_bytes": 950}], ids=["files", "bytes"])
    async def test_over_a_limit_nothing_is_read_first(self, tmp_path, reads, limit):
        rig = await Rig(tmp_path).start(**limit)
        try:
            self._files(rig.work, 10)

            await run(rig, lambda: None)

            assert "not recorded: more than" in counted(await listing(rig))[0]
            assert reads == [], "files were read and copied for a look that gives up"
            assert not list(rig.store.glob(".snapshots/*/*/*/blobs/*"))
        finally:
            await rig.close()

    def test_a_new_file_is_not_held_against_every_known_one(self, tmp_path, monkeypatch):
        work = (tmp_path / "work").resolve()
        work.mkdir()
        self._files(work, 60)
        look = snapshot.Snapshot([("fs", work)], snapshot.Limits(1000, 1000, 100000), tmp_path / "call",
                                 snapshot.Caches(tmp_path / "loose")).take()
        for number in range(60):
            (work / f"new{number:02}.txt").write_bytes(b"new")
        real, asked = snapshot.key_of, []
        monkeypatch.setattr(snapshot, "key_of", lambda path: asked.append(path) or real(path))

        found = look.finish()

        assert len(found) == 60, "fixture: not every new file was found"
        assert len(asked) < 60 * 60, f"{len(asked)} names compared for 60 new files beside 60 known ones"

    @needs_git
    async def test_over_the_byte_limit_nothing_is_copied_from_a_work_tree(self, tmp_path, reads):
        rig = await Rig(tmp_path).start(snapshot_max_bytes=950)
        try:
            repository(rig.work)
            self._files(rig.work, 10)

            await run(rig, lambda: None)

            assert "not recorded: more bytes to copy" in counted(await listing(rig))[0]
            assert reads == []
        finally:
            await rig.close()

    async def test_the_time_is_asked_for_at_every_file_and_the_next_look_goes_on(self, rig, reads, monkeypatch):
        """Twenty files in one folder, a look that has time for a few: a directory is no unit of time."""
        self._files(rig.work, 20)
        rig.plugin.snapshot_limits = replace(rig.plugin.snapshot_limits, seconds=8)
        now = [0.0]
        monkeypatch.setattr(limits, "time",
                            SimpleNamespace(monotonic=lambda: now[0], time=time.time, time_ns=time.time_ns))
        real = snapshot.read_state

        def a_second_per_file(path, limit):
            now[0] += 1
            return real(path, limit)

        monkeypatch.setattr(snapshot, "read_state", a_second_per_file)
        await run(rig, lambda: None)
        first = list(reads)
        assert "looking took longer than" in counted(await listing(rig))[0]
        assert 0 < len(first) < 12, f"{len(first)} of 20 files read in a look that had time for 8"

        await run(rig, lambda: None, question="second")
        await run(rig, lambda: None, question="third")
        assert sorted(reads) == sorted(p.name for p in rig.work.iterdir()), "a file was read twice, or never"

        await run(rig, lambda: (rig.work / "f00.txt").write_bytes(b"changed"), question="fourth")
        assert changed((await listing(rig))[-1:]) == {"f00.txt": "modified"}


class TestCallsThatGoOn:

    async def test_a_command_sent_to_the_background_is_counted_with_that_reason(self, rig):
        (rig.work / "a.txt").write_bytes(b"A")
        shell = shell_of(rig)
        looks = []
        shell.commands.append(lambda: looks.extend(copies(rig)))

        await rig.turn("build", [call("shell_execute", background="true")], agent=agent_of(rig))

        assert counted(await listing(rig)) == ["shell_execute (not recorded: it goes on in the background)"]
        assert b"A" not in looks, "looked at for nothing"

    async def test_a_background_flag_that_says_no_is_looked_at(self, rig):
        """Models send it as text, and "false" is a true value."""
        shell = shell_of(rig)
        shell.commands.append(lambda: (rig.work / "new.txt").write_bytes(b"N"))

        await rig.turn("build", [call("shell_execute", background="false")], agent=agent_of(rig))

        entries = await listing(rig)
        assert changed(entries) == {"new.txt": "created"} and counted(entries) == []

    @pytest.mark.parametrize(("kind", "tool", "answer"), [
        ("coding_cli", "run_task", {"status": "success", "run_id": "r1", "state": "running"}),
        ("stategraph", "run_machine", {"status": "success", "run_id": "r1", "run_status": "running"})])
    async def test_a_run_still_going_when_the_call_returned_is_named(self, rig, kind, tool, answer):
        shell = shell_of(rig, kind, tool)

        def work():
            (rig.work / "so_far.txt").write_bytes(b"S")
            return answer

        shell.commands.extend([work, lambda: {**answer, "state": "done", "run_status": "done"}])
        await rig.turn("build", [call(shell._tool)], agent=agent_of(rig))
        await rig.turn("another", [call(shell._tool)], agent=agent_of(rig))

        entries = await listing(rig)
        assert changed(entries) == {"so_far.txt": "created"}
        assert counted(entries) == [
            f"{shell._tool} (partly not recorded: it was still going when the call returned)"]


class TestACaseOnlyRename:

    @pytest.fixture(autouse=True)
    def one_file(self, tmp_path):
        (tmp_path / "Probe").write_text("")
        if not (tmp_path / "probe").exists():
            pytest.skip("the file system tells Notes.txt from notes.txt")

    @pytest.mark.parametrize("how", ["rename", "move"])
    async def test_by_a_file_tool_it_is_counted_with_that_reason(self, rig, how):
        old, new = rig.work / "notes.txt", rig.work / "Notes.txt"
        old.write_bytes(b"N")

        await rig.turn("respell", [rename(old, "Notes.txt") if how == "rename" else move(old, new)])
        if os.listdir(rig.work) != ["Notes.txt"]:
            pytest.skip("file_ops refuses it")
        entries = (await rig.checkpoints())["checkpoints"]
        assert counted(entries) == ["fs_manage (not recorded: it changed only the case of a name)"]
        assert changed(entries) == {}
        report = await rig.rewind()

        assert report["status"] == NOTHING and report["untracked"], "the rewind claims to be exact"
        assert picture(rig.work) == {"Notes.txt": b"N"}

    async def test_by_a_command_it_is_named(self, rig):
        (rig.work / "notes.txt").write_bytes(b"N")

        await run(rig, lambda: os.rename(rig.work / "notes.txt", rig.work / "Notes.txt"))

        assert os.listdir(rig.work) == ["Notes.txt"], "fixture: not renamed"
        assert counted(await listing(rig)) == ["shell_execute (partly not recorded: the case of a name)"]


class TestARunHeldToOneFolder:
    """file_ops's bound ``root``: the sandbox beside the folder is other runs'."""

    @staticmethod
    def _two_folders(rig: Rig, in_git: bool = False) -> dict:
        """mine and theirs, each with a file; the binding to mine."""
        for name in ("mine", "theirs"):
            (rig.work / name).mkdir()
            (rig.work / name / f"{name}.txt").write_text(f"{name} before")
        _start(rig.work, in_git)
        return {"tool_bindings": {"fs/*": {"root": str(rig.work / "mine")}}}

    @staticmethod
    def _two_runs_work(rig: Rig) -> None:
        for name in ("mine", "theirs"):
            (rig.work / name / f"{name}.txt").write_text(f"{name} after")

    @in_and_outside_git
    async def test_what_another_run_changes_meanwhile_is_not_undone_with_it(self, rig, in_git):
        held = self._two_folders(rig, in_git)

        await run(rig, lambda: self._two_runs_work(rig), **held)
        assert changed(await listing(rig)) == {"mine.txt": "modified"}
        report = await rewind(rig)

        assert report["status"] == REWOUND, report["text"]
        assert (rig.work / "mine" / "mine.txt").read_text() == "mine before"
        assert (rig.work / "theirs" / "theirs.txt").read_text() == "theirs after"

    @in_and_outside_git
    @pytest.mark.parametrize("bound", [True, False], ids=["held", "held to none"])
    @pytest.mark.parametrize("what", ["delete", "create", "edit"])
    async def test_nor_is_it_with_a_call_the_folder_refuses(self, rig, monkeypatch, in_git, bound, what):
        """All calls of a step are planned before the first runs: the other run writes while the command goes on."""
        held, theirs = self._two_folders(rig, in_git), rig.work / "theirs" / "theirs.txt"
        monkeypatch.setattr(rig.fs, "require_root", not bound)
        refused = {"delete": delete(theirs.parent, recursive=True), "create": create(theirs, "x", overwrite=True),
                   "edit": put(theirs, "before", "x")}[what]
        shell = shell_of(rig)
        shell.commands.append(lambda: self._two_runs_work(rig))

        model = await rig.turn("both", [refused, call(shell._tool)], agent=agent_of(rig), **(held if bound else {}))
        assert model.results[0]["error_type"] == "SecurityError", "fixture: the call was let through"
        assert "theirs.txt" not in changed(await listing(rig))
        await rewind(rig)

        assert theirs.read_text() == "theirs after"

    @in_and_outside_git
    async def test_a_folder_a_command_makes_again_is_recorded(self, rig, in_git):
        held, mine = self._two_folders(rig, in_git), rig.work / "mine"

        def again() -> None:
            mine.mkdir()
            (mine / "mine.txt").write_text("mine again")
            (mine / "new.txt").write_text("new")

        await run(rig, lambda: shutil.rmtree(mine), question="away", **held)
        await run(rig, again, question="and back", **held)
        entries = await listing(rig)
        assert changed(entries[-1:]) == {"mine.txt": "created", "new.txt": "created"} and counted(entries) == []
        report = await rewind(rig)

        assert report["status"] == REWOUND, report["text"]
        assert not (mine / "mine.txt").exists() and not (mine / "new.txt").exists()
        report = await rewind(rig, checkpoint=entries[0]["number"])
        assert (mine / "mine.txt").read_text() == "mine before", report["text"]

    async def test_a_folder_whose_place_is_gone_is_not_taken_for_an_empty_one(self, tmp_path):
        """A drive that comes back brings its files: recorded as made by the call, a rewind would delete them."""
        gone, not_made = snapshot._Look(tmp_path / "drive" / "folder"), snapshot._Look(tmp_path / "folder")
        for look in (gone, not_made):
            clock = limits.Clock(10)
            assert list(snapshot._walk(look.root, look, 10, clock, snapshot.Private(None))) == []
        assert not snapshot._walked(gone, gone.root / "a.txt") and snapshot._walked(not_made, not_made.root / "a.txt")

    async def test_a_server_that_refuses_the_run_is_named_beside_one_that_does_not(self, rig, tmp_path, monkeypatch):
        monkeypatch.setattr(rig.fs, "require_root", True)
        (tmp_path / "own").mkdir()
        rig.registry.register("own", rig._file_server("own", [tmp_path / "own"]))
        rig.agent("with_shell", allowed=["fs/*", "own/*", "shell/*"])

        def command() -> None:
            (tmp_path / "own" / "a.txt").write_text("a")
            (rig.work / "b.txt").write_text("b")

        await run(rig, command)

        entries = await listing(rig)
        assert changed(entries) == {"a.txt": "created"}
        assert counted(entries) == ["shell_execute (partly not recorded: the folders of fs, which refuses this run)"]

    @needs_git
    async def test_a_look_at_one_folder_says_nothing_of_a_file_beside_it(self, rig, tmp_path):
        """Git was asked about the folder alone: a tracked file beside it is not one that was missing."""
        self._two_folders(rig, in_git=True)
        theirs = rig.work / "theirs" / "theirs.txt"

        def saw(root: Path) -> tuple:
            look = snapshot.Snapshot([("fs", root)], rig.plugin.snapshot_limits, tmp_path / f"look_{root.name}",
                                     snapshot.Caches(tmp_path / "loose"), rig.store)
            look.take()
            try:
                return look.saw(theirs, fs.State(fs.ABSENT)), look.saw(theirs, fs.fingerprint(theirs))
            finally:
                look.release()

        assert saw(rig.work) == (False, True), "fixture: a look at all of it knows the file"
        assert saw(rig.work / "mine") == (False, False)

    async def test_held_to_none_where_the_server_requires_a_folder_the_call_is_counted(self, rig, monkeypatch):
        monkeypatch.setattr(rig.fs, "require_root", True)
        (rig.work / "theirs").mkdir()

        await run(rig, lambda: (rig.work / "theirs" / "theirs.txt").write_text("theirs"))

        entries = await listing(rig)
        assert changed(entries) == {} and counted(entries) == ["shell_execute"]
        await rewind(rig)
        assert (rig.work / "theirs" / "theirs.txt").read_text() == "theirs"


@pytest.mark.parametrize("kind", sorted(UNTRACKED))
def test_every_counted_tool_is_one_its_plugin_offers(kind):
    """A tool renamed or gone from its plugin would leave the calls of its successor out without a word."""
    schema = (Path(plugins.__path__[0]) / kind / "schema.yaml").read_text(encoding="utf-8")
    offered = set(re.findall(r'name: *"?\{\{ *\w+ *\}\}_(\w+)', schema))

    assert offered, "fixture: no tool found in the schema"
    assert UNTRACKED[kind] - {"*"} <= offered
