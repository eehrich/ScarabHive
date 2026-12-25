"""Links and read-only files: recorded, left out of a look's way, put back.

What is pinned:

* a delete, a move and a rename of a link act on the link, and so does their record: what it
  leads to is neither copied nor written;
* no walk goes through a link, a Windows junction included -- not in a folder a file tool
  deletes, not in a directory outside work trees, not where git goes through one;
* a file whose folder made way for a link is gone, not what the link shows in its place, and a
  rewind takes the link away first;
* a link comes back as the link it was, after the folder it leads to, and one the system
  refuses leaves what stands in its place;
* a file with Windows' read-only attribute is put back or removed, and no temp file stays;
* a path below a file is absent (POSIX says "not a directory").

The links here lead to folders: a symlink on POSIX, a junction on Windows, which needs no right.
"""
from __future__ import annotations

import errno
import os
import shutil
import stat
from pathlib import Path

import pytest

from agent_system.file_rewind import PARTIAL, REFUSED, REWOUND
from file_checkpoints_shell import (
    agent_of,
    changed,
    committed,
    copies,
    counted,
    folder_link,
    leads_to,
    listing,
    picture,
    repository,
    rewind,
    run,
    shell_of,
)
from file_rewind_rig import Rig, call, create, delete, move, rename
from plugins.file_checkpoints import fs

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
SECRET = b"the person's own file"


@pytest.fixture
async def rig(tmp_path):
    rig = await Rig(tmp_path).start()
    yield rig
    await rig.close()


@pytest.fixture
def outside(tmp_path):
    """A folder no file tool may write to, with a file in it."""
    folder = tmp_path / "outside"
    folder.mkdir()
    (folder / "private.txt").write_bytes(SECRET)
    return folder


class TestFileToolsOnALink:

    @pytest.mark.parametrize("operation", ["delete", "move", "rename"])
    async def test_the_link_itself_is_recorded_and_put_back(self, rig, outside, operation):
        link = rig.work / "sub" / "link"
        link.parent.mkdir()
        folder_link(outside, link)
        before = picture(rig.work)
        asked = {"delete": delete(link), "move": move(link, rig.work / "moved"), "rename": rename(link, "renamed")}

        await rig.turn(operation, [asked[operation]])
        assert not os.path.lexists(link), "fixture: the tool did nothing"
        held = copies(rig)
        report = await rig.rewind()

        assert report["status"] == REWOUND, report["text"]
        assert picture(rig.work) == before
        assert SECRET not in held, "what the link leads to was copied"
        assert picture(outside) == {"private.txt": SECRET}

    async def test_a_deleted_folder_with_a_link_in_it_comes_back_with_the_link(self, rig, outside):
        folder = rig.work / "proj"
        folder.mkdir()
        (folder / "a.txt").write_bytes(b"A")
        folder_link(outside, folder / "link")
        folder_link(folder, folder / "itself")     # walked into, it has no end
        before = picture(rig.work)

        await rig.turn("delete", [delete(folder, recursive=True)])
        assert picture(rig.work) == {}, "fixture: nothing was deleted"
        held = copies(rig)
        report = await rig.rewind()

        assert report["status"] == REWOUND, report["text"]
        assert picture(rig.work) == before
        assert SECRET not in held
        assert len(report["restored"]) == 4, report["restored"]

    async def test_a_link_comes_back_after_the_folder_it_leads_to(self, rig):
        """A junction cannot be made to a folder that is not there, and "a-link" sorts before it."""
        folder = rig.work / "real"
        folder.mkdir()
        (folder / "f.txt").write_bytes(b"F")
        folder_link(folder, rig.work / "a-link")
        before = picture(rig.work)

        await rig.turn("delete both", [delete(rig.work / "a-link")], [delete(folder, recursive=True)])
        assert picture(rig.work) == {}, "fixture: nothing was deleted"
        report = await rig.rewind()

        assert report["status"] == REWOUND, report["text"]
        assert picture(rig.work) == before


class TestACommandOnALink:

    async def test_outside_a_work_tree_the_folder_behind_it_is_not_looked_at(self, rig, outside):
        link = rig.work / "link"
        folder_link(outside, link)
        (rig.work / "a.txt").write_bytes(b"A")
        before = picture(rig.work)
        held = []

        def command():
            held.extend(copies(rig))
            os.unlink(link)
            (rig.work / "a.txt").write_bytes(b"changed")

        await run(rig, command)
        entries = await listing(rig)
        report = await rewind(rig)

        assert b"A" in held, "fixture: the look kept nothing"
        assert SECRET not in held, "a file behind the link was copied"
        assert changed(entries) == {"link": "deleted", "a.txt": "modified"}
        assert report["status"] == REWOUND, report["text"]
        assert picture(rig.work) == before

    @needs_git
    async def test_in_a_work_tree_what_git_lists_behind_it_stands_for_the_link(self, rig, outside):
        """git for Windows lists the files behind a junction as if it were a folder."""
        repository(rig.work)
        (rig.work / "a.txt").write_bytes(b"A")
        committed(rig.work)
        link = rig.work / "link"
        folder_link(outside, link)
        before = picture(rig.work)
        held = []

        def command():
            held.extend(copies(rig))
            os.unlink(link)
            (rig.work / "a.txt").write_bytes(b"changed")

        await run(rig, command)
        entries = await listing(rig)
        report = await rewind(rig)

        assert held, "fixture: the look kept nothing, not even the link"
        assert SECRET not in held, "a file behind the link was copied"
        assert changed(entries) == {"link": "deleted", "a.txt": "modified"}
        assert report["status"] == REWOUND, report["text"]
        assert picture(rig.work) == before

    @needs_git
    async def test_a_link_the_command_made_in_a_work_tree_goes_and_the_folder_behind_it_stays(self, rig, outside):
        repository(rig.work)
        (rig.work / "a.txt").write_bytes(b"A")
        committed(rig.work)
        link = rig.work / "link"

        await run(rig, lambda: folder_link(outside, link))
        assert changed(await listing(rig)) == {"link": "created"}
        report = await rewind(rig)

        assert report["status"] == REWOUND, report["text"]
        assert picture(rig.work) == {"a.txt": b"A"}
        assert picture(outside) == {"private.txt": SECRET}

    @needs_git
    async def test_a_link_git_did_not_list_before_is_not_taken_for_the_commands(self, rig, tmp_path):
        """Its folder was empty, so git for Windows said nothing of the junction."""
        repository(rig.work)
        (rig.work / "a.txt").write_bytes(b"A")
        committed(rig.work)
        empty = tmp_path / "empty"
        empty.mkdir()
        link = rig.work / "link"
        folder_link(empty, link)

        await run(rig, lambda: (link / "new.txt").write_bytes(b"N"),
                  lambda: (rig.work / "a.txt").write_bytes(b"changed"))
        report = await rewind(rig)

        assert (rig.work / "a.txt").read_bytes() == b"A", report["text"]
        assert leads_to(link) == empty.resolve(), "the person's link was removed"

    async def test_a_link_made_to_lead_elsewhere_leads_back(self, rig, outside, tmp_path):
        link = rig.work / "link"
        folder_link(outside, link)
        (tmp_path / "elsewhere").mkdir()

        def command():
            os.unlink(link)
            folder_link(tmp_path / "elsewhere", link)

        await run(rig, command)
        assert changed(await listing(rig)) == {"link": "modified"}
        report = await rewind(rig)

        assert report["status"] == REWOUND, report["text"]
        assert leads_to(link) == outside.resolve()

    @pytest.mark.parametrize("in_git", [pytest.param(True, marks=needs_git), False], ids=["work tree", "outside git"])
    @pytest.mark.parametrize("how", ["moved to where it leads", "removed"])
    async def test_a_link_in_the_place_of_a_folder_makes_way_for_its_files(self, rig, outside, in_git, how):
        """Read through the link, ``u.txt`` is still there."""
        folder, elsewhere = rig.work / "d", rig.work / "d2"
        folder.mkdir()
        (folder / "t.txt").write_bytes(b"T")
        if in_git:
            repository(rig.work)
            committed(rig.work)
        (folder / "u.txt").write_bytes(b"the person's only copy")
        (outside / "u.txt").write_bytes(b"the person's only copy")
        before = picture(rig.work)

        def command():
            if how == "removed":
                shutil.rmtree(folder)
                folder_link(outside, folder)
            else:
                folder.rename(elsewhere)
                folder_link(elsewhere, folder)

        await run(rig, command)
        entries = await listing(rig)
        report = await rewind(rig)

        assert [f["change"] for e in entries for f in e["files"] if f["path"] == str(folder / "u.txt")] == ["deleted"]
        assert report["status"] == REWOUND, report["text"]
        after = picture(rig.work)
        after.pop("d2", None)          # an empty folder a command made stays
        assert after == before
        assert (outside / "u.txt").read_bytes() == b"the person's only copy"

    @needs_git
    @pytest.mark.parametrize("linked_before", [False, True])
    async def test_a_tracked_file_whose_folder_made_way_for_a_link_is_gone(self, rig, outside, linked_before):
        """git for Windows reads it through the junction and lists neither the file nor the link; behind a link
        that was there before lies another file, which no look is about."""
        folder, elsewhere = rig.work / "D", outside / "d2"
        folder.mkdir()
        (folder / "T.txt").write_bytes(b"T")
        repository(rig.work)
        committed(rig.work)

        def replaced():
            folder.rename(elsewhere)
            folder_link(elsewhere, folder)

        def changed_behind_it():
            (elsewhere / "T.txt").write_bytes(b"changed")

        if linked_before:
            replaced()
            await run(rig, changed_behind_it)
            assert await listing(rig) == []
            return
        before = picture(rig.work)
        await run(rig, replaced)
        entries = await listing(rig)
        report = await rewind(rig)

        assert changed(entries) == {"D": "created", "T.txt": "deleted"}
        assert report["status"] == REWOUND, report["text"]
        assert picture(rig.work) == before
        assert picture(outside)["d2/T.txt"] == b"T"

    async def test_a_link_in_the_place_of_a_folder_the_file_tool_moved(self, rig):
        folder = rig.work / "d"
        folder.mkdir()
        (folder / "u.txt").write_bytes(b"the person's only copy")
        before = picture(rig.work)
        shell_of(rig).commands.append(lambda: folder_link(rig.work / "d2", folder))

        await rig.turn("build", [move(folder, rig.work / "d2")], [call("shell_execute")], agent=agent_of(rig))
        assert leads_to(folder) == rig.work / "d2", "fixture: no link"
        report = await rewind(rig)

        assert report["status"] == REWOUND, report["text"]
        assert picture(rig.work) == before

    async def test_a_link_the_person_put_there_since_is_not_taken_away(self, rig, outside):
        folder = rig.work / "d"
        folder.mkdir()
        (folder / "u.txt").write_bytes(b"one")

        await rig.turn("delete", [delete(folder / "u.txt")])
        folder.rmdir()
        (outside / "u.txt").write_bytes(b"one")
        folder_link(outside, folder)
        report = await rig.rewind()

        assert report["status"] == REFUSED, report["text"]
        assert [Path(u["path"]).name for u in report["unrestorable"]] == ["u.txt"]
        assert leads_to(folder) == outside

    async def test_a_link_the_system_refuses_leaves_the_agents_file(self, rig, outside, monkeypatch):
        link = rig.work / "current"
        folder_link(outside, link)

        def command():
            os.unlink(link)
            link.write_bytes(b"the agent's work")

        await run(rig, command)

        def refused(*args):
            raise OSError(errno.EPERM, "a required privilege is not held")

        with monkeypatch.context() as patched:
            patched.setattr(fs, "_make_link", refused)
            report = await rewind(rig)
        assert report["status"] == PARTIAL, report["text"]
        assert picture(rig.work) == {"current": b"the agent's work"}

        report = await rewind(rig)
        assert report["status"] == REWOUND, report["text"]
        assert leads_to(link) == outside.resolve()


def _read_only(path) -> None:
    os.chmod(path, stat.S_IREAD)


@pytest.fixture
def unlock(tmp_path):
    """Take the attribute off again: a folder with read-only files in it could not be removed."""
    yield
    for path in tmp_path.rglob("*"):
        if path.is_file():
            os.chmod(path, stat.S_IREAD | stat.S_IWRITE)


class TestReadOnlyFiles:
    """Windows refuses to replace or to remove one; elsewhere the folder's mode decides."""

    async def test_a_file_left_read_only_is_put_back_and_one_made_so_is_removed(self, rig, unlock):
        (rig.work / "a.txt").write_bytes(b"A")

        def command():
            (rig.work / "a.txt").write_bytes(b"changed")
            _read_only(rig.work / "a.txt")
            (rig.work / "new.txt").write_bytes(b"new")
            _read_only(rig.work / "new.txt")

        await run(rig, command)
        report = await rewind(rig)

        assert report["status"] == REWOUND, report["text"]
        assert picture(rig.work) == {"a.txt": b"A"}, "a temp file stayed, or the file was not put back"

    async def test_a_file_that_was_read_only_is_so_again(self, rig, unlock):
        path = rig.work / "a.txt"
        path.write_bytes(b"A")
        _read_only(path)
        mode = stat.S_IMODE(path.stat().st_mode)

        def command():
            os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
            path.write_bytes(b"changed")

        await run(rig, command)
        report = await rewind(rig)

        assert report["status"] == REWOUND, report["text"]
        assert picture(rig.work) == {"a.txt": b"A"}
        assert stat.S_IMODE(path.stat().st_mode) == mode

    def test_a_write_that_fails_leaves_the_file_as_it_was_and_no_temp(self, tmp_path, monkeypatch, unlock):
        """Its temp file carries the read-only attribute too: removed without a look at that, it stayed."""
        path = tmp_path / "a.txt"
        path.write_bytes(b"A")
        _read_only(path)
        mode = path.stat().st_mode

        def refused(*args):
            raise PermissionError(errno.EACCES, "another program holds it")

        monkeypatch.setattr(os, "replace", refused)
        with pytest.raises(PermissionError):
            fs.write_file(path, b"B", stat.S_IREAD)

        assert picture(tmp_path) == {"a.txt": b"A"}
        assert path.stat().st_mode == mode, "the attribute was not set again"


async def test_a_file_in_the_place_of_a_folder_makes_way_for_the_folder_again(rig, monkeypatch):
    """A path below a file: POSIX answers "not a directory" where Windows says "not found"."""
    real = os.lstat

    def posix(path, *args, **kwargs):
        try:
            return real(path, *args, **kwargs)
        except FileNotFoundError:
            if not isinstance(path, int) and not kwargs.get("dir_fd") and os.path.isfile(os.path.dirname(path)):
                raise NotADirectoryError(errno.ENOTDIR, "Not a directory", str(path)) from None
            raise

    folder = rig.work / "conf"
    folder.mkdir()
    (folder / "a.txt").write_bytes(b"A")
    before = picture(rig.work)

    await rig.turn("one file instead", [delete(folder, recursive=True)], [create(folder, "all of it")])
    assert picture(rig.work) == {"conf": b"all of it"}, "fixture: the file did not take the folder's place"
    monkeypatch.setattr(os, "lstat", posix)
    with pytest.raises(NotADirectoryError):
        os.lstat(folder / "a.txt")
    report = await rig.rewind()

    assert report["status"] == REWOUND, report["text"]
    assert picture(rig.work) == before
    assert counted(await listing(rig)) == []
