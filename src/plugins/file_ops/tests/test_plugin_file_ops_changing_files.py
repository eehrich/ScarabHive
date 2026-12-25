"""Changes to files and folders, driven through call_with_status: writes, deletes, moves and renames that fail, are
cancelled or meet another call leave what was there and nothing of their own.
"""
from __future__ import annotations

import asyncio
import ctypes
import errno
import os
import shutil
import stat
import subprocess
import threading
import time
from pathlib import Path

import pytest

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from agent_system.tools.status import StatusHandler, get_status_bus
from plugins.file_ops import operations, safe_write, textsearch
from plugins.file_ops.server import FileOpsServer

windows_only = pytest.mark.skipif(os.name != "nt", reason="what Windows does with open and read-only files")


class _LastLines(StatusHandler):
    """The status lines that closed a call."""

    def __init__(self):
        self.closing = []

    async def process(self, event):
        if event.phase.value in ("end", "error"):
            self.closing.append(event.message)


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / "root"
    folder.mkdir()
    return folder


@pytest.fixture
async def manage(root, tmp_path):
    """``manage(operation, path, **more)`` through a real server, and ``manage.edit(path, old, new)``."""
    config = ToolServerConfig(type="file_ops", enabled=True)
    config.allowed_directories = [str(root)]
    config.search = {"enable_indexing": False, "enable_semantic_search": False,
                     "chroma_db_path": str(tmp_path / "vectors")}
    server = FileOpsServer("fs", AgentSystemConfig(), config)

    async def call(operation, path, **more):
        path = str(path) if isinstance(path, Path) else path
        return await server.call_with_status("fs_manage", {"operation": operation, "path": path, **more})

    async def edit(path, old, new):
        return await server.call_with_status(
            "fs_replace_string_in_file", {"filePath": str(path), "oldString": old, "newString": new})

    async def read(path):
        return await server.call_with_status("fs_read_file", {"filePath": str(path)})

    call.edit, call.read, call.server = edit, read, server
    yield call
    await server.search_engine.stop()


@pytest.fixture
def impatient(monkeypatch):
    """A change that stays refused gives up at once."""
    monkeypatch.setattr(safe_write, "_PATIENCE_SECONDS", 0.05)


@pytest.fixture
def across_drives(monkeypatch):
    def rename(source, target, *args, **kwargs):
        raise OSError(errno.EXDEV, "Invalid cross-device link", str(source))
    monkeypatch.setattr(os, "rename", rename)


@pytest.fixture
def unhurried(monkeypatch):
    """Every rename takes a moment: the calls of one step are all let in before the first has changed anything."""
    for name in ("replace", "rename"):
        real = getattr(os, name)
        monkeypatch.setattr(os, name, lambda *args, real=real: (time.sleep(0.2), real(*args)))


def tree(folder: Path) -> list[str]:
    return sorted(entry.relative_to(folder).as_posix() for entry in folder.rglob("*"))


# --- open files ------------------------------------------------------------------------------------------------------

@windows_only
async def test_a_change_waits_for_a_reader_to_let_go_of_the_file(manage, root):
    """An open handle denies the rename and the delete; the loop goes on meanwhile."""
    for change in (lambda f: manage.edit(f, "old", "new"),
                   lambda f: manage("create", f, content="new", overwrite=True),
                   lambda f: manage("rename", f, new_name="renamed.txt"),
                   lambda f: manage("move", f, destination=str(root / "moved.txt")),
                   lambda f: manage("delete", f)):
        file = root / "read.txt"
        file.write_text("old")
        reader = open(file)
        asyncio.get_running_loop().call_later(0.2, reader.close)
        result = await change(file)
        assert reader.closed, "the change went through beside the open handle -- this measures nothing"
        assert result["status"] == "success", result


@windows_only
async def test_a_file_that_stays_open_keeps_its_text(manage, root, impatient):
    file = root / "open.txt"
    file.write_text("old")
    with open(file):
        edited = await manage.edit(file, "old", "new")
        written = await manage("create", file, content="new", overwrite=True)

    assert edited["error_type"] == written["error_type"] == "PermissionError", (edited, written)
    assert file.read_text() == "old" and tree(root) == ["open.txt"]


@windows_only
async def test_a_file_in_use_for_a_moment_keeps_its_attributes_too(manage, root, monkeypatch):
    """Where ReplaceFileW is refused for that (older versions do), it is asked again, not given up."""
    file = root / "hidden.txt"
    file.write_text("old")
    real, asked = safe_write._kernel32, []
    real.SetFileAttributesW(str(file), stat.FILE_ATTRIBUTE_HIDDEN)

    class InUse:
        SetFileAttributesW = real.SetFileAttributesW

        @staticmethod
        def ReplaceFileW(*args):
            asked.append(args)
            if len(asked) > 2:
                return real.ReplaceFileW(*args)
            ctypes.set_last_error(32)   # ERROR_SHARING_VIOLATION
            return 0

    monkeypatch.setattr(safe_write, "_kernel32", InUse)

    assert (await manage.edit(file, "old", "new"))["status"] == "success" and file.read_text() == "new"
    assert len(asked) == 3 and os.stat(file).st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN
    assert tree(root) == ["hidden.txt"]


# --- cancelled -------------------------------------------------------------------------------------------------------

async def test_a_cancelled_edit_is_over_before_the_file_is_free_again(manage, root, monkeypatch):
    """Raised at once, the cancel would free the file while the thread goes on, and its write land on the next one's."""
    file = root / "notes.md"
    file.write_text("old")
    real, began, in_place = os.replace, threading.Event(), threading.Event()

    def slow(source, target):
        began.set()
        time.sleep(0.2)
        real(source, target)
        in_place.set()

    monkeypatch.setattr(os, "replace", slow)
    task = asyncio.create_task(manage.edit(file, "old", "one"))
    assert await asyncio.to_thread(began.wait, 20), "nothing was written -- this measures nothing"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert in_place.is_set(), "the cancel was raised while the write went on"
    assert tree(root) == ["notes.md"]
    now = file.read_text()
    assert (await manage.edit(file, now, "two"))["status"] == "success" and file.read_text() == "two"


@pytest.fixture
def own(manage, monkeypatch):
    """What the server remembers as the agent's own writes: (written, gone) of each."""
    remembered = []

    async def remember(params, written=(), moved=(), gone=(), before=None):
        remembered.append(([*written, *moved], list(gone)))

    monkeypatch.setattr(manage.server, "_remember_own", remember)
    return remembered


@pytest.mark.parametrize("change", ["edit", "create", "rename"])
async def test_a_change_that_was_on_the_disk_before_its_cancel_is_remembered_as_the_agents(
        manage, own, root, monkeypatch, change):
    """Else the next turn is told of it as somebody else's."""
    file, new, landed = root / "notes.md", root / "new.md", threading.Event()
    file.write_text("old")
    function = "rename" if change == "rename" else "replace"
    real = getattr(os, function)

    def slow(source, target):
        real(source, target)
        landed.set()
        time.sleep(0.2)

    monkeypatch.setattr(os, function, slow)
    task = asyncio.create_task(manage.edit(file, "old", "one") if change == "edit" else
                               manage("create", new, content="x") if change == "create" else
                               manage("rename", file, new_name="new.md"))
    while not landed.is_set():
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert own == [([file], []) if change == "edit" else ([new], []) if change == "create" else ([new], [file])]


@windows_only
async def test_a_cancelled_delete_of_a_folder_stops_at_the_next_file(manage, own, root, monkeypatch):
    for n in range(40):
        (root / "box" / str(n % 4)).mkdir(parents=True, exist_ok=True)
        (root / "box" / str(n % 4) / f"{n}.txt").write_text("x")
    real, begun = safe_write._remove, threading.Event()

    def slow(remove, path):
        real(remove, path)
        begun.set()
        time.sleep(0.02)

    monkeypatch.setattr(safe_write, "_remove", slow)
    task = asyncio.create_task(manage("delete", root / "box", recursive=True))
    while not begun.is_set():
        await asyncio.sleep(0.005)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(list(root.rglob("*.txt"))) > 20
    assert own == [([root / "box"], [root / "box"])], "the part that is gone, and what is left"


async def test_a_delete_of_a_folder_goes_on_where_somebody_else_removes_a_part_of_it(manage, root, monkeypatch):
    """A build that cleans up after itself, say: what is gone is gone."""
    for name in ("a/1.txt", "b/2.txt", "3.txt", "4.txt", "5.txt"):
        (root / "box" / name).parent.mkdir(parents=True, exist_ok=True)
        (root / "box" / name).write_text("x")
    real, removed = os.unlink, []

    def beside(path, *args, **kwargs):
        removed.append(os.path.basename(path))
        if len(removed) == 1:
            for other in root.glob("box/[345].txt"):
                if other.name != removed[0]:
                    real(other)
            if (root / "box" / "b" / "2.txt").exists() and removed[0] != "2.txt":
                real(root / "box" / "b" / "2.txt")
                os.rmdir(root / "box" / "b")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", beside)
    result = await manage("delete", root / "box", recursive=True)
    assert result["status"] == "success" and not (root / "box").exists(), result


async def test_a_call_cancelled_while_it_waits_for_a_thread_changes_nothing(manage, own, root, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    file = root / "notes.md"
    file.write_text("old")
    loop, free = asyncio.get_running_loop(), threading.Event()
    with ThreadPoolExecutor(1) as pool:
        loop.set_default_executor(pool)
        busy = loop.run_in_executor(None, free.wait)
        task = asyncio.create_task(manage("delete", file))
        await asyncio.sleep(0.1)
        task.cancel()
        loop.call_later(0.1, free.set)
        with pytest.raises(asyncio.CancelledError):
            await task
        await busy

    assert file.read_text() == "old" and own == []


# --- what Windows keeps with a file ----------------------------------------------------------------------------------

def _access(path: Path) -> str:
    said = subprocess.run(["icacls", str(path)], capture_output=True, check=True).stdout
    return said.decode("oem").replace(str(path), "").split("\r\n\r\n")[0]


@windows_only
@pytest.mark.parametrize("change", ["edit", "overwrite"])
async def test_a_changed_file_keeps_its_access_list_attributes_and_streams(manage, root, change):
    file = root / "private.txt"
    file.write_text("old")
    # The rights it inherited made its own, less one entry: a new file in this folder has another list.
    subprocess.run(["icacls", str(file), "/inheritance:d"], capture_output=True, check=True)
    subprocess.run(["icacls", str(file), "/remove", "*S-1-5-32-544"], capture_output=True, check=True)
    with open(f"{file}:note", "w") as stream:
        stream.write("kept")
    ctypes.windll.kernel32.SetFileAttributesW(str(file), stat.FILE_ATTRIBUTE_HIDDEN)
    access, made = _access(file), os.path.getctime(file)   # its creation, on Windows
    (root / "other.txt").write_text("x")
    assert "(I)" not in access and _access(root / "other.txt") != access, "the fixture restricted nothing"

    result = await (manage.edit(file, "old", "new") if change == "edit"
                    else manage("create", file, content="new", overwrite=True))

    assert result["status"] == "success" and file.read_text() == "new", result
    assert _access(file) == access
    assert os.stat(file).st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN
    assert os.path.getctime(file) == made
    assert open(f"{file}:note").read() == "kept"
    assert tree(root) == ["other.txt", "private.txt"]


async def test_the_name_of_a_file_is_there_at_every_moment_of_its_replacement(manage, root):
    file = root / "read.txt"
    file.write_text("0")
    looked, missing, over = 0, 0, threading.Event()

    def look():
        nonlocal looked, missing
        while not over.is_set():
            looked += 1
            missing += not os.path.lexists(file)

    watcher = threading.Thread(target=look)
    watcher.start()
    try:
        for n in range(30):
            assert (await manage("create", file, content=str(n), overwrite=True))["status"] == "success"
    finally:
        over.set()
        watcher.join()

    assert looked > 100, "the watcher hardly ran"
    assert missing == 0, f"no file in {missing} of {looked} looks"


@windows_only
async def test_a_program_that_opens_every_new_name_makes_no_write_leave_a_copy_behind(manage, root):
    """A search, a backup or a virus scanner has the temp names open for a moment."""
    file = root / "a.txt"
    file.write_text("n0")
    opened, over = 0, threading.Event()

    def look():
        nonlocal opened
        while not over.is_set():
            for name in os.listdir(root):
                if name != file.name:
                    try:
                        with open(root / name, "rb") as seen:
                            seen.read()
                            opened += 1
                    except OSError:
                        pass

    watchers = [threading.Thread(target=look) for _ in range(2)]
    for watcher in watchers:
        watcher.start()
    try:
        for n in range(40):
            result = await manage.edit(file, f"n{n}", f"n{n + 1}")
            assert result["status"] == "success", result
    finally:
        over.set()
        for watcher in watchers:
            watcher.join()

    assert opened > 10, "the watchers saw hardly a temp file"
    assert tree(root) == ["a.txt"] and file.read_text() == "n40"


@windows_only
async def test_a_disk_without_hard_links_still_takes_the_write(manage, root, monkeypatch):
    def refused(*args, **kwargs):
        raise OSError(errno.EINVAL, "The file system knows no hard links", None, 1)
    monkeypatch.setattr(os, "link", refused)
    file = root / "a.txt"
    file.write_text("old")

    result = await manage.edit(file, "old", "new")

    assert result["status"] == "success" and file.read_text() == "new" and tree(root) == ["a.txt"], result


# --- read-only -------------------------------------------------------------------------------------------------------

@windows_only
async def test_a_read_only_file_is_not_written_and_the_error_says_what_to_do(manage, root):
    file = root / "locked.txt"
    file.write_text("old")
    os.chmod(file, stat.S_IREAD)

    for result in (await manage.edit(file, "old", "new"),
                   await manage("create", file, content="new", overwrite=True)):
        assert result["status"] == "error" and "read-only" in result["error"] and "attrib -R" in result["error"], result
    assert file.read_text() == "old" and tree(root) == ["locked.txt"]


@windows_only
async def test_a_write_onto_a_file_made_read_only_meanwhile_leaves_no_temp(manage, root, impatient, monkeypatch):
    """The temp has the file's mode by then, and Windows deletes no read-only file."""
    monkeypatch.setattr(operations, "_read_only_refused", lambda path: None)   # the attribute comes after this check
    file = root / "locked.txt"
    file.write_text("old")
    os.chmod(file, stat.S_IREAD)

    with open(file):
        result = await manage.edit(file, "old", "new")

    assert result["status"] == "error" and file.read_text() == "old", result
    assert tree(root) == ["locked.txt"]


async def test_a_recursive_delete_takes_read_only_files_and_folders_along(manage, root):
    """Every git clone has them, and Windows deletes none of them as they are."""
    clone = root / "clone"
    (clone / "objects" / "ab").mkdir(parents=True)
    for name in ("a.txt", "objects/ab/pack", "z.txt"):
        (clone / name).write_text("x")
    os.chmod(clone / "objects" / "ab" / "pack", stat.S_IREAD)
    if os.name == "nt":   # on POSIX the mode of a folder says who may delete in it
        os.chmod(clone / "objects", stat.S_IREAD)

    result = await manage("delete", clone, recursive=True)

    assert result["status"] == "success" and tree(root) == [], result


async def test_a_single_read_only_file_is_deleted(manage, root):
    file = root / "locked.txt"
    file.write_text("x")
    os.chmod(file, stat.S_IREAD)

    assert (await manage("delete", file))["status"] == "success" and tree(root) == []


@windows_only
async def test_a_read_only_file_that_cannot_be_deleted_stays_read_only(manage, root, impatient):
    file = root / "locked.txt"
    file.write_text("x")
    os.chmod(file, stat.S_IREAD)

    with open(file):
        result = await manage("delete", file)

    assert result["status"] == "error" and os.stat(file).st_file_attributes & stat.FILE_ATTRIBUTE_READONLY, result


@windows_only
@pytest.mark.parametrize("recursive", [False, True])
async def test_the_other_names_of_a_deleted_read_only_file_stay_read_only(manage, root, recursive):
    """A local git clone shares its objects with the one it was made of."""
    (root / "clone").mkdir()
    kept, gone = root / "kept.txt", root / "clone" / "gone.txt"
    kept.write_text("x")
    os.link(kept, gone)
    os.chmod(kept, stat.S_IREAD)

    result = await manage("delete", root / "clone" if recursive else gone, recursive=recursive)

    assert result["status"] == "success" and not gone.exists(), result
    assert os.stat(kept).st_file_attributes & stat.FILE_ATTRIBUTE_READONLY


@windows_only
async def test_a_disk_that_deletes_no_read_only_file_as_it_is_loses_it_all_the_same(manage, root, monkeypatch):
    monkeypatch.setattr(safe_write, "_delete_read_only", lambda path: False)
    file = root / "locked.txt"
    file.write_text("x")
    os.chmod(file, stat.S_IREAD)

    assert (await manage("delete", file))["status"] == "success" and tree(root) == []


# --- the event loop ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("module, function, operation", [
    (operations, "_remove_tree", "delete"), (shutil, "copy2", "move")], ids=["delete", "move"])
async def test_deleting_a_tree_and_copying_across_drives_run_off_the_event_loop(
        manage, root, across_drives, monkeypatch, module, function, operation):
    ran, real = [], getattr(module, function)

    def recording(*args, **kwargs):
        ran.append(threading.current_thread())
        return real(*args, **kwargs)

    monkeypatch.setattr(module, function, recording)
    (root / "box").mkdir()
    (root / "box" / "a.txt").write_text("x")
    result = await (manage("delete", root / "box", recursive=True) if operation == "delete" else
                    manage("move", root / "box" / "a.txt", destination=str(root / "b.txt")))

    assert result["status"] == "success", result
    assert ran and threading.main_thread() not in ran


# --- moves that fail ---------------------------------------------------------------------------------------------------

@windows_only
async def test_a_file_open_elsewhere_is_not_copied_by_a_failed_move(manage, root, impatient, monkeypatch):
    monkeypatch.setattr(shutil, "copy2", lambda *args: pytest.fail("copied on one drive"))
    file = root / "report.txt"
    file.write_text("all of it")
    with open(file):
        result = await manage("move", file, destination=str(root / "archive" / "2026" / "report.txt"))

    assert result["status"] == "error" and tree(root) == ["report.txt"], result
    again = await manage("move", file, destination=str(root / "archive" / "2026" / "report.txt"))
    assert again["status"] == "success", again


@pytest.mark.parametrize("fails", ["the copy", "the delete"])
async def test_a_move_across_drives_that_fails_leaves_the_source_alone(
        manage, root, across_drives, impatient, monkeypatch, fails):
    file = root / "big.bin"
    file.write_text("all of it")

    def disk_full(source, target):
        Path(target).write_text("all")
        raise OSError(errno.ENOSPC, "No space left on device", str(target))

    real = os.unlink

    def held(path, *args, **kwargs):
        if Path(path) == file:
            raise PermissionError(errno.EACCES, "In use", str(path))
        real(path, *args, **kwargs)

    if fails == "the copy":
        monkeypatch.setattr(shutil, "copy2", disk_full)
    else:
        monkeypatch.setattr(os, "unlink", held)

    result = await manage("move", file, destination=str(root / "other" / "big.bin"))

    assert result["status"] == "error" and tree(root) == ["big.bin"], result
    assert file.read_text() == "all of it"


async def test_the_copy_of_a_source_that_is_gone_is_never_removed(manage, root, across_drives, monkeypatch):
    file, target = root / "a.txt", root / "other" / "a.txt"
    file.write_text("all of it")
    real = os.unlink

    def gone_yet_failed(path, *args, **kwargs):
        real(path, *args, **kwargs)
        if Path(path) == file:
            raise OSError(errno.EIO, "The answer got lost", str(path))

    monkeypatch.setattr(os, "unlink", gone_yet_failed)
    result = await manage("move", file, destination=str(target))

    assert target.read_text() == "all of it"
    assert result["status"] == "error" and str(target) in result["error"], result


@windows_only
async def test_a_folder_held_open_stays_and_nothing_is_made_for_it(manage, root, impatient):
    box = root / "box"
    box.mkdir()
    (box / "a.txt").write_text("x")
    with open(box / "a.txt"):
        result = await manage("move", box, destination=str(root / "archive" / "box"))

    assert result["status"] == "error" and tree(root) == ["box", "box/a.txt"], result


async def test_a_folder_is_not_moved_into_itself_and_no_folder_is_made_in_it(manage, root):
    box = root / "box"
    box.mkdir()

    result = await manage("move", box, destination=str(box / "sub" / "deeper" / "box"))

    assert result["status"] == "error" and "into itself" in result["error"], result
    assert tree(root) == ["box"]


# --- names -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("folder", [False, True])
@pytest.mark.parametrize("operation", ["rename", "move"])
async def test_the_case_of_a_name_can_be_changed(manage, root, operation, folder):
    entry = root / "Notes"
    if folder:
        entry.mkdir()
        (entry / "a.txt").write_text("x")
    else:
        entry.write_text("x")

    result = await (manage("rename", entry, new_name="notes") if operation == "rename"
                    else manage("move", entry, destination=str(root / "notes")))

    assert result["status"] == "success", result
    assert os.listdir(root) == ["notes"]


@pytest.mark.parametrize("more", [{"operation": "rename", "new_name": "a.txt"}, {"operation": "move"}])
async def test_the_name_an_entry_has_already_is_said_to_be_its_own(manage, root, more):
    file = root / "a.txt"
    file.write_text("x")
    more = dict(more, destination=str(file)) if more["operation"] == "move" else dict(more)

    result = await manage(more.pop("operation"), file, **more)

    assert result["status"] == "error" and "source itself" in result["error"], result
    assert file.read_text() == "x"


async def test_a_second_hard_link_of_the_file_is_another_name_that_is_taken(manage, root):
    one, two = root / "a.txt", root / "b.txt"
    one.write_text("x")
    os.link(one, two)

    result = await manage("rename", one, new_name="b.txt")

    assert result["error_type"] == "FileExistsError" and tree(root) == ["a.txt", "b.txt"], result


def _link_to_folder(link: Path, folder: Path) -> None:
    try:
        link.symlink_to(folder, target_is_directory=True)
    except OSError:   # Windows gives symbolic links to administrators only, junctions to all
        import _winapi
        _winapi.CreateJunction(str(folder), str(link))


def _link_to_nowhere(link: Path) -> None:
    gone = link.parent.parent / "gone"
    gone.mkdir()
    _link_to_folder(link, gone)
    gone.rmdir()
    assert os.path.lexists(link) and not link.exists(), "the link leads somewhere"


@pytest.mark.parametrize("operation", ["rename", "move"])
async def test_a_link_that_leads_nowhere_has_its_name_all_the_same(manage, root, operation):
    link = root / "link"
    _link_to_nowhere(link)
    file = root / "a.txt"
    file.write_text("x")

    result = await (manage("rename", file, new_name="link") if operation == "rename"
                    else manage("move", file, destination=str(link)))

    assert "Already exists" in result["error"] and tree(root) == ["a.txt", "link"], result


async def test_a_name_that_ends_in_a_slash_is_no_file(manage, root):
    file = root / "a.txt"
    file.write_text("x")

    created = await manage("create", f"{root}/archive/", content="x")
    moved = await manage("move", file, destination=f"{root}/archive/")

    assert created["status"] == moved["status"] == "error", (created, moved)
    assert "archive/a.txt" in moved["error"], moved
    assert tree(root) == ["a.txt"]


async def test_a_folder_may_be_moved_to_a_name_that_ends_in_a_slash(manage, root):
    (root / "box").mkdir()
    result = await manage("move", root / "box", destination=f"{root}/crate/")
    assert result["status"] == "success" and tree(root) == ["crate"], result


async def test_a_move_to_a_folder_that_is_there_names_the_place_in_it(manage, root):
    (root / "archive").mkdir()
    file = root / "a.txt"
    file.write_text("x")

    result = await manage("move", file, destination=str(root / "archive"))

    assert result["status"] == "error" and str(root / "archive" / "a.txt") in result["error"], result


async def test_every_folder_made_on_the_way_is_named(manage, root):
    (root / "there").mkdir()
    created = await manage("create", root / "there" / "a" / "b" / "c.txt", content="x")
    moved = await manage("move", created["file_path"], destination=str(root / "there" / "x" / "y" / "c.txt"))

    assert created["created_dirs"] == [str(root / "there" / "a"), str(root / "there" / "a" / "b")]
    assert moved["created_dirs"] == [str(root / "there" / "x"), str(root / "there" / "x" / "y")]


async def test_a_file_on_the_way_is_named(manage, root):
    (root / "a.txt").write_text("x")
    result = await manage("create", root / "a.txt" / "b" / "c.txt", content="x")
    assert result["error_type"] == "NotADirectoryError" and str(root / "a.txt") in result["error"], result
    assert tree(root) == ["a.txt"]


# --- names Windows cannot keep ---------------------------------------------------------------------------------------
# It does not refuse them all: behind a colon the text goes into a hidden stream of an empty file, a trailing dot or
# space is dropped, NUL swallows everything -- and each of them looks like a success.

@windows_only
@pytest.mark.parametrize("how", ["create", "create_in", "move", "rename"])
@pytest.mark.parametrize("name, named", [
    ("10:30 notes.md", "':'"), ("what?.md", "'?'"), ("a<b.md", "'<'"), ('say "so".md', "'\"'"), ("a|b.md", "'|'"),
    ("all*.md", "'*'"), ("tab\there.md", "'\\t'"), ("notes.", "ends in a dot"), ("notes ", "ends in a space"),
    ("NUL", "means a device")])
async def test_a_name_windows_cannot_keep_is_refused_before_anything_is_made(manage, root, how, name, named):
    file = root / "real.txt"
    file.write_text("real")

    result = await {"create": lambda: manage("create", root / name, content="text", overwrite=True),
                    "create_in": lambda: manage("create", f"{root}/new/{name}/a.txt", content="text"),
                    "move": lambda: manage("move", file, destination=f"{root}/new/{name}"),
                    "rename": lambda: manage("rename", file, new_name=name)}[how]()

    assert result["status"] == "error" and named in result["error"], result
    assert os.listdir(root) == ["real.txt"] and file.read_text() == "real"


@pytest.mark.parametrize("name", ["plain.md", ".hidden", "two..dots.md", "a b.md", "\u00e4\u00f6.md", "console.txt",
                                  "nullable.py"])
async def test_ordinary_names_are_kept(manage, root, name):
    result = await manage("create", root / name, content="x")
    assert result["status"] == "success" and os.listdir(root) == [name], result


# --- arguments ---------------------------------------------------------------------------------------------------------

HALF = "half \ud83d"   # the first half of an emoji, as a cut-off escape sends it


@pytest.mark.parametrize("arguments, named", [
    ({"operation": "create", "path": "c1/c2/a.txt", "content": {"key": 1}}, "content"),
    ({"operation": "create", "path": "c1/c2/a.txt", "content": ["line"]}, "content"),
    ({"operation": "create", "path": "c1/c2/a.txt", "content": HALF}, "content"),
    ({"operation": "create", "path": f"c1/{HALF}.txt", "content": "x"}, "path"),
    ({"operation": "create", "path": 7, "content": "x"}, "path"),
    ({"operation": "delete", "path": ["there.txt"]}, "path"),
    ({"operation": "move", "path": "there.txt", "destination": 7}, "destination"),
    ({"operation": "move", "path": "there.txt", "destination": f"c1/{HALF}"}, "destination"),
    ({"operation": "rename", "path": "there.txt", "new_name": {"name": "b"}}, "new_name"),
    ({"operation": "rename", "path": "there.txt", "new_name": HALF}, "new_name"),
    ({"operation": "rename", "path": "there.txt", "new_name": ".."}, "'..'"),
])
async def test_an_argument_that_is_no_text_is_named_before_anything_is_made(manage, root, arguments, named):
    (root / "there.txt").write_text("x")
    arguments = {key: str(root / value) if key in ("path", "destination") and isinstance(value, str) else value
                 for key, value in arguments.items()}
    lines = _LastLines()
    bus = get_status_bus()
    bus.add_handler(lines)
    try:
        result = await manage(**arguments)
    finally:
        bus.remove_handler(lines)

    assert result["error_type"] == "ValidationError" and named in result["error"], result
    assert tree(root) == ["there.txt"]
    assert len(lines.closing) == 1 and len(lines.closing[0]) <= 140, lines.closing


async def test_a_long_refusal_closes_with_a_short_status_line(manage, root):
    """The answer has the whole text, the status line what fits on it."""
    lines = _LastLines()
    bus = get_status_bus()
    bus.add_handler(lines)
    try:
        result = await manage("rename", root / "x", new_name="n" * 300 + "/b")
        missing = await manage.edit(root / ("m" * 200), "a", "b")
    finally:
        bus.remove_handler(lines)

    assert result["status"] == missing["status"] == "error" and len(missing["error"]) > 140
    assert len(lines.closing) == 2 and all(len(line) <= 140 for line in lines.closing), lines.closing


# --- side by side ------------------------------------------------------------------------------------------------------

async def test_a_folder_is_not_renamed_under_a_write_in_it(manage, root, monkeypatch):
    """Renamed meanwhile, the folder takes the write's temp along, and the write fails."""
    box = root / "box"
    box.mkdir()
    real = os.replace

    def slow(source, target):
        time.sleep(0.2)
        real(source, target)

    monkeypatch.setattr(os, "replace", slow)
    created, renamed = await asyncio.gather(
        manage("create", box / "deep" / "a.txt", content="x"),
        manage("rename", box, new_name="crate"))

    assert created["status"] == renamed["status"] == "success", (created, renamed)
    assert tree(root) == ["crate", "crate/deep", "crate/deep/a.txt"]


async def test_a_write_waits_for_the_folder_above_it_to_be_moved(manage, root, monkeypatch):
    """Named by its old place, the file makes the folder anew instead of landing half way."""
    (root / "box").mkdir()
    real = os.rename

    def slow(source, target):
        time.sleep(0.2)
        real(source, target)

    monkeypatch.setattr(os, "rename", slow)
    moved, created = await asyncio.gather(
        manage("move", root / "box", destination=str(root / "crate")),
        manage("create", root / "box" / "a.txt", content="x"))

    assert moved["status"] == created["status"] == "success", (moved, created)
    assert tree(root) == ["box", "box/a.txt", "crate"]


@pytest.mark.parametrize("second", [
    lambda manage, sub: manage("create", sub / "new" / "a.txt", content="mine"),
    lambda manage, sub: manage("create", sub / "a.txt", content="mine", overwrite=True),
    lambda manage, sub: manage.edit(sub / "a.txt", "text", "mine"),
    lambda manage, sub: manage("delete", sub / "a.txt"),
    lambda manage, sub: manage("delete", sub / "box", recursive=True),
    lambda manage, sub: manage("rename", sub / "a.txt", new_name="b.txt"),
    lambda manage, sub: manage("move", sub / "a.txt", destination=str(sub.parent / "taken.txt")),
    lambda manage, sub: manage("move", sub.parent / "mine.txt", destination=str(sub / "mine.txt")),
    lambda manage, sub: manage.read(sub / "a.txt"),
], ids=["create", "overwrite", "edit", "delete", "delete a folder", "rename", "move out", "move in", "read"])
async def test_a_link_put_in_the_place_of_a_folder_meanwhile_lets_no_call_out(
        manage, root, tmp_path, unhurried, second):
    """The call was let in while the folder was one, and waits for the renames of the same step."""
    outside = tmp_path / "outside"
    for folder, text in ((outside, "text outside"), (root / "sub", "text")):
        (folder / "box").mkdir(parents=True)
        (folder / "a.txt").write_text(text)
    _link_to_folder(root / "link", outside)
    (root / "mine.txt").write_text("mine")

    first, link, result = await asyncio.gather(
        manage("rename", root / "sub", new_name="old"), manage("rename", root / "link", new_name="sub"),
        second(manage, root / "sub"))

    assert first["status"] == link["status"] == "success", (first, link)
    assert result["status"] == "error" and result["error_type"] == "SecurityError", result
    assert tree(outside) == ["a.txt", "box"] and (outside / "a.txt").read_text() == "text outside"
    assert not (root / "taken.txt").exists() and (root / "mine.txt").exists()


async def test_nor_a_listing(manage, root, tmp_path, monkeypatch):
    """Which waits for nobody: the folder is swapped while it is read."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "private.txt").write_text("x")
    (root / "sub").mkdir()
    real = textsearch.list_directory

    def swapped(folder, **options):
        (root / "sub").rmdir()
        _link_to_folder(root / "sub", outside)
        return real(folder, **options)

    monkeypatch.setattr(textsearch, "list_directory", swapped)
    result = await manage.server.call_with_status("fs_list_directory", {"dir_path": str(root / "sub")})

    assert result["error_type"] == "SecurityError" and "private.txt" not in str(result), result


async def test_a_call_is_not_led_to_another_folder_inside_either(manage, root, unhurried):
    for name in ("sub", "other"):
        (root / name).mkdir()
        (root / name / "a.txt").write_text("text")
    _link_to_folder(root / "link", root / "other")

    *_, edited = await asyncio.gather(
        manage("rename", root / "sub", new_name="old"), manage("rename", root / "link", new_name="sub"),
        manage.edit(root / "sub" / "a.txt", "text", "mine"))

    assert edited["error_type"] == "SecurityError" and "another call" in edited["error"], edited
    assert (root / "other" / "a.txt").read_text() == "text"


@pytest.mark.parametrize("last", ["created", "renamed", "moved"])
async def test_a_git_repository_is_not_put_together_side_by_side(manage, root, unhurried, last):
    """Each part is judged by the others that are there: together none was."""
    repo = root / "repo"
    (repo / "parts").mkdir(parents=True)
    results = await asyncio.gather(
        manage("create", repo / "HEAD", content="ref: refs/heads/main\n"),
        manage("create", repo / "objects" / "x", content="x"),
        manage("create", repo / "refs" / "x", content="x") if last == "created" else
        manage("rename", repo / "parts", new_name="refs") if last == "renamed" else
        manage("move", repo / "parts", destination=str(repo / "refs")))

    assert [result["status"] for result in results] == ["success", "success", "error"], results
    assert results[-1]["error_type"] == "SecurityError" and not (repo / "refs").exists()


async def test_a_read_waits_for_the_write_before_it(manage, root, unhurried):
    """Windows refuses to open a file that is just being replaced."""
    file = root / "a.txt"
    file.write_text("old")

    edited, read = await asyncio.gather(manage.edit(file, "old", "new"), manage.read(file))

    assert edited["status"] == "success" and read["content"] == "new", (edited, read)


@pytest.fixture
def looking(manage, monkeypatch):
    """A write looks at its file before it changes it, in a thread: what is called after it goes on meanwhile."""
    async def look(params, path):
        await asyncio.sleep(0.1)

    monkeypatch.setattr(manage.server, "_before_own_write", look)


async def test_the_calls_of_a_step_act_on_a_file_in_their_order(manage, root, looking):
    file = root / "a.txt"

    results = await asyncio.gather(
        manage("create", file, content="one"), manage.read(file), manage.edit(file, "one", "two"), manage.read(file),
        manage("rename", file, new_name="b.txt"), manage.read(root / "b.txt"), manage("delete", root / "b.txt"),
        manage.read(root / "b.txt"), manage("create", root / "b.txt", content="three"))

    assert [r.get("content", r["status"]) for r in results] == [
        "success", "one", "success", "two", "success", "two", "success", "error", "success"], results
    assert (root / "b.txt").read_text() == "three" and not safe_write._CLAIMS


@pytest.mark.parametrize("tool, arguments", [
    ("grep_search", {"query": "fresh"}), ("search_files", {"pattern": "new.txt"}), ("list_directory", {"dir_path": "."}),
    ("semantic_search", {"query": "fresh"}),
])
async def test_a_search_sees_what_the_calls_before_it_changed(manage, root, looking, monkeypatch, tool, arguments):
    async def nearest(**_asked):
        return {"status": "success", "results": os.listdir(root)}

    monkeypatch.setattr(manage.server.search_engine, "semantic_search", nearest)
    if tool == "list_directory":
        arguments = {"dir_path": str(root)}

    _, found = await asyncio.gather(manage("create", root / "new.txt", content="fresh"),
                                    manage.server.call_with_status(f"fs_{tool}", arguments))

    assert found["status"] == "success" and "new.txt" in str(found), found


async def test_a_call_behind_the_rename_of_a_link_does_not_go_through_it(manage, root, unhurried):
    (root / "other").mkdir()
    (root / "other" / "a.txt").write_text("other")
    _link_to_folder(root / "link", root / "other")

    renamed, created, read = await asyncio.gather(
        manage("rename", root / "link", new_name="gone"), manage("create", root / "link" / "a.txt", content="mine", overwrite=True),
        manage.read(root / "link" / "a.txt"))

    assert renamed["status"] == created["status"] == "success" and read["content"] == "mine", (created, read)
    assert (root / "other" / "a.txt").read_text() == "other" and tree(root / "link") == ["a.txt"]


@pytest.mark.parametrize("change", [
    lambda manage, sub: manage("create", sub / "a.txt", content="mine", overwrite=True),
    lambda manage, sub: manage.edit(sub / "a.txt", "text", "mine"),
    lambda manage, sub: manage("move", sub / "a.txt", destination=str(sub.parent / "taken.txt")),
    lambda manage, sub: manage("rename", sub / "a.txt", new_name="b.txt"),
], ids=["overwrite", "edit", "move", "rename"])
async def test_a_link_another_program_puts_there_meanwhile_lets_no_call_out(manage, root, tmp_path, monkeypatch, change):
    """A shell on the same folder waits for no call: the path is checked once more right before the change."""
    outside = tmp_path / "outside"
    for folder in (outside, root / "sub"):
        folder.mkdir()
        (folder / "a.txt").write_text("text")

    async def swapped(params, path):
        os.rename(root / "sub", root / "old")
        _link_to_folder(root / "sub", outside)

    monkeypatch.setattr(manage.server, "_before_own_write", swapped)
    result = await change(manage, root / "sub")

    assert result["status"] == "error" and result["error_type"] == "SecurityError", result
    assert tree(outside) == ["a.txt"] and (outside / "a.txt").read_text() == "text"
    assert tree(root) == ["old", "old/a.txt", "sub"] or tree(root) == ["old", "old/a.txt", "sub", "sub/a.txt"]


async def test_a_search_holds_no_write_up_and_waits_for_no_other_session(manage, root, monkeypatch):
    (root / "a.txt").write_text("text")
    real, go_on = os.replace, threading.Event()
    monkeypatch.setattr(os, "replace", lambda *args: (go_on.wait(10), real(*args)))

    def grep(session):
        return manage.server.call_with_status("fs_grep_search", {"query": "text", "_session_id": session})

    write = asyncio.create_task(manage("create", root / "b.txt", content="x", _session_id="mine"))
    await asyncio.sleep(0.05)
    waiting = asyncio.create_task(grep("mine"))
    try:
        assert (await asyncio.wait_for(grep("other"), 8))["status"] == "success"
        assert not waiting.done()
        behind = manage("delete", root / "a.txt", _session_id="mine")
        assert (await asyncio.wait_for(behind, 8))["status"] == "success" and not waiting.done()
    finally:
        go_on.set()
    assert (await write)["status"] == (await waiting)["status"] == "success"


async def test_a_call_cancelled_while_it_waits_leaves_its_place(manage, root, monkeypatch):
    real, go_on = os.replace, threading.Event()
    monkeypatch.setattr(os, "replace", lambda *args: (go_on.wait(10), real(*args)))
    write = asyncio.create_task(manage("create", root / "a.txt", content="x"))
    await asyncio.sleep(0.05)
    waiting, last = asyncio.create_task(manage.read(root / "a.txt")), asyncio.create_task(manage.read(root / "a.txt"))
    await asyncio.sleep(0.05)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    go_on.set()

    assert (await write)["status"] == "success" and (await last)["content"] == "x"
    assert not safe_write._CLAIMS


async def test_reads_do_not_wait_for_each_other(manage, root, monkeypatch):
    (root / "a.txt").write_text("text")
    both, real = threading.Barrier(2, timeout=10), operations.FileOperations._read_file

    def meeting(self, *args):
        both.wait()
        return real(self, *args)

    monkeypatch.setattr(operations.FileOperations, "_read_file", meeting)
    results = await asyncio.gather(manage.read(root / "a.txt"), manage.read(root / "a.txt"))

    assert [result["status"] for result in results] == ["success", "success"], results


async def test_folders_whose_names_only_begin_alike_do_not_wait_for_each_other(manage, root, monkeypatch):
    (root / "box").mkdir()
    (root / "box2").mkdir()
    real, go_on = os.replace, threading.Event()

    def held(source, target):
        go_on.wait(10)
        real(source, target)

    monkeypatch.setattr(os, "replace", held)
    write = asyncio.create_task(manage("create", root / "box2" / "a.txt", content="x"))
    await asyncio.sleep(0.1)
    try:
        renamed = await asyncio.wait_for(manage("rename", root / "box", new_name="crate"), 5)
        assert renamed["status"] == "success" and not write.done()
    finally:
        go_on.set()
    assert (await write)["status"] == "success"


async def test_moves_that_cross_each_other_all_come_to_an_end(manage, root):
    for name in "abc":
        (root / name).mkdir()
        (root / name / f"{name}.txt").write_text(name)

    await asyncio.wait_for(asyncio.gather(
        manage("move", root / "a" / "a.txt", destination=str(root / "b" / "a.txt")),
        manage("move", root / "b", destination=str(root / "c" / "b")),
        manage("move", root / "c", destination=str(root / "a" / "c")),
        manage("move", root / "b" / "b.txt", destination=str(root / "a" / "b.txt")),
        manage("delete", root / "a", recursive=True)), 20)

    assert not safe_write._CLAIMS, "a call left its claim behind"
