"""Paths a model should not be able to use against the machine.

Three holes, each measured before it was closed:

* A UNC path (``\\\\host\\share\\x``) was resolved before containment refused
  it, and resolving opens it: on Windows that connects to the host and signs
  in with the user's NTLM credentials. Four file system calls reached the host
  per refused path. The refusal must now come before any.
* An allowed directory could be deleted, moved or renamed itself --
  ``delete . recursive`` removed the whole folder the instance was given.
* A link stood for its target: deleting ``link.txt`` deleted the file it
  points to, a recursive delete of a directory link emptied that directory.
"""
from __future__ import annotations

import errno
import gc
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest

from agent_system.config import AgentSystemConfig, ToolServerConfig
from agent_system.utils.path_sandbox import is_link
from plugins.file_ops.server import FileOpsServer


@pytest.fixture
async def root(tmp_path):
    folder = tmp_path / "root"
    folder.mkdir()
    (folder / "real.txt").write_text("real")
    return folder


@pytest.fixture
async def server(root):
    config = ToolServerConfig(type="file_ops", enabled=True)
    config.allowed_directories = [str(root)]
    config.search = {"enable_indexing": False, "enable_semantic_search": False}
    server = FileOpsServer("file_ops", Mock(spec=AgentSystemConfig), config)
    yield server
    await server.search_engine.stop()
    gc.collect()


EVIL = [r"\\evil.example\share\x.txt", "//evil.example/share/x.txt",
        r"\\?\UNC\evil.example\share\x.txt", "/\\evil.example\\share\\x.txt",
        r"\??\UNC\evil.example\share\x.txt", "/??/UNC/evil.example/share/x.txt"]


@pytest.fixture
def touched(monkeypatch):
    """Every Path call on a path naming evil.example. The spy raises too;
    code that swallows the raise still leaves the call recorded."""
    calls = []
    for name in ("exists", "is_file", "is_dir", "is_symlink", "resolve", "stat",
                 "open", "mkdir", "unlink", "rename", "replace", "read_text", "write_text"):
        original = getattr(Path, name)

        def spy(self, *args, _original=original, _name=name, **kwargs):
            if "evil.example" in str(self):
                calls.append((_name, str(self)))
                raise AssertionError(f"{_name} on {self}")
            return _original(self, *args, **kwargs)
        monkeypatch.setattr(Path, name, spy)
    real_lstat = os.lstat

    def lstat_spy(path, *args, **kwargs):   # what is_link asks
        if "evil.example" in str(path):
            calls.append(("lstat", str(path)))
            raise AssertionError(f"lstat on {path}")
        return real_lstat(path, *args, **kwargs)
    monkeypatch.setattr(os, "lstat", lstat_spy)
    return calls


WINDOWS_ONLY = pytest.mark.skipif(
    sys.platform != "win32", reason="UNC paths exist on Windows only; on POSIX they are file names")


@WINDOWS_ONLY
@pytest.mark.parametrize("evil", EVIL)
async def test_a_unc_path_is_refused_before_the_file_system_is_asked(server, root, touched, evil):
    real = str(root / "real.txt")
    calls = [
        (server.read_file, {"filePath": evil}),
        (server.replace_string_in_file, {"filePath": evil, "oldString": "a", "newString": "b"}),
        (server.list_directory, {"dir_path": evil}),
        (server.manage, {"operation": "create", "path": evil, "content": "x"}),
        (server.manage, {"operation": "delete", "path": evil}),
        (server.manage, {"operation": "move", "path": evil, "destination": str(root / "y.txt")}),
        (server.manage, {"operation": "move", "path": real, "destination": evil}),
        (server.manage, {"operation": "rename", "path": real, "new_name": evil}),
    ]
    for tool, params in calls:
        result = await tool(params)
        expected = "ValidationError" if "new_name" in params else "SecurityError"
        assert result["status"] == "error" and result["error_type"] == expected, (params, result)
    assert touched == []
    assert (root / "real.txt").read_text() == "real"


@pytest.mark.parametrize("params", [
    {"operation": "delete", "recursive": True},
    {"operation": "move", "destination": "elsewhere"},
    {"operation": "rename", "new_name": "elsewhere"},
])
async def test_an_allowed_directory_itself_is_not_deleted_moved_or_renamed(server, root, params):
    if params.get("destination"):
        params = {**params, "destination": str(root / "inner" / "elsewhere")}
    result = await server.manage({**params, "path": str(root)})
    assert result["status"] == "error" and "allowed directories itself" in result["error"], result
    assert (root / "real.txt").read_text() == "real"


def _link(link: Path, target: Path, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError:
        pytest.skip("symlinks not permitted here -- this test measures nothing")


async def test_deleting_a_file_link_leaves_its_target(server, root):
    _link(root / "link.txt", root / "real.txt")
    result = await server.manage({"operation": "delete", "path": str(root / "link.txt")})
    assert result["status"] == "success" and result["type"] == "link", result
    assert not (root / "link.txt").is_symlink()
    assert (root / "real.txt").read_text() == "real"


async def test_a_recursive_delete_of_a_directory_link_leaves_the_directory(server, root):
    (root / "lib").mkdir()
    (root / "lib" / "keep.txt").write_text("keep")
    _link(root / "dlink", root / "lib", directory=True)
    result = await server.manage({"operation": "delete", "path": str(root / "dlink"), "recursive": True})
    assert result["status"] == "success" and result["type"] == "link", result
    assert (root / "lib" / "keep.txt").read_text() == "keep"


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are Windows-only")
async def test_a_recursive_delete_of_a_junction_leaves_the_directory(server, root):
    (root / "lib").mkdir()
    (root / "lib" / "keep.txt").write_text("keep")
    subprocess.run(["cmd", "/c", "mklink", "/J", str(root / "jn"), str(root / "lib")],
                   capture_output=True, check=False)
    if not is_link(root / "jn"):
        pytest.skip("could not create a junction -- this test measures nothing")
    result = await server.manage({"operation": "delete", "path": str(root / "jn"), "recursive": True})
    assert result["status"] == "success", result
    assert (root / "lib" / "keep.txt").read_text() == "keep"


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are Windows-only")
async def test_a_recursive_delete_of_a_folder_leaves_what_a_junction_in_it_leads_to(server, root, outside):
    (root / "box" / "deep").mkdir(parents=True)
    _junction(root / "box" / "deep" / "jn", outside)
    result = await server.manage({"operation": "delete", "path": str(root / "box"), "recursive": True})
    assert result["status"] == "success" and not (root / "box").exists(), result
    assert (outside / "secret.txt").read_text() == "SECRET"


async def test_a_dangling_link_can_be_deleted(server, root):
    _link(root / "dangling.txt", root / "gone.txt")
    result = await server.manage({"operation": "delete", "path": str(root / "dangling.txt")})
    assert result["status"] == "success", result
    assert not (root / "dangling.txt").is_symlink()


async def test_renaming_or_moving_a_link_moves_the_link(server, root):
    _link(root / "link.txt", root / "real.txt")
    result = await server.manage({"operation": "rename", "path": str(root / "link.txt"), "new_name": "l2.txt"})
    assert result["status"] == "success", result
    assert (root / "l2.txt").is_symlink() and (root / "real.txt").read_text() == "real"
    (root / "sub").mkdir()
    result = await server.manage({"operation": "move", "path": str(root / "l2.txt"),
                                  "destination": str(root / "sub" / "l3.txt")})
    assert result["status"] == "success", result
    assert (root / "sub" / "l3.txt").is_symlink() and (root / "real.txt").read_text() == "real"


async def test_a_dangling_link_can_be_renamed_and_moved(server, root):
    _link(root / "dangling.txt", root / "gone.txt")
    result = await server.manage({"operation": "rename", "path": str(root / "dangling.txt"), "new_name": "d2.txt"})
    assert result["status"] == "success", result
    result = await server.manage({"operation": "move", "path": str(root / "d2.txt"),
                                  "destination": str(root / "d3.txt")})
    assert result["status"] == "success", result
    assert (root / "d3.txt").is_symlink()


async def test_a_missing_path_is_not_reported_as_an_unexpected_error(server, root):
    status = MagicMock(progress=AsyncMock(), end=AsyncMock(), error=AsyncMock())
    result = await server.manage({"operation": "delete", "path": str(root / "nope.txt"), "_status": status})
    assert result["error_type"] == "FileNotFoundError", result
    message = status.error.call_args.args[0]
    assert not message.startswith("Unexpected"), message


def _junction(link: Path, target: Path) -> None:
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                   capture_output=True, check=False)
    if not is_link(link):
        pytest.skip("could not create a junction -- this test measures nothing")


@pytest.fixture
def outside(tmp_path):
    folder = tmp_path / "outside"
    folder.mkdir()
    (folder / "secret.txt").write_text("SECRET")
    return folder


@pytest.fixture
def across_drives(monkeypatch):
    """os.rename fails as it does between two drives; shutil.move then copies."""
    def rename(src, dst, *args, **kwargs):
        raise OSError(errno.EXDEV, "Invalid cross-device link", str(src))
    monkeypatch.setattr(os, "rename", rename)


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are Windows-only")
@pytest.mark.parametrize("inside_a_folder", [False, True])
async def test_a_junction_moved_across_drives_copies_nothing_in(
        server, root, outside, across_drives, inside_a_folder):
    source = root / "box" if inside_a_folder else root / "jn"
    if inside_a_folder:
        source.mkdir()
        _junction(source / "jn", outside)
    else:
        _junction(source, outside)
    result = await server.manage({"operation": "move", "path": str(source),
                                  "destination": str(root / "copied")})
    assert result["status"] == "error", result
    assert not (root / "copied").exists()


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are Windows-only")
async def test_a_junction_moves_and_renames_as_a_link(server, root, outside):
    _junction(root / "jn", outside)
    result = await server.manage({"operation": "move", "path": str(root / "jn"),
                                  "destination": str(root / "jn2")})
    assert result["status"] == "success" and result["type"] == "link", result
    result = await server.manage({"operation": "rename", "path": str(root / "jn2"), "new_name": "jn3"})
    assert result["status"] == "success" and result["type"] == "link", result
    assert is_link(root / "jn3") and (outside / "secret.txt").read_text() == "SECRET"


async def test_a_file_still_moves_across_drives(server, root, across_drives):
    result = await server.manage({"operation": "move", "path": str(root / "real.txt"),
                                  "destination": str(root / "sub" / "real.txt")})
    assert result["status"] == "success" and result["type"] == "file", result
    assert (root / "sub" / "real.txt").read_text() == "real"


# --- git's own data ------------------------------------------------------------------------------------------------
# Hooks, config and info/attributes in .git name commands git runs: a hook the agent wrote ran on the next commit of
# whoever commits there. An instance writes there only when its config lets it (git_writable).

@pytest.fixture
def repo(root):
    (root / ".git" / "hooks").mkdir(parents=True)
    (root / ".git" / "config").write_text("[core]\n")
    return root


@pytest.mark.parametrize("call", [
    lambda s, r: s.manage({"operation": "create", "path": str(r / ".git" / "hooks" / "pre-commit"), "content": "x"}),
    lambda s, r: s.manage({"operation": "create", "path": str(r / "nested" / ".GIT" / "config"), "content": "x"}),
    lambda s, r: s.replace_string_in_file({"filePath": str(r / ".git" / "config"), "oldString": "[core]",
                                           "newString": "[core]\n\tfsmonitor = x"}),
    lambda s, r: s.manage({"operation": "move", "path": str(r / "real.txt"),
                           "destination": str(r / ".git" / "hooks" / "post-checkout")}),
    lambda s, r: s.manage({"operation": "rename", "path": str(r / ".git"), "new_name": "old"}),
    lambda s, r: s.manage({"operation": "delete", "path": str(r / ".git"), "recursive": True}),
], ids=["hook", "any-case", "config", "move-in", "rename-the-folder", "delete-the-folder"])
async def test_nothing_is_written_into_git_s_own_data(server, repo, call):
    before = sorted((p.relative_to(repo).as_posix(), p.read_bytes() if p.is_file() else b"") for p in repo.rglob("*"))
    result = await call(server, repo)
    assert result["status"] == "error" and ".git" in result["error"], result
    assert sorted((p.relative_to(repo).as_posix(), p.read_bytes() if p.is_file() else b"")
                  for p in repo.rglob("*")) == before


@pytest.mark.parametrize("spelt", [".git.", ".git ", ".git::$INDEX_ALLOCATION"],
                         ids=["trailing_dot", "trailing_space", "stream"])
@pytest.mark.parametrize("how", ["create", "move", "rename"])
async def test_nor_into_a_new_git_spelt_as_windows_stores_it(server, root, spelt, how):
    """Windows drops trailing dots and spaces and reads ``::$INDEX_ALLOCATION`` as the folder: each of these
    names became a working .git where none was (measured: its config's fsmonitor ran on git status)."""
    (root / "sub").mkdir()
    (root / "staging").mkdir()
    (root / "staging" / "config").write_text("[core]\n")
    target = root / "sub" / spelt
    call = {"create": {"operation": "create", "path": str(target / "config"), "content": "x"},
            "move": {"operation": "move", "path": str(root / "staging"), "destination": str(target)},
            "rename": {"operation": "rename", "path": str(root / "staging"), "new_name": spelt}}[how]
    result = await server.manage(call)
    assert result["status"] == "error" and ".git" in result["error"], result
    assert not any(entry.name.startswith(".git") for folder in (root, root / "sub") for entry in folder.iterdir())


async def test_nor_a_repository_without_the_name(server, root):
    """git takes a folder holding HEAD, objects and refs for a bare repository and runs its config."""
    planted = root / "planted"
    for path in ("HEAD", "objects/info/x", "config"):
        result = await server.manage({"operation": "create", "path": str(planted / path), "content": "x"})
        assert result["status"] == "success", (path, result)
    result = await server.manage({"operation": "create", "path": str(planted / "refs" / "heads" / "main"),
                                  "content": "x"})
    assert result["status"] == "error" and "which git takes for a repository" in result["error"], result
    (root / "elsewhere" / "refs").mkdir(parents=True)
    result = await server.manage({"operation": "move", "path": str(root / "elsewhere" / "refs"),
                                  "destination": str(planted / "refs")})
    assert result["status"] == "error" and "which git takes for a repository" in result["error"], result
    assert not (planted / "refs").exists()


async def test_nor_the_head_that_completes_one(server, root):
    for path in ("objects/x", "refs/y"):
        result = await server.manage({"operation": "create", "path": str(root / "p" / path), "content": "x"})
        assert result["status"] == "success", (path, result)
    result = await server.manage({"operation": "create", "path": str(root / "p" / "HEAD"), "content": "ref: x\n"})
    assert result["status"] == "error" and "which git takes for a repository" in result["error"], result


async def test_nor_one_completed_in_another_case(server, root):
    """A case-insensitive disk (macOS, WSL's /mnt) stores REFS as refs; measured there: git took the folder."""
    for path in ("HEAD", "objects/x"):
        result = await server.manage({"operation": "create", "path": str(root / "c" / path), "content": "x"})
        assert result["status"] == "success", (path, result)
    result = await server.manage({"operation": "create", "path": str(root / "c" / "REFS" / "x"), "content": "x"})
    assert result["status"] == "error" and "which git takes for a repository" in result["error"], result


async def test_a_head_link_counts_as_git_reads_it(server, root):
    """git reads a HEAD link's text, not its target: one naming refs/... is HEAD even when it points nowhere, one
    pointing at a folder is not (measured with git: "not a git repository")."""
    for name, target in (("h", Path("refs/heads/main")), ("g", root / "g" / "target")):
        (root / name / "objects").mkdir(parents=True)
        (root / name / "target").mkdir()
        _link(root / name / "HEAD", target, directory=True)
    result = await server.manage({"operation": "create", "path": str(root / "h" / "refs" / "x"), "content": "x"})
    assert result["status"] == "error" and "which git takes for a repository" in result["error"], result
    result = await server.manage({"operation": "create", "path": str(root / "g" / "refs" / "x"), "content": "x"})
    assert result["status"] == "success", result


async def test_a_repository_without_the_name_is_not_removed_moved_or_renamed(server, root):
    """As a .git: the folder itself, not only what lies in it."""
    bare = root / "one.git"
    for name in ("objects", "refs", "hooks"):
        (bare / name).mkdir(parents=True)
    (bare / "HEAD").write_text("ref: refs/heads/main\n")
    for call in ({"operation": "delete", "path": str(bare), "recursive": True},
                 {"operation": "rename", "path": str(bare), "new_name": "two.git"},
                 {"operation": "move", "path": str(bare), "destination": str(root / "sub" / "three")}):
        result = await server.manage(call)
        assert result["status"] == "error" and "which git takes for a repository" in result["error"], (call, result)
    assert (bare / "hooks").is_dir()


async def test_nor_a_repository_whose_objects_lie_elsewhere(server, root):
    """HEAD and a commondir naming another folder are a repository too: git reads objects, refs and config there
    (measured: the planted fsmonitor of the other folder was taken)."""
    result = await server.manage({"operation": "create", "path": str(root / "a" / "HEAD"), "content": "ref: x\n"})
    assert result["status"] == "success", result
    result = await server.manage({"operation": "create", "path": str(root / "a" / "commondir"), "content": "../b\n"})
    assert result["status"] == "error" and "which git takes for a repository" in result["error"], result


async def test_folders_that_merely_look_alike_stay_writable(server, root):
    """git takes no folder whose HEAD is a folder: art/Head, art/Objects, art/Refs are a project's own."""
    for name in ("Head", "Objects", "Refs", "HEAD2"):
        (root / "art" / name).mkdir(parents=True, exist_ok=True)
    result = await server.manage({"operation": "create", "path": str(root / "art" / "notes.txt"), "content": "x"})
    assert result["status"] == "success", result


async def test_a_run_held_inside_a_bare_repository_does_not_write_its_hooks(server, root):
    """The folder a run is held to may lie in a repository: the walk does not end at that folder."""
    bare = root / "remote.git"
    for folder in ("objects", "refs", "hooks"):
        (bare / folder).mkdir(parents=True)
    (bare / "HEAD").write_text("ref: refs/heads/main\n")
    result = await server.call("manage", {"operation": "create", "path": str(bare / "hooks" / "post-update"),
                                          "content": "x", "_bound": {"root": str(bare / "hooks")}})
    assert result["status"] == "error" and "which git takes for a repository" in result["error"], result
    assert not (bare / "hooks" / "post-update").exists()


async def test_nor_into_git_through_a_link(server, repo):
    _link(repo / "hooks", repo / ".git" / "hooks", directory=True)
    result = await server.manage({"operation": "create", "path": str(repo / "hooks" / "pre-commit"), "content": "x"})
    assert result["status"] == "error" and ".git" in result["error"], result
    assert not (repo / ".git" / "hooks" / "pre-commit").exists()


async def test_nor_a_link_standing_in_for_git_removed_or_written_through(server, repo):
    """A worktree's .git may be a link to the repository: it stays, as the folder does."""
    elsewhere = repo / "gitdir"   # inside: only the name .git can refuse the write
    elsewhere.mkdir()
    (repo / ".git" / "config").unlink()
    for entry in sorted((repo / ".git").rglob("*"), reverse=True):
        entry.rmdir()
    (repo / ".git").rmdir()
    _link(repo / ".git", elsewhere, directory=True)
    result = await server.manage({"operation": "delete", "path": str(repo / ".git")})
    assert result["status"] == "error" and ".git" in result["error"], result
    assert (repo / ".git").is_symlink()
    result = await server.manage({"operation": "create", "path": str(repo / ".git" / "hooks" / "pre-commit"),
                                  "content": "x"})
    assert result["status"] == "error" and ".git" in result["error"], result
    assert not (elsewhere / "hooks").exists(), "written through the link into the repository it stands for"


async def test_a_run_held_to_a_folder_does_not_write_into_git_either(server, repo):
    result = await server.call("manage", {"operation": "create", "path": str(repo / ".git" / "hooks" / "pre-commit"),
                                          "content": "x", "_bound": {"root": str(repo)}})
    assert result["status"] == "error" and ".git" in result["error"], result
    assert not (repo / ".git" / "hooks" / "pre-commit").exists()


async def test_git_s_data_stays_readable_and_its_neighbours_writable(server, repo):
    assert (await server.read_file({"filePath": str(repo / ".git" / "config")}))["status"] == "success"
    result = await server.manage({"operation": "create", "path": str(repo / ".gitignore"), "content": "*.pyc\n"})
    assert result["status"] == "success", result


@pytest.mark.parametrize("said", ["false", "no", "off"])
async def test_a_quoted_false_keeps_git_closed(repo, said):
    """As a text, or from a ${VARIABLE}: every text counts as true in Python."""
    config = ToolServerConfig(type="file_ops", enabled=True)
    config.allowed_directories = [str(repo)]
    config.git_writable = said
    config.search = {"enable_indexing": False, "enable_semantic_search": False}
    server = FileOpsServer("file_ops", Mock(spec=AgentSystemConfig), config)
    try:
        result = await server.manage({"operation": "create", "path": str(repo / ".git" / "hooks" / "x"), "content": "x"})
        assert result["status"] == "error" and not (repo / ".git" / "hooks" / "x").exists()
        config.git_writable = "sometimes"
        with pytest.raises(ValueError, match="git_writable: true or false"):
            FileOpsServer("file_ops", Mock(spec=AgentSystemConfig), config)
    finally:
        await server.search_engine.stop()
        gc.collect()


async def test_an_instance_let_into_git_writes_there(repo):
    config = ToolServerConfig(type="file_ops", enabled=True)
    config.allowed_directories = [str(repo)]
    config.git_writable = True
    config.search = {"enable_indexing": False, "enable_semantic_search": False}
    server = FileOpsServer("file_ops", Mock(spec=AgentSystemConfig), config)
    try:
        result = await server.manage({"operation": "create", "path": str(repo / ".git" / "hooks" / "pre-commit"),
                                      "content": "x"})
        assert result["status"] == "success", result
        result = await server.call("manage", {"operation": "create", "path": str(repo / ".git" / "hooks" / "post"),
                                              "content": "x", "_bound": {"root": str(repo)}})
        assert result["status"] == "success", result
    finally:
        await server.search_engine.stop()
        gc.collect()


# --- one allowed folder in another -------------------------------------------------------------------------------------

@pytest.mark.parametrize("params", [
    {"operation": "delete", "recursive": True},
    {"operation": "move", "destination": "elsewhere"},
    {"operation": "rename", "new_name": "elsewhere"},
])
async def test_a_folder_that_holds_another_allowed_one_stays(root, params):
    inner = root / "projects" / "one"
    inner.mkdir(parents=True)
    (inner / "a.txt").write_text("x")
    config = ToolServerConfig(type="file_ops", enabled=True)
    config.allowed_directories = [str(root), str(inner)]
    config.search = {"enable_indexing": False, "enable_semantic_search": False}
    server = FileOpsServer("file_ops", Mock(spec=AgentSystemConfig), config)
    if params.get("destination"):
        params = {**params, "destination": str(root / "elsewhere")}
    try:
        result = await server.manage({**params, "path": str(root / "projects")})
        assert result["status"] == "error" and str(inner) in result["error"], result
        assert (inner / "a.txt").read_text() == "x"
        (root / "projects" / "two").mkdir()   # beside it, everything goes as before
        beside = await server.manage({**params, "path": str(root / "projects" / "two")})
        assert beside["status"] == "success", beside
    finally:
        await server.search_engine.stop()
        gc.collect()


# --- a data folder that is a link --------------------------------------------------------------------------------------

@pytest.fixture
async def installation(tmp_path, monkeypatch):
    """A made-up installation whose data/ leads to another disk, and a server that may use all of it."""
    from agent_system.utils import path_sandbox

    place = tmp_path / "installation"
    (place / "config").mkdir(parents=True)
    disk = tmp_path / "disk"
    (disk / "sessions" / "someone").mkdir(parents=True)
    (disk / "sessions" / "someone" / "s1.json").write_text("a conversation")
    (disk / "users.db").write_text("hashes")
    if sys.platform == "win32":
        _junction(place / "data", disk)
        _junction(place / "shortcut", disk)
    else:
        _link(place / "data", disk, directory=True)
        _link(place / "shortcut", disk, directory=True)
    monkeypatch.setattr(path_sandbox, "PROJECT_ROOT", place)
    monkeypatch.setattr(path_sandbox, "SECRETS_DIR", place / "config")
    monkeypatch.setenv("AGENT_DATA_DIR", str(place / "data"))
    config = ToolServerConfig(type="file_ops", enabled=True)
    config.allowed_directories = [str(place)]
    config.search = {"enable_indexing": False, "enable_semantic_search": False}
    server = FileOpsServer("file_ops", Mock(spec=AgentSystemConfig), config)
    yield server, place, disk
    await server.search_engine.stop()
    gc.collect()


@pytest.mark.parametrize("params", [
    {"operation": "rename", "new_name": "data_old"},
    {"operation": "move", "destination": "data_old"},
    {"operation": "delete"},
])
async def test_the_link_the_private_files_are_reached_over_stays(installation, params):
    """Under a new name the user store and the sessions would be ordinary files, open to be read and written."""
    server, place, disk = installation
    before = await server.read_file({"filePath": str(place / "data" / "users.db")})
    assert "private files" in before["error"], before
    if params.get("destination"):
        params = {**params, "destination": str(place / params["destination"])}

    result = await server.manage({**params, "path": str(place / "data")})

    assert result["status"] == "error" and "private files" in result["error"], result
    assert is_link(place / "data") and not (place / "data_old").exists()


async def test_another_link_to_the_same_folder_may_go(installation):
    """Nothing is looked for over it, and what it leads to stays."""
    server, place, disk = installation
    result = await server.manage({"operation": "delete", "path": str(place / "shortcut")})
    assert result["status"] == "success" and (disk / "users.db").read_text() == "hashes", result
