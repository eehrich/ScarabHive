"""What a look at a repository an agent may have written starts, and what it takes for the state before a call.

The look runs unconfined, and a confined command may write a repository's config: that of one in a folder below, or
the workspace's own behind .git/commondir. Every program named there would run as the server's user.

What git calls unchanged lies in the work tree as some settings once wrote it. A rewind writes bytes back, so what is
pinned here is the file's bytes, not that git finds them the same: where they cannot be told, the file is left alone.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import os
import shutil
import subprocess
import sys
import tracemalloc
from pathlib import Path

import pytest

from agent_system.utils.safe_git import GitRefused
from file_checkpoints_shell import (
    changed,
    committed,
    copies,
    counted,
    folder_link,
    git,
    listing,
    repository,
    rewind,
    run,
)
from file_rewind_rig import Rig

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
needs_lfs = pytest.mark.skipif(shutil.which("git") is None or subprocess.run(
    ["git", "lfs", "version"], capture_output=True).returncode != 0, reason="needs git-lfs")

PYTHON = f'"{Path(sys.executable).as_posix()}"'
#: A filter under which git holds another text of the same length.
UPPER = f'{PYTHON} -c "import sys; sys.stdout.buffer.write(sys.stdin.buffer.read().upper())"'


@pytest.fixture
async def rig(tmp_path):
    rig = await Rig(tmp_path).start()
    yield rig
    await rig.close()


@pytest.fixture
def home(tmp_path, monkeypatch) -> Path:
    """The user's own git config lies here."""
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "home" / ".gitconfig"))
    return tmp_path / "home"


def touched(path: Path, text: str) -> None:
    """Written with a later time: git has to read the file, through its filter, to tell whether it changed."""
    path.write_text(text, encoding="utf-8", newline="\n")
    later = path.stat().st_mtime + 10
    os.utime(path, (later, later))


def long_ago(path: Path) -> None:
    """Git reads a file as old as its index again, and might find a difference by that."""
    os.utime(path, (1_600_000_000, 1_600_000_000))


def settle(work: Path) -> None:
    """An index newer than the files: git reads one as old as its index again."""
    later = max(path.stat().st_mtime for path in work.iterdir()) + 10
    os.utime(work / ".git" / "index", (later, later))


async def comes_back(rig: Rig, name: str = "a.txt", command=None) -> bytes:
    """What a rewind makes of the file, changed by a command."""
    assert not git(rig.work, "status", "--porcelain"), "the file is not unchanged to git"

    def change():
        if command is not None:
            command()
        (rig.work / name).write_bytes(b"changed by the command\n")

    await run(rig, change)
    assert changed(await listing(rig))[name] == "modified"
    await rewind(rig)
    return (rig.work / name).read_bytes()


class TestWhatTheRepositoryNamesNeverRuns:

    @pytest.fixture
    def bait(self, tmp_path):
        """(the command to name, what it leaves when it ran)."""
        ran, script = tmp_path / "ran.txt", tmp_path / "bait.py"
        script.write_text(f"import sys\nopen({str(ran)!r}, 'a').write('ran\\n')\n"
                          "if len(sys.argv) == 1: sys.stdout.buffer.write(sys.stdin.buffer.read())\n", encoding="utf-8")
        return f'{PYTHON} "{script.as_posix()}"', ran

    @staticmethod
    def _repo(repo: Path) -> None:
        repo.mkdir(exist_ok=True)
        repository(repo)
        (repo / "a.txt").write_bytes(b"one\n")  # as long as "two": git reads the file only then
        committed(repo)
        (repo / ".git" / "info" / "attributes").write_text("*.txt filter=evil\n", encoding="utf-8")

    @pytest.mark.parametrize("route", ["filter", "included", "commondir", "nested", "submodule", "fsmonitor"])
    async def test_a_call_is_recorded_and_nothing_ran(self, rig, bait, tmp_path, route):
        command, ran = bait
        repo = rig.work / "sub" if route in ("nested", "submodule") else rig.work
        if route == "submodule":
            self._repo(rig.work)
        self._repo(repo)
        if route == "submodule":
            git(rig.work, "-c", "advice.addEmbeddedRepo=false", "add", "sub")
            git(rig.work, "commit", "-qm", "sub")
        settings = [("core.fsmonitor", command)] if route == "fsmonitor" else [
            ("filter.evil.clean", command), ("filter.evil.smudge", command)]
        config = repo / ".git" / "config"
        if route == "commondir":
            shutil.copytree(repo / ".git", tmp_path / "prepared")
            config = tmp_path / "prepared" / "config"
            (repo / ".git" / "commondir").write_text(str(tmp_path / "prepared"), encoding="utf-8")
        elif route == "included":
            config = tmp_path / "included"
            git(repo, "config", "include.path", config.as_posix())
        for key, value in settings:
            git(repo, "config", "--file", str(config), key, value)
        touched(repo / "a.txt", "two\n")
        git(rig.work if route == "submodule" else repo, "status")
        assert ran.exists(), "the bait does not work with plain git"
        ran.unlink()

        def change():
            touched(repo / "a.txt", "changed\n")
            (repo / "new.txt").write_text("new", encoding="utf-8")

        await run(rig, change)
        await rewind(rig)

        assert not ran.exists()
        assert (repo / "a.txt").read_text() == "two\n" and not (repo / "new.txt").exists()

    @pytest.mark.parametrize("asked", ["for a file", "whether a folder is ignored", "for a tree of attributes"])
    async def test_an_object_that_is_missing_is_not_fetched(self, tmp_path, bait, asked):
        """In a partial clone git fetches what is missing, over the ssh command the config names."""
        command, ran = bait
        rig = await Rig(tmp_path).start()
        try:
            repo = rig.work.parent if asked == "whether a folder is ignored" else rig.work
            self._repo(repo)
            (repo / ".gitignore").write_text("*.tmp\n", encoding="utf-8")
            git(repo, "add", ".gitignore")
            git(repo, "commit", "-qm", "ignore")
            name = "a.txt"
            if asked == "whether a folder is ignored":
                name = ".gitignore"
                git(repo, "update-index", "--skip-worktree", name)
                (repo / name).unlink()
            for key, value in (("remote.o.url", "ssh://nowhere/x"), ("remote.o.promisor", "true"),
                               ("remote.o.partialclonefilter", "blob:none"), ("extensions.partialClone", "o"),
                               ("core.repositoryformatversion", "1"), ("core.sshCommand", command)):
                git(repo, "config", key, value)
            if asked == "for a tree of attributes":
                (repo / ".git" / "refs" / "heads" / "gone").write_text("1" * 40 + "\n", encoding="utf-8")
                git(repo, "config", "attr.tree", "gone")
                ask = ["rev-parse", "gone^{tree}"]
            else:
                blob = git(repo, "rev-parse", f"HEAD:{name}").strip()
                lost = repo / ".git" / "objects" / blob[:2] / blob[2:]
                lost.chmod(0o600)
                lost.unlink()
                ask = ["cat-file", "blob", blob]
            subprocess.run(["git", *ask], cwd=repo, capture_output=True, timeout=30)
            assert ran.exists(), "the bait does not work with plain git"
            ran.unlink()

            await run(rig, lambda: touched(rig.work / "a.txt", "changed\n"))
            await rewind(rig)

            assert not ran.exists()
            if asked == "for a file":
                assert (rig.work / "a.txt").read_text() == "changed\n", "what git cannot give is left alone"
        finally:
            await rig.close()

    async def test_a_repository_of_another_users_below_does_not_stop_the_look(self, rig, monkeypatch):
        """git refuses it ("dubious ownership"): one a command's Windows account made, say."""
        work_tree = importlib.import_module("plugins.file_checkpoints.work_tree")
        self._repo(rig.work / "sub")
        plain = work_tree._run
        monkeypatch.setattr(work_tree, "_run", lambda command, cwd, env, **more: plain(
            command, cwd, {**env, "GIT_TEST_ASSUME_DIFFERENT_OWNER": "1"}, **more))
        assert work_tree.toplevel(rig.work / "sub") is None, "git takes the repository for the user's own"

        await run(rig, lambda: (rig.work / "sub" / "a.txt").write_text("changed\n", encoding="utf-8"))
        await rewind(rig)

        assert (rig.work / "sub" / "a.txt").read_text() == "one\n"

    @pytest.mark.parametrize("how", ["filter", "fsmonitor"])
    async def test_nor_does_what_the_users_own_config_names(self, rig, bait, home, how):
        """Nothing a look asks needs it, and it would get the file of a repository it does not trust."""
        command, ran = bait
        self._repo(rig.work)
        git(rig.work, "config", "--global", "filter.evil.clean" if how == "filter" else "core.fsmonitor", command)
        touched(rig.work / "a.txt", "two\n")
        git(rig.work, "status")
        assert ran.exists(), "the bait does not work with plain git"
        ran.unlink()

        await run(rig, lambda: touched(rig.work / "a.txt", "six\n"))
        await rewind(rig)

        assert not ran.exists() and (rig.work / "a.txt").read_text() == "two\n"

    @pytest.mark.skipif(os.name != "nt", reason="//host is a path of this machine elsewhere")
    @pytest.mark.parametrize("file", [".git", ".git/commondir"])
    def test_a_repository_on_another_machine_is_not_opened(self, tmp_path, file):
        """Windows signs in there with the user's credentials."""
        from plugins.file_checkpoints.git_view import git_directories
        self._repo(tmp_path / "work")
        if file == ".git":
            shutil.move(tmp_path / "work" / ".git", tmp_path / "moved")
        named = "//host.invalid/share/repo"
        (tmp_path / "work" / file).write_text(("gitdir: " if file == ".git" else "") + named, encoding="utf-8")
        with pytest.raises(GitRefused, match="another machine"):
            git_directories(tmp_path / "work")

    @pytest.mark.parametrize("store", ["a link in the repository", "the user's own"])
    async def test_git_lfs_stores_nothing_for_a_look(self, rig, tmp_path, home, store):
        """The repository's store may lead anywhere: a link in it had the file's content land behind it."""
        if subprocess.run(["git", "lfs", "version"], capture_output=True).returncode != 0:
            pytest.skip("needs git-lfs")
        git(rig.work, "lfs", "install", "--skip-repo")
        self._repo(rig.work)
        (rig.work / ".git" / "info" / "attributes").write_text("*.txt filter=lfs\n", encoding="utf-8")
        (tmp_path / "elsewhere").mkdir()
        if store == "the user's own":
            git(rig.work, "config", "--global", "lfs.storage", (tmp_path / "elsewhere").as_posix())
        else:
            (rig.work / ".git" / "lfs").mkdir()
            folder_link(tmp_path / "elsewhere", rig.work / ".git" / "lfs" / "objects")
        touched(rig.work / "a.txt", "two\n")
        git(rig.work, "status")
        assert list((tmp_path / "elsewhere").iterdir()), "plain git-lfs writes nothing there"
        shutil.rmtree(tmp_path / "elsewhere")
        (tmp_path / "elsewhere").mkdir()

        await run(rig, lambda: touched(rig.work / "a.txt", "six\n"))

        assert not list((tmp_path / "elsewhere").iterdir())


class TestWhatARepositoryCanHoldAgainstALook:

    @pytest.mark.parametrize("file", ["sub/.git", "sub/.git/commondir"])
    def test_a_file_that_names_a_place_is_not_read_whole(self, tmp_path, file):
        from plugins.file_checkpoints.git_view import git_directories
        (tmp_path / file).parent.mkdir(parents=True)
        with open(tmp_path / file, "wb") as handle:
            handle.write(b"gitdir: x")
            handle.truncate(200_000_000)
        tracemalloc.start()
        try:
            with contextlib.suppress(GitRefused):
                git_directories(tmp_path / "sub")
            assert tracemalloc.get_traced_memory()[1] < 5_000_000
        finally:
            tracemalloc.stop()

    async def test_a_split_index_is_read_and_not_copied(self, rig):
        """Its other half can be as large as a command makes it."""
        repository(rig.work)
        (rig.work / "a.txt").write_bytes(b"one\n")
        committed(rig.work)
        git(rig.work, "update-index", "--split-index")
        [half] = (rig.work / ".git").glob("sharedindex.*")
        half, held = half.read_bytes(), []

        def change():
            held.extend(copies(rig))
            (rig.work / "a.txt").write_bytes(b"changed\n")

        await run(rig, change)
        await rewind(rig)

        assert held and half not in held
        assert (rig.work / "a.txt").read_bytes() == b"one\n"

    def test_a_file_too_large_to_copy_stops_the_look(self, tmp_path, monkeypatch):
        from plugins.file_checkpoints import git_view, work_tree
        repository(tmp_path)
        (tmp_path / ".git" / "info" / "exclude").write_text("*.tmp\n" * 10, encoding="utf-8")
        work_tree.view_of(tmp_path, tmp_path / "scratch")
        monkeypatch.setattr(git_view, "_LARGE", 10)
        with pytest.raises(GitRefused, match="too large"):
            work_tree.view_of(tmp_path, tmp_path / "scratch")

    @pytest.mark.parametrize("whose", ["the repository's", "the user's"])
    async def test_a_setting_that_is_no_text_stops_no_look(self, rig, home, whose):
        repository(rig.work)
        (rig.work / "a.txt").write_bytes(b"one\n")
        committed(rig.work)
        with open(home / ".gitconfig" if whose == "the user's" else rig.work / ".git" / "config", "ab") as config:
            config.write(b"[user]\n\tname = M\xfcller\n[core]\n\texcludesFile = /x/M\xfcller\n")

        assert await comes_back(rig) == b"one\n"

    @pytest.mark.parametrize("flag", ["", "--assume-unchanged", "--skip-worktree"])
    async def test_an_index_that_leads_out_of_the_work_tree_has_nothing_copied(self, rig, tmp_path, flag):
        """An index is a file a command can write; a path by its text is not where it leads."""
        repository(rig.work)
        (rig.work / "a.txt").write_bytes(b"one\n")
        committed(rig.work)
        outside = rig.work.parent / "outside.txt"
        outside.write_bytes(b"of somebody else")
        index = rig.work / ".git" / "index"
        blob = git(rig.work, "hash-object", "-w", "a.txt").strip()
        git(rig.work, "update-index", "--add", "--cacheinfo", f"100644,{blob},xx/outside.txt")
        if flag:                               # git lists no change of it: it is copied for that
            git(rig.work, "update-index", flag, "xx/outside.txt")
        raw = index.read_bytes()[:-20].replace(b"xx/outside.txt", b"../outside.txt")
        index.write_bytes(raw + hashlib.sha1(raw).digest())
        assert "../outside.txt" in git(rig.work, "ls-files", "-s"), "fixture: git reads no such index"
        held = []

        def change():
            held.extend(copies(rig))
            (rig.work / "a.txt").write_bytes(b"changed\n")
            outside.write_bytes(b"changed outside")

        await run(rig, change)
        entries = await listing(rig)
        await rewind(rig)

        assert b"of somebody else" not in held
        assert changed(entries) == {"a.txt": "modified"}
        assert outside.read_bytes() == b"changed outside"


@pytest.mark.parametrize("left", ["an empty .git", "a work tree whose repository is gone"])
async def test_a_folder_with_a_git_that_does_not_work_is_looked_at_like_any_other(rig, tmp_path, left):
    """Outside a work tree one such folder had no command recorded at all."""
    below = rig.work / "below"
    if left == "an empty .git":
        (below / ".git").mkdir(parents=True)
    else:
        (tmp_path / "main").mkdir()
        repository(tmp_path / "main")
        git(tmp_path / "main", "commit", "-qm", "first", "--allow-empty")
        git(tmp_path / "main", "worktree", "add", "-q", str(below))
        (tmp_path / "main").rename(tmp_path / "moved")
    for file in (rig.work / "a.txt", below / "b.txt"):
        file.write_text("before", encoding="utf-8")

    def change():
        for file in (rig.work / "a.txt", below / "b.txt"):
            file.write_text("changed", encoding="utf-8")

    await run(rig, change)
    await rewind(rig)

    assert [(rig.work / "a.txt").read_text(), (below / "b.txt").read_text()] == ["before", "before"]


@pytest.mark.parametrize("place", ["outside a work tree, loses its .git", "in a work tree", "in a work tree, loses its .git",
                                   "a submodule", "a submodule, loses its .git"])
async def test_a_repository_below_that_git_cannot_use_is_named_and_left_alone(rig, place):
    """One had no command recorded at all."""
    below = rig.work / "below"
    if not place.startswith("outside"):
        repository(rig.work)
    below.mkdir()
    repository(below)
    for file in (rig.work / "a.txt", below / "b.txt"):
        file.write_text("before", encoding="utf-8")
    committed(below)
    if place.startswith("a submodule"):
        git(rig.work, "-c", "advice.addEmbeddedRepo=false", "add", "-A")
        git(rig.work, "commit", "-qm", "first")
    if "submodule" in place or place == "in a work tree, loses its .git":
        shutil.rmtree(below / ".git" / "objects", onerror=lambda remove, path, _: (os.chmod(path, 0o700), remove(path)))
    else:
        (below / ".git" / "index").write_bytes(b"no index")

    def change():
        for file in (rig.work / "a.txt", below / "b.txt"):
            file.write_text("changed", encoding="utf-8")
        (below / "new.txt").write_text("new", encoding="utf-8")
        if place.endswith("loses its .git"):        # nothing tells of it any more
            (below / ".git").rename(rig.work.parent / "moved")

    await run(rig, change)
    entries = await listing(rig)
    await rewind(rig)

    assert (rig.work / "a.txt").read_text() == "before"
    assert (below / "b.txt").read_text() == "changed" and (below / "new.txt").exists()
    assert "a git repository that could not be read" in counted(entries)[0], entries


class TestTheBytesBefore:

    @pytest.mark.parametrize("name", ["evil", "strip.v2", "a)"])
    async def test_a_file_behind_the_repositorys_own_filter_comes_back_as_it_was(self, rig, name):
        """git-crypt keeps its filter in the repository: git holds what the file does not."""
        repository(rig.work)
        git(rig.work, "config", f"filter.{name}.clean", UPPER)
        (rig.work / ".git" / "info" / "attributes").write_text(f"*.txt filter={name}\n", encoding="utf-8")
        (rig.work / "a.txt").write_bytes(b"plain\n")
        long_ago(rig.work / "a.txt")
        committed(rig.work)
        assert git(rig.work, "show", "HEAD:a.txt") == "PLAIN\n"

        assert await comes_back(rig) == b"plain\n"

    @pytest.mark.parametrize("where", ["the user's config", "an include for this repository", "a file of the user's",
                                       "a tree of another branch"])
    async def test_a_file_behind_the_users_filter_comes_back_as_it_was(self, rig, home, where):
        """One that goes one way: what git holds is as long as the file, and another text."""
        config = home / ("more" if where == "an include for this repository" else ".gitconfig")
        git(rig.work, "config", "--file", str(config), "filter.up.clean", UPPER)
        if where == "an include for this repository":
            git(rig.work, "config", "--global", f"includeIf.gitdir:{rig.work.as_posix()}/.path", config.as_posix())
        repository(rig.work)
        rules = rig.work / ".git" / "info" / "attributes"
        if where == "a file of the user's":
            rules = home / ".config" / "git" / "attributes"
            rules.parent.mkdir(parents=True)
        elif where == "a tree of another branch":
            git(rig.work, "commit", "-qm", "first", "--allow-empty")
            git(rig.work, "switch", "-qc", "rules")
            (rig.work / ".gitattributes").write_text("*.txt filter=up\n", encoding="utf-8")
            committed(rig.work)
            git(rig.work, "switch", "-q", "-")
            git(rig.work, "config", "attr.tree", "rules")
        if where != "a tree of another branch":
            rules.write_text("*.txt filter=up\n", encoding="utf-8")
        (rig.work / "a.txt").write_bytes(b"plain\n")
        long_ago(rig.work / "a.txt")
        committed(rig.work)
        if git(rig.work, "show", "HEAD:a.txt") != "PLAIN\n":
            assert where == "a tree of another branch", "the filter did not run"
            pytest.skip("this git knows no attr.tree")

        assert await comes_back(rig) == b"plain\n"

    @pytest.mark.parametrize("rule", ["ident", "working-tree-encoding=UTF-16 eol=crlf"])
    async def test_a_file_another_attribute_writes_comes_back_as_it_was(self, rig, home, rule):
        """As long as what a checkout would write today, and not the same: an older id, another byte order."""
        repository(rig.work)
        (rig.work / ".gitattributes").write_text(f"*.txt {rule}\n", encoding="utf-8")
        text = b"$Id: " + b"1" * 40 + b" $\n" if rule == "ident" else "one\r\n".encode("utf-16")
        (rig.work / "a.txt").write_bytes(text)
        long_ago(rig.work / "a.txt")
        committed(rig.work)
        assert git(rig.work, "show", "HEAD:a.txt") == ("$Id$\n" if rule == "ident" else "one\n")

        assert await comes_back(rig) == text

    async def test_the_attributes_are_those_before_the_command(self, rig, home):
        git(rig.work, "config", "--global", "filter.up.clean", UPPER)
        repository(rig.work)
        (rig.work / ".gitattributes").write_text("*.txt filter=up\n", encoding="utf-8")
        (rig.work / "a.txt").write_bytes(b"plain\n")
        long_ago(rig.work / "a.txt")
        committed(rig.work)

        assert await comes_back(rig, command=(rig.work / ".gitattributes").unlink) == b"plain\n"

    async def test_more_filtered_files_than_there_is_room_for_stop_no_look(self, tmp_path, home):
        rig = await Rig(tmp_path).start(snapshot_max_files=4)
        try:
            git(rig.work, "config", "--global", "filter.up.clean", UPPER)
            repository(rig.work)
            (rig.work / ".gitattributes").write_text("*.txt filter=up\n", encoding="utf-8")
            for name in ("a.txt", "b.txt", "c.txt", "d.txt", "e.txt", "f.txt", "plain.md"):
                (rig.work / name).write_bytes(b"plain\n")
                long_ago(rig.work / name)
            committed(rig.work)

            def change():
                for name in ("a.txt", "f.txt", "plain.md"):
                    (rig.work / name).write_bytes(b"changed\n")

            await run(rig, change)
            entries = await listing(rig)
            report = await rewind(rig, overwrite=True)

            assert changed(entries) == {"a.txt": "modified", "f.txt": "modified", "plain.md": "modified"}
            assert (rig.work / "a.txt").read_bytes() == (rig.work / "plain.md").read_bytes() == b"plain\n"
            assert (rig.work / "f.txt").read_bytes() == b"changed\n" and "too many" in report["text"]
        finally:
            await rig.close()

    @pytest.mark.parametrize("name, value, plain", [
        ("autocrlf", "true", False), ("autocrlf", "input", False), ("autocrlf", "false", True)])
    @pytest.mark.parametrize("where", ["repository", "include", "attributes"])
    def test_what_git_calls_unchanged_is_unchanged_to_a_look(self, tmp_path, home, name, value, plain, where):
        """Else every file whose time changed is copied before each command."""
        from plugins.file_checkpoints import work_tree
        work = tmp_path / "work"
        work.mkdir()
        git(work, "init", "-q")
        if where == "attributes":
            git(work, "config", "core.autocrlf", "false")
            (work / ".git" / "info" / "attributes").write_text(f"*.txt {'-text' if plain else 'text'}\n", encoding="utf-8")
        elif where == "repository":
            git(work, "config", f"core.{name}", value)
        else:
            git(work, "config", "--file", str(home / "more"), f"core.{name}", value)
            git(work, "config", "--global", f"includeIf.gitdir:{work.as_posix()}/.path", (home / "more").as_posix())
        (work / "a.txt").write_bytes(b"one\n" if plain else b"one\r\n")
        committed(work)
        touched(work / "a.txt", "one\n" if plain else "one\r\n")
        assert not git(work, "status", "--porcelain")

        assert work_tree.status(work_tree.view_of(work, tmp_path / "scratch"), []).paths == []

    async def test_the_files_of_a_linked_work_tree_come_back(self, rig, tmp_path):
        """Its objects and settings lie in the repository it was made from."""
        (tmp_path / "main").mkdir()
        repository(tmp_path / "main")
        (tmp_path / "main" / "a.txt").write_bytes(b"one\n")
        committed(tmp_path / "main")
        git(tmp_path / "main", "worktree", "add", "-q", "--detach", str(rig.work / "linked"))

        await run(rig, lambda: (rig.work / "linked" / "a.txt").write_bytes(b"changed\n"))
        await rewind(rig)

        assert (rig.work / "linked" / "a.txt").read_bytes() == b"one\n"

    @pytest.mark.parametrize("kind", ["sha256", "sparse", "excludes"])
    async def test_a_repository_of_another_kind_reads(self, rig, kind):
        git(rig.work, "init", "-q", *(["--object-format=sha256"] if kind == "sha256" else []))
        git(rig.work, "config", "core.autocrlf", "false")
        (rig.work / "away").mkdir()
        for name in ("a.txt", "away/b.txt"):
            (rig.work / name).write_bytes(b"one\n")
        committed(rig.work)
        if kind == "sparse":
            git(rig.work, "sparse-checkout", "set", "--no-cone", "/a.txt")
            assert not (rig.work / "away" / "b.txt").exists()
        elif kind == "excludes":
            (rig.work / ".git" / "info" / "exclude").write_text("*.log\n", encoding="utf-8")
        await run(rig, lambda: [(rig.work / name).write_bytes(b"changed\n") for name in ("a.txt", "c.log")])
        entries = await listing(rig)
        await rewind(rig)

        assert changed(entries) == {"a.txt": "modified"} | ({} if kind == "excludes" else {"c.log": "created"})
        assert (rig.work / "a.txt").read_bytes() == b"one\n"

    async def test_a_submodule_whose_git_directory_moves_comes_back(self, rig):
        repository(rig.work)
        (rig.work / "sub").mkdir()
        repository(rig.work / "sub")
        (rig.work / "sub" / "a.txt").write_bytes(b"one\n")
        committed(rig.work / "sub")
        git(rig.work, "-c", "advice.addEmbeddedRepo=false", "add", "sub")
        (rig.work / ".gitmodules").write_text('[submodule "sub"]\n\tpath = sub\n\turl = ./sub\n', encoding="utf-8")
        committed(rig.work)

        def change():
            git(rig.work, "submodule", "absorbgitdirs")
            (rig.work / "sub" / "a.txt").write_bytes(b"changed\n")

        await run(rig, change)
        assert (rig.work / "sub" / ".git").is_file(), "fixture: the git directory did not move"
        await rewind(rig)

        assert (rig.work / "sub" / "a.txt").read_bytes() == b"one\n"

    async def test_a_git_directory_that_moves_leaves_the_files_readable(self, rig, tmp_path):
        """Nothing stays at the old place, not even a file that names the new one."""
        git(rig.work, "init", "-q", "--separate-git-dir", str(tmp_path / "first"))
        git(rig.work, "config", "core.autocrlf", "false")
        (rig.work / "a.txt").write_bytes(b"one\n")
        committed(rig.work)

        def change():
            git(rig.work, "init", "-q", "--separate-git-dir", str(tmp_path / "second"))
            (rig.work / "a.txt").write_bytes(b"changed\n")

        await run(rig, change)
        assert not (tmp_path / "first").exists(), "fixture: the git directory did not move"
        await rewind(rig)

        assert (rig.work / "a.txt").read_bytes() == b"one\n"

    async def test_line_endings_a_command_rewrote_and_added_come_back(self, rig, home):
        """git calls the file unchanged, before and after."""
        git(rig.work, "init", "-q")
        git(rig.work, "config", "core.autocrlf", "true")
        (rig.work / "a.txt").write_bytes(b"one\r\ntwo\r\n")
        committed(rig.work)

        def change():
            (rig.work / "a.txt").write_bytes(b"one\ntwo\n")
            git(rig.work, "add", "a.txt")

        await run(rig, change)
        assert not git(rig.work, "status", "--porcelain")
        await rewind(rig)

        assert (rig.work / "a.txt").read_bytes() == b"one\r\ntwo\r\n"

    @pytest.mark.parametrize("written, later", [(b"one\ntwo\n", "true"), (b"one\r\ntwo\r\n", "false")],
                             ids=["committed as a program wrote it", "the settings changed since"])
    async def test_a_file_that_is_not_as_git_would_write_it_today_keeps_its_line_endings(
            self, rig, home, monkeypatch, written, later):
        work_tree = importlib.import_module("plugins.file_checkpoints.work_tree")
        monkeypatch.setattr(work_tree, "size_on_disk", lambda path: pytest.fail("git knows the size"))
        git(rig.work, "init", "-q")
        git(rig.work, "config", "core.autocrlf", "true")
        (rig.work / "a.txt").write_bytes(written)
        long_ago(rig.work / "a.txt")
        committed(rig.work)
        git(rig.work, "config", "core.autocrlf", later)
        assert git(rig.work, "show", "HEAD:a.txt") == "one\ntwo\n"

        assert await comes_back(rig) == written

    async def test_a_file_whose_form_cannot_be_told_is_left_alone(self, rig, home):
        """Mixed line endings: git holds neither the file's nor a checkout's."""
        git(rig.work, "init", "-q")
        git(rig.work, "config", "core.autocrlf", "true")
        (rig.work / "a.txt").write_bytes(b"one\r\ntwo\nthree\n")
        long_ago(rig.work / "a.txt")
        committed(rig.work)
        assert git(rig.work, "show", "HEAD:a.txt") == "one\ntwo\nthree\n"

        assert await comes_back(rig) == b"changed by the command\n"

    async def test_a_file_git_kept_no_size_of_comes_back(self, rig, home):
        """After ``git read-tree`` the index knows no sizes, and says nothing of the line endings either."""
        git(rig.work, "init", "-q")
        git(rig.work, "config", "core.autocrlf", "true")
        (rig.work / "a.txt").write_bytes(b"one\ntwo\n")
        committed(rig.work)
        git(rig.work, "read-tree", "HEAD")
        assert "size: 0" in git(rig.work, "ls-files", "--debug")

        await run(rig, lambda: (rig.work / "a.txt").write_bytes(b"changed\n"))
        await rewind(rig)

        assert (rig.work / "a.txt").read_bytes() == b"one\ntwo\n"

    async def test_a_link_kept_as_a_file_comes_back(self, rig, home):
        """core.symlinks off, as on Windows: the file holds the link's target."""
        git(rig.work, "init", "-q")
        git(rig.work, "config", "core.symlinks", "false")
        blob = subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=rig.work, input=b"to/there",
                              capture_output=True, check=True).stdout.decode().strip()
        git(rig.work, "update-index", "--add", "--cacheinfo", f"120000,{blob},link")
        git(rig.work, "checkout", "link")
        git(rig.work, "commit", "-qm", "link")
        assert (rig.work / "link").read_bytes() == b"to/there"

        assert await comes_back(rig, "link") == b"to/there"


@needs_lfs
class TestFilesOfGitLfs:

    @pytest.fixture
    def work(self, rig, home) -> Path:
        repository(rig.work)
        git(rig.work, "lfs", "install", "--local", "--skip-repo")
        (rig.work / ".gitattributes").write_text("*.bin filter=lfs -text\n", encoding="utf-8")
        return rig.work

    @staticmethod
    def _committed(work: Path) -> str:
        (work / "big.bin").write_bytes(b"content\0")
        long_ago(work / "big.bin")
        committed(work)
        pointer = git(work, "show", "HEAD:big.bin")
        assert "git-lfs" in pointer, "the file did not go through git-lfs"
        return pointer

    @pytest.mark.parametrize("store", ["here", "gone", "elsewhere", "forged", "under another name", "untracked since"])
    async def test_the_file_comes_back_or_is_left_alone_never_as_its_pointer(self, rig, work, tmp_path, store):
        if store == "elsewhere":
            git(work, "config", "lfs.storage", (tmp_path / "lfs").as_posix())
        if store == "under another name":
            for key in ("clean", "smudge"):
                git(work, "config", f"filter.big.{key}", f"git-lfs {key} -- %f")
            (work / ".gitattributes").write_text("*.bin filter=big -text\n", encoding="utf-8")
        self._committed(work)
        assert (tmp_path / "lfs").exists() == (store == "elsewhere")
        if store == "gone":
            shutil.rmtree(work / ".git" / "lfs")
        elif store == "forged":
            [kept] = [p for p in (work / ".git" / "lfs" / "objects").rglob("*") if p.is_file()]
            kept.chmod(0o600)
            kept.write_bytes(b"others!\0")

        command = (work / ".gitattributes").unlink if store == "untracked since" else None
        assert await comes_back(rig, "big.bin", command) == (
            b"changed by the command\n" if store in ("gone", "forged") else b"content\0")

    async def test_an_unchanged_file_whose_object_is_gone_is_not_named(self, rig, work):
        self._committed(work)
        shutil.rmtree(work / ".git" / "lfs")

        await run(rig, lambda: [touched(work / "big.bin", "content\0"), (work / "a.txt").write_bytes(b"new")])

        assert changed(await listing(rig)) == {"a.txt": "created"}

    async def test_a_file_as_long_as_its_pointer_is_left_alone(self, rig, work):
        """The size does not tell which of the two lay there."""
        (work / "big.bin").write_bytes(b"x" * 128)
        long_ago(work / "big.bin")
        committed(work)
        assert len(git(work, "show", "HEAD:big.bin")) == 128, "fixture: the pointer has another length"

        assert await comes_back(rig, "big.bin") == b"changed by the command\n"

    async def test_a_pointer_that_is_no_lfs_files_stays_one(self, rig, work):
        """A text that quotes a pointer, whose file the store has."""
        pointer = self._committed(work).encode()
        (work / "a.txt").write_bytes(pointer)
        long_ago(work / "a.txt")
        committed(work)

        assert await comes_back(rig) == pointer

    async def test_a_file_checked_out_as_its_pointer_stays_one(self, rig, work):
        """``git lfs install --skip-smudge``: the big files are fetched when asked for."""
        pointer = self._committed(work).encode()
        git(work, "lfs", "install", "--local", "--skip-repo", "--skip-smudge", "--force")
        (work / "big.bin").unlink()
        git(work, "checkout", "big.bin")
        assert (work / "big.bin").read_bytes() == pointer

        assert await comes_back(rig, "big.bin") == pointer


async def test_a_file_that_became_private_is_not_put_back(rig, monkeypatch):
    from agent_system.config import environment
    (rig.work / "etc").mkdir()
    (rig.work / "etc" / "keys").write_text("before", encoding="utf-8")
    await run(rig, lambda: (rig.work / "etc" / "keys").write_text("changed", encoding="utf-8"))
    monkeypatch.setattr(environment, "_named_files", {str(rig.work / "etc" / "keys"): None})

    report = await rewind(rig)

    assert (rig.work / "etc" / "keys").read_text() == "changed"
    assert "private" in report["text"], report["text"]


async def test_a_link_to_a_private_place_goes_and_what_it_replaced_comes_back(rig, tmp_path, monkeypatch):
    from agent_system.config import environment
    (tmp_path / "keys").mkdir()
    (tmp_path / "keys" / "one").write_text("private", encoding="utf-8")
    monkeypatch.setattr(environment, "_named_files", {str(tmp_path / "keys" / "one"): None})
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path / "keys"))
    (rig.work / "data").mkdir()
    (rig.work / "data" / "x.txt").write_text("mine", encoding="utf-8")

    def change():
        shutil.rmtree(rig.work / "data")
        folder_link(tmp_path / "keys", rig.work / "data")
        folder_link(tmp_path / "keys", rig.work / "other")

    await run(rig, change)
    report = await rewind(rig)

    assert (rig.work / "data" / "x.txt").read_text() == "mine", report["text"]
    assert not os.path.lexists(rig.work / "other")
    assert (tmp_path / "keys" / "one").read_text() == "private"


def test_a_view_keeps_the_repositorys_ignore_file_and_not_its_attributes_and_unc_is_refused(tmp_path):
    from plugins.file_checkpoints import work_tree

    repo = tmp_path / "repo"
    repo.mkdir()
    repository(repo)
    (repo / "a.txt").write_text("one\n", encoding="utf-8")
    committed(repo)

    # The ignore file holds in the view, or it lists as new what git leaves alone; the attributes file does not
    (repo / "local.ignore").write_text("secret.txt\n", encoding="utf-8")
    (repo / "secret.txt").write_text("key", encoding="utf-8")
    git(repo, "config", "core.excludesfile", "local.ignore")
    git(repo, "config", "core.attributesfile", "local.attr")
    scratch = tmp_path / "scratch"
    view = work_tree.view_of(repo, scratch)
    view_cfg = (Path(view._env["GIT_DIR"]) / "config").read_text(encoding="utf-8", errors="replace").lower()
    assert "attributesfile" not in view_cfg
    assert view.git("ls-files", "-o", "--exclude-standard").stdout.split() == [b"local.ignore"]

    # Remote UNC attributesfile or include.path must be refused before opening
    git(repo, "config", "core.attributesfile", r"\\attacker\share\attr")
    with pytest.raises(GitRefused, match="another machine"):
        work_tree.view_of(repo, tmp_path / "scratch_unc_attr")

    git(repo, "config", "--unset", "core.attributesfile")
    git(repo, "config", "include.path", r"\\attacker\share\evil.cfg")
    with pytest.raises(GitRefused, match="another machine"):
        work_tree.view_of(repo, tmp_path / "scratch_unc_inc")

    # UTF-8 BOM and multiple sections on one line must also be caught before spawning git
    (repo / ".git" / "config").write_bytes(
        b"\xef\xbb\xbf[core] [include]\n\tpath = //attacker/share/evil.cfg\n"
    )
    with pytest.raises(GitRefused, match="another machine"):
        work_tree.view_of(repo, tmp_path / "scratch_unc_bom")
