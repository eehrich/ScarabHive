"""What a command can write into a repository that git itself would not: names, objects, an index, rules.

A look takes a file's earlier state from there. What is pinned: a rewind never writes, deletes or copies another file
than the one that changed, and one odd file does not leave the rest unrecorded.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import time
import tracemalloc
import zlib
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from agent_system.file_rewind import REWOUND
from agent_system.utils import safe_git
from agent_system.utils.safe_git import GitRefused
from file_checkpoints_shell import changed, committed, copies, counted, git, listing, repository, rewind, run
from file_rewind_rig import Rig
from plugins.file_checkpoints import git_view, places, snapshot, work_tree

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
on_windows = pytest.mark.skipif(os.name != "nt", reason="Windows reads these names as another file's")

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


def one_file(work: Path, content: bytes = b"one\n") -> Path:
    """A repository with one file, older than its index."""
    repository(work)
    (work / "a.txt").write_bytes(content)
    os.utime(work / "a.txt", (1_600_000_000, 1_600_000_000))
    committed(work)
    return work / "a.txt"


def written(work: Path, kind: str, content: bytes) -> str:
    """An object git does not look at first; its id."""
    return subprocess.run(["git", "hash-object", "-t", kind, "-w", "--stdin", "--literally"], cwd=work, input=content,
                          capture_output=True, check=True).stdout.decode().strip()


def loose(work: Path, oid: str) -> Path:
    file = work / ".git" / "objects" / oid[:2] / oid[2:]
    file.chmod(0o600)
    return file


def branch_with(work: Path, name: str) -> None:
    """The branch moves to a commit whose tree also holds *name*: only objects and a ref are written."""
    folder, _, last = name.rpartition("/")
    entry = b"100644 " + os.fsencode(last) + b"\0" + bytes.fromhex(written(work, "blob", b"x"))
    if folder:
        entry = b"40000 " + os.fsencode(folder) + b"\0" + bytes.fromhex(written(work, "tree", entry))
    kept = b"100644 a.txt\0" + bytes.fromhex(git(work, "rev-parse", "HEAD:a.txt").strip())
    tree = written(work, "tree", b"".join(sorted((entry, kept), key=lambda e: e.partition(b" ")[2])))
    commit = git(work, "commit-tree", "-p", "HEAD", "-m", "second", tree).strip()
    (work / ".git" / git(work, "symbolic-ref", "HEAD").strip()).write_text(commit + "\n", encoding="ascii")


def entry_renamed(work: Path, plain: str, name: str) -> None:
    """The index entry *plain* gets a *name* git refuses to add."""
    index = work / ".git" / "index"
    raw = index.read_bytes()[:-20]
    assert len(plain) == len(name) and raw.count(plain.encode()) == 1
    raw = raw.replace(plain.encode(), name.encode())
    index.write_bytes(raw + hashlib.sha1(raw).digest())


def short(path: Path) -> str:
    """The short name of *path*, on a drive that makes them."""
    said = ctypes.create_unicode_buffer(500)
    ctypes.windll.kernel32.GetShortPathNameW(str(path), said, 500)  # type: ignore[attr-defined]
    name = os.path.basename(said.value)
    if name == path.name:
        pytest.skip("this drive makes no short names")
    return name


class TestNamesGitWouldNotWrite:

    @on_windows
    @pytest.mark.parametrize("name", ["longer notes.txt.", "longer notes.txt ", "longer notes.txt::$DATA", "the short one",
                                      "docs/x.txt.", "docs./x.txt"])
    async def test_a_second_name_of_a_file_does_not_have_it_removed(self, rig, name):
        """Nothing is known of the name, and a file of it stands there: "created" by the command."""
        one_file(rig.work)
        (rig.work / "docs").mkdir()
        files = [rig.work / "longer notes.txt", rig.work / "docs" / "x.txt"]
        for file in files:
            file.write_bytes(b"never committed")
        name = short(files[0]) if name == "the short one" else name

        await run(rig, lambda: (branch_with(rig.work, name), (rig.work / "a.txt").write_bytes(b"changed\n")))
        entries = await listing(rig)
        report = await rewind(rig, overwrite=True)

        assert name in git(rig.work, "ls-tree", "-r", "--name-only", "-z", "HEAD").split("\0"), "fixture: no such tree"
        assert changed(entries) == {"a.txt": "modified"}
        assert report["status"] == REWOUND and [file.read_bytes() for file in files] == [b"never committed"] * 2

    async def test_the_repositorys_own_config_is_no_file_of_the_work_tree(self, rig):
        """A rewind that wrote or removed it would do what a confined command must not."""
        one_file(rig.work)
        config = (rig.work / ".git" / "config").read_bytes()

        await run(rig, lambda: (branch_with(rig.work, ".git/config"), (rig.work / "a.txt").write_bytes(b"changed\n")))
        entries = await listing(rig)
        await rewind(rig, overwrite=True)

        assert changed(entries) == {"a.txt": "modified"}
        assert (rig.work / ".git" / "config").read_bytes() == config
        assert (rig.work / "a.txt").read_bytes() == b"one\n"

    @pytest.mark.parametrize("name", [".git", ".GIT/config", "sub/.git/hooks/x", ".git./config", ".git /config",
                                      ".git::$INDEX_ALLOCATION/config", ".g\u200cit/config", "../x", "a/../../x"])
    def test_a_name_that_leads_into_git_or_out_is_none(self, tmp_path, name):
        assert git_view.place_of(tmp_path, name) is None

    @pytest.mark.parametrize("name", [".gitignore", "a.git", ".github/x.yml", "git/config", "a b/c~d.txt", "~$x.doc",
                                      "a~1.txt"])
    def test_any_other_name_is_a_file_of_the_work_tree(self, tmp_path, name):
        (tmp_path / "a~1.txt").touch()
        assert git_view.place_of(tmp_path, name) == tmp_path / name

    @on_windows
    def test_windows_is_asked_once_for_a_folder(self, tmp_path, monkeypatch):
        """Asked for each of its files, a look at a large repository took ten times as long."""
        asked = []
        monkeypatch.setattr(git_view, "ctypes", SimpleNamespace(
            create_unicode_buffer=ctypes.create_unicode_buffer, windll=SimpleNamespace(kernel32=SimpleNamespace(
                GetLongPathNameW=lambda *said: asked.append(said[0]) or ctypes.windll.kernel32.GetLongPathNameW(*said)))))
        work = tmp_path / "work"
        for folder in ("a~1", "pkg-1.0~1"):
            (work / folder).mkdir(parents=True)
            for number in range(5):
                (work / folder / f"f{number}.txt").touch()
        one_file(work)
        view = work_tree.view_of(work, tmp_path / "scratch")
        assert len(list(view.entries([]))) == 11
        assert asked == [str(work / "a~1")]

    @on_windows
    def test_a_short_name_windows_says_nothing_of_is_none(self, tmp_path, monkeypatch):
        """A folder that may be entered and not listed."""
        monkeypatch.setattr(git_view, "ctypes", SimpleNamespace(
            create_unicode_buffer=ctypes.create_unicode_buffer,
            windll=SimpleNamespace(kernel32=SimpleNamespace(GetLongPathNameW=lambda *said: 0))))
        (tmp_path / "a~1.txt").touch()
        assert git_view.place_of(tmp_path, "a~1.txt") is None
        assert git_view.place_of(tmp_path, "gone~1.txt") == tmp_path / "gone~1.txt"

    @on_windows
    async def test_a_private_place_is_not_copied_under_another_name(self, rig, monkeypatch):
        file = one_file(rig.work)
        monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(rig.work / "sessions"))
        (rig.work / "sessions" / "bob").mkdir(parents=True)
        (rig.work / "sessions" / "bob" / "s.json").write_bytes(b"what bob said")
        git(rig.work, "update-index", "--add", "--cacheinfo", f"100644,{written(rig.work, 'blob', b'x')},sessionsX/bob/s.json")
        git(rig.work, "update-index", "--assume-unchanged", "sessionsX/bob/s.json")
        entry_renamed(rig.work, "sessionsX/bob/s.json", "sessions./bob/s.json")
        held = []

        await run(rig, lambda: (held.extend(copies(rig)), file.write_bytes(b"changed\n")))

        assert changed(await listing(rig)) == {"a.txt": "modified"}
        assert b"what bob said" not in held + copies(rig)

    @pytest.mark.parametrize("place", ["ignored.env", "inside/x.txt"])
    async def test_where_case_does_not_count_no_unseen_file_is_taken_for_a_new_one(self, rig, monkeypatch, place):
        """macOS, seen from here: one file by two names, the keys left as spelled."""
        (rig.work / "Probe").touch()
        if not (rig.work / "probe").exists():
            pytest.skip("needs a case-insensitive file system")
        (rig.work / "Probe").unlink()
        file = one_file(rig.work)
        (rig.work / ".git" / "info" / "exclude").write_text("*.env\n", encoding="utf-8")
        (rig.work / "inside").mkdir()
        repository(rig.work / "inside")
        (rig.work / place).write_bytes(b"never committed")
        for module in (places, snapshot, work_tree):
            monkeypatch.setattr(module, "key_of", str)

        await run(rig, lambda: (branch_with(rig.work, place.replace("i", "I", 1)), file.write_bytes(b"changed\n")))
        entries = await listing(rig)
        await rewind(rig, overwrite=True)

        assert (rig.work / place).read_bytes() == b"never committed"
        assert changed(entries) == {"a.txt": "modified"}


class TestObjectsThatAreNotWhatTheirNameSays:

    @pytest.mark.parametrize("how", ["written over", "git replace"])
    async def test_what_the_command_put_in_an_objects_place_does_not_come_back(self, rig, how):
        words, others = b"the user's only words\n", b"x" * 21 + b"\n"
        file = one_file(rig.work, words)
        oid = git(rig.work, "rev-parse", "HEAD:a.txt").strip()

        def change():
            if how == "git replace":
                git(rig.work, "replace", oid, written(rig.work, "blob", others))
            else:
                loose(rig.work, oid).write_bytes(zlib.compress(b"blob 22\0" + others))
            file.write_bytes(b"changed\n")

        await run(rig, change)
        report = await rewind(rig, overwrite=True)

        if how == "git replace":
            assert file.read_bytes() == words
        else:
            assert file.read_bytes() == b"changed\n"
            assert "could not be read from git" in str(report["unrestorable"])

    async def test_a_file_checked_out_from_a_replaced_object_comes_back(self, rig):
        """What git holds under its id is as long, and another text."""
        file = one_file(rig.work)
        git(rig.work, "replace", git(rig.work, "rev-parse", "HEAD:a.txt").strip(), written(rig.work, "blob", b"two\n"))
        file.unlink()
        git(rig.work, "checkout", "a.txt")
        later = file.stat().st_mtime + 10           # git reads a file as old as its index again, and finds it changed
        os.utime(rig.work / ".git" / "index", (later, later))
        assert file.read_bytes() == b"two\n" and not git(rig.work, "status", "--porcelain")

        await run(rig, lambda: (git(rig.work, "replace", "-d", git(rig.work, "rev-parse", "HEAD:a.txt").strip()),
                                file.write_bytes(b"changed\n")))
        await rewind(rig)

        assert file.read_bytes() == b"two\n"

    async def test_an_object_that_unpacks_to_more_than_the_file_had_is_not_read(self, rig):
        file = one_file(rig.work)
        oid = git(rig.work, "rev-parse", "HEAD:a.txt").strip()
        view = work_tree.view_of(rig.work, rig.work.parent / "scratch")
        loose(rig.work, oid).write_bytes(zlib.compress(b"blob 60000000\0" + bytes(60_000_000)))
        tracemalloc.start()
        try:
            with pytest.raises(GitRefused):
                view.blob(oid, file.stat().st_size)
            assert tracemalloc.get_traced_memory()[1] < 5_000_000
        finally:
            tracemalloc.stop()

    async def test_a_commit_written_over_hides_no_change(self, rig):
        """HEAD names the same commit, and git finds nothing changed."""
        file = one_file(rig.work)
        first = git(rig.work, "rev-parse", "HEAD").strip()

        def change():
            file.write_bytes(b"two\n")
            git(rig.work, "commit", "-qam", "second")
            second = git(rig.work, "rev-parse", "HEAD").strip()
            loose(rig.work, first).write_bytes(loose(rig.work, second).read_bytes())
            (rig.work / ".git" / git(rig.work, "symbolic-ref", "HEAD").strip()).write_text(first + "\n", encoding="ascii")

        await run(rig, change)
        await rewind(rig)

        assert file.read_bytes() == b"one\n"


class TestChangesGitIsToldNotToSee:

    @pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
    async def test_a_file_changed_and_then_hidden_comes_back(self, rig, flag):
        file = one_file(rig.work)

        await run(rig, lambda: (file.write_bytes(b"changed\n"), git(rig.work, "update-index", flag, "a.txt")))
        assert not git(rig.work, "status", "--porcelain")
        await rewind(rig)

        assert file.read_bytes() == b"one\n"

    async def test_the_files_a_sparse_checkout_takes_away_come_back(self, rig):
        (rig.work / "away").mkdir()
        (rig.work / "away" / "b.txt").write_bytes(b"two\n")
        one_file(rig.work)

        await run(rig, lambda: git(rig.work, "sparse-checkout", "set", "--no-cone", "/a.txt"))
        assert not (rig.work / "away").exists() and not git(rig.work, "status", "--porcelain")
        await rewind(rig)

        assert (rig.work / "away" / "b.txt").read_bytes() == b"two\n"


class TestRulesThatLieElsewhere:

    @pytest.mark.parametrize("rules", ["above", "above, only in the index", "only in the index", "in a folder between"])
    async def test_a_filter_an_attributes_file_out_of_the_look_sets_is_seen(self, rig, home, tmp_path, rules):
        """The agent's folder is one of the repository's; git holds another text, as long as the file's."""
        git(rig.work, "config", "--global", "filter.up.clean", UPPER)
        top = tmp_path if rules.startswith("above") else rig.work
        repository(top)
        file, said = rig.work / "a.txt", top / ".gitattributes"
        if rules == "in a folder between":          # and git has no file in that folder itself
            file, said = rig.work / "x" / "y" / "a.txt", rig.work / "x" / ".gitattributes"
            file.parent.mkdir(parents=True)
        said.write_text("*.txt filter=up\n", encoding="utf-8")
        file.write_bytes(b"plain\n")
        os.utime(file, (1_600_000_000, 1_600_000_000))
        git(top, "add", str(file), *([str(said)] if "index" in rules else []))
        git(top, "commit", "-qm", "first")
        assert git(file.parent, "show", "HEAD:./a.txt") == "PLAIN\n", "the filter did not run"
        if rules.endswith("index"):
            said.unlink()

        await run(rig, lambda: file.write_bytes(b"changed\n"))
        await rewind(rig)

        assert file.read_bytes() == b"plain\n"

    async def test_an_attributes_file_that_does_not_read_stops_no_look(self, rig, monkeypatch):
        file = one_file(rig.work)
        (rig.work / ".gitattributes").write_text("# none\n", encoding="utf-8")
        plain, refused = git_view.first_bytes, []

        def first_bytes(path, *limit):
            if path.name == ".gitattributes":
                refused.append(path)
                raise PermissionError(13, "Permission denied", str(path))
            return plain(path, *limit)

        monkeypatch.setattr(git_view, "first_bytes", first_bytes)
        await run(rig, lambda: file.write_bytes(b"changed\n"))
        await rewind(rig)

        assert refused and file.read_bytes() == b"one\n"


class TestARepositoryBelowThatTakesTooMuch:

    @pytest.fixture
    def below(self, rig) -> Path:
        one_file(rig.work)
        (rig.work / "below").mkdir()
        one_file(rig.work / "below")
        return rig.work / "below"

    @staticmethod
    async def _only_the_rest_comes_back(rig: Rig, below: Path) -> None:
        await run(rig, lambda: [(folder / "a.txt").write_bytes(b"changed\n") for folder in (rig.work, below)])
        entries = await listing(rig)
        await rewind(rig)
        assert work_tree.BROKEN_REPO in counted(entries)[0], entries
        assert [(folder / "a.txt").read_bytes() for folder in (rig.work, below)] == [b"one\n", b"changed\n"]

    async def test_its_files_do_not_count_as_new_ones(self, tmp_path):
        """More of them than a look may find stopped the recording of everything."""
        rig = await Rig(tmp_path).start(snapshot_max_files=10)
        try:
            one_file(rig.work)
            below = rig.work / "below"
            below.mkdir()
            for number in range(20):
                (below / f"f{number}.txt").touch()
            one_file(below)
            (below / ".git" / "index").write_bytes(b"no index")
            await self._only_the_rest_comes_back(rig, below)
            assert "could not tell" not in str(counted(await listing(rig)))
        finally:
            await rig.close()

    async def test_one_that_never_reads_makes_no_checkpoints_of_its_own(self, rig, below):
        """They would push the real ones out."""
        (below / ".git" / "index").write_bytes(b"no index")
        await run(rig, lambda: None)
        await run(rig, lambda: (rig.work / "a.txt").write_bytes(b"changed\n"), question="second")
        await run(rig, lambda: None, question="third")
        assert [changed([entry]) for entry in await listing(rig)] == [{"a.txt": "modified"}]

    @pytest.mark.parametrize("before", ["none", "one with no index", "a submodule that lost its repository"])
    @pytest.mark.parametrize("broken, why", [("index", work_tree.BROKEN_REPO), ("HEAD", work_tree.REMOVED_TREE)])
    async def test_one_the_call_broke_is_named_whatever_was_broken_before(self, rig, below, before, broken, why):
        if before != "none":
            (rig.work / "old").mkdir()
            one_file(rig.work / "old")
            if before == "one with no index":
                (rig.work / "old" / ".git" / "index").write_bytes(b"no index")
            else:
                git(rig.work, "add", "old")
                shutil.rmtree(rig.work / "old" / ".git", onerror=lambda delete, path, _: (os.chmod(path, 0o600), delete(path)))
                (rig.work / "old" / ".git").write_text("gitdir: gone\n", encoding="ascii")
        await run(rig, lambda: None)
        assert await listing(rig) == []

        await run(rig, lambda: ((below / "a.txt").write_bytes(b"changed\n"),
                                (below / ".git" / broken).write_bytes(b"no index") if broken == "index"
                                else (below / ".git" / broken).unlink()), question="second")

        assert why in counted(await listing(rig))[0]

    async def test_one_the_call_made_and_only_git_can_use_is_named(self, rig, below):
        """git reads the place up to the zero byte."""
        os.rename(below / ".git", rig.work.parent / "its.git")
        await run(rig, lambda: (below / ".git").write_bytes(b"gitdir: ../../its.git\0\n"))
        assert git(rig.work, "status", "--porcelain", "-uall") == "?? below/\n", "git takes it for no repository"
        assert work_tree.BROKEN_REPO in counted(await listing(rig))[0]

    async def test_a_submodule_the_call_left_broken_is_named(self, rig, below):
        """It was not checked out before."""
        git(rig.work, "add", "below")
        os.rename(below / ".git", rig.work.parent / "its.git")
        await run(rig, lambda: (below / ".git").write_text("gitdir: gone\n", encoding="ascii"))
        assert work_tree.BROKEN_REPO in counted(await listing(rig))[0]

    async def test_one_that_does_not_answer_in_time_is_left_out(self, rig, below, monkeypatch):
        plain = work_tree._run

        def slow(command, cwd, env, **more):
            if cwd == str(below) and "status" in command:
                raise subprocess.TimeoutExpired(command, 20)
            return plain(command, cwd, env, **more)

        monkeypatch.setattr(work_tree, "_run", slow)
        await self._only_the_rest_comes_back(rig, below)

    async def test_one_with_a_file_that_does_not_read_is_left_out(self, rig, below, monkeypatch):
        plain = shutil.copyfile

        def copyfile(source, *args, **kwargs):
            if below in Path(source).parents:
                raise PermissionError(13, "Permission denied", str(source))
            return plain(source, *args, **kwargs)

        monkeypatch.setattr(git_view.shutil, "copyfile", copyfile)
        await self._only_the_rest_comes_back(rig, below)

    async def test_one_with_more_settings_than_anyone_writes_is_left_out(self, rig, below, monkeypatch):
        monkeypatch.setattr(safe_git, "MOST_SETTINGS", 20_000)
        with open(below / ".git" / "config", "a", encoding="utf-8") as config:
            config.write("[many]\n" + "\tone = 1\n" * 2_000)
        await self._only_the_rest_comes_back(rig, below)

    def test_a_program_that_answers_more_than_it_may_is_stopped(self, tmp_path, monkeypatch):
        endless = [sys.executable, "-c", "import sys\nwhile True: sys.stdout.write('x' * 1000)"]
        began = time.monotonic()
        assert work_tree._run(endless, str(tmp_path), None, limit=5_000).returncode != 0
        assert time.monotonic() - began < work_tree.GIT_TIMEOUT / 2, "it was waited for"
        few = [sys.executable, "-c", "import sys; sys.stdout.write('x' * 10)"]
        assert work_tree._run(few, str(tmp_path), None, limit=10).stdout == b"x" * 10
        monkeypatch.setattr(work_tree, "kill_tree", lambda *process: None)       # it ends by itself before
        assert work_tree._run(few, str(tmp_path), None, limit=9).returncode != 0

    @pytest.mark.parametrize("limit", [None, 5_000])
    def test_one_that_does_not_end_is_stopped_with_what_it_started(self, tmp_path, monkeypatch, limit):
        """git.exe on Windows' PATH is a wrapper: the git it starts holds the pipes."""
        monkeypatch.setattr(work_tree, "GIT_TIMEOUT", 3.0)
        sleeps = "import os, pathlib, time; pathlib.Path('started').write_text(str(os.getpid())); time.sleep(60)"
        wrapper = [sys.executable, "-c", f"import subprocess, sys; subprocess.run([sys.executable, '-c', {sleeps!r}])"]
        began = time.monotonic()
        with pytest.raises(subprocess.TimeoutExpired):
            work_tree._run(wrapper, str(tmp_path), None, limit=limit)
        assert time.monotonic() - began < 30
        assert not psutil.pid_exists(int((tmp_path / "started").read_text())), "what it started runs on"

    def test_one_that_answered_and_does_not_end_is_stopped(self, tmp_path, monkeypatch):
        monkeypatch.setattr(work_tree, "GIT_TIMEOUT", 3.0)
        stays = "import os, pathlib, time; pathlib.Path('started').write_text(str(os.getpid())); os.close(1); time.sleep(60)"
        python = getattr(sys, "_base_executable", sys.executable)      # a venv's may be a wrapper that keeps the pipe
        with pytest.raises(subprocess.TimeoutExpired):
            work_tree._run([python, "-c", stays], str(tmp_path), None, limit=5_000)
        assert not psutil.pid_exists(int((tmp_path / "started").read_text()))


class TestFilesLargerThanWhatIsKept:

    async def test_one_that_changed_is_named_and_one_written_anew_is_not(self, tmp_path):
        rig = await Rig(tmp_path).start(max_file_bytes=2_000)
        try:
            one_file(rig.work)
            for name in ("same.bin", "other.bin"):
                (rig.work / name).write_bytes(b"\0" + b"x" * 5_000)
            committed(rig.work)

            def change():
                (rig.work / "same.bin").write_bytes(b"\0" + b"x" * 5_000)
                (rig.work / "other.bin").write_bytes(b"\0" + b"y" * 5_000)
                git(rig.work, "update-index", "--assume-unchanged", "same.bin")   # looked at for that

            await run(rig, change)
            entries = await listing(rig)
            report = await rewind(rig, overwrite=True)

            assert changed(entries) == {"other.bin": "modified"}
            assert "larger than 2000 bytes" in str(report["unrestorable"])
        finally:
            await rig.close()

    @pytest.mark.parametrize("ends", [b"\n", b"\r\n"], ids=["LF", "CRLF"])
    async def test_one_that_is_as_it_was_again_stops_no_rewind(self, tmp_path, ends):
        rig = await Rig(tmp_path).start(max_file_bytes=2_000)
        try:
            file, large = one_file(rig.work), (b"x" * 99 + ends) * 50
            git(rig.work, "config", "core.autocrlf", "true" if ends == b"\r\n" else "false")
            (rig.work / "large.txt").write_bytes(large)
            os.utime(rig.work / "large.txt", (1_600_000_000, 1_600_000_000))
            committed(rig.work)
            await run(rig, lambda: [(rig.work / name).write_bytes(b"changed\n") for name in ("a.txt", "large.txt")])
            await run(rig, lambda: (rig.work / "large.txt").write_bytes(large), question="second")

            report = await rewind(rig, checkpoint=1)

            assert report["status"] == REWOUND, report["text"]
            assert (file.read_bytes(), (rig.work / "large.txt").read_bytes()) == (b"one\n", large)
        finally:
            await rig.close()

    async def test_an_untouched_file_git_cannot_give_is_not_taken_for_changed(self, rig, home):
        """Mixed line endings: git holds another text, and a flag of its entry has it looked at."""
        file = one_file(rig.work)
        git(rig.work, "config", "core.autocrlf", "true")
        (rig.work / "mixed.txt").write_bytes(b"one\r\ntwo\n")
        committed(rig.work)

        await run(rig, lambda: (git(rig.work, "update-index", "--assume-unchanged", "mixed.txt"),
                                file.write_bytes(b"changed\n")))
        entries = await listing(rig)
        report = await rewind(rig)

        assert changed(entries) == {"a.txt": "modified"}
        assert report["status"] == REWOUND and file.read_bytes() == b"one\n"

    async def test_one_whose_size_and_time_were_put_back_is_named(self, rig, home):
        """git lists it and cannot give what it held: nobody knows whether it changed."""
        one_file(rig.work)
        git(rig.work, "config", "core.autocrlf", "true")
        mixed = rig.work / "mixed.txt"
        mixed.write_bytes(b"one\r\ntwo\n")
        committed(rig.work)
        info = mixed.stat()

        def change():
            mixed.write_bytes(b"ONE\r\nTWO\n")
            os.utime(mixed, ns=(info.st_atime_ns, info.st_mtime_ns))
            git(rig.work, "update-index", "--assume-unchanged", "mixed.txt")

        await run(rig, change)
        assert snapshot.UNTOLD in counted(await listing(rig))[0]
        await run(rig, lambda: None, question="second")
        assert len(await listing(rig)) == 1, "it is named once, not by every call"


@pytest.mark.parametrize("stored, size, form", [
    (b"a\nb\n", 4, b"a\nb\n"), (b"a\nb\n", 6, b"a\r\nb\r\n"), (b"ab", 2, b"ab"),
    (b"a\nb\n", 5, None),            # one of the two lines had a CR
    (b"a\r\nb\n", 6, None),          # a\r\nb\r\n, or a\r\r\nb\n
    (b"a\r\nb\n", 7, b"a\r\r\nb\r\n"),
    (b"a\nb\n", None, None), (b"", 0, b"")])
def test_the_size_tells_the_line_endings_or_nothing(stored, size, form):
    if form is None:
        with pytest.raises(GitRefused):
            git_view.as_it_was(stored, size)
    else:
        assert git_view.as_it_was(stored, size) == form


@pytest.mark.parametrize("held, size", [(b"other\n", 6), (b"one\ntwo\n", 9), (b"one\ntwo\n", 7)],
                         ids=["another object", "mixed line endings", "shorter"])
def test_no_digest_is_told_of_a_file_git_holds_otherwise(tmp_path, held, size):
    work = tmp_path / "work"
    work.mkdir()
    one_file(work, b"three\n")
    view = work_tree.view_of(work, tmp_path / "scratch")
    oid = written(work, "blob", held)
    assert view.digest(oid, len(held)) == hashlib.sha256(held).hexdigest()
    if size == len(held):
        its = git(work, "rev-parse", "HEAD:a.txt").strip()
        shutil.copyfile(loose(work, oid), loose(work, its))
        oid = its
    with pytest.raises(GitRefused):
        view.digest(oid, size)


def test_a_look_goes_on_without_the_systems_attributes(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    one_file(work)
    view = work_tree.view_of(work, tmp_path / "scratch")

    def late(run):
        raise subprocess.TimeoutExpired("git", 20)

    monkeypatch.setattr(git_view, "_systems_attributes", late)
    assert view.written_otherwise([b"a.txt"]) == set()


def test_an_ignored_folder_says_nothing_of_the_same_name_in_capitals():
    """Two folders where case counts: the files git tracks in the one are known. A new file may be in either."""
    repo = work_tree.Repo(Path("x"), None, ignored={os.path.join("x", "build", ""): (0, 0)})
    ignored, tracked = os.path.join("x", "build", "a"), os.path.join("x", "Build", "a")
    assert [repo.says_nothing_of(key) for key in (ignored, tracked)] == [True, False]
    assert [repo.not_looked_at(key) for key in (ignored, tracked)] == [True, True]


def test_the_systems_attributes_are_asked_for_again_after_a_failure(tmp_path):
    asked = []

    def answers(command, cwd, env):
        asked.append(command)
        if len(asked) == 1:
            raise subprocess.TimeoutExpired(command, 20)
        return subprocess.CompletedProcess(command, 0, os.fsencode(tmp_path / "attributes") + b"\n", b"")

    with pytest.raises(subprocess.TimeoutExpired):
        git_view._systems_attributes(answers)
    assert [git_view._systems_attributes(answers) for _ in range(2)] == [tmp_path / "attributes"] * 2
    assert len(asked) == 2


def test_a_name_lies_in_a_place_by_its_parts():
    held = frozenset([os.path.join("x", "build"), os.path.join("x", "a.env")])
    inside = [work_tree._lies_in(os.path.join(*parts), held) for parts in (("x", "build", "a", "b"), ("x", "a.env"))]
    beside = [work_tree._lies_in(os.path.join(*parts), held) for parts in (("x", "building"), ("x",), ("y", "build"))]
    assert all(inside) and not any(beside)

