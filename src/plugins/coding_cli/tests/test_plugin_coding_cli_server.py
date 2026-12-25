"""The server against a fake Claude Code that replays the measured stream.

Real are the git repository, the worktree, the detached process and the files
it streams into; only the CLI is replaced (fake_claude.py). What these pin
down is the plugin's side: what it starts, what it refuses, what a run leaves.
"""
import asyncio
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import pytest

from agent_system.config.models import (AgentSystemConfig, MCPAuthConfig, MCPServersConfig, RemoteMCPConfig,
                                         ToolConfig, ToolServerConfig)
from agent_system.core.session_presence import alive
from agent_system.core.session_presence import wake as wake_module
from plugins.coding_cli import cli_claude, cli_quota, cli_stream, git_worktree
from plugins.coding_cli import run as cli
from plugins.coding_cli import server as server_module
from plugins.coding_cli import constants as constants_module
from plugins.coding_cli import ending as ending_module
from plugins.coding_cli import files as files_module
from plugins.coding_cli import request as request_module
from plugins.coding_cli.server import CodingCliServer

FAKE = Path(__file__).resolve().parent / "fake_claude.py"
# The root conftest ends what a test session leaves running by this variable.
TEST_SESSION_MARKER = "AGENT_SYSTEM_TEST_SESSION"


class Status:
    def __init__(self):
        self.progress_lines, self.closing = [], []

    async def progress(self, message, meta=None):
        self.progress_lines.append(message)

    async def end(self, message, meta=None):
        self.closing.append(("end", message))

    async def error(self, message, meta=None):
        self.closing.append(("error", message))


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout


@pytest.fixture(scope="module", autouse=True)
def plain_git(tmp_path_factory):
    """Git reads no global or system config: a git-lfs filter there made
    every checkout of a worktree take five seconds."""
    empty = tmp_path_factory.mktemp("git") / "gitconfig"
    empty.write_text("", encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GIT_CONFIG_GLOBAL", str(empty))
        patch.setenv("GIT_CONFIG_NOSYSTEM", "1")
        yield


@pytest.fixture(autouse=True)
def data_root(tmp_path, monkeypatch):
    """Runs, streams and worktrees never reach data/coding_cli."""
    monkeypatch.setattr(constants_module, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(constants_module, "POLL_S", 0.05)
    return tmp_path / "data"


@pytest.fixture(scope="module")
def repo(tmp_path_factory, plain_git):
    """One repository for the module: every run works on a branch of its own."""
    path = tmp_path_factory.mktemp("repo")
    git(path, "init", "-q")
    git(path, "config", "user.name", "test")
    git(path, "config", "user.email", "test@example.com")
    (path / "config").mkdir()
    (path / "config" / "secrets.env").write_text("SECRET=1\n", encoding="utf-8")
    (path / "a.txt").write_text("a\n", encoding="utf-8")
    (path / "CLAUDE.md").write_text("# rules\n", encoding="utf-8")
    git(path, "add", ".")
    git(path, "commit", "-q", "-m", "init")
    return path


@pytest.fixture
def own_repo(repo, tmp_path):
    """A copy of the repository for a test that spoils its config."""
    return Path(shutil.copytree(repo, tmp_path / "own"))


@pytest.fixture
def log(tmp_path, monkeypatch):
    path = tmp_path / "fake_log.json"
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(path))
    return lambda: json.loads(path.read_text(encoding="utf-8"))


def make_server(repo, system=None, name="coding_cli", **config):
    cfg = ToolServerConfig()
    cfg.workdirs = {"repo": {"path": str(repo), "exclude": ["config/secrets.env"]}}
    cfg.allowed_users = ["admin"]
    # The run gets an allowlisted environment; without the test session's
    # marker the root conftest would never reap a run a test leaves behind.
    cfg.pass_env = ["FAKE_CLAUDE_LOG", TEST_SESSION_MARKER]
    cfg.wait_s = 30
    for key, value in config.items():
        setattr(cfg, key, value)
    server = CodingCliServer(name, system or AgentSystemConfig(), cfg)
    server.command = [sys.executable, str(FAKE)]
    return server


def test_a_single_name_without_brackets_is_one_user(tmp_path):
    """`allowed_users: admin` became the letters a, d, m, i, n."""
    assert make_server(tmp_path, allowed_users="admin").allowed_users == {"admin"}


async def test_a_single_command_without_brackets_is_one_command(repo, log):
    """Read letter by letter, ``pytest *`` allows ``*``: every command."""
    server = make_server(repo, allowed_commands="pytest *", pass_env="FAKE_CLAUDE_LOG")
    await call(server, "run_task", task="test it")
    argv = log()["argv"]
    assert argv[argv.index("--allowedTools") + 1] == f"{cli_claude.shell_tool()}(pytest *)"


@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root writes a read-only file all the same")
def test_an_instance_says_when_claude_code_could_not_renew_its_login(tmp_path, monkeypatch, caplog):
    """A login file Claude Code may not write holds until its token expires, then every run fails: said at the start,
    for the instance's own CLAUDE_CONFIG_DIR too -- and not for agy, nor where a long-lived token needs no renewal."""
    home = tmp_path / "home"
    (home / ".claude").mkdir(parents=True)
    login = home / ".claude.json"
    login.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)

    def warned(**config):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="plugins.coding_cli.server"):
            make_server(tmp_path, **config)
        return [r.getMessage() for r in caplog.records if "cannot write its login" in r.getMessage()]

    assert warned() == []
    login.chmod(0o444)  # read-only, as a service unit's ProtectHome makes it
    try:
        assert str(login) in warned()[0]
        assert warned(cli="antigravity") == []
        assert warned(env={"CLAUDE_CODE_OAUTH_TOKEN": "t"}) == []
        own = tmp_path / "own"
        own.mkdir()
        assert warned(env={"CLAUDE_CONFIG_DIR": str(own)}) == [], "the instance's own folder is the one it writes"
    finally:
        login.chmod(0o644)


def test_no_home_to_be_found_keeps_the_instance_starting(tmp_path, monkeypatch):
    def nowhere(cls):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.delenv("USERPROFILE", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(nowhere))
    assert cli_claude.claude_login_unwritable({}) == []
    make_server(tmp_path)  # builds, the warning is left out


async def call(server, tool, user="admin", session="s1", **params):
    status = Status()
    result = await getattr(server, tool)({**params, "_status": status, "_user_id": user, "_session_id": session})
    assert len(status.closing) == 1, status.closing
    return result, status


async def ended(server, run_id, timeout=20):
    monitor = server._monitors.get(run_id)
    if monitor is not None:
        await asyncio.wait_for(asyncio.shield(monitor), timeout)
    if server._rings:
        await asyncio.wait_for(asyncio.gather(*server._rings.values()), timeout)


async def gone(pid):
    for _ in range(100):
        if not alive(pid):
            return
        await asyncio.sleep(0.1)
    raise AssertionError(f"process {pid} still alive")


def ring_recorder(monkeypatch):
    """wake_session as a recorder; every session may be woken."""
    rings = []

    async def wake(system_config, session_id, user_id, what="", still_needed=None):
        rings.append((session_id, user_id, still_needed))
        return "woke_session"

    monkeypatch.setattr(ending_module, "wake_blocked", lambda *a, **k: "")
    monkeypatch.setattr(ending_module, "wake_session", wake)
    return rings


async def unwatched(repo, task, max_run_s=None, **config):
    """A run whose starting process is gone (an API restart): started, its
    watch stopped, the process left to itself."""
    first = make_server(repo, wait_s=0.2, **config)
    if max_run_s is not None:
        first.max_run_s = max_run_s
    started, _ = await call(first, "run_task", task=task)
    await first.stop_plugin()
    return first._load(started["run_id"])


async def test_an_ended_run_read_by_one_instance_is_not_read_by_the_next(repo):
    """Every instance sweeps the same folder; each reading every ended record for itself was that many times the
    work, in a process with twenty of them."""
    first = make_server(repo)
    ended, _ = await call(first, "run_task", task="WRITE b.txt hello")
    assert first._unended() == [] and first._load(ended["run_id"])["state"] == "done", "fixture: the run did not end"
    second = make_server(repo)
    reads = []
    load = second._load
    second._load = lambda run_id: reads.append(run_id) or load(run_id)

    assert second._unended() == []
    assert reads == [], f"the second instance read the ended record again: {reads}"


def test_callers_arriving_together_share_one_listing_made_after_they_came(tmp_path, monkeypatch):
    """Twenty instances sweep on the same beat: they share a listing -- but never one that began before they came.
    run_task counts the runs going right after the previous start saved its record: a listing already under way
    would leave that record out, and max_parallel with it."""
    (tmp_path / "abc.json").write_text("{}", encoding="utf-8")
    listed = []
    gate = threading.Event()
    real = os.listdir

    def slow_listdir(folder):
        names = real(folder)              # what this listing saw, before it was held up
        listed.append(names)
        if len(listed) == 1:
            gate.wait(5)
        return names

    monkeypatch.setattr(server_module.os, "listdir", slow_listdir)
    first = []
    early = threading.Thread(target=lambda: first.append(files_module._run_folder_listing(tmp_path)))
    early.start()
    deadline = time.time() + 5
    while not listed and time.time() < deadline:
        time.sleep(0.01)
    assert listed, "fixture: the first listing never started"
    (tmp_path / "new.json").write_text("{}", encoding="utf-8")   # saved before the next callers come
    later = []
    callers = [threading.Thread(target=lambda: later.append(files_module._run_folder_listing(tmp_path)))
               for _ in range(4)]
    for caller in callers:
        caller.start()
    time.sleep(0.2)                       # all four are waiting by now
    gate.set()
    for thread in (early, *callers):
        thread.join(5)

    assert first[0].records == {"abc.json"}
    assert [listing.records for listing in later] == [{"abc.json", "new.json"}] * 4, (
        "a caller got a listing that began before it came, without the record saved before it")
    assert len(listed) == 2, f"{len(listed)} listings for four callers arriving together"


async def test_a_run_leaves_its_changes_committed_on_its_branch(repo):
    server = make_server(repo)
    head = git(repo, "rev-parse", "HEAD")
    result, status = await call(server, "run_task", task="WRITE b.txt hello")
    assert result["state"] == "done", result
    assert git(repo, "show", f"{result['branch']}:b.txt") == "hello"
    assert "A\tb.txt" in result["changes"]["content"] and result["commit"]
    assert git(repo, "rev-parse", "HEAD") == head and not (repo / "b.txt").exists()
    assert result["result"] == {"untrusted": True, "content": "did: WRITE b.txt hello"}
    assert result["denials"] == {"untrusted": True, "content": ["Write /elsewhere/outside.txt"]} and result["abo"]["five_hour"] == 0.34
    assert status.closing[0][0] == "end" and "1 file(s)" in status.closing[0][1]


async def test_the_diff_next_names_works_from_another_directory(repo, tmp_path):
    """The caller's shell starts where the person did, not in the run's
    repository: a bare `git diff base..branch` there names an unknown branch."""
    import shlex
    import subprocess
    server = make_server(repo)
    result, _ = await call(server, "run_task", task="WRITE b.txt hello")
    command = result["next"].split("-- ", 1)[1].removesuffix(" shows it")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    shown = subprocess.run(shlex.split(command), cwd=elsewhere, capture_output=True, text=True)

    assert shown.returncode == 0, shown.stderr
    assert "+hello" in shown.stdout


async def test_an_excluded_file_is_neither_readable_nor_deleted_on_the_branch(repo):
    server = make_server(repo)
    result, _ = await call(server, "run_task", task="WRITE b.txt hello")
    assert not (Path(result["worktree"]) / "config" / "secrets.env").exists()
    assert git(repo, "ls-tree", "--name-only", result["branch"], "config/secrets.env").strip() == "config/secrets.env"
    assert not any("secrets" in line for line in result["changes"]["content"])
    assert result["hidden"] == ["config/secrets.env"]


def fresh_repo(path):
    path.mkdir()
    git(path, "init", "-q")
    git(path, "config", "user.name", "test")
    git(path, "config", "user.email", "test@example.com")
    (path / "a.txt").write_text("a\n", encoding="utf-8")
    git(path, "add", ".")
    git(path, "commit", "-q", "-m", "init")
    return path


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])  # as the loader reads it: a BOM, PowerShell
def test_every_file_holding_an_excluded_secret_is_hidden_too(tmp_path, encoding):
    """A key copied into a doc or a test: the exclude alone would leave it readable."""
    repo = fresh_repo(tmp_path / "repo")
    (repo / "config").mkdir()
    (repo / "config" / "secrets.env").write_text('API_KEY="k3y-value-123"\nSHORT=abc\n', encoding=encoding)
    (repo / "config" / "config.yaml").write_text(
        "auth:\n  secret_key: jwt-signing-key-42\n  expire_minutes: 12345678\n  title: public-name-value\n"
        "env:\n  GITHUB_PAT: ghp-value-0123\n  tokens_of_the_bot: bot-value-0123\n",
        encoding="utf-8")
    (repo / "docs").mkdir()
    (repo / "docs" / "review.md").write_text("the key was k3y-value-123\n", encoding="utf-8")
    (repo / "check.py").write_text("KEY = 'jwt-signing-key-42'\n", encoding="utf-8")
    (repo / "docs" / "pat.md").write_text("ghp-value-0123\n", encoding="utf-8")
    (repo / "docs" / "bot.md").write_text("bot-value-0123\n", encoding="utf-8")   # a name that only holds a word
    (repo / "plain.md").write_text("public-name-value abc 12345678\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "leaks")
    worktree = tmp_path / "wt"
    made = git_worktree.make_worktree(repo, worktree, "b1", ["config/secrets.env", "config/config.yaml"])
    assert made.hidden == ["check.py", "config/config.yaml", "config/secrets.env", "docs/bot.md", "docs/pat.md",
                           "docs/review.md"]
    assert not any((worktree / rel).exists() for rel in made.hidden) and (worktree / "plain.md").exists()
    assert git(worktree, "status", "--porcelain") == ""


def test_a_key_rotated_by_a_second_line_is_hidden_too(tmp_path):
    """The loader takes a name's first line; wherever the last line wins (python-dotenv, compose) the new key is
    the live one."""
    repo = fresh_repo(tmp_path / "repo")
    (repo / "config").mkdir()
    (repo / "config" / "secrets.env").write_text(
        "API_KEY=old-key-value-1\nAPI_KEY=new-key-value-2\nOTHER_KEY='\"quoted-twice-3\"'\n", encoding="utf-8")
    (repo / "notes.md").write_text("the live one: new-key-value-2\n", encoding="utf-8")
    (repo / "quoted.md").write_text("pasted bare: quoted-twice-3\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "rotated")

    made = git_worktree.make_worktree(repo, tmp_path / "wt", "b1", ["config/secrets.env"])

    assert made.hidden == ["config/secrets.env", "notes.md", "quoted.md"]


def test_a_folder_or_a_pattern_hides_every_file_under_it(tmp_path):
    """An exclude is a git pathspec: a folder or a glob takes all it matches, nested too -- and no
    neighbour whose name only begins the same."""
    repo = fresh_repo(tmp_path / "repo")
    for rel in ("src/vendor_x/a.py", "src/vendor_x/deep/b.py", "notes/drafts/c.md", "src/vendor/d.py",
                "notes/e.md"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("x\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "tree")
    worktree = tmp_path / "wt"

    made = git_worktree.make_worktree(repo, worktree, "b1", ["src/vendor_*", "notes/drafts"])

    assert made.hidden == ["notes/drafts/c.md", "src/vendor_x/a.py", "src/vendor_x/deep/b.py"]
    assert not any(worktree.joinpath(rel).exists() for rel in made.hidden)
    assert (worktree / "src/vendor/d.py").exists() and (worktree / "notes/e.md").exists()
    assert git(worktree, "status", "--porcelain") == "", "a hidden file reads as deleted"


def _link_folder(link: Path, target: Path) -> None:
    """A directory link without admin rights: a junction on Windows, a symlink elsewhere."""
    if sys.platform == "win32":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_a_worktree_git_refuses_goes_also_when_its_folder_is_named_through_a_link(tmp_path):
    """git writes the worktree's gitdir resolved; the data folder may be named through a link. Locked by
    an add that was killed, its .git file taken by a remove that ran out of time: git refuses the rest."""
    repo = fresh_repo(tmp_path / "repo")
    (tmp_path / "real").mkdir()
    try:
        _link_folder(tmp_path / "linked", tmp_path / "real")
    except OSError as exc:
        pytest.skip(f"this file system makes no directory link: {exc}")
    worktree = tmp_path / "linked" / "run1"
    git(repo, "worktree", "add", "-q", "-b", "coding_cli/run1", str(worktree))
    git(repo, "worktree", "lock", "--reason", "initializing", str(worktree))
    (worktree / ".git").unlink()
    gitdir = (repo / ".git" / "worktrees" / "run1" / "gitdir").read_text(encoding="utf-8")
    assert "linked" not in gitdir, f"fixture: git kept the link in the gitdir ({gitdir!r}) -- nothing to resolve"

    git_worktree.remove_worktree(repo, worktree, "coding_cli/run1")

    assert git(repo, "branch", "--list", "coding_cli/*").strip() == ""
    assert git(repo, "worktree", "list", "--porcelain").count("worktree ") == 1
    assert not (tmp_path / "real" / "run1").exists()


async def test_a_rewritten_git_file_does_not_move_the_commit(repo):
    """The .git file in the worktree is the run's to rewrite: the plugin's git
    keeps to the git directory it was made with."""
    server = make_server(repo)
    result, _ = await call(server, "run_task", task="WRITE b.txt hello\nWRITE .git gitdir: elsewhere")
    assert result["state"] == "done" and result["commit"], result.get("note")
    assert git(repo, "show", f"{result['branch']}:b.txt") == "hello"


async def test_a_seeded_folder_is_in_the_runs_worktree_and_stays_out_of_its_commit(tmp_path):
    """Files a caller hands the run: untracked in the repo, so a fresh worktree would not have them."""
    repo = fresh_repo(tmp_path / "repo")
    (repo / ".seed").mkdir()
    (repo / ".seed" / "shot.png").write_bytes(b"\x89PNG")
    (repo / ".git" / "info").mkdir(exist_ok=True)
    with (repo / ".git" / "info" / "exclude").open("a", encoding="utf-8") as exclude:
        exclude.write("\n/.seed/\n")
    server = make_server(repo)
    server.workdirs["repo"]["seed"] = [".seed"]
    result, _ = await call(server, "run_task", task="WRITE b.txt hello")
    assert result["state"] == "done" and result["commit"], result.get("note")
    assert (Path(result["worktree"]) / ".seed" / "shot.png").read_bytes() == b"\x89PNG"
    assert git(repo, "diff", "--name-only", f"{result['commit']}~1", result["commit"]).split() == ["b.txt"]


def test_a_seed_outside_the_repository_is_refused(tmp_path):
    with pytest.raises(ValueError, match="inside the repository"):
        git_worktree.seed_worktree(tmp_path / "repo", tmp_path / "wt", ["../elsewhere"])
    with pytest.raises(ValueError, match="inside the repository"):
        git_worktree.seed_worktree(tmp_path / "repo", tmp_path / "wt", [str(tmp_path / "elsewhere")])


def test_a_seed_folder_the_repository_does_not_have_is_skipped(tmp_path):
    """A caller with no files to hand over may name the folder all the same."""
    (tmp_path / "repo").mkdir()
    (tmp_path / "wt").mkdir()
    git_worktree.seed_worktree(tmp_path / "repo", tmp_path / "wt", [".seed"])
    assert not (tmp_path / "wt" / ".seed").exists()


async def test_no_hook_runs_when_the_plugin_commits(tmp_path):
    """A hook would run a program in ScarabHive's process, with its keys."""
    repo = fresh_repo(tmp_path / "repo")
    hooks, marker = tmp_path / "hooks", tmp_path / "hook_ran"
    hooks.mkdir()
    hook = hooks / "pre-commit"
    hook.write_text(f"#!/bin/sh\necho ran > '{marker.as_posix()}'\n", encoding="utf-8", newline="\n")
    os.chmod(hook, 0o755)
    git(repo, "config", "core.hooksPath", str(hooks))
    (repo / "c.txt").write_text("c\n", encoding="utf-8")
    git(repo, "add", "c.txt")
    git(repo, "commit", "-q", "-m", "the hook runs here")
    assert marker.exists()
    marker.unlink()
    result, _ = await call(make_server(repo), "run_task", task="WRITE b.txt hello")
    assert result["commit"] and not marker.exists()


async def test_the_command_line_locks_claude_code_down(repo, log):
    server = make_server(repo)
    await call(server, "run_task", task="WRITE b.txt x")
    argv = log()["argv"]
    assert {"--restricted", "--strict-mcp-config", "-p"} <= set(argv)
    assert argv[argv.index("--tools") + 1] == "Read,Edit,Write,Glob,Grep"
    assert argv[argv.index("--permission-mode") + 1] == "acceptEdits"
    assert "--allowedTools" not in argv and "--resume" not in argv
    assert json.loads(Path(argv[argv.index("--mcp-config") + 1]).read_text()) == {"mcpServers": {}}
    assert Path(argv[argv.index("--append-system-prompt-file") + 1]).name == "CLAUDE.md"
    assert log()["task"] == "WRITE b.txt x" and "WRITE" not in " ".join(argv) and "--json-schema" not in argv


@pytest.mark.parametrize("effort, passed", [("medium", "medium"), ("", None), ("fast", None)])
async def test_an_instance_names_claude_code_s_effort(repo, log, caplog, effort, passed):
    """--restricted leaves the user's settings unread, their effortLevel too: the instance names its own."""
    server = make_server(repo, effort=effort)
    await call(server, "run_task", task="WRITE b.txt x")
    argv = log()["argv"]
    assert (argv[argv.index("--effort") + 1] if "--effort" in argv else None) == passed, argv
    assert ("is none of low, medium" in caplog.text) == (effort == "fast"), caplog.text


async def test_plan_mode_only_reads(repo, log):
    server = make_server(repo, allowed_commands=["pytest:*"])
    result, _ = await call(server, "run_task", task="look", mode="plan")
    argv = log()["argv"]
    assert argv[argv.index("--tools") + 1] == "Read,Glob,Grep"
    assert argv[argv.index("--permission-mode") + 1] == "plan" and "--allowedTools" not in argv
    assert result["state"] == "done" and result["commit"] is None


@pytest.mark.parametrize("mode", ["edit", "plan"])
async def test_a_web_workdir_searches_and_reads_the_web_and_no_other_does(repo, log, mode):
    """Research and fact checks on the subscription (a caller's engine on Claude Code): Claude Code's
    own search and page reader, named and approved -- headless, a tool nobody approved is refused."""
    server = make_server(repo, workdirs={"web": {"path": str(repo), "web": True}, "repo": {"path": str(repo)},
                                         "said": {"path": str(repo), "web": "yes"}}, allowed_commands=["pytest:*"])
    assert {w: d["web"] for w, d in server.workdirs.items()} == {"web": True, "repo": False, "said": False}
    await call(server, "run_task", task="look", workdir="web", mode=mode)
    argv = log()["argv"]
    # never the shell: a page can steer the model, and a file it wrote and an allowed command would run it
    assert argv[argv.index("--tools") + 1].split(",")[-2:] == ["WebSearch", "WebFetch"], argv
    assert argv[argv.index("--allowedTools") + 1:argv.index("--disallowedTools")] == ["WebSearch", "WebFetch"], argv
    assert argv[argv.index("--disallowedTools") + 1:argv.index("--tools")] == cli_claude.secret_rules(), argv
    await call(server, "run_task", task="look", workdir="repo", mode=mode)
    argv = log()["argv"]
    assert "Web" not in argv[argv.index("--tools") + 1] and "WebSearch" not in argv, argv


@pytest.mark.parametrize("setting, shell", [(True, True), ("yes", False), (None, False)])
async def test_a_web_workdir_keeps_the_shell_only_where_the_operator_says_so(repo, log, setting, shell):
    """A run may look things up and run its tests: web_with_shell is the operator's yes to a page
    possibly steering what the allowed commands run -- only a real true, and only in edit mode."""
    more = {} if setting is None else {"web_with_shell": setting}
    server = make_server(repo, workdirs={"web": {"path": str(repo), "web": True}}, allowed_commands=["pytest:*"],
                         **more)
    await call(server, "run_task", task="look", workdir="web", mode="edit")
    argv = log()["argv"]
    tools = argv[argv.index("--tools") + 1].split(",")
    assert ("WebSearch" in tools, (cli_claude.shell_tool() in tools)) == (True, shell), argv
    assert (f"{cli_claude.shell_tool()}(pytest:*)" in argv) is shell, argv
    await call(server, "run_task", task="look", workdir="web", mode="plan")
    assert cli_claude.shell_tool() not in log()["argv"][log()["argv"].index("--tools") + 1].split(","), "plan: never"


async def test_a_missing_workdir_in_the_data_directory_is_created_and_runs(tmp_path, monkeypatch, log):
    """A data directory of its own (an eval's, data: fresh) starts without the scratch repositories a run as an LLM
    works in: the instance makes one -- empty, one commit to branch from -- and a run goes."""
    from agent_system.paths import DATA_DIR_ENV
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path / "d"))
    scratch = tmp_path / "d" / "story_code"
    server = make_server(scratch, workdirs={"text": {"path": str(scratch)}})
    assert list(server.workdirs) == ["text"], "the workdir was not made"
    assert git(scratch, "rev-list", "--count", "HEAD").strip() == "1" and not git(scratch, "ls-files").strip()
    result, _ = await call(server, "run_task", task="look", workdir="text", mode="plan")
    assert result["state"] == "done", result


def test_a_workdir_is_made_only_where_nothing_is(tmp_path, monkeypatch, caplog):
    """A folder that is there, repository or not, is someone's; a path outside the data directory is a repository
    the operator names -- both skipped as before, nothing written."""
    from agent_system.paths import DATA_DIR_ENV
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path / "d"))
    there = tmp_path / "d" / "notes"
    there.mkdir(parents=True)
    (there / "keep.txt").write_text("x", encoding="utf-8")
    outside = tmp_path / "elsewhere" / "repo"
    server = make_server(tmp_path, workdirs={"there": {"path": str(there)}, "outside": {"path": str(outside)}})
    assert server.workdirs == {} and caplog.text.count("a git repository are needed") == 2, caplog.text
    assert "could not be created" not in caplog.text, "a folder that is there was tried"
    assert not (there / ".git").exists() and sorted(p.name for p in there.iterdir()) == ["keep.txt"]
    assert not outside.exists()


def test_making_a_workdir_runs_none_of_the_operators_git(tmp_path, monkeypatch):
    """The operator's git config may hold hooks (core.hooksPath, a template's) and signing: the hooks would run
    programs in this process, with its keys, and signing fails without a key -- the workdir is made all the same,
    and no hook ran."""
    from agent_system.paths import DATA_DIR_ENV
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path / "d"))
    marker, hooks, template = tmp_path / "hook_ran", tmp_path / "hooks", tmp_path / "template"
    for folder in (hooks, template / "hooks"):
        folder.mkdir(parents=True)
        for name in ("pre-commit", "post-commit"):
            hook = folder / name
            hook.write_text(f"#!/bin/sh\necho ran > '{marker.as_posix()}'\n", encoding="utf-8", newline="\n")
            os.chmod(hook, 0o755)
    config = tmp_path / "gitconfig"
    config.write_text(f"[core]\n\thooksPath = {hooks.as_posix()}\n\tfsmonitor = {(hooks / 'pre-commit').as_posix()}\n"
                      f"[init]\n\ttemplateDir = {template.as_posix()}\n"
                      "[commit]\n\tgpgsign = true\n[gpg]\n\tprogram = no-such-gpg\n", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    scratch = tmp_path / "d" / "story_code"
    server = make_server(scratch, workdirs={"text": {"path": str(scratch)}})
    assert list(server.workdirs) == ["text"] and not marker.exists()
    assert not (scratch / ".git" / "hooks").exists(), "the template's hooks were copied in"


def test_a_workdir_another_process_is_making_is_never_seen_half_made(tmp_path, monkeypatch, caplog):
    """The API and the worker start together and both make a new workdir: neither may find it without its commit
    (the folder made, git init not done), or it skips the workdir until its next start and every run on it fails.
    The one that comes second takes its own away and registers the other's."""
    from agent_system.paths import DATA_DIR_ENV
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path / "d"))
    scratch = tmp_path / "d" / "story_code"
    real = files_module.run_bounded
    seen, other = [], []

    def other_process_meanwhile(argv, **kwargs):
        if other:       # the other process's own git calls
            return real(argv, **kwargs)
        # Between this process's steps the other one is halfway: the path, if there, has to be whole already.
        seen.append(not scratch.exists() or (scratch / ".git" / "HEAD").exists() and bool(
            real(["git", "-C", str(scratch), "rev-list", "--all"], timeout=30).stdout.strip()))
        if "init" in argv:
            other.append(1)
            server_module._scratch_repo(scratch)     # the other process makes it first, all of it
            other.clear()
        return real(argv, **kwargs)
    monkeypatch.setattr(files_module, "run_bounded", other_process_meanwhile)
    server = make_server(scratch, workdirs={"text": {"path": str(scratch)}})
    assert all(seen) and list(server.workdirs) == ["text"], caplog.text
    assert git(scratch, "rev-list", "--count", "HEAD").strip() == "1"
    assert git(scratch, "log", "-1", "--format=%s").strip() == "story_code"
    assert [p.name for p in scratch.parent.iterdir()] == ["story_code"], "the one made second is taken away"


def test_a_workdir_whose_folder_cannot_be_made_is_skipped_alone(tmp_path, monkeypatch, caplog, repo):
    """A parent that is a file (or no right to write there): that workdir is skipped, the instance starts with the
    others -- not a start that fails whole."""
    from agent_system.paths import DATA_DIR_ENV
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path / "d"))
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "blocked").write_text("a file", encoding="utf-8")
    server = make_server(repo, workdirs={"bad": {"path": str(tmp_path / "d" / "blocked" / "story_code")},
                                         "repo": {"path": str(repo)}})
    assert list(server.workdirs) == ["repo"] and "could not be created" in caplog.text, caplog.text


def test_a_rename_windows_refuses_for_a_moment_is_tried_again(tmp_path, monkeypatch):
    """Windows refuses to move a folder while a process holds a file in it (a scanner reading the new objects): the
    workdir is made all the same, not skipped until the next start."""
    from agent_system.paths import DATA_DIR_ENV
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path / "d"))
    scratch, real, refused = tmp_path / "d" / "story_code", Path.rename, []

    def held_once(self, target):
        if not refused:
            refused.append(self)
            raise PermissionError(5, "in use", str(self))
        return real(self, target)
    monkeypatch.setattr(Path, "rename", held_once)
    server = make_server(scratch, workdirs={"text": {"path": str(scratch)}})
    assert refused and list(server.workdirs) == ["text"]
    assert [p.name for p in scratch.parent.iterdir()] == ["story_code"]


def test_a_workdir_that_could_not_be_made_is_skipped_and_gone(tmp_path, monkeypatch, caplog):
    """The commit fails after git wrote its objects (read-only on Windows): the folder goes again and the workdir is
    skipped -- not registered half made, every run on it failing at the worktree."""
    from agent_system.paths import DATA_DIR_ENV
    monkeypatch.setenv(DATA_DIR_ENV, str(tmp_path / "d"))
    real = files_module.run_bounded

    def failing_commit(argv, **kwargs):
        done = real(argv, **kwargs)
        if "commit" in argv:
            made = Path(argv[argv.index("-C") + 1])
            assert list((made / ".git" / "objects").rglob("*")), "fixture: the commit wrote no object"
            raise subprocess.CalledProcessError(1, argv)
        return done
    monkeypatch.setattr(files_module, "run_bounded", failing_commit)
    scratch = tmp_path / "d" / "story_code"
    server = make_server(scratch, workdirs={"text": {"path": str(scratch)}})
    assert server.workdirs == {} and "could not be created" in caplog.text, caplog.text
    assert list(scratch.parent.iterdir()) == [], "the half-made folder was left"

    # A folder that cannot be taken away again (a process holding a file in it) is left beside it, its .git there:
    # the workdir is still no workdir, and the path stays free for the next start.
    def stuck(path, **kwargs):
        raise PermissionError(13, "in use", str(path))
    monkeypatch.setattr(files_module.shutil, "rmtree", stuck)
    server = make_server(scratch, workdirs={"text": {"path": str(scratch)}})
    left = [p for p in scratch.parent.iterdir() if p.name.startswith(".story_code.")]
    assert left and (left[0] / ".git").exists(), "fixture: nothing was left behind"
    assert server.workdirs == {} and "left half made" in caplog.text and not scratch.exists(), caplog.text


def test_a_web_workdir_with_mcp_servers_is_skipped(repo, caplog):
    """A page the run reads could steer the servers' tools, with their tokens."""
    servers = {"remote_mcp": RemoteMCPConfig(url="http://mcp.example:8768/mcp", enabled=True)}
    system = AgentSystemConfig(external_servers=MCPServersConfig(remote_servers=servers))
    server = make_server(repo, system, workdirs={"both": {"path": str(repo), "web": True, "mcp_servers": ["remote_mcp"]},
                                                 "web": {"path": str(repo), "web": True}})
    assert sorted(server.workdirs) == ["web"] and "web and mcp_servers together" in caplog.text, caplog.text


async def test_allowed_commands_bring_the_shell_and_git_push_stays_refused(repo, log):
    server = make_server(repo, allowed_commands=["pytest:*"])
    await call(server, "run_task", task="test it")
    argv = log()["argv"]
    shell = cli_claude.shell_tool()
    assert argv[argv.index("--tools") + 1].endswith(f",{shell}")
    assert argv[argv.index("--allowedTools") + 1] == f"{shell}(pytest:*)"
    denied = argv[argv.index("--disallowedTools") + 1:argv.index("--tools")]
    assert f"{shell}(git push:*)" in denied and f"{shell}(git remote:*)" in denied


async def test_the_child_gets_no_key_from_this_process(repo, log, monkeypatch):
    """An ANTHROPIC_API_KEY would switch Claude Code from the subscription to the API."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    server = make_server(repo)
    await call(server, "run_task", task="x")
    env = {name.upper() for name in log()["env"]}
    assert "ANTHROPIC_API_KEY" not in env and "OPENAI_API_KEY" not in env and "PATH" in env


def test_the_childs_shell_finds_this_process_python_first(monkeypatch, tmp_path):
    """An allowed `python -m pytest` must run with this interpreter's packages, not a Python an API started
    without its venv on the PATH would find."""
    other, tools = str(tmp_path / "other_python"), str(tmp_path / "tools")
    monkeypatch.setenv("PATH", os.pathsep.join([other, tools]))
    path = next(v for k, v in cli.child_env().items() if k.upper() == "PATH").split(os.pathsep)
    assert path == [str(Path(sys.executable).parent), other, tools], path


async def test_a_run_a_test_starts_carries_the_test_session_marker(repo):
    """A run is detached and outlives its test when the test fails early; the
    root conftest ends it at the end of the session only if it carries the
    marker, and the allowlist in child_env leaves it out unless passed on."""
    server = make_server(repo, wait_s=0.2)
    started, _ = await call(server, "run_task", task="SLEEP 30")
    try:
        assert started["state"] == "running", started
        run = psutil.Process(server._load(started["run_id"])["pid"])
        assert run.environ()[TEST_SESSION_MARKER] == os.environ[TEST_SESSION_MARKER]
    finally:
        await call(server, "cancel_run", run_id=started["run_id"])


async def test_only_listed_users_start_runs(repo, data_root):
    server = make_server(repo)
    result, status = await call(server, "run_task", user="bob", task="x")
    assert "allowed_users" in result["error"] and status.closing[0][0] == "error"
    assert not (data_root / "runs").exists()


async def test_a_blank_entry_opens_the_subscription_to_nobody(repo, data_root):
    """An unset ${VAR} in allowed_users, and a call that names no user."""
    result, _ = await call(make_server(repo, allowed_users=["", "admin"]), "run_task", user="", task="x")
    assert "allowed_users" in result["error"] and not (data_root / "runs").exists()


@pytest.mark.parametrize("key", ["allowed_users", "allowed_commands", "pass_env"])
def test_a_list_with_what_is_no_name_is_refused_by_its_key(tmp_path, key):
    with pytest.raises(ValueError, match=f"^{key}: .* write a list"):
        make_server(tmp_path, **{key: {"admin": None}})


async def test_a_missing_claude_code_is_named_not_a_type_error(repo, data_root):
    """A machine calls run_task by name, offered or not: without the executable it crashed in build_command
    (TypeError: Value after * must be an iterable, not NoneType) -- on a Mac whose API had no ~/.local/bin."""
    server = make_server(repo)
    server.command, server._command_name = None, "no-such-claude-executable"
    result, status = await call(server, "run_task", task="WRITE b.txt hello")
    assert result["error"] == ("Claude Code is not installed here: 'no-such-claude-executable' is not on this "
                               "process's PATH (coding_cli command: its full path)")
    assert status.closing[0][0] == "error" and len(result["error"]) <= 140
    assert not (data_root / "runs").exists()
    # A configured path is not looked up on PATH: the hint to name the full path would be the wrong one.
    server._command_name = str(repo / "no" / "claude")
    result, _ = await call(server, "run_task", task="WRITE b.txt hello")
    assert result["error"] == f"Claude Code is not installed here: no executable at {str(repo / 'no' / 'claude')!r} (coding_cli command)"


async def test_claude_code_installed_after_the_start_is_found_by_the_next_run(repo, monkeypatch):
    server = make_server(repo)
    server.command, server._command_name = None, "my-claude"
    monkeypatch.setattr(cli_claude, "find_claude", lambda command: [sys.executable, str(FAKE)] if command == "my-claude" else None)
    result, _ = await call(server, "run_task", task="WRITE b.txt hello")
    assert result["state"] == "done", result
    assert server.command == [sys.executable, str(FAKE)]


async def test_a_call_by_name_without_a_usable_workdir_says_so(repo, data_root):
    """Not offered without a workdir, but a machine calls by name: the answer named an empty list of workdirs."""
    server = make_server(repo)
    server.workdirs = {}
    result, status = await call(server, "run_task", task="WRITE b.txt hello")
    assert result["error"].startswith("no usable workdir") and status.closing[0][0] == "error"
    assert not (data_root / "runs").exists()


@pytest.mark.parametrize("resets_in, refused", [(3600, True), (-60, False)])
async def test_a_full_window_refuses_new_runs_until_it_resets(repo, data_root, resets_in, refused):
    data_root.mkdir(parents=True)
    (data_root / "quota.json").write_text(json.dumps({"status": "allowed", "unifiedWindows": {
        "five_hour": {"utilization": 0.85, "resetsAt": time.time() + resets_in}}}))
    server = make_server(repo)
    result, _ = await call(server, "run_task", task="x")
    assert ("five_hour window is at 85%" in result.get("error", "")) is refused
    assert (result.get("state") == "done") is not refused


def full_window(data_root, used=0.85, resets_in=3600, name="five_hour"):
    data_root.mkdir(parents=True, exist_ok=True)
    resets = time.time() + resets_in
    (data_root / "quota.json").write_text(json.dumps({"status": "allowed", "unifiedWindows": {
        name: {"utilization": used, "resetsAt": resets}}}))
    return resets


@pytest.mark.parametrize("name", ["five_hour", "seven_day"])
async def test_a_refusal_for_the_budget_says_so_as_a_field(repo, data_root, name):
    """A caller tells the budget from every other refusal by a field, not by its words: limit names the window and
    when it resets -- the weekly window as the five-hour one."""
    resets = full_window(data_root, name=name)
    result, _ = await call(make_server(repo), "run_task", task="x")
    limit = result["limit"]
    assert result["status"] == "error" and result["error"].startswith(f"not started: the subscription's {name}")
    assert (limit["window"], limit["utilization"], limit["threshold"]) == (name, 0.85, 0.8), limit
    assert limit["resets_at"] == resets and limit["resets"] == cli_quota._when(resets), limit


async def test_waiting_for_a_free_run_is_no_budget_limit(repo, monkeypatch):
    """All of the instance's runs going: a refusal to wait out (the machines ask again), without a limit field."""
    server = make_server(repo, max_parallel=1)

    async def busy():
        return [{"run_id": "abc", "instance_name": server.name, "owner": server._me}]
    monkeypatch.setattr(server, "_running", busy)
    monkeypatch.setattr(server, "_mine", lambda record: True)
    result, _ = await call(server, "run_task", task="x")
    assert "1 run(s) still going" in result["error"] and "limit" not in result, result


@pytest.mark.parametrize("asked, used, refused", [(0.5, 0.6, True), (0.5, 0.4, False), (0.95, 0.85, True),
                                                  (None, 0.79, False)])
async def test_a_call_may_lower_the_threshold_never_raise_it(repo, data_root, asked, used, refused):
    full_window(data_root, used=used)
    params = {} if asked is None else {"max_window_utilization": asked}
    result, _ = await call(make_server(repo), "run_task", task="x", **params)
    assert ("limit" in result) is refused and (result.get("state") == "done") is not refused, result
    if refused:
        assert result["limit"]["threshold"] == min(asked, 0.8), result["limit"]


@pytest.mark.parametrize("value", [0, -0.1, 1.5, True, "0.5"])
async def test_a_threshold_that_is_no_share_is_refused(repo, value):
    result, _ = await call(make_server(repo), "run_task", task="x", max_window_utilization=value)
    assert result["error"].startswith("max_window_utilization: a share above 0 and at most 1"), result


async def test_a_run_going_on_already_holds_back_the_next_start(repo):
    """A run reports the windows near its start: the runs started before it ends go by that report, not by what the
    last run to end saw minutes ago."""
    server = make_server(repo, wait_s=0.2)
    started, _ = await call(server, "run_task", task="RATE 0.9\nSLEEP 30")
    try:
        for _ in range(100):
            if (server._quota() or {}).get("unifiedWindows"):
                break
            await asyncio.sleep(0.1)
        assert server._load(started["run_id"])["state"] == "running", "fixture: the run has to be going still"
        refused, _ = await call(server, "run_task", task="x")
        assert refused["limit"]["window"] == "five_hour", refused
    finally:
        await call(server, "cancel_run", run_id=started["run_id"])


async def test_a_run_ending_does_not_undo_a_newer_report(repo):
    """Its monitor stored its report when it came. Stored again at its end, it would go back over what other runs
    reported meanwhile."""
    server = make_server(repo, wait_s=0.2)
    started, _ = await call(server, "run_task", task="RATE 0.3\nSLEEP 3")
    for _ in range(100):
        if cli_quota.windows(server._quota()).get("five_hour") == 0.3:
            break
        await asyncio.sleep(0.1)
    assert server._load(started["run_id"])["state"] == "running", "fixture: the report has to come while it runs"
    server._store_quota({"status": "allowed", "unifiedWindows": {"five_hour": {"utilization": 0.9}}})
    await ended(server, started["run_id"])
    assert server._load(started["run_id"])["state"] == "done"
    assert cli_quota.windows(server._quota())["five_hour"] == 0.9


async def has_reported(server, run_id):
    for _ in range(100):
        if "rate_limit_event" in server._file(run_id, "jsonl").read_text(encoding="utf-8"):
            return
        await asyncio.sleep(0.1)
    raise AssertionError("fixture: the run did not report")


async def test_an_adopting_monitor_does_not_store_the_runs_old_report(repo):
    """It reads the stream from its start: an old report, stored now, would look new."""
    record = await unwatched(repo, "RATE 0.9\nSLEEP 30")
    api = make_server(repo)
    await has_reported(api, record["run_id"])
    api._store_quota({"status": "allowed", "unifiedWindows": {"five_hour": {"utilization": 0.1}}})
    await api.start_plugin()
    try:
        assert record["run_id"] in api._monitors, "fixture: the run was not taken over"
        await asyncio.sleep(constants_module.POLL_S * 3)
        assert cli_quota.windows(api._quota())["five_hour"] == 0.1
    finally:
        await call(api, "cancel_run", run_id=record["run_id"])
        await gone(record["pid"])
        await api.stop_plugin()


async def test_an_adopting_monitor_stores_what_the_run_reports_from_then_on(repo):
    record = await unwatched(repo, "SLEEP 3\nREPORT 0.7\nSLEEP 30")
    api = make_server(repo)
    api._store_quota({"status": "allowed", "unifiedWindows": {"five_hour": {"utilization": 0.1}}})
    await api.start_plugin()
    try:
        assert record["run_id"] in api._monitors, "fixture: the run was not taken over"
        for _ in range(100):
            if cli_quota.windows(api._quota())["five_hour"] == 0.7:
                break
            await asyncio.sleep(0.1)
        assert cli_quota.windows(api._quota())["five_hour"] == 0.7
        assert api._load(record["run_id"])["state"] == "running", "the report has to come while it is watched"
    finally:
        await call(api, "cancel_run", run_id=record["run_id"])
        await gone(record["pid"])
        await api.stop_plugin()


async def test_an_adopting_monitor_whose_first_read_failed_still_leaves_the_old_report(repo, monkeypatch):
    record = await unwatched(repo, "RATE 0.9\nSLEEP 30")
    api = make_server(repo)
    await has_reported(api, record["run_id"])
    api._store_quota({"status": "allowed", "unifiedWindows": {"five_hour": {"utilization": 0.1}}})
    events_from, reads = cli_stream.events_from, []

    def failing_first(path, offset):
        reads.append(offset)
        return ([], 0) if len(reads) == 1 else events_from(path, offset)

    monkeypatch.setattr(cli_stream, "events_from", failing_first)
    await api.start_plugin()
    try:
        assert record["run_id"] in api._monitors, "fixture: the run was not taken over"
        for _ in range(100):
            if len(reads) > 2:
                break
            await asyncio.sleep(0.1)
        assert len(reads) > 2, "fixture: it has to read again"
        assert cli_quota.windows(api._quota())["five_hour"] == 0.1
    finally:
        await call(api, "cancel_run", run_id=record["run_id"])
        await gone(record["pid"])
        await api.stop_plugin()


@pytest.mark.parametrize("how", ["ends while watched", "had ended already", "ended as its watch began"])
async def test_the_end_of_a_run_taken_over_does_not_bring_its_old_report_back(repo, how):
    record = await unwatched(repo, "RATE 0.7\nSLEEP 3")
    api = make_server(repo)
    await has_reported(api, record["run_id"])
    if how != "ends while watched":
        await gone(record["pid"])
    api._store_quota({"status": "allowed", "unifiedWindows": {"five_hour": {"utilization": 0.1}}})
    try:
        if how == "ended as its watch began":
            await api._watch(record, None)
        else:
            await api.start_plugin()
            await ended(api, record["run_id"])
        assert api._load(record["run_id"])["state"] == "done"
        assert cli_quota.windows(api._quota())["five_hour"] == 0.1
    finally:
        await api.stop_plugin()


async def test_a_report_in_the_last_words_of_a_watched_run_is_stored(repo, data_root, monkeypatch):
    """Between the watch's last read and the exit: its read comes up empty, the process ends meanwhile."""
    server = make_server(repo)
    full_window(data_root, used=0.1)
    events_from, reads = cli_stream.events_from, []

    def nothing_until_it_has_ended(path, offset):
        reads.append(offset)
        if len(reads) > 1:
            return events_from(path, offset)
        record = server._load(Path(path).stem)
        for _ in range(200):    # blocks the loop on purpose: nothing else reads meanwhile
            if not alive(record["pid"], record["pid_started"]):
                break
            time.sleep(0.05)
        return [], offset

    monkeypatch.setattr(cli_stream, "events_from", nothing_until_it_has_ended)
    result, _ = await call(server, "run_task", task="RATE 0.7")
    assert result["state"] == "done", result
    assert cli_quota.windows(server._quota())["five_hour"] == 0.7


def test_reading_the_state_waits_out_a_sharing_violation(repo, data_root, monkeypatch):
    """Windows refuses the read while a report replaces the file; no state would let a run past the guard."""
    server = make_server(repo)
    full_window(data_root, used=0.9)
    read_text, refused = Path.read_text, []

    def refusing(self, *args, **kwargs):
        if self.name == "quota.json" and len(refused) < 3:
            refused.append(1)
            raise PermissionError(13, "sharing violation")
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", refusing)
    assert cli_quota.windows(server._quota())["five_hour"] == 0.9 and len(refused) == 3


async def test_a_resume_keeps_the_threshold_its_run_asked_for(repo, data_root):
    server = make_server(repo)
    first, _ = await call(server, "run_task", task="RATE 0.6", max_window_utilization=0.7)
    assert first["state"] == "done" and server._load(first["run_id"])["asked_utilization"] == 0.7
    full_window(data_root, used=0.75)                      # under the instance's 0.8, past the 0.7 asked
    again, _ = await call(server, "run_task", task="x", resume=first["run_id"])
    assert again["limit"]["threshold"] == 0.7, again


async def test_a_run_the_subscription_stops_midway_says_so_as_a_field(repo):
    """Measured (2026-10-09, 7 runs): the stream's last rate_limit_event "rejected", an is_error result with
    api_error usage_limit_reached. The answer says it is the budget, and when the window resets."""
    server = make_server(repo)
    result, _ = await call(server, "run_task", task="LIMIT")
    assert result["state"] == "failed" and result["limit"]["window"] == "five_hour", result
    assert result["limit"]["api_error"] == "usage_limit_reached" and result["limit"]["resets"], result["limit"]
    assert "stopped by the subscription" in result["note"], result["note"]
    again, _ = await call(server, "get_run", run_id=result["run_id"])
    assert again["limit"] == result["limit"], "get_run answers as run_task did"


async def test_a_run_that_did_not_reach_its_api_says_why_as_a_field(repo):
    """Measured (2026-11-10, DNS gone): an is_error result with api_error connection_failed. The answer carries it,
    the profile chain tells a network outage from a failed run by it; a run that failed without one carries none."""
    server = make_server(repo)
    result, _ = await call(server, "run_task", task="UNREACHABLE ENOTFOUND")
    assert result["state"] == "failed" and result["api_error"] == "connection_failed", result
    assert "(ENOTFOUND)" in result["result"]["content"], result
    again, _ = await call(server, "get_run", run_id=result["run_id"])
    assert again["api_error"] == "connection_failed", "get_run answers as run_task did"
    other, _ = await call(server, "run_task", task="ERROR")
    assert other["state"] == "failed" and "api_error" not in other, other


def test_a_failed_run_is_told_apart_by_its_measured_fields():
    """The fields of the runs the subscription stopped (data/coding_cli/runs, 2026-10-09), against a run that failed
    for another reason and one that went on while a window filled."""
    rejected = {"status": "rejected", "resetsAt": 1791587400, "rateLimitType": "five_hour", "overageStatus": "rejected",
                "unifiedWindows": {"five_hour": {"utilization": 1, "resetsAt": 1791587400}}}
    stopped = {"type": "result", "subtype": "success", "is_error": True, "api_error_status": 429,
               "api_error": "usage_limit_reached", "terminal_reason": "api_error",
               "result": "You've hit your session limit · resets 1:10am (Europe/Berlin)"}
    warned = {**rejected, "status": "allowed_warning", "utilization": 0.99}
    limit = cli_quota.usage_limit(stopped, rejected)
    assert (limit["window"], limit["resets_at"], limit["api_error"]) == ("five_hour", 1791587400, "usage_limit_reached")
    assert cli_quota.usage_limit(stopped, None)["window"] == "subscription", "the result alone says it"
    alone = cli_quota.usage_limit({"is_error": True, "subtype": "success", "result": "?"}, rejected)
    assert (alone["window"], alone["resets_at"], alone["api_error"]) == ("five_hour", 1791587400, None), \
        "the stream's rejection alone says it too"
    assert cli_quota.usage_limit({"is_error": True, "subtype": "error_during_execution"}, warned) is None
    assert cli_quota.usage_limit(None, warned) is None and cli_quota.usage_limit(None, None) is None


async def test_the_quota_tool_reads_what_run_task_would_refuse(repo, data_root):
    server = make_server(repo)
    unknown, _ = await call(server, "quota", user="someone")   # may not run: asks nothing anew
    assert unknown == {"status": "success", "known": False, "windows": {}, "threshold": 0.8, "limit": None}, \
        "no run reported yet: nothing to go by refuses nothing"
    full_window(data_root, used=0.6)
    low, _ = await call(server, "quota", max_window_utilization=0.5)
    assert low["known"] and low["windows"] == {"five_hour": 0.6} and low["limit"]["threshold"] == 0.5, low
    refused, _ = await call(server, "run_task", task="x", max_window_utilization=0.5)
    assert refused["limit"] == low["limit"], "the same reading run_task refuses by"
    ok, _ = await call(server, "quota", max_window_utilization=0.7)
    assert ok["limit"] is None, ok


async def test_what_a_run_reports_of_the_subscription_guards_the_next(repo):
    server = make_server(repo)
    first, _ = await call(server, "run_task", task="RATE 0.9")
    assert first["state"] == "done" and first["abo"]["five_hour"] == 0.9
    second, _ = await call(server, "run_task", task="x")
    assert "90%" in second["error"]


def aged(data_root, seconds):
    old = time.time() - seconds
    os.utime(data_root / "quota.json", (old, old))


@pytest.mark.parametrize("age, refused", [(constants_module.QUOTA_FRESH_S + 60, False), (10, True)])
async def test_an_old_state_that_refuses_is_asked_anew(repo, data_root, age, refused):
    """A refused run never reports: a window that reset early refused
    every run until its old reset. Asked anew (the fake reports 34 % and 51 %), the run starts and the file holds
    the new state; a young state is refused on as it is."""
    full_window(data_root, used=0.91, name="seven_day")
    aged(data_root, age)
    server = make_server(repo)
    asked, _ = await call(server, "quota")
    windows = cli_quota.windows(json.loads((data_root / "quota.json").read_text()))
    assert windows["seven_day"] == (0.91 if refused else 0.51) and (asked["limit"] is not None) is refused, asked
    result, _ = await call(server, "run_task", task="x")
    assert ("seven_day window is at 91%" in result.get("error", "")) is refused, result
    assert (result.get("state") == "done") is not refused, result


async def test_without_an_answer_the_state_on_file_stands_and_is_not_asked_again_at_once(repo, data_root,
                                                                                         monkeypatch):
    full_window(data_root, used=0.91, name="seven_day")
    aged(data_root, constants_module.QUOTA_FRESH_S + 60)
    server = make_server(repo)
    probes = []
    monkeypatch.setattr(cli_quota, "probe_quota", lambda *a: probes.append(a))
    first, _ = await call(server, "run_task", task="x")
    second, _ = await call(server, "quota")
    assert "seven_day window is at 91%" in first["error"] and second["limit"]["utilization"] == 0.91
    assert len(probes) == 1, "asked again within QUOTA_FRESH_S"


@pytest.mark.parametrize("used, user, asked", [(None, "admin", 1), (0.5, "admin", 1), (0.91, "someone", 0)])
async def test_the_quota_tool_asks_an_old_state_anew_for_who_may_run(repo, data_root, monkeypatch, used, user, asked):
    """The quota tool is asked for the state, not for a refusal: an old one -- or none -- is asked anew below the
    threshold too (measured: it showed a seven-day window at 54 % from before its reset; the next run said 5 %). The
    probe is a call on the operator's subscription: none for a user who may not run there -- the tool is open to them."""
    if used is not None:
        full_window(data_root, used=used, name="seven_day")
        aged(data_root, constants_module.QUOTA_FRESH_S + 60)
    probes = []
    monkeypatch.setattr(cli_quota, "probe_quota", lambda *a: probes.append(a))
    answer, _ = await call(make_server(repo), "quota", user=user)
    assert answer["status"] == "success" and len(probes) == asked, answer


async def test_run_task_asks_anew_only_when_the_state_would_refuse(repo, data_root, monkeypatch):
    """The guard needs no fresher state to let a run pass: an old one below the threshold starts the run unasked."""
    full_window(data_root, used=0.5, name="seven_day")
    aged(data_root, constants_module.QUOTA_FRESH_S + 60)
    probes = []
    monkeypatch.setattr(cli_quota, "probe_quota", lambda *a: probes.append(a))
    result, _ = await call(make_server(repo), "run_task", task="x")
    assert result["state"] == "done" and not probes, result


async def test_the_quota_tool_shows_a_window_past_its_reset_as_emptied_and_says_when(repo, data_root, monkeypatch):
    full_window(data_root, used=0.54, resets_in=-60, name="seven_day")
    aged(data_root, 7200)   # from before reported_at: the file's own time
    monkeypatch.setattr(cli_quota, "probe_quota", lambda *a: None)
    written = time.strftime("%Y-%m-%d %H:%M", time.localtime((data_root / "quota.json").stat().st_mtime))
    answer, _ = await call(make_server(repo), "quota")
    assert answer["windows"] == {"seven_day": 0.0} and answer["as_of"] == written, answer


async def test_an_answer_that_could_not_be_stored_is_dated_by_its_question(repo, data_root, monkeypatch):
    """Windows refuses the replace while a reader holds quota.json: the probe's answer still answers, and as_of
    is its own time, not the old file's."""
    full_window(data_root, used=0.5, name="seven_day")
    aged(data_root, 7200)
    probes = []

    def answers(*a):
        probes.append(a)
        return {"status": "allowed", "unifiedWindows": {"seven_day": {"utilization": 0.07,
                                                                      "resetsAt": time.time() + 86400}}}

    def refused(*a, **k):
        raise PermissionError("held by a reader")

    monkeypatch.setattr(cli_quota, "probe_quota", answers)
    monkeypatch.setattr(files_module, "_replace", refused)
    before = cli_quota._when(time.time())
    answer, _ = await call(make_server(repo), "quota")
    assert answer["windows"] == {"seven_day": 0.07} and answer["as_of"] in {before, cli_quota._when(time.time())}, answer
    again, _ = await call(make_server(repo), "quota")   # another process: the answer reached no file
    assert len(probes) == 2, "an answer nobody else can read must not keep the others from asking"


async def test_a_stored_state_is_dated_by_its_report_not_by_the_file(repo, data_root):
    data_root.mkdir(parents=True)   # made by the run that reports
    server = make_server(repo)
    before = cli_quota._when(time.time())
    server._store_quota({"status": "allowed", "unifiedWindows": {"seven_day": {"utilization": 0.2,
                                                                               "resetsAt": time.time() + 86400}}})
    aged(data_root, 7200)   # the file looks old; the report is not
    answer, _ = await call(server, "quota", user="someone")
    assert answer["as_of"] in {before, cli_quota._when(time.time())}, answer


async def test_a_question_that_cannot_be_asked_leaves_the_state_on_file(repo, data_root, monkeypatch):
    full_window(data_root, used=0.5, name="seven_day")
    aged(data_root, constants_module.QUOTA_FRESH_S + 60)

    def full(self):
        raise OSError("disk full")

    monkeypatch.setattr(server_module.CodingCliServer, "_no_mcp", full)
    answer, _ = await call(make_server(repo), "quota")
    assert answer["status"] == "success" and answer["windows"] == {"seven_day": 0.5}, answer


async def test_a_question_without_an_answer_is_not_repeated_by_the_next_process(repo, data_root, monkeypatch):
    """A broken login answers nothing and moves no quota.json: each process and instance would ask again."""
    full_window(data_root, used=0.5, name="seven_day")
    aged(data_root, constants_module.QUOTA_FRESH_S + 60)
    probes = []
    # a question still running marks nothing: the others must not take the old state for fresh meanwhile
    monkeypatch.setattr(cli_quota, "probe_quota", lambda *a: probes.append((data_root / "quota.asked").exists()))
    for server in (make_server(repo), make_server(repo), make_server(repo, name="other_cli")):
        answer, _ = await call(server, "quota")
        assert answer["windows"] == {"seven_day": 0.5}, answer
    assert probes == [False], "asked again within QUOTA_FRESH_S, or marked before the answer"


async def test_a_mark_from_a_clock_set_back_does_not_stop_the_questions(repo, data_root, monkeypatch):
    full_window(data_root, used=0.5, name="seven_day")
    aged(data_root, constants_module.QUOTA_FRESH_S + 60)
    (data_root / "quota.asked").touch()
    future = time.time() + 86400
    os.utime(data_root / "quota.asked", (future, future))
    probes = []
    monkeypatch.setattr(cli_quota, "probe_quota", lambda *a: probes.append(a))
    await call(make_server(repo), "quota")
    assert len(probes) == 1


async def test_resume_continues_the_conversation_in_the_same_worktree(repo, log):
    server = make_server(repo)
    first, _ = await call(server, "run_task", task="WRITE b.txt one")
    session = server._load(first["run_id"])["claude_session"]
    second, _ = await call(server, "run_task", task="WRITE c.txt two", resume=first["run_id"])
    argv = log()["argv"]
    assert argv[argv.index("--resume") + 1] == session
    assert second["worktree"] == first["worktree"] and second["branch"] == first["branch"]
    assert {"A\tb.txt", "A\tc.txt"} <= set(second["changes"]["content"])


async def test_resume_takes_only_an_ended_run_of_ones_own(repo, data_root):
    server = make_server(repo)
    first, _ = await call(server, "run_task", task="x")
    other, _ = await call(server, "run_task", user="admin2", task="x", resume=first["run_id"])
    assert "allowed_users" in other["error"]
    server.allowed_users = frozenset({"admin", "admin2"})
    other, _ = await call(server, "run_task", user="admin2", task="x", resume=first["run_id"])
    assert "no run" in other["error"]
    # A record outside runs/ is never reached: the id is no path.
    (data_root / "evil.json").write_text(json.dumps({**server._load(first["run_id"]), "run_id": "../evil"}))
    for bogus_id in ("../evil", "../../etc"):
        bogus, _ = await call(server, "run_task", task="x", resume=bogus_id)
        assert "no run" in bogus["error"], bogus_id


def room_server(repo, **config):
    server = make_server(repo, **config)
    server.workdirs["repo"]["files"] = False
    return server


async def test_runs_without_files_share_one_room_and_keep_claude_codes_prefix_alike(repo, log, data_root):
    """The working directory and the git status stand in Claude Code's system prompt, ahead of the task: runs in a
    worktree each share no cached prefix (cli_claude.claude_input)."""
    server = room_server(repo)
    branches = git(repo, "branch", "--list")
    first, _ = await call(server, "run_task", task="x")
    cwd, argv = log()["cwd"], log()["argv"]
    room = data_root / "rooms" / "repo"
    status = (git(room, "rev-parse", "HEAD"), git(room, "status", "--porcelain", "--branch"))
    second, _ = await call(server, "run_task", task="y")
    assert first["state"] == second["state"] == "done", (first, second)
    assert log()["cwd"] == cwd == str(room)
    assert (git(room, "rev-parse", "HEAD"), git(room, "status", "--porcelain", "--branch")) == status, (
        "a repository of its own whose status no run changes")
    assert git(room, "rev-parse", "--show-toplevel").strip() == room.as_posix(), "not inside another repository"
    assert not (data_root / "worktrees").exists() and git(repo, "branch", "--list") == branches
    assert argv[argv.index("--input-format") + 1] == "stream-json"
    assert argv[argv.index("--tools") + 1] == "", "no file tool and no shell in a room others work in"
    assert "commit" not in second or not second["commit"]


async def test_a_task_that_begins_with_an_earlier_one_has_it_as_a_block_of_its_own(repo, log):
    """The API caches a task at its end; only a block that ends there reads it back."""
    server = room_server(repo)
    await call(server, "run_task", task="BOOK\nREVIEW")
    assert log()["blocks"] == ["BOOK\nREVIEW"]
    await call(server, "run_task", task="BOOK\nREVIEW\nVERIFY")
    assert log()["blocks"] == ["BOOK\nREVIEW", "\nVERIFY"]
    await call(server, "run_task", task="BOOK\nREVIEW\nVERIFY\nAGAIN")
    assert log()["blocks"] == ["BOOK\nREVIEW", "\nVERIFY", "\nAGAIN"], "the earlier one's own cut stays"
    await call(server, "run_task", task="BOOK\nOTHER")
    assert log()["blocks"] == ["BOOK\nOTHER"], "a part of a task is no task: nothing was cached there"


async def test_a_run_in_a_room_resumes_while_others_work_there(repo, log):
    server = room_server(repo, max_parallel=2, wait_s=0.2)
    first, _ = await call(server, "run_task", task="x")
    await call(server, "get_run", run_id=first["run_id"], wait_s=20)
    other, _ = await call(server, "run_task", task="SLEEP 30")
    assert other["state"] == "running"
    resumed, _ = await call(server, "run_task", task="x\nmore", resume=first["run_id"])
    assert "error" not in resumed, resumed
    await call(server, "get_run", run_id=resumed["run_id"], wait_s=20)
    assert log()["blocks"] == ["x\nmore"], "a resume goes on in its own conversation: nothing to cut"
    await call(server, "cancel_run", run_id=other["run_id"])
    last, _ = await call(server, "run_task", task="x\nmore\nthen")
    await call(server, "get_run", run_id=last["run_id"], wait_s=20)
    assert log()["blocks"] == ["x", "\nmore\nthen"], "and it is no beginning of a fresh run's task"


async def test_one_conversation_goes_on_in_one_room_run_at_a_time(repo):
    """Two processes resuming one session would write the same conversation."""
    server = room_server(repo, max_parallel=3, wait_s=0.2)
    first, _ = await call(server, "run_task", task="x")
    await call(server, "get_run", run_id=first["run_id"], wait_s=20)
    going, _ = await call(server, "run_task", task="SLEEP 30", resume=first["run_id"])
    assert going["state"] == "running"
    again, _ = await call(server, "run_task", task="x", resume=first["run_id"])
    assert "another run goes on with that conversation" in again["error"]
    await call(server, "cancel_run", run_id=going["run_id"])


async def test_a_room_that_is_no_repository_starts_no_run(repo, data_root):
    """It would show the git status of the repository around it, which changes with every commit."""
    (data_root / "rooms" / "repo").mkdir(parents=True)
    answer, status = await call(room_server(repo), "run_task", task="x")
    assert "no repository of its own" in answer["error"] and status.closing[0][0] == "error"


async def test_a_workdir_a_caller_adds_at_run_time_without_the_key_has_files(repo):
    server = make_server(repo)
    server.workdirs["added"] = {k: v for k, v in server.workdirs["repo"].items() if k != "files"}
    result, _ = await call(server, "run_task", task="WRITE b.txt hello", workdir="added")
    assert result["state"] == "done" and result["branch"], result


async def test_a_task_that_adds_only_blanks_is_not_cut(repo, log):
    """A block of blanks only would be refused by the API."""
    server = room_server(repo)
    await call(server, "run_task", task="A\nB")
    await call(server, "run_task", task="A\nB\n\n")
    assert log()["blocks"] == ["A\nB\n\n"]


async def test_a_room_run_does_not_resume_in_a_room_that_lost_its_repository(repo, data_root):
    server = room_server(repo)
    first, _ = await call(server, "run_task", task="x")
    files_module._remove_tree(data_root / "rooms" / "repo" / ".git")
    again, _ = await call(server, "run_task", task="y", resume=first["run_id"])
    assert "no repository of its own" in again["error"]


def test_a_room_another_process_makes_first_is_taken_whole(tmp_path, monkeypatch):
    """Built beside it and moved: the one that comes second takes its own away, no half-made room is used."""
    room = tmp_path / "rooms" / "text"
    real = files_module._init_repo

    def other_process_first(path, message):
        assert path != room, "built in place, another process could start a run in it half made"
        made = real(path, message)
        if path != room:
            other = room.parent / ".other"
            real(other, message)
            other.rename(room)       # the other process moves its room into place meanwhile
        return made

    monkeypatch.setattr(files_module, "_init_repo", other_process_first)
    files_module._make_room(room)
    assert (room / ".git").is_dir() and git(room, "log", "--oneline").strip()
    assert [p.name for p in room.parent.iterdir()] == ["text"], "the one made second is taken away"


async def test_a_room_run_resumes_in_its_room_whatever_the_workdir_says_now(repo, log):
    server = room_server(repo)
    first, _ = await call(server, "run_task", task="x")
    assert "worked on no files" in first["next"]
    server.workdirs["repo"]["files"] = True
    second, _ = await call(server, "run_task", task="y", resume=first["run_id"])
    argv = log()["argv"]
    assert second["state"] == "done" and argv[argv.index("--tools") + 1] == "", "no file tools in the shared room"
    assert log()["blocks"] == ["y"]


async def test_two_runs_never_share_a_worktree(repo):
    server = make_server(repo, max_parallel=2, wait_s=0.2)
    first, _ = await call(server, "run_task", task="x")
    await call(server, "get_run", run_id=first["run_id"], wait_s=20)
    second, _ = await call(server, "run_task", task="SLEEP 30", resume=first["run_id"])
    assert second["state"] == "running"
    third, _ = await call(server, "run_task", task="x", resume=first["run_id"])
    assert "another run works in that worktree" in third["error"]
    await call(server, "cancel_run", run_id=second["run_id"])


async def test_a_long_run_answers_with_its_id_and_wakes_the_session(repo, monkeypatch):
    rings = ring_recorder(monkeypatch)
    server = make_server(repo, wait_s=0.3)
    result, status = await call(server, "run_task", task="SLEEP 1.5\nWRITE b.txt x")
    assert result["state"] == "running" and result["wake"] is True and "end your turn" in result["wake_note"]
    assert "one-shot agent-cli run is never woken" in result["wake_note"]
    assert status.closing[0] == ("end", f"run {result['run_id']} still going after 0 s, wake armed")
    await ended(server, result["run_id"])
    assert [r[:2] for r in rings] == [("s1", "admin")] and rings[0][2]() is True
    final, _ = await call(server, "get_run", run_id=result["run_id"])
    assert final["state"] == "done" and rings[0][2]() is False


async def test_a_turn_the_api_woke_is_promised_a_wake(repo, monkeypatch):
    """A turn woken inside the API carries its depth in the chain (woken_at), and its process goes on: unlike
    a woken process, it is rung when its run ends."""
    from agent_system.core.session_presence import woken_at

    monkeypatch.delenv("HIVE_WAKE_DEPTH", raising=False)
    monkeypatch.setattr(ending_module, "wake_blocked", lambda *a, **k: "")
    monkeypatch.setattr(ending_module, "presence_for", lambda cfg: None)
    server = make_server(repo, wait_s=0.2)
    woken_at(1)
    try:
        result, _ = await call(server, "run_task", session="s1", task="SLEEP 30")
    finally:
        woken_at(0)
    assert result["wake"] is True, result["wake_note"]
    await call(server, "cancel_run", run_id=result["run_id"])


async def test_a_session_with_a_long_id_is_promised_its_wake(repo, monkeypatch):
    """The ids of nested agents run to 128 characters; from 81 on, the session could not be watched."""
    monkeypatch.delenv("HIVE_WAKE_DEPTH", raising=False)
    monkeypatch.setattr(ending_module, "wake_blocked", lambda *a, **k: "")
    monkeypatch.setattr(ending_module, "presence_for", lambda cfg: None)
    server = make_server(repo, wait_s=0.2)
    session = "s" * 128
    result, _ = await call(server, "run_task", session=session, task="SLEEP 30")
    assert result["wake"] is True, result["wake_note"]
    server._mark_read(result["run_id"], session)
    assert server._was_read(result["run_id"], session)
    await call(server, "cancel_run", run_id=result["run_id"])


class SubAgentPresence:
    def get(self, session_id, user_id):
        return {"sub_agent": True}


@pytest.mark.parametrize("woken, sub_agent, session, reason", [
    (1, False, "s1", "itself woken"), (0, True, "s1", "sub-agent's session is never woken"),
    (0, False, "../s1", "cannot be watched")])
async def test_a_woken_run_or_a_sub_agent_is_not_promised_a_wake(repo, monkeypatch, woken, sub_agent, session, reason):
    """wake_blocked checks neither (core/session_presence/wake.py)."""
    monkeypatch.setattr(ending_module, "wake_blocked", lambda *a, **k: "")
    monkeypatch.setattr(ending_module, "woken_process", lambda: woken)
    monkeypatch.setattr(ending_module, "presence_for", lambda cfg: SubAgentPresence() if sub_agent else None)
    server = make_server(repo, wait_s=0.2)
    result, _ = await call(server, "run_task", session=session, task="SLEEP 30")
    assert result["wake"] is False and reason in result["wake_note"]
    assert not server._file(result["run_id"], "wake").exists()
    await call(server, "cancel_run", run_id=result["run_id"])


async def test_a_caller_that_waits_itself_asks_for_no_wake(repo, monkeypatch):
    """A state machine reads the end with get_run: a wake would start a turn on its run's session."""
    rings = ring_recorder(monkeypatch)
    server = make_server(repo, wait_s=0.3)
    result, status = await call(server, "run_task", task="SLEEP 1.5\nWRITE b.txt x", wake=False)
    assert result["wake"] is False and "no wake asked" in result["wake_note"] and result["run_id"] in result["wake_note"]
    assert not server._file(result["run_id"], "wake").exists() and status.closing[0][1].endswith(", no wake")
    await ended(server, result["run_id"])
    assert rings == [], "nobody rung"
    final, _ = await call(server, "get_run", run_id=result["run_id"])
    assert final["state"] == "done"
    refused, _ = await call(server, "run_task", task="x", wake="no")
    assert "wake: true" in refused["error"]


@pytest.mark.parametrize("stop", [True, False])
async def test_a_caller_that_stops_waiting_stops_the_run_when_it_asked_to(repo, stop):
    """A state machine terminated while it waits in get_run: its run goes too, as with run_task -- else Claude
    Code builds on where the slot is given to the next. Without the flag a chat's poll stopped leaves it going."""
    server = make_server(repo, wait_s=0.3)
    result, _ = await call(server, "run_task", task="SLEEP 30", wake=False)
    poll = asyncio.create_task(call(server, "get_run", run_id=result["run_id"], wait_s=30, stop_if_cancelled=stop))
    await asyncio.sleep(0.5)
    poll.cancel()
    await asyncio.gather(poll, return_exceptions=True)
    if stop:
        await ended(server, result["run_id"])
        assert server._load(result["run_id"])["note"] == "stopped with the caller that waited for it"
    else:
        assert not server._file(result["run_id"], "cancel").exists(), "no stop asked"
        assert server._load(result["run_id"])["state"] == "running"
        await call(server, "cancel_run", run_id=result["run_id"])
    refused, _ = await call(server, "get_run", run_id=result["run_id"], stop_if_cancelled="ja")
    assert "stop_if_cancelled: true or false" in refused["error"]


async def test_without_a_wake_the_note_says_how_to_wait(repo):
    """No session presence in a bare config: nobody can be woken."""
    server = make_server(repo, wait_s=0.2)
    result, _ = await call(server, "run_task", task="SLEEP 1\nWRITE b.txt x")
    assert result["wake"] is False and "wait_s" in result["wake_note"] and result["run_id"] in result["wake_note"]
    final, status = await call(server, "get_run", run_id=result["run_id"], wait_s=20)
    assert final["state"] == "done" and status.closing[0][0] == "end"


async def test_progress_names_what_claude_code_does(repo):
    server = make_server(repo)
    server.wait_s = 20
    _, status = await call(server, "run_task", task="WRITE b.txt x\nSLEEP 0.5")
    assert any(line.startswith("Write b.txt") for line in status.progress_lines), status.progress_lines


def test_a_tool_line_names_the_file_relative_to_the_worktree(tmp_path):
    event = {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "name": "Edit", "input": {"file_path": str(tmp_path / "src" / "x.py")}},
        {"type": "tool_use", "name": "PowerShell", "input": {"command": "pytest  -q\n tests"}},
        {"type": "text", "text": "\n  Done now.\nmore"}]}}
    assert cli_stream.actions(event, tmp_path) == ["Edit src/x.py", "PowerShell pytest -q tests", "Done now."]


async def test_a_run_that_dies_fails_with_its_stderr(repo):
    server = make_server(repo)
    result, status = await call(server, "run_task", task="WRITE b.txt x\nDIE")
    assert result["state"] == "failed" and "without a result" in result["note"]
    assert result["details"] == {"untrusted": True, "content": ["boom"]}
    assert "A\tb.txt" in result["changes"]["content"] and status.closing[0][0] == "error"


async def test_an_error_result_fails(repo):
    server = make_server(repo)
    result, _ = await call(server, "run_task", task="ERROR")
    assert result["state"] == "failed" and result["result"]["content"] == "failed"


async def test_a_foreign_line_in_the_stream_is_skipped(repo):
    server = make_server(repo)
    result, _ = await call(server, "run_task", task="GARBAGE\nWRITE b.txt x")
    assert result["state"] == "done"


async def test_cancel_stops_the_run_and_keeps_what_it_changed(repo):
    server = make_server(repo, wait_s=0.5)
    started, _ = await call(server, "run_task", task="WRITE b.txt x\nSLEEP 30")
    record = server._load(started["run_id"])
    for _ in range(100):
        if (Path(record["worktree"]) / "b.txt").exists():
            break
        await asyncio.sleep(0.1)
    pid = record["pid"]
    _, looked = await call(server, "get_run", run_id=started["run_id"])
    assert looked.closing[0][1].endswith("running, 1 recent action(s)"), looked.closing
    result, status = await call(server, "cancel_run", run_id=started["run_id"])
    assert result["state"] == "cancelled" and "cancelled on request" in result["note"]
    assert "A\tb.txt" in result["changes"]["content"] and not alive(pid) and status.closing[0][0] == "error"


async def test_the_time_limit_stops_a_run(repo):
    server = make_server(repo)
    server.max_run_s = 0.5
    result, _ = await call(server, "run_task", task="SLEEP 30")
    assert result["state"] == "cancelled" and "time limit" in result["note"]


async def test_a_run_stopped_before_its_result_says_whether_its_model_answered(repo):
    """Stopped at its time limit, a run reports no tokens (they come with the result): its stream tells whether the
    model was reached -- llm_coding_cli must not run an hour of work again after a wait for the network."""
    server = make_server(repo)
    server.max_run_s = 1.5
    worked, _ = await call(server, "run_task", task="WRITE b.txt x\nSLEEP 30")
    assert "time limit" in worked["note"] and not worked["usage"], worked
    assert worked["model_answered"] is True
    idle, _ = await call(server, "run_task", task="SLEEP 30")
    assert idle["model_answered"] is False
    unreachable, _ = await call(server, "run_task", task="UNREACHABLE ENOTFOUND")
    assert unreachable["model_answered"] is False


async def test_a_run_stopped_before_its_result_reports_what_it_spent_from_its_stream(repo):
    """Its tokens come with the result, which a stopped run never gets: its stream has them per model answer. The
    caller books them (llm_coding_cli), or a stopped run's use of the subscription is in no ledger. Counted once per
    answer, not per content block, and not a sub-agent's -- the result counts neither."""
    server = make_server(repo, wait_s=0.5)
    started, _ = await call(server, "run_task", task="SPEND 1000 30\nSPEND 2000 40\nSLEEP 30")
    for _ in range(100):
        if '"msg_2"' in server._file(started["run_id"], "jsonl").read_text(encoding="utf-8", errors="replace"):
            break
        await asyncio.sleep(0.1)
    result, _ = await call(server, "cancel_run", run_id=started["run_id"])
    assert result["state"] == "cancelled", result
    assert result["usage"] == {"input_tokens": 4, "cache_read_input_tokens": 3_000, "output_tokens": 70}, result
    assert "lower bound" in result["note"]


@pytest.mark.parametrize("end", ["LIMIT", "UNREACHABLE ENOTFOUND"])
async def test_a_run_whose_result_counts_nothing_reports_what_it_spent_from_its_stream(repo, end):
    """The subscription's limit or a lost network ends a run with a result, its usage empty."""
    result, _ = await call(make_server(repo), "run_task", task=f"SPEND 1000 30\n{end}")
    assert result["state"] == "failed", result
    assert result["usage"] == {"input_tokens": 2, "cache_read_input_tokens": 1_000, "output_tokens": 30}, result


async def test_a_run_that_spent_nothing_says_nothing_of_a_count(repo):
    """Claude Code's own words carry a usage of zeros; the note would stand where the reason is read."""
    result, _ = await call(make_server(repo), "run_task", task="LIMIT")
    assert result["state"] == "failed" and "counted" not in (result.get("note") or ""), result


def test_claude_codes_own_words_are_no_answer_of_its_model():
    synthetic = {"type": "assistant", "message": {"model": "<synthetic>", "content": [
        {"type": "text", "text": "You've hit your session limit"}]}}
    assert cli_stream.outcome([synthetic])["answered"] is False
    assert cli_stream.outcome([synthetic, {"type": "assistant", "message": {"content": []}}])["answered"] is True


async def test_a_cli_that_goes_on_after_its_result_is_ended_and_the_result_stands(repo, monkeypatch):
    monkeypatch.setattr(constants_module, "RESULT_GRACE_S", 0.3)
    server = make_server(repo)
    started = time.monotonic()
    result, _ = await call(server, "run_task", task="WRITE b.txt x\nLINGER 30")
    assert result["state"] == "done" and "did: WRITE b.txt x" in str(result["result"]), result
    assert time.monotonic() - started < 15, "it waited for the CLI instead of ending it"


async def test_a_cli_that_goes_on_working_after_its_result_is_left_to(repo, monkeypatch):
    """The grace counts from its last event after the result: one that still writes is not ended."""
    monkeypatch.setattr(constants_module, "RESULT_GRACE_S", 0.5)
    server = make_server(repo)
    result, _ = await call(server, "run_task", task="WRITE b.txt x\nTALK 2")
    assert result["state"] == "done" and "talked" in str(result["result"]), result


async def test_a_call_may_give_its_run_a_shorter_limit(repo):
    """run_task's max_run_minutes: a shorter limit for this run -- a quick research hands over to its agent in
    time -- recorded with the run (a sweep in another process holds it to the same), never above the
    instance's, and kept by a resume that names none. A run that asked none resumes under the instance's
    limit as it is now: an operator who raised it after a run was cut means the resume too."""
    server = make_server(repo, max_run_minutes=60)
    result, _ = await call(server, "run_task", task="SLEEP 30", max_run_minutes=0.5 / 60)
    assert result["state"] == "cancelled" and "time limit" in result["note"], result
    assert server._load(result["run_id"])["max_run_s"] == 0.5
    again, _ = await call(server, "run_task", task="SLEEP 30", resume=result["run_id"])
    assert again["state"] == "cancelled" and server._load(again["run_id"])["max_run_s"] == 0.5, again
    longer, _ = await call(server, "run_task", task="WRITE b.txt x", max_run_minutes=600)
    assert longer["state"] == "done" and server._load(longer["run_id"])["max_run_s"] == 3600, longer
    assert server._load(longer["run_id"])["asked_run_s"] == 36000, "kept as asked: a raised instance limit applies"
    plain, _ = await call(server, "run_task", task="WRITE c.txt x")
    server.max_run_s = 7200                        # raised meanwhile
    resumed, _ = await call(server, "run_task", task="WRITE d.txt x", resume=plain["run_id"])
    assert server._load(resumed["run_id"])["max_run_s"] == 7200, server._load(resumed["run_id"])
    for bad in (0, -1, "20", True):
        refused, _ = await call(server, "run_task", task="x", max_run_minutes=bad)
        assert refused["status"] == "error" and "max_run_minutes" in refused["error"], (bad, refused)


async def test_a_run_nobody_watches_is_ended_by_the_next_look(repo):
    """The API restarted while the run went on: the process is detached, and
    the next get_run in any process finds its end on disk."""
    first = make_server(repo, wait_s=0.2)
    started, _ = await call(first, "run_task", task="SLEEP 1\nWRITE b.txt x")
    await first.stop_plugin()
    pid = first._load(started["run_id"])["pid"]
    for _ in range(100):
        if not alive(pid):
            break
        await asyncio.sleep(0.1)
    result, _ = await call(make_server(repo), "get_run", run_id=started["run_id"])
    assert result["state"] == "done" and "A\tb.txt" in result["changes"]["content"]


async def test_another_users_run_is_no_run(repo):
    server = make_server(repo, allowed_users=["admin", "eve"])
    started, _ = await call(server, "run_task", task="x")
    for tool in ("get_run", "cancel_run"):
        result, _ = await call(server, tool, user="eve", run_id=started["run_id"])
        assert "no run" in result["error"]


async def test_one_run_at_a_time(repo):
    server = make_server(repo, wait_s=0.2)
    first, _ = await call(server, "run_task", task="SLEEP 30")
    second, _ = await call(server, "run_task", task="x")
    assert first["run_id"] in second["error"]
    await call(server, "cancel_run", run_id=first["run_id"])


async def test_a_stopped_turn_stops_the_run_it_waits_for(repo):
    server = make_server(repo)
    call_task = asyncio.create_task(call(server, "run_task", task="SLEEP 30"))
    record = None
    for _ in range(300):        # the worktree takes seconds under load
        records = server._records()
        record = records[0] if records else None
        if record and record.get("pid"):
            break
        await asyncio.sleep(0.1)
    assert record and record.get("pid"), "the run never got its process"
    call_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call_task
    result, _ = await call(server, "get_run", run_id=record["run_id"], wait_s=20)
    assert result["state"] == "cancelled" and "stopped with the turn" in result["note"]
    assert not alive(record["pid"])


@pytest.mark.parametrize("turn", ["the caller's", "a sub-agent's under it"])
async def test_a_stopped_turn_stops_the_run_it_was_handed(repo, monkeypatch, turn):
    """The call answered with the run id and the turn went on: a stop of that turn takes the run along, and its
    wake does not ring for the turn the viewer just stopped. A sub-agent's call goes the same way when its caller
    is stopped (the manager cancels by prefix)."""
    from agent_system.core.cancellation import get_cancellation_manager

    rings = ring_recorder(monkeypatch)
    manager = get_cancellation_manager()
    root = "turnstop1"
    owner = root if turn == "the caller's" else f"{root}_003_async_x1"
    manager.create_token(root)
    if owner != root:
        manager.create_token(owner)
    try:
        server = make_server(repo, wait_s=0.2)
        result, _ = await call(server, "run_task", task="SLEEP 30", _request_id=f"{owner}_007")
        assert result["state"] == "running" and result["wake"] is True
        manager.cancel_request(root)
        await ended(server, result["run_id"])
        final, _ = await call(server, "get_run", run_id=result["run_id"])
        assert final["state"] == "cancelled" and "stopped with the turn it was handed to" in final["note"], final
        assert rings == [] and not server._file(result["run_id"], "wake").exists()
    finally:
        manager.unregister_request(root)
        manager.unregister_request(owner)


async def test_a_turn_stopped_while_its_run_is_being_stopped_is_not_woken(repo, monkeypatch):
    """The run was being stopped already (a cancel, the time limit) when its turn was stopped: the loop looks
    no more, the end must -- else the session the viewer just stopped is woken."""
    rings = ring_recorder(monkeypatch)
    server = make_server(repo, wait_s=0.2)
    result, _ = await call(server, "run_task", task="SLEEP 30")
    pid = server._load(result["run_id"])["pid"]
    monkeypatch.setattr(server, "_turn_stopped", lambda run_id: not alive(pid))   # stopped as it goes
    server._stop(result["run_id"], "cancelled on request")
    await ended(server, result["run_id"])
    assert server._load(result["run_id"])["state"] == "cancelled"
    assert rings == [] and not server._file(result["run_id"], "wake").exists()


async def test_a_caller_without_a_wake_says_itself_whether_its_stop_is_the_runs(repo):
    """A state machine (wake false) waits with get_run and its stop_if_cancelled: its cancel is not handed on."""
    from agent_system.core.cancellation import get_cancellation_manager

    manager = get_cancellation_manager()
    manager.create_token("turnsm1")
    try:
        server = make_server(repo, wait_s=0.2)
        result, _ = await call(server, "run_task", task="SLEEP 3\nWRITE b.txt x", wake=False, _request_id="turnsm1_002")
        manager.cancel_request("turnsm1")
        await ended(server, result["run_id"])
        final, _ = await call(server, "get_run", run_id=result["run_id"])
        assert final["state"] == "done", final
    finally:
        manager.unregister_request("turnsm1")


async def test_a_turn_that_ended_leaves_the_run_it_was_handed_on_its_own(repo, monkeypatch):
    """Over, the turn has no say: a stop of the session later is a stop of another turn."""
    from agent_system.core.cancellation import get_cancellation_manager

    rings = ring_recorder(monkeypatch)
    manager = get_cancellation_manager()
    token = manager.create_token("turnover1")
    server = make_server(repo, wait_s=0.2)
    # Longer than the wait below: a run that ended before the cancel would pass this test whatever the code did.
    result, _ = await call(server, "run_task", task="SLEEP 6\nWRITE b.txt x", _request_id="turnover1_004")
    manager.unregister_request("turnover1")
    await asyncio.sleep(3 * constants_module.POLL_S)      # the watch sees the turn gone
    token.cancel()
    await ended(server, result["run_id"])
    final, _ = await call(server, "get_run", run_id=result["run_id"])
    assert final["state"] == "done", final
    assert [r[:2] for r in rings] == [("s1", "admin")]


@pytest.mark.parametrize("age_s, taken_over", [(3600, True), (0, False)])
async def test_a_claim_left_by_a_dead_process_is_taken_over(repo, age_s, taken_over):
    """An API restart while a run was being finalized left its claim behind."""
    first = make_server(repo, wait_s=0.2)
    started, _ = await call(first, "run_task", task="SLEEP 1\nWRITE b.txt x")
    await first.stop_plugin()
    run_id = started["run_id"]
    pid = first._load(run_id)["pid"]
    for _ in range(100):
        if not alive(pid):
            break
        await asyncio.sleep(0.1)
    claim = first._file(run_id, "final")
    claim.touch()
    os.utime(claim, (time.time() - age_s, time.time() - age_s))
    result, _ = await call(make_server(repo), "get_run", run_id=run_id)
    assert (result["state"] == "done") is taken_over, result


async def test_a_line_torn_in_two_still_counts(repo):
    """The stream is read while it is written: a line half there is left for the next read."""
    server = make_server(repo)
    _, status = await call(server, "run_task", task="TORN\nSLEEP 0.3")
    assert any(line.startswith("Write torn.txt") for line in status.progress_lines), status.progress_lines


async def test_a_subscription_that_refuses_stops_new_runs(repo):
    server = make_server(repo)
    await call(server, "run_task", task="REJECT")
    second, _ = await call(server, "run_task", task="x")
    assert "refuses requests (rejected)" in second["error"]


@pytest.mark.parametrize("cancels", [1, 2, "every task"])
async def test_a_stop_while_the_process_is_started_stops_the_run(repo, monkeypatch, cancels):
    """A turn stopped in that time must not leave a run behind that nobody
    watches -- nor when it is cancelled again while it waits for the start (a
    second Ctrl+C, a loop's teardown)."""
    launch, launching = cli.launch, threading.Event()

    def slow(*args):
        launching.set()
        time.sleep(1.0)
        return launch(*args)

    monkeypatch.setattr(cli, "launch", slow)
    server = make_server(repo)
    call_task = asyncio.create_task(call(server, "run_task", task="SLEEP 30"))
    assert await asyncio.to_thread(launching.wait, 60)
    if cancels == "every task":       # as a loop's teardown does
        for other in asyncio.all_tasks():
            if other is not asyncio.current_task():
                other.cancel()
    else:
        for _ in range(cancels):
            call_task.cancel()
            await asyncio.sleep(0.1)
    with pytest.raises(asyncio.CancelledError):
        await call_task
    record = server._records()[0]
    await gone(record["pid"])
    result, _ = await call(server, "get_run", run_id=record["run_id"], wait_s=20)
    assert result["state"] == "cancelled" and "stopped with the turn" in result["note"]


async def test_a_stop_while_the_worktree_is_made_ends_git_and_takes_it_back(repo, data_root, tmp_path, monkeypatch):
    """It takes seconds, with git-lfs minutes; the turn stopped, nobody needs it."""
    run, begun = git_worktree._proctree.run_bounded, tmp_path / "begun"

    def slow(cmd, **options):
        done = run(cmd, **options)
        if "add" in cmd and "worktree" in cmd:
            run([sys.executable, "-c", f"import time; open({str(begun)!r}, 'w').close(); time.sleep(60)"], timeout=60)
        return done

    monkeypatch.setattr(git_worktree._proctree, "run_bounded", slow)
    server, branches = make_server(repo), git(repo, "branch", "--list")
    call_task = asyncio.create_task(call(server, "run_task", task="x"))
    while not begun.exists():
        await asyncio.sleep(0.05)
    began = time.monotonic()
    call_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call_task
    assert time.monotonic() - began < 30 and server._records() == [] and not server._starting
    assert list((data_root / "worktrees").iterdir()) == [] and git(repo, "branch", "--list") == branches


@pytest.mark.parametrize("how", ["start_plugin", "run_task"])
async def test_a_run_nobody_watches_is_stopped_at_its_time_limit(repo, how):
    """Its process gone, the run is taken over by the next process that starts
    the plugin, and settled by the next run_task."""
    record = await unwatched(repo, "SLEEP 30")
    server = make_server(repo)
    server._save({**record, "started_at": time.time() - 2 * server.max_run_s})
    if how == "start_plugin":
        await server.start_plugin()
        await ended(server, record["run_id"])
    else:
        started, _ = await call(server, "run_task", task="x")
        assert started["state"] == "done", started
    await gone(record["pid"])
    assert server._load(record["run_id"])["state"] == "cancelled"


async def test_cancelling_a_run_that_ended_unseen_keeps_its_outcome(repo):
    record = await unwatched(repo, "SLEEP 0.5\nWRITE b.txt x")
    await gone(record["pid"])
    result, status = await call(make_server(repo), "cancel_run", run_id=record["run_id"])
    assert result["state"] == "done" and status.closing[0][0] == "end"


@pytest.mark.parametrize("reader, rung", [("s2", True), ("s1", False)])
async def test_the_session_that_asked_is_rung_whoever_ends_the_run(repo, monkeypatch, reader, rung):
    """The end is found by another process and read by another session: the
    session told "you are woken" is rung all the same -- unless it read the
    end itself."""
    rings = ring_recorder(monkeypatch)
    record = await unwatched(repo, "SLEEP 1")
    other = make_server(repo)
    assert json.loads(other._file(record["run_id"], "wake").read_text())["session_id"] == "s1"
    result, _ = await call(other, "get_run", session=reader, run_id=record["run_id"], wait_s=20)
    await ended(other, record["run_id"])
    # Rung or read, the wake is done with: no sweep looks at it again.
    wake = other._file(record["run_id"], "wake")
    assert not wake.exists()
    # A second look, in any process, rings no more -- also once the ringer is
    # gone, and also when the wake could not be removed.
    wake.write_text(json.dumps({"session_id": "s1", "user_id": "admin"}))
    lease = other._file(record["run_id"], "rung")
    if lease.exists():
        lease.write_text(json.dumps({**dead_process(), "done": True}))
    third = make_server(repo)
    await call(third, "get_run", session=reader, run_id=record["run_id"])
    await ended(third, record["run_id"])
    assert result["state"] == "done" and not wake.exists()
    assert [r[:2] for r in rings] == ([("s1", "admin")] if rung else [])


async def test_resume_settles_a_run_that_ended_unseen(repo):
    record = await unwatched(repo, "SLEEP 0.5\nWRITE b.txt x")
    await gone(record["pid"])
    result, _ = await call(make_server(repo), "run_task", task="WRITE c.txt y", resume=record["run_id"])
    assert result["state"] == "done" and {"A\tb.txt", "A\tc.txt"} <= set(result["changes"]["content"])


def test_kill_tree_returns_once_the_processes_are_gone():
    """On Windows the kill is asynchronous: finalizing right after it found the run alive."""
    procs = [subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) for _ in range(5)]
    try:
        for proc in procs:
            cli.kill_tree(proc.pid, cli.process_start(proc.pid))
            assert not alive(proc.pid)
    finally:
        for proc in procs:
            proc.kill()
            proc.wait()


async def test_cancelling_a_run_that_died_unseen_keeps_its_failure(repo):
    """A process already gone is not cancelled: its own end is the answer."""
    record = await unwatched(repo, "SLEEP 0.5\nDIE")
    await gone(record["pid"])
    result, _ = await call(make_server(repo), "cancel_run", run_id=record["run_id"])
    assert result["state"] == "failed" and result["details"]["content"] == ["boom"]


async def test_a_success_result_wins_over_a_stop_that_came_too_late(repo):
    """The stop can land between the process's end and the finalize."""
    record = await unwatched(repo, "SLEEP 0.5\nWRITE b.txt x")
    await gone(record["pid"])
    server = make_server(repo)
    server._stop(record["run_id"], "cancelled on request")
    assert server._finalize(record["run_id"])["state"] == "done"


def dead_process():
    """{pid, started} of a process that has ended."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    started = cli.process_start(proc.pid)
    proc.wait()
    return {"pid": proc.pid, "started": started, "instance": "gone"}


async def test_a_run_being_started_by_a_live_owner_is_left_alone(repo, data_root):
    """Between its first save and the launch a run has no pid yet: only its
    owner may end it, or a look from elsewhere records it as failed."""
    owner = make_server(repo)
    (data_root / "runs").mkdir(parents=True)
    owner._save({"run_id": "a1b2c3d4e5f6", "user_id": "admin", "workdir": "repo", "mode": "edit",
                 "state": "running", "started_at": time.time(), "owner": owner._me})
    owner._starting.add("a1b2c3d4e5f6")
    await owner._sweep()
    other = make_server(repo)
    await other._sweep()
    refused, _ = await call(other, "run_task", task="x")
    assert "a1b2c3d4e5f6" in refused["error"]
    result, _ = await call(other, "get_run", run_id="a1b2c3d4e5f6")
    assert result["state"] == "running" and other._load("a1b2c3d4e5f6")["state"] == "running"
    assert "a1b2c3d4e5f6" not in other._monitors


async def test_a_run_whose_owner_lives_is_not_taken_over(repo):
    owner = make_server(repo, wait_s=0.2)
    started, _ = await call(owner, "run_task", task="SLEEP 30")
    other = make_server(repo)
    await other.start_plugin()
    try:
        assert started["run_id"] not in other._monitors and started["run_id"] in owner._monitors
    finally:
        await other.stop_plugin()
        await call(owner, "cancel_run", run_id=started["run_id"])


async def test_the_sweep_takes_over_a_run_whose_owner_left_later(repo, monkeypatch):
    """The API started before the one-shot process that started the run."""
    monkeypatch.setattr(constants_module, "SWEEP_S", 0.2)
    api = make_server(repo)
    await api.start_plugin()
    try:
        # The run's own limit, set where it started: the instance taking it over applies that one.
        record = await unwatched(repo, "SLEEP 30", max_run_s=1)
        for _ in range(600):        # a sweep, a kill and a commit take seconds under load
            if api._load(record["run_id"])["state"] != "running":
                break
            await asyncio.sleep(0.1)
        assert api._load(record["run_id"])["state"] == "cancelled"
        await gone(record["pid"])
    finally:
        await api.stop_plugin()


async def test_an_ended_run_is_read_once_and_a_running_one_every_time(repo):
    """Every start and every sweep look for the runs still going, and the ended ones pile up by the thousand."""
    server = make_server(repo)
    ended, _ = await call(server, "run_task", task="WRITE b.txt hello")
    assert server._load(ended["run_id"])["state"] == "done", ended
    reads = []
    load = server._load
    server._load = lambda run_id: reads.append(run_id) or load(run_id)
    # What a start counts (max_parallel) and what a sweep looks at.
    assert await server._running() == []
    await server._sweep()
    await server._running()
    assert reads == [ended["run_id"]], reads
    reads.clear()
    going = await unwatched(repo, "SLEEP 30")
    # After the second instance: it read the ended record into the process's set, which it shares with this one.
    server._read_ended.clear()
    try:
        for _ in range(3):
            assert [r["run_id"] for r in server._unended()] == [going["run_id"]]
        assert reads.count(ended["run_id"]) == 1 and reads.count(going["run_id"]) == 3
    finally:
        server._load = load
        await call(server, "cancel_run", run_id=going["run_id"])
        await gone(going["pid"])


async def test_a_run_being_finalized_gets_no_new_owner(repo):
    """A sweep took over the run of a dead owner while another instance was writing its end: the new owner, saved
    after that end, made the run "running" again."""
    server = make_server(repo)
    ended, _ = await call(server, "run_task", task="WRITE b.txt hello")
    record = server._load(ended["run_id"])
    assert server._file(record["run_id"], "final").exists(), "fixture: the end was written under its claim"
    # As the sweep read it, just before the end was saved.
    record.update(state="running", owner=dead_process(), pid=None)
    server._save(record)
    await server._adopt(record)
    assert server._load(record["run_id"])["owner"]["instance"] == "gone"


async def test_a_ring_cut_short_is_rung_again(repo, monkeypatch):
    """A ringer stopped before the end (a restart while the session was held)
    leaves no lease; one that died leaves a lease of a dead holder."""
    rings = []

    async def slow_wake(system_config, session_id, user_id, what="", still_needed=None):
        rings.append(session_id)
        await asyncio.sleep(30)

    monkeypatch.setattr(ending_module, "wake_blocked", lambda *a, **k: "")
    monkeypatch.setattr(ending_module, "wake_session", slow_wake)
    first = make_server(repo, wait_s=0.2)
    started, _ = await call(first, "run_task", task="SLEEP 0.5")
    run_id = started["run_id"]
    for _ in range(600):        # run, commit and finalize take seconds under load
        if rings:
            break
        await asyncio.sleep(0.1)
    await first.stop_plugin()
    assert rings == ["s1"] and not first._file(run_id, "rung").exists()
    second = make_server(repo)
    second._ring(run_id)
    await asyncio.sleep(0.2)
    assert rings == ["s1", "s1"]
    await second.stop_plugin()
    # A ringer that died leaves its lease behind.
    first._file(run_id, "rung").write_text(json.dumps({**dead_process(), "done": False}))
    third = make_server(repo)
    third._ring(run_id)
    await asyncio.sleep(0.2)
    assert rings == ["s1", "s1", "s1"]
    await third.stop_plugin()


async def test_a_save_refused_after_the_launch_kills_the_run(repo, monkeypatch):
    """Answered "not started", the run must not go on."""
    launched = []
    launch = cli.launch

    def recording_launch(*args):
        launched.append(launch(*args))
        return launched[-1]

    monkeypatch.setattr(cli, "launch", recording_launch)
    server = make_server(repo)
    saves = []
    save = server._save

    def refusing_save(record):
        saves.append(record.get("pid"))
        if record.get("pid"):
            raise PermissionError(13, "sharing violation")
        save(record)

    server._save = refusing_save
    result, _ = await call(server, "run_task", task="SLEEP 30")
    assert "not started" in result["error"]
    await gone(launched[0].pid)


def test_a_save_waits_out_a_sharing_violation(repo, data_root, monkeypatch):
    server = make_server(repo)
    (data_root / "runs").mkdir(parents=True)
    replace, refused = os.replace, []

    def flaky(src, dst):
        if len(refused) < 3:
            refused.append(dst)
            raise PermissionError(13, "sharing violation")
        replace(src, dst)

    monkeypatch.setattr(server_module.os, "replace", flaky)
    server._save({"run_id": "a1b2c3d4e5f6", "state": "done"})
    assert server._load("a1b2c3d4e5f6")["state"] == "done" and len(refused) == 3


async def test_an_orphan_is_taken_over_by_one_instance_only(repo):
    """Both instances read the orphan before either has taken it over."""
    record = await unwatched(repo, "SLEEP 30")
    first, second = make_server(repo), make_server(repo)
    await first._adopt(record)
    await second._adopt(record)
    try:
        assert [record["run_id"] in s._monitors for s in (first, second)] == [True, False]
    finally:
        await call(first, "cancel_run", run_id=record["run_id"])
        await first.stop_plugin()


async def test_a_cancel_from_elsewhere_waits_for_the_owner_to_end_it(repo):
    owner = make_server(repo, wait_s=0.2)
    started, _ = await call(owner, "run_task", task="SLEEP 30")
    result, _ = await call(make_server(repo), "cancel_run", run_id=started["run_id"])
    assert result["state"] == "cancelled" and "cancelled on request" in result["note"]


def test_a_read_waits_out_a_replace_under_way(repo, data_root, monkeypatch):
    """Windows refuses a read while another task replaces the record."""
    server = make_server(repo)
    (data_root / "runs").mkdir(parents=True)
    server._save({"run_id": "a1b2c3d4e5f6", "state": "done"})
    read, refused = Path.read_text, []

    def flaky(self, *args, **kwargs):
        if self.suffix == ".json" and len(refused) < 3:
            refused.append(self)
            raise PermissionError(13, "sharing violation")
        return read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", flaky)
    assert server._load("a1b2c3d4e5f6")["state"] == "done" and len(refused) == 3


async def test_a_look_at_a_run_whose_record_is_gone_says_so(repo, data_root):
    server = make_server(repo)
    (data_root / "runs").mkdir(parents=True)
    server._save({"run_id": "a1b2c3d4e5f6", "user_id": "admin", "state": "running"})
    server._file("a1b2c3d4e5f6", "json").unlink()
    assert (await server._settle("a1b2c3d4e5f6"))["note"] == "the record is gone"


async def test_a_run_whose_finalize_died_is_ended_once_the_claim_is_stale(repo, data_root):
    """Its owner died while finalizing: the fresh claim holds every sweep off
    until it is stale -- the sweeps before must not use up the takeover."""
    server = make_server(repo)
    (data_root / "runs").mkdir(parents=True)
    run_id = "a1b2c3d4e5f6"
    dead = dead_process()
    server._save({"run_id": run_id, "user_id": "admin", "workdir": "repo", "mode": "plan", "state": "running",
                  "started_at": time.time(), "owner": dead, "pid": dead["pid"], "pid_started": dead["started"]})
    server._file(run_id, "final").touch()
    await server._sweep()
    await server._sweep()
    assert server._load(run_id)["state"] == "running"
    old = time.time() - 2 * constants_module.STALE_CLAIM_S
    os.utime(server._file(run_id, "final"), (old, old))
    await server._sweep()
    assert server._load(run_id)["state"] == "failed"


async def test_a_failing_sweep_leaves_the_sweeping_going(repo, monkeypatch):
    """The first sweep in start_plugin and every later one in the loop."""
    monkeypatch.setattr(constants_module, "SWEEP_S", 0.02)
    server = make_server(repo)
    failed = []

    async def broken():
        failed.append(1)
        raise PermissionError(13, "sharing violation")

    monkeypatch.setattr(server, "_sweep", broken)
    await server.start_plugin()
    try:
        for _ in range(250):
            if len(failed) >= 4:
                break
            await asyncio.sleep(0.02)
        assert len(failed) >= 4 and not server._sweeper.done()
    finally:
        await server.stop_plugin()


@pytest.mark.parametrize("why", ["woken", "blocked", "lease unreadable"])
async def test_a_process_that_cannot_ring_leaves_the_ring_to_one_that_can(repo, monkeypatch, why):
    rings = ring_recorder(monkeypatch)
    record = await unwatched(repo, "SLEEP 0.3")
    await gone(record["pid"])
    server = make_server(repo)
    server._file(record["run_id"], "wake").write_text(json.dumps({"session_id": "s1", "user_id": "admin"}))
    await server._settle(record["run_id"])
    await ended(server, record["run_id"])
    assert len(rings) == 1
    # As if the ring had not got through yet.
    server._file(record["run_id"], "wake").write_text(json.dumps({"session_id": "s1", "user_id": "admin"}))
    if why == "woken":
        monkeypatch.setattr(ending_module, "woken_process", lambda: 1)
    elif why == "blocked":
        monkeypatch.setattr(ending_module, "wake_blocked", lambda *a, **k: "waking is switched off")
    else:
        def refused(*args):
            raise PermissionError(13, "sharing violation")
        monkeypatch.setattr(files_module, "_claim", refused)
    server._file(record["run_id"], "rung").unlink(missing_ok=True)
    server._ring(record["run_id"])
    await ended(server, record["run_id"])
    assert len(rings) == 1 and not server._file(record["run_id"], "rung").exists()


async def test_a_one_shot_process_rings_for_a_run_that_has_ended(repo, monkeypatch):
    """The one-shot mark refuses work that would die with the process, not the ring for work that is over."""
    rings = ring_recorder(monkeypatch)
    monkeypatch.setattr(ending_module, "wake_blocked", wake_module.wake_blocked)
    monkeypatch.setattr(wake_module, "_ruled_out", lambda *a: "")
    record = await unwatched(repo, "SLEEP 0.3")
    await gone(record["pid"])
    server = make_server(repo)
    server._file(record["run_id"], "wake").write_text(json.dumps({"session_id": "s1", "user_id": "admin"}))
    wake_module.process_ends_with_its_run()
    try:
        assert "ends with its run" in wake_module.wake_blocked(None, "s1", "admin"), "the mark was not set"
        await server._settle(record["run_id"])
        await ended(server, record["run_id"])
    finally:
        wake_module.process_ends_with_its_run(False)
    assert len(rings) == 1


def test_a_claim_whose_write_fails_leaves_nothing_behind(tmp_path):
    """An empty lease would hold every later ring off."""
    class Unwritable(str):
        def encode(self, *args, **kwargs):
            raise OSError(28, "no space left on device")

    with pytest.raises(OSError):
        files_module._claim(tmp_path / "x.rung", Unwritable("{}"))
    assert not (tmp_path / "x.rung").exists()


@pytest.mark.parametrize("age_s, rung", [(1, False), (60, True)])
async def test_an_empty_lease_is_taken_over_once_it_is_stale(repo, monkeypatch, age_s, rung):
    """A ringer that died between creating its lease and writing it."""
    rings = ring_recorder(monkeypatch)
    record = await unwatched(repo, "SLEEP 0.3")
    await gone(record["pid"])
    server = make_server(repo)
    # Ended first: finalizing takes seconds under load, the lease's age must be the one it rings with.
    assert server._finalize(record["run_id"])["state"] == "done"
    lease = server._file(record["run_id"], "rung")
    lease.write_text("")
    old = time.time() - age_s
    os.utime(lease, (old, old))
    server._ring(record["run_id"])
    await ended(server, record["run_id"])
    assert len(rings) == (1 if rung else 0)


async def test_a_cancel_before_the_launch_stops_the_run_once_it_is_there(repo, monkeypatch):
    """Between the first save and the launch a run has no process to kill:
    the stop waits on disk, and the owner's monitor carries it out."""
    release = threading.Event()
    launch = cli.launch

    def held_launch(*args):
        release.wait(20)
        return launch(*args)

    monkeypatch.setattr(cli, "launch", held_launch)
    # The cancel waits for the owner's end; a worktree and a commit take long under load.
    monkeypatch.setattr(constants_module, "CLAIM_WAIT_S", 120)
    owner = make_server(repo, wait_s=0.2)
    starting = asyncio.create_task(call(owner, "run_task", task="SLEEP 30"))
    try:
        records = []
        for _ in range(1200):
            records = owner._records()
            if records:
                break
            await asyncio.sleep(0.05)
        run_id = records[0]["run_id"]
        assert not records[0].get("pid")
        cancelling = asyncio.create_task(call(make_server(repo), "cancel_run", run_id=run_id))
        for _ in range(100):
            if owner._file(run_id, "cancel").exists():
                break
            await asyncio.sleep(0.05)
    finally:
        release.set()
    await starting
    result, _ = await cancelling
    assert result["state"] == "cancelled" and "cancelled on request" in result["note"]


def test_a_record_without_a_worktree_commits_nothing_where_the_process_runs(repo, data_root, tmp_path, monkeypatch):
    """A hand-made or broken record: git must not run in the process's own
    directory -- a test run's is the developer's checkout."""
    here = tmp_path / "checkout"
    here.mkdir()
    git(here, "init", "-q")
    (here / "loose.txt").write_text("x\n", encoding="utf-8")
    monkeypatch.chdir(here)
    server = make_server(repo)
    (data_root / "runs").mkdir(parents=True)
    server._save({"run_id": "a1b2c3d4e5f6", "user_id": "admin", "mode": "edit", "base": "HEAD", "state": "running",
                  "git_dir": str(here / ".git")})
    assert server._finalize("a1b2c3d4e5f6")["state"] == "failed"
    assert git(here, "status", "--porcelain") == "?? loose.txt\n"


async def test_a_task_that_is_no_valid_text_is_refused_before_anything_is_made(repo, data_root):
    """A lone surrogate (a broken escape in the tool call) would fail only
    after the worktree and the branch exist."""
    result, status = await call(make_server(repo), "run_task", task=json.loads('"WRITE b.txt x \\ud83d"'))
    assert "not valid text" in result["error"] and status.closing[0][0] == "error"
    assert not (data_root / "worktrees").exists()


async def test_a_git_error_is_quoted_in_details_not_in_the_note(repo):
    """git's message can name a file the run created: it is the run's words."""
    record = await unwatched(repo, "SLEEP 0.3\nWRITE b.txt x")
    await gone(record["pid"])
    (Path(record["git_dir"]) / "index.lock").write_text("", encoding="utf-8")
    result, _ = await call(make_server(repo), "get_run", run_id=record["run_id"])
    assert result["note"].startswith("not committed, the changes are in the worktree")
    assert "index.lock" not in result["note"]
    assert result["details"]["untrusted"] is True and any("index.lock" in d for d in result["details"]["content"])


async def test_a_ring_whose_lease_cannot_be_marked_done_is_not_rung_again(repo, monkeypatch):
    """The wake goes first: a lease left "not done" by a failed write rings no
    second time once its holder is gone."""
    rings = ring_recorder(monkeypatch)
    record = await unwatched(repo, "SLEEP 0.3")
    await gone(record["pid"])
    run_id, server = record["run_id"], make_server(repo)
    write = Path.write_text

    def refusing(self, *args, **kwargs):
        if self.suffix == ".rung":
            raise PermissionError(13, "sharing violation")
        return write(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", refusing)
    await server._settle(run_id)
    await ended(server, run_id)
    monkeypatch.setattr(Path, "write_text", write)
    assert len(rings) == 1 and not server._file(run_id, "wake").exists()
    server._file(run_id, "rung").write_text(json.dumps({**dead_process(), "done": False}))
    other = make_server(repo)
    other._ring(run_id)
    await ended(other, run_id)
    assert len(rings) == 1


async def test_no_fsmonitor_runs_when_the_plugin_commits(tmp_path):
    """A configured fsmonitor would run a program in ScarabHive's process."""
    repo = fresh_repo(tmp_path / "repo")
    marker, monitor = tmp_path / "fsmonitor_ran", tmp_path / "fsmonitor.sh"
    # Only once the run has written its file: the worktree is made with the operator's own config.
    monitor.write_text(f"#!/bin/sh\n[ -f trigger ] && echo ran > '{marker.as_posix()}'\nexit 1\n",
                       encoding="utf-8", newline="\n")
    os.chmod(monitor, 0o755)
    git(repo, "config", "core.fsmonitor", monitor.as_posix())
    (repo / "trigger").write_text("x\n", encoding="utf-8")
    git(repo, "status", "--porcelain")
    assert marker.exists()
    marker.unlink()
    (repo / "trigger").unlink()
    result, _ = await call(make_server(repo), "run_task", task="WRITE trigger x")
    assert result["commit"] and not marker.exists()


async def test_a_long_hidden_list_is_capped(repo, data_root):
    server = make_server(repo)
    (data_root / "runs").mkdir(parents=True)
    server._save({"run_id": "a1b2c3d4e5f6", "user_id": "admin", "state": "done",
                  "hidden": [f"f{i}.txt" for i in range(60)]})
    result, _ = await call(server, "get_run", run_id="a1b2c3d4e5f6")
    assert len(result["hidden"]) == 51 and result["hidden"][-1] == "... 10 more"



@pytest.mark.parametrize("breaks", ["hiding the secrets", "starting claude code", "the worktree is gone",
                                    "an add killed holding its lock", "a remove stopped past its .git file"])
async def test_a_run_that_did_not_start_leaves_no_worktree_or_branch(tmp_path, monkeypatch, breaks):
    """Answered "not started", nothing names the worktree and branch it had made -- and the
    cleanup touches no other worktree, not even one whose folder is missing just now. A worktree
    add that timed out was killed holding git's "initializing" lock: git removes that one itself
    (the hand path is broken for that case). A remove stopped halfway took the .git file already,
    and git refuses the rest: that worktree goes as well."""
    repo = fresh_repo(tmp_path / "repo")
    git(repo, "worktree", "add", "-q", "-b", "mine", str(tmp_path / "mine"))
    (tmp_path / "mine").rename(tmp_path / "unmounted")
    server = make_server(repo)
    server.workdirs["repo"]["exclude"] = ["a.txt"]

    def broken(*args, **kwargs):
        for made in (server._root() / "worktrees").glob("*"):
            if breaks == "the worktree is gone":
                shutil.rmtree(made)
            elif breaks in ("an add killed holding its lock", "a remove stopped past its .git file"):
                git(repo, "worktree", "lock", "--reason", "initializing", str(made))
                if breaks == "a remove stopped past its .git file":
                    (repo / ".git" / "worktrees" / made.name / "index.lock").touch()
                    (made / ".git").unlink()
        raise OSError("broken on purpose")

    def no_hand_path(*args, **kwargs):
        raise AssertionError("git refused a worktree it removes itself")

    if breaks == "an add killed holding its lock":
        monkeypatch.setattr(git_worktree, "_drop_worktree_entry", no_hand_path)
    if breaks == "starting claude code":
        monkeypatch.setattr(cli, "launch", broken)
    else:
        monkeypatch.setattr(git_worktree, "secret_values", broken)
    result, _ = await call(server, "run_task", task="WRITE b.txt hello")
    assert "not started" in result["error"] and "broken on purpose" in result["error"]
    assert git(repo, "branch", "--list", "coding_cli/*").strip() == ""
    listed = git(repo, "worktree", "list", "--porcelain")
    assert listed.count("worktree ") == 2 and "mine" in listed and "coding_cli" not in listed
    assert not any((server._root() / "worktrees").glob("*"))
    for record in server._records():
        assert record["state"] == "failed" and not {"worktree", "branch", "base"} & set(record), record


def test_a_git_timeout_ends_what_git_started_too(tmp_path):
    """subprocess.run kills git alone and waits for its pipes: a hook or filter
    git started held them, and a 1 s timeout waited as long as that ran."""
    repo = fresh_repo(tmp_path / "repo")
    pidfile, child = tmp_path / "child.pid", tmp_path / "child.py"
    child.write_text(f"import os, time\nopen({str(pidfile)!r}, 'w').write(str(os.getpid()))\ntime.sleep(30)\n",
                     encoding="utf-8")
    alias = f'alias.slow=!"{Path(sys.executable).as_posix()}" "{child.as_posix()}"'
    started = time.monotonic()
    with pytest.raises(git_worktree.GitError, match="timed out"):
        git_worktree.git(repo, "slow", timeout=1.5, pinned=["-c", alias])
    assert time.monotonic() - started < 10
    assert not alive(int(pidfile.read_text()))


# ── MCP servers per workdir, structured output (M-CC-10) ──

TOKEN = "mcp-token-3f9a1c0b7e21"
SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}


def mcp_server(repo, servers, names, **config):
    """A server whose workdir names MCP servers of the system config."""
    system = AgentSystemConfig(external_servers=MCPServersConfig(remote_servers=servers))
    workdirs = {"repo": {"path": str(repo), "exclude": ["config/secrets.env"], "mcp_servers": names},
                "plain": {"path": str(repo)}}
    return make_server(repo, system, workdirs=workdirs, **config)


async def test_a_workdirs_mcp_servers_load_and_their_auth_is_only_in_the_childs_environment(repo, data_root, log):
    servers = {"remote_mcp": RemoteMCPConfig(url="http://mcp.example:8768/mcp", enabled=True,
                                          auth=MCPAuthConfig(type="bearer", bearer_token=TOKEN)),
               "events": RemoteMCPConfig(url="http://events.example/sse", enabled=True, transport="sse")}
    server = mcp_server(repo, servers, ["remote_mcp", "events"], wait_s=0.2, allowed_commands=["pytest:*"])
    started, _ = await call(server, "run_task", task="SLEEP 30", workdir="repo", max_run_minutes=30)
    try:
        proc = psutil.Process(server._load(started["run_id"])["pid"])
        argv, env = proc.cmdline(), proc.environ()
        mcp = Path(argv[argv.index("--mcp-config") + 1])
        config = json.loads(mcp.read_text(encoding="utf-8"))
        for _ in range(100):        # its log, before the run is stopped
            if Path(os.environ["FAKE_CLAUDE_LOG"]).exists():
                break
            await asyncio.sleep(0.1)
    finally:
        answer, _ = await call(server, "cancel_run", run_id=started["run_id"])
    # A run that asks no limit: the instance's.
    plain, _ = await call(server, "run_task", task="SLEEP 30", workdir="repo")
    try:
        plain_env = psutil.Process(server._load(plain["run_id"])["pid"]).environ()
    finally:
        await call(server, "cancel_run", run_id=plain["run_id"])
    assert plain_env["CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT"] == str(round(server.max_run_s * 1000)), plain_env
    assert plain_env["MCP_TOOL_TIMEOUT"] == str(round(server.max_run_s * 1000)), plain_env
    assert env["CODING_CLI_MCP_0"] == f"Bearer {TOKEN}" and "CODING_CLI_MCP_1" not in env
    # A tool may stay silent as long as the run may last -- here the call's 30 min --, not Claude Code's 5 min.
    assert env["CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT"] == str(30 * 60 * 1000) != str(round(server.max_run_s * 1000))
    # Nor at a minute, Claude Code's limit for a call to an HTTP server: the gateway answers when the tool is done.
    assert env["MCP_TOOL_TIMEOUT"] == str(30 * 60 * 1000)
    # Read at the start; once the run ended, a key in a url's path is no longer on disk.
    assert mcp == server._file(started["run_id"], "mcp.json") and not mcp.exists()
    assert config == {"mcpServers": {
        "remote_mcp": {"type": "http", "url": "http://mcp.example:8768/mcp",
                    "headers": {"Authorization": "${CODING_CLI_MCP_0}"}},
        "events": {"type": "sse", "url": "http://events.example/sse", "headers": {}}}}
    # One list, ended by the next flag: the shell's commands and the servers' tools.
    shell = cli_claude.shell_tool()
    assert argv.count("--allowedTools") == 1 and "--strict-mcp-config" in argv and "--restricted" in argv
    assert argv[argv.index("--allowedTools") + 1:argv.index("--disallowedTools")] == [
        f"{shell}(pytest:*)", "mcp__remote_mcp", "mcp__events"]
    # Not on disk, not in argv, not in the answer.
    assert TOKEN not in " ".join(argv) and TOKEN not in json.dumps(answer)
    for path in [*(data_root / "runs").iterdir(), Path(os.environ["FAKE_CLAUDE_LOG"])]:
        assert TOKEN not in path.read_text(encoding="utf-8", errors="replace"), path
    # A workdir without servers stays as it was. Read while it runs, as above: the run's file goes with its end.
    bare, _ = await call(server, "run_task", task="SLEEP 30", workdir="plain")
    try:
        proc = psutil.Process(server._load(bare["run_id"])["pid"])
        argv, env = proc.cmdline(), proc.environ()
        config = json.loads(Path(argv[argv.index("--mcp-config") + 1]).read_text(encoding="utf-8"))
    finally:
        await call(server, "cancel_run", run_id=bare["run_id"])
    assert config == {"mcpServers": {}}
    assert "mcp__remote_mcp" not in argv and not any(n.startswith("CODING_CLI_MCP") for n in env)


async def test_plan_mode_loads_no_mcp_server(repo, log):
    """Plan only reads; a server's tools could write."""
    server = mcp_server(repo, {"remote_mcp": RemoteMCPConfig(url="http://h/mcp", enabled=True)}, ["remote_mcp"])
    await call(server, "run_task", task="look", mode="plan", workdir="repo")
    argv = log()["argv"]
    assert json.loads(Path(argv[argv.index("--mcp-config") + 1]).read_text()) == {"mcpServers": {}}
    assert "--allowedTools" not in argv


@pytest.mark.parametrize("name, cfg", [
    ("remote_mcp", None), ("remote_mcp", RemoteMCPConfig(url="http://h/mcp", enabled=False)),
    ("remote_mcp", RemoteMCPConfig(url="", enabled=True)),
    ("remote_mcp", RemoteMCPConfig(url="http://h/mcp", enabled=True, transport="stdio", command="x")),
    ("remote_mcp", RemoteMCPConfig(url="http://h/mcp", enabled=True, transport="local", command="x")),
    ("remote_mcp", RemoteMCPConfig(url="http://h/mcp", enabled=True, transport="htpp")),
    ("remote_mcp", RemoteMCPConfig(url="http://user:pw@h/mcp", enabled=True)),
    ("remote_mcp", RemoteMCPConfig(url="http://h/mcp?api_key=k3y", enabled=True)),
    ("a,Bash", RemoteMCPConfig(url="http://h/mcp", enabled=True))])
def test_a_workdir_naming_an_unusable_mcp_server_is_skipped(repo, name, cfg):
    server = mcp_server(repo, {name: cfg} if cfg else {}, [name])
    assert set(server.workdirs) == {"plain"}


async def test_a_json_schema_brings_a_structured_output_and_the_cost(repo, log):
    server = make_server(repo)
    result, _ = await call(server, "run_task", task='OUTPUT {"n": 3}', json_schema=SCHEMA)
    argv = log()["argv"]
    assert json.loads(argv[argv.index("--json-schema") + 1]) == SCHEMA
    assert result["output"] == {"untrusted": True, "content": {"n": 3}} and result["cost_usd"] == 0.07
    assert server._load(result["run_id"])["json_schema"] == SCHEMA
    # Cut, it would match the schema no more: dropped, and the note says so.
    big, _ = await call(server, "run_task", task=f'OUTPUT {{"n": "{"x" * 13_000}"}}', json_schema=SCHEMA)
    assert big["state"] == "done" and "output" not in big and "dropped" in big["note"]
    # Counted in characters: 7,000 umlauts are 42,000 as \u escapes.
    umlauts, _ = await call(server, "run_task", task=f'OUTPUT {{"n": "{"ä" * 7_000}"}}', json_schema=SCHEMA)
    assert umlauts["output"]["content"] == {"n": "ä" * 7_000} and not umlauts.get("note")


async def test_a_resume_keeps_the_schema_unless_it_gives_one(repo, log):
    server = make_server(repo)
    first, _ = await call(server, "run_task", task="x", json_schema=SCHEMA)
    second, _ = await call(server, "run_task", task="y", resume=first["run_id"])
    argv = log()["argv"]
    assert json.loads(argv[argv.index("--json-schema") + 1]) == SCHEMA and second["output"]["content"] == {"done": True}
    third, _ = await call(server, "run_task", task="z", resume=second["run_id"], json_schema={"type": "object"})
    argv = log()["argv"]
    assert json.loads(argv[argv.index("--json-schema") + 1]) == {"type": "object"}
    # What a resume inherits is checked as what it is given: a record holding NaN (no JSON) is refused.
    server._save({**server._load(third["run_id"]), "json_schema": {"maximum": float("nan")}})
    refused, _ = await call(server, "run_task", task="w", resume=third["run_id"])
    assert refused["error"].startswith("json_schema:")


def test_nan_never_reaches_the_command_line():
    with pytest.raises(ValueError):
        cli_claude.build_command(["claude"], mode="edit", mcp_config=Path("m.json"), json_schema={"maximum": float("inf")})


# Under 20,000 as JSON, but its escaped quotes take 36,000 on a Windows command line.
def nested(depth):
    value = {}
    for _ in range(depth - 1):
        value = {"a": value}
    return value


@pytest.mark.parametrize("schema", ["{}", [SCHEMA], {"description": "x" * 20_000}, {"d": '"' * 9_000},
                                    {"maximum": float("nan")}, nested(101)])
async def test_a_schema_that_is_no_object_or_too_long_is_refused(repo, data_root, schema):
    result, status = await call(make_server(repo), "run_task", task="x", json_schema=schema)
    assert result["error"].startswith("json_schema:") and status.closing[0][0] == "error"
    assert not (data_root / "worktrees").exists()


async def test_max_task_chars_bounds_the_task(repo):
    result, _ = await call(make_server(repo, max_task_chars=1_500), "run_task", task="x" * 1_501)
    assert result["error"] == "task: 1501 characters, at most 1500 (coding_cli max_task_chars)"
    assert [make_server(repo, max_task_chars=v).max_task_chars for v in (None, 10, 10**9)] == [20_000, 1_000, 1_000_000]


async def test_max_output_chars_bounds_the_structured_output(repo):
    server = make_server(repo, max_output_chars=14_000)
    kept, _ = await call(server, "run_task", task=f'OUTPUT {{"n": "{"x" * 13_000}"}}', json_schema=SCHEMA)
    assert kept["output"]["content"] == {"n": "x" * 13_000} and not kept.get("note")
    big, _ = await call(server, "run_task", task=f'OUTPUT {{"n": "{"x" * 15_000}"}}', json_schema=SCHEMA)
    assert "output" not in big and "is over 14000 and was dropped" in big["note"]
    assert [make_server(repo, max_output_chars=v).max_output_chars for v in (None, 10, 10**9)] == [12_000, 1_000, 100_000]


def test_shell_commands_beside_mcp_servers_are_warned_of(repo, caplog):
    """Every allowed command inherits the environment that holds the servers' tokens."""
    servers = {"remote_mcp": RemoteMCPConfig(url="http://h/mcp", enabled=True)}
    with caplog.at_level(logging.WARNING, logger=server_module.__name__):
        mcp_server(repo, servers, ["remote_mcp"])
        assert "inherits the environment" not in caplog.text
        mcp_server(repo, servers, ["remote_mcp"], allowed_commands=["pytest:*"])
    assert "inherits the environment" in caplog.text


async def test_a_broken_escape_ends_the_run_and_reaches_nobody(repo):
    """A lone surrogate from the stream failed the record's save -- the run stayed "running" for good -- and,
    passed on, the framework's UTF-8 stream of the answer. Replaced as a decoder replaces a broken byte."""
    server = make_server(repo)
    result, _ = await call(server, "run_task", task='OUTPUT {"n": "\\ud83d"}', json_schema=SCHEMA)
    assert result["state"] == "done" and result["output"]["content"] == {"n": "\ufffd"}
    json.dumps(result, ensure_ascii=False).encode("utf-8")
    # The model's schema is no stream: its record is saved all the same.
    schema, _ = await call(server, "run_task", task="x", json_schema={"description": "broken \ud83d"})
    assert schema["state"] == "done"


# ── instances, and runs whose call never answered ──

async def test_max_parallel_goes_up_to_fifty(repo):
    """A cap of 8 refused the ninth run, and a caller's chain moved it to its next, paid link."""
    assert make_server(repo, max_parallel=51).max_parallel == 50
    server = make_server(repo, max_parallel=9, wait_s=0.2)
    started = [(await call(server, "run_task", task="SLEEP 30"))[0] for _ in range(9)]
    try:
        assert [run.get("state") for run in started] == ["running"] * 9, started
        refused, _ = await call(server, "run_task", task="x")
        assert "9 run(s) still going" in refused["error"]
    finally:
        for run in started:
            await call(server, "cancel_run", run_id=run["run_id"])


async def test_no_run_starts_below_the_memory_floor(repo, monkeypatch, tmp_path):
    """max_parallel counts one instance: only this floor keeps the sum of all from killing the API."""
    server = make_server(repo, max_parallel=2)
    floor, read = constants_module.MIN_AVAILABLE_MEMORY_MB, request_module._available_memory_mb
    monkeypatch.setattr(request_module, "_available_memory_mb", lambda: floor - 1)
    refused, _ = await call(server, "run_task", task="x")
    assert refused["error"].startswith("not started: only"), refused
    # busy like a full instance, and said to be memory by a field: a model call waits for this one (llm_coding_cli)
    assert (refused["code"], refused["memory_mb"]) == ("busy", floor - 1), refused
    for available in (floor, None):  # at the floor, and where the system does not say
        monkeypatch.setattr(request_module, "_available_memory_mb", lambda value=available: value)
        started, _ = await call(server, "run_task", task="x")
        assert started["state"] == "done", started

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       20971520 kB\nMemFree:         1024 kB\nMemAvailable:    5242880 kB\n")
    gone = str(tmp_path / "gone")
    assert read(str(meminfo), own_cgroup=gone) == 5120  # Available, not Free or Total
    assert read(gone, own_cgroup=gone) is None

    # A service limit below the machine's: the room under it counts, droppable page cache included.
    group = tmp_path / "cg" / "system.slice" / "api.service"
    group.mkdir(parents=True)
    (tmp_path / "self_cgroup").write_text("0::/system.slice/api.service\n")
    (group / "memory.max").write_text(f"{16 * 1024 ** 3}\n")
    (group / "memory.current").write_text(f"{15 * 1024 ** 3}\n")
    (group / "memory.stat").write_text(f"anon 1\ninactive_file {512 * 1024 ** 2}\nactive_file 1\n")
    args = dict(cgroup_root=str(tmp_path / "cg"), own_cgroup=str(tmp_path / "self_cgroup"))
    assert read(str(meminfo), **args) == 1024 + 512
    assert read(gone, **args) == 1536  # the cgroup alone, where /proc/meminfo is missing
    (group / "memory.max").write_text("max\n")
    assert read(str(meminfo), **args) == 5120  # no limit: the machine's figure


async def test_each_instance_counts_and_reaches_only_its_own_runs(repo):
    """All instances share the data folder: a production run (max_parallel 6) took the chat
    instance's only slot, and a chat run one of production's."""
    chat, producer = make_server(repo), make_server(repo, name="producer_cli", wait_s=0.2)
    started, _ = await call(producer, "run_task", task="SLEEP 30")
    try:
        assert producer._load(started["run_id"])["instance_name"] == "producer_cli"
        own, _ = await call(chat, "run_task", task="x")
        assert own["state"] == "done", own
        refused, _ = await call(producer, "run_task", task="x")
        assert started["run_id"] in refused["error"]
        for tool in ("get_run", "cancel_run"):
            other, _ = await call(chat, tool, run_id=started["run_id"])
            assert "no run" in other["error"], tool
    finally:
        await call(producer, "cancel_run", run_id=started["run_id"])
    # A record from before the name was kept counts for every instance.
    legacy = "a1b2c3d4e5f6"
    chat._save({"run_id": legacy, "user_id": "admin", "workdir": "repo", "mode": "edit", "state": "running",
                "started_at": time.time(), "owner": chat._me})
    chat._starting.add(legacy)
    for server in (chat, producer):
        refused, _ = await call(server, "run_task", task="x")
        assert legacy in refused.get("error", ""), refused


@pytest.mark.parametrize("answered, how", [(True, "sweep"), (False, "sweep"), (False, "get_run"),
                                           ("legacy", "sweep")])
async def test_a_run_whose_call_never_answered_is_stopped_once_taken_over(repo, answered, how):
    """A restart while run_task waited: its caller got no run id and went on without it -- a stategraph
    hands the job to an agent on the same Scarab server, two producers on one server. A run that answered
    with its id goes on, and so does one recorded before answers were marked."""
    record = await unwatched(repo, "SLEEP 30")
    run_id, other = record["run_id"], make_server(repo)
    assert other._file(run_id, "answered").exists()
    if answered is not True:
        other._file(run_id, "answered").unlink()
    if answered == "legacy":
        other._save({k: v for k, v in other._load(run_id).items() if k != "instance_name"})
    try:
        if how == "sweep":
            await other._sweep()
        else:
            await call(other, "get_run", run_id=run_id)
        if answered is False:
            await gone(record["pid"])
            final = other._load(run_id)
            assert final["state"] == "cancelled" and "never answered" in final["note"], final
        else:
            assert run_id in other._monitors and alive(record["pid"], record["pid_started"])
    finally:
        await call(other, "cancel_run", run_id=run_id)
        await other.stop_plugin()


# ── second review ──

async def test_a_tool_the_servers_entry_blocks_stays_refused(repo, log):
    """mcp_servers.yaml blocks a tool whatever an allowlist says: approving the server must not reach it. In
    Claude Code a deny rule wins over every allow rule; a name is written as Claude Code writes it."""
    servers = {"remote_mcp": RemoteMCPConfig(url="http://h/mcp", enabled=True,
                                          tools=ToolConfig(blocked=["delete_project", "odd.name x"]))}
    await call(mcp_server(repo, servers, ["remote_mcp"]), "run_task", task="x", workdir="repo")
    argv = log()["argv"]
    assert argv[argv.index("--allowedTools") + 1:argv.index("--disallowedTools")] == ["mcp__remote_mcp"]
    assert argv[argv.index("--disallowedTools") + 1:argv.index("--tools")] == [
        "mcp__remote_mcp__delete_project", "mcp__remote_mcp__odd_name_x", *cli_claude.secret_rules()]


class BrokenStatus(Status):
    """A status channel that breaks after its first line (a closed stream): the run's watch ends early."""

    async def progress(self, message, meta=None):
        await super().progress(message, meta)
        if len(self.progress_lines) > 1:
            raise RuntimeError("status channel gone")


@pytest.mark.parametrize("how", ["broken status", "plugin stopped"])
async def test_a_run_whose_call_answered_early_goes_on_when_taken_over(repo, monkeypatch, how):
    """The call answered with the run id although the run's watch had ended -- the next sweep must watch it
    on, not stop it as one whose call never answered."""
    params = {"task": "WRITE b.txt x\nSLEEP 30", "_user_id": "admin", "_session_id": "s1"}
    if how == "broken status":
        # A sub-agent's session: a run going is answered as such, its watch dead or not -- never with a wake.
        monkeypatch.setattr(ending_module, "wake_blocked", lambda *a, **k: "")
        monkeypatch.setattr(ending_module, "presence_for", lambda cfg: SubAgentPresence())
        server = taker = make_server(repo, wait_s=5)
        answer = await server.run_task({**params, "_status": BrokenStatus()})
        assert answer["wake"] is False and "sub-agent" in answer["wake_note"], answer
    else:
        server, taker = make_server(repo, wait_s=0.2), make_server(repo)
        entered, release = asyncio.Event(), asyncio.Event()

        async def held(session_id, user_id):
            entered.set()
            await release.wait()
            return False

        server._is_sub_agent = held
        answering = asyncio.create_task(server.run_task({**params, "_status": Status()}))
        await entered.wait()
        await server.stop_plugin()
        release.set()
        answer = await answering
    run_id = answer["run_id"]
    record = server._load(run_id)
    try:
        assert answer["state"] == "running" and "wake" in answer and alive(record["pid"], record["pid_started"]), answer
        await taker._sweep()
        assert run_id in taker._monitors and alive(record["pid"], record["pid_started"])
    finally:
        await call(taker, "cancel_run", run_id=run_id)
        await taker.stop_plugin()


async def test_every_hint_names_the_instances_own_get_run(repo, monkeypatch):
    """An instance's tools reach only its own runs: coding_cli_get_run refuses a producer_cli run."""
    monkeypatch.setattr(constants_module, "CLAIM_WAIT_S", 0)
    owner = make_server(repo, name="producer_cli", wait_s=0.2)
    started, _ = await call(owner, "run_task", task="SLEEP 30")
    notes = [started["wake_note"]]
    ring_recorder(monkeypatch)
    notes.append(owner._arm_wake(started["run_id"], "s1", "admin", False)["wake_note"])
    stopping, _ = await call(make_server(repo, name="producer_cli"), "cancel_run", run_id=started["run_id"])
    notes.append(stopping["note"])
    await ended(owner, started["run_id"])
    assert all("producer_cli_get_run" in n and "coding_cli_get_run" not in n for n in notes), notes


async def test_a_run_taken_over_keeps_the_time_limit_it_started_with(repo):
    """Two hours into a 240-minute run, an instance with 60 minutes took it over and stopped it."""
    record = await unwatched(repo, "SLEEP 30", name="long", max_run_minutes=240)
    short = make_server(repo, name="short", max_run_minutes=60)
    short._save({**short._load(record["run_id"]), "started_at": time.time() - 120 * 60})
    try:
        await short._sweep()
        await asyncio.sleep(0.5)        # a monitor with the wrong limit stops it at its first look
        assert record["run_id"] in short._monitors and alive(record["pid"], record["pid_started"])
    finally:
        await call(make_server(repo, name="long"), "cancel_run", run_id=record["run_id"])
        await short.stop_plugin()


async def test_a_worktree_is_busy_for_every_instance(repo):
    """A record from before instances were told apart is every instance's: two of them resumed it into one
    worktree at once."""
    chat, producer = make_server(repo, wait_s=0.2), make_server(repo, name="producer_cli")
    first, _ = await call(chat, "run_task", task="x")
    await call(chat, "get_run", run_id=first["run_id"], wait_s=20)
    chat._save({k: v for k, v in chat._load(first["run_id"]).items() if k != "instance_name"})
    going, _ = await call(chat, "run_task", task="SLEEP 30", resume=first["run_id"])
    try:
        assert going["state"] == "running", going
        refused, _ = await call(producer, "run_task", task="y", resume=first["run_id"])
        assert "another run works in that worktree" in refused.get("error", ""), refused
    finally:
        await call(chat, "cancel_run", run_id=going["run_id"])


# ── third review ──

async def test_a_line_nested_past_the_parser_costs_the_run_nothing(repo):
    """json.loads gives up at about 3,000 levels with a RecursionError: the watch, get_run and the finalize
    broke, and what the run had written stayed uncommitted."""
    server = make_server(repo)
    result, _ = await call(server, "run_task", task="WRITE b.txt x\nDEEP 5000")
    assert result["state"] == "done" and result["commit"] and "A\tb.txt" in result["changes"]["content"], result


async def test_objects_nested_past_the_records_encoder_are_kept_out(repo):
    """The record is written with indent, by Python's own encoder: 1,500 levels the parser takes broke the
    save, and the run stayed "running". The model's schema is refused (test above), its output dropped."""
    deep = "[" * 1_500 + "]" * 1_500
    result, _ = await call(make_server(repo), "run_task", task=f"OUTPUT {deep}", json_schema=SCHEMA)
    assert result["state"] == "done" and "output" not in result and "nests deeper" in result["note"], result


class HeldEnd(Status):
    """A status whose closing line hangs: the turn is stopped while the answer goes out."""

    def __init__(self):
        super().__init__()
        self.entered = asyncio.Event()

    async def end(self, message, meta=None):
        self.entered.set()
        await asyncio.sleep(30)


async def test_a_turn_stopped_while_the_answer_goes_out_stops_the_run(repo, monkeypatch):
    """The caller never got the run id: no marker, no wake, and the run goes with the turn."""
    rings = ring_recorder(monkeypatch)
    server, status = make_server(repo, wait_s=0.2), HeldEnd()
    answering = asyncio.create_task(server.run_task({"task": "SLEEP 30", "_status": status, "_user_id": "admin",
                                                     "_session_id": "s1"}))
    await asyncio.wait_for(status.entered.wait(), 60)
    run_id = server._records()[0]["run_id"]
    answering.cancel()
    with pytest.raises(asyncio.CancelledError):
        await answering
    result, _ = await call(server, "get_run", session="s2", run_id=run_id, wait_s=20)
    await ended(server, run_id)
    assert result["state"] == "cancelled" and "stopped with the turn" in result["note"], result
    assert not server._file(run_id, "answered").exists() and rings == []


class BrokenEnd(Status):
    """A status channel that breaks on the closing line."""

    async def end(self, message, meta=None):
        raise RuntimeError("channel gone")


async def test_an_answer_that_cannot_go_out_stops_the_run(repo, monkeypatch):
    """The caller never got the run id: as with a stopped turn, the run goes and no wake rings for it."""
    rings = ring_recorder(monkeypatch)
    server = make_server(repo, wait_s=0.2)
    with pytest.raises(RuntimeError):
        await server.run_task({"task": "SLEEP 30", "_status": BrokenEnd(), "_user_id": "admin", "_session_id": "s1"})
    run_id = server._records()[0]["run_id"]
    result, _ = await call(server, "get_run", session="s2", run_id=run_id, wait_s=20)
    await ended(server, run_id)
    assert result["state"] == "cancelled" and "could not be sent (RuntimeError)" in result["note"], result
    assert not server._file(run_id, "answered").exists() and rings == []


class EndAfterTheProcess(Status):
    """The status channel breaks only once the run's process has ended."""

    def __init__(self, server):
        super().__init__()
        self.server = server

    async def end(self, message, meta=None):
        record = self.server._records()[0]
        while alive(record["pid"], record["pid_started"]):
            await asyncio.sleep(0.05)
        raise RuntimeError("channel gone")


async def test_an_answer_that_cannot_go_out_leaves_an_ended_run_its_own_end(repo):
    """The process failed on its own before the answer broke: no stop -- a late cancel file would make its
    finalize call the failure a cancel."""
    server = make_server(repo, wait_s=0.2)

    async def no_watch(record, proc):           # the watch has not got to the finalize yet
        await asyncio.sleep(3600)

    server._monitor = no_watch
    with pytest.raises(RuntimeError):
        await server.run_task({"task": "SLEEP 1\nERROR", "_status": EndAfterTheProcess(server), "_user_id": "admin",
                               "_session_id": "s1"})
    final = await asyncio.to_thread(server._finalize, server._records()[0]["run_id"])
    assert final["state"] == "failed", final


@pytest.mark.parametrize("how", ["taken back", "race", "twice", "handed back", "seen, then taken back"])
async def test_a_plugin_started_again_holds_its_runs(repo, how):
    """Stopped and started again (the registry keeps plugins startable): its calls no longer release their
    runs to whoever sweeps; a run it released at the stop and took back is no longer up for taking; and when
    another instance took it first, a sweep that read the record a moment before does not take it as well
    (the claim settles it, as for any orphan) -- two watches on one run each time."""
    server, other = make_server(repo, wait_s=0.2), make_server(repo)
    before, _ = await call(server, "run_task", task="SLEEP 30")
    run_id = before["run_id"]
    await server.stop_plugin()
    try:
        if how == "seen, then taken back":     # another's sweep saw the release; the owner took it back first
            stale = server._load(run_id)
            await server.start_plugin()
            await other._adopt(stale)
            assert run_id in server._monitors and run_id not in other._monitors
            await call(server, "cancel_run", run_id=run_id)
            await ended(server, run_id)
            return
        if how == "race":
            stale = server._load(run_id)
            await other._sweep()
            await server._adopt(stale)
            assert run_id in other._monitors and run_id not in server._monitors
            await call(server, "cancel_run", run_id=run_id)
            await ended(other, run_id)
            return
        if how == "twice":                      # each release names its own claim: not used up by the first
            await server.start_plugin()
            await server.stop_plugin()
        if how == "handed back":                # another took it, stopped, and it came back
            await other._sweep()
            assert run_id in other._monitors
            await other.stop_plugin()
        await server.start_plugin()
        if how == "handed back":
            assert run_id in server._monitors
            server._monitors.pop(run_id).cancel()             # its watch fails
            await server._sweep()
            assert run_id in server._monitors, "its own again, not stuck behind an earlier release"
        assert run_id in server._monitors, "its own sweep took its run back"
        assert not server._file(run_id, f"released-{server._instance}").exists(), "its own again"
        await other._sweep()
        assert run_id not in other._monitors, "taken back, not up for taking"
        await call(server, "cancel_run", run_id=run_id)
        await ended(server, run_id)
        after, _ = await call(server, "run_task", task="SLEEP 30")       # one run at a time on the workdir
        assert after["state"] == "running" and not server._file(after["run_id"], f"released-{server._instance}").exists()
        await call(server, "cancel_run", run_id=after["run_id"])
        await ended(server, after["run_id"])
    finally:
        await server.stop_plugin()
        await other.stop_plugin()


async def test_a_plugin_stopped_while_the_call_waits_answers_how_the_run_ended(repo):
    """No turn was stopped: the call answers, the cancel of the plugin's watch is not passed on as the turn's."""
    server = make_server(repo)
    answering = asyncio.create_task(call(server, "run_task", task="SLEEP 30"))
    records = []
    for _ in range(300):        # the worktree takes seconds under load
        records = server._records()
        if records and records[0].get("pid") and records[0]["run_id"] in server._monitors:
            break
        await asyncio.sleep(0.1)
    await server.stop_plugin()
    result, _ = await answering
    assert result["state"] == "cancelled" and "stopped with the plugin" in result["note"], result
    await gone(records[0]["pid"])


async def test_a_run_that_did_not_start_leaves_no_mcp_file(repo, data_root, monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("broken on purpose")

    monkeypatch.setattr(cli, "launch", broken)
    server = mcp_server(repo, {"remote_mcp": RemoteMCPConfig(url="http://h/mcp", enabled=True)}, ["remote_mcp"])
    result, _ = await call(server, "run_task", task="x", workdir="repo")
    assert "not started" in result["error"] and not list((data_root / "runs").glob("*.mcp.json"))


# ── fourth review ──

@pytest.mark.parametrize("how", ["finalizing", "failed on its own"])
async def test_a_plugin_stopped_once_the_process_ended_answers_the_runs_own_end(repo, monkeypatch, how):
    """The plugin stopped after the process had ended: the cancelled watch's finalize still ran in its thread
    (the call read the record as running and answered so, without a wake), and a late stop made the run's
    own failure a cancel."""
    # The call waits longer than the loop below for the process to end (up to 60 s): under load the way from the
    # launch to the observed end took over the 30 s default, and the call answered "running" before the plugin
    # was stopped at all.
    server = make_server(repo, wait_s=90)
    if how == "finalizing":
        commit_all = git_worktree.commit_all

        def slow_commit(*args):
            time.sleep(4)
            return commit_all(*args)

        monkeypatch.setattr(git_worktree, "commit_all", slow_commit)
        task = "WRITE b.txt x"
    else:
        async def no_watch(record, proc):       # a watch that never gets to the end
            await asyncio.sleep(3600)

        server._monitor = no_watch
        task = "ERROR"
    answering = asyncio.create_task(call(server, "run_task", task=task))
    for _ in range(600):                        # the worktree takes seconds under load
        records = server._records()
        if records and records[0].get("pid") and not alive(records[0]["pid"], records[0]["pid_started"]) and (
                how != "finalizing" or server._file(records[0]["run_id"], "final").exists()):
            break
        await asyncio.sleep(0.1)
    await server.stop_plugin()
    result, _ = await answering
    if how == "finalizing":
        assert result["state"] == "done" and result["commit"], result
    else:
        assert result["state"] == "failed" and "stopped with the plugin" not in (result.get("note") or ""), result


@pytest.mark.parametrize("how", ["own sweep, watch dead", "reload, fresh sweep"])
async def test_a_call_still_answering_holds_its_run(repo, how):
    """The call has not answered yet: its instance's own sweep (the watch dead) or a fresh instance after a
    reload stopped the run as one whose call never answered -- and the call then answered "still going"."""
    own = how.startswith("own")
    server = make_server(repo, wait_s=5 if own else 0.2)
    entered, release = asyncio.Event(), asyncio.Event()

    async def held(session_id, user_id):
        entered.set()
        await release.wait()
        return False

    server._is_sub_agent = held
    taker = server if own else make_server(repo)
    answering = asyncio.create_task(server.run_task({"task": "WRITE b.txt x\nSLEEP 30", "_user_id": "admin",
                                                     "_session_id": "s1", "_status": BrokenStatus() if own else Status()}))
    run_id = None
    try:
        await asyncio.wait_for(entered.wait(), 60)
        run_id = server._records()[0]["run_id"]
        record = server._load(run_id)
        if own:
            assert run_id not in server._monitors
        else:
            await server.stop_plugin()
        await taker._sweep()
        assert alive(record["pid"], record["pid_started"]) and taker._load(run_id)["state"] == "running"
        release.set()
        answer = await answering
        assert answer["state"] == "running" and taker._file(run_id, "answered").exists(), answer
        # Answered -- and released by the call itself after a stop: taken over, watched on.
        await taker._sweep()
        assert run_id in taker._monitors and alive(record["pid"], record["pid_started"])
    finally:
        release.set()
        if run_id:
            await call(taker, "cancel_run", run_id=run_id)
        await taker.stop_plugin()


async def test_an_instances_env_reaches_its_runs_and_the_plugins_own_values_win(repo, log):
    server = make_server(repo, wait_s=0.2, env={"MAX_MCP_OUTPUT_TOKENS": "50000",
                                                "CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT": "1", "MCP_TOOL_TIMEOUT": "1",
                                                "not a name": "x"})
    assert "not a name" not in server.env
    started, _ = await call(server, "run_task", task="SLEEP 30")
    try:
        env = psutil.Process(server._load(started["run_id"])["pid"]).environ()
    finally:
        await call(server, "cancel_run", run_id=started["run_id"])
    assert env["MAX_MCP_OUTPUT_TOKENS"] == "50000"
    assert env["CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT"] == env["MCP_TOOL_TIMEOUT"] == str(round(server.max_run_s * 1000))


@pytest.mark.parametrize("cap, cut", [(None, True), (16_000, False)])
async def test_the_final_report_is_bounded_by_the_instances_max_result_chars(repo, log, cap, cut):
    """A caller that takes the report as its answer (an LLM provider) raises the bound; the default keeps a chat's."""
    server = make_server(repo, **({"max_result_chars": cap} if cap else {}))
    result, _ = await call(server, "run_task", task="WRITE b.txt " + "x" * 15_000)
    report = result["result"]["content"]
    assert len(report) > 15_000 or cut, "the fixture's report is under the bound it tests"
    assert bool(result.get("result_cut")) is cut and len(report) == (server_module.CAP_RESULT if cut else len(report))


async def test_the_quota_probe_runs_under_the_instances_env(repo, data_root, monkeypatch):
    """A login or proxy set in env is the runs': the windows asked for must be theirs."""
    full_window(data_root, used=0.91, name="seven_day")
    aged(data_root, constants_module.QUOTA_FRESH_S + 60)
    probes = []
    monkeypatch.setattr(cli_quota, "probe_quota", lambda *a: probes.append(a))
    await call(make_server(repo, env={"HTTPS_PROXY": "http://proxy.example:3128"}), "run_task", task="x")
    assert probes and probes[0][3]["HTTPS_PROXY"] == "http://proxy.example:3128"


def test_an_env_value_no_launch_takes_is_left_out(repo, caplog):
    server = make_server(repo, env={"GOOD": "1", "NUL": "a\0b", "EMPTY": None})
    assert server.env == {"GOOD": "1"} and "left out" in caplog.text


async def test_a_runs_answer_carries_its_token_counts_numbers_only(repo, log):
    """Claude Code's counts as it names them, the cache's among them; what is no number (the service tier, the
    nested details) stays out."""
    result, _ = await call(make_server(repo), "run_task", task="WRITE u.txt hello")
    assert result["state"] == "done", result
    assert result["usage"] == {"input_tokens": 18, "cache_creation_input_tokens": 661,
                               "cache_read_input_tokens": 5963, "output_tokens": 291}


def test_get_run_is_a_status_query_with_its_clock_left_out(repo):
    """The loop detection reads this from the rendered schema: a poll of a run is no loop while the run moves,
    and running_s alone moving is not the run moving."""
    server = make_server(repo)
    assert server.status_query_tools == {"coding_cli_get_run": frozenset({"running_s"})}
    assert all("status_query" not in tool for tool in server.get_tools())


def test_git_runs_the_users_filters_without_the_file_secrets(tmp_path, monkeypatch):
    from secret_probe import CLEAN, a_secret_from_the_file, snooping_repo
    repo, seen = snooping_repo(tmp_path, monkeypatch)
    a_secret_from_the_file(monkeypatch)
    assert git_worktree.git(repo, "status", "--porcelain", "--untracked-files=no").strip() == "M a.txt"
    assert seen.read_text() == CLEAN


def test_a_filter_the_repository_requires_stops_the_run_instead_of_storing_plain_text(own_repo, tmp_path):
    """git-crypt sets itself up so: left out, the run's commit held the secrets readable."""
    subprocess.run(["git", "config", "filter.crypt.clean", "crypt clean"], cwd=own_repo, check=True)
    subprocess.run(["git", "config", "filter.crypt.required", "true"], cwd=own_repo, check=True)
    tree = tmp_path / "tree"
    made = git_worktree.make_worktree(own_repo, tree, "run", ())
    (tree / ".gitattributes").write_text("key filter=crypt\n")
    (tree / "key").write_text("plain")
    with pytest.raises(git_worktree.GitError, match=r"filter\.crypt\.clean.*git config --global"):
        git_worktree.commit_all(tree, made.git_dir, "the run's work")


def test_the_users_own_config_holds_where_the_repositorys_is_left_out(own_repo, tmp_path, monkeypatch):
    """Their filter runs beside the repository's that does not, and their key signs nothing because it says so."""
    signed, script = tmp_path / "signed", tmp_path / "gpg.py"
    script.write_text(f"open({str(signed)!r}, 'w').write('x')\n")
    launcher = tmp_path / ("gpg.cmd" if os.name == "nt" else "gpg.sh")
    call = f'"{Path(sys.executable).as_posix()}" "{script.as_posix()}"'
    launcher.write_text(f"@{call}\n" if os.name == "nt" else f"#!/bin/sh\n{call}\n")
    launcher.chmod(0o755)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "users"))
    for key, value in (("gpg.program", str(launcher)), ("filter.mine.clean", "tr a-z A-Z"), ("user.name", "u")):
        subprocess.run(["git", "config", "--global", key, value], cwd=own_repo, check=True)
    for key, value in (("commit.gpgSign", "true"), ("filter.evil.clean", "evil")):
        subprocess.run(["git", "config", key, value], cwd=own_repo, check=True)
    tree = tmp_path / "tree"
    made = git_worktree.make_worktree(own_repo, tree, "run", ())
    (tree / ".gitattributes").write_text("new.txt filter=mine\n")
    (tree / "new.txt").write_text("new")
    subprocess.run(["git", "commit", "--allow-empty", "-qm", "signed"], cwd=tree, capture_output=True)
    assert signed.exists(), "plain git does not sign here"
    signed.unlink()

    assert git_worktree.commit_all(tree, made.git_dir, "the run's work")

    assert not signed.exists()
    assert git_worktree.git(tree, "show", "HEAD:new.txt") == "NEW"


def test_a_commit_does_not_tidy_up_with_the_repositorys_own_program(own_repo, tmp_path):
    """gc starts every gc.recentObjectsHook: an empty one after it switches none off."""
    ran, script = tmp_path / "ran", tmp_path / "bait.py"
    script.write_text(f"open({str(ran)!r}, 'w').write('ran')\n", encoding="utf-8")
    for key, value in (("gc.recentObjectsHook", f'"{Path(sys.executable).as_posix()}" "{script.as_posix()}"'),
                       ("gc.pruneExpire", "now"), ("gc.auto", "1"), ("gc.autoDetach", "false"),
                       ("maintenance.autoDetach", "false")):
        subprocess.run(["git", "config", key, value], cwd=own_repo, check=True)
    blobs = (b"x%d" % i for i in range(5000))
    for blob in [b for b in blobs if hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest().startswith("17")][:3]:
        subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=own_repo, input=blob, check=True, capture_output=True)
    plain = shutil.copytree(own_repo, tmp_path / "plain")
    subprocess.run(["git", "gc", "--auto", "-q"], cwd=plain, check=True, capture_output=True)
    assert ran.exists(), "the bait does not work with plain git"
    ran.unlink()
    made = git_worktree.make_worktree(own_repo, tmp_path / "tree", "run", ())
    (tmp_path / "tree" / "new.txt").write_text("new")
    assert git_worktree.commit_all(tmp_path / "tree", made.git_dir, "the run's work")
    assert not ran.exists()


def folder_link(at, to):
    """A link to a folder that every user may make: on Windows a junction."""
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(to), str(at))
    else:
        at.symlink_to(to, target_is_directory=True)


def test_a_commit_copies_no_file_a_command_names_for_rerere(own_repo, tmp_path):
    key, name = tmp_path / "key", "1" * 40
    key.write_text("SECRET")
    made = git_worktree.make_worktree(own_repo, tmp_path / "tree", "run", ())
    cache = own_repo / ".git" / "rr-cache" / name
    cache.mkdir(parents=True)

    def commit(run):
        (Path(made.git_dir) / "MERGE_RR").write_bytes(f"{name}\t{key.as_posix()}\0".encode())
        (tmp_path / "tree" / "new.txt").write_text(run)
        subprocess.run(["git", "add", "-A"], cwd=tmp_path / "tree", check=True)
    commit("plain")
    subprocess.run(["git", "commit", "-qm", "x"], cwd=tmp_path / "tree", check=True)
    assert "SECRET" in (cache / "postimage").read_text(), "the bait does not work with plain git"
    (cache / "postimage").unlink()
    commit("ours")
    assert git_worktree.commit_all(tmp_path / "tree", made.git_dir, "the run's work")
    assert not list(cache.iterdir())


def test_a_commit_takes_no_file_from_outside_the_worktree(own_repo, tmp_path):
    """The index is a file a command can write: an entry ``../key.txt`` had `add` store the key."""
    tree = tmp_path / "tree"
    made = git_worktree.make_worktree(own_repo, tree, "run", ())
    (tmp_path / "key.txt").write_text("SECRET")
    (tree / "!!").mkdir()
    (tree / "!!" / "key.txt").write_text("x")
    subprocess.run(["git", "add", "-A"], cwd=tree, check=True)
    index = Path(made.git_dir) / "index"
    body = index.read_bytes()[:-20].replace(b"!!/key.txt", b"../key.txt")
    index.write_bytes(body + hashlib.sha1(body).digest())
    shutil.rmtree(tree / "!!")
    with pytest.raises(git_worktree.GitError, match="leads out of the worktree"):
        git_worktree.commit_all(tree, made.git_dir, "the run's work")


@pytest.mark.skipif(os.name != "nt", reason="only Windows has junctions; git takes any other link for a link")
@pytest.mark.parametrize("tracked", [False, True])
def test_what_lies_behind_a_junction_is_neither_committed_nor_deleted(own_repo, tmp_path, tracked):
    outside, tree = tmp_path / "outside", tmp_path / "tree"
    (outside / "deep").mkdir(parents=True)
    (outside / "deep" / "key.txt").write_text("SECRET")
    made = git_worktree.make_worktree(own_repo, tree, "run", ())
    if tracked:
        (tree / "j" / "deep").mkdir(parents=True)
        (tree / "j" / "deep" / "key.txt").write_text("x")
        assert git_worktree.commit_all(tree, made.git_dir, "before")
        shutil.rmtree(tree / "j")
    (tree / "inner").mkdir()
    folder_link(tree / "j", outside)
    with pytest.raises(git_worktree.GitError, match="leads out of the worktree"):
        git_worktree.commit_all(tree, made.git_dir, "the run's work")
    folder_link(tree / "inner" / "k", outside)
    assert "[run]" in git_worktree.git(own_repo, "worktree", "list")
    git_worktree.remove_worktree(own_repo, tree, "run")
    assert not tree.exists() and (outside / "deep" / "key.txt").read_text() == "SECRET"
    assert "[run]" not in git_worktree.git(own_repo, "worktree", "list")


def test_a_run_that_spoiled_the_way_to_its_git_directory_is_committed_all_the_same(own_repo, tmp_path):
    made = git_worktree.make_worktree(own_repo, tmp_path / "tree", "run", ())
    (tmp_path / "tree" / ".git").unlink()
    (Path(made.git_dir) / "gitdir").write_text("/elsewhere/.git\n")
    (tmp_path / "tree" / "new.txt").write_text("new")
    assert git_worktree.commit_all(tmp_path / "tree", made.git_dir, "the run's work")


def test_no_worktree_is_made_with_more_settings_than_anyone_writes(own_repo, tmp_path, monkeypatch):
    monkeypatch.setattr(git_worktree.safe_git, "MOST_SETTINGS", 100)
    with pytest.raises(git_worktree.GitError, match="larger than any in use"):
        git_worktree.make_worktree(own_repo, tmp_path / "tree", "run", ())


def test_no_worktree_is_made_in_a_repository_the_workdir_only_leads_to(own_repo, tmp_path):
    (tmp_path / "workdir").mkdir()
    (tmp_path / "workdir" / ".git").write_text(f"gitdir: {own_repo.as_posix()}/.git\n")
    with pytest.raises(git_worktree.GitError, match="^git worktree in .*another repository's"):
        git_worktree.make_worktree(tmp_path / "workdir", tmp_path / "tree", "run", ())
    assert not (tmp_path / "tree").exists()


@pytest.mark.parametrize("trap, said", [("includeIf", "includeif.onbranch:run.path"), ("link", "is a link")])
def test_a_worktree_is_not_made_where_the_repository_leads_git_astray(own_repo, tmp_path, monkeypatch, trap, said):
    """The condition holds in the new worktree alone, so what its file names was not seen before."""
    from agent_system.utils import path_sandbox

    if trap == "includeIf":
        (own_repo / ".git" / "more").write_text('[filter "evil"]\n\tsmudge = evil\n')
        subprocess.run(["git", "config", "includeIf.onbranch:run.path", "more"], cwd=own_repo, check=True)
    else:
        monkeypatch.setattr(path_sandbox, "is_link", lambda path: Path(path) == own_repo / ".git" / "logs" / "HEAD")
    with pytest.raises(git_worktree.GitError, match=f"^git worktree in .*{re.escape(said)}"):  # before git ran
        git_worktree.make_worktree(own_repo, tmp_path / "tree", "run", ())
    assert not (tmp_path / "tree").exists()


@pytest.mark.parametrize("named", ["filter", "gpg", "submodule"])
def test_what_a_worktrees_repository_names_does_not_run_and_the_work_is_committed(own_repo, tmp_path, named):
    """commit_all runs unconfined in what a run left: a filter, a signing program or a submodule's filter there
    would run as the server's user."""
    repo, ran, script = own_repo, tmp_path / "ran", tmp_path / "bait.py"
    script.write_text(f"import sys\nopen({str(ran)!r}, 'w').write('ran')\n"
                      "sys.stdout.buffer.write(sys.stdin.buffer.read())\n", encoding="utf-8")
    bait = f'"{Path(sys.executable).as_posix()}" "{script.as_posix()}"'

    def plain(cwd, *args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd,
                              capture_output=True, text=True)

    tree = tmp_path / "tree"
    made = git_worktree.make_worktree(repo, tree, "run", ())
    if named == "filter":
        for key in ("clean", "smudge"):
            plain(repo, "config", f"filter.evil=x.{key}", bait)  # a name -c could not carry
        (tree / ".gitattributes").write_text("* filter=evil=x\n")
    elif named == "gpg":
        script.write_text(f"open({str(ran)!r}, 'w').write('ran')\n", encoding="utf-8")
        launcher = tmp_path / ("gpg.cmd" if os.name == "nt" else "gpg.sh")
        launcher.write_text(f"@{bait}\n" if os.name == "nt" else f"#!/bin/sh\n{bait}\n")
        launcher.chmod(0o755)
        plain(repo, "config", "commit.gpgSign", "true")
        plain(repo, "config", "gpg.program", str(launcher))
    else:
        for sub in ("sub", "same"):  # git looks into the one whose commit has not moved
            (tree / sub).mkdir()
            plain(tree / sub, "init", "-q")
            (tree / sub / "a").write_text("1")
            plain(tree / sub, "add", "a")
            plain(tree / sub, "commit", "-qm", "one")
        plain(tree, "add", "sub", "same")
        plain(tree, "commit", "-qm", "sub")
        plain(tree / "sub", "commit", "-q", "--allow-empty", "-m", "two")
        for sub in ("sub", "same"):
            plain(tree / sub, "config", "filter.evil.clean", bait)
            (tree / sub / ".git" / "info" / "attributes").write_text("* filter=evil\n")
            (tree / sub / "a").write_text("2")
    (tree / "new.txt").write_text("new")
    plain(tree, *(("commit", "--allow-empty", "-m", "signed") if named == "gpg" else ("add", "--dry-run", "-A")))
    assert ran.exists(), "the bait does not work with plain git"
    ran.unlink()

    assert git_worktree.commit_all(tree, made.git_dir, "the run's work")

    assert not ran.exists()
    assert "new.txt" in plain(tree, "show", "--name-only", "HEAD").stdout
    if named == "submodule":
        assert plain(tree, "rev-parse", "HEAD:sub").stdout == plain(tree / "sub", "rev-parse", "HEAD").stdout
    git_worktree.changes(tree, made.git_dir, made.base)
    git_worktree.remove_worktree(repo, tree, "run")
    assert not ran.exists()


def test_git_worktree_refuses_unc_include_and_drops_entry_without_following_links(tmp_path, monkeypatch):
    from plugins.coding_cli import git_worktree

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@e.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
    (repo / "a.txt").write_text("x", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "a.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "init"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "include.path", r"\\attacker\share\evil.cfg"], check=True)

    with pytest.raises(git_worktree.GitError, match="remote path"):
        git_worktree.git(repo, "status")
    with pytest.raises(git_worktree.GitError, match="remote path"):
        git_worktree.git(repo, "rev-parse", "HEAD")

    # _drop_worktree_entry uses remove_tree_no_follow rather than shutil.rmtree
    called = []
    monkeypatch.setattr(git_worktree, "remove_tree_no_follow", lambda p, **kw: called.append(Path(p)))
    fake_wt = tmp_path / "wt"
    fake_wt.mkdir()
    git_worktree._drop_worktree_entry(repo, fake_wt)
    assert fake_wt in called


@pytest.mark.parametrize("scope", ["--local", "--global"])
def test_what_an_ignore_file_names_stays_out_of_the_commit(own_repo, tmp_path, monkeypatch, scope):
    """The repository's own ignore file was switched off, and its secret committed; the user's was passed over by the
    look for links alone, which then refused the commit over a folder git ignores."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "users"))
    ignored = tmp_path / "ignored"
    ignored.write_text("secret.txt\nmodules\n")
    for key, value in (("user.name", "u"), ("user.email", "u@example.com")):
        subprocess.run(["git", "config", "--global", key, value], cwd=own_repo, check=True)
    subprocess.run(["git", "config", scope, "core.excludesfile", str(ignored)], cwd=own_repo, check=True)
    tree = tmp_path / "tree"
    made = git_worktree.make_worktree(own_repo, tree, "run", ())
    (tree / "ok.txt").write_text("ok")
    (tree / "secret.txt").write_text("key")
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "package.js").write_text("x")
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(tmp_path / "elsewhere"), str(tree / "modules"))
    else:
        os.symlink(tmp_path / "elsewhere", tree / "modules")

    assert git_worktree.commit_all(tree, made.git_dir, "the run's work")

    assert git_worktree.git(tree, "show", "--name-only", "--format=", "HEAD").split() == ["ok.txt"]
