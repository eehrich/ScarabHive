"""Confinement for spawned processes.

``PathSandbox`` guards paths we resolve ourselves. This guards what a process
we spawn can reach — a different problem, because once ``bash -c`` runs no
argument check binds it.

Most of this is deterministic argv construction, which is exactly what can be
tested on a host without a backend. The one thing these tests cannot show is
that the kernel honours the argv: test_process_sandbox_live.py does, where
bubblewrap works.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from agent_system.utils import sandbox_bwrap, sandbox_core, sandbox_git, sandbox_seatbelt
from agent_system.utils import process_sandbox as ps
from agent_system.utils.process_sandbox import ProcessSandbox
from agent_system.utils.sandbox_core import SandboxUnavailable

CMD = ("/bin/bash", "-c", "echo hi")
_PRIVATE_PLACES = sandbox_core._private_places  # the real one, before no_private_places stands in for it


@pytest.fixture(autouse=True)
def no_private_places(tmp_path, monkeypatch):
    """Private places that do not exist: the argv of a test stays its own, not this installation's."""
    gone = tmp_path / "no-installation"
    monkeypatch.setattr(sandbox_core, "_private_places", lambda: (gone / "config", (gone / "users.db",), (gone / "sessions",)))
    monkeypatch.setattr(sandbox_core, "_first_files", {})  # what this process hid so far: no other test's folders
    monkeypatch.setattr(sandbox_core, "_first_folders", {})


@pytest.fixture
def no_backend(monkeypatch):
    """A host where nothing can confine."""
    monkeypatch.setattr(ps, "_select_backend", lambda: None)


@pytest.fixture
def bubblewrap(monkeypatch):
    """A host with a working bwrap, without needing one installed."""
    monkeypatch.setattr(ps, "_select_backend", lambda: sandbox_bwrap._Bubblewrap("/usr/bin/bwrap"))



#: How a process gets started: (module, function). Counted as calls in the parsed source, so a comment that
#: names one does not count, and a spawn written in any of these forms does.
SPAWN_CALLS = frozenset({
    ("asyncio", "create_subprocess_exec"), ("asyncio", "create_subprocess_shell"),
    ("subprocess", "Popen"), ("subprocess", "run"), ("subprocess", "call"),
    ("subprocess", "check_output"), ("subprocess", "check_call"),
    ("os", "system"), ("os", "popen"), ("pty", "spawn"),
})
#: Imported bare, these names say what they do; ``run``, ``call`` and ``system`` would not.
BARE_SPAWN_NAMES = frozenset({"create_subprocess_exec", "create_subprocess_shell", "Popen", "check_output",
                              "check_call"})


def _within_text(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder + os.sep)


def _calls(module, match):
    """How many calls in *module*'s source have a callee *match* accepts."""
    import ast
    import inspect

    return sum(1 for node in ast.walk(ast.parse(inspect.getsource(module)))
               if isinstance(node, ast.Call) and match(node.func))


def _is_spawn(func):
    import ast

    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return (func.value.id, func.attr) in SPAWN_CALLS
    return isinstance(func, ast.Name) and func.id in BARE_SPAWN_NAMES


def _spawn_sites(module):
    return _calls(module, _is_spawn)

class TestFullAccessChangesNothing:
    """The default must leave existing deployments exactly as they were."""

    def test_argv_is_passed_through_untouched(self, no_backend):
        confined = ProcessSandbox().confine(CMD)
        assert confined.argv == CMD
        assert confined.enforcement == "none"

    def test_it_does_not_even_look_for_a_backend(self, monkeypatch):
        def explode():
            raise AssertionError("probed a backend for danger-full-access")
        monkeypatch.setattr(ps, "_select_backend", explode)
        assert ProcessSandbox(mode="danger-full-access").confine(CMD).argv == CMD

    def test_confines_reports_false(self):
        assert ProcessSandbox().confines is False


class TestFailClosed:
    """The one failure that must never be quiet: running unconfined anyway."""

    @pytest.mark.parametrize("mode", ["read-only", "workspace-write"])
    def test_a_confining_mode_without_a_backend_raises(self, no_backend, mode):
        with pytest.raises(SandboxUnavailable):
            ProcessSandbox(mode=mode, workspace_root=Path("/ws")).confine(CMD)

    def test_the_message_says_what_to_install(self, no_backend):
        with pytest.raises(SandboxUnavailable, match="bubblewrap"):
            ProcessSandbox(mode="workspace-write").confine(CMD)

    def test_with_a_backend_the_same_call_succeeds(self, bubblewrap, tmp_path):
        """Counter-check: the tests above must fail for lack of a backend, not
        because confine() refuses everything."""
        assert ProcessSandbox(mode="workspace-write",
                              workspace_root=tmp_path.resolve()).confine(CMD).argv != CMD


class TestBubblewrapArgv:
    @staticmethod
    def _wrap(mode, root="/ws", cwd=None, env=None):
        return sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode=mode, workspace_root=Path(root)), CMD, cwd, {} if env is None else env)

    def test_the_command_is_last_and_separated(self):
        argv = self._wrap("workspace-write").argv
        assert argv[0] == "/usr/bin/bwrap"
        assert argv[-len(CMD):] == CMD
        assert argv[-len(CMD) - 1] == "--", \
            "without the separator bwrap reads the command as its own options"

    def test_everything_is_read_only_first(self):
        argv = self._wrap("workspace-write").argv
        binds = [i for i, a in enumerate(argv) if a in ("--bind", "--ro-bind")]
        assert argv[binds[0]:binds[0] + 3] == ("--ro-bind", "/", "/")

    def test_the_sandbox_is_taken_off_the_callers_terminal(self):
        """Without its own session a confined process can push keystrokes into
        the caller's terminal (TIOCSTI, CVE-2017-5226)."""
        argv = self._wrap("read-only").argv
        assert "--new-session" in argv[:argv.index("--")]

    def test_the_whole_tree_ends_with_bwrap(self):
        """A private pid namespace: when bwrap's pid 1 goes, the kernel ends
        everything below it -- not only the command, its children as well."""
        argv = self._wrap("read-only").argv
        assert "--unshare-pid" in argv[:argv.index("--")]

    def test_the_shared_memory_of_the_users_other_programs_is_out_of_reach(self):
        argv = self._wrap("read-only").argv
        assert "--unshare-ipc" in argv[:argv.index("--")]

    def test_the_sandboxed_command_ends_with_bwrap(self):
        """Out of the caller's session, a Ctrl+C no longer reaches the command
        itself; it has to die with the bwrap the caller can signal."""
        argv = self._wrap("read-only").argv
        assert "--die-with-parent" in argv[:argv.index("--")]

    def test_the_command_has_no_capabilities(self):
        """bwrap leaves root its own: a command unmounted the masks and wrote outside (measured)."""
        argv = self._wrap("workspace-write").argv
        at = argv.index("--cap-drop")
        assert argv[at + 1] == "ALL" and at < argv.index("--")

    def test_root_may_not_set_the_kernel(self, monkeypatch):
        """/proc/sys/kernel/core_pattern asks for uid 0, not for a capability, and names a program the host runs."""
        monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
        argv = self._wrap("workspace-write").argv
        assert argv.index("/proc/sys") > argv.index("--proc"), "bound before /proc is mounted, which covers it"
        closed = {argv[i + 1] for i, a in enumerate(argv) if a == "--ro-bind-try"}
        assert closed >= {f"/proc/{name}" for name in ("sys", "sysrq-trigger", "irq", "bus", "fs")}
        monkeypatch.setattr(os, "geteuid", lambda: 1000, raising=False)
        assert "/proc/sys" not in self._wrap("workspace-write").argv

    def test_root_gets_no_user_namespace_to_regain_them_in(self, monkeypatch):
        """In one of its own a command had every capability again, and a fresh /proc without the binds (measured)."""
        monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
        argv = self._wrap("workspace-write").argv
        assert {"--unshare-user", "--disable-userns"} <= set(argv[:argv.index("--")])

    @pytest.mark.parametrize("uid, gid, mode, refused", [
        (0, 0, 0o700, False), (1000, 1000, 0o755, True), (1000, 1000, 0o777, False), (1000, 0, 0o775, False)])
    def test_root_is_told_when_the_workspace_is_another_users(self, tmp_path, monkeypatch, uid, gid, mode, refused):
        """Without capabilities every write there fails, while the model was told it may write."""
        import types

        workspace = types.SimpleNamespace(stat=lambda: types.SimpleNamespace(st_uid=uid, st_gid=gid, st_mode=mode))
        if refused:
            with pytest.raises(SandboxUnavailable, match="belongs to another user"):
                sandbox_git._refuse_a_foreign_workspace(workspace)
        else:
            sandbox_git._refuse_a_foreign_workspace(workspace)
        asked = []
        monkeypatch.setattr(sandbox_git, "_refuse_a_foreign_workspace", asked.append)
        monkeypatch.setattr(os, "geteuid", lambda: 0, raising=False)
        more = tmp_path / "more"
        sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=tmp_path, writable_roots=(more,)), CMD, None, {})
        assert asked == [tmp_path, more]

    @pytest.mark.parametrize("config, confined", [
        ({}, False), ({"git_writable": True}, False), ({"mode": "workspace-write"}, True),
        ({"network_access": False}, True), ({"readable_roots": []}, True)])
    def test_as_root_in_a_foreign_workspace_only_the_default_gives_way(self, tmp_path, monkeypatch, config, confined):
        """What was asked for stays, and refuses at the command; the default runs and says why."""
        def refuse(root):
            raise SandboxUnavailable("belongs to another user")

        monkeypatch.setattr(ps, "default_mode", lambda setting: ("workspace-write", ""))
        monkeypatch.setattr(sandbox_git, "_refuse_a_foreign_workspace", refuse)
        monkeypatch.setattr(sandbox_git, "_is_root", lambda: False)
        assert ProcessSandbox.from_config(config, base=tmp_path, default="auto").confines
        monkeypatch.setattr(sandbox_git, "_is_root", lambda: True)
        sandbox = ProcessSandbox.from_config(config, base=tmp_path, default="auto")
        assert sandbox.confines is confined
        assert ("belongs to another user" in sandbox.unconfined_because) is not confined

    def test_workspace_write_binds_the_workspace_writable(self):
        argv = self._wrap("workspace-write").argv
        assert "--bind" in argv
        # str(Path(...)) rather than the literal: on Windows the separator
        # differs, and these tests must run where there is no backend at all.
        assert argv[argv.index("--bind") + 1] == str(Path("/ws"))

    def test_read_only_binds_the_workspace_read_only(self):
        argv = self._wrap("read-only").argv
        assert "--bind" not in argv, "read-only must not bind anything writable"
        assert argv.count("--ro-bind") == 2, "root plus workspace"

    def test_the_workspace_bind_comes_after_the_tmpfs(self):
        """Order invariant, found by a live run rather than by reading.

        ``--tmpfs /tmp`` shadows a workspace that lives under /tmp. bwrap
        applies binds in order, so the workspace must be bound AFTER it —
        otherwise read-only mode loses sight of the very directory it exists
        to expose, and ``cat`` inside the workspace fails.
        """
        root = str(Path("/tmp/ws"))
        for mode in ("read-only", "workspace-write"):
            argv = self._wrap(mode, root="/tmp/ws").argv
            tmpfs = argv.index("--tmpfs")
            workspace = max(i for i, a in enumerate(argv)
                            if a in ("--bind", "--ro-bind") and argv[i + 1] == root)
            assert workspace > tmpfs, f"{mode}: workspace bound before the tmpfs"

    def test_cwd_is_passed_when_given(self):
        argv = self._wrap("workspace-write", cwd="/ws/sub").argv
        assert "--chdir" in argv
        assert argv[argv.index("--chdir") + 1] == "/ws/sub"

    def test_no_chdir_when_none(self):
        assert "--chdir" not in self._wrap("workspace-write").argv

    def test_enforcement_is_reported_as_full(self):
        assert self._wrap("workspace-write").enforcement == "full"


class TestBubblewrapGitMetadata:
    """Hooks and config run code for the next unconfined git: .git is read-only, or under ``git_writable`` those
    alone. Argv only here."""

    @staticmethod
    def _repo(root: Path) -> Path:
        git = root / ".git"
        (git / "hooks").mkdir(parents=True)
        (git / "config").write_text("[core]\n")
        (git / "refs" / "heads").mkdir(parents=True)
        (git / "refs" / "heads" / "config").write_text("0" * 40)  # a branch named config
        sub = git / "modules" / "libs" / "sub"
        (sub / "hooks").mkdir(parents=True)
        (sub / "HEAD").write_text("ref: refs/heads/main\n")
        (sub / "config").write_text("[core]\n")
        (sub / "refs" / "heads").mkdir(parents=True)
        (sub / "refs" / "heads" / "config").write_text("0" * 40)
        inner = sub / "modules" / "inner"  # a submodule of the submodule
        inner.mkdir(parents=True)
        (inner / "HEAD").write_text("ref: refs/heads/main\n")
        (inner / "config").write_text("[core]\n")
        (git / "worktrees" / "wt").mkdir(parents=True)
        (git / "worktrees" / "wt" / "config.worktree").write_text("[core]\n")
        return git

    @staticmethod
    def _pairs(argv, flag):
        return {argv[i + 1] for i, a in enumerate(argv[:argv.index("--")])
                if a == flag and argv[i + 1] == argv[i + 2]}

    def test_hooks_and_configs_are_bound_read_only_after_the_workspace(self, tmp_path):
        git = self._repo(tmp_path)
        argv = sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=tmp_path, git_writable=True), CMD, None, {}).argv
        expected = {str(p) for p in (git / "hooks", git / "config",
                                     git / "modules/libs/sub/hooks", git / "modules/libs/sub/config",
                                     git / "modules/libs/sub/modules/inner/config",
                                     git / "worktrees/wt/config.worktree")}
        assert self._pairs(argv, "--ro-bind") >= expected
        workspace_bind = argv.index("--bind")
        for path in expected:
            assert argv.index(path) > workspace_bind, f"{path} bound before the workspace"

    def test_the_git_directory_becomes_a_mount_point(self, tmp_path):
        """A mount point cannot be renamed or removed: no prepared directory
        can take the place of .git."""
        git = self._repo(tmp_path)
        argv = sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=tmp_path, git_writable=True), CMD, None, {}).argv
        assert str(git) in self._pairs(argv, "--bind")

    def test_no_directory_below_git_is_bound_writable(self, tmp_path):
        """A writable bind follows a link in its source, and a command may make one there: .git/worktrees as a
        link gave the next command the folder above the workspace (measured)."""
        git = self._repo(tmp_path)
        argv = sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=tmp_path, git_writable=True), CMD, None, {}).argv
        assert self._pairs(argv, "--bind") == {str(tmp_path), str(git)}

    def test_objects_and_refs_stay_writable(self, tmp_path):
        """The walk stops at each git directory: a branch named config is a
        ref, and commits must go on."""
        git = self._repo(tmp_path)
        argv = sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=tmp_path, git_writable=True), CMD, None, {}).argv
        bound = self._pairs(argv, "--ro-bind")
        assert str(git / "refs/heads/config") not in bound
        assert str(git / "modules/libs/sub/refs/heads/config") not in bound

    def test_by_default_the_whole_git_directory_is_read_only(self, tmp_path):
        """Binding only hooks and config left .git/commondir, which sends the next git to a directory of the
        command's own, and a submodule's HEAD, without which its config was no longer recognised (measured)."""
        git = self._repo(tmp_path)
        argv = sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(ProcessSandbox.from_config(
            {"mode": "workspace-write"}, base=tmp_path), CMD, None, {}).argv
        assert self._pairs(argv, "--bind") == {str(tmp_path)}
        assert str(git) in self._pairs(argv, "--ro-bind")
        assert argv.index(str(git)) > argv.index("--bind"), "bound before the workspace, which then covers it"

    @pytest.mark.parametrize("value", ["yes", 1, None])
    def test_git_writable_is_true_or_false(self, tmp_path, value):
        with pytest.raises(ValueError, match="git_writable"):
            ProcessSandbox.from_config({"mode": "workspace-write", "git_writable": value}, base=tmp_path)

    def test_git_writable_alone_asks_for_no_confinement(self, tmp_path):
        """The shipped coder_shell sets it, on Windows too: naming it must not refuse the commands there."""
        sandbox = ProcessSandbox.from_config({"git_writable": True}, base=tmp_path, default="off")
        assert (sandbox.mode, sandbox.git_writable) == ("danger-full-access", True)

    @pytest.mark.parametrize("writable", [False, True])
    def test_a_gitfile_is_bound_read_only(self, tmp_path, writable):
        (tmp_path / ".git").write_text("gitdir: /elsewhere/.git/worktrees/x\n")
        argv = sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=tmp_path, git_writable=writable), CMD, None, {}).argv
        assert str(tmp_path / ".git") in self._pairs(argv, "--ro-bind")

    def test_no_repository_no_extra_binds(self, tmp_path):
        argv = sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=tmp_path), CMD, None, {}).argv
        assert argv.count("--bind") == 1

    def test_read_only_mode_needs_none(self, tmp_path):
        self._repo(tmp_path)
        argv = sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="read-only", workspace_root=tmp_path), CMD, None, {}).argv
        assert "--bind" not in argv
        assert argv.count("--ro-bind") == 2


class TestWhereTheGitDirectoryLies:
    """The lock holds only on the directory git really uses, and only where no link leads there."""

    @staticmethod
    def _argv(root, **fields):
        sandbox = ProcessSandbox(mode="workspace-write", workspace_root=root, **fields)
        return list(sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(sandbox, CMD, None, {}).argv)

    def test_a_git_directory_a_gitfile_names_in_the_workspace_is_locked_and_held_in_place(self, tmp_path):
        bare = tmp_path / "repos" / ".bare"
        (bare / "hooks").mkdir(parents=True)
        (tmp_path / ".git").write_text("gitdir: ./repos/.bare\n")
        pairs = TestBubblewrapGitMetadata._pairs
        locked, opened = self._argv(tmp_path), self._argv(tmp_path, git_writable=True)
        assert pairs(locked, "--ro-bind") >= {str(tmp_path / ".git"), str(bare)}
        assert pairs(locked, "--bind") == {str(tmp_path), str(bare.parent)}, "its parent could be renamed"
        assert pairs(opened, "--bind") == {str(tmp_path), str(bare.parent), str(bare)}
        assert pairs(opened, "--ro-bind") >= {str(tmp_path / ".git"), str(bare / "hooks")}

    def test_one_outside_the_workspace_needs_no_bind(self, tmp_path):
        """A linked worktree or a submodule as the workspace: everything outside is read-only anyway."""
        outside, root = tmp_path / "main" / ".git" / "worktrees" / "w", tmp_path / "w"
        outside.mkdir(parents=True)
        (outside / "commondir").write_text("../..\n")
        root.mkdir()
        (root / ".git").write_text(f"gitdir: {outside}\n")
        argv = self._argv(root)
        assert str(outside) not in argv
        assert str(root / ".git") in TestBubblewrapGitMetadata._pairs(argv, "--ro-bind")

    def test_a_worktrees_directory_inside_the_workspace_is_refused(self, tmp_path):
        """Its config lies in another directory there, which nothing would hold."""
        inside = tmp_path / ".bare" / "worktrees" / "w"
        inside.mkdir(parents=True)
        (inside / "commondir").write_text("../..\n")
        (tmp_path / ".git").write_text("gitdir: .bare/worktrees/w\n")
        with pytest.raises(SandboxUnavailable, match="worktree"):
            self._argv(tmp_path)

    @pytest.mark.parametrize("writable", [False, True])
    def test_a_git_folder_that_sends_git_elsewhere_is_refused(self, tmp_path, writable):
        """Planted while .git was writable, it names a config the lock does not hold (measured)."""
        (tmp_path / ".git").mkdir()
        (tmp_path / ".git" / "commondir").write_text("../evil\n")
        with pytest.raises(SandboxUnavailable, match="commondir"):
            self._argv(tmp_path, git_writable=writable)

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
    def test_a_pipe_named_git_does_not_hang(self, tmp_path):
        """Opening one waits for a writer, before any timeout of the command applies."""
        import threading

        os.mkfifo(tmp_path / ".git")
        wrapped: list = []
        done = threading.Thread(target=lambda: wrapped.append(self._argv(tmp_path)), daemon=True)
        done.start()
        done.join(10)
        assert wrapped

    @pytest.mark.parametrize("name", ["sub/../.bare", "./sub/../.bare", "sub/../../elsewhere/.git"])
    def test_a_gitfile_leading_back_out_of_a_folder_is_refused(self, tmp_path, name):
        """A command makes ``sub`` a link, and the next git follows it before the ".."."""
        work = tmp_path / "work"
        for folder in (work / "sub", work / ".bare", tmp_path / "elsewhere" / ".git"):
            folder.mkdir(parents=True)
        (work / ".git").write_text(f"gitdir: {name}\n")
        with pytest.raises(SandboxUnavailable, match="replace by a link"):
            self._argv(work)

    def test_a_submodules_gitfile_starting_with_dots_is_fine(self, tmp_path):
        (tmp_path / ".git" / "modules" / "sub").mkdir(parents=True)
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / ".git").write_text("gitdir: ../.git/modules/sub\n")
        assert str(tmp_path / "sub" / ".git") in TestBubblewrapGitMetadata._pairs(
            self._argv(tmp_path / "sub"), "--ro-bind")

    def test_the_model_does_not_expect_a_commit_where_the_git_directory_lies_outside(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ps, "_host", lambda: "linux")
        monkeypatch.setattr("agent_system.utils.sandbox_bwrap._is_out_of_the_question", lambda: False)
        work = tmp_path / "work"
        work.mkdir()
        sandbox = ProcessSandbox(mode="workspace-write", workspace_root=work, git_writable=True)
        assert "commit" not in sandbox.describe_for_model()
        (tmp_path / "main").mkdir()
        (work / ".git").write_text("gitdir: ../main\n")
        assert "commit" in sandbox.describe_for_model()

    def test_the_gitfile_is_read_as_git_reads_it(self, tmp_path):
        """git keeps a second blank as part of the name: the folder protected must be the one git uses."""
        (tmp_path / " g").mkdir()
        (tmp_path / ".git").write_bytes(b"gitdir:  g\r\n")
        assert str(tmp_path / " g") in TestBubblewrapGitMetadata._pairs(self._argv(tmp_path), "--ro-bind")

    def test_a_gitfile_that_cannot_be_followed_refuses_with_a_reason(self, tmp_path, monkeypatch):
        (tmp_path / ".git").write_text("gitdir: g\n")
        for error in (ValueError("embedded null byte"), OSError(36, "File name too long")):
            def fail(path, error=error):
                raise error
            with monkeypatch.context() as patched:
                patched.setattr(sandbox_git, "_git_directory", fail)
                with pytest.raises(SandboxUnavailable, match="cannot be read"):
                    self._argv(tmp_path)

    @pytest.mark.parametrize("target", ["repo", "nowhere"])
    def test_a_linked_git_is_refused_by_name(self, tmp_path, target):
        """A mount lies on the link's target: the link itself could be swapped for a repository of the command's."""
        (tmp_path / "repo").mkdir()
        link = tmp_path / ".git"
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError:
            pytest.skip("this account may not create links")
        with pytest.raises(SandboxUnavailable, match="is a link"):
            self._argv(tmp_path)

    @pytest.mark.parametrize("name", ["hooks", "config"])
    def test_a_linked_hooks_folder_or_config_is_refused_where_the_repository_is_written(self, tmp_path, name):
        """Held is what the link leads to; the link itself a command could turn."""
        (tmp_path / ".git").mkdir()
        (tmp_path / "shared").mkdir()
        if os.name == "nt":  # a junction, which any user may make
            import _winapi
            _winapi.CreateJunction(str(tmp_path / "shared"), str(tmp_path / ".git" / name))
        else:
            os.symlink(tmp_path / "shared", tmp_path / ".git" / name, target_is_directory=True)
        with pytest.raises(SandboxUnavailable, match="is a link"):
            sandbox_git._git_binds(tmp_path, True)
        assert sandbox_git._git_binds(tmp_path, False)[1] == ["--ro-bind", *[str(tmp_path / ".git")] * 2]

    @pytest.mark.skipif(os.name != "nt", reason="drive letters")
    def test_a_gitfile_with_a_lower_case_drive_names_the_same_folder(self, tmp_path):
        top = Path(os.path.realpath(tmp_path))
        (top / ".bare").mkdir()
        (top / ".git").write_text(f"gitdir: {str(top)[0].lower()}{(top / '.bare').as_posix()[1:]}\n")
        assert sandbox_git._git_directory(top) == top / ".bare"

    @pytest.mark.parametrize(("layout", "settings", "access"), [
        ("inside a repository", {"git_writable": True}, "read"),
        ("inside a repository", {"git_writable": True, "above": True}, "held"),
        ("worktree of a repository deeper in a root", {"above": True}, "open"),
        ("inside a repository", {"readable": True}, "none"),
        ("no repository", {"git_writable": True}, "held"),
    ])
    def test_the_model_is_told_what_git_can_do(self, tmp_path, monkeypatch, layout, settings, access):
        monkeypatch.setattr(ps, "_host", lambda: "linux")
        monkeypatch.setattr("agent_system.utils.sandbox_bwrap._is_out_of_the_question", lambda: False)
        top = Path(os.path.realpath(tmp_path)) / "top"
        work = top / "packages" / "a"
        work.mkdir(parents=True)
        (tmp_path / ".git").write_text("")  # whatever this host has further up does not count
        if layout == "inside a repository":
            (top / ".git").mkdir()
        elif layout.startswith("worktree"):
            git = top / "main" / ".git" / "worktrees" / "a"
            git.mkdir(parents=True)
            (git / "commondir").write_text("../..\n")
            (work / ".git").write_text(f"gitdir: {git}\n")
        else:
            monkeypatch.setattr(sandbox_git, "_repository", lambda root: None)
        sandbox = ProcessSandbox(mode="workspace-write", workspace_root=work,
                                 writable_roots=(top,) if settings.get("above") else (),
                                 readable_roots=() if settings.get("readable") else None,
                                 git_writable=settings.get("git_writable", False))
        assert sandbox_git._git_access(sandbox) == access
        text = sandbox.describe_for_model()
        assert ("commit" in text, "hooks and config" in text, "does not exist" in text) == (
            access == "read", access == "held", access == "none")

    def test_a_gitfile_that_leads_through_a_link_is_refused(self, tmp_path):
        (tmp_path / "repo").mkdir()
        try:
            (tmp_path / "via").symlink_to("repo", target_is_directory=True)
        except OSError:
            pytest.skip("this account may not create links")
        (tmp_path / ".git").write_text("gitdir: via\n")
        with pytest.raises(SandboxUnavailable, match="behind a link"):
            self._argv(tmp_path)


class TestConfigIsValidatedAtLoad:
    """A typo in the mode must not become 'no confinement'."""

    def test_unknown_mode_raises(self, tmp_path):
        with pytest.raises(ValueError, match="unknown sandbox mode"):
            ProcessSandbox.from_config({"mode": "workspace_write"}, base=tmp_path)

    def test_absent_config_with_the_default_off_is_full_access(self, tmp_path):
        assert ProcessSandbox.from_config(None, base=tmp_path, default="off").mode == \
            "danger-full-access"

    def test_workspace_root_defaults_to_the_base(self, tmp_path):
        box = ProcessSandbox.from_config({"mode": "read-only"}, base=tmp_path)
        assert box.workspace_root == tmp_path.resolve()

    def test_relative_workspace_root_counts_against_the_base(self, tmp_path):
        (tmp_path / "work").mkdir()
        box = ProcessSandbox.from_config(
            {"mode": "workspace-write", "workspace_root": "work"}, base=tmp_path)
        assert box.workspace_root == (tmp_path / "work").resolve()

    @pytest.mark.parametrize("mode", ["read-only", "workspace-write",
                                      "danger-full-access"])
    def test_every_documented_mode_is_accepted(self, tmp_path, mode):
        assert ProcessSandbox.from_config({"mode": mode}, base=tmp_path).mode == mode


class TestTerminalPluginUsesIt:
    """The wiring, not the mechanism: every spawn site must ask."""

    def test_executor_defaults_to_full_access(self):
        from plugins.terminal.executor import CommandExecutor
        from plugins.terminal.security import CommandSecurityValidator

        ex = CommandExecutor(bash_path="/bin/bash",
                             security_validator=CommandSecurityValidator())
        assert ex.sandbox.mode == "danger-full-access"

    async def test_a_host_without_a_backend_refuses_and_says_why(self, monkeypatch, tmp_path):
        """The model-facing contract of fail-closed.

        Not the log line — that is an operational nicety and testing it would
        be testing the logger. What must hold is that the command does not
        run, and that the model can tell "this host cannot confine me" from
        "your command was rejected", so it does not retry a reworded command.
        """
        from plugins.terminal.executor import CommandExecutor
        from plugins.terminal.security import CommandSecurityValidator

        monkeypatch.setattr(ps, "_select_backend", lambda: None)
        target = tmp_path / "never.txt"
        ex = CommandExecutor(
            bash_path="/bin/bash",
            security_validator=CommandSecurityValidator(),
            initial_cwd=str(tmp_path),
            sandbox=ProcessSandbox(mode="workspace-write", workspace_root=tmp_path))

        result = await ex.execute(f"echo x > {target}")

        assert result["status"] == "error"
        assert result["error_type"] == "SandboxUnavailable"
        assert not target.exists(), "the command ran despite an unusable sandbox"

    def test_every_spawn_goes_through_confine(self):
        """Anti-drift: a third spawn site added later must not skip the cage.

        The two sites are the one-shot execution paths (execute and
        execute_background), both verified live. ``PersistentTerminal``, which
        nothing ever instantiated, and its spawn site are gone.
        """
        import inspect

        from plugins.terminal import executor

        src = inspect.getsource(executor)
        spawns = _spawn_sites(executor)
        # Both call forms count: direct `.sandbox.confine(...)` and the
        # off-loop `asyncio.to_thread(self.sandbox.confine, ...)` (the first
        # confine() probes the backend with a blocking subprocess.run).
        confines = src.count(".sandbox.confine(") + src.count(".sandbox.confine,")
        assert spawns == 2, f"spawn sites changed ({spawns}) — re-check the wiring"
        assert confines == spawns, \
            f"{spawns} spawn sites but {confines} confine() calls"


class TestBubblewrapIsFoundOnlyWhereRootPutIt:
    """Which bwrap the probe takes, and when it believes it.

    The probe once took the first ``bwrap`` on PATH and believed it when
    ``true`` ran. Under the shipped systemd unit ``.venv/bin`` comes first on
    PATH and the checkout is the service user's: a stand-in that just runs the
    command counted as enforcement "full". Here the real probe runs; only the
    bwrap behind it is replaced by a Python stand-in, so this runs on any host.
    The kernel side was run live against bubblewrap 0.9.0 in WSL (2026-12-15):
    /usr/bin/bwrap taken, a PATH stand-in ignored, a stand-in below the
    world-writable /tmp not trusted, a stand-in at a trusted place failing the
    bait.
    """

    @pytest.fixture(autouse=True)
    def fresh(self):
        ps.reset_backend_cache()
        yield
        ps.reset_backend_cache()

    @staticmethod
    def stand_in(monkeypatch, *, escapes: bool):
        """A trusted bwrap at a fixed place that writes inside, and outside when ``escapes``."""
        monkeypatch.setattr(sandbox_bwrap, "_BWRAP_PLACES", (sys.executable,))
        monkeypatch.setattr(sandbox_bwrap, "_not_ours_to_trust", lambda executable: "")
        script = ("import pathlib, sys; pathlib.Path(sys.argv[1]).touch()"
                  + ("; pathlib.Path(sys.argv[2]).touch()" if escapes else ""))

        def wrap(self, sandbox, argv, cwd, env):
            # argv is ("/bin/sh", "-c", <script>, inside, outside): the probe's own command
            return sandbox_core.ConfinedCommand(argv=(sys.executable, "-c", script, *argv[3:]), env=env,
                                      enforcement="full", backend="bubblewrap")
        monkeypatch.setattr(sandbox_bwrap._Bubblewrap, "wrap", wrap)

    def test_bwrap_is_never_looked_up_on_path(self, monkeypatch):
        monkeypatch.setattr(sandbox_bwrap, "_BWRAP_PLACES", ())
        monkeypatch.setattr(sandbox_bwrap.shutil, "which", lambda name, *a, **k: sys.executable)
        assert sandbox_bwrap._probe_bubblewrap() is None
        assert "not installed" in sandbox_core._backend_problem

    def test_a_bwrap_that_does_not_confine_fails_the_bait(self, monkeypatch):
        self.stand_in(monkeypatch, escapes=True)
        assert sandbox_bwrap._probe_bubblewrap() is None
        assert "does not enforce" in sandbox_core._backend_problem

    def test_a_bwrap_that_confines_is_taken(self, monkeypatch):
        self.stand_in(monkeypatch, escapes=False)
        backend = sandbox_bwrap._probe_bubblewrap()
        # The probe takes the resolved path: a venv's python is a symlink.
        assert backend is not None and backend.executable == os.path.realpath(sys.executable), sandbox_core._backend_problem

    @pytest.mark.parametrize("restricted", ["1\n", "0\n", None])
    def test_a_bwrap_apparmor_stops_names_the_way_out(self, monkeypatch, tmp_path, restricted):
        """Ubuntu 24.04 as installed: "setting up uid map: Permission denied" alone helps nobody."""
        monkeypatch.setattr(sandbox_bwrap, "_BWRAP_PLACES", (sys.executable,))
        monkeypatch.setattr(sandbox_bwrap, "_not_ours_to_trust", lambda executable: "")
        monkeypatch.setattr(sandbox_bwrap, "_APPARMOR_USERNS", tmp_path / "restrict")
        monkeypatch.setattr(sandbox_bwrap.sandbox_git, "_is_root", lambda: False)
        if restricted:
            (tmp_path / "restrict").write_text(restricted)
        script = "import sys; sys.exit('bwrap: setting up uid map: Permission denied')"
        monkeypatch.setattr(sandbox_bwrap._Bubblewrap, "wrap", lambda self, sandbox, argv, cwd, env: (
            sandbox_core.ConfinedCommand(argv=(sys.executable, "-c", script), env=env, enforcement="full",
                                         backend="bubblewrap")))
        assert sandbox_bwrap._probe_bubblewrap() is None
        assert "uid map: Permission denied" in sandbox_core._backend_problem
        assert ("AppArmor" in sandbox_core._backend_problem) == (restricted == "1\n")

    def test_a_bwrap_others_could_have_planted_is_refused(self, monkeypatch):
        self.stand_in(monkeypatch, escapes=False)
        monkeypatch.setattr(sandbox_bwrap, "_not_ours_to_trust", lambda executable: "/x is writable by others than root")
        assert sandbox_bwrap._probe_bubblewrap() is None
        assert "not trusted" in sandbox_core._backend_problem

    @pytest.mark.skipif(os.name == "nt", reason="Windows reports every file as root's (st_uid 0)")
    def test_a_file_of_an_ordinary_user_is_not_trusted(self, tmp_path):
        if os.geteuid() == 0:
            pytest.skip("as root the file belongs to root")
        planted = tmp_path / "bwrap"
        planted.write_text("#!/bin/sh\n")
        assert "does not belong to root" in sandbox_bwrap._not_ours_to_trust(str(planted))


    @pytest.mark.parametrize("path, uid, mode, problem", [
        ("", 0, 0o755, ""), ("bwrap", 0, 0o775, "bwrap is writable by others"),
        ("bwrap", 1000, 0o755, "bwrap does not belong"), ("bin", 0, 0o757, "bin is writable by others"),
        ("bin", 1000, 0o755, "bin does not belong")])
    def test_it_is_roots_with_every_folder_above_it(self, tmp_path, monkeypatch, path, uid, mode, problem):
        import types

        bwrap = tmp_path / "bin" / "bwrap"
        monkeypatch.setattr(sandbox_bwrap.os, "stat", lambda at, **_: types.SimpleNamespace(
            st_uid=uid if Path(at).name == path else 0, st_mode=mode if Path(at).name == path else 0o755))
        found = sandbox_bwrap._not_ours_to_trust(str(bwrap))
        monkeypatch.undo()
        assert problem in found and bool(found) is bool(problem)


class TestPrivatePlacesAreHidden:
    """The installation's private places (path_sandbox.private_places) are hidden from a confined process, for
    reading and writing. Argv and profile here; the kernel side ran live under bwrap 0.9.0 (WSL)."""

    @pytest.fixture
    def places(self, tmp_path, monkeypatch):
        install = tmp_path / "install"
        secrets = install / "config"
        (secrets / "agents").mkdir(parents=True)
        (secrets / "local.env").write_text("KEY=x\n")
        (secrets / "config.yaml").write_text("a: 1\n")
        for name in ("UPPER.ENV", "local.env.bak", "secrets.env.example",
                     ".local.env.0123abcd.tmp", ".config.yaml.89abcdef.tmp"):
            (secrets / name).write_text("x\n")  # a backup, a template, a credential on its way in, any write in progress
        data = install / "data"
        (data / "sessions").mkdir(parents=True)
        (data / "users.db").write_text("")
        (data / "users.db-wal").write_text("")
        stores = tuple(data / f"users.db{suffix}" for suffix in ("", "-wal", "-shm", "-journal"))
        monkeypatch.setattr(sandbox_core, "_private_places", lambda: (secrets, stores, (data / "sessions",)))
        real = lambda p: os.path.realpath(p)  # noqa: E731
        return {"install": install, "secrets": real(secrets), "data": data, "real": real,
                "sessions": real(data / "sessions")}

    @staticmethod
    def _bwrap(mode, root):
        return list(sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode=mode, workspace_root=Path(root)), CMD, None, {}).argv)

    @staticmethod
    def _held(tmp_path, *roots):
        sandbox = ProcessSandbox(mode="read-only", workspace_root=tmp_path / "ws", readable_roots=tuple(roots))
        return list(sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(sandbox, CMD, None, {}).argv)

    def test_under_readable_roots_a_place_nobody_sees_is_not_masked(self, places, tmp_path):
        """A mask in the empty root makes the place's path appear (measured: config/'s other files read)."""
        argv = self._held(tmp_path, tmp_path / "elsewhere")
        assert places["secrets"] not in argv and places["sessions"] not in argv
        assert places["real"](places["data"] / "users.db") not in argv

    def test_under_readable_roots_a_place_a_root_shows_is_masked(self, places, tmp_path):
        argv = self._held(tmp_path, places["install"])
        assert argv[argv.index(places["secrets"]) - 1] == "--tmpfs"
        assert argv[argv.index(places["sessions"]) - 1] == "--tmpfs"
        assert places["real"](places["data"] / "users.db") in argv

    def test_under_readable_roots_a_root_inside_a_private_folder_is_masked_over(self, places, tmp_path):
        inner = places["data"] / "sessions" / "admin"
        argv = self._held(tmp_path, inner)
        mask = argv.index(places["sessions"])
        assert argv[mask - 1] == "--tmpfs" and mask > argv.index(str(inner))

    def test_under_readable_roots_a_root_inside_the_secrets_brings_back_itself_alone(self, places, tmp_path):
        """Not the directory's other files (measured: config/llm.yaml read through a root of config/agents)."""
        agents = os.path.join(places["secrets"], "agents")
        argv = self._held(tmp_path, Path(agents))
        assert argv[argv.index(places["secrets"]) - 1] == "--tmpfs"
        assert argv.count(agents) >= 2 and os.path.join(places["secrets"], "config.yaml") not in argv

    def test_the_env_files_are_hidden_and_the_rest_bound_back(self, places, tmp_path):
        argv = self._bwrap("read-only", tmp_path / "ws")
        secrets, real = places["secrets"], places["real"]
        tmpfs = argv.index(secrets) - 1
        assert argv[tmpfs] == "--tmpfs"
        for name in ("agents", "config.yaml", "secrets.env.example"):
            entry = os.path.join(secrets, name)
            at = argv.index(entry)
            assert argv[at - 1:at + 2] == ["--ro-bind-try", entry, entry] and at > tmpfs
        for name in ("local.env", "UPPER.ENV", "local.env.bak"):  # there, so git sees no deletion, but closed
            at = argv.index(os.path.join(secrets, name))
            assert argv[at - 2:at] == ["--ro-bind", "/dev/null"] and argv.count(argv[at]) == 1
        assert not any(a.endswith(".tmp") for a in argv), "a write in progress was bound back"
        assert argv[argv.index("--remount-ro"):argv.index("--remount-ro") + 2] == ["--remount-ro", secrets]
        assert real(places["data"] / "users.db") in argv

    def test_the_masks_come_after_a_workspace_that_holds_them(self, places):
        root = places["real"](places["install"])
        argv = self._bwrap("workspace-write", root)
        assert argv.index(places["secrets"]) > argv.index(root), "the workspace bind would expose them again"
        entry = os.path.join(places["secrets"], "config.yaml")
        assert argv[argv.index(entry) - 1] == "--bind-try", "an entry of the workspace stays writable"

    @pytest.mark.parametrize("mode, root", [("workspace-write", "ws"), ("read-only", "install")])
    def test_the_configuration_is_writable_only_as_part_of_a_workspace_that_is(self, places, tmp_path, mode, root):
        """From any other workspace a command could switch the sandbox off for the next start."""
        argv = self._bwrap(mode, places["real"](tmp_path / root))
        entry = os.path.join(places["secrets"], "config.yaml")
        assert argv[argv.index(entry) - 1] == "--ro-bind-try" and argv.count(entry) == 2

    def test_the_user_store_files_that_exist_are_bound_to_dev_null(self, places, tmp_path):
        argv = self._bwrap("read-only", tmp_path / "ws")
        real = places["real"]
        for name in ("users.db", "users.db-wal"):
            target = real(places["data"] / name)
            assert argv[argv.index(target) - 2:argv.index(target) + 1] == ["--ro-bind", "/dev/null", target]
        assert real(places["data"] / "users.db-shm") not in argv, "bwrap fails on a target that does not exist"

    def test_a_private_directory_becomes_an_empty_read_only_tmpfs(self, places, tmp_path):
        argv = self._bwrap("workspace-write", tmp_path / "ws")
        at = argv.index(places["sessions"])
        assert argv[at - 1:at + 3] == ["--tmpfs", places["sessions"], "--remount-ro", places["sessions"]]

    @pytest.mark.parametrize("mounts, names", [
        ("30 22 8:17 / /mnt/disk rw - ext4 /dev/sdb1 rw\n"
         "31 22 8:17 /our\\040data /opt/hive/data rw - ext4 /dev/sdb1 rw\n", ["/mnt/disk/our data/users.db"]),
        ("31 22 8:1 /srv/data /opt/hive/data rw - ext4 /dev/sda1 rw\n", ["/srv/data/users.db"]),
        ("30 22 8:17 / /mnt/disk rw - ext4 /dev/sdb1 rw\n"
         "31 22 8:17 /data /opt/hive/data rw - ext4 /dev/sdb1 rw\n"
         "32 30 0:40 / /mnt/disk rw - tmpfs tmpfs rw\n", []),  # covered by a later mount
        ("30 22 8:33 / /mnt/disk rw - ext4 /dev/sdc1 rw\n", []),  # another file system
        ("", []),
    ], ids=["another disk", "same disk", "covered", "unrelated", "no mount"])
    def test_a_bound_data_directory_is_found_where_it_comes_from(self, monkeypatch, tmp_path, mounts, names):
        """A mask holds for one path, and a bind mount leaves the folder readable under its first one."""
        listing = tmp_path / "mountinfo"
        listing.write_text("22 1 8:1 / / rw - ext4 /dev/sda1 rw\n" + mounts, encoding="utf-8")
        monkeypatch.setattr(sandbox_bwrap, "_MOUNTINFO", listing)
        monkeypatch.setattr(os.path, "realpath", lambda path, **_: str(path))  # these paths are not of this host
        found = sandbox_bwrap._other_names([Path("/opt/hive/data/users.db")])
        assert [path.as_posix() for path in found] == names

    def test_every_name_of_a_private_place_is_hidden(self, places, tmp_path, monkeypatch):
        disk = tmp_path / "disk"
        (disk / "sessions").mkdir(parents=True)
        (disk / "users.db").write_text("")
        monkeypatch.setattr(sandbox_bwrap, "_other_names",
                            lambda found: [disk / Path(p).name for p in found if (disk / Path(p).name).exists()])
        argv = self._bwrap("workspace-write", tmp_path / "ws")
        store, sessions = places["real"](disk / "users.db"), places["real"](disk / "sessions")
        assert argv[argv.index(store) - 2:argv.index(store)] == ["--ro-bind", "/dev/null"]
        assert argv[argv.index(sessions) - 1] == "--tmpfs"

    def test_a_link_in_the_secrets_directory_is_recreated_not_bound(self, places, tmp_path):
        """A bind would mount the target under the link's name, beyond the workspace rule and the masks."""
        link = Path(places["secrets"]) / "linkdir"
        try:
            os.symlink(str(tmp_path / "outside"), link, target_is_directory=True)
        except OSError:
            pytest.skip("this host may not create symlinks")
        argv = self._bwrap("workspace-write", places["real"](places["install"]))
        at = argv.index(str(link))
        assert argv[at - 2:at + 1] == ["--symlink", os.readlink(link), str(link)]
        assert argv.count(str(link)) == 1, "the link was bound as well"

    @pytest.mark.parametrize("inside", ["secrets", "sessions"])
    def test_a_workspace_inside_a_private_place_is_refused(self, places, bubblewrap, inside):
        root = Path(os.path.realpath(places[inside])) / "sub"
        root.mkdir()
        sandbox = ProcessSandbox(mode="workspace-write", workspace_root=root)
        with pytest.raises(SandboxUnavailable, match="lies inside"):
            sandbox.confine(CMD)

    def test_seatbelt_denies_them_by_path_after_the_workspace(self, places, tmp_path, monkeypatch):
        monkeypatch.setattr(sandbox_seatbelt, "_kernel_path", lambda p: str(p))
        monkeypatch.setattr(sandbox_seatbelt, "_case_sensitive_ancestor", lambda p: None)
        argv = list(sandbox_seatbelt._Seatbelt("/usr/bin/sandbox-exec", str(tmp_path / "t")).wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=tmp_path / "ws"), CMD, None, {}).argv)
        profile = argv[argv.index("-p") + 1]
        deny = profile.index("(deny file-read* file-write*")
        assert deny > profile.index('(allow file-write* (subpath (param "WORKSPACE_ROOT")))')
        params = {argv[i + 1].split("=", 1)[0]: argv[i + 1].split("=", 1)[1]
                  for i, a in enumerate(argv) if a == "-D"}
        named = {params[name] for name in params if name in profile[deny:]}
        data = places["data"]
        assert {str(data / "users.db"), str(data / "users.db-journal"), str(data / "sessions")} <= named
        rule = re.search(r'subpath \(param "SECRETS_DIR"\)\) \(regex #"(.+?)"\)\s+\(require-not \(regex #"(.+?)"', profile[deny:])
        hidden = [name for name in ("local.env", "local.env~", ".local.env.0123abcd.tmp", ".env.local",
                                    "secrets.env.example", "config.yaml")
                  if re.search(rule[1], f"/srv/.envs/config/{name}") and not re.search(rule[2], name)]
        assert hidden == ["local.env", "local.env~", ".local.env.0123abcd.tmp", ".env.local"]
        # The directories holding them, and every one above, may not be renamed: a rule by path would
        # no longer match their files.
        fixed = profile.index("(deny file-write*\n", deny)
        kept = {params[name] for name in params if name.startswith("PRIVATE_ANCESTOR_") and name in profile[fixed:]}
        assert {str(places["install"] / "config"), str(data), str(places["install"])} <= kept

    def test_seatbelt_pins_symlinks_on_the_way_to_private_places(self, places, tmp_path, monkeypatch):
        from agent_system.utils import path_sandbox

        hop = places["install"] / "data_link"
        monkeypatch.setattr(path_sandbox, "links_on", lambda p: [hop] if "sessions" in str(p) else [])
        monkeypatch.setattr(sandbox_seatbelt, "_kernel_path", lambda p: str(p))
        monkeypatch.setattr(sandbox_seatbelt, "_case_sensitive_ancestor", lambda p: None)
        argv = list(sandbox_seatbelt._Seatbelt("/usr/bin/sandbox-exec", str(tmp_path / "t")).wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=tmp_path / "ws"), CMD, None, {}).argv)
        profile = argv[argv.index("-p") + 1]
        deny = profile.index("(deny file-read* file-write*")
        fixed = profile.index("(deny file-write*\n", deny)
        params = {argv[i + 1].split("=", 1)[0]: argv[i + 1].split("=", 1)[1]
                  for i, a in enumerate(argv) if a == "-D"}
        kept = {params[name] for name in params if name.startswith("PRIVATE_ANCESTOR_") and name in profile[fixed:]}
        assert str(hop) in kept


class TestAMaskCannotBeSlippedOff:
    """The masks go by path, computed for each command: a command that moves the folder above a private place, or
    replaces a link on the way to it, must not leave the next command the old files. The command line here; by hand
    the same attacks ran under bwrap 0.9.0: they read and wrote the user store before, and fail now."""

    @pytest.fixture
    def install(self, tmp_path, monkeypatch):
        """An installation through the real _private_places; ``data`` is asked for at each call, as there."""
        from agent_system.utils import path_sandbox

        root = Path(os.path.realpath(tmp_path)) / "above" / "install"
        (root / "config").mkdir(parents=True)
        (root / "data" / "sessions").mkdir(parents=True)
        for suffix in ("", "-wal"):
            (root / "data" / f"users.db{suffix}").write_text("")
        now = {"config": root / "config", "data": root / "data"}
        monkeypatch.setattr(path_sandbox, "private_places", lambda: (
            now["config"], now["data"] / "users.db", (now["data"] / "sessions",)))
        monkeypatch.setattr(path_sandbox, "private_files", lambda: ())
        monkeypatch.setattr(sandbox_core, "_private_places", _PRIVATE_PLACES)
        return root, now

    @staticmethod
    def _argv(root, mode="workspace-write"):
        argv = list(sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode=mode, workspace_root=root), CMD, None, {}).argv)
        return argv[:argv.index("--")]

    @staticmethod
    def _bound(argv):
        return [argv[i + 1] for i, a in enumerate(argv) if a == "--bind" and argv[i + 1] == argv[i + 2]]

    def test_the_data_directory_is_a_mount_point_below_the_masks(self, install):
        root, _ = install
        argv = self._argv(root)
        assert self._bound(argv) == [str(root), str(root / "data")]
        for hidden in (root / "data" / "users.db", root / "data" / "users.db-wal", root / "data" / "sessions"):
            assert argv.index(str(hidden)) > argv.index(str(root / "data"))

    def test_every_folder_between_the_workspace_and_a_private_place_is(self, install):
        root, _ = install
        top = root.parent.parent
        assert self._bound(self._argv(top)) == [str(top), str(root.parent), str(root), str(root / "data")]

    def test_nothing_is_bound_writable_for_a_workspace_elsewhere_or_in_read_only(self, install, tmp_path):
        root, _ = install
        elsewhere = Path(os.path.realpath(tmp_path)) / "ws"
        assert self._bound(self._argv(elsewhere)) == [str(elsewhere)]
        assert self._bound(self._argv(root, mode="read-only")) == []

    def test_a_place_hidden_once_stays_hidden_when_the_path_leads_elsewhere(self, install, tmp_path):
        root, now = install
        before = self._argv(root)
        other = Path(os.path.realpath(tmp_path)) / "other"
        (other / "config").mkdir(parents=True)
        now.update(config=other / "config", data=other)
        argv = self._argv(root)
        store = argv.index(str(root / "data" / "users.db"))
        assert argv[store - 2:store] == ["--ro-bind", "/dev/null"]
        for folder in (root / "data" / "sessions", root / "config"):
            at = argv.index(str(folder))
            assert str(folder) in before and argv[at - 1] == "--tmpfs"

    def test_a_target_a_command_made_up_is_hidden_only_while_it_is_there(self, install, tmp_path, monkeypatch):
        """A private folder linked to another terminal's workspace: that terminal was refused until the process
        restarted, the link long gone (measured)."""
        root, _ = install
        real, leads = os.path.realpath, {}
        monkeypatch.setattr(os.path, "realpath", lambda p, **kw: leads.get(str(p)) or real(p, **kw))
        other = Path(real(tmp_path)) / "other"
        self._argv(other)
        leads[str(root / "data" / "sessions")] = str(other)
        with pytest.raises(SandboxUnavailable):
            self._argv(other)
        leads.clear()
        assert self._bound(self._argv(other)) == [str(other)]

    def test_the_companions_of_a_linked_user_store_are_hidden_where_sqlite_keeps_them(
            self, install, tmp_path, monkeypatch):
        root, _ = install
        real = tmp_path / "state" / "users.db"
        real.parent.mkdir()
        for suffix in ("", "-journal"):
            Path(f"{real}{suffix}").write_text("")
        (root / "data" / "users.db").unlink()
        try:
            os.symlink(real, root / "data" / "users.db")
        except OSError:  # this host may not: what resolving the link would say
            resolve, link = os.path.realpath, str(root / "data" / "users.db")
            monkeypatch.setattr(os.path, "realpath", lambda p, **kw: resolve(real if str(p) == link else p, **kw))
        argv = self._argv(root)
        at = argv.index(os.path.realpath(f"{real}-journal"))
        assert argv[at - 2:at] == ["--ro-bind", "/dev/null"]

    @pytest.mark.parametrize("closed, asked, kept", [
        ("data", "data", "cannot be looked at"), ("data/users.db", "data", "cannot be looked at"),
        ("data", "src", "cannot be looked at"), (".git", ".", "cannot be read"), (".git/hooks", ".", "cannot be read"),
        (".git/worktrees", ".", "cannot be read"), (".git/modules", ".", "cannot be read"),
        (".git/modules/x", ".", "cannot be read"), ("data", "src", None)])
    def test_what_a_command_closed_to_the_look_refuses_the_next(self, install, monkeypatch, closed, asked, kept):
        """``chmod 0 data``: what could not be seen was taken for not there, and left open for the next command to
        open again, or for one of another terminal. In another user's folder a command changes no rights."""
        root, _ = install
        for folder in ("hooks", "worktrees", "modules/x"):
            (root / ".git" / folder).mkdir(parents=True)
        owner = os.stat(root).st_uid
        monkeypatch.setattr(os, "geteuid", lambda: owner if kept else owner + 1, raising=False)
        (root / "src").mkdir()
        look = os.stat

        def stat(path, *args, **options):
            if not isinstance(path, int) and _within_text(str(path), str(root / closed)):
                raise PermissionError(13, "Permission denied", str(path))
            return look(path, *args, **options)
        sandbox = ProcessSandbox(mode="workspace-write", workspace_root=root / "src" if asked == "src" else root,
                                 git_writable=True)
        monkeypatch.setattr(os, "stat", stat)
        if kept:
            with pytest.raises(SandboxUnavailable, match=kept):
                sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(sandbox, CMD, None, {})
        else:
            assert sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(sandbox, CMD, None, {})

    def test_an_env_file_a_command_made_up_is_hidden_only_while_it_is_there(self, install, monkeypatch):
        """``ln -s /usr/bin/bash .envx``: every terminal had no bash until the server restarted."""
        from agent_system.utils import path_sandbox

        root, _ = install
        there = [root / ".env"]
        monkeypatch.setattr(path_sandbox, "installation_env_files", lambda: tuple(there))
        assert root / ".env" in sandbox_core._private_places()[1]
        there[:] = [root / ".envx"]
        assert {root / ".env", root / ".envx"} <= set(sandbox_core._private_places()[1])
        there.clear()
        now = sandbox_core._private_places()[1]
        assert root / ".env" in now and root / ".envx" not in now

    @pytest.mark.parametrize("closed", ["", "config"])
    def test_a_folder_that_does_not_list_is_not_one_without_env_files(self, install, monkeypatch, closed):
        """``chmod a-r`` on the installation, and the next command read its .env."""
        from agent_system.utils import path_sandbox

        root, _ = install
        monkeypatch.setattr(path_sandbox, "PROJECT_ROOT", root)
        listed = os.listdir

        def listdir(path="."):
            if not isinstance(path, int) and Path(path) == root / closed:
                raise PermissionError(13, "Permission denied", str(path))
            return listed(path)
        monkeypatch.setattr(os, "listdir", listdir)
        owner = os.stat(root).st_uid
        monkeypatch.setattr(os, "geteuid", lambda: owner, raising=False)
        with pytest.raises(SandboxUnavailable, match="does not list"):
            sandbox_core._private_places()
        monkeypatch.setattr(os, "geteuid", lambda: owner + 1, raising=False)
        sandbox_core._private_places()  # another user's: closed to the command as well

    def test_the_env_files_of_the_installation_itself_are_hidden(self, install, monkeypatch):
        from agent_system.utils import path_sandbox

        root, _ = install
        monkeypatch.setattr(path_sandbox, "PROJECT_ROOT", root)
        for name in (".env", ".envrc", ".env.example"):
            (root / name).write_text("KEY=x")
        argv = self._argv(root)
        closed = [Path(a).name for i, a in enumerate(argv) if argv[i - 1] == "/dev/null" and Path(a).parent == root]
        assert closed == [".env", ".envrc"]

    def test_the_target_of_a_linked_credential_file_is_hidden(self, install, tmp_path):
        root, _ = install
        target = Path(os.path.realpath(tmp_path)) / "keys"
        target.write_text("KEY=x")
        self._link(root / "config" / "local.env", target)
        argv = self._argv(tmp_path / "ws")
        at = argv.index(str(target))
        assert argv[at - 2:at] == ["--ro-bind", "/dev/null"]

    @staticmethod
    def _link(link, target):
        try:
            link.symlink_to(target)
        except OSError:
            pytest.skip("this account may not create symlinks")

    def test_a_credential_file_linked_within_config_is_not_mounted_over_twice(self, install, tmp_path):
        """local.env -> prod.env: the tmpfs over config/ hides prod.env once with /dev/null (so git sees no deletion).
        A second mount from the linked-target pass found no place on the read-only tmpfs and broke bwrap (measured).
        A non-credential target that comes back (keys.txt) is still hidden with /dev/null."""
        root, _ = install
        config = root / "config"
        (config / "prod.env").write_text("KEY=x")
        (config / "keys.txt").write_text("KEY=x")
        self._link(config / "local.env", config / "prod.env")
        self._link(config / "other.env", config / "keys.txt")
        argv = self._argv(tmp_path / "ws")
        prod = str(config / "prod.env")
        assert argv.count(prod) == 1
        at = argv.index(prod)
        assert argv[at - 2:at] == ["--ro-bind", "/dev/null"]
        last = len(argv) - 1 - argv[::-1].index(str(config / "keys.txt"))
        assert argv[last - 2:last] == ["--ro-bind", "/dev/null"]

    def test_a_credential_link_a_command_made_up_is_forgotten_with_it(self, install, tmp_path):
        """In a config/ a command put in place of a linked one: its links' targets stayed hidden from every
        terminal until the process restarted (measured)."""
        root, _ = install
        self._argv(root)
        target = Path(os.path.realpath(tmp_path)) / "theirs"
        target.write_text("x")
        link = root / "config" / "made-up.env"
        self._link(link, target)
        assert str(target) in self._argv(tmp_path / "ws")
        link.unlink()
        assert str(target) not in self._argv(tmp_path / "ws")

    def test_an_unchanged_installation_gets_the_same_command_line_every_time(self, install):
        root, _ = install
        argv = self._argv(root)
        assert argv == self._argv(root)
        # Asked twice within one command already: config/ taken for an earlier place would be hidden whole.
        hidden = [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"]
        assert hidden == ["/tmp", str(root / "config"), str(root / "data" / "sessions")]


class TestTheNamedSecretsFileIsHidden:
    """paths.secrets_file (outside config/): a private file like the user store, through the real places."""

    @pytest.fixture
    def named(self, tmp_path, monkeypatch):
        """The real _private_places over an installation without its other places."""
        from agent_system.config import environment
        from agent_system.utils import path_sandbox

        gone = tmp_path / "no-installation"
        monkeypatch.setattr(path_sandbox, "private_places", lambda: (gone / "config", gone / "users.db", ()))
        monkeypatch.setattr(sandbox_core, "_private_places", _PRIVATE_PLACES)
        file = tmp_path / "etc" / "env"
        file.parent.mkdir()
        file.write_text("KEY=x\n")
        monkeypatch.setattr(environment, "_named_files", {str(file): None})
        return file

    def test_bubblewrap_binds_dev_null_over_it(self, named, tmp_path):
        argv = list(sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="read-only", workspace_root=tmp_path / "ws"), CMD, None, {}).argv)
        at = argv.index(os.path.realpath(named))
        assert argv[at - 2:at] == ["--ro-bind", "/dev/null"]

    def test_seatbelt_denies_it_and_its_folder_may_not_be_renamed(self, named, tmp_path, monkeypatch):
        monkeypatch.setattr(sandbox_seatbelt, "_kernel_path", lambda p: str(p))
        monkeypatch.setattr(sandbox_seatbelt, "_case_sensitive_ancestor", lambda p: None)
        argv = list(sandbox_seatbelt._Seatbelt("/usr/bin/sandbox-exec", str(tmp_path / "t")).wrap(
            ProcessSandbox(mode="read-only", workspace_root=tmp_path / "ws"), CMD, None, {}).argv)
        profile = argv[argv.index("-p") + 1]
        params = {argv[i + 1].split("=", 1)[0]: argv[i + 1].split("=", 1)[1]
                  for i, a in enumerate(argv) if a == "-D"}
        deny = profile.index("(deny file-read* file-write*")
        fixed = profile.index("(deny file-write*\n", deny)
        assert str(named) in {params[n] for n in params if n.startswith("USER_STORE_") and n in profile[deny:fixed]}
        assert str(named.parent) in {params[n] for n in params if n.startswith("PRIVATE_ANCESTOR_")
                                     and n in profile[fixed:]}


class TestReadableRoots:
    """Reads held to the system, the workspace and the listed roots (Codex's restricted read). Measured live under
    bubblewrap 0.9.0: a listed root and the workspace read, another folder and /root, /home do not exist, python3
    and git run, /, /usr and the roots refuse writes, /tmp takes them, a credential below a root stays hidden."""

    @staticmethod
    def _argv(tmp_path, mode="workspace-write", roots=None):
        sandbox = ProcessSandbox.from_config(
            {"mode": mode, "workspace_root": str(tmp_path / "ws"),
             "readable_roots": [str(tmp_path / "listed")] if roots is None else list(roots)}, base=tmp_path)
        return list(sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(sandbox, CMD, None, {}).argv), sandbox

    def test_the_root_is_empty_and_the_readable_places_are_bound_into_it(self, tmp_path, monkeypatch):
        monkeypatch.setattr(sandbox_core.os.path, "islink", lambda p: False)  # a merged /usr links /bin: its own test below
        argv, sandbox = self._argv(tmp_path)
        assert ["--ro-bind", "/", "/"] not in [argv[i:i + 3] for i in range(len(argv))]
        start = argv.index("--tmpfs")
        assert argv[start:start + 2] == ["--tmpfs", "/"]
        listed = str(tmp_path / "listed")
        for root in (*sandbox_bwrap._PLATFORM_READ_ROOTS, listed):
            at = argv.index(root)
            assert argv[at - 1:at + 2] == ["--ro-bind-try", root, root] and at > start, root
        workspace = argv.index(str(sandbox.workspace_root))
        assert workspace > argv.index(listed), "the workspace's own bind comes after the roots"

    @staticmethod
    def _plain(*roots):
        sandbox = ProcessSandbox(mode="read-only", workspace_root=Path("/srv/ws"), readable_roots=tuple(map(Path, roots)))
        return list(sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(sandbox, CMD, None, {}).argv)

    def test_the_roots_lie_under_the_sandboxs_own_mounts_but_one_below_tmp_over_its_tmpfs(self):
        """A root of / bound after /dev, /proc and /tmp showed the host's /proc (other processes' environment);
        one below /tmp bound before the tmpfs was covered by it (both measured)."""
        argv = self._plain("/", "/tmp/build")
        tmpfs = argv.index("/tmp")
        assert argv[tmpfs - 1] == "--tmpfs"
        triples = [argv[i:i + 3] for i in range(len(argv))]
        whole = triples.index(["--ro-bind-try", str(Path("/")), str(Path("/"))])  # as this host spells it
        below = argv.index(str(Path("/tmp/build")))
        assert whole < argv.index("/dev") < argv.index("/proc") < tmpfs < below

    @pytest.mark.parametrize("root", ["/tmp", "/proc", "/proc/1", "/dev", "/dev/shm",
                                      "/tmp/../proc", "//proc", "/tmp/", "/tmp/build/../../dev"])
    def test_a_root_where_the_sandbox_mounts_its_own_is_refused(self, root):
        with pytest.raises(SandboxUnavailable, match="mounts its own"):
            self._plain(root)

    @pytest.mark.parametrize("root", ["/tmp", "/proc/1", "/tmp/../dev"])
    def test_such_a_root_does_not_even_load(self, tmp_path, root):
        """Refused at load, not at the first command: the model's tool text would promise reads that fail."""
        with pytest.raises(ValueError, match="mounts its own"):
            ProcessSandbox.from_config({"mode": "read-only", "readable_roots": [root]}, base=tmp_path)

    def test_a_system_directory_linking_into_another_is_recreated_as_the_link(self, monkeypatch):
        """/lib -> usr/lib bound showed /usr/lib's files a second time, beyond the masks (measured)."""
        real_islink, real_realpath = os.path.islink, os.path.realpath
        monkeypatch.setattr(sandbox_core.os.path, "islink", lambda p: p == "/lib" or real_islink(p))
        monkeypatch.setattr(sandbox_core.os.path, "realpath", lambda p, **kw: "/usr/lib" if p == "/lib" else real_realpath(p))
        monkeypatch.setattr(sandbox_core.os, "readlink", lambda p: "usr/lib")
        argv = self._plain("/srv/docs")
        at = argv.index("/lib")
        assert argv[at - 2:at + 1] == ["--symlink", "usr/lib", "/lib"]

    def test_the_resolvers_configuration_is_bound_where_it_points(self, tmp_path, monkeypatch):
        """/etc/resolv.conf links into /run or /mnt/wsl; without its target no host name resolved (measured)."""
        target = "/run/systemd/resolve/stub-resolv.conf"
        real = os.path.realpath
        monkeypatch.setattr(sandbox_core.os.path, "islink", lambda p: p == "/etc/resolv.conf")
        monkeypatch.setattr(sandbox_core.os.path, "realpath", lambda p, **kw: target if p == "/etc/resolv.conf" else real(p))
        argv, _ = self._argv(tmp_path)
        at = argv.index(target)
        assert argv[at - 1:at + 2] == ["--ro-bind-try", target, target]

    def test_the_root_turns_read_only_last(self, tmp_path):
        argv, _ = self._argv(tmp_path, mode="read-only")
        assert argv[argv.index("--") - 2:argv.index("--")] == ["--remount-ro", "/"]

    def test_without_them_everything_reads_as_before(self, tmp_path):
        argv = list(sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="read-only", workspace_root=tmp_path), CMD, None, {}).argv)
        at = argv.index("--ro-bind")
        assert argv[at:at + 3] == ["--ro-bind", "/", "/"]
        assert ["--remount-ro", "/"] not in [argv[i:i + 2] for i in range(len(argv))]

    @pytest.mark.parametrize("block", [{"readable_roots": None}, {"mode": "workspace-write", "readable_roots": None}])
    def test_a_list_left_without_a_value_is_refused(self, tmp_path, block):
        """What is left when its last entry is commented out: read as not set, it opened every folder for reading."""
        with pytest.raises(ValueError, match=r"readable_roots has no value.*\[\]"):
            ProcessSandbox.from_config(block, base=tmp_path)

    @pytest.mark.parametrize("key", ["readable_roots", "writable_roots"])
    def test_relative_roots_count_as_in_allowed_directories(self, tmp_path, monkeypatch, key):
        """From the installation, data/... in the data directory, "." where the terminal starts."""
        from agent_system import paths

        monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path / "inst")
        monkeypatch.setenv(paths.DATA_DIR_ENV, str(tmp_path / "disk"))
        sandbox = ProcessSandbox.from_config(
            {"mode": "workspace-write", key: ["docs", "data/ws", ".", str(tmp_path / "b")]}, base=tmp_path / "start")
        assert getattr(sandbox, key) == tuple(
            (tmp_path / part).resolve() for part in ("inst/docs", "disk/ws", "start", "b"))

    @pytest.mark.parametrize("config", [
        {"mode": "read-only", "readable_roots": "src"},
        {"mode": "read-only", "readable_roots": ["src", ""]},
        {"mode": "read-only", "readable_roots": [3]},
        {"mode": "danger-full-access", "readable_roots": ["src"]},
    ], ids=["bare_value", "empty_entry", "not_a_path", "full_access"])
    def test_a_setting_that_would_hold_nothing_refuses_to_load(self, tmp_path, config):
        with pytest.raises(ValueError, match="readable_roots"):
            ProcessSandbox.from_config(config, base=tmp_path)

    def test_seatbelt_refuses_them_rather_than_reading_everywhere(self, tmp_path):
        _, sandbox = self._argv(tmp_path)
        with pytest.raises(SandboxUnavailable, match="readable_roots"):
            sandbox_seatbelt._Seatbelt("/usr/bin/sandbox-exec", str(tmp_path / "t")).wrap(sandbox, CMD, None, {})

    def test_the_model_is_told_where_it_reads(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ps, "_host", lambda: "linux")
        monkeypatch.setattr("agent_system.utils.sandbox_bwrap._is_out_of_the_question", lambda: False)
        _, sandbox = self._argv(tmp_path)
        assert str(tmp_path / "listed") in sandbox.describe_for_model()
        assert "read only" not in ProcessSandbox(mode="read-only", workspace_root=tmp_path).describe_for_model()

    def test_on_macos_the_model_is_told_its_commands_are_refused(self, tmp_path, monkeypatch):
        """Seatbelt refuses readable_roots at every command; the tool text must not promise a sandboxed run."""
        monkeypatch.setattr(ps, "_host", lambda: "macos")
        _, sandbox = self._argv(tmp_path)
        assert sandbox.describe_for_model().startswith("Commands are refused here")
        assert ProcessSandbox(mode="read-only", workspace_root=tmp_path).describe_for_model().startswith(
            "Commands run sandboxed")


class TestNetworkAccess:
    """``network_access: false`` as Codex names it: the command gets a network namespace of its own (loopback
    only). Measured live under bubblewrap: see the commit; the argv and the load rules here."""

    @staticmethod
    def _argv(sandbox):
        return list(sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(sandbox, CMD, None, {}).argv)

    def test_off_unshares_the_network(self, tmp_path):
        sandbox = ProcessSandbox.from_config({"mode": "workspace-write", "network_access": False}, base=tmp_path)
        argv = self._argv(sandbox)
        assert "--unshare-net" in argv[:argv.index("--")]

    @pytest.mark.parametrize("config", [{"mode": "workspace-write"}, {"mode": "read-only", "network_access": True}])
    def test_by_default_the_network_stays(self, tmp_path, config):
        assert "--unshare-net" not in self._argv(ProcessSandbox.from_config(config, base=tmp_path))

    def test_without_a_mode_it_asks_for_confinement_even_when_the_default_is_off(self, tmp_path):
        sandbox = ProcessSandbox.from_config({"network_access": False}, base=tmp_path, default="off")
        assert (sandbox.mode, sandbox.network_access) == ("workspace-write", False)

    def test_naming_it_open_asks_for_nothing(self, tmp_path):
        sandbox = ProcessSandbox.from_config({"network_access": True}, base=tmp_path, default="off")
        assert sandbox.mode == "danger-full-access"

    def test_off_loads_the_filter_through_a_launcher(self, tmp_path):
        """bwrap reads ``--seccomp 9`` from fd 9, which the shell in front opens from the filter file."""
        argv = self._argv(ProcessSandbox(mode="workspace-write", workspace_root=tmp_path, network_access=False))
        launcher = argv[:argv.index("/usr/bin/bwrap")]
        assert launcher[:2] == ["/bin/sh", "-c"] and "9<" in launcher[2]
        assert Path(launcher[-1]).read_bytes() == sandbox_bwrap._no_network_filter()
        assert argv[argv.index("--seccomp") + 1] == "9"

    def test_open_needs_no_launcher(self, tmp_path):
        argv = self._argv(ProcessSandbox(mode="workspace-write", workspace_root=tmp_path))
        assert argv[0] == "/usr/bin/bwrap" and "--seccomp" not in argv

    def test_a_host_that_cannot_cut_it_refuses_the_command(self, tmp_path, monkeypatch):
        backend = sandbox_bwrap._Bubblewrap("/usr/bin/bwrap")
        backend._network_problem = "bwrap: loopback: Failed RTM_NEWADDR"
        monkeypatch.setattr(ps, "_select_backend", lambda: backend)
        sandbox = ProcessSandbox(mode="workspace-write", workspace_root=tmp_path, network_access=False)
        with pytest.raises(SandboxUnavailable, match="RTM_NEWADDR"):
            sandbox.confine(CMD)


    def test_off_hides_the_hosts_run_where_the_whole_root_shows(self, tmp_path):
        """systemd-resolved answered DNS over D-Bus from a cage without network and sent the query out (measured)."""
        argv = self._argv(ProcessSandbox(mode="workspace-write", workspace_root=tmp_path, network_access=False))
        pairs = [argv[i:i + 2] for i in range(len(argv))]
        at = pairs.index(["--tmpfs", "/run"])
        assert pairs.index(["--ro-bind", "/"]) < at < argv.index(str(tmp_path)), "after the root, before the workspace"

    @pytest.mark.parametrize("sandbox", [
        dict(network_access=True), dict(network_access=False, readable_roots=(Path("/srv/docs"),))],
        ids=["network_on", "readable_roots"])
    def test_run_stays_where_the_network_is_on_or_run_is_not_there(self, tmp_path, sandbox):
        argv = self._argv(ProcessSandbox(mode="workspace-write", workspace_root=tmp_path, **sandbox))
        assert ["--tmpfs", "/run"] not in [argv[i:i + 2] for i in range(len(argv))]

    def test_a_var_run_of_its_own_is_emptied_as_well(self, tmp_path, monkeypatch):
        isdir, islink = os.path.isdir, os.path.islink
        monkeypatch.setattr(os.path, "isdir", lambda p: str(p) == "/var/run" or isdir(p))
        monkeypatch.setattr(os.path, "islink", lambda p: str(p) != "/var/run" and islink(p))
        argv = self._argv(ProcessSandbox(mode="workspace-write", workspace_root=tmp_path, network_access=False))
        at = argv.index("/var/run")
        assert argv[at - 1] == "--tmpfs" and at < argv.index(str(tmp_path))

    def test_a_filter_file_of_another_user_is_not_ours(self, monkeypatch):
        program = sandbox_bwrap._no_network_filter()
        path = sandbox_bwrap._no_network_filter_path()
        assert sandbox_bwrap._holds(path, program)
        monkeypatch.setattr(os, "getuid", lambda: os.lstat(path).st_uid + 1, raising=False)
        assert not sandbox_bwrap._holds(path, program)

    def test_a_filter_file_that_is_not_ours_any_more_is_written_anew(self):
        first = sandbox_bwrap._no_network_filter_path()
        Path(first).write_bytes(b"\x06\x00\x00\x00\x00\x00\xff\x7f")  # return ALLOW: an allow-all
        second = sandbox_bwrap._no_network_filter_path()
        assert second != first and Path(second).read_bytes() == sandbox_bwrap._no_network_filter()

    def test_a_check_that_could_not_run_is_asked_again(self, monkeypatch):
        backend = sandbox_bwrap._Bubblewrap("/usr/bin/bwrap")
        def timeout(*args, **kwargs):
            raise sandbox_bwrap.subprocess.TimeoutExpired("bwrap", 10)
        monkeypatch.setattr(sandbox_bwrap.subprocess, "run", timeout)
        assert "did not run" in backend.network_problem()
        assert backend._network_problem is None

    @pytest.mark.skipif(os.name == "nt", reason="runs a shell script as the bwrap")
    def test_a_bwrap_that_cannot_cut_it_is_found_by_running_it(self, tmp_path):
        fake = tmp_path / "bwrap"
        fake.write_text("#!/bin/sh\necho 'bwrap: loopback: Failed RTM_NEWADDR' >&2\nexit 1\n")
        fake.chmod(0o755)
        problem = sandbox_bwrap._Bubblewrap(str(fake)).network_problem()
        assert "exit 1" in problem and "RTM_NEWADDR" in problem

    @pytest.mark.skipif(os.name == "nt", reason="runs the launcher")
    def test_the_launcher_hands_bwrap_the_filter_on_fd_9(self, tmp_path):
        out, fake = tmp_path / "fd9", tmp_path / "bwrap"
        fake.write_text(f"#!/bin/sh\ncat <&9 > '{out}'\n")
        fake.chmod(0o755)
        argv = sandbox_bwrap._Bubblewrap(str(fake)).wrap(
            ProcessSandbox(mode="read-only", workspace_root=tmp_path, network_access=False), CMD, None, {}).argv
        sandbox_bwrap.subprocess.run(argv, check=True, timeout=10)
        assert out.read_bytes() == sandbox_bwrap._no_network_filter()


def _run_bpf(program: bytes, nr: int, arch: int, arg0: int = 0) -> int:
    """Run a classic-BPF seccomp program over one seccomp_data (nr, arch, ip, args) -- the instructions
    the filter uses: load word, jeq, jge, return."""
    import struct
    data = struct.pack("=iIQ6Q", nr, arch, 0, arg0, 0, 0, 0, 0, 0)
    code = [struct.unpack_from("=HBBI", program, i) for i in range(0, len(program), 8)]
    pc, acc = 0, 0
    while True:
        op, jt, jf, k = code[pc]
        if op == 0x20:
            acc = struct.unpack_from("=I", data, k)[0]
        elif op in (0x15, 0x35):
            taken = acc == k if op == 0x15 else acc >= k
            pc += jt if taken else jf
        elif op == 0x06:
            return k
        else:
            raise AssertionError(f"unexpected BPF op {op:#x}")
        pc += 1


class TestTheNoNetworkFilter:
    """What the kernel answers, by running the program the filter file holds. Live under bwrap: see the commit."""

    X86, ARM, I386 = 0xC000003E, 0xC00000B7, 0x40000003
    ALLOW = 0x7FFF0000
    EAFNOSUPPORT = 0x00050000 | 97
    ENOSYS = 0x00050000 | 38

    @pytest.mark.parametrize("machine,arch,socket_nr", [("x86_64", X86, 41), ("aarch64", ARM, 198)])
    @pytest.mark.parametrize("family,allowed", [(1, True), (2, True), (10, True), (16, True),
                                                (40, False), (17, False), (31, False), (0, False)],
                             ids=["unix", "inet", "inet6", "netlink", "vsock", "packet", "bluetooth", "unspec"])
    def test_socket_opens_only_the_families_the_namespace_holds(self, machine, arch, socket_nr, family, allowed):
        verdict = _run_bpf(sandbox_bwrap._no_network_filter(machine), socket_nr, arch, family)
        assert verdict == (self.ALLOW if allowed else self.EAFNOSUPPORT)

    def test_only_the_low_half_counts_as_the_kernel_reads_an_int(self):
        assert _run_bpf(sandbox_bwrap._no_network_filter("x86_64"), 41, self.X86, (1 << 32) | 40) == self.EAFNOSUPPORT

    @pytest.mark.parametrize("machine,arch", [("x86_64", X86), ("aarch64", ARM)])
    def test_other_syscalls_pass(self, machine, arch):
        assert _run_bpf(sandbox_bwrap._no_network_filter(machine), 0, arch, 40) == self.ALLOW

    @pytest.mark.parametrize("nr,arch", [(425, X86), (425, ARM), (0x40000000 | 41, X86), (102, I386)],
                             ids=["io_uring_x86", "io_uring_arm", "x32", "foreign_arch"])
    def test_the_ways_around_the_family_check_are_closed(self, nr, arch):
        machine = "aarch64" if arch == self.ARM else "x86_64"
        assert _run_bpf(sandbox_bwrap._no_network_filter(machine), nr, arch, 2) == self.ENOSYS

    def test_an_architecture_without_a_filter_refuses(self):
        with pytest.raises(SandboxUnavailable, match="architecture"):
            sandbox_bwrap._no_network_filter("riscv64")

    @pytest.mark.parametrize("config", [
        {"mode": "danger-full-access", "network_access": False},
        {"mode": "workspace-write", "network_access": "false"},
        {"mode": "workspace-write", "network_access": 0},
    ], ids=["full_access", "string", "number"])
    def test_a_setting_that_would_hold_nothing_refuses_to_load(self, tmp_path, config):
        with pytest.raises(ValueError, match="network_access"):
            ProcessSandbox.from_config(config, base=tmp_path)

    def test_seatbelt_refuses_it_rather_than_leaving_the_network_open(self, tmp_path):
        sandbox = ProcessSandbox(mode="workspace-write", workspace_root=tmp_path, network_access=False)
        with pytest.raises(SandboxUnavailable, match="network_access"):
            sandbox_seatbelt._Seatbelt("/usr/bin/sandbox-exec", str(tmp_path / "t")).wrap(sandbox, CMD, None, {})

    def test_the_model_is_told(self, tmp_path, monkeypatch):
        monkeypatch.setattr(ps, "_host", lambda: "linux")
        monkeypatch.setattr("agent_system.utils.sandbox_bwrap._is_out_of_the_question", lambda: False)
        sandbox = ProcessSandbox(mode="workspace-write", workspace_root=tmp_path, network_access=False)
        assert "no network" in sandbox.describe_for_model()
        assert "no network" not in ProcessSandbox(mode="workspace-write", workspace_root=tmp_path).describe_for_model()
        monkeypatch.setattr(ps, "_host", lambda: "macos")
        assert sandbox.describe_for_model().startswith("Commands are refused here")


class TestTheProbeAsksTheRightQuestions:
    @pytest.fixture(autouse=True)
    def fresh(self):
        ps.reset_backend_cache()
        yield
        ps.reset_backend_cache()

    def test_its_scratch_lies_outside_tmp(self, monkeypatch):
        """Under /tmp the sandbox's private tmpfs takes the write outside, and the bait proves nothing."""
        monkeypatch.setattr(sandbox_bwrap, "_BWRAP_PLACES", (sys.executable,))
        monkeypatch.setattr(sandbox_bwrap, "_not_ours_to_trust", lambda executable: "")
        real_isdir = os.path.isdir
        monkeypatch.setattr(sandbox_core.os.path, "isdir", lambda p: p == "/var/tmp" or real_isdir(p))
        asked = {}

        def mkdtemp(**kwargs):
            asked.update(kwargs)
            raise OSError("stop here")
        monkeypatch.setattr(sandbox_bwrap.tempfile, "mkdtemp", mkdtemp)
        assert sandbox_bwrap._probe_bubblewrap() is None
        assert asked["dir"] == "/var/tmp"

    def test_the_file_checked_is_the_file_run(self, monkeypatch, tmp_path):
        link = tmp_path / "bwrap"
        try:
            os.symlink(sys.executable, link)
        except OSError:
            pytest.skip("this host may not create symlinks")
        checked = []
        monkeypatch.setattr(sandbox_bwrap, "_BWRAP_PLACES", (str(link),))
        monkeypatch.setattr(sandbox_bwrap, "_not_ours_to_trust", lambda executable: checked.append(executable) or "")
        script = "import pathlib, sys; pathlib.Path(sys.argv[1]).touch()"
        monkeypatch.setattr(sandbox_bwrap._Bubblewrap, "wrap", lambda self, sandbox, argv, cwd, env: sandbox_core.ConfinedCommand(
            argv=(sys.executable, "-c", script, *argv[3:]), env=env, enforcement="full", backend="bubblewrap"))
        backend = sandbox_bwrap._probe_bubblewrap()
        assert backend is not None, sandbox_core._backend_problem
        assert backend.executable == checked[0] == os.path.realpath(sys.executable)


class TestGrantedFolders:
    """Folders given to a sandbox, over links and beyond the workspace. The command line and the refusals here; the
    same cases ran by hand under a real bubblewrap."""

    @pytest.fixture
    def install(self, tmp_path, monkeypatch):
        """An installation, a project beside it and a data directory on "another disk"."""
        from agent_system import paths
        from agent_system.utils import path_sandbox

        top = Path(os.path.realpath(tmp_path))
        for folder in ("inst/src", "disk/data/workspace", "projects/alpha", "projects/beta"):
            (top / folder).mkdir(parents=True)
        monkeypatch.setattr(paths, "PROJECT_ROOT", top / "inst")
        monkeypatch.setattr(path_sandbox, "PROJECT_ROOT", top / "inst")
        monkeypatch.delenv(paths.DATA_DIR_ENV, raising=False)
        monkeypatch.setattr(ps, "_select_backend", lambda: sandbox_bwrap._Bubblewrap("/usr/bin/bwrap"))
        return top

    @staticmethod
    def _link(at: Path, to: Path) -> None:
        try:
            at.symlink_to(to, target_is_directory=True)
        except OSError:
            pytest.skip("this host may not create symlinks")

    @staticmethod
    def _sandbox(start: Path, **config) -> ProcessSandbox:
        return ProcessSandbox.from_config({"mode": "workspace-write", **config}, base=start)

    @staticmethod
    def _triples(argv):
        return [tuple(argv[i:i + 3]) for i in range(len(argv))]

    def test_writable_roots_are_bound_after_the_private_tmp(self, install):
        projects, alpha = install / "projects", install / "projects" / "alpha"
        argv = self._sandbox(alpha, writable_roots=[str(projects), str(install / "inst" / "src")]).confine(CMD).argv
        bound = [t[1] for t in self._triples(argv) if t[0] == "--bind"]
        assert sorted(bound) == sorted(map(str, (projects, alpha, install / "inst" / "src")))
        assert bound.index(str(projects)) < bound.index(str(alpha)), "the outer one over it would unpin it"
        assert argv.index(str(projects)) > argv.index("--tmpfs")

    def test_each_writable_root_gets_the_git_lock(self, install):
        projects = install / "projects"
        for name in ("alpha", "beta"):
            (projects / name / ".git").mkdir()
        triples = self._triples(
            self._sandbox(projects / "beta", writable_roots=[str(projects / "alpha")]).confine(CMD).argv)
        for name in ("alpha", "beta"):
            git = str(projects / name / ".git")
            assert triples.index(("--ro-bind", git, git)) > triples.index(("--bind",) + (str(projects / name),) * 2)

    def test_a_git_directory_opened_by_name_keeps_its_hooks_and_config(self, install):
        """``main/.git`` for a terminal in a linked worktree: commits work, what git runs stays."""
        git = install / "projects" / "alpha" / ".git"
        for folder in ("objects", "hooks"):
            (git / folder).mkdir(parents=True)
        (git / "HEAD").write_text("ref: refs/heads/main\n")
        (git / "config").write_text("")
        triples = self._triples(self._sandbox(install / "projects" / "beta", writable_roots=[str(git)]).confine(CMD).argv)
        opened = triples.index(("--bind", str(git), str(git)))
        for name in ("hooks", "config"):
            assert triples.index(("--ro-bind", str(git / name), str(git / name))) > opened
        (git / "commondir").write_text("../evil\n")
        with pytest.raises(SandboxUnavailable, match="commondir"):
            self._sandbox(install / "projects" / "beta", writable_roots=[str(git)]).confine(CMD)

    @pytest.mark.parametrize("git", ["gitfile", "none", "named"])
    def test_a_writable_root_in_another_cannot_be_moved_away(self, install, git):
        """Moved, a folder of the command's own took its place, with a repository of its own for the next git."""
        projects, work = install / "projects", install / "projects" / "group" / "work"
        work.mkdir(parents=True)
        roots = [str(projects)]
        if git == "gitfile":
            (work / ".git").write_text(f"gitdir: {install / 'elsewhere' / '.git'}\n")
        elif git == "named":
            (work / ".git" / "objects").mkdir(parents=True)
            (work / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
            roots.append(str(work / ".git"))
        start = projects / "alpha" if git == "named" else work
        bound = [t[1] for t in self._triples(self._sandbox(start, writable_roots=roots).confine(CMD).argv)
                 if t[0] == "--bind"]
        for folder in (work.parent, work, *([work / ".git"] if git == "named" else [])):
            assert str(folder) in bound, f"{folder} can be renamed"

    def test_on_macos_the_folders_between_two_roots_cannot_be_renamed(self, install, monkeypatch):
        monkeypatch.setattr(sandbox_seatbelt, "_kernel_path", lambda path: os.path.realpath(path))
        monkeypatch.setattr(sandbox_seatbelt, "_case_sensitive_ancestor", lambda path: None)
        projects, work = install / "projects", install / "projects" / "group" / "work"
        work.mkdir(parents=True)
        argv = sandbox_seatbelt._Seatbelt("/usr/bin/sandbox-exec", str(install / "t")).wrap(
            self._sandbox(work, writable_roots=[str(projects)]), CMD, None, {}).argv
        profile = argv[argv.index("-p") + 1]
        assert [a for a in argv if a.startswith("BETWEEN_")] == [f"BETWEEN_0={work.parent}", f"BETWEEN_1={work}"]
        for i in (0, 1):  # the last match wins: after the outer root's allow
            deny = f'(deny file-write-unlink (literal (param "BETWEEN_{i}")))'
            assert profile.index(deny) > profile.rindex("(allow file-write* (subpath (param \"WORKSPACE_ROOT")

    @pytest.mark.parametrize("name", [".git", "plain"])
    @pytest.mark.parametrize("gone", ["HEAD", "objects", "decoy"])
    def test_a_git_directory_a_command_took_apart_keeps_its_config(self, install, name, gone):
        git = install / "projects" / "alpha" / name
        (git / "objects").mkdir(parents=True)
        (git / "HEAD").write_text("ref: refs/heads/main\n")
        (git / "config").write_text("")
        sandbox = self._sandbox(install / "projects" / "beta", writable_roots=[str(git)])
        if gone == "decoy":
            (git / ".git").mkdir()
        else:
            (git / gone).rename(git / "away")
        locked = ("--ro-bind", str(git / "config"), str(git / "config"))
        assert locked in self._triples(sandbox.confine(CMD).argv)
        if name == ".git":  # its name tells it also after a restart
            again = self._sandbox(install / "projects" / "beta", writable_roots=[str(git)])
            assert locked in self._triples(again.confine(CMD).argv)
            assert sandbox_git._is_git_directory(git / "modules" / "sub"), "whatever lies in one, HEAD or not"

    def test_a_checkout_called_like_a_git_directory_is_none(self, install):
        (install / "projects" / "x.git" / ".git").mkdir(parents=True)
        (install / "projects" / "x.git" / "config").mkdir()
        config = str(install / "projects" / "x.git" / "config")
        assert config not in self._sandbox(install / "projects" / "x.git").confine(CMD).argv

    def test_a_root_that_holds_the_git_directory_of_another_does_not_cover_its_lock(self, install):
        """``gitdir: n/.bare`` with n a root too, and n made to look like a git directory."""
        work, inner = install / "projects" / "alpha", install / "projects" / "alpha" / "n"
        (inner / ".bare").mkdir(parents=True)
        (inner / "objects").mkdir()
        (inner / "HEAD").write_text("x")
        (work / ".git").write_text("gitdir: n/.bare\n")
        triples = self._triples(self._sandbox(work, writable_roots=[str(inner)]).confine(CMD).argv)
        lock = triples.index(("--ro-bind",) + (str(inner / ".bare"),) * 2)
        assert ("--bind", str(inner), str(inner)) not in triples[lock:]

    def test_on_macos_the_model_learns_that_a_named_git_directory_refuses(self, install, monkeypatch):
        monkeypatch.setattr(ps, "_host", lambda: "macos")
        git = install / "projects" / "alpha" / ".git"
        git.mkdir()
        assert "refused here" in self._sandbox(install, writable_roots=[str(git)]).describe_for_model()

    def test_a_git_directory_named_beside_its_folder_is_open(self, install, monkeypatch):
        """``[main, main/.git]``: the lock of main's .git, then the .git itself over it, then its config locked."""
        monkeypatch.setattr(ps, "_host", lambda: "linux")
        monkeypatch.setattr("agent_system.utils.sandbox_bwrap._is_out_of_the_question", lambda: False)
        main, work = install / "projects" / "alpha", install / "projects" / "beta"
        git = main / ".git"
        for folder in ("objects", "worktrees/w"):
            (git / folder).mkdir(parents=True)
        (git / "HEAD").write_text("ref: refs/heads/main\n")
        (git / "config").write_text("")
        (git / "worktrees" / "w" / "HEAD").write_text("ref: refs/heads/w\n")
        (git / "worktrees" / "w" / "commondir").write_text("../..\n")
        (work / ".git").write_text(f"gitdir: {git / 'worktrees' / 'w'}\n")

        sandbox = self._sandbox(work, writable_roots=[str(git), str(main)])
        triples = self._triples(sandbox.confine(CMD).argv)
        lock = triples.index(("--ro-bind", str(git), str(git)))
        opened = triples.index(("--bind", str(git), str(git)), lock)
        assert triples.index(("--ro-bind", str(git / "config"), str(git / "config"))) > opened
        assert "commit" not in sandbox.describe_for_model()

        assert "commit" in self._sandbox(work, writable_roots=[str(main)]).describe_for_model(), "main's .git is locked"
        assert "commit" not in self._sandbox(
            work, writable_roots=[str(main)], git_writable=True).describe_for_model()
        # The worktree's own directory is not enough, and its commondir would be a command's to turn.
        alone = self._sandbox(work, writable_roots=[str(git / "worktrees" / "w")])
        assert "commit" in alone.describe_for_model()
        with pytest.raises(SandboxUnavailable, match="commondir"):
            alone.confine(CMD)

    def test_the_model_learns_that_a_worktree_can_commit_with_its_git_directory_open(self, install, monkeypatch):
        monkeypatch.setattr(ps, "_host", lambda: "linux")
        monkeypatch.setattr("agent_system.utils.sandbox_bwrap._is_out_of_the_question", lambda: False)
        git = install / "projects" / "alpha" / ".git"
        (git / "worktrees" / "w").mkdir(parents=True)
        work = install / "projects" / "beta"
        (work / ".git").write_text(f"gitdir: {git / 'worktrees' / 'w'}\n")
        assert "commit" in self._sandbox(work, git_writable=True).describe_for_model()
        opened = self._sandbox(work, writable_roots=[str(git)]).describe_for_model()
        assert "commit" not in opened and str(git) in opened

    @pytest.mark.parametrize("entry", ["/", "/tmp", "/dev", "/dev/shm", "/proc/1"])
    def test_a_writable_root_the_sandbox_owns_does_not_load(self, install, entry):
        with pytest.raises(ValueError):
            self._sandbox(install / "projects", writable_roots=[entry])

    @pytest.mark.parametrize("key", ["writable_roots", "readable_roots"])
    def test_nor_does_a_link_to_one(self, install, monkeypatch, key):
        real, link = os.path.realpath, str(install / "projects" / "link")
        monkeypatch.setattr(os.path, "realpath", lambda p, **kw: "/proc/1" if str(p) == link else real(p, **kw))
        with pytest.raises(ValueError, match="mounts its own"):
            self._sandbox(install / "projects", **{key: [link]})

    def test_writable_roots_do_not_confine_by_themselves_and_need_a_mode_that_writes(self, install):
        alpha = str(install / "projects" / "alpha")
        assert not ProcessSandbox.from_config({"writable_roots": [alpha]}, base=install, default="off").confines
        with pytest.raises(ValueError, match="read-only"):
            self._sandbox(install, mode="read-only", writable_roots=[alpha])

    def test_a_private_place_in_a_writable_root_stays_hidden(self, install, monkeypatch):
        data = install / "disk" / "data"
        (data / "sessions").mkdir()
        (data / "users.db").write_text("")
        monkeypatch.setattr(sandbox_core, "_private_places", lambda: (
            install / "inst" / "config", (data / "users.db",), (data / "sessions",)))
        argv = self._sandbox(install / "projects", writable_roots=[str(install / "disk")]).confine(CMD).argv
        triples = self._triples(argv)
        opened = triples.index(("--bind", str(install / "disk"), str(install / "disk")))
        assert triples.index(("--bind", str(data), str(data))) > opened, "data/ could be renamed"
        assert triples.index(("--ro-bind", "/dev/null", str(data / "users.db"))) > opened
        assert argv.index(str(data / "sessions")) > opened
        with pytest.raises(SandboxUnavailable, match="lies inside"):
            self._sandbox(install / "projects", writable_roots=[str(data / "sessions")]).confine(CMD)

    def test_the_whole_file_system_is_no_workspace(self, install):
        with pytest.raises(SandboxUnavailable, match="whole file system"):
            self._sandbox(Path(install.anchor)).confine(CMD)

    @pytest.mark.parametrize("key", ["writable_roots", "readable_roots"])
    def test_a_folder_that_is_not_there_refuses_and_names_itself(self, install, key):
        with pytest.raises(SandboxUnavailable, match="gone.*does not exist"):
            self._sandbox(install / "projects", **{key: [str(install / "gone")]}).confine(CMD)

    def test_the_path_as_written_exists_in_the_sandbox(self, install):
        """The workspace over a link: under readable_roots neither the link nor its folder is there."""
        self._link(install / "inst" / "data", install / "disk" / "data")
        self._link(install / "disk" / "data" / "workspace" / "alpha", install / "projects" / "alpha")
        written = install / "inst" / "data" / "workspace" / "alpha"
        argv = self._sandbox(written, readable_roots=[]).confine(CMD).argv
        real = str(install / "projects" / "alpha")
        made = self._triples(argv).index(("--symlink", real, str(written)))
        assert argv.index("--remount-ro") > made > argv.index("--bind")
        assert ("--bind", real, real) in self._triples(argv)
        if Path("/tmp") not in install.parents:  # there the private /tmp hides it, see below
            assert str(written) not in self._sandbox(written).confine(CMD).argv, "the whole root shows the link itself"

    @pytest.mark.parametrize("config, made", [
        ({}, ["/tmp/a/w"]),
        ({"network_access": False}, ["/run/a/w", "/tmp/a/w"]),
        ({"readable_roots": (Path("/"),)}, ["/tmp/a/w"]),
    ], ids=["whole", "without_network", "root_readable"])
    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX paths")
    def test_a_written_path_in_a_folder_the_sandbox_empties_is_made_anew(self, config, made):
        sandbox = ProcessSandbox(mode="workspace-write", workspace_root=Path("/srv/w"), linked=tuple(
            (written, "/srv/w") for written in ("/tmp/a/w", "/run/a/w", "/home/a/w")), **config)
        args = sandbox_bwrap._Bubblewrap._as_written(sandbox)
        assert args == [arg for written in made for arg in ("--symlink", "/srv/w", written)]

    def test_of_two_written_paths_the_shorter_carries_the_longer(self, install):
        self._link(install / "inst" / "data", install / "disk" / "data")
        workspace = install / "inst" / "data" / "workspace"
        (install / "disk" / "data" / "workspace" / "alpha").mkdir()
        sandbox = self._sandbox(workspace / "alpha", writable_roots=[str(workspace)], readable_roots=[])
        argv = sandbox.confine(CMD).argv
        assert [argv[i + 2] for i, a in enumerate(argv) if a == "--symlink"
                and argv[i + 2].startswith(str(install))] == [str(workspace)]

    def test_a_folder_replaced_by_a_link_refuses_the_next_command(self, install):
        """bwrap binds a link's target: the neighbour's project became writable."""
        assets = install / "projects" / "alpha" / "assets"
        assets.mkdir()
        sandbox = self._sandbox(install / "projects" / "alpha", writable_roots=[str(assets)])
        sandbox.confine(CMD)
        assets.rmdir()
        self._link(assets, install / "projects" / "beta")
        with pytest.raises(SandboxUnavailable, match="now leads to .*beta"):
            sandbox.confine(CMD)

    @pytest.mark.parametrize("hop", [False, True], ids=["direct", "over_an_outer_link"])
    def test_a_link_its_commands_could_turn_grants_nothing(self, install, hop):
        alpha = install / "projects" / "alpha"
        self._link(alpha / "other", install / "projects" / "beta")
        named = alpha / "other"
        if hop:
            named = install / "outer"
            self._link(named, alpha / "other")
        for key in ("writable_roots", "readable_roots"):
            with pytest.raises(SandboxUnavailable, match="could turn it elsewhere.*beta"):
                self._sandbox(alpha, **{key: [str(named)]}).confine(CMD)
        self._sandbox(install / "inst", writable_roots=[str(named)]).confine(CMD)  # no command of this one gets there

    def test_a_link_on_the_way_in_an_emptied_folder_is_made_anew(self, install, monkeypatch):
        """``/x/hop -> /tmp/ln -> /real``: the path shows, the link in the middle does not."""
        from agent_system.utils import path_sandbox

        hop = Path("/tmp/l/ln")
        monkeypatch.setattr(path_sandbox, "links_on", lambda path: [Path("/x/hop"), hop])
        sandbox = ProcessSandbox(mode="workspace-write", workspace_root=Path("/real"), linked=(("/x/hop", "/real"),))
        assert sandbox_bwrap._Bubblewrap._as_written(sandbox) == ["--symlink", os.path.realpath(hop), str(hop)]
        # One made below that link already: it is a folder there, and bwrap fails on a link over it.
        both = ProcessSandbox(mode="workspace-write", workspace_root=Path("/real"), readable_roots=(),
                              linked=((str(hop / "w"), "/real"), (str(hop / "w" / "deep"), "/real/deep")))
        assert sandbox_bwrap._Bubblewrap._as_written(both) == ["--symlink", "/real", str(hop / "w")]

    def test_a_data_directory_that_is_only_readable_exempts_no_link(self, install):
        """The link turned to another folder of the data directory, the next start opened that for writing."""
        data = install / "inst" / "data"
        (data / "share").mkdir(parents=True)
        alpha = install / "projects" / "alpha"
        self._link(alpha / "share", data / "share")
        config = {"readable_roots": [str(install / "inst")], "writable_roots": [str(alpha / "share")]}
        with pytest.raises(SandboxUnavailable, match="could turn it elsewhere"):
            self._sandbox(alpha, **config).confine(CMD)

    @pytest.mark.parametrize("key", ["writable_roots", "readable_roots"])
    def test_a_loop_of_links_loads_and_refuses_each_command(self, install, key):
        loop = install / "projects" / "loop"
        self._link(loop, loop)
        sandbox = self._sandbox(install / "projects" / "alpha", **{key: [str(loop)]})
        with pytest.raises(SandboxUnavailable, match="loop"):
            sandbox.confine(CMD)

    def test_the_whole_installation_brings_its_data_directory(self, install):
        self._link(install / "inst" / "data", install / "disk" / "data")
        data = install / "disk" / "data"
        sandbox = self._sandbox(install / "inst")
        assert sandbox.writable == (install / "inst", data)
        sandbox.confine(CMD)
        # Named as well, over that same link: no refusal.
        assert self._sandbox(install / "inst", writable_roots=["data/workspace"]).confine(CMD)
        # A link in there to somewhere else is one a command could turn.
        self._link(data / "workspace" / "alpha", install / "projects" / "alpha")
        with pytest.raises(SandboxUnavailable, match="could turn it elsewhere"):
            self._sandbox(install / "inst", writable_roots=["data/workspace/alpha"]).confine(CMD)

    def test_part_of_the_installation_does_not(self, install):
        self._link(install / "inst" / "data", install / "disk" / "data")
        assert self._sandbox(install / "inst" / "src").writable == (install / "inst" / "src",)
        reading = self._sandbox(install / "projects", readable_roots=[str(install / "inst")])
        assert reading.writable == (install / "projects",)
        assert reading.readable_roots == (install / "inst", install / "disk" / "data")


class TestTheEnvironmentStaysInside:
    """What starts first is a program of the server's user, outside the sandbox: bwrap, the shell that opens its
    filter, sandbox-exec. A variable chosen for the command would steer it there (LD_PRELOAD, a shell's PS4)."""

    CHOSEN = {"LD_PRELOAD": "/ws/x.so", "SHELLOPTS": "xtrace", "PS4": "$(id >&2)", "EMPTY": ""}

    @pytest.fixture
    def own(self, monkeypatch):
        """What the server has itself; no other variable of this machine is asked for."""
        own = {"SCARAB_OWN": "same", "SCARAB_CHANGED": "server", "LD_LIBRARY_PATH": "/srv/lib"}
        for name, value in own.items():
            monkeypatch.setenv(name, value)
        return own

    def _given(self, own):
        return {**own, "SCARAB_CHANGED": "command", **self.CHOSEN}

    @pytest.mark.parametrize("network", [True, False])
    def test_bwrap_starts_without_it_and_sets_it_for_the_command(self, own, tmp_path, network):
        given = self._given(own)
        confined = sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="read-only", workspace_root=tmp_path, network_access=network), CMD, None, given)
        assert confined.env == {"SCARAB_OWN": "same"}
        options = confined.argv[:confined.argv.index("--")]
        inside = {options[i + 1]: options[i + 2] for i, a in enumerate(options) if a == "--setenv"}
        assert {**confined.env, **inside} == given

    def test_under_bwrap_the_servers_temp_folder_becomes_the_private_one(self, own, tmp_path, monkeypatch):
        """It is not there inside, or read-only: mktemp then fails."""
        (tmp_path / "tmp").mkdir()
        monkeypatch.setenv("TMPDIR", "/run/user-temp")
        monkeypatch.setenv("TMP", str(tmp_path / "tmp"))
        monkeypatch.delenv("TEMP", raising=False)
        sandbox = ProcessSandbox(mode="workspace-write", workspace_root=tmp_path)

        def given_to_the_command(env):
            confined = sandbox_bwrap._Bubblewrap("/usr/bin/bwrap").wrap(sandbox, CMD, None, env)
            options = confined.argv[:confined.argv.index("--")]
            return {**confined.env, **{options[i + 1]: options[i + 2] for i, a in enumerate(options) if a == "--setenv"}}

        server = {name: os.environ[name] for name in ("TMPDIR", "TMP")}
        assert given_to_the_command(server) == {"TMPDIR": "/tmp", "TMP": str(tmp_path / "tmp")}
        assert given_to_the_command({"TMPDIR": "/chosen"}) == {"TMPDIR": "/chosen"}

    def test_sandbox_exec_starts_without_it_and_env_sets_it_for_the_command(self, own, tmp_path, monkeypatch):
        monkeypatch.setattr(sandbox_seatbelt, "_kernel_path", lambda p: str(p))
        given = self._given(own)
        backend = sandbox_seatbelt._Seatbelt("/usr/bin/sandbox-exec", str(tmp_path / "t"))
        sandbox = ProcessSandbox(mode="read-only", workspace_root=tmp_path)
        confined = backend.wrap(sandbox, CMD, None, given)
        assert confined.env == {"SCARAB_OWN": "same"}
        ran = confined.argv[confined.argv.index("--") + 1:]
        assert ran[:2] == ("/usr/bin/env", "--") and ran[-len(CMD):] == CMD
        assert {**confined.env, **dict(pair.split("=", 1) for pair in ran[2:-len(CMD)])} == given
        plain = backend.wrap(sandbox, CMD, None, {"SCARAB_OWN": "same"}).argv
        assert plain[plain.index("--") + 1:] == CMD, "nothing to set: the command itself"

    def test_unconfined_the_command_gets_exactly_what_it_was_given(self, own):
        assert ProcessSandbox().confine(CMD, env=self._given(own)).env == self._given(own)
        assert ProcessSandbox().confine(CMD).env == dict(os.environ)


def test_tmpdir_below_dev_detection_and_warning(monkeypatch, caplog):
    """TMPDIR under /dev (such as /dev/shm) is detected and logged clearly once at startup."""
    monkeypatch.setattr(sandbox_core, "_tmpdir_warned", set())
    monkeypatch.setenv("TMPDIR", "/dev/shm")
    assert sandbox_core.tmpdir_below_dev() == "/dev/shm"

    with caplog.at_level("WARNING", logger=sandbox_core.logger.name):
        msg = sandbox_core.warn_tmpdir_if_below_dev()
        assert msg is not None and "below /dev" in msg and "sandbox cannot work there" in msg
        assert sandbox_core.warn_tmpdir_if_below_dev() is not None  # returns message, logs once

    assert caplog.text.count("below /dev") == 1

    monkeypatch.setenv("TMPDIR", "/dev")
    assert sandbox_core.tmpdir_below_dev() == "/dev"

    monkeypatch.setenv("TMPDIR", "/tmp/safe-tmp")
    assert sandbox_core.tmpdir_below_dev() is None
    monkeypatch.setattr(sandbox_core, "_tmpdir_warned", set())
    assert sandbox_core.warn_tmpdir_if_below_dev() is None
