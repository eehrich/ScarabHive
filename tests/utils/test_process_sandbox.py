"""Confinement for spawned processes.

``PathSandbox`` guards paths we resolve ourselves. This guards what a process
we spawn can reach — a different problem, because once ``bash -c`` runs no
argument check binds it.

Most of this is deterministic argv construction, which is exactly what can be
tested on a host without a backend. The one thing these tests cannot show is
that the kernel honours the argv; that was verified live against bubblewrap
0.9.0 (writes outside the workspace refused through ``sh -c``, ``python3 -c``,
``$HOME`` and a bind-mounted drive; reads still allowed; read-only refusing
writes inside the workspace). ``--new-session``, ``--die-with-parent``,
``--unshare-pid`` and the read-only binds over git metadata came later
(2026-09-28) and are pinned here as argv only: no Linux host was at hand to
run them live.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from agent_system.utils import process_sandbox as ps
from agent_system.utils.process_sandbox import (
    ProcessSandbox,
    SandboxUnavailable,
)

CMD = ("/bin/bash", "-c", "echo hi")


@pytest.fixture(autouse=True)
def no_private_places(tmp_path, monkeypatch):
    """Private places that do not exist: the argv of a test stays its own, not this installation's."""
    gone = tmp_path / "no-installation"
    monkeypatch.setattr(ps, "_private_places", lambda: (gone / "config", (gone / "users.db",), (gone / "sessions",)))


@pytest.fixture
def no_backend(monkeypatch):
    """A host where nothing can confine — Windows today."""
    monkeypatch.setattr(ps, "_select_backend", lambda: None)


@pytest.fixture
def bubblewrap(monkeypatch):
    """A host with a working bwrap, without needing one installed."""
    monkeypatch.setattr(ps, "_select_backend", lambda: ps._Bubblewrap("/usr/bin/bwrap"))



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

    def test_with_a_backend_the_same_call_succeeds(self, bubblewrap):
        """Counter-check: the tests above must fail for lack of a backend, not
        because confine() refuses everything."""
        assert ProcessSandbox(mode="workspace-write",
                              workspace_root=Path("/ws")).confine(CMD).argv != CMD


class TestBubblewrapArgv:
    @staticmethod
    def _wrap(mode, root="/ws", cwd=None):
        return ps._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode=mode, workspace_root=Path(root)), CMD, cwd)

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

    def test_the_sandboxed_command_ends_with_bwrap(self):
        """Out of the caller's session, a Ctrl+C no longer reaches the command
        itself; it has to die with the bwrap the caller can signal."""
        argv = self._wrap("read-only").argv
        assert "--die-with-parent" in argv[:argv.index("--")]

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
    """Hooks and config run code for the next unconfined git. Argv only: the
    kernel side was not run -- no Linux host (2026-09-28)."""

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
        (git / "worktrees" / "wt").mkdir(parents=True)
        (git / "worktrees" / "wt" / "config.worktree").write_text("[core]\n")
        return git

    @staticmethod
    def _pairs(argv, flag):
        return {argv[i + 1] for i, a in enumerate(argv[:argv.index("--")])
                if a == flag and argv[i + 1] == argv[i + 2]}

    def test_hooks_and_configs_are_bound_read_only_after_the_workspace(self, tmp_path):
        git = self._repo(tmp_path)
        argv = ps._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=tmp_path), CMD, None).argv
        expected = {str(p) for p in (git / "hooks", git / "config",
                                     git / "modules/libs/sub/hooks", git / "modules/libs/sub/config",
                                     git / "worktrees/wt/config.worktree")}
        assert self._pairs(argv, "--ro-bind") >= expected
        workspace_bind = argv.index("--bind")
        for path in expected:
            assert argv.index(path) > workspace_bind, f"{path} bound before the workspace"

    def test_the_git_directory_becomes_a_mount_point(self, tmp_path):
        """A mount point cannot be renamed or removed: no prepared directory
        can take the place of .git."""
        git = self._repo(tmp_path)
        argv = ps._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=tmp_path), CMD, None).argv
        assert str(git) in self._pairs(argv, "--bind")

    def test_objects_and_refs_stay_writable(self, tmp_path):
        """The walk stops at each git directory: a branch named config is a
        ref, and commits must go on."""
        git = self._repo(tmp_path)
        argv = ps._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=tmp_path), CMD, None).argv
        bound = self._pairs(argv, "--ro-bind")
        assert str(git / "refs/heads/config") not in bound
        assert str(git / "modules/libs/sub/refs/heads/config") not in bound

    def test_a_gitfile_is_bound_read_only(self, tmp_path):
        (tmp_path / ".git").write_text("gitdir: /elsewhere/.git/worktrees/x\n")
        argv = ps._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=tmp_path), CMD, None).argv
        assert str(tmp_path / ".git") in self._pairs(argv, "--ro-bind")

    def test_no_repository_no_extra_binds(self, tmp_path):
        argv = ps._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=tmp_path), CMD, None).argv
        assert argv.count("--bind") == 1

    def test_read_only_mode_needs_none(self, tmp_path):
        self._repo(tmp_path)
        argv = ps._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode="read-only", workspace_root=tmp_path), CMD, None).argv
        assert "--bind" not in argv
        assert argv.count("--ro-bind") == 2


class TestConfigIsValidatedAtLoad:
    """A typo in the mode must not become 'no confinement'."""

    def test_unknown_mode_raises(self, tmp_path):
        with pytest.raises(ValueError, match="unknown sandbox mode"):
            ProcessSandbox.from_config({"mode": "workspace_write"}, base=tmp_path)

    def test_absent_config_is_full_access(self, tmp_path):
        assert ProcessSandbox.from_config(None, base=tmp_path).mode == \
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
    """The wiring, not the mechanism: all three spawn sites must ask."""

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
        monkeypatch.setattr(ps, "_BWRAP_PLACES", (sys.executable,))
        monkeypatch.setattr(ps, "_not_ours_to_trust", lambda executable: "")
        script = ("import pathlib, sys; pathlib.Path(sys.argv[1]).touch()"
                  + ("; pathlib.Path(sys.argv[2]).touch()" if escapes else ""))

        def wrap(self, sandbox, argv, cwd):
            # argv is ("/bin/sh", "-c", <script>, inside, outside): the probe's own command
            return ps.ConfinedCommand(argv=(sys.executable, "-c", script, *argv[3:]),
                                      enforcement="full", backend="bubblewrap")
        monkeypatch.setattr(ps._Bubblewrap, "wrap", wrap)

    def test_bwrap_is_never_looked_up_on_path(self, monkeypatch):
        monkeypatch.setattr(ps, "_BWRAP_PLACES", ())
        monkeypatch.setattr(ps.shutil, "which", lambda name, *a, **k: sys.executable)
        assert ps._probe_bubblewrap() is None
        assert "not installed" in ps._backend_problem

    def test_a_bwrap_that_does_not_confine_fails_the_bait(self, monkeypatch):
        self.stand_in(monkeypatch, escapes=True)
        assert ps._probe_bubblewrap() is None
        assert "does not enforce" in ps._backend_problem

    def test_a_bwrap_that_confines_is_taken(self, monkeypatch):
        self.stand_in(monkeypatch, escapes=False)
        backend = ps._probe_bubblewrap()
        assert backend is not None and backend.executable == sys.executable, ps._backend_problem

    def test_a_bwrap_others_could_have_planted_is_refused(self, monkeypatch):
        self.stand_in(monkeypatch, escapes=False)
        monkeypatch.setattr(ps, "_not_ours_to_trust", lambda executable: "/x is writable by others than root")
        assert ps._probe_bubblewrap() is None
        assert "not trusted" in ps._backend_problem

    @pytest.mark.skipif(os.name == "nt", reason="Windows reports every file as root's (st_uid 0)")
    def test_a_file_of_an_ordinary_user_is_not_trusted(self, tmp_path):
        if os.geteuid() == 0:
            pytest.skip("as root the file belongs to root")
        planted = tmp_path / "bwrap"
        planted.write_text("#!/bin/sh\n")
        assert "does not belong to root" in ps._not_ours_to_trust(str(planted))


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
        for name in ("UPPER.ENV", ".local.env.0123abcd.tmp", ".config.yaml.89abcdef.tmp"):
            (secrets / name).write_text("x\n")  # by case, a credential on its way in, any write in progress
        data = install / "data"
        (data / "sessions").mkdir(parents=True)
        (data / "users.db").write_text("")
        (data / "users.db-wal").write_text("")
        stores = tuple(data / f"users.db{suffix}" for suffix in ("", "-wal", "-shm", "-journal"))
        monkeypatch.setattr(ps, "_private_places", lambda: (secrets, stores, (data / "sessions",)))
        real = lambda p: os.path.realpath(p)  # noqa: E731
        return {"install": install, "secrets": real(secrets), "data": data, "real": real,
                "sessions": real(data / "sessions")}

    @staticmethod
    def _bwrap(mode, root):
        return list(ps._Bubblewrap("/usr/bin/bwrap").wrap(
            ProcessSandbox(mode=mode, workspace_root=Path(root)), CMD, None).argv)

    def test_the_env_files_are_hidden_and_the_rest_bound_back(self, places, tmp_path):
        argv = self._bwrap("read-only", tmp_path / "ws")
        secrets, real = places["secrets"], places["real"]
        tmpfs = argv.index(secrets) - 1
        assert argv[tmpfs] == "--tmpfs"
        for name in ("agents", "config.yaml"):
            entry = os.path.join(secrets, name)
            at = argv.index(entry)
            assert argv[at - 1:at + 2] == ["--ro-bind", entry, entry] and at > tmpfs
        assert not any(a.endswith(("local.env", "UPPER.ENV", ".tmp")) for a in argv), \
            "a credential file or a write in progress was bound back"
        assert argv[argv.index("--remount-ro"):argv.index("--remount-ro") + 2] == ["--remount-ro", secrets]
        assert real(places["data"] / "users.db") in argv

    def test_the_masks_come_after_a_workspace_that_holds_them(self, places):
        root = places["real"](places["install"])
        argv = self._bwrap("workspace-write", root)
        assert argv.index(places["secrets"]) > argv.index(root), "the workspace bind would expose them again"
        entry = os.path.join(places["secrets"], "config.yaml")
        assert argv[argv.index(entry) - 1] == "--bind", "an entry of the workspace stays writable"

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
        sandbox = ProcessSandbox(mode="workspace-write", workspace_root=Path(places[inside]) / "sub")
        with pytest.raises(SandboxUnavailable, match="lies inside"):
            sandbox.confine(CMD)

    def test_seatbelt_denies_them_by_path_after_the_workspace(self, places, tmp_path, monkeypatch):
        monkeypatch.setattr(ps, "_kernel_path", lambda p: str(p))
        monkeypatch.setattr(ps, "_case_sensitive_ancestor", lambda p: None)
        argv = list(ps._Seatbelt("/usr/bin/sandbox-exec", str(tmp_path / "t")).wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=tmp_path / "ws"), CMD, None).argv)
        profile = argv[argv.index("-p") + 1]
        deny = profile.index("(deny file-read* file-write*")
        assert deny > profile.index('(allow file-write* (subpath (param "WORKSPACE_ROOT")))')
        params = {argv[i + 1].split("=", 1)[0]: argv[i + 1].split("=", 1)[1]
                  for i, a in enumerate(argv) if a == "-D"}
        named = {params[name] for name in params if name in profile[deny:]}
        data = places["data"]
        assert {str(data / "users.db"), str(data / "users.db-journal"), str(data / "sessions")} <= named
        assert '(require-all (subpath (param "SECRETS_DIR")) (regex #"\\.env$"))' in profile[deny:]
        # The directories holding them, and every one above, may not be renamed: a rule by path would
        # no longer match their files.
        fixed = profile.index("(deny file-write*\n", deny)
        kept = {params[name] for name in params if name.startswith("PRIVATE_ANCESTOR_") and name in profile[fixed:]}
        assert {str(places["install"] / "config"), str(data), str(places["install"])} <= kept


class TestTheProbeAsksTheRightQuestions:
    @pytest.fixture(autouse=True)
    def fresh(self):
        ps.reset_backend_cache()
        yield
        ps.reset_backend_cache()

    def test_its_scratch_lies_outside_tmp(self, monkeypatch):
        """Under /tmp the sandbox's private tmpfs takes the write outside, and the bait proves nothing."""
        monkeypatch.setattr(ps, "_BWRAP_PLACES", (sys.executable,))
        monkeypatch.setattr(ps, "_not_ours_to_trust", lambda executable: "")
        real_isdir = os.path.isdir
        monkeypatch.setattr(ps.os.path, "isdir", lambda p: p == "/var/tmp" or real_isdir(p))
        asked = {}

        def mkdtemp(**kwargs):
            asked.update(kwargs)
            raise OSError("stop here")
        monkeypatch.setattr(ps.tempfile, "mkdtemp", mkdtemp)
        assert ps._probe_bubblewrap() is None
        assert asked["dir"] == "/var/tmp"

    def test_the_file_checked_is_the_file_run(self, monkeypatch, tmp_path):
        link = tmp_path / "bwrap"
        try:
            os.symlink(sys.executable, link)
        except OSError:
            pytest.skip("this host may not create symlinks")
        checked = []
        monkeypatch.setattr(ps, "_BWRAP_PLACES", (str(link),))
        monkeypatch.setattr(ps, "_not_ours_to_trust", lambda executable: checked.append(executable) or "")
        script = "import pathlib, sys; pathlib.Path(sys.argv[1]).touch()"
        monkeypatch.setattr(ps._Bubblewrap, "wrap", lambda self, sandbox, argv, cwd: ps.ConfinedCommand(
            argv=(sys.executable, "-c", script, *argv[3:]), enforcement="full", backend="bubblewrap"))
        backend = ps._probe_bubblewrap()
        assert backend is not None, ps._backend_problem
        assert backend.executable == checked[0] == os.path.realpath(sys.executable)
