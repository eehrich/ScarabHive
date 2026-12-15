"""Confinement for child processes — one vocabulary, swappable backends.

``PathSandbox`` governs paths WE resolve. This governs what a process we spawn
can reach, which is a different problem: once ``bash -c`` runs, no argument
check can bind it. ``terminal/security.py`` says so about itself — a pattern
list "can never contain what an agent is able to do: everything below is
reachable through ``sh -c``, a pipe, ``xargs`` or ``python -c``". That is
correct, and it leaves only two settings: the tool is granted or it is not.

This adds the third: granted AND confined. Not by inspecting the command —
by handing the kernel a process that cannot reach outside its workspace.

The contract, one line: ``confine(argv)`` returns the argv to spawn INSTEAD of
yours, wrapped so the process and everything it spawns runs confined. When no
backend can enforce the requested mode it RAISES. It never returns the argv
unconfined — a sandbox that silently degrades is worse than none, because the
caller stops checking.

Modes describe file effects only. No network, syscall or device restrictions
are expressed here; claiming them would be a lie the vocabulary cannot keep.
Reads stay allowed everywhere unless ``readable_roots`` lists where -- except
the installation's private places (``path_sandbox.private_places``: the
credential files, the user store, the sessions and the message debugger's
store), which both confining modes hide, for reading and for writing; the
same places file_ops and the coding CLI refuse. A workspace inside one of
them is refused, not confined loosely.

    read-only            the process may not modify files
    workspace-write      it may modify files under the workspace root
    danger-full-access   no restriction (what the plugin did before)

``readable_roots`` narrows reads in both confining modes, as Codex does: the
process then reads the system's own directories (``_PLATFORM_READ_ROOTS``,
what a shell and its tools need to start), the workspace, and these roots --
nothing else. Not set, it reads everywhere as before. Linux only so far; on
macOS it is refused (see ``_Seatbelt.wrap``).

Both confining modes leave the process what it needs to run at all: the
harmless devices (``/dev/null`` and friends, its terminal, pseudo-terminals it
opens itself) and a temp directory. Which temp directory differs per backend,
see below.

Backends, chosen by platform — never by configuration, so a config cannot ask
for a weaker one:

    Linux    bubblewrap (``bwrap``), enforcement "full"
    macOS    Seatbelt (``/usr/bin/sandbox-exec``), enforcement "partial"
    Windows  none — a confining mode raises

What neither backend binds in general: a confined process may still ASK an
unconfined one to act for it — a tmux server, an ssh agent, an editor over its
socket (measured under Seatbelt: a unix socket outside the workspace
connects), systemd over D-Bus. That is IPC, and the vocabulary does not claim
it; the Seatbelt profile closes the macOS channels it can name (see there).
Nor does it bind an unconfined tool that writes into the workspace and
follows a symlink a confined process left there. One deferred channel both
backends do close: the git hooks and config of the workspace's repository,
which the next unconfined ``git`` would run. What the modes hold is the
process and everything it spawns.

**The default is ``danger-full-access``.** Not because it is right, but
because every existing deployment runs that way today and a stricter default
would fail closed on the spot — on Windows always, since no backend exists
there. Confinement is opt-in until a backend covers every platform we run on.
That is a deliberate step, not the destination: with Linux and macOS covered,
the default change waits on a Windows backend alone.

Policy travels with the call, not with the backend: two callers may confine
under different modes at the same instant, and an approved escalation is just
another call with a wider mode.
"""
from __future__ import annotations

import logging
import os
import posixpath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

logger = logging.getLogger(__name__)

SandboxMode = Literal["read-only", "workspace-write", "danger-full-access"]

SANDBOX_MODES: tuple[SandboxMode, ...] = (
    "read-only", "workspace-write", "danger-full-access")

#: The keys a ``sandbox:`` block may hold; any other is a typo (``from_config``).
_CONFIG_KEYS = frozenset({"mode", "workspace_root", "readable_roots"})

#: What a process reads under ``readable_roots`` besides them: the system's own
#: directories -- Codex's list (``LINUX_PLATFORM_DEFAULT_READ_ROOTS``), system
#: paths only, so that it opens no user data. Those that exist.
_PLATFORM_READ_ROOTS = ("/bin", "/sbin", "/usr", "/etc", "/lib", "/lib64", "/nix/store",
                        "/run/current-system/sw")

#: Enforcement completeness a backend claims. "none" is only ever reported for
#: danger-full-access, so a caller can tell "not confined" from "confined by a
#: mechanism that covers part of the surface".
Enforcement = Literal["full", "partial", "none"]


class SandboxUnavailable(Exception):
    """No backend can enforce the requested mode on this host.

    Deliberately an exception rather than a falsy return: the one failure mode
    that must never be quietly ignored is running unconfined while believing
    otherwise.
    """


@dataclass(frozen=True)
class ConfinedCommand:
    """What to spawn, and how well it is actually held."""

    argv: tuple[str, ...]
    enforcement: Enforcement
    backend: str


@dataclass(frozen=True)
class ProcessSandbox:
    """A mode plus the workspace it applies to."""

    mode: SandboxMode = "danger-full-access"
    workspace_root: Path = Path(".")
    #: Where a confined process may read besides the system and the workspace; None: everywhere.
    readable_roots: tuple[Path, ...] | None = None

    @classmethod
    def from_config(cls, config: object, *, base: Path | str) -> "ProcessSandbox":
        """Build from a plugin's ``sandbox:`` block.

        Anything that is not exactly a known setting is refused at load rather
        than silently downgraded -- a typo must not become "no confinement".
        That covers an unknown mode, a misspelled key (``mod:``) and a bare
        value (``sandbox: workspace-write``), which once read as an empty block
        and so as danger-full-access. The refusal costs this server alone: a
        server that fails to build is logged and skipped (``runtime.py``).
        """
        if config is None:
            config = {}
        if not isinstance(config, Mapping):
            raise ValueError(
                f"the sandbox setting must be a block such as "
                f"{{mode: workspace-write}}, not {config!r}")
        unknown = sorted(str(key) for key in config if key not in _CONFIG_KEYS)
        if unknown:
            raise ValueError(
                f"unknown sandbox setting(s) {', '.join(unknown)}; expected "
                f"{', '.join(sorted(_CONFIG_KEYS))}")
        cfg = config
        mode = cfg.get("mode", "danger-full-access")
        if mode not in SANDBOX_MODES:
            raise ValueError(
                f"unknown sandbox mode {mode!r}; expected one of "
                f"{', '.join(SANDBOX_MODES)}")
        def resolved(path: object) -> Path:
            absolute = Path(str(path))
            return (absolute if absolute.is_absolute() else Path(base) / absolute).resolve()

        readable = cfg.get("readable_roots")
        if readable is not None:
            if not isinstance(readable, (list, tuple)) or not all(
                    isinstance(entry, str) and entry.strip() for entry in readable):
                raise ValueError(
                    f"readable_roots must be a list of folders, not {readable!r}")
            if mode == "danger-full-access":
                raise ValueError(
                    "readable_roots needs a confining mode (read-only or "
                    "workspace-write); under danger-full-access it would hold nothing")
            for entry in readable:  # as written, and as resolved (a link to /proc)
                _refuse_sandbox_owned(entry, ValueError)
                _refuse_sandbox_owned(resolved(entry), ValueError)
            readable = tuple(resolved(entry) for entry in readable)
        return cls(mode=mode, workspace_root=resolved(cfg.get("workspace_root") or base),
                   readable_roots=readable)

    @property
    def confines(self) -> bool:
        """Whether this sandbox restricts anything at all."""
        return self.mode != "danger-full-access"

    def confine(self, argv: Sequence[str], *, cwd: Path | str | None = None) -> ConfinedCommand:
        """Return the argv to spawn instead of ``argv``.

        Raises:
            SandboxUnavailable: the mode requires enforcement and no backend
                on this host can provide it.
        """
        argv = tuple(argv)
        if not self.confines:
            return ConfinedCommand(argv=argv, enforcement="none", backend="none")

        backend = _select_backend()
        if backend is None:
            why = f" ({_backend_problem})" if _backend_problem else ""
            raise SandboxUnavailable(
                f'sandbox mode "{self.mode}" is requested but no sandbox backend '
                f"is usable on this host{why}; refusing to run the command "
                f"unconfined. Linux needs bubblewrap, macOS a working "
                f"/usr/bin/sandbox-exec, Windows has none — otherwise switch the "
                f"consumer to danger-full-access.")
        confined = backend.wrap(self, argv, cwd)
        _announce(confined, self.mode)
        return confined

    def describe_for_model(self) -> str:
        """One sentence for a tool description: what the sandbox does to commands.

        Empty for danger-full-access, so an unconfined deployment's tool text
        stays exactly as it was. Decided without probing (see
        ``expected_enforcement``), and the same for every call -- it belongs in
        a description that is rendered once, not in results.
        """
        if not self.confines:
            return ""
        enforcement = expected_enforcement()
        if enforcement is None:
            return (f"Commands are refused here: sandbox mode {self.mode} is set, and "
                    f"this host has no sandbox backend.")
        temp = ("$TMPDIR, which is shared with the user's other programs (partial "
                "confinement)" if enforcement == "partial" else "a private /tmp")
        hidden = (" This installation's credential files, user store and session "
                  "stores are hidden from them.")
        if self.readable_roots is not None and _host() == "macos":
            return ("Commands are refused here: readable_roots is set, and this host's "
                    "sandbox backend (macOS) does not support it yet.")
        if self.readable_roots is not None:
            hidden += (" They can read only the system's directories, the workspace"
                       + "".join(f", {root}" for root in self.readable_roots)
                       + "; other paths do not exist for them.")
        if self.mode == "read-only":
            return (f"Commands run sandboxed (read-only): they cannot modify files "
                    f"except in {temp}; writes fail with a permission error.{hidden}")
        return (f"Commands run sandboxed (workspace-write): they can modify files "
                f"only under {self.workspace_root} and in {temp}; other writes fail "
                f"with a permission error, and so do writes to the git hooks and "
                f"config of the workspace's repository.{hidden}")


def _posix(root: object) -> str:
    """*root* as the kernel walks it: ``..`` and doubled slashes gone (a root built without from_config is not
    resolved), so ``/tmp/../proc`` and ``//proc`` are judged as /proc."""
    posix = posixpath.normpath(Path(str(root)).as_posix())
    return "/" + posix.lstrip("/") if posix.startswith("/") else posix


def _refuse_sandbox_owned(root: object, error: type[Exception] = SandboxUnavailable) -> None:
    """A readable root the sandbox mounts its own over (/dev, /proc, the private /tmp) is refused: bound before
    those mounts it is covered, after them it replaces them -- a root of /proc showed the host's processes."""
    posix = _posix(root)
    if posix in ("/tmp", "/dev", "/proc") or posix.startswith(("/dev/", "/proc/")):
        raise error(
            f"the readable root {root} lies where the sandbox mounts its own /dev, /proc "
            f"or private /tmp; list the folders inside it instead (a folder below /tmp is fine).")


def expected_enforcement() -> "Enforcement | None":
    """The enforcement a confining mode gets on this host, without probing.

    By platform, like the backend choice itself. A backend that then fails
    its probe refuses every command -- it never runs one less confined than
    this says.
    """
    return {"macos": _Seatbelt.enforcement,
            "linux": _Bubblewrap.enforcement}.get(_host())


#: (backend, mode) pairs already logged: once per process is information,
#: once per command is noise.
_announced: set[tuple[str, str]] = set()


def _announce(confined: ConfinedCommand, mode: str) -> None:
    key = (confined.backend, mode)
    if key in _announced:
        return
    _announced.add(key)
    if confined.enforcement == "partial":
        logger.warning(
            "process sandbox: %s confines %s with PARTIAL enforcement -- see the "
            "backend's differences in agent_system/utils/process_sandbox.py",
            confined.backend, mode)
    else:
        logger.info("process sandbox: %s confines %s, enforcement %s",
                    confined.backend, mode, confined.enforcement)


# ── private places ─

def _private_places() -> tuple[Path, tuple[Path, ...], tuple[Path, ...]]:
    """The installation's private places (``path_sandbox.private_places``), read at each wrap -- they are
    configurable: the secrets directory (its ``*.env`` files are the private ones), the private files -- the user
    store with its companion files, and ``paths.secrets_file`` (path_sandbox.private_files) -- and the private
    directories."""
    from agent_system.utils import path_sandbox  # lazily: it reads the configuration

    secrets, users_db, folders = path_sandbox.private_places()
    stores = (*(Path(f"{users_db}{suffix}") for suffix in path_sandbox._DB_COMPANIONS), *path_sandbox.private_files())
    return secrets, stores, folders


def _within(path: Path, place: Path) -> bool:
    return path == place or place in path.parents


def _refuse_a_private_workspace(root: Path, secrets: Path, folders: Sequence[Path]) -> None:
    """A workspace inside a private place would be hidden by its mask, or would expose it: neither is
    confinement."""
    for place in (secrets, *folders):
        if _within(root, place):
            raise SandboxUnavailable(
                f"the workspace {root} lies inside {place}, which the sandbox hides or "
                f"rebuilds to keep this installation's private files from a confined "
                f"process; choose a workspace outside it.")


# ── git metadata ────────────────────────────────────────────────────────

#: What in a repository's git directory runs code or decides what runs: hooks,
#: and the config files (core.hooksPath, core.fsmonitor, core.pager, aliases,
#: filter drivers). A confined process that may write these gets the NEXT
#: unconfined git to execute its code -- a sandbox escape with a delay.
_GIT_EXECUTABLE_METADATA = ("hooks", "config", "config.worktree")


def _git_protected(root: Path) -> list[Path]:
    """The existing paths below ``root/.git`` that must stay read-only.

    The repository's own hooks and config, those of every submodule git
    directory under ``.git/modules`` (nested submodules included), and the
    per-worktree ``config.worktree`` files. The walk under ``modules`` stops
    at each git directory, so it does not wander through objects.
    """
    git = root / ".git"
    if not git.is_dir() or git.is_symlink():
        return []
    found = [git / name for name in _GIT_EXECUTABLE_METADATA
             if (git / name).exists() or (git / name).is_symlink()]
    worktrees = git / "worktrees"
    if worktrees.is_dir():
        found += [w / "config.worktree" for w in sorted(worktrees.iterdir())
                  if (w / "config.worktree").exists()]
    pending = [git / "modules"]
    while pending:
        current = pending.pop()
        if not current.is_dir() or current.is_symlink():
            continue
        for child in sorted(current.iterdir()):
            if not child.is_dir() or child.is_symlink():
                continue
            if (child / "HEAD").exists():  # a submodule's git directory
                found += [child / name for name in _GIT_EXECUTABLE_METADATA
                          if (child / name).exists()]
                pending.append(child / "modules")
            else:  # part of a submodule name with a slash
                pending.append(child)
    return found


class _Bubblewrap:
    """Linux confinement via ``bwrap``.

    Chosen because it needs no native code of ours: the whole mechanism is the
    argv we prepend. Everything is mounted read-only, then the workspace is
    re-bound writable on top — bwrap applies binds in order, so the later
    writable bind wins over the earlier read-only one.

    ``--new-session`` takes the sandbox off the caller's terminal. Without it
    a confined process can push keystrokes into that terminal (the TIOCSTI
    ioctl, CVE-2017-5226), and whatever reads the terminal next -- the CLI's
    prompt, the user's shell -- runs them unconfined. Measured under Seatbelt,
    where the profile now forbids that ioctl; bwrap(1) names this flag as the
    fix. The price: the command no longer shares the caller's process group,
    so a Ctrl+C at the terminal reaches bwrap alone. ``--die-with-parent``
    passes that on to the command itself (bash), not to what bash started --
    those outlive it as orphans, still confined, as they outlive a timeout's
    kill of bash in every mode. ``--unshare-pid`` closes that too: the
    command then runs below a pid 1 of bwrap's own that dies with bwrap, and
    when a pid namespace loses its pid 1 the kernel ends everything in it --
    a Ctrl+C or a timeout's kill takes the whole tree along. The command sees
    its own processes only (``--proc`` mounts the namespace's /proc), so
    ``ps`` or ``kill`` inside cannot reach the user's other processes; the
    terminal needs nothing from there, it signals the bwrap pid it spawned.
    None of the three flags has run live -- no Linux host was at hand when
    they were added (2026-09-28); they come from bwrap(1) and its source.

    In workspace-write the workspace's git metadata that runs code is bound
    read-only again on top (see ``_git_protected``), and ``.git`` itself is
    bound onto itself, which makes it a mount point: it cannot be renamed or
    removed, so no prepared directory can take its place. Only what exists at
    spawn time is covered: a ``.git`` created later (``git init`` at the root)
    is not -- Seatbelt refuses that one by path.
    """

    name = "bubblewrap"
    enforcement: Enforcement = "full"

    def __init__(self, executable: str) -> None:
        self.executable = executable

    def wrap(self, sandbox: "ProcessSandbox", argv: tuple[str, ...],
             cwd: Path | str | None) -> ConfinedCommand:
        wrapped: list[str] = [
            self.executable,
            "--new-session", "--die-with-parent", "--unshare-pid",
            *self._root(sandbox),
            # Before the sandbox's own /dev, /proc and /tmp: a root of / lies under them, not over them
            # (measured: over them, the host's /proc showed other processes' environment).
            *self._readable(sandbox, under_tmp=False),
            "--dev", "/dev",
            "--proc", "/proc",
            # A private /tmp: mkstemp-family tools keep working and their
            # leftovers cannot reach the host.
            "--tmpfs", "/tmp",
            # A root below /tmp after the tmpfs, as the workspace below: before it, it was covered (measured).
            *self._readable(sandbox, under_tmp=True),
        ]
        # The workspace is bound in BOTH modes, always after the tmpfs. Live
        # test caught this: a workspace under /tmp is shadowed by the private
        # tmpfs, so read-only mode lost sight of the very directory it was
        # meant to expose — `cat` inside the workspace failed. Binding it back
        # (read-only or writable, per mode) restores it in either case.
        root = str(sandbox.workspace_root)
        if sandbox.mode == "workspace-write":
            wrapped += ["--bind", root, root]
            git = sandbox.workspace_root / ".git"
            if git.is_dir() and not git.is_symlink():
                wrapped += ["--bind", str(git), str(git)]
            elif git.exists() or git.is_symlink():
                # A gitfile (worktree, submodule) names the git directory;
                # re-pointing it is the same escape as rewriting a config.
                wrapped += ["--ro-bind", str(git), str(git)]
            for path in _git_protected(sandbox.workspace_root):
                wrapped += ["--ro-bind", str(path), str(path)]
        else:
            wrapped += ["--ro-bind", root, root]
        wrapped += self._masks(sandbox)
        if sandbox.readable_roots is not None:
            # Last: the empty root holds the mount points made above; read-only after them. Not recursive, so the
            # binds keep their own mode.
            wrapped += ["--remount-ro", "/"]
        if cwd is not None:
            wrapped += ["--chdir", str(cwd)]
        wrapped += ["--"]
        wrapped += list(argv)
        return ConfinedCommand(argv=tuple(wrapped), enforcement=self.enforcement,
                               backend=self.name)

    @staticmethod
    def _root(sandbox: "ProcessSandbox") -> list[str]:
        """The whole file system read-only; under ``readable_roots`` an empty root (Codex's order), which
        ``_readable`` fills and ``wrap`` turns read-only last."""
        if sandbox.readable_roots is None:
            return ["--ro-bind", "/", "/"]
        for root in sandbox.readable_roots:
            _refuse_sandbox_owned(root)
        return ["--tmpfs", "/"]

    @staticmethod
    def _readable(sandbox: "ProcessSandbox", under_tmp: bool) -> list[str]:
        """Under ``readable_roots``: the system's directories and those roots bound read-only into the empty root
        (the workspace follows in ``wrap``). A root that is a link mounts its target under the link's name (/bin on
        a merged /usr); a link that points outside every root dangles inside (measured). The resolver's
        configuration is one: /etc/resolv.conf points into /run (systemd-resolved) or /mnt/wsl, and without its
        target no host name resolves (measured). ``under_tmp``: the roots below /tmp, or the others.

        A system directory that is a link into another one (/lib -> usr/lib on a merged /usr) is recreated as
        that link, not bound: a bind shows the target's files under a second name, where no mask of a private
        place below the target reaches (measured with an installation under /usr/lib)."""
        if sandbox.readable_roots is None:
            return []
        visible = _Bubblewrap._visible(sandbox, workspace=False)
        args: list[str] = []
        for root in visible:
            if _posix(root).startswith("/tmp/") != under_tmp:
                continue
            if root in _PLATFORM_READ_ROOTS and os.path.islink(root):
                target = Path(os.path.realpath(root))
                if any(other != root and _within(target, Path(other)) for other in visible):
                    args += ["--symlink", os.readlink(root), root]
                    continue
            args += ["--ro-bind-try", root, root]
        return args

    @staticmethod
    def _visible(sandbox: "ProcessSandbox", workspace: bool = True) -> list[str]:
        """What a process sees under ``readable_roots``, as given (the bind target) -- and the workspace."""
        found = list(_PLATFORM_READ_ROOTS)
        if os.path.islink("/etc/resolv.conf"):
            found.append(os.path.realpath("/etc/resolv.conf"))
        found += [str(p) for p in (*(sandbox.readable_roots or ()), *([sandbox.workspace_root] if workspace else []))]
        return list(dict.fromkeys(found))

    @staticmethod
    def _masks(sandbox: "ProcessSandbox") -> list[str]:
        """The private places hidden, after every bind above (a workspace that holds one would expose it again).

        The secrets directory gets a tmpfs with its other entries bound back, so a ``.env`` written AFTER the
        spawn (the Setup panel's) stays hidden as well; the directory is read-only then, its entries as the
        workspace makes them. A private directory becomes an empty read-only tmpfs. The private files (the user
        store's, ``paths.secrets_file``) get /dev/null bound over them, which bwrap mounts without device access, so opening one fails with
        "Permission denied" for reading and writing (measured). Only those that exist at spawn time: a
        companion SQLite creates after the spawn (a ``-journal`` during a write, a ``-wal`` when the store is
        opened again) is not covered. Hiding it would take a tmpfs over its whole directory, the data
        directory, where anything a command wrote would vanish without an error.
        """
        raw_secrets, raw_stores, raw_folders = _private_places()
        secrets = Path(os.path.realpath(raw_secrets))
        folders = tuple(Path(os.path.realpath(f)) for f in raw_folders)
        root = Path(os.path.realpath(sandbox.workspace_root))
        _refuse_a_private_workspace(root, secrets, folders)
        visible = (None if sandbox.readable_roots is None
                   else [Path(os.path.realpath(p)) for p in _Bubblewrap._visible(sandbox)])

        def shown(place: Path) -> bool:
            """Whether ``place`` is there to hide: under readable_roots, only where a visible place holds it or
            lies in it. Masking one nobody sees would make its path appear (measured: config/'s other files)."""
            return visible is None or any(_within(place, v) or _within(v, place) for v in visible)

        args: list[str] = []
        if secrets.is_dir() and shown(secrets):
            args += ["--tmpfs", str(secrets)]
            # Under readable_roots with only folders inside it visible, those folders alone come back: the
            # directory's other files are no more there than any other path (measured: config/llm.yaml read).
            if visible is None or any(_within(secrets, v) for v in visible):
                entries = sorted(secrets.iterdir())
            else:
                entries = sorted(v for v in visible if v != secrets and _within(v, secrets))
            for entry in entries:
                name = "/".join(entry.relative_to(secrets).parts).lower()
                # Every name holding .env (path_sandbox.might_be_private), and every write in progress: the
                # atomic writer's temp file becomes the file it replaces (.local.env.<hex>.tmp is local.env
                # after the rename -- measured: bound back, it showed the live credentials), and it may be
                # gone by the time bwrap mounts it, which fails the command and, in the probe, the backend.
                if ".env" in name or _WRITE_IN_PROGRESS.match(name):
                    continue
                if entry.is_symlink():
                    # Recreated, not bound: a bind mounts the target under the link's name, beyond the
                    # workspace rule and the masks (measured: a link to a directory outside became writable,
                    # one to the sessions readable). Recreated, it resolves inside the sandbox.
                    args += ["--symlink", os.readlink(entry), str(entry)]
                    continue
                if not entry.exists():
                    continue
                writable = sandbox.mode == "workspace-write" and _within(entry, root)
                # -try: an entry deleted before bwrap mounts it is skipped, not a failed command (or probe).
                args += ["--bind-try" if writable else "--ro-bind-try", str(entry), str(entry)]
            args += ["--remount-ro", str(secrets)]
        for store in raw_stores:
            if os.path.isfile(store) and shown(Path(os.path.realpath(store))):
                args += ["--ro-bind", "/dev/null", os.path.realpath(store)]
        for folder in dict.fromkeys(folders):
            if folder.is_dir() and shown(folder):
                args += ["--tmpfs", str(folder), "--remount-ro", str(folder)]
        return args


#: The temp file of ``utils.io``'s atomic writer: ``.<name>.<8 hex>.tmp`` beside the file it replaces.
_WRITE_IN_PROGRESS = re.compile(r"^\..+\.[0-9a-f]{8}\.tmp$")


#: Where a bwrap is taken from: the distribution's place first, then the
#: administrator's. Never looked up on PATH -- under the shipped systemd unit
#: ``.venv/bin`` comes first there, and the checkout is the service user's, so
#: anything that may write the checkout could name its own "bwrap" and have
#: every command run unconfined while the sandbox reported "full". Ubuntu's
#: AppArmor grants user namespaces to /usr/bin/bwrap by that path (the reason
#: Codex prefers it, codex#14963).
_BWRAP_PLACES = ("/usr/bin/bwrap", "/usr/local/bin/bwrap")


def _not_ours_to_trust(executable: str) -> str:
    """Why *executable* could have been planted, or "" when only root can have put it there.

    The file and every directory above it (symlinks resolved) belong to root
    and are writable by no group and no one else -- the rule sudo and sshd
    apply to what they run. A process that can replace such a file is root
    already, and then no sandbox of ours holds anyway.
    """
    resolved = Path(os.path.realpath(executable))
    for path in (resolved, *resolved.parents):
        try:
            info = os.stat(path)
        except OSError as exc:
            return f"{path} cannot be checked: {exc}"
        if info.st_uid != 0:
            return f"{path} does not belong to root"
        if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            return f"{path} is writable by others than root"
    return ""


def _probe_bubblewrap() -> "_Bubblewrap | None":
    """Find a bwrap that confines -- presence is not enough, nor is running.

    In containers and on hosts with user namespaces disabled, bwrap installs
    fine and fails at exec time; and a stand-in that just runs the command
    would pass any probe that only asks whether ``true`` succeeds. So one run
    of the REAL wrap, in workspace-write: a file inside the workspace must
    appear, and one beside it, outside, must not -- like the Seatbelt probe.
    """
    found = [place for place in _BWRAP_PLACES if os.path.exists(place)]
    if not found:
        return _unusable(f"bwrap is not installed (looked for {', '.join(_BWRAP_PLACES)})")
    # The resolved file runs, the one the check looked at: a link in a directory others may write could be
    # turned elsewhere after the check.
    executable = os.path.realpath(found[0])
    problem = _not_ours_to_trust(executable)
    if problem:
        return _unusable(f"bwrap at {executable} is not trusted: {problem}")
    backend = _Bubblewrap(executable)
    try:
        # Not below /tmp: the sandbox's private /tmp would take the write outside the workspace, and the bait
        # would no longer ask whether the root is read-only (measured).
        scratch = tempfile.mkdtemp(prefix="scarabhive-sandbox-probe-",
                                   dir="/var/tmp" if os.path.isdir("/var/tmp") else None)
    except OSError as exc:
        return _unusable(f"no scratch directory for the probe: {exc}")
    try:
        workspace = Path(scratch) / "workspace"
        workspace.mkdir()
        inside, outside = workspace / "inside", Path(scratch) / "escaped"
        confined = backend.wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=workspace),
            ("/bin/sh", "-c", ': > "$0"; : > "$1"', str(inside), str(outside)), None)
        try:
            ran = subprocess.run(confined.argv, capture_output=True, timeout=10)
        except (OSError, subprocess.SubprocessError) as exc:
            return _unusable(f"bwrap at {executable} does not start: {exc}")
        if os.path.lexists(outside):
            return _unusable(f"bwrap at {executable} runs but does not enforce: a "
                             f"write outside the workspace went through")
        if not inside.exists():
            return _unusable(f"bwrap at {executable} failed its probe (exit "
                             f"{ran.returncode}): {_first_line(ran.stderr)}")
        return backend
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# ── macOS: Seatbelt ─────────────────────────────────────────────────────

#: The only sandbox-exec we run. Absolute, never looked up on PATH: a
#: ``sandbox-exec`` earlier on PATH could be anything, and SIP protects this one.
_SANDBOX_EXEC = "/usr/bin/sandbox-exec"

#: ``_CS_DARWIN_USER_TEMP_DIR`` and ``..._CACHE_DIR`` from <unistd.h>;
#: ``os.confstr_names`` lacks both.
_CS_DARWIN_USER_TEMP_DIR = 65537
_CS_DARWIN_USER_CACHE_DIR = 65538

#: ``_PC_CASE_SENSITIVE`` from <sys/unistd.h>; ``os.pathconf_names`` lacks it.
_PC_CASE_SENSITIVE = 11

#: MAXPATHLEN on Darwin, the buffer ``F_GETPATH`` fills.
_MAXPATHLEN = 1024

# The profile is CONSTANT text. Every path reaches it as a parameter
# (``sandbox-exec -D NAME=value``, read with ``(param "NAME")``), never by
# splicing it into the text -- so no directory name can change the profile's
# syntax. Measured on macOS 27: spliced in, a workspace named
# ``x")) (allow file-write* (subpath "/")) (allow file-write* (subpath "y``
# rewrites the profile; passed as a parameter it is just a directory.
#
# SBPL precedence, measured, because the rules below rely on it: among rules
# WITH a filter the last match wins; a rule without a filter only sets the
# default for its operation. So the specific denies come last.
_SEATBELT_HEAD = r"""(version 1)
(allow default)
(deny file-write*)
(allow file-write*
    (literal "/dev/null") (literal "/dev/zero")
    (literal "/dev/random") (literal "/dev/urandom")
    (literal "/dev/tty") (literal "/dev/ptmx") (subpath "/dev/fd")
    (require-all (regex #"^/dev/ttys[0-9]+$")
                 (extension "com.apple.sandbox.pty"))
    (subpath (param "TEMP_DIR")))
"""
_SEATBELT_WORKSPACE = r"""(allow file-write* (subpath (param "WORKSPACE_ROOT")))
(deny file-write-unlink (literal (param "WORKSPACE_ROOT")))
(deny file-write*
    (literal (param "WORKSPACE_GIT"))
    (require-all
        (subpath (param "WORKSPACE_GIT"))
        (regex #"/\.git/(modules/.+/|worktrees/[^/]+/)?(hooks|config|config\.worktree)(/|$)")))
"""
_SEATBELT_TAIL = r"""(deny file-write-unlink (literal (param "TEMP_DIR")))
(deny file-ioctl (ioctl-command TIOCSTI))
(deny file-read* file-revoke
    (require-all (regex #"^/dev/ttys[0-9]+$")
                 (require-not (extension "com.apple.sandbox.pty"))))
(deny system-fcntl (fcntl-command F_SETPROTECTIONCLASS))
(deny user-preference-write)
(deny appleevent-send)
(deny mach-lookup
    (global-name "com.apple.coreservices.launchservicesd"
                 "com.apple.coreservices.quarantine-resolver"
                 "com.apple.runningboard"))
(deny signal)
(allow signal (target same-sandbox))
"""


class _Seatbelt:
    """macOS confinement via ``sandbox-exec`` and a generated SBPL profile.

    Mirrors ``_Bubblewrap`` rule for rule, as far as Seatbelt can:

    * ``(allow default)`` and a denial of ``file-write*`` -- the same surface
      bubblewrap restricts with its read-only root. Network, IPC, process
      creation and reads stay as they were; so they do under bubblewrap, which
      unshares nothing but the mount table.
    * ``--dev /dev`` becomes writes to /dev/null, zero, random, urandom, the
      process's terminal (/dev/tty), its own descriptors (/dev/fd, so
      /dev/stdout) and pseudo-terminals. bubblewrap gives the process a private
      devpts, so it can reach only ptys it opened. Here the
      ``com.apple.sandbox.pty`` extension marks the ptys the process opened,
      and every other ``/dev/ttys*`` is closed to it for opening, reading and
      revoke -- measured: without the read rule a confined process read the
      pending input of a pty somebody else had open, and revoke() would have
      hung up the user's other terminals. Descriptors it inherited (a terminal
      as stdin) keep working, ioctls included, as under bubblewrap; only their
      name cannot be looked up, so ``tty`` answers "not a tty" (measured).
    * ``--new-session`` becomes a denial of the TIOCSTI ioctl. The process
      stays in the caller's session -- sandbox-exec has no setsid, and a new
      session would change who gets the terminal's Ctrl+C -- but it can no
      longer push keystrokes into the terminal (measured: via /dev/tty and via
      an inherited stdin, both refused; before, both went through).
    * The workspace root, writable in workspace-write; bubblewrap's writable
      bind. Its mount point cannot be removed there (EBUSY), so the root itself
      may not be unlinked here either.
    * The workspace repository's git hooks and config stay read-only, like
      bubblewrap's read-only binds over them: ``.git`` itself may not be
      created, renamed or removed, nor anything named hooks, config or
      config.worktree directly below it, below a submodule's git directory
      in ``.git/modules`` or a worktree's in ``.git/worktrees``. Measured:
      commits, branches and checkouts work; writing the config, a hook, a
      submodule's config, replacing ``.git`` or the config by rename, and
      reaching the config through a hard or symbolic link are refused. So is
      ``git init`` at the root; nested repositories are not covered (on
      either backend -- protecting them would forbid ``git clone`` in the
      workspace), nor is a bare repository planted anywhere in it. This
      covers git's own places only: a config that already points hooks or
      fsmonitor into the workspace (``core.hooksPath = scripts/hooks``) makes
      those files as writable as any other code there (measured) -- and all
      of the workspace is code the user may run unconfined later: a
      Makefile, package.json scripts, direnv's .envrc.

    Beyond bubblewrap, because macOS offers channels Linux does not (all
    measured on macOS 27, each refused only with its rule):

    * ``F_SETPROTECTIONCLASS`` -- an fcntl on a descriptor opened READ-ONLY
      changes a file's data-protection class, and a class the user's session
      cannot open locks the user out of that file (EPERM on every open).
      ``file-write*`` does not cover it; ``system-fcntl`` with that command
      does, the form Apple's own profiles use. The other fcntls that change
      a file need a writable descriptor, and ``setattrlist`` is a
      ``file-write*`` already.
    * cfprefsd writes a preference domain for any client that asks
      (``defaults write`` landed in ~/Library/Preferences, even in
      read-only): ``user-preference-write`` is denied.
    * LaunchServices starts applications for any client, unconfined
      (``open -a`` ran a throwaway app outside the sandbox). With
      launchservicesd and quarantine-resolver refused -- one alone is not
      enough, it falls back to the other -- the app's code no longer runs,
      but launchd still spawns it, suspended; refusing RunningBoard as well
      stops that spawn. AppleEvents are denied too; that rule is NOT
      measured, since that would have meant sending events to the user's
      applications -- so opening a document in an application that is
      ALREADY running is not shown to be closed.
    * Signals go only to processes of the same sandbox. Before, a confined
      process could resume that suspended app with SIGCONT, and it ran
      unconfined (measured); it could also stop or kill any process of the
      user, ScarabHive included. bubblewrap's private pid namespace hides
      them in the same way. The price, measured: a confined command cannot
      signal a background process that an EARLIER confined command started
      -- every sandbox-exec is a sandbox of its own; the terminal's
      kill_process tool, which runs unconfined, still can.
    * launchd refuses ``launchctl submit`` and ``bootstrap`` from a
      sandboxed client on its own (measured against an unconfined control);
      no rule of ours is needed there.

    Differences, each measured on macOS 27 and none of them hidden:

    * **The temp directory is the user's own, not a private one.** bubblewrap
      mounts a fresh tmpfs on /tmp that vanishes with the process. Seatbelt
      cannot mount anything. What stays writable is the per-user temp
      directory macOS assigns (``getconf DARWIN_USER_TEMP_DIR``, where TMPDIR
      points): ``mktemp(1)`` writes there whatever TMPDIR says, and Python's
      tempfile, pip, pytest and the compilers follow TMPDIR there. A private
      directory passed as TMPDIR would not reach mktemp(1). That directory is
      shared with the user's other processes, which a confined process can
      therefore disturb there -- ScarabHive's own included: the API stages
      multipart uploads there (``tempfile.mkdtemp`` in ``api/run_routes.py``), so under
      the API a confined command can alter another request's upload while it
      is being processed. That is why this backend reports
      ``enforcement="partial"``.
    * **/tmp and /var/tmp stay read-only.** Opening them would open host-wide
      directories (bubblewrap keeps /var/tmp read-only as well, and its /tmp
      is private). The cost, measured: ``/bin/bash`` 3.2 -- what the terminal
      runs on a Mac unless another bash comes first on PATH -- writes
      here-documents to /var/tmp or /tmp and falls back to the working
      directory. Under workspace-write with the
      working directory inside the workspace (the terminal's default) they
      work; in read-only mode, or from a directory outside, ``cat <<EOF``
      fails with "cannot create temp file for here document". zsh puts its
      here-documents in /tmp and fails either way, as does any tool that
      hard-codes /tmp. Under bubblewrap all of that works, in private.
    * **The host's /tmp stays visible** -- readable, and its sockets
      connectable (bubblewrap's private /tmp hides both).
    * **Paths are compared without regard to case**, even on a case-sensitive
      volume (measured, for ``subpath`` and ``regex`` alike). Where two
      spellings can name two directories, a case variant of the workspace
      would be writable too; see ``_case_sensitive_ancestor``, which refuses
      that situation instead of confining loosely.
    * **No sandbox inside the sandbox.** A confined process cannot apply a
      Seatbelt profile of its own (``sandbox_apply: Operation not
      permitted``), so tools that sandbox their own children (Claude Code's
      shell sandbox, SwiftPM) fail inside. For the same reason this backend is
      unusable when ScarabHive itself already runs sandboxed; the probe finds
      that out.

    ``cwd`` is not part of the argv: sandbox-exec starts the command where it
    was started itself, so the caller's spawn ``cwd`` carries over -- the
    terminal passes the same directory to both.
    """

    name = "seatbelt"
    enforcement: Enforcement = "partial"

    def __init__(self, executable: str, temp_dir: str) -> None:
        self.executable = executable
        # Already the kernel's spelling, and already checked against case
        # sensitivity -- by the probe, which owns that decision.
        self.temp_dir = temp_dir

    def wrap(self, sandbox: "ProcessSandbox", argv: tuple[str, ...],
             cwd: Path | str | None) -> ConfinedCommand:
        if sandbox.readable_roots is not None:
            # Codex's macOS list rests on a deny-default profile and a list of system services this one does not
            # have; untried without a Mac, so refused rather than run with reads open.
            raise SandboxUnavailable(
                "readable_roots is not supported on macOS yet; refusing to run the "
                "command with reads unrestricted. Remove readable_roots, or run "
                "the consumer on Linux.")
        profile = _SEATBELT_HEAD
        params = ["-D", f"TEMP_DIR={self.temp_dir}"]
        if sandbox.mode == "workspace-write":
            root = _kernel_path(sandbox.workspace_root)
            refusal = _case_sensitive_ancestor(root)
            if refusal:
                raise SandboxUnavailable(
                    f"the workspace {root} lies below {refusal}, a directory "
                    f"that tells names apart by case alone; Seatbelt compares "
                    f"paths without regard to case, so a case variant of the "
                    f"workspace would be writable as well. Refusing to "
                    f"confine loosely -- put the workspace on a "
                    f"case-insensitive volume, or switch the consumer to "
                    f"danger-full-access.")
            profile += _SEATBELT_WORKSPACE
            params += ["-D", f"WORKSPACE_ROOT={root}",
                       "-D", f"WORKSPACE_GIT={os.path.join(root, '.git')}"]
        privacy, private_params = _seatbelt_privacy(sandbox)
        profile += privacy + _SEATBELT_TAIL
        params += private_params
        wrapped = [self.executable, "-p", profile, *params, "--", *argv]
        return ConfinedCommand(argv=tuple(wrapped), enforcement=self.enforcement,
                               backend=self.name)


def _seatbelt_privacy(sandbox: "ProcessSandbox") -> tuple[str, list[str]]:
    """The private places denied for reading and writing, by path -- so a ``.env`` or a user store companion
    created after the spawn is covered too, unlike under bubblewrap. Last in the profile but the tail, so the
    workspace's allow does not win over them. Text built from indices only; every path is a parameter. Paths
    folded by case, as Seatbelt compares them, can only deny more. Not yet run on macOS (no Mac at hand,
    2026-12-15): a rule that does not compile fails the probe, so the backend refuses commands rather than
    run them unconfined."""
    secrets, stores, folders = _private_places()
    _refuse_a_private_workspace(Path(_kernel_path(sandbox.workspace_root)), Path(_kernel_path(secrets)),
                                [Path(_kernel_path(folder)) for folder in folders])
    params = ["-D", f"SECRETS_DIR={_kernel_path(secrets)}"]
    rules = ['    (require-all (subpath (param "SECRETS_DIR")) (regex #"\\.env$"))']
    for i, store in enumerate(stores):
        params += ["-D", f"USER_STORE_{i}={_kernel_path(store)}"]
        rules.append(f'    (literal (param "USER_STORE_{i}"))')
    for i, folder in enumerate(dict.fromkeys(_kernel_path(f) for f in folders)):
        params += ["-D", f"PRIVATE_DIR_{i}={folder}"]
        rules.append(f'    (subpath (param "PRIVATE_DIR_{i}"))')
    # A rule by path holds only while the path does: renaming config/ or data/ (or any directory above) would
    # carry the files out from under it -- ``mv config c2; cat c2/local.env``. So those directories themselves
    # may not be written: renamed, removed, their attributes changed. Creating files in them stays allowed,
    # as with the literal rule on the workspace's .git, which commits pass (measured there).
    anchors = (_kernel_path(secrets), *(_kernel_path(store.parent) for store in stores),
               *(_kernel_path(f) for f in folders))
    above = dict.fromkeys(str(p) for anchor in anchors for p in (Path(anchor), *Path(anchor).parents))
    fixed = []
    for i, directory in enumerate(above):
        params += ["-D", f"PRIVATE_ANCESTOR_{i}={directory}"]
        fixed.append(f'    (literal (param "PRIVATE_ANCESTOR_{i}"))')
    return ("(deny file-read* file-write*\n" + "\n".join(rules) + ")\n"
            + "(deny file-write*\n" + "\n".join(fixed) + ")\n"), params


def _kernel_path(path: Path | str) -> str:
    """The spelling Seatbelt compares against: the kernel's path of the vnode.

    Seatbelt matches the path the kernel resolved, not the one the process
    typed -- measured: ``/tmp/x`` is ``/private/tmp/x`` to it, and
    ``/System/Volumes/Data/private/tmp/x`` (the firmlinked data volume) is
    ``/private/tmp/x`` as well. A profile naming another spelling never
    matches, and the workspace is not writable at all. ``realpath`` resolves
    symlinks but not firmlinks; ``F_GETPATH`` asks the kernel for exactly its
    own spelling.

    A root that does not exist yet keeps its missing tail below the deepest
    ancestor that does.
    """
    import fcntl  # POSIX only; this module is also imported on Windows

    resolved = Path(os.path.realpath(path))
    current, tail = resolved, []
    while not current.exists() and current.parent != current:
        tail.append(current.name)
        current = current.parent
    get_path = getattr(fcntl, "F_GETPATH", None)
    if get_path is None:  # not Darwin: nothing better than realpath
        return str(resolved)
    try:
        fd = os.open(current, os.O_RDONLY)
    except OSError:  # e.g. a directory we may not read: keep realpath's answer
        return str(resolved)
    try:
        raw = fcntl.fcntl(fd, get_path, bytes(_MAXPATHLEN))
    except OSError:
        return str(resolved)
    finally:
        os.close(fd)
    kernel = os.fsdecode(raw.split(b"\0", 1)[0])
    return os.path.join(kernel, *reversed(tail))


def _case_sensitive_ancestor(path: str) -> str | None:
    """The nearest directory above ``path`` that tells names apart by case.

    Seatbelt folds case when it matches a path (measured on a case-sensitive
    APFS image: with the workspace ``.../ws``, a sibling ``.../WS`` was
    writable). A case variant of ``path`` differs from it in some component,
    so it lives in one of the directories ABOVE ``path`` -- and only a
    directory on a case-sensitive file system can hold such a variant beside
    the original. None of them may be one. A directory that cannot answer
    counts as one: unknown is not safe.
    """
    for ancestor in Path(path).parents:
        if not ancestor.exists():
            # Below the deepest existing ancestor nothing is mounted yet; that
            # one decides, and it comes up further along this loop.
            continue
        try:
            if os.pathconf(ancestor, _PC_CASE_SENSITIVE) != 0:
                return str(ancestor)
        except (OSError, ValueError):
            return str(ancestor)
    return None


def _probe_seatbelt() -> "_Seatbelt | None":
    """Find a sandbox-exec that confines — presence is not enough here either.

    It is deprecated and might one day be removed, or turned into something
    that starts the command without applying anything. And it fails at exec
    time when this process is already sandboxed. So one run of the REAL
    profile: it must let a write to /dev/null through (it compiles, applies,
    and allows what it should) and refuse to create a file in a throwaway
    directory outside everything it opens (it enforces).
    """
    if not os.path.exists(_SANDBOX_EXEC):
        return _unusable(f"{_SANDBOX_EXEC} does not exist")
    try:
        temp = os.confstr(_CS_DARWIN_USER_TEMP_DIR)
    except (OSError, ValueError) as exc:
        return _unusable(f"the user temp directory is unknown: {exc}")
    if not temp:
        return _unusable("the user temp directory is unknown")
    temp_dir = _kernel_path(temp)
    refusal = _case_sensitive_ancestor(temp_dir)
    if refusal:
        return _unusable(
            f"the user temp directory {temp_dir} lies below {refusal}, which "
            f"tells names apart by case; Seatbelt matches without case")
    backend = _Seatbelt(_SANDBOX_EXEC, temp_dir)
    try:
        scratch = tempfile.mkdtemp(prefix="scarabhive-sandbox-probe-",
                                   dir=_probe_scratch_parent())
    except OSError as exc:
        return _unusable(f"no scratch directory for the probe: {exc}")
    try:
        target = os.path.join(scratch, "escaped")
        # The REAL profile, in workspace-write so every part of it compiles:
        # /dev/null must go through, a file outside the temp directory and
        # the workspace must not.
        confined = backend.wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=Path(temp_dir)),
            ("/bin/sh", "-c", ': > /dev/null && echo WROTE; : > "$0" && echo ESCAPED',
             target), None)
        try:
            ran = subprocess.run(confined.argv, capture_output=True, timeout=10)
        except (OSError, subprocess.SubprocessError) as exc:
            return _unusable(f"{_SANDBOX_EXEC} does not start: {exc}")
        if os.path.lexists(target) or b"ESCAPED" in ran.stdout:
            return _unusable(f"{_SANDBOX_EXEC} runs but does not enforce: a write "
                             f"outside the workspace went through")
        if b"WROTE" not in ran.stdout:
            return _unusable(f"{_SANDBOX_EXEC} failed its probe (exit "
                             f"{ran.returncode}): {_first_line(ran.stderr)}")
        return backend
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _probe_scratch_parent() -> str:
    """Where the probe tries its forbidden write: the user's cache directory.

    It must lie outside everything the profile opens -- the user temp
    directory above all -- and belong to the user alone.
    """
    return os.confstr(_CS_DARWIN_USER_CACHE_DIR)


# ── selection ───────────────────────────────────────────────────────────

#: Cached backend selection. A probe spawns a process; doing that per command
#: would cost more than the command itself.
_backend_cache: object = ...

#: Why the last probe found nothing usable -- named in the refusal, so the
#: operator reads the cause, not only the verdict.
_backend_problem: str = ""


def _unusable(reason: str) -> Any:  # None, typed Any so a probe can `return _unusable(...)`
    """Record why no backend is usable, and answer None for the probe."""
    global _backend_problem
    _backend_problem = reason
    logger.info("process sandbox: %s", reason)
    return None


def _first_line(raw: bytes) -> str:
    text = raw.decode(errors="replace").strip()
    return text.splitlines()[0][:200] if text else "no output"


def _host() -> str:
    """Which backend family this host gets: ``macos``, ``windows`` or ``linux``.

    Linux stands for every other POSIX host: bwrap exists nowhere else, and
    its probe then says so.
    """
    if sys.platform == "darwin":
        return "macos"
    if os.name == "nt":
        return "windows"
    return "linux"


def _select_backend():
    global _backend_cache
    if _backend_cache is ...:
        host = _host()
        if host == "macos":
            _backend_cache = _probe_seatbelt()
        elif host == "windows":
            _backend_cache = _unusable("there is no sandbox backend for Windows")
        else:
            _backend_cache = _probe_bubblewrap()
        logger.info("process sandbox backend: %s",
                    getattr(_backend_cache, "name", "none available"))
    return _backend_cache


def reset_backend_cache() -> None:
    """Forget the probed backend. For tests, and after installing one."""
    global _backend_cache, _backend_problem
    _backend_cache = ...
    _backend_problem = ""
    _announced.clear()
