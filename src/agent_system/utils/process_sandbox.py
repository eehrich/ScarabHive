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

Modes describe file effects only. The network stays open unless
``network_access: false`` cuts it (Codex's setting of that name): a network
namespace of its own per command, loopback only, plus a seccomp filter that
refuses every socket family a network namespace does not separate (AF_VSOCK
reached the VM host through ``--unshare-net``, measured). Linux on x86_64 and
aarch64 so far; refused on macOS.
No syscall or device restrictions are expressed here; claiming them would be a
lie the vocabulary cannot keep. Reads stay allowed everywhere unless ``readable_roots`` lists where -- except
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
backends do close: the ``.git`` of the workspace, whose hooks and config the
next unconfined ``git`` would run, is read-only as a whole, so a confined
command reads the repository and does not commit. ``git_writable: true`` opens
it for a consumer that has to commit; then only the hooks and config stay
read-only, in their place, and that is no boundary: a ``.git/commondir`` a
command writes sends the next git to a directory of the command's own
(measured). Repositories below the workspace root are not covered either way.
What the modes hold is the process and everything it spawns.

**The default** -- a ``sandbox:`` block that names no mode, or none at all --
is ``processes.sandbox`` in the master config (``default_mode``): ``auto``
confines in ``workspace-write`` where a backend holds fully (Linux with a
working bubblewrap), and elsewhere runs the command unconfined and says once,
in the log and in the Setup panel, what is missing. ``off`` runs unconfined
without saying so: the installation chose it. A mode a block names is never
downgraded: no backend, the command is refused. The default does not refuse,
because then ScarabHive would not run a command on Windows (no backend yet), in
most containers (no user namespaces) or on macOS (Seatbelt is partial and
unmeasured, so it confines only when asked).

Policy travels with the call, not with the backend: two callers may confine
under different modes at the same instant, and an approved escalation is just
another call with a wider mode.
"""
from __future__ import annotations

import atexit
import logging
import os
import platform
import posixpath
import re
import shutil
import stat
import struct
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
_CONFIG_KEYS = frozenset({"mode", "workspace_root", "readable_roots", "network_access", "git_writable"})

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
    #: False: a confined process has no network (Linux; refused on macOS). True: as the host's.
    network_access: bool = True
    #: True: a confined process may write the workspace's .git, but for its hooks and config (commits work).
    git_writable: bool = False
    #: Set where the default left commands unconfined because this host cannot confine them: what is missing.
    unconfined_because: str = ""

    @classmethod
    def from_config(cls, config: object, *, base: Path | str,
                    default: str | None = None) -> "ProcessSandbox":
        """Build from a plugin's ``sandbox:`` block.

        Anything that is not exactly a known setting is refused at load rather
        than silently downgraded -- a typo must not become "no confinement".
        That covers an unknown mode, a misspelled key (``mod:``) and a bare
        value (``sandbox: workspace-write``), which once read as an empty block
        and so as danger-full-access. The refusal costs this server alone: a
        server that fails to build is logged and skipped (``runtime.py``).

        A block without ``mode`` takes *default* (``processes.sandbox``, see
        ``default_mode``; read from this installation's config when not
        given) -- unless it lists ``readable_roots`` or sets
        ``network_access: false``: that asks for confinement, so it gets
        workspace-write and the refusal where no backend holds, on every host
        alike.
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
        unconfined_because = ""
        network = cfg.get("network_access", True)
        if not isinstance(network, bool):
            raise ValueError(f"network_access must be true or false, not {network!r}")
        git_writable = cfg.get("git_writable", False)
        if not isinstance(git_writable, bool):
            raise ValueError(f"git_writable must be true or false, not {git_writable!r}")
        if "mode" in cfg:
            mode = cfg["mode"]
        elif cfg.get("readable_roots") is not None or not network:
            mode = "workspace-write"
        else:
            mode, unconfined_because = default_mode(configured_default() if default is None else default)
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
        if not network and mode == "danger-full-access":
            raise ValueError("network_access: false needs a confining mode (read-only or "
                             "workspace-write); under danger-full-access it would hold nothing")
        root = resolved(cfg.get("workspace_root") or base)
        if mode == "workspace-write" and "mode" not in cfg and readable is None and network and _is_root():
            try:  # the default confines where it can; a mode that was asked for refuses instead (wrap)
                _refuse_a_foreign_workspace(root)
            except SandboxUnavailable as exc:
                mode, unconfined_because = "danger-full-access", f"terminal commands run unconfined: {exc}"
        return cls(mode=mode, workspace_root=root,
                   readable_roots=readable, network_access=network,
                   git_writable=git_writable, unconfined_because=unconfined_because)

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
        if not self.network_access:
            problem = getattr(backend, "network_problem", lambda: "")()
            if problem:
                raise SandboxUnavailable(
                    f"network_access: false is set, but this host cannot cut the network: {problem}; "
                    f"refusing to run the command.")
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
        unsupported = [name for name, set_ in (("readable_roots", self.readable_roots is not None),
                                                ("network_access: false", not self.network_access)) if set_]
        if unsupported and _host() == "macos":
            return (f"Commands are refused here: {' and '.join(unsupported)} "
                    f"{'are' if len(unsupported) > 1 else 'is'} set, and this host's "
                    "sandbox backend (macOS) does not support it yet.")
        if not self.network_access:
            hidden += (" They have no network access: each command has a loopback of its own, so a "
                       "server one command starts is unreachable from the next.")
        if self.readable_roots is not None:
            hidden += (" They can read only the system's directories, the workspace"
                       + "".join(f", {root}" for root in self.readable_roots)
                       + "; other paths do not exist for them.")
        if self.mode == "read-only":
            return (f"Commands run sandboxed (read-only): they cannot modify files "
                    f"except in {temp}; writes fail with a permission error.{hidden}")
        git = ("the git hooks and config of the workspace's repository"
               if self.git_writable and not _git_lies_outside(self.workspace_root) else
               "the workspace's .git (git reads there, but add, commit, checkout and stash fail)")
        return (f"Commands run sandboxed (workspace-write): they can modify files "
                f"only under {self.workspace_root} and in {temp}; other writes fail "
                f"with a permission error, and so do writes to {git}.{hidden}")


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


#: What ``processes.sandbox`` may say (``default_mode``).
DEFAULT_SETTINGS = ("auto", "off")


def configured_default(config_path: Path | str | None = None) -> str:
    """``processes.sandbox`` as the master config and config/local.yaml set it -- an include
    (a plugin's agents/*.yaml) cannot turn confinement off. ``auto`` where it is not set or the config
    does not read: the stricter of the two."""
    try:
        from agent_system.config.layers import master_path, master_section
        section = master_section(master_path(str(config_path) if config_path else None), "processes")
    except Exception:  # noqa: BLE001 - the start reports a broken config; here the stricter default holds
        logger.debug("processes.sandbox not read, auto holds", exc_info=True)
        return "auto"
    setting = section.get("sandbox", "auto") if isinstance(section, dict) else "auto"
    # YAML 1.1 reads an unquoted off/on as a boolean (ProcessesConfig does the same).
    return {False: "off", True: "auto"}[setting] if isinstance(setting, bool) else setting


def default_mode(setting: str) -> tuple[SandboxMode, str]:
    """The mode for a ``sandbox:`` block that names none, and, where it stays unconfined only because
    this host cannot confine, what is missing (empty otherwise)."""
    if setting not in DEFAULT_SETTINGS:
        raise ValueError(f"unknown processes.sandbox {setting!r}; expected one of {', '.join(DEFAULT_SETTINGS)}")
    if setting == "off":
        return "danger-full-access", ""
    host = _host()
    if host == "linux" and _select_backend() is not None:
        return "workspace-write", ""
    if host == "linux":
        missing = _backend_problem or "no sandbox backend"
    elif host == "macos":
        missing = ("macOS confines only on request (Seatbelt, partial): set sandbox: {mode: workspace-write} "
                   "on a terminal")
    else:
        missing = "Windows has no sandbox backend yet"
    return "danger-full-access", (f"terminal commands run unconfined: {missing}. Set processes.sandbox: off "
                                  f"in config/local.yaml to run them unconfined on purpose.")


_warned: set[str] = set()


def warn_once(message: str) -> None:
    """Log *message* as a warning once per process: every terminal instance builds its sandbox."""
    if message not in _warned:
        _warned.add(message)
        logger.warning("process sandbox: %s", message)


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
    directories. Where each place led when this process first asked stays in the answer: where the data directory
    is a link in the workspace, a command can replace the link, and the next one would otherwise find the old
    target unhidden (measured: ``rm data && mkdir data``, then the user store read). The first target only: one a
    command made up must not stay hidden, or refuse another terminal's workspace, after it is gone."""
    from agent_system.utils import path_sandbox  # lazily: it reads the configuration

    secrets, users_db, folders = path_sandbox.private_places()
    stores = (*(Path(f"{users_db}{suffix}") for suffix in path_sandbox._DB_COMPANIONS), *path_sandbox.private_files())
    # A credential file kept elsewhere and linked in: the link itself is hidden with config/. Remembered from the
    # first question only: in a replaced config/ a command may make up any number of them.
    linked = (tuple(entry for entry in sorted(secrets.iterdir()) if ".env" in entry.name.lower() and entry.is_symlink())
              if secrets.is_dir() else ())
    for place in (*stores, *(() if _first_folders else linked)):
        _first_files.setdefault(str(place), os.path.realpath(place))
    stores += linked
    for place in (secrets, *folders):
        _first_folders.setdefault(str(place), os.path.realpath(place))
    # list(): confine runs in worker threads. A secrets directory that was replaced is hidden whole: none of its
    # other files is in use any more.
    now = {os.path.realpath(place) for place in (secrets, *stores, *folders)}
    stores += tuple(Path(p) for p in dict.fromkeys(list(_first_files.values())) if p not in now)
    folders += tuple(Path(p) for p in dict.fromkeys(list(_first_folders.values())) if p not in now)
    return secrets, stores, folders


#: Each private file and folder, as configured, and where it led when this process first asked.
_first_files: dict[str, str] = {}
_first_folders: dict[str, str] = {}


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


def _git_directory(root: Path) -> Path | None:
    """The workspace's git directory where a command could reach it: ``root/.git``, or the folder inside the
    workspace a gitfile names (``gitdir: ./.bare``). None without one, and for a linked worktree or a submodule,
    whose git directory lies outside and is read-only anyway.

    Refused: a link on the way to it. A mount holds a link's target, not the link, so a command could put its own
    repository there (measured). And a worktree's directory inside the workspace, whose config lies elsewhere."""
    git = root / ".git"
    if git.is_symlink():
        raise SandboxUnavailable(
            f"{git} is a link (to {os.readlink(git)}), which a command could replace by a repository of its own; "
            f"refusing to run the command. Make it a file holding 'gitdir: <folder>', which git reads the same "
            f"way, or remove it.")
    if git.is_dir():
        if os.path.lexists(git / "commondir"):
            raise SandboxUnavailable(
                f"{git / 'commondir'} sends git to another directory for its config and hooks, which a command may "
                f"have prepared; refusing to run the command. Look where it points, and remove it.")
        return git
    if not git.is_file():  # none -- or a pipe, where open would wait for ever (a command may make one)
        return None
    with git.open("rb") as file:
        head = file.read(4096 + 8)
    if not head.startswith(b"gitdir: "):
        return None
    top = os.path.realpath(root)
    # Read as git reads it: a blank more belongs to the name.
    named = Path(top, os.fsdecode(head[len(b"gitdir: "):].rstrip(b"\r\n")))
    for i, part in enumerate(named.parts):
        # Back out of a folder in the workspace: a command could make that folder a link (measured), and the
        # kernel follows it before the "..".
        if part == ".." and Path(top) in Path(os.path.normpath(Path(*named.parts[:i]))).parents:
            raise SandboxUnavailable(
                f"{git} names {named}, which leads through a folder a command could replace by a link; refusing to "
                f"run the command. Write the path without '..' behind a folder name.")
    written = os.path.normpath(named)
    target = Path(os.path.realpath(written))
    if Path(top) not in (target, *target.parents) and Path(top) not in Path(written).parents:
        return None
    if str(target) != written or str(target) == top or os.path.lexists(target / "commondir"):
        raise SandboxUnavailable(
            f"{git} names {written}, inside the workspace but behind a link or as a worktree of another repository "
            f"there, where a command could change what git runs; refusing to run the command. Choose a workspace "
            f"whose .git is a folder.")
    return target if target.is_dir() else None


def _git_lies_outside(root: Path) -> bool:
    """Whether the workspace is a linked worktree or a submodule: its git directory lies elsewhere, read-only, so
    nothing can be committed there even under ``git_writable``."""
    try:
        return (root / ".git").is_file() and _git_directory(root) is None
    except (SandboxUnavailable, OSError, ValueError):
        return False  # the command is refused, with the reason


def _git_binds(sandbox: "ProcessSandbox") -> tuple[Path | None, list[str]]:
    """The workspace's git directory (``_git_directory``) and bubblewrap's binds for it. What cannot be read there
    refuses the command: it cannot be held either."""
    dot_git = sandbox.workspace_root / ".git"
    binds: list[str] = []
    try:
        git = _git_directory(sandbox.workspace_root)
        if git is not None:
            binds += ["--bind" if sandbox.git_writable else "--ro-bind", str(git), str(git)]
            for path in _git_protected(git) if sandbox.git_writable else ():
                binds += ["--ro-bind", str(path), str(path)]
        if git != dot_git and dot_git.exists():
            # A gitfile names the git directory: re-pointing it is the same escape as rewriting a config.
            binds += ["--ro-bind", str(dot_git), str(dot_git)]
    except (OSError, ValueError) as exc:  # ValueError: a NUL in the name
        raise SandboxUnavailable(f"{dot_git} cannot be read ({exc}); refusing to run the command.") from exc
    return git, binds


def _is_root() -> bool:
    return getattr(os, "geteuid", lambda: 1)() == 0


def _refuse_a_foreign_workspace(root: Path) -> None:
    """For a server running as root: its confined commands have no capabilities, so in a workspace that belongs to
    another user they could write nothing (or not even start, mode 0750) -- said once and clearly instead."""
    try:
        at = root.stat()
    except OSError:
        return  # bwrap names what is missing
    if at.st_uid == 0 or (at.st_gid == 0 and at.st_mode & 0o030 == 0o030) or at.st_mode & 0o003 == 0o003:
        return
    raise SandboxUnavailable(
        f"the server runs as root and the workspace {root} belongs to another user (uid {at.st_uid}): confined "
        f"commands have none of root's privileges and could not write there. Run the server as that user, or "
        f"give root the folder.")


def _git_protected(git: Path) -> list[Path]:
    """The existing paths below the git directory that stay read-only under ``git_writable``.

    The repository's own hooks and config, those of every submodule git
    directory under ``.git/modules`` (nested submodules included), and the
    per-worktree ``config.worktree`` files. The walk under ``modules`` stops
    at each git directory, so it does not wander through objects.
    """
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


def _pinned(root: Path, places: Sequence[Path]) -> list[str]:
    """Binds that keep the way from ``root`` to each of ``places`` in place: every directory between them, onto
    itself, outermost first. A mount point cannot be renamed or removed, but a directory ABOVE one can -- and the
    masks are computed by path for each command, so ``mv data d2`` left the next command the user store, the
    sessions and (through a workspace above the installation) the credentials under a name no mask knew
    (measured). Writing in those directories goes on. Both arguments resolved. Not for the directories below
    .git: a writable bind follows a link a command left in its source (measured: .git/worktrees as a link made
    the folder above the workspace writable), and any command may make those."""
    between = {above for place in places for above in place.parents if root in above.parents}
    return [arg for directory in sorted(between, key=lambda p: (len(p.parts), str(p))) if directory.is_dir()
            for arg in ("--bind", str(directory), str(directory))]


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

    ``--cap-drop ALL`` for a server that runs as root: bwrap leaves root its
    capabilities, and with them a command unmounted the masks, remounted the
    root writable and wrote wherever it liked (measured). Root also gets
    ``--unshare-user --disable-userns`` (bwrap 0.8; an older one fails the
    probe): in a user namespace of its own a command had them all back, and a
    fresh /proc and /sys to set the kernel with (measured). Without them root
    has the rights of the files' owner, so another user's workspace cannot be
    written: a mode that was asked for refuses there, the default runs
    unconfined and says so, as it does where the probe fails because the
    installation lies in another user's private folder. The
    kernel settings in /proc belong to root by uid, so they are bound read-only
    (see ``_kernel_settings``). What is left to root is what it may ASK of the
    host's services over their sockets (systemd, docker): do not run the server
    as root where a command is not trusted.

    In workspace-write the workspace's ``.git`` is bound read-only again on
    top; under ``git_writable`` it is bound onto itself instead, and what in it
    runs code read-only (see ``_git_protected``). Either way it is a mount
    point: it cannot be renamed or removed, so no prepared directory can take
    its place. Only what exists at
    spawn time is covered: a ``.git`` created later (``git init`` at the root)
    is not -- Seatbelt refuses that one by path.
    """

    name = "bubblewrap"
    enforcement: Enforcement = "full"

    def __init__(self, executable: str) -> None:
        self.executable = executable
        self._network_problem: str | None = None

    def network_problem(self) -> str:
        """Empty where a command without network runs on this host, else why not (no network namespaces,
        a bwrap without ``--seccomp``): asked by running one, at the first such command. A run that ended is
        the verdict for this process; one that could not run (a timeout under load, no fork) is asked again."""
        if self._network_problem is not None:
            return self._network_problem
        scratch = tempfile.mkdtemp(prefix="scarabhive-sandbox-probe-")
        try:
            confined = self.wrap(ProcessSandbox(mode="read-only", workspace_root=Path(scratch),
                                                network_access=False), ("/bin/sh", "-c", ":"), None)
            ran = subprocess.run(confined.argv, capture_output=True, timeout=10)
        except SandboxUnavailable as exc:  # no filter for this architecture: that does not change
            self._network_problem = str(exc)
            return self._network_problem
        except (OSError, subprocess.SubprocessError) as exc:
            return f"the check did not run: {str(exc) or type(exc).__name__}"
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        self._network_problem = ("" if ran.returncode == 0 else
                                 f"bwrap failed (exit {ran.returncode}): {_first_line(ran.stderr)}")
        return self._network_problem

    def wrap(self, sandbox: "ProcessSandbox", argv: tuple[str, ...],
             cwd: Path | str | None) -> ConfinedCommand:
        # Without network: bwrap reads the seccomp filter from fd 9, which a shell opens for it and replaces
        # itself with bwrap (same pid, so a kill still reaches bwrap).
        launcher = [] if sandbox.network_access else [
            "/bin/sh", "-c", 'f=$1; shift; exec "$@" 9<"$f"', "sh", _no_network_filter_path()]
        wrapped: list[str] = [
            *launcher,
            self.executable,
            "--new-session", "--die-with-parent", "--unshare-pid", "--cap-drop", "ALL",
            *(["--unshare-user", "--disable-userns"] if _is_root() else []),
            # A network namespace of its own: loopback only, the host's (and the local API's) ports unreachable;
            # the filter closes the socket families no network namespace separates.
            *([] if sandbox.network_access else ["--unshare-net", "--seccomp", "9"]),
            *self._root(sandbox),
            # Before the sandbox's own /dev, /proc and /tmp: a root of / lies under them, not over them
            # (measured: over them, the host's /proc showed other processes' environment).
            *self._readable(sandbox, under_tmp=False),
            "--dev", "/dev",
            "--proc", "/proc",
            *self._kernel_settings(),
            # A private /tmp: mkstemp-family tools keep working and their
            # leftovers cannot reach the host.
            "--tmpfs", "/tmp",
            *self._without_host_services(sandbox),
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
            if _is_root():
                _refuse_a_foreign_workspace(sandbox.workspace_root)
            wrapped += ["--bind", root, root]
            secrets, stores, folders = _private_places()
            git, git_binds = _git_binds(sandbox)
            wrapped += _pinned(Path(os.path.realpath(root)),
                               [Path(os.path.realpath(place)) for place in
                                (secrets, *stores, *folders, *([git] if git else []))])
            wrapped += git_binds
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
    def _kernel_settings() -> list[str]:
        """For root: the parts of /proc that set the kernel, read-only. The kernel asks for the uid there, not for a
        capability: without them a command could write /proc/sys/kernel/core_pattern, a program the host's kernel
        then runs as root (measured: 1014 files writable below /proc/sys). The list Docker binds, and those found
        writable beside it."""
        if not _is_root():
            return []
        return [arg for name in ("sys", "sysrq-trigger", "irq", "bus", "fs", "acpi", "scsi", "mtrr", "dynamic_debug")
                for arg in ("--ro-bind-try", f"/proc/{name}", f"/proc/{name}")]

    @staticmethod
    def _without_host_services(sandbox: "ProcessSandbox") -> list[str]:
        """Without network, and with the whole root visible: an empty /run (and /var/run where it is its own
        directory). Its sockets are the host's services -- systemd-resolved answered DNS over D-Bus and sent
        the queries out, a docker socket would be a way out whole (measured). NixOS's system path is bound back.
        Under ``readable_roots`` /run is not there to begin with. Before the workspace: one below /run stays."""
        if sandbox.network_access or sandbox.readable_roots is not None:
            return []
        hidden = ["--tmpfs", "/run"]
        if os.path.isdir("/var/run") and not os.path.islink("/var/run"):
            hidden += ["--tmpfs", "/var/run"]
        return hidden + ["--ro-bind-try", "/run/current-system", "/run/current-system"]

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
        hidden_by_tmpfs = secrets.is_dir() and shown(secrets)
        back: list[Path] = []
        if hidden_by_tmpfs:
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
                back.append(entry)
            args += ["--remount-ro", str(secrets)]
        for store in dict.fromkeys(Path(os.path.realpath(s)) for s in raw_stores):
            # Gone with the tmpfs already (local.env -> prod.env): no place left to mount over, and bwrap would
            # refuse every command.
            gone = hidden_by_tmpfs and _within(store, secrets) and not any(_within(store, entry) for entry in back)
            if os.path.isfile(store) and shown(store) and not gone:
                args += ["--ro-bind", "/dev/null", str(store)]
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


#: Where the kernel lists its binfmt_misc handlers.
_BINFMT_MISC = Path("/proc/sys/fs/binfmt_misc")
#: Names the kernel; a WSL kernel says "microsoft".
_OSRELEASE = Path("/proc/sys/kernel/osrelease")


def _wsl_interop() -> str:
    """Why bwrap holds nothing here, if this is WSL with Windows interop on; empty otherwise.

    Interop hands every Windows executable to WSL's /init, which starts it on Windows, as the user, outside
    any namespace. Measured from a workspace-write cage: ``/mnt/c/Windows/System32/cmd.exe`` and
    ``whoami.exe`` ran on Windows. The handler carries flag F, so hiding /init does not help, and a cage that
    hides /mnt and /run/WSL is a further claim nobody measured against the vsock channel. So no backend.
    A WSL kernel whose handlers cannot be read (binfmt_misc not mounted: the handler still runs) counts as
    interop on.
    """
    try:
        wsl = "microsoft" in _OSRELEASE.read_text().lower()
    except OSError:
        wsl = False
    try:
        handlers = ([entry.read_text() for entry in _BINFMT_MISC.iterdir()
                     if entry.name not in ("register", "status")]
                    if (_BINFMT_MISC / "status").exists() else None)
    except OSError:
        handlers = None
    if handlers is None:
        on = wsl
    else:
        on = any(text.startswith("enabled") and "interpreter /init" in text for text in handlers)
    if not on:
        return ""
    return ("this is WSL with Windows interop on: a confined command starts Windows programs (cmd.exe) "
            "outside the sandbox. Turn it off in /etc/wsl.conf ([interop] enabled=false, "
            "appendWindowsPath=false) and restart the distro (wsl --terminate <distro>)")


def _probe_bubblewrap() -> "_Bubblewrap | None":
    """Find a bwrap that confines -- presence is not enough, nor is running.

    In containers and on hosts with user namespaces disabled, bwrap installs
    fine and fails at exec time; and a stand-in that just runs the command
    would pass any probe that only asks whether ``true`` succeeds. So one run
    of the REAL wrap, in workspace-write: a file inside the workspace must
    appear, and one beside it, outside, must not -- like the Seatbelt probe.
    """
    interop = _wsl_interop()
    if interop:
        return _unusable(interop)
    found = [place for place in _BWRAP_PLACES if os.path.exists(place)]
    if not found:
        return _unusable(f"bwrap is not installed (looked for {', '.join(_BWRAP_PLACES)}); install "
                         f"bubblewrap (apt install bubblewrap, dnf install bubblewrap)")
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
            # As root bwrap runs without root's privileges (--unshare-user): it cannot pass another user's
            # private folder to hide what lies in it.
            advice = (". The server runs as root: its commands then go without root's privileges, "
                      "which needs bubblewrap 0.8 and an installation that does not lie in another user's private "
                      "folder; better run the server as the user it belongs to" if _is_root() else "")
            return _unusable(f"bwrap at {executable} failed its probe (exit "
                             f"{ran.returncode}): {_first_line(ran.stderr)}{advice}")
        return backend
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# ── Linux: the seccomp filter of a command without network ───────────────

#: Socket families a command without network may open: inside its own network namespace they reach nothing
#: beyond it. Every other family is refused -- AF_VSOCK above all, which no network namespace separates
#: (measured: from bwrap with --unshare-net in WSL, a vsock socket connected to the Windows host).
_NO_NETWORK_FAMILIES = (1, 2, 10, 16)  # AF_UNIX, AF_INET, AF_INET6, AF_NETLINK

#: platform.machine() -> (AUDIT_ARCH_*, socket, io_uring_setup): the native syscall numbers.
_SECCOMP_ARCHES = {"x86_64": (0xC000003E, 41, 425), "amd64": (0xC000003E, 41, 425),
                   "aarch64": (0xC00000B7, 198, 425), "arm64": (0xC00000B7, 198, 425)}

_X32_SYSCALL_BIT = 0x40000000
_SECCOMP_RET_ALLOW = 0x7FFF0000
_SECCOMP_RET_ERRNO = 0x00050000
#: Linux's numbers (x86_64 and aarch64 share them), not the host's errno module: it is Windows' under test.
_ENOSYS, _EAFNOSUPPORT = 38, 97


def _no_network_filter(machine: str | None = None) -> bytes:
    """The classic-BPF seccomp program bwrap's ``--seccomp`` loads (an array of ``struct sock_filter``).

    ``socket()`` with a family outside ``_NO_NETWORK_FAMILIES`` fails with EAFNOSUPPORT. ENOSYS for the
    ways around that check: ``io_uring_setup`` (io_uring opens sockets without the syscall), the x32 ABI
    and any foreign architecture (a 32-bit binary's socketcall) -- such programs do not run without network.
    """
    arch = _SECCOMP_ARCHES.get((machine or platform.machine()).lower())
    if arch is None:
        raise SandboxUnavailable(
            f"network_access: false has no seccomp filter for this architecture ({machine or platform.machine()}); "
            f"refusing to run the command with other socket families open.")
    audit_arch, socket_nr, io_uring_nr = arch
    load, jeq, jge, ret = 0x20, 0x15, 0x35, 0x06  # BPF_LD|W|ABS, BPF_JMP|JEQ|K, BPF_JMP|JGE|K, BPF_RET|K
    enosys, eafnosupport = _SECCOMP_RET_ERRNO | _ENOSYS, _SECCOMP_RET_ERRNO | _EAFNOSUPPORT
    program: list[tuple[int, int, int, int]] = [
        (load, 0, 0, 4),                    # seccomp_data.arch
        (jeq, 1, 0, audit_arch), (ret, 0, 0, enosys),
        (load, 0, 0, 0),                    # seccomp_data.nr
        (jeq, 0, 1, io_uring_nr), (ret, 0, 0, enosys),
    ]
    if audit_arch == 0xC000003E:
        program += [(jge, 0, 1, _X32_SYSCALL_BIT), (ret, 0, 0, enosys)]
    families = len(_NO_NETWORK_FAMILIES)
    program += [(jeq, 1, 0, socket_nr), (ret, 0, 0, _SECCOMP_RET_ALLOW),
                (load, 0, 0, 16)]           # seccomp_data.args[0], its low half: socket()'s int family
    program += [(jeq, families - i, 0, family) for i, family in enumerate(_NO_NETWORK_FAMILIES)]
    program += [(ret, 0, 0, eafnosupport), (ret, 0, 0, _SECCOMP_RET_ALLOW)]
    return b"".join(struct.pack("=HBBI", code, jt, jf, k) for code, jt, jf, k in program)


_filter_file: str = ""


def _holds(path: str, program: bytes) -> bool:
    """Whether *path* is still our filter: a regular file of this user with exactly *program* in it. A temp
    cleaner may have taken it, and the name is no proof -- whoever writes there could put an allow-all in."""
    try:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != getattr(os, "getuid", lambda: info.st_uid)():
            return False
        with open(path, "rb") as handle:
            return handle.read() == program
    except OSError:
        return False


def _no_network_filter_path() -> str:
    """The filter as a file for the launcher to open, in a directory of its own only this user can write:
    written once per process and again whenever it is not ours any more; removed at exit."""
    global _filter_file
    program = _no_network_filter()
    if not (_filter_file and _holds(_filter_file, program)):
        folder = tempfile.mkdtemp(prefix="scarabhive-no-network-")  # 0700
        path = os.path.join(folder, "filter.bpf")
        with open(path, "wb") as handle:
            handle.write(program)
        atexit.register(shutil.rmtree, folder, True)
        _filter_file = path
    return _filter_file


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
"""
_SEATBELT_GIT_LOCKED = r"""(deny file-write* (subpath (param "WORKSPACE_GIT")))
"""
_SEATBELT_GIT_WRITABLE = r"""(deny file-write*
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
      creation and reads stay as they were; bubblewrap unshares the process
      table, and the network where ``network_access`` is false.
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
    * The workspace's ``.git`` is read-only, like bubblewrap's read-only bind
      over it (the rule for it came 2026-12-16 and has not run on macOS).
      Under ``git_writable`` its hooks and config stay read-only: ``.git`` itself may not be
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
        if not sandbox.network_access:
            # Untried without a Mac, like readable_roots: refused rather than run with the network open.
            raise SandboxUnavailable(
                "network_access: false is not supported on macOS yet; refusing to run the "
                "command with the network open. Remove it, or run the consumer on Linux.")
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
            if _git_binds(sandbox)[0] not in (None, sandbox.workspace_root / ".git"):
                raise SandboxUnavailable(
                    f"{sandbox.workspace_root / '.git'} names a git directory inside the workspace, which is not "
                    f"protected on macOS yet; refusing to run the command.")
            profile += _SEATBELT_WORKSPACE
            profile += _SEATBELT_GIT_WRITABLE if sandbox.git_writable else _SEATBELT_GIT_LOCKED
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
    return text.splitlines()[0][:300] if text else "no output"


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
