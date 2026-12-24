"""Process sandbox, Linux backend: bubblewrap, its probe and the seccomp filter that cuts the network."""
from __future__ import annotations

import atexit
import os
import platform
import re
import shutil
import stat
import struct
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from . import sandbox_core, sandbox_git
from .sandbox_core import (
    ConfinedCommand,
    Enforcement,
    SandboxUnavailable,
    _first_line,
    _no_run,
    _posix,
    _refuse_a_private_workspace,
    _refuse_sandbox_owned,
    _split_environment,
    _unusable,
    _within,
    looked_at,
)
from .sandbox_git import _git_binds, _pinned

if TYPE_CHECKING:  # process_sandbox imports this module
    from .process_sandbox import ProcessSandbox

#: What a process reads under ``readable_roots`` besides them: the system's own
#: directories -- Codex's list (``LINUX_PLATFORM_DEFAULT_READ_ROOTS``), system
#: paths only, so that it opens no user data. Those that exist.
_PLATFORM_READ_ROOTS = ("/bin", "/sbin", "/usr", "/etc", "/lib", "/lib64", "/nix/store",
                        "/run/current-system/sw")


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
        from .process_sandbox import ProcessSandbox  # at run time: process_sandbox imports this module
        if self._network_problem is not None:
            return self._network_problem
        scratch = tempfile.mkdtemp(prefix="scarabhive-sandbox-probe-")
        try:
            confined = self.wrap(ProcessSandbox(mode="read-only", workspace_root=Path(scratch),
                                                network_access=False), ("/bin/sh", "-c", ":"), None, os.environ)
            ran = subprocess.run(confined.argv, env=confined.env, capture_output=True, timeout=10)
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
             cwd: Path | str | None, env: Mapping[str, str]) -> ConfinedCommand:
        # The launcher and bwrap itself start outside the sandbox: what the caller chose for the command goes in as
        # --setenv, which bwrap applies to itself only once it runs.
        outside, inside = _split_environment(env)
        # The server's own temp folder does not exist in there, or cannot be written; one the call names stays.
        inside = {**{name: "/tmp" for name in ("TMPDIR", "TMP", "TEMP")  # noqa: S108 -- the sandbox's private one
                     if name in outside and not any(_within(Path(outside[name]), folder) for folder in sandbox.writable)},
                  **inside}
        # Without network: bwrap reads the seccomp filter from fd 9, which a shell opens for it and replaces
        # itself with bwrap (same pid, so a kill still reaches bwrap).
        launcher = [] if sandbox.network_access else [
            "/bin/sh", "-c", 'f=$1; shift; exec "$@" 9<"$f"', "sh", _no_network_filter_path()]
        wrapped: list[str] = [
            *launcher,
            self.executable,
            # The ipc namespace: System V shared memory has no path a mount could hide, only an owner.
            "--new-session", "--die-with-parent", "--unshare-pid", "--unshare-ipc", "--cap-drop", "ALL",
            *(["--unshare-user", "--disable-userns"] if sandbox_git._is_root() else []),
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
            "--tmpfs", "/tmp",  # noqa: S108 -- bwrap's private /tmp inside the sandbox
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
        hidden = _hidden_places()
        if sandbox.mode == "workspace-write":
            if sandbox_git._is_root():
                for folder in sandbox.writable:
                    sandbox_git._refuse_a_foreign_workspace(folder)
            # One bind for each that lies in no other: a second one inside would be a mount of its own.
            outer = [f for f in dict.fromkeys(sandbox.writable)
                     if not any(f != other and _within(f, other) for other in sandbox.writable)]
            for folder in outer:
                wrapped += ["--bind", str(folder), str(folder)]
            held: list[Path] = [hidden[0], *hidden[1], *hidden[2]]
            git_binds: list[str] = []
            locks: list[Path] = []
            # The outer first: a git directory named as a root of its own goes over the lock of the one above it.
            for folder in sorted(dict.fromkeys(sandbox.writable), key=lambda p: len(p.parts)):
                git, binds = _git_binds(folder, sandbox.git_writable, folder in sandbox.git_directories, locks)
                locks += [git] if git else []
                # Pinned with its folders, whatever its .git is: moved away, the folder a command put in its place
                # held a repository of the command's own (measured with a worktree in a writable root).
                held += [folder / ".git", *([git] if git else [])]
                git_binds += binds
            places = [Path(os.path.realpath(place)) for place in held]
            for folder in outer:
                wrapped += _pinned(Path(os.path.realpath(folder)), places)
            wrapped += git_binds
        else:
            wrapped += ["--ro-bind", root, root]
        wrapped += self._as_written(sandbox)
        wrapped += self._masks(sandbox, hidden)
        if sandbox.readable_roots is not None:
            # Last: the empty root holds the mount points made above; read-only after them. Not recursive, so the
            # binds keep their own mode.
            wrapped += ["--remount-ro", "/"]
        for name, value in inside.items():
            wrapped += ["--setenv", name, value]
        if cwd is not None:
            wrapped += ["--chdir", str(cwd)]
        wrapped += ["--"]
        wrapped += list(argv)
        return ConfinedCommand(argv=tuple(wrapped), env=outside, enforcement=self.enforcement,
                               backend=self.name, own_session=True)

    @staticmethod
    def _kernel_settings() -> list[str]:
        """For root: the parts of /proc that set the kernel, read-only. The kernel asks for the uid there, not for a
        capability: without them a command could write /proc/sys/kernel/core_pattern, a program the host's kernel
        then runs as root (measured: 1014 files writable below /proc/sys). The list Docker binds, and those found
        writable beside it."""
        if not sandbox_git._is_root():
            return []
        return [arg for name in ("sys", "sysrq-trigger", "irq", "bus", "fs", "acpi", "scsi", "mtrr", "dynamic_debug")
                for arg in ("--ro-bind-try", f"/proc/{name}", f"/proc/{name}")]

    @staticmethod
    def _as_written(sandbox: "ProcessSandbox") -> list[str]:
        """The folders' paths as configured, where they lead over a link the sandbox does not show: made anew as a
        link to the real folder. A path the person writes into a prompt is that one, and under ``readable_roots`` it
        did not exist (measured). The shorter first: what lies below one is there with it."""
        from agent_system.utils.path_sandbox import links_on

        whole = sandbox.readable_roots is None
        shown = [Path(os.path.realpath(p)) for p in _Bubblewrap._visible(sandbox)]
        # The folders the sandbox empties show nothing from a place above them.
        emptied = [Path("/tmp"), *([Path("/run")] if whole and not sandbox.network_access else [])]  # noqa: S108 -- the sandbox's own

        def there(path: Path, place: Path) -> bool:
            return _within(path, place) and not any(_within(path, e) and not _within(place, e) for e in emptied)

        args: list[str] = []
        made: list[Path] = []
        for written, real in sorted(sandbox.linked, key=lambda pair: (len(Path(pair[0]).parts), pair[0])):
            path = Path(written)
            if ".." in path.parts:
                continue

            def visible(path: Path) -> bool:
                return any(there(path, place) for place in (
                    *shown, *made, Path("/dev"), Path("/proc"), *([Path(path.anchor)] if whole else [])))

            # Visible itself, it may still lead over a link in an emptied folder -- not where one made lies below that:
            # there it is a folder.
            for link in [path] if not visible(path) else [
                    hop for hop in links_on(path) if any(_within(hop, e) for e in emptied)
                    and not visible(hop) and not any(_within(m, hop) for m in made)]:
                args += ["--symlink", real if link == path else os.path.realpath(link), str(link)]
                made.append(link)
        return args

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
            if _posix(root).startswith("/tmp/") != under_tmp:  # noqa: S108 -- a path compared, not used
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
        found += [str(p) for p in (*(sandbox.readable_roots or ()), *sandbox.writable_roots,
                                   *([sandbox.workspace_root] if workspace else []))]
        return list(dict.fromkeys(found))

    @staticmethod
    def _masks(sandbox: "ProcessSandbox", hidden: tuple[Path, tuple[Path, ...], tuple[Path, ...]]) -> list[str]:
        """The private places hidden, after every bind above (a workspace that holds one would expose it again).

        The secrets directory gets a tmpfs with its other entries bound back, so a ``.env`` written AFTER the
        spawn (the Setup panel's) stays hidden as well; the directory is read-only then, its entries as the
        workspace makes them. A private directory becomes an empty read-only tmpfs. The private files (the user
        store's, ``paths.secrets_file``, those in config/) get /dev/null bound over them, which bwrap mounts without device
        access, so opening one fails with "Permission denied" for reading and writing (measured). Only those that exist at spawn time: a
        companion SQLite creates after the spawn (a ``-journal`` during a write, a ``-wal`` when the store is
        opened again) is not covered. Hiding it would take a tmpfs over its whole directory, the data
        directory, where anything a command wrote would vanish without an error.
        """
        from agent_system.utils.path_sandbox import credential_name  # lazily: it reads the configuration

        raw_secrets, raw_stores, raw_folders = hidden
        secrets = Path(os.path.realpath(raw_secrets))
        folders = tuple(Path(os.path.realpath(f)) for f in raw_folders)
        roots = [Path(os.path.realpath(f)) for f in (sandbox.workspace_root, *sandbox.writable_roots)]
        for root in roots:
            _refuse_a_private_workspace(root, secrets, folders)
        visible = (None if sandbox.readable_roots is None
                   else [Path(os.path.realpath(p)) for p in _Bubblewrap._visible(sandbox)])

        def shown(place: Path) -> bool:
            """Whether ``place`` is there to hide: under readable_roots, only where a visible place holds it or
            lies in it. Masking one nobody sees would make its path appear (measured: config/'s other files)."""
            return visible is None or any(_within(place, v) or _within(v, place) for v in visible)

        def is_a(kind: int, place: Path) -> bool:
            try:
                return looked_at(place) == kind
            except OSError as exc:
                if not sandbox_core.closed_by_us(place):
                    return False
                raise SandboxUnavailable(
                    f"{place} cannot be looked at ({exc.strerror}), so it cannot be hidden from the command either; "
                    f"refusing to run it. Give the folders above it their rights back.") from exc

        args: list[str] = []
        hidden_by_tmpfs = is_a(stat.S_IFDIR, secrets) and shown(secrets)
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
                # A write in progress: the atomic writer's temp file becomes the file it replaces
                # (.local.env.<hex>.tmp is local.env after the rename -- measured: bound back, it showed the live
                # credentials), and it may be gone by the time bwrap mounts it, which fails the command.
                if _WRITE_IN_PROGRESS.match(name):
                    continue
                if credential_name(name):
                    # Closed rather than missing: git would record a tracked one as deleted.
                    args += ["--ro-bind", "/dev/null", str(entry)]
                    continue
                if entry.is_symlink():
                    # Recreated, not bound: a bind mounts the target under the link's name, beyond the
                    # workspace rule and the masks (measured: a link to a directory outside became writable,
                    # one to the sessions readable). Recreated, it resolves inside the sandbox.
                    args += ["--symlink", os.readlink(entry), str(entry)]
                    continue
                if not os.path.exists(entry):
                    continue
                writable = sandbox.mode == "workspace-write" and any(_within(entry, root) for root in roots)
                # -try: an entry deleted before bwrap mounts it is skipped, not a failed command (or probe).
                args += ["--bind-try" if writable else "--ro-bind-try", str(entry), str(entry)]
                back.append(entry)
            args += ["--remount-ro", str(secrets)]
        for store in dict.fromkeys(Path(os.path.realpath(s)) for s in raw_stores):
            # Gone with the tmpfs already (local.env -> prod.env): no place left to mount over, and bwrap would
            # refuse every command.
            gone = hidden_by_tmpfs and _within(store, secrets) and not any(_within(store, entry) for entry in back)
            if is_a(stat.S_IFREG, store) and shown(store) and not gone:
                args += ["--ro-bind", "/dev/null", str(store)]
        for folder in dict.fromkeys(folders):
            if is_a(stat.S_IFDIR, folder) and shown(folder):
                args += ["--tmpfs", str(folder), "--remount-ro", str(folder)]
        return args


#: Where the kernel lists the mounts this process sees.
_MOUNTINFO = Path("/proc/self/mountinfo")


def _hidden_places() -> tuple[Path, tuple[Path, ...], tuple[Path, ...]]:
    """The private places (``sandbox_core._private_places``) and every other path the file system shows them under:
    a data directory bound in from another disk keeps its path there, which no mask of the bound one reaches."""
    secrets, stores, folders = sandbox_core._private_places()
    return secrets, (*stores, *_other_names(stores)), (*folders, *_other_names((secrets, *folders)))


def _other_names(places: Sequence[Path]) -> list[Path]:
    try:
        lines = _MOUNTINFO.read_text(encoding="utf-8", errors="surrogateescape").splitlines()
    except OSError:
        return []
    # (file system, the folder of it that is mounted, where), both without the last slash; the last one mounted first.
    # As text, not Path: a container host has a thousand of them, and this runs for every command.
    mounts = []
    for fields in (line.split(" ") for line in reversed(lines)):
        folder, point = (re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), field).rstrip("/") for field in fields[3:5])
        mounts.append((fields[2], folder, point))

    def below(path: str, folder: str) -> bool:
        return path == folder or path.startswith(folder + "/")

    def showing(path: str) -> tuple[str, str, str] | None:
        return max((m for m in mounts if below(path, m[2])), key=lambda m: len(m[2]), default=None)

    found = []
    for place in dict.fromkeys(Path(os.path.realpath(p)).as_posix() for p in places):
        own = showing(place)
        if own is None:
            continue
        inside = own[1] + place[len(own[2]):]
        for mount in mounts:
            if mount is not own and mount[0] == own[0] and below(inside, mount[1]):
                other = mount[2] + inside[len(mount[1]):]
                if showing(other) is mount:  # not covered by a later mount
                    found.append(Path(other))
    return found


#: The temp file of ``utils.io``'s atomic writer: ``.<name>.<8 hex>.tmp`` beside the file it replaces.
_WRITE_IN_PROGRESS = re.compile(r"^\..+\.[0-9a-f]{8}\.tmp$")


#: Where a bwrap is taken from: the distribution's place first, then the
#: administrator's. Never looked up on PATH -- under the shipped systemd unit
#: ``.venv/bin`` comes first there, and the checkout is the service user's, so
#: anything that may write the checkout could name its own "bwrap" and have
#: every command run unconfined while the sandbox reported "full". Ubuntu's
#: AppArmor profile, where it is loaded, grants user namespaces to
#: /usr/bin/bwrap by that path (the reason Codex prefers it, codex#14963).
_BWRAP_PLACES = ("/usr/bin/bwrap", "/usr/local/bin/bwrap")

#: "1": only programs whose AppArmor profile says so get user namespaces. Ubuntu 24.04 ships none for bwrap that is on.
_APPARMOR_USERNS = Path("/proc/sys/kernel/apparmor_restrict_unprivileged_userns")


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


def _is_out_of_the_question() -> bool:
    """Whether no command can be confined here, told without a try."""
    return not any(map(os.path.exists, _BWRAP_PLACES)) or bool(_wsl_interop())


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


def _apparmor_restricts() -> bool:
    try:
        return _APPARMOR_USERNS.read_text().strip() == "1"
    except OSError:
        return False


def _probe_bubblewrap() -> "_Bubblewrap | None":
    """Find a bwrap that confines -- presence is not enough, nor is running.

    In containers and on hosts with user namespaces disabled, bwrap installs
    fine and fails at exec time; and a stand-in that just runs the command
    would pass any probe that only asks whether ``true`` succeeds. So one run
    of the REAL wrap, in workspace-write: a file inside the workspace must
    appear, and one beside it, outside, must not -- like the Seatbelt probe.
    """
    from .process_sandbox import ProcessSandbox  # at run time: process_sandbox imports this module
    interop = _wsl_interop()
    if interop:
        return _unusable(interop)
    found = [place for place in _BWRAP_PLACES if os.path.exists(place)]
    if not found:
        return _unusable(f"bwrap is not installed (looked for {', '.join(_BWRAP_PLACES)}); install "
                         f"bubblewrap (apt install bubblewrap, dnf install bubblewrap) and restart ScarabHive")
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
                                   dir="/var/tmp" if os.path.isdir("/var/tmp") else None)  # noqa: S108 -- tempfile makes the name
    except OSError as exc:
        return _no_run("no scratch directory for the probe", exc)
    try:
        workspace = Path(scratch) / "workspace"
        try:
            workspace.mkdir()
        except OSError as exc:
            return _no_run("no scratch directory for the probe", exc)
        inside, outside = workspace / "inside", Path(scratch) / "escaped"
        confined = backend.wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=workspace),
            ("/bin/sh", "-c", ': > "$0"; : > "$1"', str(inside), str(outside)), None, os.environ)
        try:
            ran = subprocess.run(confined.argv, env=confined.env, capture_output=True, timeout=10)
        except (OSError, subprocess.SubprocessError) as exc:
            return _no_run(f"bwrap at {executable} does not start", exc)
        if os.path.lexists(outside):
            return _unusable(f"bwrap at {executable} runs but does not enforce: a "
                             f"write outside the workspace went through")
        if not inside.exists():
            # As root bwrap runs without root's privileges (--unshare-user): it cannot pass another user's
            # private folder to hide what lies in it.
            advice = ""
            if sandbox_git._is_root():
                advice = (". The server runs as root: its commands then go without root's privileges, "
                          "which needs bubblewrap 0.8 and an installation that does not lie in another user's private "
                          "folder; better run the server as the user it belongs to")
            elif _apparmor_restricts():
                advice = (". AppArmor keeps user namespaces from bwrap here (Ubuntu from 24.04): load its profile as "
                          "INSTALLATION.md says and restart ScarabHive")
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
