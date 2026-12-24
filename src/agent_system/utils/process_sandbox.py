"""Confinement for child processes — one vocabulary, swappable backends.

``PathSandbox`` governs paths WE resolve. This governs what a process we spawn
can reach, which is a different problem: once ``bash -c`` runs, no argument
check can bind it. ``terminal/security.py`` says so about itself — a pattern
list "can never contain what an agent is able to do: everything below is
reachable through ``sh -c``, a pipe, ``xargs`` or ``python -c``". That is
correct, and it leaves only two settings: the tool is granted or it is not.

This adds the third: granted AND confined. Not by inspecting the command —
by handing the kernel a process that cannot reach outside its workspace.

The contract, one line: ``confine(argv, env=...)`` returns the argv and the
environment to spawn INSTEAD of yours, wrapped so the process and everything it
spawns runs confined. When no
backend can enforce the requested mode it RAISES. It never returns the argv
unconfined — a sandbox that silently degrades is worse than none, because the
caller stops checking.

Modes describe file effects only. The network stays open unless
``network_access: false`` cuts it (Codex's setting of that name): a network
namespace of its own per command, loopback only, plus a seccomp filter that
refuses every socket family a network namespace does not separate (AF_VSOCK
reached the VM host through ``--unshare-net``, measured). Linux on x86_64 and
aarch64 so far; refused on macOS and Windows.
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
process then reads the system's own directories (``sandbox_bwrap._PLATFORM_READ_ROOTS``,
what a shell and its tools need to start), the workspace, and these roots --
nothing else. Not set, it reads everywhere as before. Linux only so far;
refused on macOS and Windows (``unsupported_settings`` of each backend).

Both confining modes leave the process what it needs to run at all: the
harmless devices (``/dev/null`` and friends, its terminal, pseudo-terminals it
opens itself) and a temp directory. Which temp directory differs per backend,
see ``sandbox_bwrap`` and ``sandbox_seatbelt``.

Backends, chosen by platform — never by configuration, so a config cannot ask
for a weaker one:

    Linux    bubblewrap (``bwrap``), enforcement "full"
    macOS    Seatbelt (``/usr/bin/sandbox-exec``), enforcement "partial"
    Windows  an account per project (windows_sandbox.py), enforcement "partial"; optional, and only after an
             administrator set it up (``agent-cli sandbox setup``) — before that a confining mode raises

What neither backend binds in general: a confined process may still ASK an
unconfined one to act for it — a tmux server, an ssh agent, an editor over its
socket (measured under Seatbelt: a unix socket outside the workspace
connects), systemd over D-Bus. That is IPC, and the vocabulary does not claim
it; the Seatbelt profile closes the macOS channels it can name (see ``sandbox_seatbelt``).
Nor does it bind an unconfined tool that writes into the workspace and
follows a symlink a confined process left there. One deferred channel both
backends do close: the ``.git`` of the workspace, whose hooks and config the
next unconfined ``git`` would run, is read-only as a whole, so a confined
command reads the repository and does not commit. ``git_writable: true`` opens
it for a consumer that has to commit; then only the hooks and config stay
read-only, in their place, and under bubblewrap that is no boundary: a
``.git/commondir`` a command writes sends the next git to a directory of the
command's own (measured). Repositories below the workspace root are not covered either way.
What the modes hold is the process and everything it spawns.

**The default** -- a ``sandbox:`` block that names no mode, or none at all --
is ``processes.sandbox`` in the master config (``default_mode``): ``auto``
confines in ``workspace-write`` on Linux with a working bubblewrap and on
Windows once it was set up, and elsewhere runs the command unconfined and says once,
in the log and in the Setup panel, what is missing. ``off`` runs unconfined
without saying so: the installation chose it. A mode a block names is never
downgraded: no backend, the command is refused. The default does not refuse,
because then ScarabHive would not run a command on Windows (where the sandbox is
something one sets up), in most containers (no user namespaces) or on macOS (Seatbelt is partial and
unmeasured, so it confines only when asked).

Layout: ``sandbox_core`` (the shared types, the private places, why no backend
is usable) ← ``sandbox_git`` (the ``.git`` rules) ← ``sandbox_bwrap`` and
``sandbox_seatbelt`` (one backend each, with its probe) ← this module
(``ProcessSandbox``, the defaults, the backend choice).

A caller builds its sandbox with ``ProcessSandbox.from_config`` (the constructor resolves and checks nothing), gives
``default`` the setting of the config it runs with, logs ``unconfined_because`` (``warn_once``), and spawns what
``confine`` returns: its argv with its environment, the same ``cwd``, in a process group of its own. ``confine`` may
probe the host and read files -- not on an event loop.

Policy travels with the call, not with the backend: two callers may confine
under different modes at the same instant, and an approved escalation is just
another call with a wider mode.
"""
from __future__ import annotations

import logging
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from . import sandbox_bwrap, sandbox_core, sandbox_git, sandbox_seatbelt
from .sandbox_bwrap import _Bubblewrap
from .sandbox_core import (
    SANDBOX_MODES,
    ConfinedCommand,
    Enforcement,
    ProbeDidNotRun,
    SandboxMode,
    SandboxUnavailable,
    _refuse_sandbox_owned,
    _unusable,
    _within,
)
from .sandbox_git import _git_access, _is_git_directory
from .sandbox_seatbelt import _Seatbelt

logger = logging.getLogger(__name__)


#: The keys a ``sandbox:`` block may hold; any other is a typo (``from_config``).
_CONFIG_KEYS = frozenset({"mode", "workspace_root", "writable_roots", "readable_roots", "network_access",
                          "git_writable"})


@dataclass(frozen=True)
class ProcessSandbox:
    """A mode plus the workspace it applies to."""

    mode: SandboxMode = "danger-full-access"
    workspace_root: Path = Path(".")
    #: Further folders a confined process may write (workspace-write), each treated as the workspace is.
    writable_roots: tuple[Path, ...] = ()
    #: Where a confined process may read besides the system and the workspace; None: everywhere.
    readable_roots: tuple[Path, ...] | None = None
    #: False: a confined process has no network (Linux; refused on macOS). True: as the host's.
    network_access: bool = True
    #: True: a confined process may write the workspace's .git, but for its hooks and config (commits work).
    git_writable: bool = False
    #: The folders above whose path as configured leads over a link: (as written, real path at the start).
    linked: tuple[tuple[str, str], ...] = ()
    #: The installation's data directory, where a folder above holds the whole installation (``data_dir_of``).
    data_dir: Path | None = None
    #: Those of the writable folders that are a git directory (or lie in one), as found at the start: a command may
    #: move what one is told by, HEAD or objects, and the next one would no longer keep its config (measured).
    git_directories: tuple[Path, ...] = ()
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
        alike. ``writable_roots`` ask for nothing: they widen what a confined
        command may do.

        Every folder is resolved here, once. A relative one of the two lists
        counts as in ``allowed_directories``: from the installation,
        ``data/...`` in the data directory, ``.`` is *base*. A relative
        ``workspace_root`` counts from *base*.
        """
        from agent_system.paths import PROJECT_ROOT, resolve_data_path
        from agent_system.utils.path_sandbox import (
            data_dir_of,  # lazily: they read the configuration
        )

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
        start = Path(base).absolute()
        linked: dict[str, str] = {}

        def resolved(written: Path) -> Path:
            real = Path(os.path.realpath(written))  # resolve() raises on a loop of links; _check_folders names it
            if str(real) != str(written):
                linked[str(written)] = str(real)
            return real

        def listed(key: str) -> tuple[Path, ...]:
            entries = cfg.get(key)
            if not isinstance(entries, (list, tuple)) or not all(
                    isinstance(entry, str) and entry.strip() for entry in entries):
                raise ValueError(f"{key} must be a list of folders, not {entries!r}")
            folders = []
            for entry in entries:
                written = start if Path(entry) == Path(".") else PROJECT_ROOT / resolve_data_path(entry)
                for path in (entry, os.path.realpath(written)):  # as written, and as resolved (a link to /proc)
                    _refuse_sandbox_owned(path, ValueError)
                folders.append(resolved(written))
            return tuple(dict.fromkeys(folders))

        readable = cfg.get("readable_roots")
        if readable is not None:
            if mode == "danger-full-access":
                raise ValueError(
                    "readable_roots needs a confining mode (read-only or "
                    "workspace-write); under danger-full-access it would hold nothing")
            readable = listed("readable_roots")
        if not network and mode == "danger-full-access":
            raise ValueError("network_access: false needs a confining mode (read-only or "
                             "workspace-write); under danger-full-access it would hold nothing")
        named = cfg.get("workspace_root")
        if named is not None and not (isinstance(named, str) and named.strip()):
            raise ValueError(f"workspace_root must be a folder, not {named!r} (an unset ${{VARIABLE}}?)")
        root = resolved(start / (named or "."))
        writable = listed("writable_roots") if cfg.get("writable_roots") is not None else ()
        if any(folder == Path(folder.anchor) for folder in writable):
            raise ValueError("writable_roots may not hold the root of the file system; list the folders in it")
        if writable and mode == "read-only":
            raise ValueError("writable_roots needs workspace-write; under read-only no folder is written")
        data_dir = data_dir_of((root, *writable, *(readable or ())))
        if data_dir is not None:
            if mode == "workspace-write" and data_dir_of((root, *writable)):
                writable += () if any(_within(data_dir, folder) for folder in (root, *writable)) else (data_dir,)
            elif readable is not None and not any(_within(data_dir, folder) for folder in (root, *readable)):
                readable += (data_dir,)
            name = str(PROJECT_ROOT / "data")  # not-the-data-dir: the name a link to it may go by
            if os.path.realpath(name) == str(data_dir) != name:
                linked.setdefault(name, str(data_dir))
        if mode == "workspace-write" and "mode" not in cfg and readable is None and network and sandbox_git._is_root():
            try:  # the default confines where it can; a mode that was asked for refuses instead (wrap)
                for folder in (root, *writable):
                    sandbox_git._refuse_a_foreign_workspace(folder)
            except SandboxUnavailable as exc:
                mode, unconfined_because = "danger-full-access", f"terminal commands run unconfined: {exc}"
        return cls(mode=mode, workspace_root=root, writable_roots=writable,
                   readable_roots=readable, network_access=network,
                   git_writable=git_writable, linked=tuple(linked.items()), data_dir=data_dir,
                   git_directories=tuple(f for f in dict.fromkeys((root, *writable)) if _is_git_directory(f)),
                   unconfined_because=unconfined_because)

    @property
    def confines(self) -> bool:
        """Whether this sandbox restricts anything at all."""
        return self.mode != "danger-full-access"

    @property
    def writable(self) -> tuple[Path, ...]:
        """The folders a confined process may write besides the temp directory."""
        return (self.workspace_root, *self.writable_roots) if self.mode == "workspace-write" else ()

    def _check_folders(self) -> None:
        """Before each command: every folder still is the one resolved at the start, and no command of this sandbox
        could have chosen it. A bind follows a link in its source, so a folder replaced by a link between two
        commands made the link's target writable (measured); and a link a command may turn decides what the next
        start resolves to -- but for the data directory of an installation these commands may write whole."""
        from agent_system.utils.path_sandbox import changeable_link, is_link

        if self.workspace_root.anchor and self.workspace_root == Path(self.workspace_root.anchor):
            raise SandboxUnavailable(
                f"the workspace is {self.workspace_root}, the whole file system; refusing to run the command. "
                f"Start in a project folder, or name one as the terminal's initial_cwd.")
        for folder in (*dict.fromkeys((self.workspace_root, *self.writable_roots, *(self.readable_roots or ()))),):
            if not os.path.lexists(folder):
                raise SandboxUnavailable(f"the folder {folder}, which the sandbox is to open, does not exist; "
                                         f"refusing to run the command. Create it, or remove it from the configuration.")
            now = os.path.realpath(folder)
            if now == str(folder) and is_link(folder):
                raise SandboxUnavailable(f"{folder} is a link that leads back to itself; refusing to run the command. "
                                         f"Remove the link, or configure the folder that is meant.")
            if now != str(folder):
                raise SandboxUnavailable(
                    f"{folder} was a folder when this terminal started and now leads to {now} over a link; refusing "
                    f"to run the command. Restore it, or configure the folder that is meant and restart.")
        # Readable only, the data directory is no exemption: a link turned to a folder in it opened that for writing.
        data_is_writable = self.data_dir is not None and any(_within(self.data_dir, f) for f in self.writable)
        for written, real in self.linked:
            if data_is_writable and self.data_dir is not None and _within(Path(real), self.data_dir):
                continue
            link = changeable_link(written, self.writable)
            if link is not None:
                raise SandboxUnavailable(
                    f"{written} leads over the link {link}, which lies where this terminal's commands may write: one "
                    f"of them could turn it elsewhere. Refusing to run the command. It leads to {real} now: if that is the "
                    f"folder you mean, configure that path.")

    def confine(self, argv: Sequence[str], *, cwd: Path | str | None = None,
                env: Mapping[str, str] | None = None) -> ConfinedCommand:
        """Return the argv and the environment to spawn instead of ``argv`` and *env* (None: this process's own).

        Raises:
            SandboxUnavailable: the mode requires enforcement and no backend
                on this host can provide it.
        """
        argv = tuple(argv)
        env = dict(os.environ if env is None else env)
        if not self.confines:
            return ConfinedCommand(argv=argv, env=env, enforcement="none", backend="none")

        try:
            backend = _select_backend()
        except ProbeDidNotRun as exc:
            raise SandboxUnavailable(f"whether this host can confine a command could not be checked ({exc}); refusing "
                                     f"to run it unconfined. The next command checks again.") from exc
        if backend is None:
            why = f" ({sandbox_core._backend_problem})" if sandbox_core._backend_problem else ""
            raise SandboxUnavailable(
                f'sandbox mode "{self.mode}" is requested but no sandbox backend '
                f"is usable on this host{why}; refusing to run the command "
                f"unconfined. Linux needs bubblewrap, macOS a working "
                f"/usr/bin/sandbox-exec, Windows `agent-cli sandbox setup` — otherwise "
                f"switch the consumer to danger-full-access.")
        if not self.network_access:
            problem = getattr(backend, "network_problem", lambda: "")()
            if problem:
                raise SandboxUnavailable(
                    f"network_access: false is set, but this host cannot cut the network: {problem}; "
                    f"refusing to run the command.")
        self._check_folders()
        confined = backend.wrap(self, argv, cwd, env)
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
        windows = _host() == "windows"
        denied = 'fail ("Read-only file system")' if enforcement == "full" else "fail with a permission error"
        temp = ("the temp directory (TEMP), which the project's commands share" if windows else
                "$TMPDIR, which is shared with the user's other programs (partial "
                "confinement)" if enforcement == "partial" else "a private /tmp, empty for every command")
        hidden = (" This installation's credential files, user store and session "
                  "stores are hidden from them.")
        if _host() != "macos":  # its processes are in no namespace and no job
            hidden += " What a command leaves running ends with it; run a server as a background command."
        writable = list(map(str, self.writable))
        if windows:
            from agent_system.utils.windows_sandbox import unsupported_settings, writable_folders
            writable = writable_folders(self)
            if refused := unsupported_settings(self):
                return (f"Commands are refused here: the Windows sandbox does not support "
                        f"{' and '.join(refused)} yet.")
            hidden += (" So is every other file directly in the installation's config folder and beside its user store. "
                       "They run as a Windows account of their own: the user's profile, registry and credentials are "
                       "not theirs, HOME is a folder of the sandbox.")
        if _host() == "macos" and (refused := sandbox_seatbelt.unsupported_settings(self)):
            return f"Commands are refused here: the macOS sandbox does not support {' and '.join(refused)} yet."
        if not self.network_access:
            hidden += (" They have no network access: each command has a loopback of its own, so a "
                       "server one command starts is unreachable from the next.")
        if self.readable_roots is not None:
            hidden += (" They can read only the system's directories, the workspace"
                       + "".join(f", {root}" for root in dict.fromkeys((*self.writable[1:], *self.readable_roots)))
                       + "; other paths do not exist for them.")
        if self.mode == "read-only":
            return (f"Commands run sandboxed (read-only): they cannot modify files "
                    f"except in {temp}; other writes {denied}.{hidden}")
        git = {"held": ", and so do writes to the git hooks and config of the workspace's repository.",
               "open": ".",
               "read": (", and so do writes to the .git of the workspace's repository (git reads there, but add, "
                        "commit, checkout and stash fail)."),
               "none": ". The .git of the workspace's repository does not exist for them: git does not work there.",
               }[_git_access(self)]
        return (f"Commands run sandboxed (workspace-write): they can modify files "
                f"only under {', '.join(writable)} and in {temp}; other writes "
                f"{denied}{git}{hidden}")


def expected_enforcement() -> "Enforcement | None":
    """The enforcement a confining mode gets on this host, without probing.

    By platform, like the backend choice itself, and None where a look tells
    that there is none. A backend that then fails its probe refuses every
    command -- it never runs one less confined than this says.
    """
    if _host() == "windows":
        return "partial" if _select_backend() is not None else None  # reads one file
    if _host() == "linux" and sandbox_bwrap._is_out_of_the_question():
        return None
    return {"macos": _Seatbelt.enforcement,
            "linux": _Bubblewrap.enforcement}.get(_host())


#: What ``processes.sandbox`` may say (``default_mode``).
DEFAULT_SETTINGS = ("auto", "off")


def configured_default(config_path: Path | str | None = None) -> str:
    """``processes.sandbox`` as the master config and config/local.yaml set it -- an include
    (a plugin's agents/*.yaml) cannot turn confinement off. ``auto`` where it is not set or the config
    does not read: the stricter of the two."""
    try:
        from agent_system.config.environment import environment_at_restart, expand_env
        from agent_system.config.layers import master_path, master_section
        path = master_path(str(config_path) if config_path else None)
        section = master_section(path, "processes")
        if "${" in str(section):
            section = expand_env(section, environ=environment_at_restart(str(path)))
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
    try:
        if host in ("linux", "windows") and _select_backend() is not None:
            return "workspace-write", ""
    except ProbeDidNotRun:  # each command asks again, and is refused as long as the check cannot run
        return "workspace-write", ""
    if host in ("linux", "windows"):
        missing = sandbox_core._backend_problem or "no sandbox backend"
    else:
        missing = ("macOS confines only on request (Seatbelt, partial): set sandbox: {mode: workspace-write} "
                   "on a terminal")
    return "danger-full-access", (f"terminal commands run unconfined: {missing}. Set processes.sandbox: off "
                                  f"in config/local.yaml to run them unconfined on purpose.")


_warned: set[str] = set()


def warn_once(message: str) -> None:
    """Log *message* once per process: every terminal instance builds its sandbox. On Windows no warning: the sandbox
    is something one sets up there, and most will not."""
    if message not in _warned:
        _warned.add(message)
        logger.log(logging.INFO if _host() == "windows" else logging.WARNING, "process sandbox: %s", message)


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
            "process sandbox: %s confines %s with PARTIAL enforcement -- see Confinement in the terminal's guide",
            confined.backend, mode)
    else:
        logger.info("process sandbox: %s confines %s, enforcement %s",
                    confined.backend, mode, confined.enforcement)


# ── selection ───────────────────────────────────────────────────────────

#: Cached backend selection. A probe spawns a process; doing that per command
#: would cost more than the command itself.
_backend_cache: object = ...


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
            _backend_cache = sandbox_seatbelt._probe_seatbelt()
        elif host == "windows":
            from agent_system.utils import windows_sandbox
            backend, why = windows_sandbox.probe()
            _backend_cache = backend or _unusable(why)
        else:
            _backend_cache = sandbox_bwrap._probe_bubblewrap()
        logger.info("process sandbox backend: %s",
                    getattr(_backend_cache, "name", "none available"))
    return _backend_cache


def reset_backend_cache() -> None:
    """Forget the probed backend. For tests: one installed later is taken at the next start, by terminals that are
    built then."""
    global _backend_cache
    _backend_cache = ...
    sandbox_core._backend_problem = ""
    _announced.clear()
