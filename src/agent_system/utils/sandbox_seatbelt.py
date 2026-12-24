"""Process sandbox, macOS backend: sandbox-exec with a Seatbelt profile, and its probe."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from . import sandbox_core
from .sandbox_core import (
    ConfinedCommand,
    Enforcement,
    SandboxUnavailable,
    _first_line,
    _no_run,
    _refuse_a_private_workspace,
    _split_environment,
    _unusable,
)
from .sandbox_git import _git_binds

if TYPE_CHECKING:  # process_sandbox imports this module
    from .process_sandbox import ProcessSandbox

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
#: read-only, for a workspace inside the temp directory the head opens
_SEATBELT_READ_ONLY = r"""(deny file-write* (subpath (param "WORKSPACE_ROOT")))
"""
_SEATBELT_GIT_LOCKED = r"""(deny file-write* (subpath (param "WORKSPACE_GIT")))
"""
_SEATBELT_GIT_WRITABLE = r"""(deny file-write*
    (literal (param "WORKSPACE_GIT"))
    (require-all
        (subpath (param "WORKSPACE_GIT"))
        (regex #"/\.git/(modules/.+/|worktrees/[^/]+/)?(hooks|config|config\.worktree)(/|$)")
        (require-not (regex #"/\.git/modules/.+/refs/(heads|remotes|tags)/")))
    (regex #"/\.git/(modules/.+/)?commondir$"))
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


def unsupported_settings(sandbox: "ProcessSandbox") -> list[str]:
    """What this backend cannot hold yet, for the refusal and for the text the model reads. Codex's list of readable
    folders rests on a deny-default profile and a list of system services this one does not have; that and the
    network are untried without a Mac, so refused rather than left open."""
    found = [name for name, used in (("readable_roots", sandbox.readable_roots is not None),
                                     ("network_access: false", not sandbox.network_access)) if used]
    for folder in dict.fromkeys(sandbox.writable):
        try:
            git, _ = _git_binds(folder, sandbox.git_writable)
        except SandboxUnavailable:  # refused with a reason of its own
            continue
        if git not in (None, folder / ".git") or folder in sandbox.git_directories:
            found.append(f"protecting {folder}, which is a git directory or names one inside it")
    return found


class _Seatbelt:
    """macOS confinement via ``sandbox-exec`` and a generated SBPL profile.

    Mirrors ``sandbox_bwrap._Bubblewrap`` rule for rule, as far as Seatbelt can:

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
      in ``.git/modules`` or a worktree's in ``.git/worktrees``; nor a
      ``commondir``, which would send git elsewhere for both (that rule has
      not run on macOS either). Measured:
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
             cwd: Path | str | None, env: Mapping[str, str]) -> ConfinedCommand:
        if unsupported := unsupported_settings(sandbox):
            raise SandboxUnavailable(f"{' and '.join(unsupported)}: not supported on macOS yet; refusing to run the "
                                     f"command without it. Change the setting, or run the consumer on Linux.")
        profile = _SEATBELT_HEAD
        params = ["-D", f"TEMP_DIR={self.temp_dir}"]
        if sandbox.mode == "read-only":
            root = _kernel_path(sandbox.workspace_root)
            if Path(self.temp_dir.lower()) in Path(root.lower()).parents:
                profile += _SEATBELT_READ_ONLY
                params += ["-D", f"WORKSPACE_ROOT={root}"]
        if sandbox.mode == "workspace-write":
            allow, deny = "", ""
            for i, folder in enumerate(dict.fromkeys(sandbox.writable)):
                root = _kernel_path(folder)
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
                _git_binds(folder, sandbox.git_writable)  # refuses what it cannot protect, a linked .git say
                # The templates once per folder, under parameter names of its own; every .git rule after every allow.
                names = [("WORKSPACE_ROOT", f"WORKSPACE_ROOT_{i}"), ("WORKSPACE_GIT", f"WORKSPACE_GIT_{i}")] if i else []
                rules = (_SEATBELT_WORKSPACE, _SEATBELT_GIT_WRITABLE if sandbox.git_writable else _SEATBELT_GIT_LOCKED)
                for old, new in names:
                    rules = (rules[0].replace(old, new), rules[1].replace(old, new))
                allow, deny = allow + rules[0], deny + rules[1]
                params += ["-D", f"WORKSPACE_ROOT{f'_{i}' if i else ''}={root}",
                           "-D", f"WORKSPACE_GIT{f'_{i}' if i else ''}={os.path.join(root, '.git')}"]
            # A root inside another, and the folders between: renamed, they would carry it past its rules. The
            # template's own rule for the inner root does not hold there, the outer one's allow comes after it.
            roots = [Path(_kernel_path(folder)) for folder in dict.fromkeys(sandbox.writable)]
            between = sorted({str(p) for r in roots for p in (r, *r.parents) if any(o in p.parents for o in roots)})
            for i, directory in enumerate(between):
                params += ["-D", f"BETWEEN_{i}={directory}"]
                deny += f'(deny file-write-unlink (literal (param "BETWEEN_{i}")))\n'
            profile += allow + deny
        privacy, private_params = _seatbelt_privacy(sandbox)
        profile += privacy + _SEATBELT_TAIL
        params += private_params
        # sandbox-exec itself starts outside the sandbox: what the caller chose for the command is set inside, by env.
        outside, inside = _split_environment(env)
        if inside:
            argv = ("/usr/bin/env", "--", *(f"{name}={value}" for name, value in inside.items()), *argv)
        wrapped = [self.executable, "-p", profile, *params, "--", *argv]
        return ConfinedCommand(argv=tuple(wrapped), env=outside, enforcement=self.enforcement,
                               backend=self.name)


def _seatbelt_privacy(sandbox: "ProcessSandbox") -> tuple[str, list[str]]:
    """The private places denied for reading and writing, by path -- so a user store companion
    created after the spawn is covered too, unlike under bubblewrap. Last in the profile but the tail, so the
    workspace's allow does not win over them. Text built from indices only; every path is a parameter. Paths
    folded by case, as Seatbelt compares them, can only deny more. Not yet run on macOS (no Mac at hand,
    2026-12-15): a rule that does not compile fails the probe, so the backend refuses commands rather than
    run them unconfined."""
    secrets, stores, folders = sandbox_core._private_places()
    for root in (sandbox.workspace_root, *sandbox.writable_roots):
        _refuse_a_private_workspace(Path(_kernel_path(root)), Path(_kernel_path(secrets)),
                                    [Path(_kernel_path(folder)) for folder in folders])
    params = ["-D", f"SECRETS_DIR={_kernel_path(secrets)}"]
    # path_sandbox.credential_name (and .environment, which this kind of regex cannot leave out), on the last part of
    # the path: a folder above may be called .envs
    rules = ['    (require-all (subpath (param "SECRETS_DIR")) (regex #"\\.env[^/]*$")\n'
             '        (require-not (regex #"\\.(example|sample|template|dist)$")))']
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
    from .process_sandbox import ProcessSandbox  # at run time: process_sandbox imports this module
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
        return _no_run("no scratch directory for the probe", exc)
    try:
        # A workspace of its own: any command may leave a .git in the temp directory itself, which would be refused.
        workspace = tempfile.mkdtemp(prefix="scarabhive-sandbox-probe-", dir=temp_dir)
    except OSError as exc:
        shutil.rmtree(scratch, ignore_errors=True)
        return _no_run("no scratch directory for the probe", exc)
    try:
        target = os.path.join(scratch, "escaped")
        # The REAL profile, in workspace-write so every part of it compiles:
        # /dev/null must go through, a file outside the temp directory and
        # the workspace must not.
        confined = backend.wrap(
            ProcessSandbox(mode="workspace-write", workspace_root=Path(workspace)),
            ("/bin/sh", "-c", ': > /dev/null && echo WROTE; : > "$0" && echo ESCAPED',
             target), None, os.environ)
        try:
            ran = subprocess.run(confined.argv, env=confined.env, capture_output=True, timeout=10)
        except (OSError, subprocess.SubprocessError) as exc:
            return _no_run(f"{_SANDBOX_EXEC} does not start", exc)
        if os.path.lexists(target) or b"ESCAPED" in ran.stdout:
            return _unusable(f"{_SANDBOX_EXEC} runs but does not enforce: a write "
                             f"outside the workspace went through")
        if b"WROTE" not in ran.stdout:
            return _unusable(f"{_SANDBOX_EXEC} failed its probe (exit "
                             f"{ran.returncode}): {_first_line(ran.stderr)}")
        return backend
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.rmtree(workspace, ignore_errors=True)


def _probe_scratch_parent() -> str:
    """Where the probe tries its forbidden write: the user's cache directory.

    It must lie outside everything the profile opens -- the user temp
    directory above all -- and belong to the user alone.
    """
    return os.confstr(_CS_DARWIN_USER_CACHE_DIR)
