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

#: Absolute, never looked up on PATH: a ``sandbox-exec`` earlier there could be anything, and SIP protects this one.
_SANDBOX_EXEC = "/usr/bin/sandbox-exec"


#: ``_CS_DARWIN_USER_TEMP_DIR`` and ``..._CACHE_DIR`` from <unistd.h>;
#: ``os.confstr_names`` lacks both.
_CS_DARWIN_USER_TEMP_DIR = 65537
_CS_DARWIN_USER_CACHE_DIR = 65538


#: ``_PC_CASE_SENSITIVE`` from <sys/unistd.h>; ``os.pathconf_names`` lacks it.
_PC_CASE_SENSITIVE = 11


#: MAXPATHLEN on Darwin, the buffer ``F_GETPATH`` fills.
_MAXPATHLEN = 1024


# The profile is constant text. Every path reaches it as a parameter (``-D NAME=value``, read with ``(param "NAME")``):
# spliced in, a workspace named ``x")) (allow file-write* (subpath "/")) ...`` would rewrite the profile.
#
# Among rules with a filter the last match wins; a rule without one only sets the default for its operation. So the
# specific denials come last.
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
    """What this backend cannot hold yet, for the refusal and for the text the model reads. Readable folders need a
    deny-default profile with a list of system services, which this one does not have."""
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
    """macOS confinement via ``sandbox-exec`` and a generated SBPL profile: what bubblewrap does, as far as Seatbelt
    can, and denials for the channels Linux does not have (preferences, LaunchServices, AppleEvents, signals to other
    processes). Partial: the temp directory that stays writable is the user's own, shared with the user's other
    processes. Why each rule is there and what differs from bubblewrap: docs/_arch_process_sandbox.md.

    ``cwd`` is not part of the argv: sandbox-exec starts the command where it was started itself, so the caller's spawn
    ``cwd`` carries over.
    """

    name = "seatbelt"
    enforcement: Enforcement = "partial"

    def __init__(self, executable: str, temp_dir: str) -> None:
        self.executable = executable
        # In the kernel's spelling, and checked against case sensitivity: by the probe.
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
    """The private places denied for reading and writing, by path -- so a user store companion created after the spawn
    is covered too, unlike under bubblewrap. Last in the profile but the tail, so the workspace's allow does not win
    over them. The text is built from indices only; every path is a parameter."""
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
    # A rule by path holds only while the path does: renaming config/ or data/ (or any directory or symlink above)
    # would carry the files out from under it (``mv config c2; cat c2/local.env``). So those directories and any
    # symlink leading to a private place may not be renamed, removed or changed; creating files in them stays allowed.
    from .path_sandbox import links_on

    anchors = [_kernel_path(secrets), *(_kernel_path(store.parent) for store in stores),
               *(_kernel_path(f) for f in folders)]
    for place in (secrets, *stores, *folders):
        for link in links_on(place):
            anchors.append(os.path.join(_kernel_path(link.parent), link.name))
    above = dict.fromkeys(str(p) for anchor in anchors for p in (Path(anchor), *Path(anchor).parents))
    fixed = []
    for i, directory in enumerate(above):
        params += ["-D", f"PRIVATE_ANCESTOR_{i}={directory}"]
        fixed.append(f'    (literal (param "PRIVATE_ANCESTOR_{i}"))')
    return ("(deny file-read* file-write*\n" + "\n".join(rules) + ")\n"
            + "(deny file-write*\n" + "\n".join(fixed) + ")\n"), params


def _kernel_path(path: Path | str) -> str:
    """The spelling Seatbelt compares against: the kernel's path of the vnode, ``/private/tmp/x`` for ``/tmp/x`` and for
    ``/System/Volumes/Data/private/tmp/x``. A rule with another spelling never matches. ``realpath`` resolves symlinks
    but not firmlinks; ``F_GETPATH`` asks the kernel. A path that does not exist yet keeps its missing tail below the
    deepest ancestor that does."""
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
    """The nearest directory above ``path`` that tells names apart by case, or None.

    Seatbelt folds case also on a case-sensitive volume: with the workspace ``.../ws`` a sibling ``.../WS`` would be
    writable. Only a directory above ``path`` on such a volume can hold a case variant beside the original. One that
    cannot answer counts as one.
    """
    for ancestor in Path(path).parents:
        if not ancestor.exists():  # the deepest one that does decides
            continue
        try:
            if os.pathconf(ancestor, _PC_CASE_SENSITIVE) != 0:
                return str(ancestor)
        except (OSError, ValueError):
            return str(ancestor)
    return None


def _probe_seatbelt() -> "_Seatbelt | None":
    """Find a sandbox-exec that confines. It is deprecated, so it may one day start the command without applying
    anything, and it fails at exec time when this process is already sandboxed. So one run of the real profile, in
    workspace-write so that every part of it compiles: a write to /dev/null must go through, and a file in a throwaway
    directory outside everything it opens must not appear."""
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
    """Where the probe tries its forbidden write: the user's cache directory, which lies outside everything the profile
    opens and belongs to the user alone."""
    return os.confstr(_CS_DARWIN_USER_CACHE_DIR)
