"""Process sandbox: the git rules -- which .git a workspace may write, and which stays read-only."""
from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from .sandbox_core import SandboxUnavailable, _within, looked_at

if TYPE_CHECKING:  # process_sandbox imports this module
    from .process_sandbox import ProcessSandbox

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
    from agent_system.utils.path_sandbox import is_link  # lazily: it reads the configuration
    git = root / ".git"
    if is_link(git):  # on Windows a junction too, which a command may make
        raise SandboxUnavailable(
            f"{git} is a link (to {os.readlink(git)}), which a command could replace by a repository of its own; "
            f"refusing to run the command. Move the folder it leads to here in its place, or remove it. (Except on "
            f"macOS a file holding 'gitdir: <folder>' will do too: git reads it the same way.)")
    kind = looked_at(git)
    if kind == stat.S_IFDIR:
        if os.path.lexists(git / "commondir"):
            raise SandboxUnavailable(
                f"{git / 'commondir'} sends git to another directory for its config and hooks, which a command may "
                f"have prepared; refusing to run the command. Look where it points, and remove it.")
        return git
    if kind != stat.S_IFREG:  # none -- or a pipe, where open would wait for ever (a command may make one)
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
    same = os.path.normcase  # a drive letter in either case names the same folder
    if same(target) != same(written) or same(target) == same(top) or os.path.lexists(target / "commondir"):
        raise SandboxUnavailable(
            f"{git} names {written}, inside the workspace but behind a link or as a worktree of another repository "
            f"there, where a command could change what git runs; refusing to run the command. Choose a workspace "
            f"whose .git is a folder.")
    return target if looked_at(target) == stat.S_IFDIR else None


def _is_git_directory(folder: Path) -> bool:
    """Whether *folder* is a git directory, or lies in one: by its name, or by what it holds. (A checkout may be
    called ``x.git`` too.)"""
    return (any(part.lower() == ".git" for part in folder.parts)
            or (folder.name.lower().endswith(".git") and not os.path.lexists(folder / ".git"))
            or ((folder / "HEAD").is_file()
                and ((folder / "objects").is_dir() or os.path.lexists(folder / "commondir"))))


def _repository(root: Path) -> Path | None:
    """The git directory git would find from *root*: up the parents, over a gitfile, and for a linked worktree the
    repository's, which holds the objects (``commondir``)."""
    for folder in (root, *root.parents):
        dot_git = folder / ".git"
        if dot_git.is_dir():
            return Path(os.path.realpath(dot_git))
        if dot_git.is_file():
            named = dot_git.read_bytes()[:4096].removeprefix(b"gitdir: ").rstrip(b"\r\n")
            git = Path(os.path.realpath(folder / os.fsdecode(named)))
            if (git / "commondir").is_file():
                git = Path(os.path.realpath(git / (git / "commondir").read_text(encoding="utf-8").strip()))
            return git
    return None


def _git_access(sandbox: "ProcessSandbox") -> str:
    """What a command may do with the workspace's repository: ``held`` (commit, but not change what git runs),
    ``open`` (all of it: the repository lies deeper in a writable root, where nothing protects it), ``read``, or
    ``none`` (under readable_roots, not visible). A lock of a root's .git holds unless a root named inside it
    lifts it."""
    default = "held" if sandbox.git_writable else "read"
    try:
        git = _repository(sandbox.workspace_root)
        if git is None:
            return default
        if sandbox.readable_roots is not None and not any(
                _within(git, folder) for folder in (*sandbox.writable, sandbox.workspace_root, *sandbox.readable_roots)):
            return "none"
        opened = [folder for folder in sandbox.writable if _within(git, folder)]
        locks = [lock for folder in sandbox.writable if (lock := _git_directory(folder)) is not None and _within(git, lock)]
        if not opened or (not sandbox.git_writable and not all(
                any(_within(folder, lock) for folder in opened) for lock in locks)):
            return "read"
        return "held" if git in locks or git in sandbox.git_directories else "open"
    except (SandboxUnavailable, OSError, ValueError):
        return default  # the command is refused, with the reason


def _git_binds(root: Path, git_writable: bool, is_git: bool = False,
               locks: Sequence[Path] = ()) -> tuple[Path | None, list[str]]:
    """The git directory of a writable folder (``_git_directory``) and bubblewrap's binds for it. What cannot be
    read there refuses the command: it cannot be held either. A folder that is a git directory itself (*is_git*:
    ``main/.git``, a bare repository) was opened by name, over the lock of a root above it (*locks*: the git
    directories of those): what in it runs code stays read-only."""
    dot_git = root / ".git"
    binds: list[str] = []
    try:
        git = _git_directory(root)
        if is_git:  # whatever .git a command made in it
            if os.path.lexists(root / "commondir"):
                raise SandboxUnavailable(
                    f"{root / 'commondir'} sends git to another directory for its config and hooks, and a command that "
                    f"may write {root} could turn it; refusing to run the command. For a worktree, list the .git of "
                    f"its repository instead.")
            if any(_within(root, lock) for lock in locks):  # only there: elsewhere it would cover a lock inside it
                binds += ["--bind", str(root), str(root)]
            for path in _held_in_place(root):
                binds += ["--ro-bind", str(path), str(path)]
        if git is not None:
            binds += ["--bind" if git_writable else "--ro-bind", str(git), str(git)]
            for path in _held_in_place(git) if git_writable else ():
                binds += ["--ro-bind", str(path), str(path)]
        if git != dot_git and looked_at(dot_git):
            # A gitfile names the git directory: re-pointing it is the same escape as rewriting a config.
            binds += ["--ro-bind", str(dot_git), str(dot_git)]
    except (OSError, ValueError) as exc:  # ValueError: a NUL in the name
        raise SandboxUnavailable(f"{dot_git} cannot be read ({exc}); refusing to run the command.") from exc
    return git, binds


def _held_in_place(git: Path) -> list[Path]:
    """``_git_protected``, refused where one is a link: a mount holds what it leads to, a command could replace it."""
    from agent_system.utils.path_sandbox import is_link  # lazily: it reads the configuration
    found = _git_protected(git)
    for path in found:
        if is_link(path):
            raise SandboxUnavailable(
                f"{path} is a link (to {os.readlink(path)}), which a command that may write the repository could turn "
                f"to hooks or a config of its own; refusing to run the command. Put the real file or folder there, "
                f"name the folder with core.hooksPath, or remove git_writable.")
    return found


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
    from agent_system.utils.path_sandbox import is_link  # lazily: it reads the configuration
    found = [git / name for name in _GIT_EXECUTABLE_METADATA
             if (git / name).is_symlink() or looked_at(git / name)]
    worktrees = git / "worktrees"
    if not is_link(worktrees) and looked_at(worktrees) == stat.S_IFDIR:
        found += [w / "config.worktree" for w in sorted(worktrees.iterdir())
                  if looked_at(w / "config.worktree")]
    pending = [git / "modules"]
    while pending:
        current = pending.pop()
        if is_link(current) or looked_at(current) != stat.S_IFDIR:
            continue
        for child in sorted(current.iterdir()):
            if is_link(child) or looked_at(child) != stat.S_IFDIR:
                continue
            if looked_at(child / "HEAD"):  # a submodule's git directory
                found += [child / name for name in _GIT_EXECUTABLE_METADATA
                          if looked_at(child / name)]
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
    return [arg for directory in sorted(between, key=lambda p: (len(p.parts), str(p))) if os.path.isdir(directory)
            for arg in ("--bind", str(directory), str(directory))]
