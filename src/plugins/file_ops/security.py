"""Path validation for file operations.

The containment rules themselves live in
:mod:`agent_system.utils.path_sandbox` — one resolution point shared with the
other plugins that take a path from LLM arguments. This module keeps the
plugin-facing shape: ``SecurityError``, ``validate_path(path, must_exist)``,
and the ``must_exist`` contract that turns a missing file into
``FileNotFoundError`` rather than a security refusal.

Two lexical rules were dropped when the containment moved: paths containing
``..`` or ``~`` are no longer rejected on sight. Both are ineffective AFTER
canonicalization — ``a/../../etc/passwd`` resolves outside and is refused by
containment, ``a/../a/x`` resolves inside and IS the file that was named — so
the extra rules only rejected harmless paths. The escape tests keep passing
because they escape; see ``path_sandbox`` for why canonicalization must come
before any lexical judgement.

**Known gap — read_only lives in two places.** ``PathSandbox`` carries a
``read_only`` mode, but this plugin does NOT pass it: the server keeps
enforcing its own flag per operation (``tools_write.py``). That is deliberate for
now. The server's check also covers operations that never resolve a path
through here, and routing it into the sandbox would mean deciding read-vs-write
at each of the eleven ``validate_path`` call sites — a bigger change than
moving the boundary, and one that belongs with the terminal work rather than
smuggled in beside it. Until then: the VOCABULARY is shared, the enforcement
for this plugin is not.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Iterable, List, Optional

from agent_system.utils.path_sandbox import PathSandbox, PathSandboxDenied, is_link

logger = logging.getLogger(__name__)


class SecurityError(PathSandboxDenied):
    """Raised when a security violation is detected.

    Subclass rather than alias: every catch site in this plugin reports
    ``error_type: "SecurityError"`` to the model, and that string is part of
    the model-facing contract.
    """


def _same_name(name: str, wanted: str) -> bool:
    """Whether writing *name* may make the entry *wanted*: as a Windows or case-insensitive disk stores it (macOS,
    WSL's /mnt, casefolded ext4 -- measured: REFS completed a repository there). On a case-sensitive disk this
    refuses a stray ``Refs`` beside HEAD and objects too."""
    return _as_stored(name) == wanted.casefold()


def _as_stored(name: str) -> str:
    """*name* as a Windows file system stores it, case folded: trailing dots and spaces dropped, a colon starting a
    stream (``.git.``, ``.git `` and ``.git::$INDEX_ALLOCATION`` all are ``.git`` -- git's own ``is_ntfs_dotgit``).
    Applied everywhere: elsewhere it only refuses a few more names."""
    return name.split(":", 1)[0].rstrip(". ").casefold()


def repository_place(path: Path) -> Path:
    """The folder that a write of *path* may make a git repository of (_completed_repository), else *path* itself.
    Writes of its parts have to be judged one after another: side by side, each finds the others missing."""
    for folder in reversed((path, *path.parents)):
        if folder.name and _as_stored(folder.name) in ("head", "commondir", "objects", "refs"):
            return folder.parent
    return path


#: Git Bash writes a Windows drive as its letter: `/e/Projects/x` is E:\Projects\x.
_GIT_BASH_DRIVE = re.compile(r"^/([a-zA-Z])(/.*)?$")


def from_git_bash(path: str) -> str:
    """On Windows, `/e/...` as the drive path it stands for; any other path as given.

    The coder's shell is Git Bash: every `pwd` and error message hands the model
    paths of that form, and the sandbox read them as a folder `e` on the root
    of the current drive -- outside every allowed directory.
    """
    if os.name != "nt" or not isinstance(path, str):
        return path
    match = _GIT_BASH_DRIVE.match(path)
    if match is None:
        return path
    return f"{match.group(1).upper()}:{match.group(2) or '/'}"


#: What no name on a Windows disk may hold; behind a colon starts another stream of the file before it.
_NOT_IN_A_WINDOWS_NAME = frozenset('<>"|?*:')


def unstorable(name: str) -> Optional[str]:
    """Why Windows cannot keep an entry called *name*, or None -- always None on another system.

    It does not refuse all of them: ``10:30 notes.md`` puts the text into a hidden stream of an empty file ``10``,
    and ``notes.`` becomes ``notes``."""
    if os.name != "nt":
        return None
    said = f"Windows cannot store the name {name!r}: "
    for char in name:
        if char in _NOT_IN_A_WINDOWS_NAME or ord(char) < 32:
            return f"{said}it holds {char!r}. Write another character there."
    if name[-1:] in (".", " ") and name not in (".", ".."):
        return f"{said}it ends in a {'dot' if name[-1] == '.' else 'space'}. Leave that out."
    # Which names are devices differs between versions (NUL on all, CON or AUX.log on Windows 10): asked of this one.
    if os.path.abspath("C:\\" + name).startswith("\\\\.\\"):
        return f"{said}it means a device. Choose another name."
    return None


def _unstorable_in(path: str) -> Optional[str]:
    """``unstorable`` of the first such part of *path*. A drive without a root ("C:notes.md", "1:30.md") is a name
    with a colon in it."""
    named = Path(path)
    parts = named.parts[1:] if named.root else path.replace("\\", "/").split("/")
    return next(filter(None, map(unstorable, parts)), None)


class PathValidator:
    """Validates and sanitizes file paths for secure file operations."""

    def __init__(self, allowed_dirs: List[str], base: Path | str | None = None,
                 data_base: Path | str | None = None, git_writable: bool = False,
                 beside: Iterable[str] = ()):
        """
        Args:
            allowed_dirs: directories allowed for file operations. Relative
                entries resolve against ``base``.
            base: what a relative path counts against. Defaults to the current
                working directory, which is what this plugin used before the
                shared sandbox existed.
            data_base: what a relative ``data/...`` counts against (PathSandbox);
                None means ``base``.
            git_writable: writes inside a ``.git`` directory are allowed. Off,
                they are refused: hooks, config and info/attributes there name
                commands git runs -- the next commit, status or checkout by a
                person or a plugin would run what the agent wrote.
            beside: directories allowed as well, but not in ``allowed_dirs``: a search without a folder does not
                walk them (the data directory of an installation that is allowed whole).
        """
        self._git_writable = git_writable
        self._sandbox = PathSandbox.from_config(
            [*allowed_dirs, *beside], base=base if base is not None else Path.cwd(), data_base=data_base)
        logger.info(
            "PathValidator initialized with %d allowed directories",
            len(self._sandbox.roots))
        self._listed = len(allowed_dirs)

    @property
    def allowed_dirs(self) -> List[Path]:
        """The resolved allow-list (kept for callers and tests that read it), without ``beside``."""
        return list(self._sandbox.roots[:self._listed])

    @property
    def roots(self) -> List[Path]:
        """Every directory a path may lie in, ``beside`` included."""
        return list(self._sandbox.roots)

    def validate_path(self, path: str, must_exist: bool = False, write: bool = False) -> Path:
        """
        Validate that a path is safe and within allowed directories.

        ``write``: the caller changes what the path names -- an imagined root
        before it is then refused, not read past (PathSandbox), and so is a
        name the disk cannot keep (``unstorable``).

        Returns:
            Resolved absolute Path object

        Raises:
            SecurityError: path is unsafe or outside allowed directories
            FileNotFoundError: ``must_exist`` and the path does not exist
        """
        path = from_git_bash(path)
        unkept = _unstorable_in(path) if write else None
        try:
            resolved = self._sandbox.resolve(path, write=write)
        except PathSandboxDenied as exc:
            raise SecurityError(f"{exc}. {unkept}" if unkept else str(exc)) from exc

        if write:
            self._refuse_git_metadata(path, resolved)
        if unkept:
            raise SecurityError(unkept)
        if must_exist and not resolved.exists():
            raise FileNotFoundError(f"Path does not exist: {path}")

        logger.debug("Path validated: %s -> %s", path, resolved)
        return resolved

    def validate_entry(self, path: str, must_exist: bool = True) -> Path:
        """The entry ``path`` names -- the link itself when it is a link.

        For delete, move and rename, and with ``must_exist`` off for where a
        move or rename lands: a link there is something, also one that leads
        nowhere. ``validate_path`` resolves, so a link
        stood for its target: deleting ``link.txt`` deleted the file it points
        to, a recursive delete of a directory link emptied the directory it
        points to, and a move or rename moved the target and left the link
        dangling. A link is judged by the folder it lies in, which must be
        inside; what it points to is not touched. Anything else is
        ``validate_path``.
        """
        path = from_git_bash(path)
        named = Path(path)
        if named.name not in ("", ".", ".."):
            try:
                folder = self.validate_path(str(named.parent), write=True)
            except SecurityError:
                folder = None  # judged below, like any other path
            if folder is not None:
                entry = folder / named.name
                if is_link(entry):
                    self._refuse_git_metadata(path, entry)
                    return entry
        return self.validate_path(path, must_exist=must_exist, write=True)

    def unresolved(self, path: str) -> Path:
        """*path* made absolute, links on the way not followed: an earlier call of the step may take one away."""
        return Path(os.path.abspath(self._sandbox.base / from_git_bash(path)))

    def _refuse_git_metadata(self, named: str, resolved: Path) -> None:
        """SecurityError, unless this instance is let in, when the write lands in git's own data: a ``.git`` (named
        or resolved, so a link into one counts too), or a folder it would complete into the shape git takes for a
        repository without that name -- a hook or config planted there runs on the next git inside."""
        if self._git_writable:
            return
        if any(_as_stored(part) == ".git" for part in (*Path(from_git_bash(named)).parts, *resolved.parts)):
            raise SecurityError(f"{named} is git's own data (.git): this instance does not write there, "
                                f"its hooks and config run commands. Use git itself for that.")
        folder = self._completed_repository(resolved)
        if folder is not None:
            raise SecurityError(f"{named} is in or completes {folder}, which git takes for a repository (HEAD "
                                f"with objects and refs, or with a commondir); its config runs commands: this "
                                f"instance does not write there.")

    @staticmethod
    def _completed_repository(resolved: Path) -> Path | None:
        """``resolved`` itself or the folder above it that is, or once ``resolved`` is written becomes, what git
        takes for a repository without the name .git -- by git's own test (``is_git_directory``): HEAD that is no
        folder, and ``commondir`` naming where objects and refs are, or objects and refs themselves (a bare
        repository; ``safe.bareRepository`` is "all" by default). ``resolved`` itself: deleting, moving or renaming
        such a folder is refused as for a .git. Every folder up to the top of the disk: one above the allowed root
        makes everything below it git's data (a run held to a subfolder of a bare repository). Asked by name, as
        git asks, so the file system's case rules are git's. None when there is none."""
        below: Path | None = None
        for folder in (resolved, *resolved.parents):
            present = {name for name in ("commondir", "objects", "refs")
                       if os.path.lexists(folder / name) or (below is not None and _same_name(below.name, name))}
            head = folder / "HEAD"
            # git takes a HEAD link by its text, not its target (validate_headref): one naming refs/... counts.
            has_head = ((Path(os.readlink(head)).as_posix().startswith("refs/") if os.path.islink(head)
                         else os.path.lexists(head) and not os.path.isdir(head))
                        or (below == resolved and _same_name(resolved.name, "HEAD")))
            if has_head and ("commondir" in present or {"objects", "refs"} <= present):
                return folder
            below = folder
        return None

    def describe_roots(self) -> str:
        """The allowed directories as a relative path names them (PathSandbox.describe_roots)."""
        return self._sandbox.describe_roots()

    def as_named(self, path: Any) -> str:
        """*path* as a tool call of this instance names it: relative to the base or as data/..., where one does
        (the form describe_roots gives the roots), else absolute. Relative to a root it would read from the base."""
        return self._sandbox._as_named(Path(os.path.abspath(path)))

    def is_allowed_directory(self, path: Path) -> bool:
        """Check if a path is one of the allowed directories itself."""
        return path.resolve() in self._sandbox.roots

    def get_relative_path(self, path: Path) -> str:
        """Get path relative to closest allowed directory."""
        return self._sandbox.relative(path.resolve())
