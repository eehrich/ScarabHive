"""The places a look (``snapshot``) keeps out of, and what it can tell of them without reading them.

Private places are not named even when a call changed them: no file tool reaches them, and the running
installation writes there itself.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

from agent_system.utils.path_sandbox import is_link, is_secret, might_be_private, private_folders


class Private:
    """The installation's private places (path_sandbox) and this plugin's own store: nothing in them is copied.
    The folders are read once, a look asks of every entry."""

    def __init__(self, store: Optional[Path] = None):
        own = () if store is None else (os.path.normcase(str(Path(store).resolve())),)
        self._folders = tuple(folder.rstrip(os.sep) for folder in (*private_folders(), *own))

    def holds(self, path: Path) -> bool:
        """``path`` as a walk or git names it: no link above its last component."""
        key = os.path.normcase(str(path))
        return (any(key == folder or key.startswith(folder + os.sep) for folder in self._folders)
                or (might_be_private(path.name) and is_secret(path)))


def is_git_dir(directory: Path) -> bool:
    """Whether ``directory`` is git's own data without the name .git (a bare repository), by git's own test."""
    def holds(name: str) -> bool:
        return os.path.lexists(directory / name)
    return holds("HEAD") and (holds("commondir") or (holds("objects") and holds("refs")))


def git_dir_stamp(directory: Path) -> Tuple[Tuple[str, int, int], ...]:
    """The mtimes and sizes of a git directory's own entries and of the folders below refs: a commit, a fetch
    or a moved branch changes one of them. The objects are not walked."""
    try:
        places = [directory, *(directory / name for name in os.listdir(directory))]
    except OSError:
        places = [directory]
    places += [Path(base) for base, _, _ in os.walk(directory / "refs")]
    stamps = []
    for place in places:
        try:
            info = os.lstat(place)
        except OSError:
            continue
        stamps.append((str(place), info.st_mtime_ns, info.st_size))
    return tuple(sorted(stamps))


class Ways:
    """What stands on the way to the paths git lists in one work tree; each folder is asked once."""

    def __init__(self, top: Path):
        self._links: Dict[Path, Optional[Path]] = {top: None}
        self._git_dirs: Dict[Path, Optional[Path]] = {top: None}

    def _first(self, directory: Path, test: Callable[[Path], bool],
               known: Dict[Path, Optional[Path]]) -> Optional[Path]:
        if directory not in known:
            known[directory] = self._first(directory.parent, test, known) or (directory if test(directory) else None)
        return known[directory]

    def link(self, path: Path) -> Optional[Path]:
        """The outermost link above ``path``: git for Windows goes through a junction as through a folder."""
        return self._first(path.parent, is_link, self._links)

    def git_dir(self, path: Path) -> Optional[Path]:
        """The outermost git directory (``is_git_dir``) above ``path``."""
        return self._first(path.parent, is_git_dir, self._git_dirs)
