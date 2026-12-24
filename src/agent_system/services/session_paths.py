"""Where a user's sessions are: the rules that turn a user id and a session id into a path.

For all that name these files: the session store, its index and the session
archive's walk over a user directory. The id rules are in
``core/session_ids.py`` and can be imported from here too.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Optional

from ..core.session_ids import (  # noqa: F401 - for importers of this module
    SESSION_ID_PATTERN,
    is_session_id,
    sanitize_user_id,
    user_dir_of,
    validate_session_id,
)

logger = logging.getLogger(__name__)


def is_there(path: Path) -> bool:
    """Whether there is a file at ``path``. Raises OSError when that cannot be told, where ``Path.exists`` answers False
    (from Python 3.14 on): a session taken for a new one would be written over."""
    try:
        path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    return True


def session_files_anywhere(
    root: Path, session_id: str, *, skip_user: Optional[str] = None,
) -> Iterator[Path]:
    """The file of ``session_id`` in every user directory under ``root`` that has one.

    Lazy: a caller that stops at the first file looks at no further directory.
    ``skip_user`` leaves one directory out by its name. One that cannot be
    entered is left out too (a volume's lost+found): it must not keep everybody
    from starting a session. OSError for a file that is there and cannot be
    looked at.
    """
    for user_dir in root.iterdir():
        if user_dir.name == skip_user:
            continue
        session_file = user_dir / f"{session_id}.json"
        try:
            there = is_there(session_file)
        except OSError:
            if not _lists(user_dir, session_file.name):
                continue
            raise
        if there:
            yield session_file


def _lists(user_dir: Path, name: str) -> bool:
    """Whether a directory names the file (case aside, as some file systems find it); False when it cannot be listed."""
    try:
        return name.casefold() in map(str.casefold, os.listdir(user_dir))
    except OSError as exc:
        _warn_once(user_dir, exc.strerror)
        return False


@lru_cache(maxsize=None)
def _warn_once(user_dir: Path, reason: Optional[str]) -> None:
    logger.warning("Sessions in %s are not seen: %s", user_dir, reason)
