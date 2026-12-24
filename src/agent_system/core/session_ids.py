"""What a session id and a user id may be, and where a user's sessions are.

Pure rules, no state. Here, and not in ``services/``, because layers below the
services need them too: session presence, the agent's result helpers and tool
sessions.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional

#: The longest a session id may be: the file names made of it stay within what a file system takes.
MAX_SESSION_ID = 128

#: The characters of a session id -- it becomes a file name (``<id>.json``, ``<id>.lock``,
#: ``.subs.<id>.index.json``). The whole rule is ``is_session_id``; this is for a route that names a pattern.
SESSION_ID_PATTERN = re.compile(rf"^[a-zA-Z0-9_-]{{1,{MAX_SESSION_ID}}}$")

#: A session under this prefix lives for one call, and SessionService never writes it: a stateless run
#: (``collect_final_result`` without a session id) leaves nothing behind. Only the parent record the sub-agent
#: manager creates when such a run starts sub-agents reaches the disk, with their sessions below it.
EPHEMERAL_SESSION_PREFIX = "ephemeral-"


def is_ephemeral_session(session_id: Optional[str]) -> bool:
    return bool(session_id) and str(session_id).startswith(EPHEMERAL_SESSION_PREFIX)


def sanitize_user_id(user_id: str) -> str:
    """The user id as the name of a directory: nothing in it leads out of the one above."""
    return user_id.replace('..', '_').replace('/', '_').replace('\\', '_')


def is_session_id(value: Any) -> bool:
    """Whether a session can have this id. Not ``index``, in any case: its file would be the user's session index."""
    return isinstance(value, str) and SESSION_ID_PATTERN.fullmatch(value) is not None and value.casefold() != "index"


def validate_session_id(session_id: str) -> str:
    """The id as it came; ValueError if it is none (``is_session_id``)."""
    if not is_session_id(session_id):
        raise ValueError(f"Invalid session ID format: {session_id!r}")
    return session_id


def user_dir_of(root: Path, user_id: str) -> Path:
    """A user's directory under ``root``: the session store, or the archive next to it."""
    return root / sanitize_user_id(user_id)
