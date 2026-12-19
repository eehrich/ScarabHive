"""Whose change a file shows: the agent's own writes, remembered per session, against what is on disk now."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from agent_system.llm.message_roles import ASSISTANT, opens_a_turn, role_of
from agent_system.utils.fields import field_of

from .index_records import content_digest

logger = logging.getLogger(__name__)


#: injected_by of the changed-files notice (on_pre_llm_call).
_NOTICE_BY = "file_ops"






#: Files of a moved or renamed folder whose content is remembered.
_OWN_TREE_FILES = 2000


#: A finding this much older than the mtime an own write left still counts
#: as that write's (file and wall clock may disagree a little, and FAT keeps
#: mtimes in 2-second steps); older, it is someone else's change the write
#: came after.
_OWN_CLOCK_SLACK = 2.0


@dataclass
class _NoticeState:
    """What the changed-files notice has told one session, and what its own
    writes left."""

    #: Findings up to here are told or the agent's own (None: not known yet).
    since: Optional[float] = None
    #: Findings above `since` already told (the journal may still receive
    #: older ones from another process, so `since` cannot simply move up).
    shown: Set[Tuple[float, str, str]] = field(default_factory=set)
    #: _key(path) -> (the path, the content digest and mtime this
    #: session's own write left there); digest None: its own write removed it
    #: (a file, or a folder and all in it).
    own: Dict[str, "_Own"] = field(default_factory=dict)


def _key(path: Any) -> str:
    """How own records and journal paths meet: the real path, in the case
    the platform compares (a write resolves a symlink, the walk does not)."""
    return os.path.normcase(os.path.realpath(path))


def _file_digest(path: Path) -> Optional[str]:
    """The index's content digest of the file at *path*; None when it cannot be read."""
    try:
        return content_digest(path.read_text(encoding="utf-8", errors="ignore"))
    except OSError:
        return None


#: (path as written, content digest or None when removed, st_mtime_ns or None)
_Own = Tuple[str, Optional[str], Optional[int]]


def _own_record(path: Path, removed: bool = False) -> _Own:
    if removed:
        return (str(path), None, None)
    try:
        mtime = os.stat(path).st_mtime_ns
    except OSError:
        mtime = None
    return (str(path), _file_digest(path), mtime)


def _is_own(entry: Tuple[float, str, str], own: Dict[str, _Own]) -> bool:
    """Whether a journal entry is accounted for by the session's own writes.

    An added or changed path the session wrote is -- by name here; by content
    in _own_divergence, which reports it again if the file no longer holds
    what the write left (an own write and the user's edit before the next
    pass are ONE finding, and the user's content makes it news). A removal is
    the session's own when its write removed that path or a folder above it
    and the path is still gone.
    """
    found, kind, path = entry
    key = _key(path)
    if kind == "removed":
        if os.path.lexists(path):
            return False
        return any(record[1] is None and (key == gone or key.startswith(gone + os.sep))
                   for gone, record in own.items())
    # Whether the file still holds what the write left is _own_divergence's
    # question, asked for every record: a file the user changed after the
    # agent comes back from there as "changed", whatever the journal says.
    # Found BEFORE the write, the change was someone else's: a partial edit
    # of the agent's does not take back the user's elsewhere in the file.
    record = own.get(key)
    return (record is not None and record[1] is not None
            and (record[2] is None or found >= record[2] / 1e9 - _OWN_CLOCK_SLACK))


def _foreign_in(path: str, own: Dict[str, _Own]) -> bool:
    """Whether *path*, which the session's own write removed, holds now what
    its own writes did not put there -- its own writing into the folder
    again, or moving it back, is not news."""
    if not os.path.isdir(path):
        return True
    prefix = _key(path) + os.sep
    ours = False
    for found in islice(Path(path).rglob("*"), _OWN_TREE_FILES):
        if found.is_file():
            record = own.get(_key(found))
            if record is None or record[1] is None:
                return True
            ours = True
    # Empty: its own if it put something in there and took it away again.
    return not ours and not any(key.startswith(prefix) for key in own)


def _own_divergence(own: Dict[str, _Own]) -> List[Tuple[str, str]]:
    """(kind, path) where the disk no longer holds what the session's own
    writes left -- what the journal cannot see when the change undid itself
    against the index: the user restoring a file the agent deleted, or taking
    the agent's edit back, before a pass looked. A stat each; a read only when
    the mtime moved."""
    out: List[Tuple[str, str]] = []
    for path, digest, mtime in own.values():
        if digest is None:
            if os.path.lexists(path) and _foreign_in(path, own):
                out.append(("added", path))
            continue
        try:
            now = os.stat(path).st_mtime_ns
        except OSError:
            out.append(("removed", path))
            continue
        if now != mtime and _file_digest(Path(path)) != digest:
            out.append(("modified", path))
    return out


def _due_turn(messages: List[Any]) -> Optional[Tuple[int, int]]:
    """(index of the turn head, index of the previous one) when the notice is due.

    Due once per turn: the newest turn head has neither a reply of the model
    nor a notice behind it yet. NOT "the last message is the user's":
    tool_preload appends its results behind the head first, and its tool
    message carries no marker. None for the first turn -- nothing the agent
    saw can be out of date yet.
    """
    heads = [i for i, message in enumerate(messages) if opens_a_turn(message)]
    if len(heads) < 2:
        return None
    head, previous = heads[-1], heads[-2]
    for message in messages[head + 1:]:
        marker = field_of(message, "injected_by")
        if marker == _NOTICE_BY or (role_of(message) == ASSISTANT and not marker):
            return None
    return head, previous


def _message_time(message: Any) -> Optional[float]:
    """Wall-clock seconds of a message's timestamp (the loop stamps in UTC)."""
    stamp = field_of(message, "timestamp")
    if isinstance(stamp, str):
        try:
            stamp = datetime.fromisoformat(stamp)
        except ValueError:
            return None
    if stamp is None or not hasattr(stamp, "timestamp"):
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.timestamp()
