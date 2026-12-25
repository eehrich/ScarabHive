"""Whose change a file shows: the agent's own writes, remembered per session, against what is on disk now."""

from __future__ import annotations

import logging
import math
import os
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterator, List, NamedTuple, Optional, Set, Tuple

from agent_system.llm.message_roles import ASSISTANT, opens_a_turn, role_of
from agent_system.utils.fields import field_of

from .index_records import content_digest

logger = logging.getLogger(__name__)


#: injected_by of the changed-files notice (on_pre_llm_call).
_NOTICE_BY = "file_ops"

#: Files of a moved or renamed folder whose content is remembered.
_OWN_TREE_FILES = 2000

#: A larger file is told apart by its size and mtime, not read; and so are the
#: files of one write once so much of them was read.
_DIGEST_BYTES = 16 << 20
_DIGEST_TOTAL_BYTES = 64 << 20

#: How far a file's clock and the wall clock may disagree (FAT keeps mtimes in
#: 2-second steps).
_OWN_CLOCK_SLACK = 2.0

#: Looks of the notice that can still be taken back.
_LOOKS = 8

#: (time found, kind, path) of the index's journal.
_Finding = Tuple[float, str, str]


class _Own(NamedTuple):
    """What the session's own write left at a path."""

    path: str                   # as written
    digest: Optional[str]       # of the content (_fingerprint); None: the write removed it, a folder with all in it
    mtime: Optional[int]        # st_mtime_ns
    since: float                # what a pass finds there from then on is the session's own; never (inf) while
                                # somebody else's change to the file, too, is untold
    over: bool = False          # the write put text of its own over what was there


class _Before(NamedTuple):
    """What was there just before an own write (ChangeNotices._before_own_write)."""

    at: float                   # wall clock
    since: Dict[str, float]     # path below what is written, "." for itself -> _Own.since of what the write leaves
    own: Dict[str, _Own]        # the session's records then
    over: Set[str]              # the paths of `since` whose record was _Own.over


@dataclass
class _Look:
    """One look of the notice, and what it changed in the session's state."""

    at: float
    since: Optional[float]
    shown: Set[_Finding]
    own: Dict[str, Tuple[Optional[_Own], _Own]] = field(default_factory=dict)       # key -> (record before, after)


@dataclass
class _NoticeState:
    """What the changed-files notice has told one session, and what its own
    writes left."""

    #: Findings up to here are told or the agent's own (None: not known yet).
    since: Optional[float] = None
    #: Findings above `since` already told (the journal may still receive
    #: older ones from another process, so `since` cannot simply move up).
    shown: Set[_Finding] = field(default_factory=set)
    #: _key(path) -> what the session's own write left there.
    own: Dict[str, _Own] = field(default_factory=dict)
    #: When the session's first message was sent (None: the notice has not seen it): what changed before, the
    #: agent has read as it is.
    begun: Optional[float] = None
    #: The last looks, newest at the end.
    looks: Deque[_Look] = field(default_factory=lambda: deque(maxlen=_LOOKS))

    def take_back(self, answered: Optional[float]) -> None:
        """Forget what looks after *answered* told, the model's last answer in the history: their turn failed or
        was undone, and the note went with it. None: that answer carries no time, and all of it stands."""
        while answered is not None and self.looks and self.looks[-1].at > answered + 0.001:
            look = self.looks.pop()
            self.since, self.shown = look.since, look.shown
            for key, (before, after) in look.own.items():
                if self.own.get(key) is not after:
                    continue                    # written again since
                if before is None:
                    del self.own[key]
                else:
                    self.own[key] = before


def _key(path: Any) -> str:
    """How own records and journal paths meet: the real path, in the case
    the platform compares (a write resolves a symlink, the walk does not)."""
    return os.path.normcase(os.path.realpath(path))


def _by_size(path: Any) -> Optional[str]:
    """What tells a file apart that is not read; None when it is not there."""
    try:
        info = os.stat(path)
    except OSError:
        return None
    return f"@{info.st_size}:{info.st_mtime_ns}"


def _fingerprint(path: Any, left: Optional[List[int]] = None) -> Optional[str]:
    """The index's digest of the file at *path* -- by size and mtime where it is too large, *left* (the bytes the
    caller may still read, counted down) is used up or it cannot be read. None: it is not there."""
    try:
        size = os.stat(path).st_size
        if size > _DIGEST_BYTES or (left is not None and size > left[0]):
            return _by_size(path)
        if left is not None:
            left[0] -= size
        with open(path, "rb") as handle:
            return content_digest(iter(lambda: handle.read(1 << 20), b""))
    except OSError:
        return _by_size(path)


def _holds(path: Any, digest: str) -> bool:
    """Whether the file at *path* has the content *digest* was taken of."""
    return (_by_size(path) if digest.startswith("@") else _fingerprint(path)) == digest


def _as_left(path: Any, info: os.stat_result, record: _Own, left: List[int]) -> bool:
    """Whether the file at *path* is as *record* has it. Read at an equal mtime too, while *left* (bytes, counted
    down) lasts: a change in the clock tick of the own write kept it."""
    if info.st_mtime_ns == record.mtime:
        cost = 0 if record.digest.startswith("@") else info.st_size
        if cost > left[0]:
            return True
        left[0] -= cost
    return _holds(path, record.digest)


def _files_in(root: Path) -> Iterator[Path]:
    """*root* itself, or the first _OWN_TREE_FILES files of a folder."""
    return islice((f for f in root.rglob("*") if f.is_file()), _OWN_TREE_FILES) if root.is_dir() else iter([root])


def _below(path: Path, root: Path) -> str:
    """*path* below *root* as _Before.since names it."""
    return os.path.normcase(path.relative_to(root))


def _own_record(path: Any, since: float, left: Optional[List[int]] = None) -> _Own:
    """What stands at *path* now, as the session's own or as told."""
    digest = _fingerprint(path, left)
    try:
        mtime = os.stat(path).st_mtime_ns if digest is not None else None
    except OSError:
        mtime = None
    return _Own(str(path), digest, mtime, since)


def _seen_before(root: Path, own: Dict[str, _Own], begun: Optional[float], at: float,
                 booked: Callable[[Path, os.stat_result], bool]) -> _Before:
    """What an own write at *root* finds there. *booked*: whether the index has the file as it is.

    The write hides from a pass what somebody else did to the file before: the pass finds one change, after the
    write. So the file is held against the last state known -- what the session left there, else what the index
    booked -- and where it differs, that finding will be news."""
    since: Dict[str, float] = {}
    over: Set[str] = set()
    if not os.path.lexists(root):
        # Nothing there: from its own removal on, if it was one, all that was found is the session's.
        key = _key(root)
        since["."] = min((record.since for gone, record in own.items() if record.digest is None
                          and (key == gone or key.startswith(gone + os.sep))), default=at)
        return _Before(at, since, own, over)
    left = [_DIGEST_TOTAL_BYTES]
    for path in _files_in(root):
        try:
            info = os.stat(path)
        except OSError:
            continue
        record = own.get(_key(path))
        if record is not None:
            known = record.digest is not None and _as_left(path, info, record, left)
            start = record.since
            if record.over:
                over.add(_below(path, root))
        else:
            # An mtime alone would miss a copy, which brings its own: st_ctime tells when it came.
            known = (begun is None or max(info.st_mtime, info.st_ctime) < begun - _OWN_CLOCK_SLACK
                     or booked(path, info))
            start = at
        since[_below(path, root)] = start if known else math.inf
    return _Before(at, since, own, over)


def _is_own(entry: _Finding, own: Dict[str, _Own]) -> bool:
    """Whether a journal entry is accounted for by the session's own writes.

    An added or changed path the session wrote is, from its write on -- by name
    here; by content in _own_divergence, which reports it again if the file no
    longer holds what the write left (an own write and the user's edit before
    the next pass are ONE finding, and the user's content makes it news). Found
    BEFORE the write, the change was someone else's: a partial edit of the
    agent's does not take back the user's elsewhere in the file. A removal is
    the session's own when its write removed that path or a folder above it, or
    put the file there again.
    """
    found, kind, path = entry
    key = _key(path)
    record = own.get(key)
    if kind == "removed" and (record is None or record.digest is None):
        return any(removed.digest is None and (key == gone or key.startswith(gone + os.sep))
                   for gone, removed in own.items())
    if kind == "removed" and not os.path.lexists(path):
        return False
    return record is not None and found >= record.since


def _foreign_in(path: str, own: Dict[str, _Own]) -> bool:
    """Whether *path*, which the session's own write removed, holds now what
    its own writes did not put there -- its own writing into the folder
    again, or moving it back, is not news. Nor is a folder without a file:
    the index tells of files alone, and a delete may leave one that is in use."""
    if not os.path.isdir(path):
        return True
    records = (own.get(_key(found)) for found in _files_in(Path(path)))
    return any(record is None or record.digest is None for record in records)


def _own_divergence(own: Dict[str, _Own], looked: Optional[float]) -> List[Tuple[str, str]]:
    """(kind, path) where the disk no longer holds what the session's own
    writes left -- what the journal cannot see when the change undid itself
    against the index: the user restoring a file the agent deleted, or taking
    the agent's edit back, before a pass looked. A stat each; a read only when
    the mtime moved, and once for what was written since *looked*, the last look."""
    out: List[Tuple[str, str]] = []
    left = [_DIGEST_TOTAL_BYTES]
    for record in own.values():
        path, mtime = record.path, record.mtime
        if record.digest is None:
            if os.path.lexists(path) and _foreign_in(path, own):
                out.append(("added", path))
            continue
        try:
            info = os.stat(path)
        except OSError:
            out.append(("removed", path))
            continue
        if info.st_mtime_ns == mtime and looked is not None and mtime / 1e9 < looked - _OWN_CLOCK_SLACK:
            continue
        if not _as_left(path, info, record, left):
            out.append(("modified", path))
    return out


def _untold(news: List[_Finding], own: Dict[str, _Own]) -> List[Tuple[str, str]]:
    """(kind, path) of what the agent has not been told, once per path, oldest first: how the path stands now
    against what the agent knows, which is what stood there before the first of these findings or what it wrote.
    A file that came and went is no news, one that went and came back has changed -- and what the disk contradicts
    waits for the next pass."""
    paths: Dict[str, List[_Finding]] = {}
    for entry in sorted(news, key=lambda entry: entry[0]):
        paths.setdefault(_key(entry[2]), []).append(entry)
    out: Dict[str, Tuple[str, str]] = {}
    for key, findings in sorted(paths.items(), key=lambda item: item[1][-1][0]):
        path = findings[0][2]
        new = findings[0][1] == "added" and (key not in own or own[key].digest is None)
        if os.path.lexists(path):
            out[key] = ("added" if new else "modified", path)
        elif findings[-1][1] == "removed" and not new:
            out[key] = ("removed", path)
    # A folder somebody made again is told by the files in it.
    return [change for key, change in out.items()
            if not (os.path.isdir(change[1]) and any(other.startswith(key + os.sep) for other in out))]


def _judged(findings: List[_Finding], own: Dict[str, _Own], now: float, looked: Optional[float]
            ) -> Tuple[List[Tuple[str, str]], Dict[str, _Own], Dict[str, _Own]]:
    """(the changes that are news, the own records they replace, records of what a removed folder holds now).

    Someone else moved a path the session wrote on: told now, what it holds now is what the agent knows of it -- a
    later finding of the same is not news again, a further change is. A folder it removed keeps its record (its own
    removals in there may still be found late); what it holds now is known from here on. Blocking."""
    news = [entry for entry in findings if not _is_own(entry, own)]
    # Written over somebody else's change: said here, as the journal never hears of a file the index leaves out. One
    # that was only moved holds that change still, and a folder may hold thousands.
    news.extend((now, "modified", record.path) for record in own.values()
                if record.over and record.since == math.inf)
    news.extend((now, kind, path) for kind, path in _own_divergence(own, looked))
    told: Dict[str, _Own] = {}
    known: Dict[str, _Own] = {}
    left = [_DIGEST_TOTAL_BYTES]
    for key in {_key(path) for _, _, path in news} & own.keys():
        target = Path(own[key].path)
        if target.is_dir():
            known.update((_key(file), _as_told(file, now, left)) for file in _files_in(target))
        else:
            told[key] = _as_told(target, now, left)
    return _untold(news, own), told, known


def _as_told(path: Path, now: float, left: List[int]) -> _Own:
    """The record of a file the notice names: what a pass finds of its present state, even late, is known."""
    record = _own_record(path, now, left)
    return record if record.mtime is None else record._replace(since=record.mtime / 1e9 - _OWN_CLOCK_SLACK)


def _is_answer(message: Any) -> bool:
    return role_of(message) == ASSISTANT and not field_of(message, "injected_by")


def _due_turn(messages: List[Any]) -> Optional[Tuple[int, int]]:
    """(index of the turn head, index of the last one before it that the model answered) when the notice is due.

    Due once per turn: the newest turn head has neither a reply of the model
    nor a notice behind it yet. NOT "the last message is the user's":
    tool_preload appends its results behind the head first, and its tool
    message carries no marker. None for the first turn -- nothing the agent
    saw can be out of date yet.
    """
    heads = [i for i, message in enumerate(messages) if opens_a_turn(message)]
    if len(heads) < 2:
        return None
    head = heads[-1]
    if any(_is_answer(message) or field_of(message, "injected_by") == _NOTICE_BY for message in messages[head + 1:]):
        return None
    answered = next((start for start, end in zip(reversed(heads[:-1]), reversed(heads[1:]))
                     if any(map(_is_answer, messages[start + 1:end]))), heads[-2])
    return head, answered


def _last_answer(messages: List[Any]) -> Optional[float]:
    """When the model last answered in *messages*, None when that message carries no time. Without an answer in them
    the time of the first message (-inf: none has one): what lies before it was compacted away, answers and all."""
    for message in reversed(messages):
        if _is_answer(message):
            return _message_time(message)
    return next(filter(None, map(_message_time, messages)), -math.inf)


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
