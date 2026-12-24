"""Reading the checkpoints: the listing, a diff, forgetting a run."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from agent_system.services.user_data import last_change

from .base import (
    LISTED_FILES,
    MAX_CACHED_SESSIONS,
    MAX_LISTED_RECORDS,
    _change_label,
    _effective,
    _files,
    _first_records,
    _listing_text,
    _order,
    _ReadRows,
    _stamp,
)
from .diff import contents as diff_contents
from .diff import render as diff_render
from .recording import Recording
from .store import (
    Change,
    ForeignJournal,
    Journal,
    is_session_id,
    safe_user,
)
from .turns import head_index, position

logger = logging.getLogger(__name__)


class Listing(Recording):
    """Reading the checkpoints: the listing, a diff, forgetting a run."""

    async def checkpoints(self, *, user_id: str, session_id: str, messages: Sequence[Any],
                          files: Optional[int] = None, checkpoint: Optional[int] = None,
                          known: Optional[str] = None) -> dict:
        await self._settle_looks(user_id, session_id)
        journal = Journal(self.root, user_id, session_id)
        if not journal.exists():
            listing = {"checkpoints": [], "text": "No file changes are recorded for this session."}
        else:
            try:
                listing = await asyncio.to_thread(self._listing, journal, list(messages), files, checkpoint)
            except ForeignJournal as exc:
                listing = {"checkpoints": [], "text": f"No file changes can be listed: {exc}."}
        version = hashlib.sha256(json.dumps(listing, sort_keys=True).encode("utf-8")).hexdigest()[:32]
        if known is not None and known == version:
            return {"unchanged": True, "version": version}
        return {**listing, "version": version}

    async def diff(self, *, user_id: str, session_id: str, messages: Sequence[Any], checkpoint: int,
                   path: str) -> Optional[dict]:
        """What ``checkpoint`` changed in ``path``; None when the listing names no such file there."""
        journal = Journal(self.root, user_id, session_id)
        if not journal.exists():
            return None

        def work() -> Optional[dict]:
            with self._lock(journal.directory):
                # A turn with an effective change is always a numbered checkpoint.
                _, by_turn, _, _ = self._load(journal, list(messages))
                change = next((c for c in by_turn.get(checkpoint, ()) if c.path == path and _effective(c)), None)
                if change is None:
                    return None
                old, new, note = diff_contents(journal, change.path, change.before, change.after,
                                               self.max_file_bytes)
            if change.outside:
                # A rewind counts this as a conflict; the diff shows it as part of the turn.
                note = " ".join(filter(None, [note, f"Not all of it is the agent's: {change.outside}."]))
            return {"path": change.path, "change": _change_label(change.before, change.after),
                    **diff_render(old, new, note)}   # difflib outside the lock: seconds on a big file

        try:
            return await asyncio.to_thread(work)
        except ForeignJournal:
            return None

    def _load(self, journal: Journal, messages: Sequence[Any], read_on: bool = False):
        """(turns in order with their position, their changes, their untracked calls, numbered checkpoints).

        ``read_on``: the changes as the last listing of this record read them, with what was added or given its
        after since -- for the listing only, which shows no ``outside`` (see ``_changes_read_on``)."""
        index = head_index(messages)
        with journal.connect() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN")   # one moment of the record for all that is read here
            turns = Journal.turns(conn)
            seqs = {t.seq for t in turns}
            changes = ([c for c in self._changes_read_on(journal, conn) if c.turn_seq in seqs] if read_on
                       else Journal.changes(conn, [t.seq for t in turns]))
            untracked = Journal.untracked(conn, [t.seq for t in turns])
        # By position, then -- between turns dropped behind the same one -- by
        # the tree they grew in (_tree_order), then by when they were recorded.
        first = _first_records(turns)
        placed = sorted(((_order(position(t.key, t.ancestors, index), t, first), t) for t in turns),
                        key=lambda item: item[0])
        by_turn: Dict[int, List[Change]] = {}
        for change in changes:
            by_turn.setdefault(change.turn_seq, []).append(change)
        numbered = [(order, turn) for order, turn in placed
                    if any(_effective(c) for c in by_turn.get(turn.seq, ())) or untracked.get(turn.seq)]
        return placed, by_turn, untracked, numbered

    def _changes_read_on(self, journal: Journal, conn: Any) -> List[Change]:
        """Every change of the record, in id order, reading only what came since the last listing of it.

        A row added since has a higher id, one given its after since a higher after_seq (Journal.tally); a
        row deleted since leaves the count short of the rows kept, and they are read whole again. What is
        kept goes stale only in ``outside`` (mark_outside moves neither), which no listing shows -- a rewind
        and a diff read the record whole. Called under the record's lock."""
        key = str(journal.directory)
        journal_id, count, top_id, top_seq = Journal.tally(conn)
        kept = self._listed.pop(key, None)
        if kept is not None and journal_id is not None and kept.journal_id == journal_id:
            rows = kept.rows
            for change in Journal.changes_since(conn, kept.top_id, kept.top_seq):
                rows[change.id] = change   # one added comes after all kept: the order stays the ids'
        else:
            rows = {}
        if len(rows) != count:
            rows = {change.id: change for change in Journal.changes_since(conn, 0, -1)}
        if journal_id is not None:   # a record no write reached since journal_id came: read whole each time
            self._listed[key] = _ReadRows(journal_id, top_id, top_seq, rows)
            while len(self._listed) > MAX_LISTED_RECORDS:
                self._listed.popitem(last=False)
        return list(rows.values())

    def _listing(self, journal: Journal, messages: Sequence[Any], files: Optional[int] = None,
                 checkpoint: Optional[int] = None) -> dict:
        """The checkpoints, each with ``file_count`` and its files -- the first ``files`` of them when given,
        and only ``checkpoint`` when given. ``text`` names all of them either way."""
        with self._lock(journal.directory):
            placed, by_turn, untracked, numbered = self._load(journal, messages, read_on=True)
        entries = []
        text_entries = []
        for order, turn in numbered:
            pos = order[0]
            effective = [c for c in by_turn.get(turn.seq, ()) if _effective(c)]
            dropped = pos != int(pos)
            entry = {
                # The record's own sequence, not a place in this list: a listing
                # numbered 1..n shifted when an old turn was forgotten or a
                # turn's record came late, and "/rewind 3" meant another range.
                "number": turn.seq,
                "turn": None if dropped else int(pos) + 1,
                "after_turn": (int(pos + 0.5) if pos >= 0 else 0) if dropped else None,
                "dropped": dropped,
                "question": turn.question,
                # its newest change; one with only uncounted calls: when the turn was recorded
                "changed_at": _stamp(max((c.changed_at for c in effective), default=turn.created_at)),
                "file_count": len(effective),
                "untracked": [{"tool": tool, "count": count}
                              for tool, count in sorted(untracked.get(turn.seq, {}).items())],
            }
            text_entries.append({**entry, "files": _files(effective[:LISTED_FILES])})
            if checkpoint is not None and turn.seq != checkpoint:
                continue
            shown = effective if files is None else effective[:max(0, files)]
            if len(shown) < len(effective):
                # what the files left out are, as they stand, so a change to one of them changes the listing
                # too: one given its after takes the highest after_seq, one added the highest id, one gone
                # (deleted, or no change any more) is one fewer
                left = effective[len(shown):]
                entry["files_left_out"] = (f"{len(left)}:{sum(c.id for c in left)}:"
                                           f"{max(c.after_seq for c in left)}")
            entries.append({**entry, "files": _files(shown)})
        return {"checkpoints": entries, "text": _listing_text(text_entries)}

    async def remove_user_data(self, username: str, session_ids: list[str], before: Optional[float] = None) -> int:
        """Delete every record of a deleted user, and their snapshot area; ``before`` (epoch seconds)
        leaves the records and the looks (one folder of the area each) written since. The session records
        deleted."""
        removed = 0
        for session_id in session_ids:
            removed += await self.forget(user_id=username, session_id=session_id)
        records = self.root / safe_user(username)  # what is left: records of sessions no longer listed

        area = self.root / ".snapshots" / safe_user(username)

        def folders(directory: Path) -> list[Path]:
            return [child for child in directory.iterdir() if child.is_dir()] if directory.is_dir() else []

        def remove_rest() -> int:
            children = folders(records)
            if before is None:
                for directory in (records, area):
                    shutil.rmtree(directory, ignore_errors=True)
                return len(children)
            old = [child for child in children if last_change(child) <= before]
            looks = [look for kind in folders(area) for look in folders(kind)]
            for directory in (*old, *(look for look in looks if last_change(look) <= before)):
                shutil.rmtree(directory, ignore_errors=True)
            return len(old)

        gone = await asyncio.to_thread(remove_rest)
        self._caches.pop(username, None)  # read from the disk again
        return removed + gone

    async def forget(self, *, user_id: str, session_id: str) -> bool:
        """Delete a session's record (the person deleted the session)."""
        if not is_session_id(session_id):
            return False
        journal = Journal(self.root, user_id, session_id)

        def remove() -> bool:
            with self._lock(journal.directory):
                if journal.exists():
                    try:
                        with journal.connect():
                            pass          # whose record it is: ForeignJournal if not this user's
                    except ForeignJournal:
                        return False
                # Remembered with its moment -- whether a record existed or not: a
                # recording already under way (its thread outlives the run's
                # cancel) would make the record again, blobs of the person's files
                # and all. Calls that start later -- a new session under the same
                # id -- record as usual.
                self._forgotten[str(journal.directory)] = time.monotonic()
                while len(self._forgotten) > MAX_CACHED_SESSIONS:
                    self._forgotten.pop(next(iter(self._forgotten)))
                existed = journal.directory.exists()
                shutil.rmtree(journal.directory, ignore_errors=True)
                return existed

        self._forget_runs(user_id, session_id)
        removed = await asyncio.to_thread(remove)
        if removed:
            logger.info("file_checkpoints: dropped the record of deleted session %s", session_id)
        return removed
