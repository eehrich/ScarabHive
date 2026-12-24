"""Rewinding a run: plan per file, keep what was not recorded, apply."""

from __future__ import annotations

import asyncio
import logging
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from agent_system.file_rewind import (
    NOTHING,
    PARTIAL,
    REFUSED,
    REWOUND,
    UNKNOWN_CHECKPOINT,
)
from agent_system.utils.path_sandbox import is_link, is_secret, is_way_to_secrets

from . import fs
from .base import (
    _as_planned,
    _display,
    _effective,
    _one_row_per_turn,
    _redirected,
    inside_roots,
)
from .fs import ABSENT, DIR, FILE, LINKS, UNREADABLE, WITH_CONTENT, State
from .listing import Listing
from .rewind_plan import _report, _RewindPlan
from .store import (
    Change,
    ForeignJournal,
    Journal,
    Turn,
)
from .targets import (
    server_roots,
)
from .turns import heads

logger = logging.getLogger(__name__)


def _linked(chain: Sequence[Change]) -> bool:
    """Whether each change of a path began with what the one before it left."""
    return all(one.after is not None and one.after.same(following.before) for one, following in zip(chain, chain[1:]))


class Rewinding(Listing):
    """Rewinding a run: plan per file, keep what was not recorded, apply."""

    async def rewind(self, *, user_id: str, session_id: str, messages: Sequence[Any],
                     checkpoint: Optional[int], registry: Any, overwrite: bool = False,
                     only: bool = False, path: Optional[str] = None) -> dict:
        await self._settle_looks(user_id, session_id)
        journal = Journal(self.root, user_id, session_id)
        if not journal.exists():
            return _report(NOTHING, "No file changes are recorded for this session.")
        live = self._live_runs(journal.ident)
        if live:
            return _report(REFUSED, (
                f"Files not rewound: a run of this session is still going ({', '.join(live)}) and may "
                "write files while they are put back. Try again once it is done."))
        try:
            return await asyncio.to_thread(self._rewind, journal, list(messages), checkpoint, registry,
                                           bool(overwrite), bool(only or path), path)
        except ForeignJournal as exc:
            return _report(REFUSED, f"Files not rewound: {exc}.")

    def _rewind(self, journal: Journal, messages: Sequence[Any], checkpoint: Optional[int],
                registry: Any, overwrite: bool, only: bool = False, path: Optional[str] = None) -> dict:
        """Everything since ``checkpoint`` -- or, ``only``, that checkpoint's changes alone (``path``: of that
        one file), the checkpoints after it left as they are."""
        with self._lock(journal.directory):
            placed, by_turn, untracked, numbered = self._load(journal, messages)
            if only and checkpoint is None:
                return _report(UNKNOWN_CHECKPOINT, "Which checkpoint? A revert of one names it -- /rewind lists them.")
            if checkpoint is None:
                count = len(heads(messages))
                if not count:
                    return _report(NOTHING, "This conversation has no turn to rewind.")
                threshold: Tuple[Any, ...] = (float(count - 1), (), -1)
                what = "the last turn"
            else:
                found = next(((order, turn) for order, turn in numbered if turn.seq == checkpoint), None)
                if found is None:
                    known = ", ".join(str(turn.seq) for _, turn in numbered)
                    return _report(UNKNOWN_CHECKPOINT, (
                        f"There is no checkpoint {checkpoint}"
                        + (f" -- this session has {known}." if known else " -- this session has none.")
                        + " /rewind lists them."))
                threshold = found[0]
                what = f"checkpoint {checkpoint}"
                if only:
                    return self._revert_one(journal, found[1], by_turn, untracked, registry, overwrite, path)
            selected = [turn for order, turn in placed if order >= threshold]
            if not selected:
                return _report(NOTHING, f"No file changes were recorded since {what}.")
            tools: Dict[str, int] = {}
            for turn in selected:
                for tool, count in untracked.get(turn.seq, {}).items():
                    tools[tool] = tools.get(tool, 0) + count
            plan = self._plan(journal, [c for t in selected for c in by_turn.get(t.seq, ())], registry)
            plan.untracked = tools
            plan.what = what
            if (plan.conflicts or plan.unrestorable) and not overwrite:
                return plan.report(REFUSED, journal)
            failed = self._apply(journal, plan)
            with journal.connect() as conn:
                seqs = [t.seq for t in selected]
                # Still recorded: what could not be written, and what could not be
                # put back for a reason that may pass -- its server not loaded in
                # this process, a link in its path, files of the person's in a
                # directory. Forgotten, a later rewind found nothing and the file
                # stayed. What cannot come back at all (content never kept) goes.
                keep = {path for path, _ in failed} | plan.retry
                if keep:
                    # By the rows each kept path was planned from -- spelled again
                    # after the apply, a path renamed back to its old spelling
                    # matched none, and its only copy of the original went.
                    kept_ids = {change_id for path in keep for change_id in plan.ids.get(path, ())}
                    for change in Journal.changes(conn, seqs):
                        if change.id not in kept_ids:
                            Journal.drop_change(conn, change.id)
                    for seq in seqs:
                        conn.execute("DELETE FROM untracked WHERE turn_seq = ?", (seq,))
                    Journal.drop_empty_turns(conn)
                    if checkpoint is not None:
                        # The turns before it have nothing left, so the number asked for may be gone.
                        plan.again = next((t.seq for t in selected for c in by_turn.get(t.seq, ())
                                           if c.id in kept_ids and _effective(c)), None)
                else:
                    Journal.forget_turns(conn, seqs)
            journal.collect_blobs()
            plan.failed = failed
            if failed or plan.retry:
                return plan.report(PARTIAL, journal)
            if not plan.restore and not plan.remove:
                return plan.report(NOTHING, journal)
            return plan.report(REWOUND, journal)

    def _revert_one(self, journal: Journal, turn: Turn, by_turn: Dict[int, List[Change]],
                    untracked: Dict[int, Dict[str, int]], registry: Any, overwrite: bool,
                    path: Optional[str]) -> dict:
        """One checkpoint's changes undone, or one file's of it; what came after stays. A file another
        checkpoint changed again since is a conflict like a person's change: the revert would take that work
        with it -- and, put back anyway, those rows go too, their change no longer on disk.

        "Since" is the record's own order (after_seq), not the turns' places: an async sub-agent of an earlier
        turn may write after a later one. A file is the spelling on disk, so both rows of one file recorded
        under two spellings are one file here as they are in a rewind."""
        listings: Dict[str, List[str]] = {}

        def spelled(where: str) -> str:
            return str(fs.spelled_on_disk(Path(where), listings))
        wanted = spelled(path) if path is not None else None
        changes = [c for c in by_turn.get(turn.seq, ())
                   if _effective(c) and (wanted is None or spelled(c.path) == wanted)]
        what = f"checkpoint {turn.seq}" if path is None else f"{_display(path)} in checkpoint {turn.seq}"
        if not changes:
            return _report(NOTHING if path is None else UNKNOWN_CHECKPOINT,
                           f"No file change is recorded in checkpoint {turn.seq}." if path is None
                           else f"Checkpoint {turn.seq} names no change of {_display(path)}.")
        first = min(c.after_seq for c in changes)
        written: Dict[str, int] = {}   # spelled path -> the last time this checkpoint wrote it
        for change in changes:
            key = spelled(change.path)
            written[key] = max(written.get(key, 0), change.after_seq)
        since = sorted((c for seq, rows in by_turn.items() if seq != turn.seq for c in rows if c.after_seq > first),
                       key=lambda c: c.after_seq)
        later: Dict[str, int] = {}
        for change in since:
            if _effective(change):
                later.setdefault(spelled(change.path), change.turn_seq)
        if path is not None:   # a directory alone: the checkpoint's own files in it are the agent's too
            for change in by_turn.get(turn.seq, ()):
                key = spelled(change.path)
                if _effective(change) and key not in written:
                    later.setdefault(key, turn.seq)
        plan = self._plan(journal, changes, registry, later)
        # A file a later checkpoint changed back: with that one undone, this row is the only way to what was
        # there first.
        plan.stays = {p: later[p] for p in plan.unchanged if p in later}
        plan.untracked = dict(untracked.get(turn.seq, {})) if path is None else {}
        plan.what, plan.alone = what, True
        if (plan.conflicts or plan.unrestorable) and not overwrite:
            return plan.report(REFUSED, journal)
        failed = self._apply(journal, plan)
        keep = {p for p, _ in failed} | plan.retry
        kept_ids = {change_id for p in (*keep, *plan.stays) for change_id in plan.ids.get(p, ())}
        undone = {p for p in plan.actions if p not in keep}
        with journal.connect() as conn:
            # Only the rows undone: the turn keeps its other files, its counted calls, and so its number.
            for change in changes:
                if change.id not in kept_ids:
                    Journal.drop_change(conn, change.id)
            # What other checkpoints wrote to a file since, put back over: no longer on disk, so no longer theirs
            # to show or to put back -- left, a rewind of theirs would bring back the very change just undone.
            for change in since:
                key = spelled(change.path)
                if key in undone and change.after_seq > written.get(key, 0):
                    Journal.drop_change(conn, change.id)
            Journal.drop_empty_turns(conn)
        journal.collect_blobs()
        plan.failed = failed
        if failed or plan.retry:
            return plan.report(PARTIAL, journal)
        if not plan.restore and not plan.remove:
            return plan.report(NOTHING, journal)
        return plan.report(REWOUND, journal)

    def _plan(self, journal: Journal, changes: List[Change], registry: Any,
              later: Optional[Dict[str, int]] = None) -> "_RewindPlan":
        """``later`` (a revert of one): the path as spelled on disk -> the first checkpoint that changed it
        after these changes, or changed it with them and is not asked to undo that."""
        plan = _RewindPlan()
        plan.later = later or {}
        by_path: "OrderedDict[str, List[Change]]" = OrderedDict()
        listings: Dict[str, List[str]] = {}
        for change in changes:
            # Two spellings recorded while the file did not exist yet are one
            # file now: grouped by the spelling on disk, in record order.
            spelled = str(fs.spelled_on_disk(Path(change.path), listings))
            by_path.setdefault(spelled, []).append(change)
        roots_of: Dict[str, Optional[Tuple[Path, ...]]] = {}
        chains: Dict[str, List[Change]] = {}
        for path, rows in by_path.items():
            plan.ids[path] = [row.id for row in rows]
            # In the order they were made, not of the turns: a sub-agent in the background writes for its turn
            # after a later one did.
            chain = sorted((row for row in _one_row_per_turn(rows) if _effective(row)), key=lambda row: row.id)
            if chain and not (_linked(chain) and chain[0].before.same(chain[-1].after)):
                chains[path] = chain
            # Else the agent took back what it did there: whatever stands there now is not its work.
        for path, chain in chains.items():
            rows = by_path[path]
            target = chain[0].before
            expected = chain[-1].after
            current = fs.standing(Path(path))
            if current.same(target):
                plan.unchanged.append(path)
                continue
            # A link that took a folder's place and goes with this rewind is not in the way: _apply clears it first.
            link = fs.link_above(Path(path))
            goes = link is not None and str(link) in chains and chains[str(link)][0].before.kind not in LINKS
            outside = self._outside_roots(str(link) if goes else path, rows, registry, roots_of) \
                or ("" if goes else _redirected(path))
            if outside:
                plan.unrestorable.append((path, outside))
                plan.retry.add(path)
                continue
            if target.kind == UNREADABLE or (target.kind in WITH_CONTENT and not target.kept) \
                    or (target.kind == DIR and target.note):
                plan.unrestorable.append((path, target.note or "its earlier state was not recorded"))
                continue
            if target.kind in WITH_CONTENT and not (journal.blob_dir / str(target.digest)).is_file():
                plan.unrestorable.append((path, "its recorded content is missing from the store"))
                continue
            within = next((row.outside for row in chain if row.outside), "")
            if expected is None:
                plan.conflicts.append((path, "the call that changed it did not finish recording what it left"))
            elif within:
                plan.conflicts.append((path, within))
            elif not _linked(chain):
                plan.conflicts.append((path, "it was changed outside the agent's file tools between turns"))
            elif not current.same(expected):
                again = plan.later.get(path)
                plan.conflicts.append((path, f"checkpoint {again} changed it again since" if again
                                       else "it was changed since the agent last wrote it"))
            plan.actions[path] = (target, current)
            plan.roots[path] = [roots_of.get(server) or () for server in dict.fromkeys(row.server for row in rows)]
            # Put back under the name it had: grouped under today's spelling
            # ("foo.txt", made by a later call), it came back as that.
            first_name = Path(chain[0].path).name
            if target.kind != ABSENT and first_name != Path(path).name:
                plan.names[path] = first_name
        self._keep_unrecorded_dirs(plan)
        for path, (target, current) in plan.actions.items():
            if target.kind == ABSENT:
                plan.remove.append(path)
            else:
                plan.restore.append(path)
        return plan

    def _outside_roots(self, path: str, rows: List[Change], registry: Any,
                       roots_of: Dict[str, Optional[Tuple[Path, ...]]]) -> str:
        """Why ``path`` may not be written now, or "": every server that recorded
        it must still be loaded and still allow it."""
        entry = Path(path)      # a link is put back or removed as one, wherever it leads
        if (is_way_to_secrets(entry) or is_secret(entry.parent)) if is_link(entry) else is_secret(entry):
            return "it is one of this installation's private files"
        for server in dict.fromkeys(row.server for row in rows):
            if server not in roots_of:
                instance = None
                if registry is not None:
                    try:
                        instance = registry.get(server)
                    except Exception:  # noqa: BLE001 - not loaded: said below
                        instance = None
                roots_of[server] = server_roots(instance, reachable=True) if instance is not None else None
            roots = roots_of[server]
            if roots is None:
                return f"its tool server {server} is not loaded here, so its directories cannot be checked"
            if not inside_roots(path, roots):
                return f"it is no longer inside the directories {server} may write"
        return ""

    @staticmethod
    def _keep_unrecorded_dirs(plan: "_RewindPlan") -> None:
        """A directory is removed only when everything in it goes with it: a
        rewind never deletes what it has no record of."""
        leaving = {path for path, (target, _) in plan.actions.items() if target.kind == ABSENT}
        kept: Set[str] = set()
        for path, (target, current) in sorted(plan.actions.items(), key=lambda item: -len(item[0])):
            if current.kind != DIR or target.kind == DIR:
                continue
            try:
                entries, complete = fs.walk(Path(path), 10000)
            except OSError:
                entries, complete = [], False
            strangers = [str(entry) for entry in entries if str(entry) not in leaving]
            if strangers or not complete:
                del plan.actions[path]
                leaving.discard(path)
                kept.add(path)
                plan.conflicts = [c for c in plan.conflicts if c[0] != path]
                # A revert of one: what checkpoints not undone now put in the directory is the agent's.
                agents = [s for s in strangers if s in plan.later]
                others = [s for s in strangers if s not in plan.later and s not in kept]
                theirs = complete and bool(agents) and not others
                by = sorted({plan.later[s] for s in agents})
                named = others or agents or strangers
                shown = ", ".join(_display(s) for s in named[:3]) + (" ..." if len(named) > 3 else "")
                plan.unrestorable.append((path, f"kept: checkpoint {', '.join(map(str, by))} put files in it that "
                                                f"stay ({shown})" if theirs
                                          else f"kept: it holds files the agent did not create ({shown})"))
                plan.retry.add(path)

    def _apply(self, journal: Journal, plan: "_RewindPlan") -> List[Tuple[str, str]]:
        """Remove what must go (deepest first), then write back (shallowest first,
        a link after what it leads to). A link takes the place of a file or a link
        by itself (fs.write_link): cleared before, a system that refuses the link
        would leave nothing there.

        Every step checks its path against the allowed directories AGAIN, on the
        disk as it is at that moment: the plan checked them before anything was
        put back, and a link this very rewind restores higher up would otherwise
        carry every write below it out of the root.
        """
        failed: List[Tuple[str, str]] = []
        outside = ("not written: a link now stands in its path, or it no longer lies inside the "
                   "directories its tool server may write")
        moved = "not written: it changed while the rewind ran -- left as it is now"
        clearing = sorted((p for p, (t, c) in plan.actions.items() if c.kind != ABSENT
                           and t.kind != c.kind and not (t.kind in LINKS and c.kind != DIR)),
                          key=lambda p: (-len(Path(p).parts), p))
        cleared: Set[str] = set()
        for path in clearing:
            if not plan.inside(path):
                failed.append((path, outside))
                continue
            if not _as_planned(fs.fingerprint(Path(path)), plan.actions[path][1]):
                failed.append((path, moved))
                continue
            try:
                fs.remove(Path(path))
                cleared.add(path)
            except OSError as exc:
                failed.append((path, str(exc.strerror or exc)))
        gone = {p for p, _ in failed}
        targets = {p: os.fsdecode(journal.read_blob(str(t.digest))) for p, (t, _) in plan.actions.items()
                   if t.kind in LINKS and p not in gone}
        writing = sorted((p for p, (t, _) in plan.actions.items() if t.kind != ABSENT and p not in gone),
                         key=lambda p: (p in targets and fs.leads_nowhere(Path(p), targets[p]), len(Path(p).parts), p))
        for path in writing:
            target, current = plan.actions[path]
            where = Path(path)
            if not plan.inside(path):
                failed.append((path, outside))
                continue
            # Right before the write, on the disk as it is now: the plan read it
            # once, and a person (or a run of another session) may be at work.
            if not _as_planned(fs.fingerprint(where), State(ABSENT) if path in cleared else current):
                failed.append((path, moved))
                continue
            try:
                name = plan.names.get(path)
                if name:
                    wanted = where.with_name(name)
                    if os.path.lexists(where):
                        os.rename(where, wanted)      # the same entry: only its spelling changes
                    where = wanted
                where.parent.mkdir(parents=True, exist_ok=True)
                if target.kind == DIR:
                    if is_link(where):
                        failed.append((path, "not written: a link stands there now"))
                        continue
                    if not where.is_dir():
                        where.mkdir()
                    if target.mode is not None:
                        os.chmod(where, target.mode)
                elif target.kind == FILE:
                    fs.write_file(where, journal.read_blob(str(target.digest)), target.mode)
                elif target.kind in LINKS:
                    fs.write_link(where, target.kind, targets[path])
            except OSError as exc:
                failed.append((path, str(exc.strerror or exc)))
        return failed
