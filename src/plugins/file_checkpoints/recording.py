"""The two hooks: look at the files before a change, record what it changed after, within the budgets."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import stat
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from agent_system.hooks import HookContext, HookResult
from agent_system.servers.agent.tool_schema_builder import server_matches_patterns

from . import fs
from .base import (
    _PARTLY,
    MAX_PENDING,
    SWEEP_SECONDS,
    Pending,
    RunRef,
    _Budget,
    _pass,
    _read_source,
    _run_live,
)
from .fs import DIR, WITH_CONTENT, State
from .runs import RunTracking
from .snapshot import IGNORED_FILES, Caches, Snapshot, TooBig
from .store import (
    Journal,
    safe_user,
)
from .targets import (
    IN_BACKGROUND,
    STILL_GOING,
    Plan,
    Target,
    is_untracked,
    plan_for,
    recorded_types,
    roots_of_the_run,
    runs_in_background,
    server_instance,
    server_type,
    still_going,
    tool_of,
)

logger = logging.getLogger(__name__)

#: Why a rename or a move is counted that left the file under a name that is the same to the disk.
_RESPELLED = "it changed only the case of a name"


class Recording(RunTracking):
    """The two hooks: look at the files before a change, record what it changed after, within the budgets."""

    async def record_before_change(self, context: HookContext) -> HookResult:
        call = context.tool_call or {}
        server = str(call.get("server") or "")
        name = str(call.get("name") or "")
        agent = context.agent
        if agent is None or not server or "." in server:
            return _pass(context)
        started = time.monotonic()    # before the look: a session deleted during it is one deleted since
        raw = call.get("arguments")
        arguments: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        ref = await self._run_ref(context)
        if ref is None:
            return _pass(context)
        instance = server_instance(agent, server)
        kind = server_type(agent, server, instance)
        tool = tool_of(server, name)
        plan = plan_for(kind, instance, tool, arguments)
        untracked = None
        if plan is None:
            if is_untracked(kind, tool, self.untracked_tools):
                untracked = name
            else:
                spawned = await self._spawn_without_record(context, agent, instance, kind, tool, arguments)
                if spawned:
                    untracked = f"{name} ({spawned} records no checkpoints)"
        if plan is None and untracked is None:
            return _pass(context)
        if not self._after_hook_runs_for(agent):
            agent_name = getattr(agent, "name", "?")
            if agent_name not in self._warned_agents:
                self._warned_agents.add(agent_name)
                logger.error("file_checkpoints: agent %s has %s on but %s off -- without it no change "
                             "can be told from one made outside the agent, so nothing is recorded. "
                             "Switch both on.", agent_name, self.before_hook_name, self.after_hook_name)
            return _pass(context)
        if plan is None and untracked == name and self.snapshot_untracked:
            looked, reason = (False, IN_BACKGROUND) if runs_in_background(kind, tool, arguments) \
                else await self._look_before(context, ref, agent, name)
            if looked:
                return _pass(context)
            if reason:
                untracked = f"{name} (not recorded: {reason})"
        # The count is taken in the worker thread, under the record's lock, so a
        # post hook of another call never sees the row as nobody else's. Shielded:
        # a hook cut off meanwhile (its timeout, the run cancelled) stores no
        # entry for a post hook to take the count back -- the future gives it
        # back itself once the thread is done.
        work = asyncio.ensure_future(asyncio.to_thread(self._record_before, ref, server, untracked or name, plan,
                                                       started, self._looks_beside(context, ref)))
        try:
            pending = await asyncio.shield(work)
        except asyncio.CancelledError:
            work.add_done_callback(self._give_back_count)
            raise
        except Exception:  # noqa: BLE001 - the record must never stop the call
            logger.exception("file_checkpoints: recording %s for %s failed; the call runs unrecorded",
                             name, ref.session_id)
            return _pass(context)
        if pending:
            self._pending.setdefault(self._call_key(context), []).append(pending)
            self._pending_since.setdefault(self._call_key(context), time.monotonic())
            self._sweep_pending()
        return _pass(context)

    def _looks_beside(self, context: HookContext, ref: RunRef) -> List[Snapshot]:
        """The looks of the calls other runs of this session have under way that write without naming their paths
        (a shell command beside a sub-agent)."""
        return [snap for key, queue in self._snapshots.items()
                if key[0] != context.request_id and (not key[0] or _run_live(str(key[0])))
                for of, _, snap in queue if (of.user_id, of.session_id) == (ref.user_id, ref.session_id)]

    def _sweep_pending(self) -> None:
        """Let go of calls whose post hook will not come: beyond MAX_PENDING, and
        those of runs that ended SWEEP_SECONDS ago (cancelled before the call ran,
        or blocked after this hook)."""
        now = time.monotonic()
        stale = [key for key, since in self._pending_since.items()
                 if now - since >= SWEEP_SECONDS and not _run_live(str(key[0] or ""))]
        while len(self._pending) - len(stale) > MAX_PENDING:
            stale.append(next(key for key in self._pending if key not in stale))
        for key in stale:
            for lost in self._pending.pop(key, []):
                self._await_after(lost, -1)
            self._pending_since.pop(key, None)

    async def record_after_change(self, context: HookContext) -> HookResult:
        queue = self._snapshots.get(self._call_key(context))
        looked = queue.pop(0) if queue else None
        if queue is not None and not queue:
            self._snapshots.pop(self._call_key(context), None)
        if looked is not None:
            if still_going(context.tool_result):
                looked[2].unseen.add(STILL_GOING)
            try:
                # Shielded: popped already, a hook cut off here would leave its copies behind.
                await asyncio.shield(asyncio.ensure_future(asyncio.to_thread(self._record_snapshot, *looked)))
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - logged; the call's changes stay unrecorded
                logger.exception("file_checkpoints: recording what %s changed failed", context.tool_call)
            return _pass(context)
        waiting = self._pending.get(self._call_key(context))
        if not waiting:
            return _pass(context)
        pending = waiting.pop(0)
        if not waiting:
            self._pending.pop(self._call_key(context), None)
            self._pending_since.pop(self._call_key(context), None)
        try:
            # Shielded: the entry is popped already, so cut off before its thread
            # ran, the count it takes back stayed for good.
            await asyncio.shield(asyncio.ensure_future(asyncio.to_thread(self._record_after, pending)))
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - logged; the change stays "not confirmed"
            logger.exception("file_checkpoints: recording what %s left failed", context.tool_call)
        return _pass(context)

    def _snapshot_roots(self, agent: Any) -> Tuple[List[Tuple[str, Path]], List[str]]:
        """(server, directory) of every file tool server this run may write with -- the directories a
        rewind may write to, so the only ones worth looking at -- and the servers that refuse this run."""
        registry = getattr(agent, "registry", None)
        tools = getattr(getattr(agent, "agent_config", None), "tools", None)
        allowed = list(getattr(tools, "allowed", None) or [])
        if registry is None or not allowed:
            return [], []
        kinds = set(recorded_types())
        pairs: List[Tuple[str, Path]] = []
        refusing: List[str] = []
        for name in registry.list():
            if not server_matches_patterns(name, allowed):
                continue
            instance = server_instance(agent, name)
            if instance is None or server_type(agent, name, instance) not in kinds:
                continue
            if getattr(instance, "read_only", False) or getattr(getattr(instance, "sandbox", None), "read_only", False):
                continue
            try:
                pairs.extend((name, root) for root in roots_of_the_run(instance))
            except ValueError:
                refusing.append(name)
        return pairs, refusing

    async def _look_before(self, context: HookContext, ref: RunRef, agent: Any, tool: str) -> Tuple[bool, str]:
        """Look at the agent's directories before a call that writes without naming its paths.
        (looked, why not): not looked and no reason -- the agent has no directory to look at."""
        try:
            roots, refusing = self._snapshot_roots(agent)
            if not roots:
                return False, ""
            user_dir = self.root / ".snapshots" / safe_user(ref.user_id)
            caches = self._caches.get(ref.user_id)
            if caches is None:
                caches = self._caches[ref.user_id] = Caches(user_dir / "loose")
            snap = Snapshot(roots, self.snapshot_limits, user_dir / "calls" / uuid.uuid4().hex, caches, self.root)
            snap.unseen_before.update(f"the folders of {name}, which refuses this run" for name in refusing)
        except Exception:  # noqa: BLE001 - the call runs counted
            logger.exception("file_checkpoints: finding the directories to look at before %s failed", tool)
            return False, "the look before it failed"
        work = asyncio.ensure_future(asyncio.to_thread(self._take, snap))
        try:
            await asyncio.shield(work)
        except asyncio.CancelledError:
            # Cut off (the hook's timeout, the run stopped): the call may run all the same -- counted.
            loop = asyncio.get_running_loop()
            work.add_done_callback(lambda _: loop.run_in_executor(
                None, self._drop_looks, [(ref, tool, snap)], "the look before it was cut off"))
            raise
        except TooBig as exc:
            return False, str(exc)
        except Exception:  # noqa: BLE001 - the call runs counted, as it always did
            logger.exception("file_checkpoints: looking at the files before %s failed", tool)
            return False, "the look before it failed"
        self._snapshots.setdefault(self._call_key(context), []).append((ref, tool, snap))
        stale = self._sweep_snapshots()
        if stale:
            await asyncio.to_thread(self._drop_looks, stale, "the call did not report back")
        return True, ""

    def _take(self, snap: Snapshot) -> None:
        """The look before a call, let go of when it fails -- here, in the worker thread: that waits for the
        looks of other calls at the same folder."""
        try:
            snap.take()
        except BaseException:
            self._quietly(snap.release)
            raise

    def _sweep_snapshots(self) -> List[Tuple[RunRef, str, Snapshot]]:
        """Take out the looks whose call will not report back: beyond MAX_PENDING, and those of runs
        that ended SWEEP_SECONDS ago (the call blocked after this hook, the run stopped mid-call)."""
        now = time.monotonic()
        stale = [key for key, queue in self._snapshots.items()
                 if queue and now - queue[0][2].taken_at >= SWEEP_SECONDS and not _run_live(str(key[0] or ""))]
        while len(self._snapshots) - len(stale) > MAX_PENDING:
            stale.append(next(key for key in self._snapshots if key not in stale))
        return [item for key in stale for item in self._snapshots.pop(key, None) or []]

    def _dead_looks(self, user_id: str, session_id: str) -> List[Tuple[RunRef, str, Snapshot]]:
        """Take out the looks of this session's runs that ended: their calls will not report back."""
        dead = []
        # Only runs that have an id: without one a run cannot be told live, and the sweep takes its looks later.
        for key in [k for k in self._snapshots if k[0] and not _run_live(str(k[0]))]:
            queue = self._snapshots[key]
            dead.extend(item for item in queue if (item[0].user_id, item[0].session_id) == (user_id, session_id))
            queue[:] = [item for item in queue if (item[0].user_id, item[0].session_id) != (user_id, session_id)]
            if not queue:
                self._snapshots.pop(key)
        return dead

    def _drop_looks(self, looks: List[Tuple[RunRef, str, Snapshot]], why: str) -> None:
        """Let go of looks whose call ran unrecorded, and count the calls -- a rewind must not say "as
        before" over what they changed."""
        for ref, tool, snap in looks:
            self._quietly(snap.release)
            self._quietly(lambda: self._record_before(ref, "", f"{tool} (not recorded: {why})", None,
                                                      snap.taken_at))

    def _record_snapshot(self, ref: RunRef, tool: str, snap: Snapshot) -> None:
        """What the call changed, as changes of the turn -- or, over the limits, the call counted. The look's
        copies go only afterwards: the bytes before are read from them."""
        try:
            self._record_snapshot_held(ref, tool, snap)
        finally:
            self._quietly(snap.release)

    def _record_snapshot_held(self, ref: RunRef, tool: str, snap: Snapshot) -> None:
        reason = ""
        try:
            found = snap.finish()
        except TooBig as exc:
            found, reason = None, str(exc)
        except Exception:  # noqa: BLE001 - counted, as it always was
            logger.exception("file_checkpoints: looking at what %s changed failed", tool)
            found, reason = None, "the look after it failed"
        unseen = sorted(snap.unseen | snap.unseen_before)
        if found == [] and not unseen:
            return                    # it changed nothing the agent's tools could put back
        # Ignored files change under a running service too (its logs), and what the look before could not read may
        # stay so: alone, that is named on a checkpoint the turn has anyway, but makes none -- every `ls` would,
        # pushing real ones out.
        makes = not (found == [] and snap.unseen <= {IGNORED_FILES})
        journal = Journal(self.root, ref.user_id, ref.session_id)
        forgotten: List[int] = []
        with self._lock(journal.directory):
            forgot = self._forgotten.get(str(journal.directory))
            if forgot is not None and snap.taken_at <= forgot:
                return                # the person deleted the session while this call was under way
            if not makes and not journal.exists():
                return
            with journal.connect(create=makes) as conn:
                seq = Journal.turn_seq(conn, ref.turn, create=makes)
                if seq is None:
                    return
                if found is None:
                    Journal.note_untracked(conn, seq, f"{tool} (not recorded: {reason})")
                    return
                if unseen:
                    Journal.note_untracked(conn, seq, f"{tool}{_PARTLY}{', '.join(unseen)})")
                listings: Dict[str, List[str]] = {}
                items = [(str(fs.spelled_on_disk(Path(item.path), listings)), item) for item in found]
                forgotten = Journal.prune(conn, self.max_checkpoints, self.max_session_bytes, keep_seq=seq,
                                          wanted={str(item.before.digest): item.before.size or 0 for key, item in items
                                                  if item.source is not None
                                                  and Journal.change_id(conn, seq, key) is None},
                                          at_most=self.max_call_bytes)
                budget = _Budget(len(items), min(self.max_call_bytes, max(
                    0, self.max_session_bytes - Journal.kept_bytes(conn))), Journal.kept_digests(conn))
                for key, item in items:
                    existing = Journal.change_id(conn, seq, key)
                    now = fs.standing(Path(key))
                    if existing is None:
                        before = item.before
                        if before.kind in WITH_CONTENT:
                            content = _read_source(item.source, min(budget.bytes, self.max_file_bytes))
                            if content is not None and hashlib.sha256(content).hexdigest() != before.digest:
                                content = None
                            before = self._keep_content(journal, budget, before, content)
                        existing = Journal.add_change(conn, seq, key, item.server, tool, before)
                    else:
                        # Recorded earlier in this turn: its state before stands. Not as that call left it when
                        # this one began, someone else changed it in between -- unless a call of the turn that
                        # ran beside this one did, after the look before.
                        left = None if self._awaited(journal, existing) else Journal.after_of(conn, existing)
                        if left is not None and not left.same(item.before) \
                                and Journal.changed_at(conn, existing) < snap.began:
                            Journal.mark_outside(conn, existing, "it was changed outside the agent's tools "
                                                                 "while the turn was running")
                        if left is not None and left.same(now):
                            continue              # that call's change, seen by this one's look as well
                    Journal.set_after(conn, existing, now)
            if forgotten:
                self._quietly(journal.collect_blobs)
        self._quietly(self._maybe_apply_retention)

    @staticmethod
    def _keep_content(journal: Journal, budget: _Budget, state: State, content: Optional[bytes]) -> State:
        """``state`` with its content kept: written now, or held by the record already, which takes no room."""
        if state.digest in budget.kept and (journal.blob_dir / str(state.digest)).is_file():
            return replace(state, kept=True, note="")
        if content is None:
            return replace(state, kept=False, note=state.note
                           or "not kept: the checkpoint store of this session or call is full")
        journal.keep_blob(str(state.digest), content)
        budget.bytes -= len(content)
        budget.kept.add(str(state.digest))
        return replace(state, kept=True)

    def _record_before(self, ref: RunRef, server: str, tool: str, plan: Optional[Plan],
                       started: float = float("inf"), beside: Sequence[Snapshot] = ()) -> List[Pending]:
        """``beside``: the looks of the calls that may be changing files at this moment (_looks_beside)."""
        journal = Journal(self.root, ref.user_id, ref.session_id)
        pending: List[Pending] = []
        if plan is not None:
            # One file, one record: under the spelling its directory stores
            # (fs.spelled_on_disk), whatever spelling the call used.
            listings: Dict[str, List[str]] = {}
            named = plan.targets
            plan = Plan([Target(fs.spelled_on_disk(t.path, listings), t.with_contents,
                                fs.spelled_on_disk(t.contents_to, listings) if t.contents_to else None)
                         for t in named])
            if any(t.contents_to is not None and str(t.path) == str(t.contents_to) != str(asked.contents_to)
                   for t, asked in zip(plan.targets, named)):
                # One entry under both names: no state of it differs, so no row could tell what to put back.
                plan, tool = None, f"{tool} (not recorded: {_RESPELLED})"
        with self._lock(journal.directory):
            forgot = self._forgotten.get(str(journal.directory))
            if forgot is not None and started <= forgot:
                return []         # the person deleted the session while this call was under way
            with journal.connect(create=True) as conn:
                seq = Journal.turn_seq(conn, ref.turn, create=True)
                # Room for this call first: the turn being recorded is the one most
                # likely to be undone, so older turns give way to it.
                forgotten = Journal.prune(conn, self.max_checkpoints, self.max_session_bytes, keep_seq=seq,
                                          wanted=self._estimate(plan, conn, seq), at_most=self.max_call_bytes)
                room = max(0, self.max_session_bytes - Journal.kept_bytes(conn))
                budget = _Budget(self.max_entries_per_call, min(self.max_call_bytes, room), Journal.kept_digests(conn))
                if plan is None:
                    Journal.note_untracked(conn, seq, tool)
                else:
                    for target in plan.targets:
                        self._record_target(journal, conn, seq, server, tool, target, budget, pending, beside)
            # Committed: counted now, and nothing after this may fail the call's
            # result -- rows recorded but reported "unrecorded" had no post hook.
            self._await_after(pending, +1)
            if forgotten:
                self._quietly(journal.collect_blobs)
        self._quietly(self._maybe_apply_retention)
        return pending

    def _give_back_count(self, work: "asyncio.Future") -> None:
        if work.cancelled() or work.exception() is not None:
            return
        self._await_after(work.result() or [], -1)

    def _estimate(self, plan: Optional[Plan], conn: Any, seq: int) -> Dict[str, int]:
        """What recording ``plan`` keeps, digest -> size, when the record may lack the
        room for it, else nothing: only then are the files read once more, to tell
        what an older turn keeps already. A path this turn has recorded already keeps
        nothing new: counted again, it made older turns give way for room that was
        never needed."""
        if plan is None:
            return {}
        sizes: Dict[Path, int] = {}
        entries = self.max_entries_per_call
        for target in plan.targets:
            paths = [target.path]
            if target.with_contents and fs.fingerprint(target.path).kind == DIR:
                found, complete = fs.walk(target.path, entries)
                if not complete:
                    continue          # recorded as one directory, nothing kept
                paths.extend(found)
            for path in paths:
                entries -= 1
                if Journal.change_id(conn, seq, str(path)) is not None:
                    continue
                try:
                    info = os.lstat(path)
                except OSError:
                    continue
                # A directory keeps no bytes; its st_size (64 KB for a big one) made
                # older turns give way for nothing.
                if info.st_size <= self.max_file_bytes and not stat.S_ISDIR(info.st_mode):
                    sizes[path] = info.st_size
        if Journal.kept_bytes(conn) + min(sum(sizes.values()), self.max_call_bytes) <= self.max_session_bytes:
            return {}
        return {str(fs.fingerprint(path).digest): size for path, size in sizes.items()}

    def _record_target(self, journal: Journal, conn: Any, seq: int, server: str, tool: str,
                       target: Target, budget: _Budget, pending: List[Pending], beside: Sequence[Snapshot]) -> None:
        paths: List[Tuple[Path, str]] = [(target.path, "")]
        if target.with_contents and fs.fingerprint(target.path).kind == DIR:
            entries, complete = fs.walk(target.path, budget.entries)
            if not complete:
                note = (f"a directory of more than {self.max_entries_per_call} entries; "
                        "its contents were not kept")
                self._record_path(journal, conn, seq, server, tool, target.path, budget, pending, beside, note)
                if target.contents_to is not None:
                    self._record_path(journal, conn, seq, server, tool, target.contents_to, budget, pending, beside)
                return
            paths.extend((entry, "") for entry in entries)
            if target.contents_to is not None:
                paths.extend((target.contents_to / entry.relative_to(target.path), "") for entry in entries)
        for path, note in paths:
            self._record_path(journal, conn, seq, server, tool, path, budget, pending, beside, note)

    def _record_path(self, journal: Journal, conn: Any, seq: int, server: str, tool: str, path: Path,
                     budget: _Budget, pending: List[Pending], beside: Sequence[Snapshot], note: str = "") -> None:
        key = str(path)
        existing = Journal.change_id(conn, seq, key)
        if existing is not None:
            # Recorded earlier in this turn: the state before stays the one from
            # then. But if the path is no longer what the last call left, someone
            # changed it in between -- and a rewind would take that with it.
            # Not while a call that changed it is still to report what it left:
            # a sub-agent's call in the same step writes before its caller's
            # post hook has recorded the caller's own write. Nor when the look of
            # a call beside this one still found what the last call left: it
            # changed since then, and that call's look after will say.
            left = None if self._awaited(journal, existing) else Journal.after_of(conn, existing)
            if left is not None and not fs.fingerprint(path).same(left) \
                    and not any(look.saw(path, left) for look in beside):
                Journal.mark_outside(conn, existing, "it was changed outside the agent's file tools "
                                                     "while the turn was running")
            pending.append(Pending(journal.user_id, journal.session_id, existing, key, created=False))
            return
        budget.entries -= 1
        state, content = fs.snapshot(path, min(self.max_file_bytes, budget.bytes))
        if note:
            state = replace(state, kept=False, note=note)
        elif state.kind in WITH_CONTENT:
            fits = (state.size or 0) <= self.max_file_bytes
            state = self._keep_content(journal, budget, replace(state, note="") if fits else state, content)
        change_id = Journal.add_change(conn, seq, key, server, tool, state)
        pending.append(Pending(journal.user_id, journal.session_id, change_id, key, created=True, before=state))

    def _awaited(self, journal: Journal, change_id: int) -> bool:
        with self._awaiting_guard:
            return self._awaiting.get((str(journal.directory), change_id), 0) > 0

    def _awaited_by_others(self, journal: Journal, item: Pending) -> bool:
        """Whether a call besides ``item``'s own still has to report on its row:
        dropped as "changed nothing", that call's change had no record left."""
        with self._awaiting_guard:
            return self._awaiting.get((str(journal.directory), item.change_id), 0) > 1

    def _await_after(self, pending: List[Pending], delta: int) -> None:
        """Count the calls whose post hook is still to come, per change."""
        with self._awaiting_guard:
            for item in pending:
                key = (str(Journal(self.root, item.user_id, item.session_id).directory), item.change_id)
                count = self._awaiting.get(key, 0) + delta
                if count > 0:
                    self._awaiting[key] = count
                else:
                    self._awaiting.pop(key, None)

    def _record_after(self, pending: List[Pending]) -> None:
        if not pending:
            return
        journal = Journal(self.root, pending[0].user_id, pending[0].session_id)
        dropped = False
        with self._lock(journal.directory):
            try:
                with journal.connect() as conn:
                    for item in pending:
                        after = fs.standing(Path(item.path))
                        before = Journal.before_of(conn, item.change_id)
                        if before is None:
                            continue
                        if item.created and (item.before or before).untouched(after) \
                                and not self._awaited_by_others(journal, item):
                            Journal.drop_change(conn, item.change_id)   # the call changed nothing here
                            dropped = True
                        else:
                            Journal.set_after(conn, item.change_id, after)
                    if dropped:
                        Journal.drop_empty_turns(conn)
            finally:
                # Once what it left is written (or failed to be): a call that
                # looks in between compares against this call's state.
                self._await_after(pending, -1)
            if dropped:
                journal.collect_blobs()

    # --- retention (opt-in) ------------------------------------------------

    async def _settle_looks(self, user_id: str, session_id: str) -> None:
        dead = self._dead_looks(user_id, session_id)
        if dead:
            await asyncio.to_thread(self._drop_looks, dead, "the run stopped before it reported back")
