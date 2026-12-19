"""A frame's resources and its way out: opening them, a fork's swap, the finalizers and
the finally activities, on every end."""

from __future__ import annotations

import asyncio
import copy
import logging
import re
from typing import TYPE_CHECKING, Any, Optional

from plugins.stategraph.kinds import ActivityError, parse_activity
from plugins.stategraph.model.code import (
    CodeError,
)

from .activity import ActivityRun, RunAbort
from .frame_base import FrameBase, MachineFailed

logger = logging.getLogger("plugins.stategraph.engine.interpreter")  # its logger before the split

if TYPE_CHECKING:
    from .interpreter import Frame


#: A finally or close activity without its own timeout gets this long while the run is being cancelled.
FINALLY_CANCEL_TIMEOUT = 60.0

#: How often a running finally looks whether the run's ending began elsewhere (a resumed terminate carried out
#: in another branch reaches it without a cancel): from then on the bound counts.
_WATCH_ENDING = 0.25

async def _stopped(work: "asyncio.Future[Any]") -> bool:
    """Cancel ``work`` and wait until it has ended -- a finally's task must not outlive the run's end.
    Returns whether a cancel reached the caller meanwhile."""
    work.cancel()
    cancelled = False
    while not work.done():
        try:
            await asyncio.wait({work})
        except asyncio.CancelledError:
            cancelled = True
    if not work.cancelled():
        work.exception()  # retrieved: no "exception was never retrieved" warning
    return cancelled

def _swap_pairs(old: Any, new: Any, whole: bool = True) -> list[tuple[Any, Any]]:
    """(old, new) pairs that turn a source's resource value into the fork's: the whole value, and inside an object or
    a list each distinctive string (6+ characters) that has a counterpart in the new one -- not the objects inside
    it: a small one (``[1]``, ``{"ro": false}``) would also replace unrelated data."""
    if old == new:
        return []
    if isinstance(old, str):
        return [(old, new)] if len(old) >= 6 and isinstance(new, str) else []
    pairs: list[tuple[Any, Any]] = []
    if isinstance(old, (dict, list)) and old:
        if whole:
            pairs.append((old, new))
        if isinstance(new, type(old)):
            keys = [key for key in old if key in new] if isinstance(old, dict) else range(min(len(old), len(new)))
            for key in keys:
                pairs.extend(_swap_pairs(old[key], new[key], whole=False))
    return pairs

def _swapped(value: Any, pairs: list[tuple[Any, Any]]) -> Any:
    """``value`` with each old value of ``pairs`` replaced by its new one: equal objects and lists whole, strings
    inside strings in ONE pass -- a new value that contains an old one (``ns_x`` -> ``ns_x_f``) is not replaced
    again."""
    whole = [(old, new) for old, new in pairs if not isinstance(old, str)]
    strings = {old: new for old, new in pairs if isinstance(old, str)}
    pattern = re.compile("|".join(re.escape(old) for old in sorted(strings, key=len, reverse=True))) if strings else None

    def walk(item: Any) -> Any:
        for old, new in whole:
            if item == old:
                return new
        if isinstance(item, str):
            return pattern.sub(lambda match: strings[match.group(0)], item) if pattern else item
        if isinstance(item, dict):
            return {key: walk(inner) for key, inner in item.items()}
        if isinstance(item, list):
            return [walk(inner) for inner in item]
        return item

    return walk(value)


class FrameEnding(FrameBase):
    """A frame's resources and its way out: opening them, a fork's swap, the finalizers and
    the finally activities, on every end."""

    async def _open_resources(self: "Frame") -> None:
        """Open this machine's resources in declaration order. A forked run's root frame opens them at its fork
        point instead (``_at_fork_point``): until then -- its replayed prefix -- they read as the source's history
        had them."""
        if self.parent is None and self.run.fork_point:  # a fork's root (at 0 there is no prefix: it opens now)
            chain = self.run.resource_chain
            self._chain_passed = sum(1 for entry in chain if entry["until"] <= 0)  # held before step 0: never
            first = (chain[self._chain_passed]["values"] if self._chain_passed < len(chain)
                     else self.run.resource_sources)
            self.resources = {name: first.get(name) for name in self.machine.spec.resources}
            self.run.forking = self  # until its fork point -- also without resources: no live part, no finally
            return
        await self._open_each()

    async def _at_fork_point(self) -> None:
        """A fork's root frame before its step's work (the finally of the states left included): where a run of the
        chain it was forked from forked its own, its values change to that run's -- as they did there; at its own
        fork point (§5.6) its resources open -- ``fork`` hooks with the ctx the source had there -- and the values
        of every run before it, in ctx and vars, become the fork's: the live part names its own external state."""
        chain = self.run.resource_chain
        while self._chain_passed < len(chain) and self.step >= chain[self._chain_passed]["until"]:
            self._chain_passed += 1
            later = chain[self._chain_passed]["values"] if self._chain_passed < len(chain) else self.run.resource_sources
            self.resources = {name: later.get(name) for name in self.machine.spec.resources}
            self._swap_from([entry["values"] for entry in chain[:self._chain_passed]])
        leaf = self.leaf
        if (leaf is not None and leaf.is_final and leaf.parent is None and self.pending_error is None
                and not self._pending_finally):
            return  # a fork point on a top-level final: the fork ends at once and opens nothing (_finalize)
        if self.step >= (self.run.fork_point or 0):
            older = [self.run.resource_sources, *(entry["values"] for entry in chain)]
            self.resources = {}
            self._fork_opening = True
            try:
                await self._open_each()
            except BaseException:  # a fork hook failed (or a terminate stopped it): ctx and vars name what did open
                try:
                    self._swap_from(older)
                except MachineFailed:
                    self.vars = {}
                raise
            self.run.forking = None  # its live part begins
            self._swap_from(older)

    def _swap_from(self, older: list[dict[str, Any]]) -> None:
        """Every value of ``older`` resources in ctx becomes the current one (whole values, and 6+-character strings,
        inside longer ones too -- in one pass), and vars are rendered anew."""
        pairs = [pair for name, value in self.resources.items() for values in older if name in values
                 for pair in _swap_pairs(values[name], value)]
        if pairs:
            swapped = copy.deepcopy(_swapped(self.ctx, pairs))  # a copy: no object shared with resources
            self.ctx.clear()
            self.ctx.update(swapped)
        self._init_vars()

    async def _open_each(self: "Frame") -> None:
        sources = self.run.resource_sources if self.parent is None else {}
        for name, resource in self.machine.spec.resources.items():
            if resource.fork is not None and name in sources:
                raw, hook, extra = resource.fork, "fork", {"fork_source": sources[name]}
            else:
                raw, hook, extra = resource.open, "open", {}
            kind, spec = parse_activity(raw)
            act = ActivityRun(self, None, f"{self.prefix}r.{name}", self._own_path(f"resources/{name}/{hook}"),
                              raw=raw, extra_scope=extra, finalizer=self.finalizer)
            try:
                self.resources[name] = await act.execute(kind, spec)
            except ActivityError as exc:
                failure = {**exc.as_dict(), "state": None}
                failure["message"] = f"resources.{name}: {exc.message}"
                raise MachineFailed(failure) from exc

    async def _run_pending_finally(self: "Frame") -> None:
        """The finally activities of the states the last transition left: after it committed, innermost first.

        A cancel that arrives meanwhile lets the running one finish; then the frame ends as cancelled and the rest
        runs in its finalization -- where its journal ends: a replay takes no time, so a cancel that reaches one
        takes effect at the point the crashed run had reached. The frame replays on as far as that and ends
        there (§3.10), instead of ending in states the crashed run had already left.
        """
        while self._pending_finally:
            node, error, key = self._pending_finally[0]
            arrived = await self._run_finally(node.spec.finally_, key, f"{self.state_path(node)}/finally", node.name,
                                              "transition", error)
            self._pending_finally.pop(0)
            if arrived:
                if not self.run.in_journal(self):
                    raise asyncio.CancelledError()
                self.ending_only = True
                if self.prefix:  # the frames it replays into below it end within the bound, as the cancel reached it
                    self.run.cancelled_below.add(self.prefix[:-1])

    def _finalizers(self, reason: str, error: Optional[dict[str, Any]], *, only_close: bool = False
                    ) -> list[tuple[Any, ...]]:
        """What a frame's end runs, in order: the pending finally activities, the finally of every state still
        active (innermost first), the machine's finally, the resources' close (reverse order).

        The end's keys carry its reason (``end.<reason>.<state>``, ``end.<reason>.finally``,
        ``end.<reason>.close.<resource>``): a resumed frame that ends another way than the crashed one (§3.10)
        runs its own finally activities instead of meeting the other ending's.
        """
        steps: list[tuple[Any, ...]] = [
            (node.spec.finally_, key, f"{self.state_path(node)}/finally", node.name, "transition", pending_error)
            for node, pending_error, key in self._pending_finally]
        self._pending_finally = []
        end = f"{self.prefix}end.{reason}"
        steps += [(node.spec.finally_, f"{end}.{node.name}", f"{self.state_path(node)}/finally", node.name, reason,
                   error) for node in reversed(self.config) if node.spec.finally_ is not None]
        if only_close:  # a fork's root without a live part (_finalize)
            steps = []
        elif self.machine.spec.finally_ is not None:
            steps.append((self.machine.spec.finally_, f"{end}.finally", self._own_path(f"{self.machine.id}.finally"),
                          None, reason, error))
        for name in reversed(list(self.resources)):
            close = self.machine.spec.resources[name].close
            if close is not None:
                steps.append((close, f"{end}.close.{name}", self._own_path(f"resources/{name}/close"), None,
                              reason, error))
        return steps

    def _cancel_error(self) -> Optional[dict[str, Any]]:
        """``ending.error`` of a cancelled frame: set when limits.timeout ended the run, None on a terminate."""
        return self._error("timed_out", "the run exceeded limits.timeout", None) if self.run.timed_out else None

    async def _finalize(self, reason: str, error: Optional[dict[str, Any]]) -> None:
        """What runs once when this frame ends (§3.10): its finally activities and its resources' close.

        How it ends is journaled first (``<frame>end``). A resumed frame that the run's terminate had ended
        ends that way again, even where the replay reaches another end (a terminate that came while the
        transition into a final state ran a finally left no live step to be carried out at); and a frame
        reaching its end while a journaled terminate waits to be carried out ends as cancelled.

        A terminate that arrives while these run does not cut them: each finishes, within the cancel bound.
        Then a frame that had finished or failed keeps that outcome at the root, and a nested one passes the
        terminate on to its parent. Only a halt -- the process stops, or it lost the run -- stops them.
        """
        if self._finalized:
            return
        if not self.run.may_finalize():
            raise asyncio.CancelledError()
        self._finalized = True
        # a fork's root that never began its live part (it ended before its fork point, or its fork hooks failed):
        # its source ran this end's finally already -- against the state its ctx names, which is the source's. It
        # closes only what it opened itself.
        replayed_only = self.run.forking is self
        if replayed_only:
            self.run.forking = None
            if not self._fork_opening:
                self.resources = {}  # it held the source's values: nothing of its own to close
        computed, key = reason, f"{self.prefix}end"
        end = self.run.ends.get(key)
        if end is not None and end.get("reason") == "cancelled" and not end.get("terminated") and not self.ending_only:
            end = None  # a local cancel (a fail-fast join, an activity timeout) is not journaled: decide anew
        if end is not None:
            # a journal from before 2026-09-26, when a failed final ended its frame 'finished': that end stands, so
            # its end.finished.* keys match again
            legacy = (end.get("reason"), computed) == ("finished", "failed") and (error or {}).get("type") == "final"
            reason, error = str(end.get("reason")), end.get("error")
            if reason != computed and "cancelled" not in (reason, computed) and not legacy:
                raise self.run.diverged(f"{key}: the frame ended {reason} in the recorded run and {computed} now (a "
                                        "guard, action or template is not deterministic, or the definition changed)")
        else:
            if self.run.cancel_pending and not self.finalizer:  # the journaled terminate came before this end
                self.run.carry_out_cancel()
                reason, error = "cancelled", self._cancel_error()
            end = {"reason": reason, "error": error,
                   "terminated": reason == "cancelled" and self.run.cancelled and not self.finalizer}
            self.run.ends[key] = end
            self.run.write("trace", key, state=self.leaf.name if self.leaf else None, status="end",
                           data={**end, "frame": self.prefix, "machine": self.machine.id})
        if reason == "cancelled":
            self._terminating = True
        arrived = False
        for step in self._finalizers(reason, error, only_close=replayed_only):
            if not self.run.may_finalize():
                raise asyncio.CancelledError()
            arrived = await self._run_finally(*step) or arrived
        if reason == "cancelled":
            if computed == "cancelled":
                return  # the caller raises on
            if end.get("terminated") and not self.run.cancelled:
                self.run.carry_out_cancel()
            raise asyncio.CancelledError()  # it ended cancelled before the crash: so it does now
        if arrived or (self.run.ending and not self.finalizer):  # the terminate came during this end -- or a
            if self.parent is not None:                              # sibling carried it out meanwhile
                if self.run.cancel_pending:
                    self.run.carry_out_cancel()
                raise asyncio.CancelledError()  # a nested frame passes it on: its parent is terminated
            self.run.cancel_pending = False  # the root had ended: its outcome stands
            task = asyncio.current_task()
            if arrived and task is not None and task.cancelling():
                task.uncancel()

    async def _run_finally(self: "Frame", raw: dict[str, Any], key: str, path: str,
                           state: Optional[str], reason: str,
                           error: Optional[dict[str, Any]]) -> bool:
        """One finally or close activity, journaled like any activity; a failure is traced, never raised.

        A terminate that arrives meanwhile does not cut it: it runs on, within the cancel bound, and the result
        says whether one arrived. Only a halt -- the process stops, or it lost the run -- stops it; that raises
        once the activity has ended, so nothing of it writes after the run.
        """
        kind, spec = parse_activity(raw)
        act = ActivityRun(self, state, key, path, raw=raw, finalizer=True, ending_only=False,  # the ending runs live
                          extra_scope={"ending": {"reason": reason, "state": state, "error": error}})
        try:  # an expression that gives no timeout leaves the bound (one that fails, fails the activity below)
            own = self.duration(spec.timeout, f"{path}.do.timeout")
        except CodeError:
            own = None
        bound = None if own is not None else FINALLY_CANCEL_TIMEOUT  # its own timeout bounds it anyway
        # (an agent run gets its stop grace after either, backend.AGENT_STOP_GRACE)
        loop = asyncio.get_running_loop()
        work = asyncio.ensure_future(act.execute(kind, spec))
        arrived = False
        deadline: Optional[float] = None
        try:
            while not work.done():
                if (self._terminating or self.run.ending or self.run.cancel_reached(self)) and bound and deadline is None:
                    deadline = loop.time() + bound
                if deadline is not None and loop.time() >= deadline:
                    raise TimeoutError()
                wait = None if not bound else _WATCH_ENDING if deadline is None else deadline - loop.time()
                try:
                    await asyncio.wait({work}, timeout=wait)
                except asyncio.CancelledError:
                    if not self.run.may_finalize():
                        raise
                    self._terminating = arrived = True  # a terminate: this one still finishes, within the bound
                    continue
            try:
                work.result()
            except asyncio.CancelledError as exc:  # it cancelled itself (say, a caller whose token was cancelled)
                if not self.run.may_finalize():
                    raise
                raise ActivityError("cancelled", f"{path}: cancelled") from exc
        except asyncio.CancelledError:
            await _stopped(work)
            raise
        except (ActivityError, RunAbort, TimeoutError) as exc:
            if isinstance(exc, ActivityError):
                failure = exc.as_dict()
            elif isinstance(exc, RunAbort):
                failure = dict(exc.error or {})
            else:
                if await _stopped(work):
                    arrived = True  # a halt meanwhile stops the next one (_finalize checks before each)
                failure = {"type": "timeout", "message": f"no result within {bound:g}s while the run was cancelled"}
                act.cut(failure)  # its outcome: a resume does not start it again
            self.run.trace(self, "finally_failed", state=path, data={"key": key, "error": failure})
            logger.warning("stategraph run %s: %s failed: %s", self.run.id, path, failure.get("message"))
        return arrived
