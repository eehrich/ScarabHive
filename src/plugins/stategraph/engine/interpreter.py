"""One machine instance ("frame"): UML run-to-completion semantics (docs/stategraph_design.md §3).

A frame owns a machine's context, its active configuration (a chain from a
top-level state down to the active leaf), its step counter and visit counts.
The run's root machine is one frame; every submachine activity starts a nested
frame whose journal keys carry the parent's activity key as prefix, so all
keys of a run stay deterministic (§5.2).

Layout: ``Frame`` runs the frame (``execute``, the event loop) over mixins of
``frame_base.FrameBase`` (machine, params, scope, view, errors, vars): ``frame_ending``
(resources, a fork's swap, finally on every end) and ``frame_moves`` (dispatch, guards,
transitions, entering and leaving states).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Optional

import jsonschema

from plugins.stategraph.kinds import ActivityError
from plugins.stategraph.model.code import (
    CodeError,
    jsonable,
)
from plugins.stategraph.model.spec import (
    TRIGGER_DONE,
    TRIGGER_ERROR,
    is_expression,
)

from .activity import ActivityRun, ReplayDivergence, RunAbort
from .frame_base import UNCATCHABLE, Event, MachineFailed, _TransitionFailed, bind_params
from .frame_ending import FrameEnding
from .frame_moves import FrameMoves
from .machine import Node


@dataclass
class FrameResult:
    status: str                         # succeeded | failed
    output: Any
    final_state: Optional[str]
    error: Optional[dict[str, Any]] = None
    exception: Optional[BaseException] = None  # the original exception behind ``error``, in this process only


def output_misfit(output: Any, schema: dict[str, Any]) -> Optional[str]:
    """Why a final's output does not fit ``output_schema``, naming the first failing path; None when it fits."""
    try:
        jsonschema.validate(output, schema)
    except jsonschema.ValidationError as exc:
        where = "/".join(str(part) for part in exc.absolute_path) or "(the output itself)"
        return f"{where}: {exc.message}"
    return None


class Frame(FrameEnding, FrameMoves):
    """A frame: its run (execute) and its event loop; the parts it stands on are FrameBase,
    FrameEnding and FrameMoves."""

    # ------------------------------------------------------------ run
    async def execute(self) -> FrameResult:
        self.run.frame_started(self)
        try:
            try:
                await self._check_machine_params()
                await self._open_resources()
                self._init_vars()
                await self._enter_initial()
                self.run.initial_entered(self)  # its guards, for a replay (PROD-1)
                # the watchpoints' values where the frame starts: a change in its first step is one
                await self.run.debugger.after_step(self.run, self, silent=True)
                self.run.persist()  # the stored view names the initial state while its first activity runs
                while True:
                    if self.run.forking is self:  # a fork's root: its resources before anything of this step runs
                        await self._at_fork_point()
                    # the states the last transition left -- also the initial one's, whose initial pseudostate
                    # can lead out of a composite -- before the target's do (§3.10)
                    await self._run_pending_finally()
                    self.run.stop_past_journal(self)
                    leaf = self.leaf
                    if leaf is None:
                        raise MachineFailed(self.pending_error or self._error("no_transition", "no active state", None))
                    if leaf.is_final and leaf.parent is None and self.pending_error is None:
                        result = self._finish(leaf)
                        # a failed final ends the frame failed: its finally activities see why (ending.error)
                        await self._finalize("finished" if result.status == "succeeded" else "failed", result.error)
                        return result
                    event = await self._next_event()
                    await self._dispatch(event)
                    await self.run.after_step(self)
            except MachineFailed as failed:
                self.run.trace(self, "failed", state=self.leaf.name if self.leaf else None, data=failed.error)
                await self._finalize("failed", failed.error)
                return FrameResult("failed", None, self.leaf.name if self.leaf else None, failed.error,
                                   failed.exception)
            except RunAbort as abort:
                try:
                    await self._finalize("failed", abort.error)
                except asyncio.CancelledError:
                    if not self.run.may_finalize():
                        raise
                    # a terminate during these finally activities: the abort came first, and it ends the run
                raise abort
            except asyncio.CancelledError:
                if self.run.may_finalize():  # not on a halt: a resume ends the frame then
                    await self._finalize("cancelled", self._cancel_error())
                raise
        finally:
            self.run.frame_ended(self)

    async def _enter_initial(self) -> None:
        try:
            await self._enter_to(self.machine.initial, None)
        except _TransitionFailed as failed:
            raise MachineFailed(self._error(failed.type, failed.message, failed.state, data=self._guard_data(),
                                            location=failed.location)) from None

    async def _check_machine_params(self) -> None:
        """Each ``type: machine`` param's value checked as a chosen machine is (Run.chosen_machine) -- found, one
        this run may run, valid, implementing the param's interface -- before anything of the frame runs: an error
        in the data shows where it is handed in, not halfway through. A null or empty value is no machine.

        A submachine's ``type: llm_profile`` params too, as it starts (the root's: RunManager.start) -- not in a
        replay, whose steps ran on a profile that may be gone."""
        check = self.run.llm_profile_misfit
        if check is not None and self is not self.run.root and self.prefix not in self.run.frontier:
            problem = check(self.machine.spec.params, self.params, self.machine.id)
            if problem:
                raise MachineFailed(self._error("params_invalid", problem, None))
        for name, param in self.machine.spec.params.items():
            value = self.params.get(name)
            if param.type != "machine" or value in (None, ""):
                continue
            try:
                await self.run.chosen_machine(value, self.machine.interfaces.get(param.implements or "", ""))
            except ActivityError as exc:
                raise MachineFailed(self._error("params_invalid", f"{self.machine.id}.{name}: {exc.message}", None,
                                                data=exc.data)) from exc

    def _finish(self, leaf: Node) -> FrameResult:
        status = leaf.spec.status or "succeeded"
        output = self._final_output(leaf)
        schema = self.machine.spec.output_schema
        if status == "succeeded" and schema is not None:
            problem = output_misfit(output, schema)
            if problem:
                raise MachineFailed(self._error("schema_invalid", f"{leaf.name}.output does not fit the machine's "
                                                f"output_schema: {problem}", leaf.name, data=output))
        self.run.trace(self, "final", state=leaf.name, data={"status": status})
        error = None if status == "succeeded" else self._error("final", f"ended in the failed final state "
                                                                        f"{leaf.name}", leaf.name)
        return FrameResult(status, output, leaf.name, error)

    def _final_output(self, leaf: Node) -> Any:
        if leaf.spec.output is None:
            return None
        try:
            rendered = self.machine.namespace.render(leaf.spec.output, self.scope(), f"{leaf.name}.output")
        except CodeError as exc:
            raise MachineFailed(self._error("template_failed", exc.message, leaf.name, location=exc.location)) from exc
        try:
            return jsonable(rendered)
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:  # e.g. a dict with tuple keys
            raise MachineFailed(self._error("not_serialisable", f"{leaf.name}.output is not JSON data: {exc}",
                                            leaf.name)) from exc

    async def _next_event(self) -> Event:
        leaf = self.leaf
        assert leaf is not None
        if self.pending_error is not None:
            error, self.pending_error = self.pending_error, None
            return Event(TRIGGER_ERROR, error=error)
        if leaf.is_final:  # a nested final completes its composite; its output is out
            try:
                out = self._final_output(leaf)
            except MachineFailed as failed:
                return Event(TRIGGER_ERROR, error=failed.error)
            return Event(TRIGGER_DONE, source=leaf.parent, out=out)
        if not self._enter_hooked:  # once per entry, not again after every event a wait state discards
            self._enter_hooked = True
            await self.run.hook("enter", self, leaf)
        if leaf.kind is not None:
            act = ActivityRun(self, leaf.name, self.key(), self.state_path(leaf), raw=leaf.activity_raw or {},
                              visit=self.visits.get(leaf.name, 1), finalizer=self.finalizer)
            try:
                out = await act.execute(leaf.kind, leaf.activity)
            except ActivityError as exc:
                return Event(TRIGGER_ERROR, error={**exc.as_dict(), "state": leaf.name}, activity=act.meta,
                             replayed=bool(act.meta.get("replayed")), exception=exc.original)
            return Event(TRIGGER_DONE, out=out, activity=act.meta, replayed=bool(act.meta.get("replayed")))
        if self.is_timer(leaf) or self.is_wait_state(leaf):
            timer = self.is_timer(leaf)
            raw = leaf.spec.after if timer else leaf.spec.timeout
            try:
                seconds = self.duration(raw, f"{leaf.name}.{'after' if timer else 'timeout'}")
            except CodeError as exc:
                return Event(TRIGGER_ERROR, error=self._error("template_failed", exc.message, leaf.name,
                                                              location=exc.location))
            # its time up: a timer's completion, a wait's wait_timeout (a journaled timer row: a replay does not wait)
            name, data, replayed, timed_out = await self.run.wait_event(self, leaf, seconds)
            if timed_out and timer:
                return Event(TRIGGER_DONE, replayed=replayed)
            if timed_out:
                within = f"{seconds:g}s" if is_expression(raw) else raw
                return Event(TRIGGER_ERROR, error=self._error("wait_timeout", f"{leaf.name}: no event within "
                                                              f"{within}", leaf.name), replayed=replayed)
            return Event(name, data=data, replayed=replayed)
        return Event(TRIGGER_DONE)  # a state without do completes right after entry


__all__ = ["Event", "Frame", "FrameResult", "MachineFailed", "ReplayDivergence", "RunAbort", "UNCATCHABLE",
           "bind_params"]
