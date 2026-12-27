"""A run once it exists: reading it and its journal, stopping, pausing and forking it, its events and callbacks
-- in this process or the one that holds it."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any, Optional

from .engine.debugger import UnknownState
from .engine.journal import TERMINAL_STATUSES, resumable_failure, utc_now
from .engine.machine import CompileError
from .engine.run_constants import LEASE_SECONDS, REMOTE_CONTROLS
from .engine.run_history import NotRewindable, ended_without_outcome, key_steps, rewound_rows
from .model.loader import load_snapshot
from . import service_common
from .service_base import ServiceBase
from .service_common import (
    _RUN_ID,
    JOURNAL_KINDS,
    RUN_STATUSES,
    EventOutcomeUnknown,
    ServiceError,
    _check_control_args,
    _check_steps,
    _check_tags,
    _digest,
    _is_int,
    _required,
    _stopped,
    _utc_in,
)

logger = logging.getLogger("plugins.stategraph.service")  # one logger for the service, as before the split


class RunControl(ServiceBase):
    """A run once it exists: reading it and its journal, stopping, pausing and forking it, its events and
    callbacks -- in this process or the one that holds it."""

    async def _await_end(self, run_id: str, timeout: float) -> None:
        """Until the run's task here -- or another process's run, by its row -- has ended, at most ``timeout``
        seconds (the run itself is never cancelled)."""
        live = self.runs.live.get(run_id)
        if live is None:
            deadline = time.monotonic() + timeout
            while ((self.run_store.get_run(run_id) or {}).get("status") not in TERMINAL_STATUSES
                   and time.monotonic() < deadline):
                await asyncio.sleep(0.2)
            return
        try:
            await asyncio.wait_for(asyncio.shield(live.task), timeout)
        except asyncio.TimeoutError:
            logger.info("stategraph: run %s still ends after %.0fs (finally activities)", run_id, timeout)

    async def _control_elsewhere(self, run_id: str, action: str) -> bool:
        """Hand ``action`` to the process that holds the run (it looks each second): whether one holds it. One that
        does not take it within CONTROL_WAIT gets it withdrawn, and the caller hears so."""
        request = {"action": action, "id": os.urandom(6).hex()}  # its own: a withdraw leaves another's alone
        asked = self.run_store.request_control(run_id, request, now=utc_now()) if action in REMOTE_CONTROLS else ""
        if asked == "open":
            raise ServiceError(409, f"run {run_id}: another control request waits for the process that holds it; "
                                    "try again in a moment")
        if asked != "requested":
            return False
        try:
            deadline = time.monotonic() + service_common.CONTROL_WAIT
            while (self.run_store.get_run(run_id) or {}).get("control") == request and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
        finally:  # not taken in time, or the asker stopped: taken back, so no later resume meets it
            withdrawn = self.run_store.withdraw_control(run_id, request)
        if withdrawn:
            raise ServiceError(409, f"run {run_id} is held by {(self.run_store.get_run(run_id) or {}).get('owner')},"
                                    f" which did not take the {action} within {service_common.CONTROL_WAIT:.0f}s")
        return True

    async def _event_elsewhere(self, run_id: str, name: str, data: Any, frame: Optional[str], *,
                               request_id: Optional[str] = None) -> Optional[dict[str, Any]]:
        """Hand an event to the process that holds the run (it looks each second) and wait for what it made of it:
        its answer, or None when no process holds a live lease on the run. ``request_id`` names the request, for a
        caller that asks runs.db afterwards whether it was taken (``control_answer``)."""
        request = {"action": "event", "id": request_id or os.urandom(6).hex(), "name": name, "data": data,
                   "frame": frame}
        asked = self.run_store.request_control(run_id, request, now=utc_now())
        if asked == "open":
            raise ServiceError(409, f"run {run_id}: another control request waits for the process that holds it; "
                                    "try again in a moment")
        if asked != "requested":
            return None
        answer: dict[str, Any] = {}
        try:
            deadline = time.monotonic() + service_common.CONTROL_WAIT
            while time.monotonic() < deadline:
                answer = self.run_store.control_answer(run_id, request["id"]) or {}
                if "accepted" in answer:  # not the mark that it was taken: what came of it
                    return answer  # its holder cleared the request before it answered: nothing to take back
                await asyncio.sleep(0.1)
        finally:  # not taken in time, or the asker stopped: taken back, so no later owner meets it
            if "accepted" not in answer:
                withdrawn = self.run_store.withdraw_control(run_id, request)
        owner = (self.run_store.get_run(run_id) or {}).get("owner")
        if withdrawn:
            raise ServiceError(409, f"run {run_id} is held by {owner}, which did not take the event within "
                                    f"{service_common.CONTROL_WAIT:.0f}s")
        answer = self.run_store.control_answer(run_id, request["id"]) or {}  # answered just before the withdraw
        if "accepted" in answer:
            return answer
        if not answer.get("taken"):  # a sweep or a new owner cleared it, or a holder that takes no events
            raise ServiceError(409, f"run {run_id}: the event did not reach the process that holds it (its lease ran "
                                    "out, another process took the run over, or it takes no events from elsewhere); "
                                    "send it again")
        raise EventOutcomeUnknown(409, f"run {run_id} is held by {owner}, which took the event but did not say "
                                       f"within {service_common.CONTROL_WAIT:.0f}s what came of it: read the run "
                                       "before sending it again")

    def _taken_elsewhere(self, run_id: str, request_id: str) -> bool:
        """Whether another process took the event request ``request_id`` and did not refuse it: its mark, or its
        answer that it accepted, is in runs.db."""
        try:
            answer = self.run_store.control_answer(run_id, request_id) or {}
        except Exception:  # the database that failed the call: what it cannot say, it did not take
            return False
        return bool(answer.get("taken") or answer.get("accepted"))

    async def _terminate_elsewhere(self, run_id: str, who: Optional[str] = None, *,
                                   reason: Optional[str] = None) -> None:
        """A run no process here runs: resume it into its termination, so its finally activities run (§3.10).

        A run that ended is left alone -- but for one that failed resumably, which a terminate closes for good
        (FEAT-8): cancelled, its error saying who closed it and on what it had stopped (its finally activities ran
        at the failure). One another process holds is refused (409). If it cannot be resumed at all (its definition
        no longer loads), it is marked cancelled without them, and its error says so.
        """
        row = self.run_store.get_run(run_id) or {}
        if row.get("status") == "failed" and resumable_failure(row.get("error")):  # its children stayed for a resume
            self._close(run_id, row, who)
            await self.end_children(run_id)  # no task ends here: on_finish does not see this end (FEAT-1)
            return
        if row.get("status") in ("succeeded", "failed", "cancelled"):
            return
        options = row.get("mocks") or {}
        try:
            async with self._callers_tiers(row):
                await self.runs.resume(run_id, cancel=True, backend_factory=None if options.get("mock_only")
                                       else self.backend_factory(), cancel_reason=reason)
        except CompileError as exc:
            self.runs.terminate_elsewhere(run_id, "terminated while interrupted; its finally activities did not "
                                                  f"run: its definition does not load ({exc})")
            await self.end_children(run_id)  # nor this one
        self._note(run_id, "terminated", who=who, why="terminate while no process ran it", was=row.get("status"))

    def _close(self, run_id: str, row: dict[str, Any], who: Optional[str]) -> None:
        """A run that failed resumably, closed: no resume runs it on (FEAT-8)."""
        owner = self.runs.owner
        if not self.run_store.take_lease(run_id, owner, utc_now(), now=utc_now()):
            raise ServiceError(409, f"run {run_id} is held by {row.get('owner')}; try again in a moment")
        error = row.get("error") or {}
        closed = {"type": "cancelled", "message": f"closed by {who or 'an operator'} after it stopped on a resumable "
                                                  f"failure ({error.get('type')}: {error.get('message') or ''})"[:2000],
                  "closed": {key: error.get(key) for key in ("type", "message", "state")}}
        if not self.run_store.update_run(run_id, fence=owner, status="cancelled", error=closed,
                                         finished_at=utc_now(), lease_until=""):
            raise ServiceError(409, f"run {run_id} was taken by another process meanwhile; try again")
        self._note(run_id, "closed", who=who, why="terminate of a run that failed resumably",
                   error=error.get("type"))

    async def _terminate(self, run_id: str, who: Optional[str], *, reason: Optional[str] = None) -> None:
        """Terminate a run wherever it is: here, in the process that holds it, or -- held by none -- here.
        ``reason``: named in its error (``terminated by <reason>``) when it ends here."""
        if run_id in self.runs.live:
            self.runs.control(run_id, "terminate", reason=reason)
            self._note(run_id, "terminate", who=who, why="control_run")
        elif not await self._control_elsewhere(run_id, "terminate"):  # none holds it: resumed into its end here
            await self._terminate_elsewhere(run_id, who, reason=reason)
        else:
            self._note(run_id, "terminate", who=who, why="handed to the process that holds it")

    async def end_children(self, run_id: str, *, interrupted_only: bool = False) -> None:
        """The runs a run that ended started from its call activities and that have not ended, terminated too
        (FEAT-1) -- a run_to_end child goes with its caller already; one started in the background would not.
        ``interrupted_only`` (the caller succeeded or failed for good): only the interrupted ones -- nobody resumes
        those any more; a live one started in the background goes on. Their error names the caller."""
        for child in self.run_store.children(run_id, unended=True):
            if child["status"] in TERMINAL_STATUSES or (interrupted_only and child["status"] != "interrupted"):
                continue
            try:
                await self._terminate(child["id"], f"run {run_id}", reason=f"its caller run {run_id} ending")
            except Exception:
                logger.warning("stategraph: child run %s of the terminated run %s not terminated", child["id"], run_id,
                               exc_info=True)

    def _control_children(self, run_id: str, action: str, _seen: Optional[set[str]] = None) -> None:
        """A pause or continue of a run here, passed on to the live runs it started from its call activities here,
        and to theirs (FEAT-1): a pause halts the whole tree at its next hooks. A continue reaches only a child that
        the caller's pause halted -- not one paused at its own breakpoint or by its own pause, nor one a step of its
        own drives. Nothing goes up: a child's pause is its own. Each run once: a resume by run_key makes its
        resumer the caller, and that may be its own child -- a cycle (RT-4)."""
        _seen = _seen if _seen is not None else set()
        if run_id in _seen:
            return
        _seen.add(run_id)
        if action == "pause":
            self._paused_by_caller &= set(self.runs.live)  # the ones that ended meanwhile
        for child in self.run_store.children(run_id, unended=True):
            live = self.runs.live.get(child["id"])
            if live is None or live.ctx.finished or live.ctx.cancelled:
                continue
            if action == "continue":
                passed = child["id"] in self._paused_by_caller
                self._paused_by_caller.discard(child["id"])
            else:  # paused already on its own: its own continue releases it, the caller's does not
                passed = not (live.ctx.status == "paused" or live.ctx.debugger.mode == "pause")
            if passed:
                try:
                    self.runs.control(child["id"], action)
                except Exception:
                    logger.warning("stategraph: %s of run %s not passed on to its child run %s", action, run_id,
                                   child["id"], exc_info=True)
                    continue
                if action == "pause":
                    self._paused_by_caller.add(child["id"])
            self._control_children(child["id"], action, _seen)  # its own children: the caller's pause reaches them all

    def list_runs(self, machine_id: Optional[str] = None, limit: int = 50, *, status: Optional[str] = None,
                  user_id: Optional[str] = None, all_users: bool = True,
                  before: Optional[str] = None, nested: bool = False,
                  tags: Optional[dict[str, Any]] = None, session: Optional[str] = None,
                  request: Optional[str] = None) -> list[dict[str, Any]]:
        """A page of the newest runs; ``before``: the last run id of the page before; ``nested``: also the runs the
        machine ran in as a submachine; ``tags``: only runs with all of these tags (FEAT-7); ``session``,
        ``request``: only the runs a chat session or request started (with the calls under the request)."""
        if status is not None and status not in RUN_STATUSES:
            raise ServiceError(422, f"status must be one of {', '.join(RUN_STATUSES)}, not {status!r}")
        _check_tags(tags)
        return self.run_store.list_runs(machine_id, limit=max(1, min(int(limit), 500)), status=status,
                                        user_id=user_id, all_users=all_users, before=before, nested=nested,
                                        tags=tags, session=session or None, request=request or None)

    def get_run(self, run_id: str, steps: int = 50, *, user_id: Optional[str] = None, after: Optional[int] = None,
                kinds: Optional[list[str]] = None, state: Optional[str] = None,
                frames: bool = False, bookkeeping: bool = True) -> dict[str, Any]:
        """A run and its journal rows: the last ``steps`` -- or, with ``after``, the first ``steps`` after that seq;
        only rows of ``kinds`` and of ``state`` when given; ``bookkeeping=False``: without the engine's own trace
        rows (journal_schema.BOOKKEEPING). ``frames``: with the submachine frames it started (``frames_started``: prefix,
        machine, path)."""
        self._run(run_id, user_id)
        _check_steps(steps)
        if after is not None and not (_is_int(after) and after >= 0):
            raise ServiceError(422, f"after must be a journal seq (0 or more), not {after!r}")
        unknown = sorted(set(kinds or ()) - set(JOURNAL_KINDS))
        if unknown or (kinds is not None and not isinstance(kinds, list)):
            raise ServiceError(422, f"kinds: a list of {', '.join(JOURNAL_KINDS)}, not {kinds!r}")
        if state is not None and not isinstance(state, str):
            raise ServiceError(422, f"state must be a state name, not {state!r}")
        try:
            row = self.runs.describe(run_id)
        except KeyError:
            raise ServiceError(404, f"no run {run_id!r}") from None
        if row["status"] == "failed":  # a resume takes it on (journal.resumable_failure): the panel's Restart and Close
            row["resumable"] = resumable_failure(row.get("error"))
        view = row.get("view") or {}
        row["accepts"] = [{"frame": f.get("prefix", ""), "state": f.get("state"), "events": f.get("accepts") or []}
                          for f in view.get("frames", []) if f.get("accepts")]
        wanted = kinds or JOURNAL_KINDS
        row["journal"] = self._marked(run_id, row["status"], (
            self.run_store.tail(run_id, limit=steps, kinds=wanted, state=state, bookkeeping=bookkeeping)
            if after is None else self.run_store.page(run_id, after=after, limit=steps, kinds=wanted, state=state,
                                                      bookkeeping=bookkeeping)))
        tags = self.run_store.tags_of([run_id]).get(run_id)
        if tags:
            row["tags"] = tags
        if frames:
            row["frames_started"] = self.run_store.frames(run_id)
        row["spend"] = self.run_store.spend(run_id, children=True)
        # what bounds it (FEAT-6): its own definition's limits.max_cost, and its own run.cost -- not its children's
        row["max_cost"], row["cost"] = self.runs.budget(run_id)
        row["max_output_tokens"], row["output_tokens"] = self.runs.output_tokens(run_id)
        children = self.run_store.children(run_id)
        if children:  # the runs its call activities started (FEAT-1)
            row["children"] = children
        if row.get("caller_run"):
            row["started_by"] = {"run_id": row["caller_run"], "request_id": row.get("caller_request")}
        return row

    def _marked(self, run_id: str, status: Optional[str], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The ``started`` activity rows that will never get an outcome (run_history.ended_without_outcome) marked
        ``ended_without_outcome``: a reader shows them as ended, not in flight (PROD-6)."""
        started = [r for r in rows if r["kind"] == "activity" and r.get("status") == "started"]
        if not started:
            return rows
        known = [{"kind": "activity", "key": key, "status": "done"} for key in self.run_store.ended_activity_keys(run_id)]
        dead = ended_without_outcome(known + started, terminal=status in TERMINAL_STATUSES)
        for r in started:
            if r["key"] in dead:
                r["ended_without_outcome"] = True
        return rows

    def journal(self, run_id: str, after: int = 0, limit: int = 200, kinds: Optional[list[str]] = None, *,
                before: Optional[int] = None, state: Optional[str] = None,
                seq: Optional[int] = None) -> list[dict[str, Any]]:
        """A page of the run's journal: the rows after ``after`` -- or, with ``before``, the last ones before that
        seq (paging back through a long run, UI-16) -- of ``kinds`` and ``state``; ``seq``: that one row, whole."""
        row = self.run_store.get_run(run_id)
        if row is None:
            raise ServiceError(404, f"no run {run_id!r}")
        unknown = sorted(set(kinds or ()) - set(JOURNAL_KINDS))
        if unknown:
            raise ServiceError(422, f"kinds: {', '.join(JOURNAL_KINDS)}, not {', '.join(unknown)}")
        limit = max(1, min(int(limit), 1000))
        if seq is not None:
            found = self.run_store.row_at(run_id, seq)
            if found is None:
                raise ServiceError(404, f"run {run_id} has no journal row {seq}")
            rows = [found]
        elif before is not None:
            rows = self.run_store.tail(run_id, limit=limit, kinds=kinds, state=state, before=before)
        else:
            rows = self.run_store.page(run_id, after=after, limit=limit, kinds=kinds, state=state)
        return self._marked(run_id, row["status"], rows)

    async def stop_workflow(self, run_id: str, *, user_id: Optional[str] = None,
                            caller: Optional[str] = None) -> dict[str, Any]:
        """Terminate a dynamic workflow its caller started -- nothing else: not another agent's workflow, not a
        saved machine's run (control_run does all of that, for whoever may control runs)."""
        row = self._run(run_id, user_id)
        workflow = self.run_store.workflow_of(run_id) or {}
        if not caller or workflow.get("caller") != caller:
            raise ServiceError(403, f"run {run_id} is no workflow you started: stop_workflow ends only your own")
        if row.get("status") in TERMINAL_STATUSES:
            return {"run_id": run_id, "run_status": row["status"], "stopped": False}
        await self._terminate(run_id, user_id)
        await self._await_end(run_id, service_common.TERMINATE_WAIT)  # its finally activities run first
        return {"run_id": run_id, "run_status": (self.run_store.get_run(run_id) or {}).get("status"), "stopped": True}

    async def control_run(self, run_id: str, action: str, *, user_id: Optional[str] = None, steps: int = 50,
                          **kwargs: Any) -> dict[str, Any]:
        """``user_id`` asks: they may control the runs they may see (``_run``); a resume, fork's source or terminate
        runs as the run's own user all the same (backend_factory). ``steps``: the journal rows of the answer, as
        ``get_run``'s."""
        self._run(run_id, user_id)
        _check_steps(steps)  # with the other arguments: nothing acts before all of them hold
        _check_control_args(kwargs)
        try:
            if action == "terminate":
                await self._terminate(run_id, user_id)
                await self._await_end(run_id, service_common.TERMINATE_WAIT)  # its finally activities run first
            elif action in ("pause", "continue", "step", "run_to"):
                state = _required(kwargs, "state") if action == "run_to" else kwargs.get("state")
                if action != "pause":
                    self.take_tiers(run_id)
                if run_id in self.runs.live or not await self._control_elsewhere(run_id, action):
                    self.runs.control(run_id, action, state=state, machine=kwargs.get("machine"))
                if action in ("pause", "continue") and run_id in self.runs.live:
                    self._paused_by_caller.discard(run_id)  # its own pause or continue now: the caller's no longer
                    self._control_children(run_id, action)
            elif action == "resume":
                await self._resume(run_id, who=user_id, why="control_run")
            elif action == "fork":
                return await self._fork(run_id, kwargs, user_id)
            elif action == "set_breakpoints":
                self.runs.set_points(run_id, breakpoints=kwargs.get("breakpoints") or [])
            elif action == "set_watchpoints":
                self.runs.set_points(run_id, watchpoints=kwargs.get("watchpoints") or [])
            elif action == "evaluate":
                return {"value": self.runs.evaluate(run_id, _required(kwargs, "expr"))}
            elif action == "set":
                if run_id not in self.runs.live and _stopped(self.run_store.get_run(run_id) or {}):
                    return {"value": self._set_stopped(run_id, _required(kwargs, "path"), _required(kwargs, "expr"),
                                                       user_id)}
                return {"value": self.runs.assign(run_id, _required(kwargs, "path"), _required(kwargs, "expr"))}
            else:
                raise ServiceError(422, f"unknown action {action!r}")
        except ServiceError:
            raise
        except UnknownState as exc:
            raise ServiceError(422, str(exc)) from None
        except ValueError as exc:
            raise ServiceError(409, str(exc)) from None
        except Exception as exc:
            from .model.code import CodeError

            if isinstance(exc, CodeError):
                raise ServiceError(422, exc.message) from None
            raise
        # off the loop: a run that is no longer live (a terminate) parses its definition, a second or more (RT-2)
        return await asyncio.to_thread(self.get_run, run_id, steps=steps, user_id=user_id)

    def _set_stopped(self, run_id: str, path: str, expr: str, who: Optional[str]) -> Any:
        """``set`` on an interrupted run, or one that failed resumably (FEAT-9): ``ctx.<path>`` -- journaled as a debugger edit where the run
        stands, applied when its resume replays to there -- or ``params.<name>``: into the run's params while it has
        recorded no step; else journaled the same way (LC-R1), so the steps before read the value they ran with.
        ``expr`` is a value (JSON or a Python literal): a stopped run has no state to evaluate an expression
        against. Under the run's lease, so no process resumes it meanwhile; a lifecycle row says who set what."""
        import ast

        try:
            value = json.loads(expr)
        except ValueError:
            try:
                value = ast.literal_eval(expr)
            except (ValueError, SyntaxError):
                raise ServiceError(422, "a stopped run has no state to evaluate an expression against: give a value "
                                        "(JSON or a Python literal)") from None
        try:
            value = json.loads(json.dumps(value))
        except (TypeError, ValueError):
            raise ServiceError(422, "the value must be JSON data") from None
        target = path.strip()
        if target.startswith("params."):
            name = target[len("params."):]
            if not name or "." in name:
                raise ServiceError(422, "set params.<name>: one param, a whole value")
            self._check_param(run_id, name, value)
        elif not target.startswith("ctx.") or not target[len("ctx."):].strip("."):
            raise ServiceError(422, "set ctx.<path> or params.<name> of a stopped run")
        owner = self.runs.owner
        if not self.run_store.take_lease(run_id, owner, _utc_in(LEASE_SECONDS), now=utc_now()):
            raise ServiceError(409, f"run {run_id} is held by another process; set it there")
        try:
            row = self.run_store.get_run(run_id) or {}
            if not _stopped(row):
                raise ServiceError(409, f"run {run_id} is {row.get('status')} now")
            param = target.startswith("params.")
            if param and not self._has_steps(run_id):  # nothing recorded read them: the run's params from the start
                params = {**(row.get("params") or {}), target[len("params."):]: value}
                if not self.run_store.update_run(run_id, fence=owner, params=params):
                    raise ServiceError(409, f"run {run_id} was taken by another process meanwhile")
                at = None
            else:  # a param too once steps are recorded (LC-R1): they replay with the params they ran with, and the
                # engine sets it where the run stands (the run's params keep the start's)
                at = self._frontier(run_id, row)
                edits = sum(1 for r in self.run_store.rows(run_id, kinds=("edit",)))
                if not self.run_store.record(run_id, "edit", f"{at}:{edits + 1}", status="applied", fence=owner,
                                             data={"at": at, "path": target, "value": value,
                                                   **({"param": True} if param else {})}):
                    raise ServiceError(409, f"run {run_id} was taken by another process meanwhile")
            self._note(run_id, "set", who=who, why="set before its resume", path=target, value=value, at=at)
        finally:
            self._quietly(self.run_store.update_run, run_id, fence=owner, lease_until="")
        return value

    def _has_steps(self, run_id: str) -> bool:
        """Whether the run journaled anything its replay checks against the params: an activity, event, timer,
        edit, or a step's trace row."""
        return any(row["kind"] != "trace" or row.get("status") == "step"
                   for row in self.run_store.rows(run_id, kinds=("activity", "event", "timer", "edit", "trace")))

    def _check_param(self, run_id: str, name: str, value: Any) -> None:
        """A param set before a resume must be one the run's machine declares, of its type: the resume binds them."""
        from .engine.interpreter import bind_params
        from .engine.runner import null_params_kept
        from .kinds import ActivityError

        row = self.run_store.get_run(run_id) or {}
        try:
            spec = load_snapshot(row.get("definition") or {}, execute_python=False).root_file.spec
        except Exception as exc:
            raise ServiceError(409, f"run {run_id}: its definition does not load ({exc})") from None
        try:
            bound = bind_params(spec.params, {**(row.get("params") or {}), name: value}, row.get("machine_id") or "",
                                null_is_value=null_params_kept(row))
        except ActivityError as exc:
            raise ServiceError(422, exc.message) from None
        problem = self.runs.llm_profile_misfit(spec.params, {name: bound.get(name)}, row.get("machine_id") or "")
        if problem:
            raise ServiceError(422, problem)

    def _frontier(self, run_id: str, run: dict[str, Any]) -> str:
        """Where an edit of a stopped run applies on its resume: the root frame's last step -- at its exit hook when
        that step has an activity (done, or in flight: it runs again with the inputs it had, an edit before it would
        make its replay diverge), an event or a timer, so the value feeds the transition; else at its enter hook (a
        wait goes on, a state's activity has not begun). Of a run that failed resumably, what its resume sets aside
        (rewound_rows: the failed activity runs again) counts as not begun -- the rerun reads the value. One that
        failed internally is resumed without a rewind (runner.resume): it stands where it stopped, as interrupted."""
        rows = self.run_store.rows(run_id, kinds=("activity", "event", "timer", "trace", "edit"))
        aside: set[tuple[str, str]] = set()
        if run.get("status") == "failed" and (run.get("error") or {}).get("resumable"):
            try:
                aside = {(r["kind"], r["key"]) for r in rewound_rows(self.run_store.rows(run_id))}
            except NotRewindable as exc:
                raise ServiceError(409, f"run {run_id} cannot be resumed: {exc}") from None
        last, begun = 0, False
        for row in rows:
            kind, key, data = row["kind"], row["key"], row.get("data") or {}
            if key.startswith("rewound.") or (kind, key) in aside:
                continue
            anchor = data.get("at", key) if kind == "edit" else key
            head = anchor if kind == "activity" else anchor.rpartition(":")[0] if ":" in anchor else anchor
            steps = key_steps(head)
            if not steps or steps[0][0] != "" or (kind == "trace" and row.get("status") != "step"):
                continue
            step = steps[0][1]
            here = kind == "activity" or (kind in ("event", "timer") and key in (f"s{step}:event", f"s{step}:timer"))
            if step > last:
                last, begun = step, here
            elif step == last:
                begun = begun or here
        return f"s{last}:{'exit' if begun else 'enter'}"

    async def fork_run(self, run_id: str, *, user_id: Optional[str] = None, fork_id: Optional[str] = None,
                       **kwargs: Any) -> dict[str, Any]:
        """control_run's fork from code, as ``fork_id`` when given: ``<request id>_sg<n>`` keeps the fork's cancel,
        status and cost under the caller's request id, as start_run's ``run_id`` does (agent_eval forks so)."""
        self._run(run_id, user_id)
        _check_control_args(kwargs)
        if fork_id is not None and not _RUN_ID.fullmatch(fork_id):
            raise ServiceError(422, f"fork_id {fork_id!r} must match {_RUN_ID.pattern}")
        return await self._fork(run_id, kwargs, user_id, fork_id)

    async def _fork(self, run_id: str, kwargs: dict[str, Any], user_id: Optional[str],
                    fork_id: Optional[str] = None) -> dict[str, Any]:
        """A fork is a new run, and it is the forking user's: they started it. It never continues an agent instance
        of its source (§5.6: its own session refuses them), so no conversation of the source's user runs on under
        another; its new instances are the fork's user's. Without a user (no auth) it keeps the source's.
        ``breakpoints`` and ``watchpoints`` replace the source's (without them the fork keeps the source's)."""
        row = self.run_store.get_run(run_id)
        assert row is not None
        tree = None
        if kwargs.get("definition") == "current":
            self._require(row["machine_id"])
            # off the event loop, as a start's (API-2)
            checked = await asyncio.to_thread(lambda: self._validate(self.store.load(row["machine_id"])))
            if not checked.ok:
                raise ServiceError(422, "the current definition has errors; fix them before forking onto it")
            tree = await asyncio.to_thread(load_snapshot, checked.snapshot())  # exactly what was validated
        if self.run_store.compacted(run_id):
            raise ServiceError(422, f"run {run_id} is compacted (retention): its journal is gone, so no fork replays "
                                    "it; start the machine again")
        options = row.get("mocks") or {}
        try:
            owner = user_id or row.get("user_id")
            async with self._callers_tiers({**row, "user_id": owner}):  # read as the forking user
                new_id = await self.runs.fork(run_id, at_step=kwargs.get("at_step"), tree=tree,
                                              backend_factory=None if options.get("mock_only")
                                              else self.backend_factory(), user_id=owner,
                                              pause_at_start=bool(kwargs.get("pause")), mocks=kwargs.get("mocks"),
                                              breakpoints=kwargs.get("breakpoints"),
                                              watchpoints=kwargs.get("watchpoints"), fork_id=fork_id,
                                              # the snapshot keeps the source's runner; the current file its folder's
                                              runner=self._runner_of(checked) if tree else None)
        except (ValueError, CompileError) as exc:
            raise ServiceError(422, str(exc)) from None
        logger.info("stategraph: run %s of %s forked from %s at step %s by %s in %s", new_id, row["machine_id"], run_id,
                    kwargs.get("at_step"), user_id or "-", self.runs.owner)
        tags = self.run_store.tags_of([run_id]).get(run_id)
        if tags:  # the same business object: a fork is found by the source's tags
            self._quietly(self.run_store.set_tags, new_id, tags)
        callbacks = self._fork_callbacks(new_id)
        return {"run_id": new_id, "forked_from": run_id, **({"callbacks": callbacks} if callbacks else {})}

    def _fork_callbacks(self, fork_id: str) -> list[dict[str, Any]]:
        """The callback URLs the fork replays from its source (API-4): their tokens send to the run that made them.
        One whose run has ended goes to the fork, its URL in the fork's ctx as it is; one of a run that goes on
        stays that run's, and the fork gets a new URL for the same event, frame and expiry -- in the answer and its
        ``callbacks`` lifecycle row (the fork's ctx keeps the source's URL)."""
        import hashlib
        import secrets

        from .server import CALLBACK_TOKEN

        now = time.time()
        made: list[dict[str, Any]] = []
        for url in self.run_store.callback_urls(fork_id):
            for token in CALLBACK_TOKEN.findall(url):
                digest = _digest(token)
                held = self.run_store.callback(digest, now)
                if held is None or held["run_id"] == fork_id:
                    continue  # used, expired, or the fork's already
                ended = (self.run_store.get_run(held["run_id"]) or {}).get("status") in TERMINAL_STATUSES
                if ended and self.run_store.move_callback(digest, fork_id, now):
                    made.append({"event": held["event"], "url": url, "moved_from": held["run_id"]})
                    continue
                fresh = secrets.token_urlsafe(32)
                self.run_store.add_callback(hashlib.sha256(fresh.encode()).hexdigest(), fork_id, held["event"],
                                            held.get("frame"), held["expires_at"], now=now)
                made.append({"event": held["event"], "url": f"{self.runs.callback_base}?token={fresh}"})
        if made:  # the URLs hold tokens: a journal row (hidden from who may not hold them), never a log line
            self._quietly(self.run_store.lifecycle, fork_id, "callbacks",
                          {"why": "the fork's callback URLs (its ctx keeps the source's)", "callbacks": made})
        return made

    def callback(self, token: str) -> dict[str, Any]:
        """What a callback URL would send: {event, machine_id, expires}; 404 when it does not hold (never said why)."""
        row = self.run_store.callback(_digest(token), time.time())
        run = self.run_store.get_run(row["run_id"]) if row else None
        if row is None or run is None or run["status"] in TERMINAL_STATUSES:  # an ended run takes no event any more
            raise ServiceError(404, "no such callback")
        return {"event": row["event"], "machine_id": run["machine_id"], "expires": row["expires_at"]}

    async def use_callback(self, token: str, data: Any) -> dict[str, Any]:
        """Send a callback URL's event -- once: the URL is used when the run took it (or keeps it in its inbox). A
        run no process runs is resumed first; a run another process holds gets it through runs.db (as a pause from
        the panel), and its answer is that process's."""
        digest = _digest(token)
        self.callback(token)  # an ended run's URL is gone, not used up by a call that cannot land
        if not self.run_store.use_callback(digest, time.time()):
            raise ServiceError(404, "no such callback")
        row = self.run_store.callback_row(digest) or {}
        request_id = os.urandom(6).hex()  # if it goes to another process: whether that one took it, runs.db says
        try:
            run = self.run_store.get_run(row.get("run_id", "")) or {}
            if run.get("id") not in self.runs.live and run.get("status") in ("interrupted", "waiting", "running",
                                                                              "paused"):
                self.sweep()  # a dead owner's lease ran out, or its process is gone: it is interrupted now
                run = self.run_store.get_run(run["id"]) or run
                if run.get("status") == "interrupted":
                    await self._resume(run["id"], who="callback", why="a callback URL's event")
                    await self.runs.wait(run["id"], timeout=10.0)  # into its wait again
            answer = None
            if run.get("id") not in self.runs.live:  # another process holds it: handed over through runs.db
                answer = await self._event_elsewhere(row["run_id"], row["event"], data, row.get("frame"),
                                                     request_id=request_id)
            if answer is None:
                answer = self.runs.send_event(row["run_id"], row["event"], data, row.get("frame"))
        except EventOutcomeUnknown as exc:  # it most likely landed: the URL stays used, so it does not fire twice
            logger.info("stategraph: callback for run %s: %s", row.get("run_id"), exc.message)
            return {"sent": row["event"], "queued": None, "outcome": "unknown"}
        except (KeyError, ValueError, ServiceError) as exc:
            self.run_store.unuse_callback(digest)
            # the caller holds a URL, not an account: which process holds the run is the log's, not theirs
            logger.info("stategraph: callback for run %s not taken: %s", row.get("run_id"), getattr(exc, "message", exc))
            raise ServiceError(409, "the run cannot take the event now; try again later") from None
        except BaseException:  # anything else (a closed database, a cancelled request): the event did not land --
            # unless another process took it before the request was withdrawn: then it most likely did
            if not self._taken_elsewhere(row.get("run_id", ""), request_id):
                self.run_store.unuse_callback(digest)
            raise
        if not answer.get("accepted"):
            self.run_store.unuse_callback(digest)  # not taken: the URL holds for a corrected or later call
            if answer.get("data_refused"):  # what was wrong with the caller's own data is theirs to hear
                raise ServiceError(422, str(answer.get("reason")))
            logger.info("stategraph: callback for run %s not taken: %s", row.get("run_id"), answer.get("reason"))
            raise ServiceError(409, "the run cannot take the event now; try again later")
        return {"sent": row["event"], "queued": bool(answer.get("queued"))}

    async def deliver_event(self, run_id: str, name: str, data: Any = None, frame: Optional[str] = None, *,
                            user_id: Optional[str] = None) -> dict[str, Any]:
        """``send_event`` for a run any process holds: this one's here, another process's through runs.db -- it
        takes it within a second, as a pause from the panel (agent-cli and agent-run hold the runs they start).
        A run nobody holds is refused as before (409): resume it first."""
        self._run(run_id, user_id)
        if run_id not in self.runs.live:
            answer = await self._event_elsewhere(run_id, name, data, frame)
            if answer is not None:
                return answer
        return self.send_event(run_id, name, data, frame, user_id=user_id)

    def send_event(self, run_id: str, name: str, data: Any = None, frame: Optional[str] = None, *,
                   user_id: Optional[str] = None) -> dict[str, Any]:
        self._run(run_id, user_id)
        self.take_tiers(run_id)
        try:
            return self.runs.send_event(run_id, name, data, frame)
        except KeyError:
            raise ServiceError(404, f"no run {run_id!r}") from None
        except ValueError as exc:
            raise ServiceError(409, str(exc)) from None
