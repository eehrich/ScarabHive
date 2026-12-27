"""Runs: the context the frames of one run share, and the manager that starts, resumes and forks runs.

A run executes as an asyncio task in the process that started it; the owning
process holds a lease on the run row (docs/stategraph_design.md §5.7).
Everything another process needs to continue it lives in the store: the
definition snapshot, the journal (activity outcomes, consumed events, timers,
debugger edits, context hashes) and the breakpoints. ``resume`` re-runs the
interpreter against that journal (§5.3); ``fork`` does the same with the
journal cut at a top-level step (§5.6).

This module is the manager (``RunManager``). The context of one run is ``run_context.RunContext``,
put together from ``run_state``, ``run_replay`` and ``run_events``; the settings and journal rules are
``run_constants``; reading a journal backwards (rewind, fork point, key steps, differences) is
``run_history``.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import logging
import os
import socket
import threading
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Optional

from agent_system.core.cancellation import SHUTDOWN
from agent_system.core.request_context import current_run_skills, current_tool_scope
from plugins.stategraph.kinds import ActivityError
from plugins.stategraph.model import loader
from plugins.stategraph.model.loader import MachineTree
from plugins.stategraph.model.spec import parse_duration

from . import run_constants
from .activity import ReplayDivergence
from .backend_calls import CALL_SPEND
from .debugger import Debugger, UnknownState, check_points, known_states, unknown_state
from .interpreter import Frame, RunAbort, bind_params
from .journal import ACTIVE_STATUSES, TERMINAL_STATUSES, RunStore, resumable_failure, utc_now
from .machine import Machine, compile_tree, unresolved_calls
from .run_constants import (
    _STEPLESS,
    JOURNAL_FORMAT,
    READABLE_FORMATS,
    failed_transiently,
    null_params_kept,
)
from .run_constants import LEASE_SECONDS, TRANSIENT_ERRORS  # for callers outside the engine (__all__)
from .run_context import RunContext
from .run_history import (
    REWOUND,
    NotRewindable,
    _fork_point_of,
    _head,
    _utc,
    key_steps,
    rewound_rows,
    row_event_due,
)

logger = logging.getLogger(__name__)


#: the trace rows naming a run's live objects (``sg.live``) -- names only, the objects never reach the journal
LIVE_OBJECTS = "live_objects"


@dataclass
class LiveRun:
    ctx: RunContext
    task: asyncio.Task
    root: Frame


def _lost(run_id: str) -> ValueError:
    return ValueError(f"another process owns run {run_id} now; control it there")


def host_identity() -> str:
    """The host part of an owner id: the hostname -- and where pids have namespaces (Linux), the pid namespace's,
    so containers that share a hostname and a runs.db but not their pids never judge each other's (owner_gone)."""
    try:
        return f"{socket.gethostname()}/{os.stat('/proc/self/ns/pid').st_ino}"
    except OSError:  # no pid namespaces here
        return socket.gethostname()


def owner_id() -> str:
    return f"{host_identity()}:{os.getpid()}:{uuid.uuid4().hex[:6]}"


class RunManager:
    """Starts, resumes, forks and controls the runs this process owns."""

    def __init__(self, store: RunStore, *, on_cancel: Optional[Callable[[str], None]] = None,
                 on_finish: Optional[Callable[[str], None]] = None):
        self.store = store
        self.on_cancel = on_cancel
        self.on_finish = on_finish
        self.owner = owner_id()
        #: where a callback URL points (the callback kind): the stategraph instance's route, under its public URL
        self.callback_base = "/plugins/stategraph/callback"
        #: the instance's semaphores (name -> capacity) and how long an interrupted holder keeps its slot (FEAT-2);
        #: the server sets them from its config, and again on a reload -- each try of an acquire reads them
        self.semaphores: dict[str, Any] = {}
        self.semaphore_hold = run_constants.SEMAPHORE_HOLD_SECONDS
        self.live: dict[str, LiveRun] = {}
        #: run id -> what describe and budget read of its definition (_definition_facts), parsed once for both
        self._facts: dict[str, dict[str, Any]] = {}
        self._facts_lock = threading.Lock()  # the loop and the panel's worker threads both fill it
        self._stopping = False
        self._heartbeat: Optional[threading.Thread] = None
        self._heartbeat_stop = threading.Event()  # the running thread's own: a new thread gets a new one
        self._controls: Optional[asyncio.Task] = None
        #: ``(machine id, the run's runner) -> (validated tree, None) | (None, why not)``: how a run finds a machine it
        #: chooses at run time (RunContext.find_machine); the plugin's service sets it. None: runs choose none
        #: Why a name is no LLM profile of the running configuration, or None (the service sets it).
        self.llm_profile_problem: Optional[Callable[[str], Optional[str]]] = None
        self.machine_finder: Optional[Callable[..., tuple[Optional[MachineTree], Optional[str]]]] = None

    # ------------------------------------------------------------ lifecycle
    async def start(self, tree: MachineTree, *, params: Optional[dict[str, Any]] = None,
                    mocks: Optional[dict[str, Any]] = None, mock_only: bool = False, breakpoints: Any = (),
                    watchpoints: Any = (), pause_at_start: bool = False, backend: Any = None,
                    backend_factory: Optional[Callable[[str], Any]] = None, token_factory: Optional[Callable[[str], Any]] = None,
                    user_id: Optional[str] = None, run_id: Optional[str] = None, run_key: Optional[str] = None,
                    parent_run: Optional[str] = None, fork_step: Optional[int] = None,
                    copy_rows: Optional[list[dict[str, Any]]] = None,
                    fork_resources: Optional[dict[str, Any]] = None,
                    nesting: Optional[dict[str, Any]] = None, strict_points: bool = True,
                    runner: Optional[str] = None, live: Optional[dict[str, Any]] = None,
                    workflow: Optional[dict[str, Any]] = None, caller_session: Optional[str] = None,
                    caller_request: Optional[str] = None) -> str:
        """``caller_session``, ``caller_request``: the chat session and request that started it (a fork keeps its
        source's).
        ``live``: the caller's objects for call functions (``sg.live``), not journaled.
        ``workflow``: a dynamic workflow's terms (journal.create_run), kept with the run for its backend.
        ``nesting``: the caller's place in a sub-agent tree (``depth``, ``depth_budget`` of its session), kept
        with the run so its agent instances count as one level below the caller (backend.agent_create).
        ``runner``: the runner agent the run is hosted by (runners.py), kept with it for every resume.
        ``strict_points``: a breakpoint naming no state is refused; else (a fork's inherited points) it is dropped."""
        self._refuse_while_stopping()
        machine = compile_tree(tree)
        # a fork replays its source's prefix: it binds its params as the source did (JOURNAL_FORMAT)
        source = self.store.get_run(parent_run) if parent_run else None
        journal_format = 1 if source is not None and null_params_kept(source) else JOURNAL_FORMAT
        try:
            bound = bind_params(machine.spec.params, params, machine.id, null_is_value=journal_format == 1)
        except ActivityError as exc:
            raise ValueError(exc.message) from exc
        # A fork's as its source's: a step it replays needs no profile any more, a live one says so itself.
        problem = None if parent_run else self.llm_profile_misfit(machine.spec.params, bound, machine.id)
        if problem:
            raise ValueError(problem)
        # A fork replays its source's steps (a function gone since is never called there), and a run with
        # mocks may name functions not written yet: both find out at the state, as before.
        missing = [] if (parent_run or mocks or mock_only) else unresolved_calls(machine)
        if missing:
            raise ValueError("the machine calls what this process cannot import (restart after a pull?): "
                             + "; ".join(missing[:5]))
        run_id = run_id or uuid.uuid4().hex[:12]
        debugger = Debugger(breakpoints=breakpoints, watchpoints=watchpoints, pause_at_start=pause_at_start)
        states = known_states(machine)
        kept = []
        for point in debugger.breakpoints:
            problem = unknown_state(states, point.state, point.machine, point.at,
                                    f"breakpoint {point.state}@{point.at}")
            if problem and strict_points:
                raise UnknownState(problem)
            if problem is None:
                kept.append(point)
        debugger.breakpoints = kept
        self.store.create_run(run_id, machine.id, tree.snapshot(), params=params or {},
                              mocks={"mocks": mocks or {}, "mock_only": mock_only}, debug=debugger.state(),
                              user_id=user_id, session_id=f"sg_{run_id}", parent_run=parent_run,
                              fork_step=fork_step, run_key=run_key, owner=self.owner, lease_until=_utc(run_constants.LEASE_SECONDS),
                              journal_format=journal_format, nesting=nesting, runner=runner, workflow=workflow,
                              caller_session=caller_session or (source or {}).get("caller_session"),
                              caller_request=caller_request or (source or {}).get("caller_request"))
        if copy_rows:
            self.store.copy_rows(parent_run or "", run_id, copy_rows)
        if fork_resources is not None:  # journaled, so a resume of the fork runs its fork hooks where it did
            self.store.record(run_id, "trace", "fork_resources", fence=self.owner, status="fork_resources",
                              data=fork_resources)
        if live:  # their names only: the history says the run had them, and a resume without them shows it
            self.store.record(run_id, "trace", LIVE_OBJECTS, fence=self.owner, status=LIVE_OBJECTS,
                              data={"names": sorted(live)})
        self._launch(run_id, machine, params, mocks, mock_only, debugger,
                     backend if backend is not None else (backend_factory(run_id) if backend_factory else None),
                     token_factory(run_id) if token_factory else None, origin=self._origin(parent_run) or run_id,
                     fork_step=fork_step if parent_run else None, live=live,
                     null_params_kept=journal_format == 1, runner=runner)
        return run_id

    def llm_profile_misfit(self, params: dict[str, Any], given: dict[str, Any], machine_id: str) -> Optional[str]:
        """Why a value of ``given`` for a ``type: llm_profile`` param cannot run, or None. Empty is no choice; nothing
        is checked where nobody knows the configuration (llm_profile_problem)."""
        for name, param in params.items():
            value = given.get(name)
            if param.type != "llm_profile" or value in (None, "") or self.llm_profile_problem is None:
                continue
            problem = self.llm_profile_problem(value)
            if problem:
                return f"{machine_id}.{name}: {problem}"
        return None

    def _refuse_while_stopping(self) -> None:
        """A run started or resumed while the process stops would be neither stopped nor marked interrupted."""
        if self._stopping:
            raise ValueError("this process is stopping; start or resume the run once it is back")

    def _origin(self, run_id: Optional[str]) -> Optional[str]:
        """The first run of a fork chain (a fork's origin is its source's origin)."""
        seen = set()
        while run_id and run_id not in seen:
            seen.add(run_id)
            row = self.store.get_run(run_id)
            if row is None or not row.get("parent_run"):
                return run_id
            run_id = row["parent_run"]
        return run_id

    async def resume(self, run_id: str, *, backend: Any = None, backend_factory: Optional[Callable[[str], Any]] = None,
                     token_factory: Optional[Callable[[str], Any]] = None, cancel: bool = False,
                     live: Optional[dict[str, Any]] = None, cancel_reason: Optional[str] = None,
                     transient: bool = False) -> str:
        """Continue a run from its journal. ``cancel``: resume it into its termination -- the journaled prefix
        replays, then it ends as cancelled and its finally and close activities run (§3.10). ``live``: the
        caller's objects for call functions again (``sg.live``) -- they are not in the journal. ``transient``: a
        run that failed transiently is rewound like one that failed resumably (rewound_rows)."""
        self._refuse_while_stopping()
        row = self.store.get_run(run_id)
        if row is None:
            raise KeyError(run_id)
        if run_id in self.live:
            raise ValueError(f"run {run_id} is active in this process")
        if row["status"] in ("succeeded", "cancelled"):
            raise ValueError(f"run {run_id} is {row['status']}; fork it to run again from a step")
        if int(row.get("journal_format") or 1) not in READABLE_FORMATS:
            raise ValueError(f"run {run_id} has journal format {row.get('journal_format')}; this engine reads "
                             f"{', '.join(map(str, READABLE_FORMATS))}")
        # off the loop, before the lease (a run's definition never changes): a large machine's snapshot takes a
        # second, an auto-resume takes several (RT-3) -- and from the lease to the launch nothing awaits, so a
        # second resume meanwhile finds the run live, and a stop finds it to stop
        machine = await asyncio.to_thread(lambda: compile_tree(loader.load_snapshot(row["definition"])))
        self._refuse_while_stopping()
        if run_id in self.live:
            raise ValueError(f"run {run_id} is active in this process")
        if not self.store.take_lease(run_id, self.owner, _utc(run_constants.LEASE_SECONDS), now=_utc()):
            raise ValueError(f"run {run_id} is owned by {row.get('owner')} until {row.get('lease_until')}")
        row = self.store.get_run(run_id) or row  # as of the lease: breakpoints stored meanwhile apply
        try:
            if row["status"] in ("succeeded", "cancelled"):  # it ended between the first read and the lease
                raise ValueError(f"run {run_id} is {row['status']}; fork it to run again from a step")
            if cancel and not self.store.has_row(run_id, "trace", "cancel"):  # an earlier one (a timeout) counts
                self.store.record(run_id, "trace", "cancel", fence=self.owner, status="cancel",
                                  data={"timed_out": False, **({"by": cancel_reason} if cancel_reason else {})})
            if live or self.store.has_row(run_id, "trace", LIVE_OBJECTS):  # handed again, or missing now
                resumes = sum(1 for r in self.store.rows(run_id, kinds=("trace",))
                              if r["key"].startswith(f"{LIVE_OBJECTS}:resumed:"))
                self.store.record(run_id, "trace", f"{LIVE_OBJECTS}:resumed:{resumes + 1}", fence=self.owner,
                                  status=LIVE_OBJECTS, data={"names": sorted(live or {})})
            if row["status"] == "failed" and (row.get("error") or {}).get("resumable"):
                self._rewind(run_id, row["error"])  # the activity it ended on runs again, nothing else (§5.3)
            elif (row["status"] == "failed" and transient and failed_transiently(row.get("error"))
                  and not resumable_failure(row.get("error"))):  # an internal one goes on where it stopped
                self._rewind(run_id, row["error"], transient=True)
            debugger = Debugger.from_state(row.get("debug"), run_id)  # its points, and the pause or step that held it
            options = row.get("mocks") or {}
            self.store.update_run(run_id, status="running", finished_at=None, error=None, output=None,
                                  final_state=None)
            self._launch(run_id, machine, row.get("params") or {}, options.get("mocks"),
                         bool(options.get("mock_only")), debugger,
                         backend if backend is not None else (backend_factory(run_id) if backend_factory else None),
                         token_factory(run_id) if token_factory else None, origin=self._origin(run_id),
                         running_seconds=float((row.get("view") or {}).get("running_seconds") or 0.0),
                         fork_step=row.get("fork_step") if row.get("parent_run") else None, live=live,
                         null_params_kept=null_params_kept(row), runner=row.get("runner"))
        except BaseException:  # nothing runs it here: the lease goes back, so another process may take it at once
            try:
                self.store.update_run(run_id, fence=self.owner, lease_until=_utc(-1), status=row["status"],
                                      error=row.get("error"), output=row.get("output"),
                                      final_state=row.get("final_state"), finished_at=row.get("finished_at"))
            except Exception:
                logger.warning("stategraph: could not release the lease of run %s", run_id, exc_info=True)
            raise
        return run_id

    def _rewind(self, run_id: str, error: dict[str, Any], *, transient: bool = False) -> None:
        """Set aside what the run's resumable failure decided (rewound_rows), under REWOUND<n>/, with a trace row
        that names them, in one transaction: the resume then runs that activity again and replays the rest. Under the
        lease. Raises NotRewindable (a ValueError) when that cannot be: the journal is left as it was. Nothing to do
        when the last rewind is the journal's newest row: a resume that failed after it (its launch) never ran."""
        rows = self.store.rows(run_id)
        rewinds = [r["seq"] for r in rows if r["kind"] == "trace" and r.get("status") == "rewound"]
        # the rows resume() itself writes before it rewinds (live objects, a terminate) say nothing ran since
        ran = [r["seq"] for r in rows if r["key"] != "cancel" and not r["key"].startswith((REWOUND, LIVE_OBJECTS))]
        if rewinds and max(rewinds) > max(ran, default=0):
            return
        n = 1 + len(rewinds)
        try:
            aside = rewound_rows(rows, transient=transient)
        except NotRewindable as exc:
            raise NotRewindable(f"run {run_id} cannot be resumed: {exc}") from None
        keys = [row["key"] for row in aside]
        self.store.set_aside(run_id, [(row["kind"], row["key"]) for row in aside], f"{REWOUND}{n}", status="rewound",
                             fence=self.owner,
                             data={"keys": keys, "error": {k: error.get(k) for k in ("type", "message", "state")}})
        logger.info("stategraph: run %s resumes after a resumable failure: %d journal row(s) set aside", run_id,
                    len(keys))

    async def fork(self, run_id: str, *, at_step: Optional[int] = None, tree: Optional[MachineTree] = None,
                   backend: Any = None, backend_factory: Optional[Callable[[str], Any]] = None,
                   token_factory: Optional[Callable[[str], Any]] = None, breakpoints: Any = None,
                   watchpoints: Any = None, pause_at_start: bool = False, user_id: Optional[str] = None,
                   mocks: Optional[dict[str, Any]] = None, runner: Optional[str] = None,
                   fork_id: Optional[str] = None) -> str:
        """A new run that replays ``run_id``'s journal before top-level step ``at_step`` and continues live -- as
        ``fork_id`` when given (start's ``run_id``), else under a new id.

        ``mocks`` go over the source's (an activity replayed from the journal keeps its outcome); ``pause_at_start``
        holds the fork at its first live hook -- the fork point: the replayed hooks before it are silent.

        ``tree`` is the definition to use (``definition: current``); default: the source run's snapshot. The fork
        is ``user_id``'s run, and its own: no caller's place in a sub-agent tree (``nesting``) comes with it -- the
        forking user started it, not the agent that started the source. ``runner``: default the source's -- its
        snapshot ran with it; a fork onto the current definition passes the runner of where the machine is now.
        """
        row = self.store.get_run(run_id)
        if row is None:
            raise KeyError(run_id)
        rows = self.store.rows(run_id, kinds=("activity", "event", "edit", "timer", "trace"))
        asked = at_step
        at_step, chain, sources = _fork_point_of(rows, at_step)
        # forked where the source stands (no step asked, or one past its journal): an operator's edit at that
        # step's hook comes along -- a fork from a step asked for does that step anew
        stands = asked is None or asked > at_step
        keep = []
        for journal_row in rows:
            kind, key = journal_row["kind"], journal_row["key"]
            # not a wait's deadline: it is absolute, the source's may have expired long ago -- the fork's wait at
            # the fork point starts afresh (a replayed wait reads its consumed event or fired timer, never it)
            if kind == "trace" and journal_row["status"] not in ("step", "vars_from", "machine_def"):
                continue
            if kind == "activity" and journal_row["status"] not in ("done", "error"):
                continue
            if kind == "event" and key.startswith("pending:"):
                continue
            anchor = (journal_row.get("data") or {}).get("at", key) if kind == "edit" else key
            if anchor.startswith(_STEPLESS):  # the root's resources and its end: a fork opens (or forks) its own
                continue                      # and ends its own way -- also below a root finally's submachine
            steps = key_steps(_head(anchor) if kind != "activity" else anchor)
            if steps and steps[0][1] >= at_step and not (stands and kind == "edit" and steps[0][1] == at_step):
                continue
            if kind == "trace" and journal_row["status"] in ("vars_from", "machine_def"):  # what its replay ran
                keep.append(journal_row)
                continue
            if steps:
                keep.append(journal_row)
        debug = Debugger.from_state(row.get("debug"), run_id).state()  # the source's points, the invalid ones dropped
        options = row.get("mocks") or {}
        return await self.start(
            tree if tree is not None else loader.load_snapshot(row["definition"]), params=row.get("params") or {},
            mocks={**(options.get("mocks") or {}), **(mocks or {})} or None, mock_only=bool(options.get("mock_only")),
            breakpoints=debug.get("breakpoints") if breakpoints is None else breakpoints,
            strict_points=breakpoints is not None,  # the source's own points may name states the current file lost
            watchpoints=debug.get("watchpoints") if watchpoints is None else watchpoints,
            pause_at_start=pause_at_start, backend=backend, backend_factory=backend_factory,
            token_factory=token_factory, user_id=user_id or row.get("user_id"), run_id=fork_id, parent_run=run_id,
            fork_step=at_step, copy_rows=keep, fork_resources={"sources": sources, "chain": chain, "at": at_step},
            runner=runner if runner is not None else row.get("runner"),
            # a dynamic workflow's fork keeps its author's bound and the process's places -- but wakes nobody: its
            # author waits for the source, and a fork's session is the forking user's
            workflow={**row["workflow"], "wake": False, "session": None, "request": None} if row.get("workflow")
            else None)

    def _launch(self, run_id: str, machine: Machine, params: Optional[dict[str, Any]],
                mocks: Optional[dict[str, Any]], mock_only: bool, debugger: Debugger, backend: Any,
                token: Any, *, origin: Optional[str] = None, running_seconds: float = 0.0,
                fork_step: Optional[int] = None, live: Optional[dict[str, Any]] = None,
                null_params_kept: bool = False, runner: Optional[str] = None) -> None:
        ctx = RunContext(run_id=run_id, store=self.store, machine=machine, backend=backend, mocks=mocks,
                         mock_only=mock_only, debugger=debugger, token=token,
                         owner=self.owner, origin=origin, live=live)
        ctx.null_params_kept = null_params_kept
        ctx.running_seconds = running_seconds  # limits.timeout counts running time across resumes
        ctx.callback_base = self.callback_base
        ctx.semaphores = lambda: (self.semaphores, self.semaphore_hold)
        ctx.fork_step = fork_step
        finder = self.machine_finder
        if finder is not None:  # a chosen machine runs with this run's runner, as its imports do
            ctx.find_machine = lambda machine_id: finder(machine_id, runner)
        ctx.llm_profile_misfit = self.llm_profile_misfit
        root = Frame(ctx, machine, params)
        ctx.root = root
        ctx.on_lost = self._drop
        # A run started inside a call function (run_to_end, a tool that runs a machine) is no part of that call's
        # LLM spend: its own activities count what they cost (backend_calls.CALL_SPEND).
        context = contextvars.copy_context()
        context.run(CALL_SPEND.set, None)
        # Nor is it held to the tool scope or skills of the agent run that started it (a machine called as a tool,
        # through a SAM): it runs with its runner's allowlist -- as a resume, which has neither, does. Tool bindings
        # stay: they pin values (a grant's), and dropped they would loosen what the caller was held to.
        for held in (current_tool_scope, current_run_skills):
            context.run(held.set, None)
        task = asyncio.get_running_loop().create_task(self._execute(ctx, root), context=context)
        ctx.task = task
        self.live[run_id] = LiveRun(ctx, task, root)
        watched = getattr(ctx.backend, "token", None)
        if watched is not None and hasattr(watched, "wait_for_cancellation"):
            ctx.token_watch = asyncio.ensure_future(self._watch_token(run_id, watched))
        self._ensure_heartbeat()

    async def _watch_token(self, run_id: str, token: Any) -> None:
        """A cancel from outside reaches the run's token (a caller whose request id prefixes the run id, e.g.
        a job queue cancelling above the agent facade): the run is terminated like by the debugger, so its finally
        activities run and no agent activity fails as agent_failed (§5.8)."""
        await token.wait_for_cancellation()
        live = self.live.get(run_id)
        if live is None or live.task.done():
            return  # ended
        if getattr(token, "reason", None) == SHUTDOWN:
            # the process stops: not over, a resume goes on from here -- also mid-terminate: the stop cancels the
            # agents of its finally activities as well, which would fail them; the resume carries the end out
            self.interrupt(run_id, ending=True)
            return
        if live.ctx.cancelled:
            return  # already ending
        try:
            self.control(run_id, "terminate")
        except (KeyError, ValueError):  # gone meanwhile, or another process owns it now
            logger.debug("stategraph: token cancel of run %s not applied", run_id, exc_info=True)

    def _drop(self, run_id: str) -> None:
        live = self.live.get(run_id)
        if live is not None:
            live.task.cancel()

    async def _execute(self, ctx: RunContext, root: Frame) -> None:
        ctx.begun = True
        try:  # status lines of the run's activities route to the run, not to whoever started it (§5.8)
            from agent_system.tools.status import current_request_id

            current_request_id.set(ctx.id)
        except Exception:
            pass
        try:  # whose run this is: a decision an activity asks is captured under the run's user
            # (llm/hook_notify.py) -- nobody registered the run's own id. This task's context only.
            # The backend's user first -- the user its agents run as, which the service takes from the run's
            # row, also for a resume someone else triggers -- and the row's for a run without one.
            from agent_system.core.request_context import current_run_user

            run_user = getattr(ctx.backend, "user_id", None) or (ctx.store.get_run(ctx.id) or {}).get("user_id")
            if run_user:
                current_run_user.set(run_user)
        except Exception:
            logger.debug("stategraph: the user of run %s not set", ctx.id, exc_info=True)
        timeout = parse_duration(ctx.machine.spec.limits.timeout)
        fields: dict[str, Any] = {}
        watchdog = asyncio.ensure_future(self._watch_timeout(ctx, timeout)) if timeout else None
        try:
            # the run's session (ScarabHiveBackend; none without one) -- inside: a terminate meanwhile ends the run
            began = getattr(ctx.backend, "run_began", None)
            if began is not None:
                spec = ctx.machine.spec
                # the params bound: a param left out shows the default the run took (the panel sends only choices)
                await began(machine=spec.id, title=spec.title, params=root.params,
                            category=spec.agent.category if spec.agent else None)
            result = await root.execute()
            ctx.exception = result.exception
            fields = {"status": result.status, "output": result.output, "final_state": result.final_state,
                      "error": result.error}
            if result.error and result.error.get("type") == "step_limit":
                fields["status"] = "failed"
        except asyncio.CancelledError:
            if ctx.divergence is not None:  # a divergence a join's cleanup took in, and the run ended on
                fields = {"status": "failed", "error": {"type": "diverged", "message": ctx.divergence}}
            elif ctx.halted_from_outside():  # also mid-terminate or mid-timeout: a resume completes the ending
                fields = {"status": "interrupted", "error": None}
            elif ctx.timed_out:
                fields = {"status": "failed", "error": {"type": "timed_out",
                                                        "message": f"run exceeded {timeout:g}s of running time"}}
            else:
                fields = {"status": "cancelled", "error": {
                    "type": "cancelled",
                    "message": f"terminated by {ctx.cancel_reason}" if ctx.cancel_reason else "terminated"}}
        except ReplayDivergence as exc:
            fields = {"status": "failed", "error": {"type": "diverged", "message": str(exc)}}
        except RunAbort as exc:
            fields = {"status": "failed", "error": exc.error}
        except Exception as exc:  # an engine bug must end the run visibly, not leave it "running"
            logger.exception("stategraph run %s crashed", ctx.id)
            fields = {"status": "failed", "error": {"type": "internal", "message": f"{type(exc).__name__}: {exc}"}}
        finally:
            if watchdog is not None:
                watchdog.cancel()
            if ctx.token_watch is not None:
                ctx.token_watch.cancel()
            try:
                if not ctx.lost:  # a run another process took over is not ours to finish
                    ctx.finished = True
                    ctx.set_status(fields.get("status", "failed"), write=False)
                    stored = await ctx.persist_end(
                        finished_at=utc_now() if fields.get("status") != "interrupted" else None,
                        **{k: v for k, v in fields.items() if k != "status"})
                    error = fields.get("error") or {}
                    logger.info("stategraph: run %s of %s %s in %s%s", ctx.id, ctx.machine.id, fields.get("status"),
                                fields.get("final_state") or "-",
                                f" ({error.get('type')}: {str(error.get('message') or '')[:200]})" if error else "")
                    ended = getattr(ctx.backend, "run_ended", None)
                    # only an end the store took: else the row is not ended (a resume goes on from there, or the
                    # process that took the run over ends it) -- and an interrupted run is not ended either
                    if stored and ended is not None and fields.get("status") != "interrupted":
                        await ended(status=fields.get("status", "failed"), final_state=fields.get("final_state"),
                                    output=fields.get("output"), error=fields.get("error"))
            finally:  # also when a cancel (the process stops) cuts the retries short
                self.live.pop(ctx.id, None)
                if self.on_finish is not None:
                    try:
                        self.on_finish(ctx.id)
                    except Exception:
                        logger.debug("on_finish(%s) raised", ctx.id, exc_info=True)

    async def _watch_timeout(self, ctx: RunContext, timeout: float) -> None:
        """``limits.timeout``: the run ends like on a terminate, but failed. Once a terminate came first it
        bounds the finally activities; a second cancel from here would only make the run fail."""
        while not ctx.finished:
            await asyncio.sleep(0.5)
            if ctx.cancelled:
                return
            if ctx.cancel_pending or ctx.elapsed_running() <= timeout:  # a journaled one takes effect first
                continue
            ctx.cancel(timed_out=True)
            live = self.live.get(ctx.id)
            if live is not None and not ctx.lost:
                live.task.cancel()
            return

    def _ensure_heartbeat(self) -> None:
        if self._heartbeat is None or not self._heartbeat.is_alive() or self._heartbeat_stop.is_set():
            # a thread told to stop (shutdown) may still be alive for a moment: it ends, a new one renews
            self._heartbeat_stop = threading.Event()
            self._heartbeat = threading.Thread(target=self._renew_leases,
                                               args=(asyncio.get_running_loop(), self._heartbeat_stop),
                                               name=f"stategraph-lease-{self.owner}", daemon=True)
            self._heartbeat.start()
        if self._controls is None or self._controls.done():
            self._controls = asyncio.ensure_future(self._take_controls())

    def _renew_leases(self, loop: asyncio.AbstractEventLoop, stop: threading.Event) -> None:
        """The heartbeat thread, until shutdown or the loop's end. A run it lost stops on the loop."""
        while not stop.wait(run_constants.HEARTBEAT_SECONDS):
            if loop.is_closed():
                return
            lost = self._renewed()
            if lost:
                try:
                    loop.call_soon_threadsafe(lambda: [ctx.lose() for ctx in lost])
                except RuntimeError:  # the loop closed meanwhile: nothing left to stop
                    return

    async def _take_controls(self) -> None:
        while self.live:
            await asyncio.sleep(run_constants.CONTROL_POLL_SECONDS)
            self.take_controls()

    def take_controls(self) -> None:
        """Carry out what other processes asked for our runs (pause them in the panel of another process)."""
        try:
            requests = self.store.take_controls(self.owner)
        except Exception:
            logger.debug("stategraph: control requests could not be read", exc_info=True)
            return
        for run_id, request in requests:
            if (request or {}).get("action") == "event":
                self._take_event(run_id, request)
                continue
            try:
                self.control(run_id, (request or {}).get("action"))  # one of REMOTE_CONTROLS: the asker checks
            except Exception:
                logger.info("stategraph: control request %s for run %s not carried out", request, run_id,
                            exc_info=True)

    def _take_event(self, run_id: str, request: dict[str, Any]) -> None:
        """An event sent to a run of ours in another process (its panel, a callback URL there): sent here, and what
        came of it written back for the asker, who waits for it."""
        try:
            answer = self.send_event(run_id, request.get("name"), request.get("data"), request.get("frame"))
        except Exception as exc:  # it ended or was lost meanwhile: the asker hears why
            answer = {"accepted": False, "reason": str(exc)}
        try:
            self.store.answer_control(run_id, str(request.get("id")), answer)
        except Exception:
            logger.info("stategraph: the answer to an event for run %s was not stored", run_id, exc_info=True)

    def renew_leases(self) -> None:
        """Extend our runs' leases; a run whose owner changed is lost and stops locally (§5.7)."""
        for ctx in self._renewed():
            ctx.lose()

    def _renewed(self) -> list["RunContext"]:
        """Extend our runs' leases -- from the heartbeat thread too: the store locks, and the runs are read
        once as a copy. Returns the runs whose owner changed."""
        lost = []
        for run_id, live in tuple(self.live.items()):
            try:
                # Check and renew under the store's (reentrant) lock: a run ends by setting ``finished`` and then
                # writing its end, which takes this lock -- a renew can no longer fall between the two and hold
                # an ended run's lease, or put an interrupted end back to running (review of the thread).
                with self.store._lock:
                    if live.ctx.finished:  # its end is written or being written: renewing would hold it 60 s more
                        continue
                    kept = self.store.renew(run_id, self.owner, _utc(run_constants.LEASE_SECONDS), live.ctx.status)
            except Exception:
                logger.debug("lease renewal of %s failed", run_id, exc_info=True)
                continue
            if not kept:
                lost.append(live.ctx)
        return lost

    def sweep_expired(self) -> list[str]:
        """Mark runs whose owner's lease ran out as interrupted (never a run of a live process)."""
        return self.store.mark_expired(now=_utc())

    def interrupt(self, run_id: str, *, ending: bool = False) -> None:
        """Stop one run here as ``shutdown`` stops them all: ``interrupted``, its journal kept, a resume goes on
        from the step in flight. For a caller whose own work is cut from outside (its process stops) -- not a
        terminate: the run is not over. A run that ended or is ending keeps its end -- ``ending``: not one that is
        ending (the process stops under its terminate or timeout: as on ``shutdown``, a resume completes it)."""
        live = self.live.get(run_id)
        # not begun: a task cancelled before its first line would never end the run (control's terminate
        # has the same guard) -- and there is nothing to interrupt yet
        if live is None or live.ctx.finished or (live.ctx.cancelled and not ending) or not live.ctx.begun:
            return
        live.ctx.stopping = True
        live.task.cancel()

    async def shutdown(self) -> None:
        self._stopping = True
        for live in self.live.values():
            live.ctx.stopping = True
        tasks = [live.task for live in self.live.values()]
        for live in list(self.live.values()):
            if not live.ctx.finished:  # a finished run only tells its session how it ended: cut, it never would
                live.task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._heartbeat_stop.set()
        if self._controls is not None:
            self._controls.cancel()

    # ------------------------------------------------------------ control
    def run_of_request(self, request_id: Optional[str]) -> Optional[LiveRun]:
        """The live run a request id belongs to: the run's own id, or one of its activities' ``<run>_NNN`` (a
        call activity's code runs under its own)."""
        if not request_id:
            return None
        live = self.live.get(request_id)
        if live is None and "_" in request_id:
            run_id, _, seq = request_id.rpartition("_")
            live = self.live.get(run_id) if seq.isdigit() else None
        return live

    def _live(self, run_id: str) -> LiveRun:
        live = self.live.get(run_id)
        if live is None:
            row = self.store.get_run(run_id)
            if row is None:
                raise KeyError(run_id)
            raise ValueError(f"run {run_id} is {row['status']} and not active in this process")
        if live.ctx.lost:  # its task is stopping; the run goes on in the process that took it over
            raise _lost(run_id)
        return live

    def control(self, run_id: str, action: str, *, state: Optional[str] = None,
                machine: Optional[str] = None, reason: Optional[str] = None) -> None:
        """``reason``: a terminate's, named in the run's error (``terminated by <reason>``)."""
        if action == "terminate" and run_id not in self.live:
            self.terminate_elsewhere(run_id)
            return
        live = self._live(run_id)
        if action == "terminate":
            # already on its way (a second cancel would cut its finally activities), or it ended and its end is
            # being stored (a cancel would cut that write short)
            if live.ctx.cancelled or live.ctx.finished:
                return
            live.ctx.cancel(reason=reason)
            if live.ctx.lost:  # the journaled terminate was refused: another process owns the run now
                raise _lost(run_id)
            if self.on_cancel is not None:
                try:
                    self.on_cancel(run_id)
                except Exception:
                    logger.debug("on_cancel(%s) raised", run_id, exc_info=True)
            if live.ctx.begun:  # a task cancelled before its first line ends without running one, and the run
                live.task.cancel()  # would stay 'running': it carries the terminate out itself when it begins
            return
        if action == "run_to":
            check_points(live.ctx.machines(), run_to=state, run_to_machine=machine)
        live.ctx.debugger.command(action, state=state, machine=machine)
        self._persist_control(run_id, live)

    def terminate_elsewhere(self, run_id: str, reason: str = "terminated while interrupted") -> None:
        """End a run no process runs (interrupted): take its lease, then write it cancelled -- without its finally
        activities, which only a resume into the termination runs (service); ``reason`` says why that did not."""
        row = self.store.get_run(run_id)
        if row is None:
            raise KeyError(run_id)
        if row["status"] in TERMINAL_STATUSES:
            return
        if not self.store.take_lease(run_id, self.owner, _utc(), now=_utc()):
            raise ValueError(f"run {run_id} is owned by {row.get('owner')} until {row.get('lease_until')}; "
                             "terminate it there")
        self.store.update_run(run_id, fence=self.owner, status="cancelled", finished_at=utc_now(),
                              error={"type": "cancelled", "message": reason})

    def set_points(self, run_id: str, *, breakpoints: Any = None, watchpoints: Any = None) -> None:
        if run_id in self.live:
            live = self._live(run_id)
            check_points(live.ctx.machines(), breakpoints)
            live.ctx.debugger.set_points(breakpoints=breakpoints, watchpoints=watchpoints)
            self._persist_control(run_id, live)
            return
        row = self.store.get_run(run_id)
        if row is None:
            raise KeyError(run_id)
        try:
            machines = [compile_tree(loader.load_snapshot(row["definition"]))]
        except Exception:  # a definition that no longer loads: its points cannot be checked, only stored
            machines = None
        if machines is not None:
            points, broken = breakpoints, False
            for chosen in self.store.rows(run_id, ["trace"]):  # and the ones it chose at run time
                if chosen.get("status") != "machine_def":
                    continue
                try:
                    local = chosen["data"].get("local")
                    tree = loader.load_snapshot(chosen["data"]["definition"])
                    machines.append(compile_tree(tree, f"{tree.root}#{local}" if local else None))
                except Exception:  # a record that no longer loads: a point may name one of its states
                    broken = True
            if broken and isinstance(breakpoints, (list, tuple)):  # checked: those naming a machine that loaded
                loaded = set(known_states(*machines))
                points = [p for p in breakpoints if isinstance(p, dict) and p.get("machine") in loaded]
            check_points(machines, points)
        debug = row.get("debug") or {}
        debugger = Debugger.from_state(debug, run_id)
        debugger.set_points(breakpoints=breakpoints, watchpoints=watchpoints)
        state = {**debugger.state(), "paused": debug.get("paused")}  # where it was held, for the resume and the view
        if not self.store.update_debug_unowned(run_id, state, now=_utc()):
            raise ValueError(f"run {run_id} is running in {row.get('owner')}; change its breakpoints and "
                             "watchpoints there")

    @staticmethod
    def _persist_control(run_id: str, live: LiveRun) -> None:
        """Store a control's effect; a refused write means another process took the run meanwhile."""
        live.ctx.persist()
        if live.ctx.lost:
            raise _lost(run_id)

    def evaluate(self, run_id: str, expr: str) -> Any:
        return self._live(run_id).ctx.debugger.evaluate(expr)

    def assign(self, run_id: str, path: str, expr: str) -> Any:
        live = self._live(run_id)
        try:
            value = live.ctx.debugger.assign(live.ctx, path, expr)
        except asyncio.CancelledError:
            if live.ctx.lost:  # the fenced edit was refused: this process lost the run, not the caller's task
                raise _lost(run_id) from None
            raise
        live.ctx.persist()
        return value

    def send_event(self, run_id: str, name: str, data: Any = None, frame: Optional[str] = None) -> dict[str, Any]:
        return self._live(run_id).ctx.send_event(name, data, frame)

    async def taken(self, run_id: str, timeout: float = 1.0) -> None:
        """Until the run took the events its waiting frames accept, at most ``timeout``: after a send_event, a read
        shows what the event started, not the old wait with the event in the inbox. A run another process holds
        is read from runs.db, which its process writes when it takes them."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            live = self.live.get(run_id)
            if live is not None and live.task.done():
                return
            row = ({"status": live.ctx.status, "view": live.ctx.view()} if live is not None
                   else self.store.get_run(run_id))
            if not row or not row_event_due(row) or loop.time() >= deadline:
                return
            await asyncio.sleep(0.01 if live is not None else 0.05)

    async def wait(self, run_id: str, timeout: Optional[float] = None) -> dict[str, Any]:
        """Until the run ends, pauses or waits for an event it has not got yet (or ``timeout``); the run's row."""
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        await asyncio.sleep(0)
        while True:
            live = self.live.get(run_id)
            if live is not None:
                # the sleep above gave it its turn: an event sent before is taken, the wait is a new one
                if live.task.done() or live.ctx.status in ("paused", "waiting"):
                    break
                pause = 0.05
            else:  # owned by another process (or finished): read its row, but do not spin on the database
                row = self.store.get_run(run_id)
                if row is None:
                    raise KeyError(run_id)
                if row["status"] != "running" and not row_event_due(row):
                    return row
                pause = 0.5
            if deadline is not None and loop.time() >= deadline:
                break
            await asyncio.sleep(pause if deadline is None else max(0.0, min(pause, deadline - loop.time())))
        row = self.store.get_run(run_id)
        if row is None:
            raise KeyError(run_id)
        return row

    def describe(self, run_id: str) -> dict[str, Any]:
        row = self.store.get_run(run_id)
        if row is None:
            raise KeyError(run_id)
        # a copy: the kept one is no caller's to change
        row["param_defaults"] = copy.deepcopy(self._definition_facts(run_id, row.pop("definition", None))["defaults"])
        # the hand-over between processes, not the run: the answers keep refusals with the data they refused
        row.pop("control", None)
        row.pop("control_answer", None)
        row["active"] = run_id in self.live
        row["terminal"] = row["status"] in TERMINAL_STATUSES
        return row

    def output_tokens(self, run_id: str) -> tuple[Optional[int], int]:
        """The run's limits.max_output_tokens -- of its own definition's root machine, None without one -- and its
        own run.output_tokens, as ``budget`` answers for USD."""
        live = self.live.get(run_id)
        if live is not None:
            return live.ctx.machine.spec.limits.max_output_tokens, live.ctx.spent[1]
        used = self.store.run_output_tokens(run_id)
        if used is None:  # no journal rows (retention kept only what it spent)
            used = int(((self.store.spend(run_id) or {}).get("tokens") or {}).get("completion", 0))
        return self._definition_facts(run_id)["max_output_tokens"], int(used)

    def budget(self, run_id: str) -> tuple[Optional[float], float]:
        """The run's limits.max_cost -- of its own definition's root machine, None without one -- and its own
        run.cost: the running total while it runs here, else the same sum from its journal (RunStore.run_cost: a
        fork's copied rows count, as its guard counts them; never the runs it started) (FEAT-6). The limit is read once per run: a definition never changes."""
        live = self.live.get(run_id)
        if live is not None:
            return live.ctx.machine.spec.limits.max_cost, round(live.ctx.spent[0], 6)
        cost = self.store.run_cost(run_id)
        if cost is None:  # no journal rows (retention kept only what it spent)
            cost = (self.store.spend(run_id) or {}).get("cost") or 0.0
        return self._definition_facts(run_id)["max_cost"], round(float(cost), 6)

    def _definition_facts(self, run_id: str, definition: Any = None) -> dict[str, Any]:
        """What describe and budget read of a run's definition, from one parse each (RT-2) -- a large one takes a
        second. ``defaults``: the defaults its params were given under (the definition of the run that was started
        with them, not the file now): who starts it again can tell a value that was the default then from one
        chosen -- the panel's form sent every default, and a default the machine changed since would come back as
        a choice. A fork takes its source's params as they are, also onto the current file: its origin's definition
        is the one. ``max_cost``: its own root machine's limits.max_cost, None without one. Read once per run (a
        definition never changes); {} and None when it cannot be read -- kept, unless the store failed: that is
        asked again next time. The kept dict itself: a caller copies what it hands on."""
        facts = self._facts.get(run_id)
        if facts is not None:
            return facts
        try:
            if definition is None:
                definition = (self.store.get_run(run_id) or {}).get("definition")
            origin = self._origin(run_id)
            source = (self.store.get_run(origin) or {}).get("definition", definition) if origin != run_id else definition
        except Exception:  # the store, not the definition: asked again next time
            logger.debug("run %s: its definition not read", run_id, exc_info=True)
            return {"defaults": {}, "max_cost": None, "max_output_tokens": None}
        own = self._root_spec(run_id, definition)
        spec = own if source is definition else self._root_spec(run_id, source)
        facts = {"defaults": {name: param.default for name, param in spec.params.items() if param.default is not None}
                             if spec is not None else {},
                 "max_cost": own.limits.max_cost if own is not None else None,
                 "max_output_tokens": own.limits.max_output_tokens if own is not None else None}
        with self._facts_lock:  # nobody else drops the entry this one is about to drop
            if len(self._facts) >= run_constants.DEFAULTS_KEPT:
                self._facts.pop(next(iter(self._facts)), None)
            self._facts[run_id] = facts
        return facts

    @staticmethod
    def _root_spec(run_id: str, definition: Any) -> Any:
        """The root machine's spec of a definition, no companion module run; None when it does not load."""
        try:
            tree = loader.load_snapshot(definition, execute_python=False)
            return tree.files[tree.root].spec if tree.root in tree.files else None
        except Exception:  # a definition from before snapshots, or one that does not load: nothing to tell
            logger.debug("run %s: its definition does not load", run_id, exc_info=True)
            return None


# What callers outside the engine take from here; the knobs a test turns (LEASE_SECONDS and the other
# settings) are read through run_constants, so this name is a copy for reading once, not for patching.
__all__ = ["ACTIVE_STATUSES", "JOURNAL_FORMAT", "LEASE_SECONDS", "REWOUND", "TRANSIENT_ERRORS", "LiveRun",
           "RunContext", "RunManager", "failed_transiently", "key_steps"]
