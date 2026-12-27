"""What every part of a running run shares: its state and cost, its status and the rows it writes, its semaphore slots, going live, and how it stops."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, NoReturn, Optional

from agent_system.core.cancellation import SHUTDOWN
from agent_system.llm.model_tiers import current_llm_tiers
from plugins.stategraph.kinds import ActivityError
from plugins.stategraph.model.loader import MachineTree

from . import run_constants
from .activity import ReplayDivergence
from .backend import NoBackend
from .debugger import Debugger
from .interpreter import Frame
from .journal import RunStore, utc_now
from .machine import Machine
from .run_constants import (
    NO_MOCK,
)
from .run_history import (
    _utc,
)

logger = logging.getLogger("plugins.stategraph.engine.runner")  # one logger for the runner, as before the split


@dataclass
class _Pending:
    key: str
    name: str
    data: Any
    frame: Optional[str]          # target frame prefix; None = any frame that accepts it
    explicit: bool = False        # the sender named the frame: dropped when it ends, not handed to another
    arrived: float = field(default_factory=time.monotonic)


class RunState:
    """What every part of a running run shares: its state and cost, its status and the rows it writes, its semaphore slots, going live, and how it stops."""

    NO_MOCK = NO_MOCK

    def __init__(self, *, run_id: str, store: RunStore, machine: Machine, backend: Any = None,
                 mocks: Optional[dict[str, Any]] = None, mock_only: bool = False,
                 debugger: Optional[Debugger] = None, token: Any = None,
                 owner: Optional[str] = None, origin: Optional[str] = None,
                 live: Optional[dict[str, Any]] = None):
        self.id = run_id
        #: the caller's objects for call functions (``sg.live``; not ``self.live``, the replay flag): never
        #: journaled, so a run resumed by another process -- or without them -- sees an empty mapping, and a
        #: function that needs them says so
        self.live_objects = dict(live or {})
        #: what the session above chose for its sub-agents' models (llm/model_tiers.py): as the run was launched,
        #: then as of the last turn that reached it (service take_tiers); each activity attempt runs under it
        self.llm_tiers = current_llm_tiers.get()
        self.origin = origin or run_id   # the first run of a fork chain: stable across forks (run.origin)
        self.null_params_kept = False    # journal format 1: an explicit null param is the value (bind_params)
        self.store = store
        self.machine = machine
        self.backend = backend or NoBackend()
        self.mocks = dict(mocks or {})
        self.mock_only = mock_only
        self.debugger = debugger or Debugger()
        self.token = token
        self.owner = owner
        self.frames: list[Frame] = []
        self.root: Optional[Frame] = None
        self.status = "running"
        self.finished = False
        self.cancelled = False           # the run is ending: a terminate, or limits.timeout (§3.10)
        self.timed_out = False           # ... and it was limits.timeout: the run ends failed, not cancelled
        self.cancel_pending = False      # a terminate journaled before a crash: carried out once replay is done
        self.cancel_reason: Optional[str] = None  # who the terminate came from, when not an operator (its error)
        self.stopping = False            # the process stops: frames end without their finally (the run resumes)
        self.divergence: Optional[str] = None  # the first replay divergence: no finally runs any more (§3.10)
        self.begun = False               # the run's task ran its first line (a cancel before that would lose the run)
        self.task: Optional[asyncio.Task] = None  # the run's own task (_launch)
        # the activity timeouts running in the run's own task: a cancel of theirs is the engine's, not one from
        # outside (halted_from_outside)
        self.timeouts: list[Any] = []
        self.resource_sources: dict[str, Any] = {}  # a fork: the source run's resource values (§2.8)
        # ... and before them, as the source's own history had them: [{values, until}] -- values held for the
        # top-level steps before until (a chain of forks); the source's values follow the last of them
        self.resource_chain: list[dict[str, Any]] = []
        # a fork: the top-level step its root resources open (fork) at -- ctx is the source's there; None: at the
        # frame's start (a run, or a fork journaled before resources opened at the fork point)
        self.fork_point: Optional[int] = None
        self.forking: Optional[Frame] = None  # the root frame while its resources wait for the fork point
        self.token_watch: Optional[asyncio.Future] = None  # terminates the run when its token is cancelled
        self.lost = False                # another process owns the run now (fenced write failed)
        self.on_lost: Optional[Callable[[str], None]] = None
        self.waiting: set[str] = set()   # prefixes of frames in a wait state
        self.busy = 0                    # leaf activities running live right now
        self.callback_base = "/plugins/stategraph/callback"  # the manager's, set as it launches the run
        limit = machine.spec.limits.concurrency  # the root machine's: it bounds the whole run
        self.gate: Optional[asyncio.Semaphore] = asyncio.Semaphore(limit) if limit else None
        self.running_seconds = 0.0
        self._running_since: Optional[float] = time.monotonic()
        self._request_seq = 0
        #: run.cost: what the activity outcomes met so far cost (meta.cost) -- counted as each is journaled or
        #: replayed, so a replay reads the same value at the same point; limits.max_cost bounds it
        self.cost = 0.0
        #: run.output_tokens: the same for their LLM output (meta.tokens.completion); limits.max_output_tokens bounds it
        self.output_tokens = 0
        #: what no outcome row carries, for the limits only (and what the run is shown to have spent): an attempt a stop
        #: cut (a fail-fast or join: first sibling, an until, a timeout above it) and the rows a resume set aside
        #: (REWOUND). Not in run.cost / run.output_tokens: expressions read those, and a replay must see what live saw
        self.cost_aside = 0.0
        self.output_tokens_aside = 0
        #: the original exception behind the error that ended the run (a call's own code raised it), in this process
        #: only: never journaled -- an in-process caller of the run gets it back (FEAT-12)
        self.exception: Optional[BaseException] = None
        self._edit_seq = 0
        #: the instance's semaphores (name -> capacity) and hold period, read at each try (a reload changes them)
        self.semaphores: Callable[[], tuple[dict[str, Any], float]] = lambda: ({}, run_constants.SEMAPHORE_HOLD_SECONDS)
        self.slot_waits: dict[str, dict[str, Any]] = {}  # acquire key (or "reclaim") -> the slot it waits for
        self.journal_rows = 0  # the rows the replay goes through: the lifecycle row of where it went live says so
        self._slots_back: Optional[asyncio.Event] = None  # set once a resume that went live holds its slots again
        self._late_claim = False  # a replay claimed a slot after the run went live (claimed): went_live checks it
        # journal state for replay
        self.recorded: dict[str, dict[str, Any]] = {}
        self.ends: dict[str, dict[str, Any]] = {}   # "<frame>end" -> how that frame ended (§3.10)
        self.cancelled_below: set[str] = set()  # keys whose frames a cancel had reached: their endings are bounded
        self.interrupted: set[str] = set()   # keys of activities that raised interrupted (never retried, §5.5)
        self.started: dict[str, dict[str, Any]] = {}
        # child key -> the seq of the row a join (first, count) wrote when it saw that child end: the order they
        # ended in (an activity's row keeps the seq it started with). None: written by this process
        self.joined: dict[str, Optional[int]] = {}
        self.consumed: dict[str, dict[str, Any]] = {}
        self.timers: set[str] = set()
        self.edits: dict[str, list[dict[str, Any]]] = {}
        self.step_hashes: dict[str, str] = {}
        # "<frame>s<N>" -> {"keys": {ctx key: hash}, "config": [states]} of the step row: what a divergence names
        self.step_details: dict[str, dict[str, Any]] = {}
        # "<frame>s<N>" -> the guards that step's dispatch evaluated, in order (its transition or discard row)
        self.step_guards: dict[str, list[dict[str, Any]]] = {}
        self.var_snapshots: dict[str, dict[str, Any]] = {}
        #: machine id -> the definition of a machine chosen at run time, as the run recorded it when it first started
        #: it (a machine_def row): what a resume, a replay and a fork run, whatever its file or the store say now
        self.machine_defs: dict[str, dict[str, Any]] = {}
        self._chosen: dict[str, Machine] = {}
        #: finds a machine for this run by id: ``(its validated tree, None)``, or ``(None, why it cannot run here)``
        #: -- set by whoever launches the run (the plugin's service); None: the run can choose no machine
        #: RunManager.llm_profile_misfit, for the params of a submachine; None: unchecked.
        self.llm_profile_misfit: Optional[Callable[..., Optional[str]]] = None
        self.find_machine: Optional[Callable[[str], tuple[Optional[MachineTree], Optional[str]]]] = None
        self.deadlines: dict[str, float] = {}
        self.wait_since: dict[str, float] = {}  # since when a wait state waits, per entry (a resume keeps it)
        self.fork_step: Optional[int] = None    # a fork: the top-level step it runs live from
        self.frontier: dict[str, int] = {}
        self.mock_uses: dict[str, int] = {}   # path -> mocks consumed (restored from the journal on resume)
        # events
        self.inbox: list[_Pending] = []
        self._inbox_changed = asyncio.Event()
        self._load_journal()
        self.live = not self.frontier

    # ------------------------------------------------------------ journal
    def _load_journal(self) -> None:
        """Read the journal back into this run: RunReplay does, as __init__ ends."""
        raise NotImplementedError

    def note_outcome(self, key: str, status: str, data: dict[str, Any]) -> None:
        """An activity's outcome, journaled now or loaded from the journal: what replay and retries read."""
        self.recorded[key] = {"status": status, "data": data}
        if status == "error" and (data.get("error") or {}).get("type") == "interrupted":
            self.interrupted.add(key)

    def add_cost(self, *rows: dict[str, Any]) -> None:
        """run.cost and run.output_tokens: add what these activity rows' data cost (``meta.cost``,
        ``meta.tokens.completion``)."""
        for data in rows:
            meta = (data or {}).get("meta")
            self.cost += self.cost_of(meta)
            self.output_tokens += self.output_tokens_of(meta)

    def set_aside(self, meta: Optional[dict[str, Any]]) -> None:
        """Count toward the limits what an activity's ``meta`` spent that no outcome will carry (cost_aside)."""
        self.move_aside(self.cost_of(meta), self.output_tokens_of(meta))

    def move_aside(self, cost: float, tokens: int) -> None:
        """Add to cost_aside / output_tokens_aside -- a negative amount: an outcome took over what was set aside."""
        self.cost_aside += cost
        self.output_tokens_aside += tokens

    @property
    def spent(self) -> tuple[float, int]:
        """(USD, output tokens) the run has spent against limits.max_cost / limits.max_output_tokens: its outcomes and
        what was set aside -- not yet what an attempt in flight spends (_over_budget adds its own)."""
        return self.cost + self.cost_aside, self.output_tokens + self.output_tokens_aside

    def count_recorded(self, key: str) -> None:
        """run.cost: add what the recorded activity at ``key`` -- and, a composite, every activity below it -- cost,
        as it counted live (its replay, or a join that ends on its recorded error without replaying it)."""
        below = f"{key}/"
        self.add_cost((self.recorded.get(key) or {}).get("data") or {},
                      *(row["data"] for name, row in self.recorded.items() if name.startswith(below)))

    @staticmethod
    def cost_of(meta: Optional[dict[str, Any]]) -> float:
        """What an activity's ``meta`` says it cost (``meta.cost``; 0 without a number)."""
        cost = (meta or {}).get("cost")
        return cost if isinstance(cost, (int, float)) and not isinstance(cost, bool) else 0.0

    @staticmethod
    def output_tokens_of(meta: Optional[dict[str, Any]]) -> int:
        """The LLM output tokens an activity's ``meta`` says it produced (``meta.tokens.completion``; 0 without)."""
        tokens = (meta or {}).get("tokens")
        value = tokens.get("completion") if isinstance(tokens, dict) else None
        return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0

    def next_request_id(self) -> str:
        """``<run>_NNN``, unique over the run's whole life: the count is journaled before the id is used, so a
        resume goes on after it -- an agent run in flight at a crash left no outcome that names its id."""
        self._request_seq += 1
        self.write("trace", "request_seq", status="request_seq", data={"n": self._request_seq})
        return f"{self.id}_{self._request_seq:03d}"

    # ------------------------------------------------------------ debugger edits, trace, view
    def record_edit(self, frame: Frame, hook: str, path: str, value: Any, *, repair: bool = False) -> None:
        """``repair``: the activity's out, not a ctx path -- marked, so an older journal's ``out`` (then ctx.out)
        keeps its meaning."""
        self._edit_seq += 1
        at = f"{frame.prefix}s{frame.step}:{hook}"
        self.write("edit", f"{at}:{self._edit_seq}", state=frame.leaf.name if frame.leaf else None,
                   status="applied", data={"at": at, "path": path, "value": value, **({"repair": True} if repair else {})})

    def trace(self, frame: Frame, what: str, *, state: Optional[str] = None, data: Any = None, tag: str = "") -> None:
        """``tag`` tells apart rows of one kind a step writes for one state more than once (a pause at enter and
        one at exit): ``<frame>s<N>:<what>:<tag>:<state>``."""
        key = f"{frame.prefix}s{frame.step}:{what}:{f'{tag}:' if tag else ''}{state or ''}"
        self.write("trace", key, state=state, status=what,
                          data={"machine": frame.machine.id, "frame": frame.prefix, "step": frame.step,
                                **(data or {})})

    def set_status(self, status: str, *, write: bool = True) -> None:
        now = time.monotonic()
        if self.status == "running" and status != "running" and self._running_since is not None:
            self.running_seconds += now - self._running_since
            self._running_since = None
        elif status == "running" and self.status != "running":
            self._running_since = now
        self.status = status
        if write:
            self.persist()

    def refresh_status(self) -> None:
        """The run's status from its frames (§5): paused > running (a leaf activity works) > waiting > running."""
        if self.finished:
            return
        if self.debugger.paused is not None:
            status = "paused"
        elif self.busy > 0:
            status = "running"
        elif self.waiting or self.slot_waits:
            status = "waiting"
        else:
            status = "running"
        if status != self.status:
            self.set_status(status)

    def elapsed_running(self) -> float:
        extra = time.monotonic() - self._running_since if self._running_since is not None else 0.0
        return self.running_seconds + extra

    def view(self) -> dict[str, Any]:
        return {"frames": [frame.view() for frame in self.frames], "live": self.live,
                "running_seconds": round(self.elapsed_running(), 1),
                "inbox": [{"name": p.name, "frame": p.frame} for p in self.inbox],
                # the semaphore slots it waits for (FEAT-2): {semaphore, frame, since} -- slot: one a resume takes back
                **({"slot_waits": list(self.slot_waits.values())} if self.slot_waits else {}),
                # mock paths no activity used (yet): at the end, a typo -- the activity it meant ran for real
                "mocks_unused": sorted(path for path in self.mocks if not self.mock_uses.get(path))}

    def persist(self, **extra: Any) -> None:
        if self.lost:
            return
        try:
            self._write_row(**extra)
        except Exception:  # the view is for display; a failed write must not stop the run
            logger.warning("stategraph: could not persist the view of run %s", self.id, exc_info=True)

    async def persist_end(self, **extra: Any) -> bool:
        """The run's end -- unlike the view, it must reach the store: a lost end write leaves the run 'running'
        until its lease runs out and the sweep calls it interrupted. Retried (once only while the process stops: the
        sweep marks what is left, and each try can hold the loop for the database's busy timeout); should every try
        fail, a resume of that interrupted run replays to the same end. Whether the end was stored."""
        delays = [] if self.stopping else list(run_constants.END_WRITE_DELAYS)
        while not self.lost:
            try:
                self._write_row(**extra)
                return not self.lost  # a refused (fenced) write: another process owns the run and ends it
            except Exception:
                if not delays:
                    logger.error("stategraph: the end of run %s was not stored; it stays running until its lease "
                                 "runs out, and a resume replays it to this end", self.id, exc_info=True)
                    return False
                logger.warning("stategraph: could not store the end of run %s; trying again", self.id, exc_info=True)
                await asyncio.sleep(delays.pop(0))
        return False

    def _write_row(self, **extra: Any) -> None:
        status = extra.pop("status", self.status)
        changed = self.store.update_run(self.id, fence=self.owner, status=status, view=self.view(),
                                        debug=self.debugger.state(),
                                        lease_until=_utc(run_constants.LEASE_SECONDS) if not self.finished else _utc(-1),
                                        **extra)  # a finished run releases its lease: takeable at once
        if changed == 0 and self.owner is not None:
            self.lose()

    def lose(self) -> None:
        """Another process took this run (our lease had expired): stop here without writing anything more."""
        if self.lost:
            return
        self.lost = True
        logger.warning("stategraph: run %s was taken over by another process; stopping the local copy", self.id)
        if self.on_lost is not None:
            self.on_lost(self.id)

    def write(self, kind: str, key: str, **fields: Any) -> None:
        """Every journal write of the run, fenced by its owner: a lost run stops instead of overwriting."""
        if self.lost:
            raise asyncio.CancelledError()
        if not self.store.record(self.id, kind, key, fence=self.owner, **fields):
            self.lose()
            raise asyncio.CancelledError()

    def stop_here(self) -> NoReturn:
        """A frame of an ending run is where its journal ends: it ends here (§3.10). A terminate journaled before
        a crash is carried out now -- at a leaf activity, a wait, a new step or a frame's end, never at a
        composite that goes on."""
        if self.cancel_pending:
            self.carry_out_cancel()
        raise asyncio.CancelledError()

    def carry_out_cancel(self) -> None:
        """A terminate (or timeout) journaled before a crash takes effect now, past the replayed prefix."""
        self.cancel_pending = False
        self._begin_ending()

    @property
    def ending(self) -> bool:
        """A terminate or timeout reached the run, or is journaled and on its way: nothing pauses it any more."""
        return self.cancelled or self.cancel_pending

    def may_finalize(self) -> bool:
        """Whether an ending frame runs its finally and close activities: not on a halt -- the process stops,
        or it lost the run -- where a resume ends the frame instead; not once a replay diverged, since the run's
        state is not trusted then (§3.10)."""
        self.halted_from_outside()
        return not self.stopping and not self.lost and self.divergence is None

    def token_cancelled(self) -> bool:
        """Whether the run's cancellation token -- its own, or its backend's (what _watch_token sees) -- is
        cancelled: its caller cancelled it, which terminates the run (§5.8)."""
        return any(getattr(token, "is_cancelled", False) is True
                   for token in (self.token, getattr(self.backend, "token", None)))

    def token_stopping(self) -> bool:
        """Whether the run's token was cancelled because the process stops (cancellation.SHUTDOWN): a halt, not its
        caller's cancel -- the run is interrupted and resumes once the process is back."""
        return any(getattr(token, "reason", None) == SHUTDOWN
                   for token in (self.token, getattr(self.backend, "token", None)))

    def cut_while_stopping(self) -> None:
        """A cancel out of the run's own work -- an activity whose code stopped on a token -- while the run's token
        says the process stops: a halt, from here on as on ``shutdown`` (also mid-terminate: a resume carries the
        journaled end out). Asked only where such a cancel arrives: the token alone does not stop a run that goes
        on to its end in the same moment -- its finally and its slots' release would be skipped."""
        if not self.stopping and self.token_stopping():
            self.stopping = True

    def halted_from_outside(self) -> bool:
        """Whether the run's own task is being cancelled by something the engine did not ask for -- the event loop's
        teardown when the process stopped without ``shutdown`` (a forced exit), say. Not a terminate, a timeout, a
        stop or a lost lease (each sets its flag first), nor an activity's own timeout in that task: that is a
        halt, and from here on the run stops as on ``shutdown`` -- interrupted, without its finally activities. A stop
        of the process (SHUTDOWN) sets ``stopping`` before any cancel of the task: the token watch, ``interrupt``,
        ``shutdown``; a cancel out of an activity's own code does through cut_while_stopping."""
        task = self.task
        if (self.stopping or task is None or self.cancelled or self.lost or self.divergence is not None
                or self.token_cancelled()):  # a cancelled token: the caller's cancel, a terminate on its way
            return self.stopping
        own = sum(1 for owner, deadline in self.timeouts if owner is task and deadline.expired())
        if task.cancelling() > own:
            self.stopping = True
        return self.stopping

    def diverged(self, message: str) -> ReplayDivergence:
        """The divergence to raise: from here on no finally runs, in this frame or any other, and the run ends
        diverged even where something catches it (§3.10, §5.4)."""
        if self.divergence is None:
            self.divergence = message
        return ReplayDivergence(message)

    def cancel(self, *, timed_out: bool = False, reason: Optional[str] = None) -> None:
        """The run's ending begins: a terminate, or ``limits.timeout`` (§3.10). The first one counts; it is
        journaled, so a crash while the finally activities run still ends the run the same way. ``reason``: who
        terminated it, named in its error (``terminated by <reason>``)."""
        if self.cancelled:
            return
        if reason and self.cancel_reason is None and not self.cancel_pending:
            self.cancel_reason = reason
        if self.cancel_pending:  # a journaled one is still on its way: it counts, and takes effect now
            self.carry_out_cancel()
            return
        if not self.lost:
            try:
                if not self.store.record(self.id, "trace", "cancel", fence=self.owner, status="cancel",
                                         data={"timed_out": timed_out,
                                               **({"by": self.cancel_reason} if self.cancel_reason else {})}):
                    self.lose()
            except Exception:
                logger.warning("stategraph: could not journal the terminate of run %s", self.id, exc_info=True)
        self.timed_out = timed_out
        self._begin_ending()

    def _begin_ending(self) -> None:
        self.cancelled = True
        self.debugger.release()  # a pause -- say in a finally's submachine -- must not hold the ending
        if self.token is not None and hasattr(self.token, "cancel"):
            try:
                self.token.cancel()
            except Exception:
                logger.debug("cancel token of %s raised", self.id, exc_info=True)

    # ------------------------------------------------------------ semaphores (FEAT-2)
    def _slot_cutoff(self) -> tuple[dict[str, Any], str]:
        """The instance's semaphores now, and the time before which an interrupted holder's hold ran out."""
        semaphores, hold = self.semaphores()
        return semaphores, _utc(-float(hold))

    async def take_slot(self, act: Any, name: str, sem_key: str = "") -> int:
        """The acquire kind: a slot of semaphore ``name`` for the activity's frame -- the lowest free index of its
        ``sem_key`` (the capacity counts per key: one run per ticket is a capacity-1 semaphore keyed by it). While
        every slot is held it waits: the run shows ``waiting`` (``slot_waits`` in its view), which is no running
        time; a pause takes effect here, at hook ``wait`` (it takes no set: nothing of the state has run yet that
        a replay could apply it to). The capacity is read at every try: a reload changes it."""
        frame = act.frame
        waiting = False
        try:
            while True:
                semaphores, cutoff = self._slot_cutoff()
                capacity = semaphores.get(name)
                if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
                    raise ActivityError("config", f"{act.path}: semaphore {name!r} is not configured (the "
                                                  "instance's semaphores setting: name -> capacity)")
                try:
                    slot = self.store.acquire_slot(name, capacity, self.id, act.key, frame.prefix, cutoff=cutoff,
                                                   fence=self.owner, sem_key=sem_key)
                except PermissionError:  # another process owns the run now
                    self.lose()
                    raise asyncio.CancelledError() from None
                if slot is not None:
                    return slot
                if not waiting:
                    waiting = True
                    self.slot_waits[act.key] = {"semaphore": name, **({"sem_key": sem_key} if sem_key else {}),
                                                "frame": frame.prefix, "since": utc_now()}
                    self.refresh_status()
                    self.persist()
                if self.debugger.mode == "pause" and not self.ending:
                    await self.debugger.pause(self, frame, frame.leaf, "wait", "paused while waiting for a slot of "
                                              f"{name}{f' [{sem_key}]' if sem_key else ''}", None)
                    continue
                await asyncio.sleep(run_constants.SLOT_POLL_SECONDS)
        finally:
            if waiting:
                self.slot_waits.pop(act.key, None)
                self.refresh_status()

    def claimed(self, now: bool) -> None:
        """A replayed acquire claimed its slot (``now``: it held none under that key). Before the run went live,
        went_live's reclaim_slots checks it; after -- another branch of a parallel went live first, or a composite
        replayed later re-applies the acquires below it -- the next went_live of any branch does, and every
        branch waits for it there: nothing runs live before a went_live, so nothing works on that slot unchecked."""
        self._late_claim = self._late_claim or (now and self.live)

    async def reclaim_slots(self) -> None:
        """A resumed or forked run holds the semaphore slots of its replayed prefix again before it goes on: the
        rows of its holds outlive an interruption, and a replayed acquire claims its slot (AcquireKind.replayed).
        One another run took over after the hold period ran out: it waits until that one gives it back (its
        replayed prefix chose by that slot index) -- unless the run is ending: its frames' end releases every hold
        anyway, so it waits for none (a terminate of an interrupted holder must not hang on another run). Journaled:
        a lifecycle row ``slots``."""
        began, held, taken = time.monotonic(), None, []
        try:
            while True:
                _, cutoff = self._slot_cutoff()
                held, taken = self.store.reclaim_slots(self.id, cutoff=cutoff)
                if not taken or self.ending:
                    break
                for hold in taken:
                    self.slot_waits.setdefault(f"reclaim:{hold['key']}", {
                        "semaphore": hold["name"], **({"sem_key": hold["sem_key"]} if hold.get("sem_key") else {}),
                        "slot": hold["slot"], "since": utc_now()})
                self.refresh_status()
                self.persist()
                await asyncio.sleep(run_constants.SLOT_POLL_SECONDS)
        finally:
            if any(key.startswith("reclaim:") for key in self.slot_waits):
                self.slot_waits = {k: v for k, v in self.slot_waits.items() if not k.startswith("reclaim:")}
                self.refresh_status()
        if held:
            try:
                self.store.lifecycle(self.id, "slots", {"held": held, "waited_s": round(time.monotonic() - began, 1),
                                                        "process": self.owner,
                                                        **({"not_back": taken} if taken else {})})
            except Exception:
                logger.warning("stategraph: run %s: the row of its slots not written", self.id, exc_info=True)

    async def went_live(self, where: str) -> None:
        """The run passes its journal here (``where``: the key of the activity, wait or step that is live). A resume
        or fork says so once -- a lifecycle row with the key and the journal rows it replayed, and a log line (DBG-8)
        --, holds the semaphore slots its replay holds again (FEAT-2: it may wait for one here), and stores the
        view it went live with: the replay before stored none (RES-3)."""
        if self.live:
            # another branch went live first, or a slot was claimed since (claimed): not on before the slots are back
            while self._late_claim or not (self._slots_back is None or self._slots_back.is_set()):
                if self._slots_back is not None and not self._slots_back.is_set():
                    await self._slots_back.wait()
                else:
                    self._late_claim = False
                    self._slots_back = asyncio.Event()
                    try:
                        await self.reclaim_slots()
                    finally:
                        self._slots_back.set()
            return
        self.live = True
        self._slots_back = asyncio.Event()
        try:
            await self._go_live(where)
        finally:
            self._slots_back.set()

    async def _go_live(self, where: str) -> None:
        logger.info("stategraph: run %s of %s went live at %s after replaying %d journal row(s)", self.id,
                    self.machine.id, where, self.journal_rows)
        if not self.lost:
            try:
                self.store.lifecycle(self.id, "live", {"key": where, "rows": self.journal_rows,
                                                       "process": self.owner})
            except Exception:  # a row for the record: it never stops the run
                logger.warning("stategraph: run %s: the row of where it went live not written", self.id,
                               exc_info=True)
        await self.reclaim_slots()
        self.persist()

    def mock_for(self, path: str) -> Any:
        """The mock for an activity path; ``$visits`` counts uses of the path across the whole run, so a
        submachine called again (a new frame each time) still gets the next answer."""
        if path not in self.mocks:
            return NO_MOCK
        value = self.mocks[path]
        used = self.mock_uses.get(path, 0) + 1
        self.mock_uses[path] = used
        if isinstance(value, dict) and isinstance(value.get("$visits"), list) and value["$visits"]:
            sequence = value["$visits"]
            return sequence[min(used, len(sequence)) - 1]
        return value
