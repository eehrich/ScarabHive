"""Runs: the context the frames of one run share, and the manager that starts, resumes and forks runs.

A run executes as an asyncio task in the process that started it; the owning
process holds a lease on the run row (docs/stategraph_design.md §5.7).
Everything another process needs to continue it lives in the store: the
definition snapshot, the journal (activity outcomes, consumed events, timers,
debugger edits, context hashes) and the breakpoints. ``resume`` re-runs the
interpreter against that journal (§5.3); ``fork`` does the same with the
journal cut at a top-level step (§5.6).
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import json
import logging
import os
import re
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, NoReturn, Optional

from agent_system.core.cancellation import SHUTDOWN
from agent_system.core.request_context import current_run_skills, current_tool_scope
from plugins.stategraph.kinds import ActivityError
from plugins.stategraph.model.code import fingerprint, jsonable
from plugins.stategraph.model.loader import MachineTree, load_snapshot
from plugins.stategraph.model.spec import parse_duration
from .activity import _IN_ENDING, ReplayDivergence
from .backend import CALL_SPEND, NoBackend
from .debugger import Debugger, UnknownState, apply_edit, check_points, known_states, unknown_state
from .interpreter import Frame, RunAbort, bind_params
from .journal import ACTIVE_STATUSES, TERMINAL_STATUSES, RunStore, resumable_failure, utc_now
from .machine import Machine, compile_tree, unresolved_calls

logger = logging.getLogger(__name__)

#: A run's journal format (its runs row, kept for its forks): 1 bound an explicit null param as the value, 2 as
#: no value (the default applies). The engine reads both: a run replays with the binding it started with.
JOURNAL_FORMAT = 2
READABLE_FORMATS = (1, 2)


def null_params_kept(row: dict[str, Any]) -> bool:
    """Whether the run binds an explicit null param as the value (journal format 1; a row without one predates it)."""
    return int(row.get("journal_format") or 1) == 1


LEASE_SECONDS = 60
#: The lease says the PROCESS lives, so it is renewed from a thread of its own: a call that holds the event loop
#: (synchronous work of minutes -- a caller's long passes) must not lose its run to another process.
HEARTBEAT_SECONDS = 20
#: How often the owner of live runs takes the control requests of other processes (RunStore.request_control).
CONTROL_POLL_SECONDS = 1.0
#: How often a run waiting for a semaphore slot looks again (FEAT-2): its holders may be runs of other processes.
SLOT_POLL_SECONDS = 1.0
#: How long an interrupted holder keeps its semaphore slot (the instance's semaphore_hold_seconds overrides it):
#: a restart resumes it within that time and it goes on with its slot; after it the slot is free for others.
SEMAPHORE_HOLD_SECONDS = 300.0
#: The control actions another process may ask the owner for: no arguments to check against the owner's machine.
REMOTE_CONTROLS = ("pause", "continue", "step", "terminate")
#: Pauses between the tries of a run's end write: the view may fail to store, the end must not (§5.7).
END_WRITE_DELAYS = (0.5, 1.0, 2.0, 4.0, 8.0)
#: the runs whose param defaults describe() keeps read (a panel polls one run: each poll would parse its definition)
DEFAULTS_KEPT = 256
_STEP = re.compile(r"s(\d+)")
#: A frame's keys without a step of their own: its resources (``r.<name>``) and its end (``end.<reason>...``).
#: A submachine frame below one of them still counts its steps.
_STEPLESS = ("r.", "end.")
NO_MOCK = object()
#: Error types of a failed run that the same request again (its ``run_key``) tries anew instead of getting the
#: failure again -- failures the machine did not cause: an attempt's own deadline (``timeout``), the two kinds that
#: end at a provider -- an agent's run and a decision model's call: a transport or provider error reaches the engine
#: only as their failure (an agent reports it as text), so every failure of theirs counts --, the engine itself
#: (``internal``: e.g. one "database is locked" on a journal write) and a replay that went another way (``diverged``: only a resume or fork replays). Not the run's own ``timed_out``: a
#: new run would spend the same budget. Not ``schema_invalid``, ``parse_failed`` or ``tool_failed``: the answer had
#: its feedback rounds, and a tool's error answers the same inputs the same way. Not ``interrupted`` either: a
#: non-idempotent activity a crash cut off is not started twice, and a new run would start every finished one again
#: -- the machine's error transition reconciles it, or the caller takes a new key. Every other failure is the
#: machine's answer.
TRANSIENT_ERRORS = frozenset({"timeout", "agent_failed", "decision_failed", "internal", "diverged"})


def failed_transiently(error: Any) -> bool:
    """Whether a failed run's error, or one of its unhandled causes, is transient (``TRANSIENT_ERRORS``)."""
    for _ in range(50):
        if not isinstance(error, dict):
            return False
        if error.get("type") in TRANSIENT_ERRORS:
            return True
        error = error.get("cause")
    return False


#: The journal rows a resume set aside (rewound_rows): kept under this prefix -- what they cost still counts (spend),
#: the panel lists them, a mock's $visits counts their visits -- and never replayed or forked: a resume's journal load
#: skips them but for that count, and no lookup of a fork matches a key under it.
REWOUND = "rewound."
#: A composite's attempt right after its key: ``a<n>/`` the n-th, nothing the first (activity._ATTEMPT).
_ATTEMPT_BELOW = re.compile(r"a(\d+)/")


class NotRewindable(ValueError):
    """A run that ended on a resumable failure its resume cannot run again alone (rewound_rows says why)."""


def _resumable_error(row: dict[str, Any]) -> bool:
    return row.get("status") == "error" and bool(((row.get("data") or {}).get("error") or {}).get("resumable"))


def _transient_error(row: dict[str, Any]) -> bool:
    return row.get("status") == "error" and failed_transiently((row.get("data") or {}).get("error"))


def rewound_rows(rows: list[dict[str, Any]], *, transient: bool = False) -> list[dict[str, Any]]:
    """The rows a resume sets aside in a run that ended on a resumable failure (docs/stategraph_design.md §5.3), so
    that activity runs again and nothing else does -- with ``transient``, on a transient one (TRANSIENT_ERRORS: the
    same request again, service._by_key): the innermost activity whose error is resumable and ended the
    run (each one, when several did -- two items of one map) with every row below it; the composites it was in
    (their outcome was its); and in every frame on its path, what came after it -- later steps and the frame's end
    with its finally and close activities. A sibling the failure cancelled (fail: fast, a quorum) has no outcome,
    only its ``started`` row: its innermost started row is set aside the same way, but of what ran below it only
    its frame's end -- the steps it had finished replay, a wait it stood in goes on. Everything else replays: the
    steps before, a map's other items, and edits.

    The failure that ended the run is the one whose every enclosing composite ended on it too: a refused branch a
    quorum outvoted, or a finally's failure (swallowed), ended nothing. Raises NotRewindable when a frame on its path
    (or below a cancelled sibling) has resources its end closed (their close activity ran): the steps before would
    replay with them closed. A resource without a close stays as it was opened."""
    activities = {r["key"]: r for r in rows if r["kind"] == "activity" and not r["key"].startswith(REWOUND)}
    reached: dict[str, int] = {}  # each frame's last step taken (a failure's trace is none)
    for r in rows:
        if not r["key"].startswith(REWOUND) and (r["kind"] == "activity" or r.get("status") == "step"):
            for prefix, step in key_steps(r["key"] if r["kind"] == "activity" else _head(r["key"])):
                reached[prefix] = max(reached.get(prefix, step), step)

    def ended_its_frame(row: dict[str, Any]) -> bool:
        """The frame went no further than the activity's step: a resumable error is never caught, a transient
        one an error transition may have handled -- the run went on, and that step is done."""
        steps = key_steps(row["key"])
        return not steps or reached.get(steps[-1][0], steps[-1][1]) <= steps[-1][1]

    failed = (lambda row: _transient_error(row) and ended_its_frame(row)) if transient else _resumable_error

    def ended_the_run(key: str) -> bool:
        return not _IN_ENDING.search(key) and all(
            failed(row) for k, row in activities.items() if key.startswith(f"{k}/"))

    stopped = [k for k, row in activities.items() if failed(row) and ended_the_run(k)]
    if not stopped:
        raise NotRewindable(f"its journal names no activity whose {'transient' if transient else 'resumable'} "
                            "failure ended it")
    within = {k for f in stopped for k in activities if f.startswith(f"{k}/")}  # the composites it ended
    cancelled = [k for k, row in activities.items() if row.get("status") == "started"  # not below a stopped one:
                 and any(k.startswith(f"{c}/") for c in within)                       # that goes aside whole
                 and not any(k.startswith(f"{f}/") for f in stopped if not any(
                     other.startswith(f"{f}/") for other in stopped))]   # (the innermost stopped ones)
    points = stopped + cancelled
    inner = [k for k in points if not any(other.startswith(f"{k}/") for other in points)]

    def open_frame(key: str) -> str:
        """The frame a cancelled composite had open: its current attempt's (``s0/b.a/m/``, ``s0/b.a/a2/m/``)."""
        attempt = int(((activities[key].get("data") or {}).get("attempt")) or 1)
        return f"{key}/m/" if attempt == 1 else f"{key}/a{attempt}/m/"

    for f in inner:  # the frames on its path -- and for a cancelled one, the frame it had open, which runs on
        frames = ({prefix for prefix, _ in key_steps(f)} | {f[:f.rfind("/m/") + 3] if "/m/" in f else ""}
                  | ({open_frame(f)} if f in cancelled else set()))
        held = {(p, k[len(p) + 2:].split("/", 1)[0]) for p in frames for k in activities if k.startswith(f"{p}r.")}
        closed = sorted(name for p, name in held if any(
            k.startswith(f"{p}end.") and k.endswith(f".close.{name}") for k in activities))
        if closed:
            raise NotRewindable(
                f"it stopped in a frame with resources ({', '.join(closed)}): its end closed them, and the steps a "
                "resume would replay used them -- fork it from the step it stopped at, or start it again")
    out = []
    for row in rows:
        key, kind = row["key"], row["kind"]
        base = key.split(":", 1)[0]
        if key.startswith(REWOUND) or kind == "edit" or (kind == "event" and key.startswith("pending:")):
            continue
        for f in inner:
            if base == f or base.startswith(f"{open_frame(f)}end" if f in cancelled else f"{f}/"):  # it, and what
                out.append(row)  # ran below it -- of a cancelled one only its open frame's end: its steps replay
                break
            if f.startswith(f"{base}/") and kind in ("activity", "trace"):  # a composite it was in
                out.append(row)
                break
            if any(base.startswith(prefix) and (base[len(prefix):].startswith("end")
                                                or ((m := _STEP.match(base[len(prefix):])) and int(m.group(1)) > step))
                   for prefix, step in key_steps(f)):                     # after it, in a frame on its path
                out.append(row)
                break
    return out


def ended_without_outcome(rows: list[dict[str, Any]], *, terminal: bool) -> set[str]:
    """The keys of ``started`` activity rows that will never get an outcome: an activity a fail-fast join or a quorum
    cancelled, one below a composite that has its outcome (or resumed interrupted) -- and every one of a run that
    ended. Their rows stay ``started`` (rewound_rows reads them); a reader shows them as ended without an outcome,
    not as in flight. Read time only: the journal is not changed."""
    ended = {r["key"] for r in rows if r["kind"] == "activity" and r.get("status") in ("done", "error")}
    found = set()
    for row in rows:
        key = row["key"]
        if row["kind"] != "activity" or row.get("status") != "started" or key.startswith(REWOUND):
            continue
        if terminal or any(key[:at] in ended for at in range(len(key)) if key[at] == "/"):
            found.add(key)
    return found


def key_steps(key: str) -> list[tuple[str, int]]:
    """``s3/b.x/m/s5`` -> ``[("", 3), ("s3/b.x/m/", 5)]``: every frame a key passes and its step there."""
    found: list[tuple[str, int]] = []
    prefix, rest = "", key
    while True:
        match = _STEP.match(rest)
        if match:
            found.append((prefix, int(match.group(1))))
        elif not rest.startswith(_STEPLESS):
            break
        cut = rest.find("/m/")
        if cut < 0:
            break
        prefix, rest = prefix + rest[:cut + 3], rest[cut + 3:]
    return found


def _head(key: str) -> str:
    """``s3/m/s2:event`` -> ``s3/m/s2`` (suffixes follow the last colon; child labels use dots)."""
    return key.rpartition(":")[0] if ":" in key else key


def _fork_point_of(rows: list[dict[str, Any]], at_step: Optional[int]
                   ) -> tuple[int, list[dict[str, Any]], dict[str, Any]]:
    """Where a fork of the run with these journal rows runs live from, and its root resources' history there:
    ``(at, chain, sources)``.

    ``at``: ``at_step``, but never past the source's journal -- its last top-level step, or the one after it when
    that step has its result (an activity's end, an event, a timer): a fork runs nothing live before its fork point.
    ``sources``: the source's resource values at ``at``; ``chain``: the values before them, as the source's own
    history had them (a chain of forks) -- ``[{values, until}]``, each held for the top-level steps before until.
    """
    own: dict[str, Any] = {}  # the source's root resources as it opened (or forked) them
    forked: Optional[dict[str, Any]] = None  # the source is a fork: where its history begins
    opened_at_start: Optional[dict[str, Any]] = None  # ... a fork of an older engine, its resources forked at start
    last, ended = 0, set()
    for row in rows:
        kind, key, status, data = row["kind"], row["key"], row.get("status"), row.get("data") or {}
        name = key[2:] if key.startswith("r.") else ""
        if kind == "activity" and status == "done" and name and "." not in name and "/" not in name:
            own[name] = data.get("out")
        elif kind == "trace" and status == "fork_resources":
            forked = data
        elif kind == "trace" and status == "resource_sources":
            opened_at_start = data
        anchor = data.get("at", key) if kind == "edit" else key
        steps = [] if anchor.startswith(_STEPLESS) else key_steps(_head(anchor) if kind != "activity" else anchor)
        if steps and (kind != "trace" or status == "step"):
            last = max(last, steps[0][1])
            if (kind == "activity" and key == f"s{steps[0][1]}" and status in ("done", "error")
                    or kind in ("event", "timer") and key in (f"s{steps[0][1]}:event", f"s{steps[0][1]}:timer")):
                ended.add(steps[0][1])
    live_from = last + 1 if last in ended else last
    at = live_from if at_step is None else min(at_step, live_from)
    if forked is not None:
        history = [*(forked.get("chain") or []), {"values": dict(forked.get("sources") or {}), "until": forked["at"]}]
        if own:  # it reached its fork point: its own values from there on
            history.append({"values": {**history[-1]["values"], **own}, "until": None})
        else:  # it never opened its own: the source's held on
            history[-1] = {**history[-1], "until": None}
    elif opened_at_start is not None:
        history = [{"values": dict(opened_at_start), "until": 0}, {"values": {**opened_at_start, **own}, "until": None}]
    else:
        history = [{"values": own, "until": None}]
    chain = [entry for entry in history if entry["until"] is not None and entry["until"] <= at]
    sources = next(entry["values"] for entry in history if entry["until"] is None or entry["until"] > at)
    return at, chain, sources


def _key_hashes(ctx: Any) -> dict[str, str]:
    """Each top-level ctx key's hash (tokenized: a ctx that is a resource value whole has no keys)."""
    return {name: fingerprint(value)[:12] for name, value in ctx.items()} if isinstance(ctx, dict) else {}


#: A changed ctx key's value goes into the step row whole up to this many characters of JSON (DBG-6).
CHANGED_VALUE_CHARS = 2000


def _ctx_changes(before: dict[str, str], after: dict[str, str], ctx: Any) -> dict[str, Any]:
    """A step row's ``changed``: each top-level ctx key whose hash differs from the frame's previous step (the
    first step: from the machine's context), with its new value -- ``{"$size", "$hash"}`` when its JSON is longer
    than CHANGED_VALUE_CHARS, ``{"$gone": true}`` when the step removed it. Edits applied after a step's row
    show in the next one."""
    changed: dict[str, Any] = {}
    for name in sorted(set(before) | set(after)):
        if before.get(name) == after.get(name):
            continue
        if name not in after:
            changed[name] = {"$gone": True}
            continue
        text = json.dumps(ctx[name], ensure_ascii=False, default=str)
        changed[name] = ctx[name] if len(text) <= CHANGED_VALUE_CHARS else {"$size": len(text), "$hash": after[name]}
    return changed


def _step_difference(details: Optional[dict[str, Any]], now: dict[str, Any]) -> str:
    """What differs after a step, from the step row's per-key hashes and states (rows from before 2026-10-15 have
    neither: then only that something does)."""
    if not details:
        return "the context or the active states differ from the recorded run"
    found = []
    then, keys = details.get("keys") or {}, _key_hashes(now["ctx"])
    changed = sorted(name for name in set(then) | set(keys) if then.get(name) != keys.get(name))
    if changed:
        found.append(", ".join(f"ctx.{name}" + (" (new)" if name not in then else " (gone)" if name not in keys
                                                 else "") for name in changed[:8])
                     + (f" and {len(changed) - 8} more" if len(changed) > 8 else ""))
    if details.get("config") is not None and details["config"] != now["config"]:
        found.append(f"the active states (recorded {details['config']}, now {now['config']})")
    return f"{' and '.join(found) or 'the context'} differ from the recorded run"


def _deduplicated(guards: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A transition row's guards as the dispatch evaluates them now. Before 2026-10-15 a choice evaluated the
    guard of the branch it picked twice in a row (both true); no dispatch does that any more -- a held guard is
    followed by its target's, never by itself -- so such a repeat is dropped."""
    kept: list[dict[str, Any]] = []
    for guard in guards:
        if (kept and guard.get("result") is True and kept[-1].get("result") is True
                and (guard.get("at"), guard.get("guard")) == (kept[-1].get("at"), kept[-1].get("guard"))):
            continue
        kept.append(guard)
    return kept


def _utc(seconds_from_now: float = 0.0) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds_from_now)).isoformat(timespec="milliseconds")


def _times_out(mock: Any) -> bool:
    """A wait state's mock that ends its wait as its time up would."""
    return isinstance(mock, dict) and mock.get("$timeout") is True


def row_event_due(row: dict[str, Any]) -> bool:
    """Whether a waiting run's row holds an event in its inbox that a waiting frame takes: sent, not taken yet (the
    stored view of another process's run, or a live run's view)."""
    view = row.get("view") or {}
    return row.get("status") == "waiting" and any(
        event.get("name") in (frame.get("accepts") or []) and event.get("frame") in (None, frame.get("prefix", ""))
        for frame in view.get("frames") or [] for event in view.get("inbox") or [])


@dataclass
class _Pending:
    key: str
    name: str
    data: Any
    frame: Optional[str]          # target frame prefix; None = any frame that accepts it
    explicit: bool = False        # the sender named the frame: dropped when it ends, not handed to another
    arrived: float = field(default_factory=time.monotonic)


class RunContext:
    """What every frame of one run shares."""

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
        self.semaphores: Callable[[], tuple[dict[str, Any], float]] = lambda: ({}, SEMAPHORE_HOLD_SECONDS)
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

    def _load_journal(self) -> None:
        for row in self.store.rows(self.id, kinds=("activity", "event", "edit", "timer", "trace")):
            kind, key, data = row["kind"], row["key"], row.get("data") or {}
            mocked = data.get("path") if kind == "activity" and row["status"] in ("done", "error") and (
                data.get("meta") or {}).get("mocked") else data.get("mock") if kind == "trace" and (
                row["status"] == "wait") else None
            if mocked:  # a $visits count goes on from every visit, also from one a resume set aside (REWOUND) --
                # a mocked activity's retries took one each
                uses = int((data.get("meta") or {}).get("attempts") or 1) if kind == "activity" else 1
                self.mock_uses[mocked] = self.mock_uses.get(mocked, 0) + uses
            if key.startswith(REWOUND):  # nothing else of a set-aside row counts: not even a join's joined row --
                if kind == "activity":  # but what it spent does, against the limits: a rewind does not refill them
                    self.set_aside(data.get("meta"))
                continue
            self.journal_rows += 1
            if kind == "activity":
                if row["status"] in ("done", "error"):
                    self.note_outcome(key, row["status"], data)
                    self._advance(key)
                elif row["status"] == "started":
                    self.started[key] = {"data": data}
            elif kind == "event":
                if key.startswith("pending:"):
                    if row["status"] == "pending":  # not one a frame's end dropped
                        self.inbox.append(_Pending(key, data.get("name"), data.get("data"), data.get("frame"),
                                                   bool(data.get("explicit"))))
                else:
                    self.consumed[key] = data
                    self._advance(_head(key))
            elif kind == "timer":
                self.timers.add(key)
                self._advance(_head(key))
            elif kind == "edit":
                self.edits.setdefault(data.get("at", ""), []).append(data)
                self._edit_seq += 1
                self._advance(_head(data.get("at", "")))
            elif kind == "trace":
                if row["status"] == "step":
                    if "ctx_hash" in data:
                        self.step_hashes[key] = data["ctx_hash"]
                        if "keys" in data:
                            self.step_details[_head(key)] = {"keys": data["keys"], "config": data.get("config")}
                        self._advance(_head(key))
                    if data.get("guards"):  # every dispatch's (and the initial entry's s0) -- comes after its
                        self.step_guards[_head(key)] = data["guards"]  # transition row, and a fork copies it
                elif row["status"] in ("transition", "event_discarded") and data.get("guards"):  # older journals
                    self.step_guards[f"{data.get('frame', '')}s{data.get('step')}"] = _deduplicated(data["guards"])
                elif row["status"] == "vars_from":
                    self.var_snapshots[data.get("agent", "")] = data.get("vars") or {}
                elif row["status"] == "machine_def":
                    self.machine_defs[str(data.get("id", ""))] = data
                elif row["status"] == "wait":  # (a wait that asked its mock counted above)
                    if data.get("deadline") is not None:
                        self.deadlines[key] = float(data["deadline"])
                    if data.get("since") is not None:
                        self.wait_since[key] = float(data["since"])
                elif row["status"] == "cancel":
                    self.cancel_pending = True
                    self.timed_out = bool(data.get("timed_out"))
                    self.cancel_reason = data.get("by")
                elif row["status"] == "end":
                    self.ends[key] = data
                elif row["status"] == "joined":
                    self.joined[str(data.get("child", ""))] = int(row["seq"])
                elif row["status"] == "resource_sources":  # a fork of an older engine: opened at its start
                    self.resource_sources = dict(data)
                elif row["status"] == "fork_resources":
                    self.resource_sources = dict(data.get("sources") or {})
                    self.resource_chain = [{"values": dict(entry.get("values") or {}), "until": int(entry["until"])}
                                           for entry in data.get("chain") or []]
                    self.fork_point = int(data["at"])
                elif row["status"] == "request_seq":
                    self._request_seq = int(data.get("n") or 0)

        # a started row that never runs again: a stop cut it -- its spend counts against the limits all the same
        for key, row in self.started.items():
            if self._cut(key):
                self.set_aside((row.get("data") or {}).get("meta"))

    def _cut(self, key: str) -> bool:
        """Whether the ``started`` activity at ``key`` never runs again: a composite above it has its outcome (a
        fail-fast or join: first sibling, an until -- as ended_without_outcome reads it), or one above it is on a
        later attempt than the one the row ran in (``<composite>/b.x`` ran in attempt 1, ``<composite>/a<n>/b.x`` in
        n): its retry cut it. One in flight at a crash runs again on resume: its outcome takes over what its row
        carried."""
        for at in (i for i, char in enumerate(key) if char == "/"):
            above = key[:at]
            if above in self.recorded:
                return True
            running = self.started.get(above)
            if running is not None:
                attempt = int(((running.get("data") or {}).get("attempt")) or 1)
                ran_in = _ATTEMPT_BELOW.match(key, at + 1)
                if (int(ran_in.group(1)) if ran_in else 1) < attempt:
                    return True
        return False

    def _advance(self, key: str) -> None:
        for prefix, step in key_steps(key):
            if step > self.frontier.get(prefix, -1):
                self.frontier[prefix] = step

    def is_replay_point(self, frame: Frame) -> bool:
        """Whether this frame's current step already happened in the journal (debugger stays silent)."""
        reached = self.frontier.get(frame.prefix)
        if reached is None:
            return False
        if frame.step < reached:
            return True
        return frame.step == reached and (frame.key() in self.recorded or frame.key(":event") in self.consumed
                                          or frame.key(":timer") in self.timers)

    def recorded_guard(self, frame: Frame, index: int) -> Optional[dict[str, Any]]:
        """The ``index``-th guard the journaled dispatch of the frame's current step evaluated -- ``{}`` past the
        ones it evaluated -- or None: the step is not in the journal, or it recorded no guards (a journal from
        before guards were recorded): those are evaluated. Only a journaled step has recorded guards."""
        guards = self.step_guards.get(frame.key())
        if not guards:
            return None
        return guards[index] if index < len(guards) else {}

    def in_journal(self, frame: Frame) -> bool:
        """Whether the frame's journal goes on at its current step: a replay point, an activity that was in
        flight at the crash (a composite's children replay into their ends), an edit made at the step's enter
        hook (the frame paused there), or an end of its own the replay reaches."""
        return (self.is_replay_point(frame) or frame.key() in self.started
                or f"{frame.prefix}s{frame.step}:enter" in self.edits or self.ends_on_its_own(frame))

    def cancel_reached(self, frame: Frame) -> bool:
        """Whether a cancel reached this frame -- a join's before the crash, or one that reached the replay of a
        frame above it -- and it replays into that ending: its finally and close activities run within the bound,
        as they would have in the live run (§3.10)."""
        return any(frame.prefix.startswith(f"{key}/") for key in self.cancelled_below)

    def ends_on_its_own(self, frame: Frame) -> bool:
        """Whether the frame's journaled end is its own -- finished or failed, not ended by a cancel: its replay
        reaches that end, and a terminate that came meanwhile does not stop it on the way (§3.10)."""
        end = self.ends.get(f"{frame.prefix}end")
        return end is not None and end.get("reason") in ("finished", "failed")

    # ------------------------------------------------------------ for frames and activities
    def stop_past_journal(self, frame: Frame) -> None:
        """A frame of an ending run -- or one that only replays into its end -- goes on only as far as its journal
        goes: it replays to the point it stood at when its end came, and ends there (§3.10)."""
        if (frame.ending_only or (self.ending and not frame.finalizer)) and not self.in_journal(frame):
            self.stop_here()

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

    def next_request_id(self) -> str:
        """``<run>_NNN``, unique over the run's whole life: the count is journaled before the id is used, so a
        resume goes on after it -- an agent run in flight at a crash left no outcome that names its id."""
        self._request_seq += 1
        self.write("trace", "request_seq", status="request_seq", data={"n": self._request_seq})
        return f"{self.id}_{self._request_seq:03d}"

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

    def agent_vars(self, agent: str) -> dict[str, Any]:
        """``vars_from``: the agent's configured template vars, snapshotted in the journal for replay."""
        if agent in self.var_snapshots:
            return dict(self.var_snapshots[agent])
        lookup: Optional[Callable[[str], dict[str, Any]]] = getattr(self.backend, "agent_template_vars", None)
        values = jsonable(lookup(agent) if lookup else {})
        self.var_snapshots[agent] = values
        self.write("trace", f"vars_from:{agent}", status="vars_from",
                          data={"agent": agent, "vars": values})
        return dict(values)

    async def chosen_machine(self, machine_id: str, interface: str) -> Machine:
        """The machine ``machine_id`` names, compiled, for an activity that chose it at run time and bound it to the
        interface machine ``interface`` (its id). The first start records its definition in the journal (with
        everything it imports); every later one -- and a resume, a replay, a fork -- compiles that record. Raises
        ``machine_rejected`` naming the id and the reason: no such machine, one this run's runner may not run, one
        with errors, or one that does not implement the interface."""

        def rejected(reason: str) -> ActivityError:
            return ActivityError("machine_rejected", f"machine {machine_id!r} cannot run here: {reason}",
                                 data={"machine": machine_id, "reason": reason})

        def check(machine: Machine) -> Machine:
            if machine.id != interface and machine.interfaces.get(machine.spec.implements or "") != interface:
                declared = f"it implements {machine.spec.implements}" if machine.spec.implements else "it declares none"
                raise rejected(f"it does not implement {interface} ({declared})")
            return machine

        machine = self._chosen.get(machine_id)
        if machine is None:
            recorded = self.machine_defs.get(machine_id)
            if recorded is not None:
                tree = await asyncio.to_thread(load_snapshot, recorded["definition"])
                local = recorded.get("local")
            else:
                if self.find_machine is None:
                    raise rejected("this run finds no machines by id (it was not started through the plugin)")
                found, why = await asyncio.to_thread(self.find_machine, machine_id)
                if found is None:
                    raise rejected(why or "not found")
                tree, local = found, (machine_id.partition(".")[2] or None)
            try:
                machine = compile_tree(tree, f"{tree.root}#{local}" if local else None)
            except Exception as exc:  # a record a later engine cannot load, a tree with errors
                raise rejected(f"it does not compile: {exc}") from exc
            check(machine)  # before it is recorded: a machine that does not fit leaves nothing behind
            if recorded is None:
                self.write("trace", f"machine_def:{machine_id}", status="machine_def",
                           data={"id": machine_id, "local": local, "definition": tree.snapshot()})
                self.machine_defs[machine_id] = {"id": machine_id, "local": local}
            self._chosen[machine_id] = machine
        return check(machine)  # another activity may bind the same machine to another interface

    async def hook(self, point: str, frame: Frame, node: Any, event: Any = None) -> None:
        at = f"{frame.prefix}s{frame.step}:"
        # a set on a stopped run waits at the exit of its in-flight activity (service._frontier): that activity may
        # end with an error instead. A step has one of the two hooks, so no edit applies twice
        edits = [*self.edits.get(f"{at}exit", ()), *self.edits.get(f"{at}error", ())] if point == "error" else \
            self.edits.get(f"{at}{point}", ())
        for edit in edits:
            if edit.get("repair"):  # an operator's repair of the activity's end (debugger.assign)
                if event is not None and event.repairable:
                    event.repair(edit["value"])
            elif edit.get("param"):  # a param set while the run was stopped (LC-R1): from where it was set on --
                # the steps before it read the value they ran with, so their replay holds
                frame.params[str(edit["path"]).removeprefix("params.")] = edit["value"]
            else:
                apply_edit(frame.ctx, edit["path"], edit["value"])
        if self.is_replay_point(frame) or (event is not None and getattr(event, "replayed", False)):
            return
        if self.fork_step is not None and self._top_step(frame) < self.fork_step:
            return  # a fork's prefix: replayed -- a state without do there leaves no row that says so
        if self.ending or frame.ending_only:  # a terminate is under way (no breakpoint holds it, not even one in
            return                             # a finally), or the frame only replays into its end
        await self.debugger.at_hook(self, frame, node, point, event)

    @staticmethod
    def _top_step(frame: Frame) -> int:
        while frame.parent is not None:
            frame = frame.parent
        return frame.step

    def before_step(self, frame: Frame) -> None:
        """Before a frame of an ending run takes a step: only as far as its journal goes (§3.10). Past it -- the
        frame stood at its exit or error hook when the run was terminated -- it ends in the state it stood in,
        before the transition runs its actions and leaves states. A frame whose journaled end is its own
        (finished, failed) replays into it: this step raises that end."""
        if not (frame.ending_only or (self.ending and not frame.finalizer)):
            return
        if f"{frame.prefix}s{frame.step + 1}:step" in self.step_hashes or self.ends_on_its_own(frame):
            return
        self.stop_here()

    async def after_step(self, frame: Frame) -> None:
        key = frame.key(":step")
        config = [node.name for node in frame.config]
        tokened = frame.tokenized({"ctx": frame.ctx, "config": config})
        digest = fingerprint(tokened)
        recorded = self.step_hashes.get(key)
        keys = _key_hashes(tokened["ctx"])
        previous = frame.ctx_keys if frame.ctx_keys is not None else _key_hashes(frame.machine.spec.context)
        frame.ctx_keys = keys
        if recorded is not None and recorded != digest:
            raise self.diverged(f"after {key} {_step_difference(self.step_details.get(frame.key()), tokened)} "
                                f"(hash {digest} != {recorded}): a guard, action or template is not "
                                "deterministic, or the definition changed")
        if recorded is None:
            if frame.ending_only or (self.ending and not frame.finalizer):  # past the journal (before_step let it
                self.stop_here()                                           # through for an end of its own)
            self.step_hashes[key] = digest
            # each ctx key's own hash and the active states: what a divergence of a resume or fork names; the
            # guards the dispatch evaluated -- also one that aborted -- answer a replay of it (_guard)
            changed = _ctx_changes(previous, keys, tokened["ctx"])
            self.write("trace", key, state=frame.leaf.name if frame.leaf else None, status="step",
                              data={"ctx_hash": digest, "frame": frame.prefix, "step": frame.step,
                                    "keys": keys, "config": config,
                                    **({"changed": changed} if changed else {}),
                                    **({"guards": frame.guards} if frame.guards else {})})
            await self.went_live(key)  # a step past the journal (one without an activity or wait goes live here)
        for edit in self.edits.get(f"{frame.prefix}s{frame.step}:watch", ()):
            apply_edit(frame.ctx, edit["path"], edit["value"])
        replaying = self.frontier.get(frame.prefix, -1) >= frame.step
        await self.debugger.after_step(self, frame, silent=replaying or self.ending)
        if self.live:  # a replayed step changes nothing anyone reads: went_live stores the view it arrives at
            self.persist()

    def initial_entered(self, frame: Frame) -> None:
        """The guards the frame's initial entry evaluated (a choice as initial target): kept in a step row of
        step 0 -- no hash, the next step's covers it -- so a replay or a fork's prefix answers them as they were."""
        if frame.guards and frame.key() not in self.step_guards:
            self.step_guards[frame.key()] = list(frame.guards)
            self.write("trace", frame.key(":step"), state=frame.leaf.name if frame.leaf else None, status="step",
                       data={"frame": frame.prefix, "step": frame.step, "guards": frame.guards})

    # ------------------------------------------------------------ events
    def frame_by_prefix(self, prefix: str) -> Optional[Frame]:
        return next((f for f in self.frames if f.prefix == prefix), None)

    def send_event(self, name: str, data: Any = None, frame: Optional[str] = None) -> dict[str, Any]:
        """Route an event (§3.4): to ``frame``, or to the one frame that takes it now (it waits in a state that
        accepts it); else it waits in the run's inbox for the first wait that accepts it (queued)."""
        declared = self._declared_everywhere()
        if name not in declared:
            return {"accepted": False, "reason": f"no machine of this run declares event {name!r} "
                                                 f"(declared: {', '.join(sorted(declared)) or 'none'})"}
        if frame is not None:
            named = self.frame_by_prefix(frame)
            if named is None:
                return {"accepted": False, "reason": f"no active frame {frame!r}"}
            if name not in named.machine.spec.events:  # it could never take it: kept, it would wait for good --
                # the sender's to correct, like a refused payload (422, not "try again later")
                return {"accepted": False, "reason": f"frame {frame!r} runs {named.machine.id}, which does not "
                                                     f"declare event {name!r}", "data_refused": True}
            target = frame
        else:
            accepting = [f.prefix for f in self.frames if name in f.takes_now()]
            if len(accepting) > 1:
                return {"accepted": False, "reason": f"several frames accept {name!r}: {', '.join(accepting)}; "
                                                     "name one with frame"}
            target = accepting[0] if accepting else None
        problem = self._check_payload(name, data, target)
        if problem:
            return {"accepted": False, "reason": problem, "data_refused": True}  # the sender's to correct
        pending = _Pending(f"pending:{uuid.uuid4().hex[:12]}", name, jsonable(data), target, frame is not None)
        if not self.lost and not self.store.record(self.id, "event", pending.key, fence=self.owner, status="pending",
                                                   data=self._pending_data(pending)):
            self.lose()  # the fence refused it: this copy stops, like after any refused write
        if self.lost:
            return {"accepted": False, "reason": "another process owns this run now; send the event there"}
        self.inbox.append(pending)
        self._inbox_changed.set()
        self.persist()  # the view shows the inbox: an event no frame takes yet waits there visibly
        return {"accepted": True, "frame": target, "queued": target is None}

    def _check_payload(self, name: str, data: Any, target: Optional[str]) -> Optional[str]:
        """The event's declared data schema (of the target frame's machine, else of every declaring machine)."""
        from plugins.stategraph.engine.backend import validate_answer

        frame = self.frame_by_prefix(target) if target is not None else None
        machines = [frame.machine] if frame is not None else self.machines()
        schemas = [m.spec.events[name].data for m in machines if name in m.spec.events and m.spec.events[name].data]
        for schema in schemas:
            problem = validate_answer(jsonable(data), schema)
            if problem:
                return f"event {name!r}: data does not match its declared schema: {problem}"
        return None

    def machines(self) -> list[Machine]:
        """The run's machine, every machine it chose at run time, and what they import."""
        found: list[Machine] = []

        def walk(machine: Machine) -> None:
            if any(m is machine for m in found):
                return
            found.append(machine)
            for child in machine.imports.values():
                walk(child)

        # a resume replays a chosen machine that already ended without starting it again: its record says it
        for machine_id, recorded in self.machine_defs.items():
            if machine_id not in self._chosen and "definition" in recorded:
                try:
                    tree = load_snapshot(recorded["definition"])
                    local = recorded.get("local")
                    self._chosen[machine_id] = compile_tree(tree, f"{tree.root}#{local}" if local else None)
                except Exception:  # a record a later engine cannot load: chosen_machine says so when it starts
                    logger.debug("machine_def %s of run %s not compiled", machine_id, self.id, exc_info=True)
        for machine in (self.machine, *self._chosen.values()):
            walk(machine)
        return found

    def _declared_everywhere(self) -> set[str]:
        return {name for machine in self.machines() for name in machine.spec.events}

    async def wait_event(self, frame: Frame, leaf: Any, timeout: Optional[float]) -> tuple[str, Any, bool, bool]:
        """``(name, data, replayed, timed_out)`` for a frame in a wait state."""
        key = frame.key(":event")
        recorded = self.consumed.get(key)
        if recorded is not None:
            return recorded.get("name"), recorded.get("data"), True, False
        if frame.key(":timer") in self.timers:
            return "", None, True, True
        if frame.ending_only or (self.ending and not frame.finalizer):  # its frame ended here before the crash
            self.stop_here()
        await self.went_live(key)
        # one wait per entry: an internal transition restarts neither its deadline nor its "since"
        wait_key = f"{frame.prefix}s{frame.entered_step.get(leaf.name, frame.step)}:wait"
        since = self.wait_since.get(wait_key)
        deadline = self.deadlines.get(wait_key) if timeout is not None else None
        if since is None or (timeout is not None and deadline is None):
            since = since if since is not None else time.time()
            mock: dict[str, Any] = {}
            if timeout is not None and deadline is None:
                # a mock at the state's path, {"$timeout": true}: its time is up at once -- a test drives the timeout
                # path without waiting it out. Asked once per entry and kept as the deadline in the row below, so
                # neither a resume nor an internal transition asks again; "mock" lets a resume count its use.
                path = frame.state_path(leaf)
                timed_out = _times_out(self.mock_for(path))
                mock = {"mock": path} if path in self.mocks else {}
                deadline = since if timed_out else since + timeout
                self.deadlines[wait_key] = deadline
            self.wait_since[wait_key] = since
            self.write("trace", wait_key, state=leaf.name, status="wait",
                       data={"deadline": deadline, "since": since, "frame": frame.prefix, **mock})
        accepts = frame.accepts()
        self.waiting.add(frame.prefix)
        frame.waiting_since, frame.wait_deadline = since, deadline
        self.refresh_status()
        self.persist()  # the stored view shows the wait (the status may have been waiting already)
        try:
            while True:
                self._inbox_changed.clear()  # before looking: an event arriving after the look still wakes us
                pending = next((p for p in self.inbox if p.name in accepts and p.frame in (None, frame.prefix)), None)
                if pending is not None:
                    self.inbox.remove(pending)
                    if not self.store.rekey(self.id, "event", pending.key, key, state=leaf.name, status="consumed",
                                            fence=self.owner):
                        self.lose()
                        raise asyncio.CancelledError()
                    self.consumed[key] = {"name": pending.name, "data": pending.data}
                    self.trace(frame, "event", state=leaf.name, data={"event": pending.name})
                    return pending.name, pending.data, False, False
                remaining = None if deadline is None else deadline - time.time()
                if remaining is not None and remaining <= 0:
                    self.timers.add(frame.key(":timer"))
                    self.write("timer", frame.key(":timer"), state=leaf.name, status="fired",
                                      data={"frame": frame.prefix})
                    return "", None, False, True
                try:
                    await asyncio.wait_for(self._inbox_changed.wait(), remaining)
                except asyncio.TimeoutError:
                    continue
        finally:
            self.waiting.discard(frame.prefix)
            frame.waiting_since = frame.wait_deadline = None
            self.refresh_status()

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
                await asyncio.sleep(SLOT_POLL_SECONDS)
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
                await asyncio.sleep(SLOT_POLL_SECONDS)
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

    def frame_started(self, frame: Frame) -> None:
        self.frames.append(frame)
        if frame.prefix and not self.lost:
            try:  # what the panel lists a submachine's runs by: for display, like the view
                self.store.add_frame(self.id, frame.prefix, frame.machine.id, frame.path)
            except Exception:
                logger.warning("stategraph: could not record frame %s of run %s", frame.prefix, self.id, exc_info=True)
        self.persist()

    def frame_ended(self, frame: Frame) -> None:
        if frame in self.frames and frame is not self.root:
            self.frames.remove(frame)
        if not (self.halted_from_outside() or self.lost):  # a halt ends no frame: the resume goes on in it
            self._release_events(frame)
            try:  # its semaphore slots, and its frames' (FEAT-2): an interrupted run keeps them for the hold period
                self.store.release_slots(self.id, frame.prefix, below=True)
            except Exception:
                logger.warning("stategraph: run %s: the semaphore slots of frame %r not released", self.id,
                               frame.prefix, exc_info=True)
        self._inbox_changed.set()
        self.persist()

    @staticmethod
    def _pending_data(pending: _Pending) -> dict[str, Any]:
        return {"name": pending.name, "data": pending.data, "frame": pending.frame,
                **({"explicit": True} if pending.explicit else {})}

    def _release_events(self, frame: Frame) -> None:
        """The events sent to a frame that ended: one routed there because it took it then goes back to the run
        (the next wait that accepts it takes it); one its sender addressed to that frame is dropped -- traced
        ``event_dropped`` (§3.4). A frame's end does not raise: a refused write only leaves the row as it was."""
        for pending in [p for p in self.inbox if p.frame == frame.prefix]:
            try:
                if pending.explicit:
                    self.inbox.remove(pending)
                    self.store.record(self.id, "event", pending.key, fence=self.owner, status="dropped",
                                      data=self._pending_data(pending))
                    self.store.record(self.id, "trace", f"{frame.prefix}event_dropped:{pending.key}",
                                      fence=self.owner, state=frame.leaf.name if frame.leaf else None,
                                      status="event_dropped",
                                      data={"event": pending.name, "frame": frame.prefix, "machine": frame.machine.id,
                                            "step": frame.step, "reason": "the frame it was sent to ended"})
                else:
                    pending.frame = None
                    self.store.record(self.id, "event", pending.key, fence=self.owner, status="pending",
                                      data=self._pending_data(pending))
            except Exception:
                logger.warning("stategraph: run %s: event %s of ended frame %s not released", self.id,
                               pending.name, frame.prefix, exc_info=True)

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
        delays = [] if self.stopping else list(END_WRITE_DELAYS)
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
                                        lease_until=_utc(LEASE_SECONDS) if not self.finished else _utc(-1),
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
        self.semaphore_hold = SEMAPHORE_HOLD_SECONDS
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
            bind_params(machine.spec.params, params, machine.id, null_is_value=journal_format == 1)
        except ActivityError as exc:
            raise ValueError(exc.message) from exc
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
                              fork_step=fork_step, run_key=run_key, owner=self.owner, lease_until=_utc(LEASE_SECONDS),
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
        machine = await asyncio.to_thread(lambda: compile_tree(load_snapshot(row["definition"])))
        self._refuse_while_stopping()
        if run_id in self.live:
            raise ValueError(f"run {run_id} is active in this process")
        if not self.store.take_lease(run_id, self.owner, _utc(LEASE_SECONDS), now=_utc()):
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
            tree if tree is not None else load_snapshot(row["definition"]), params=row.get("params") or {},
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
        root = Frame(ctx, machine, params)
        ctx.root = root
        ctx.on_lost = self._drop
        # A run started inside a call function (run_to_end, a tool that runs a machine) is no part of that call's
        # LLM spend: its own activities count what they cost (backend.CALL_SPEND).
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
        while not stop.wait(HEARTBEAT_SECONDS):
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
            await asyncio.sleep(CONTROL_POLL_SECONDS)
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
                    kept = self.store.renew(run_id, self.owner, _utc(LEASE_SECONDS), live.ctx.status)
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
            machines = [compile_tree(load_snapshot(row["definition"]))]
        except Exception:  # a definition that no longer loads: its points cannot be checked, only stored
            machines = None
        if machines is not None:
            points, broken = breakpoints, False
            for chosen in self.store.rows(run_id, ["trace"]):  # and the ones it chose at run time
                if chosen.get("status") != "machine_def":
                    continue
                try:
                    local = chosen["data"].get("local")
                    tree = load_snapshot(chosen["data"]["definition"])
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
            if len(self._facts) >= DEFAULTS_KEPT:
                self._facts.pop(next(iter(self._facts)), None)
            self._facts[run_id] = facts
        return facts

    @staticmethod
    def _root_spec(run_id: str, definition: Any) -> Any:
        """The root machine's spec of a definition, no companion module run; None when it does not load."""
        try:
            tree = load_snapshot(definition, execute_python=False)
            return tree.files[tree.root].spec if tree.root in tree.files else None
        except Exception:  # a definition from before snapshots, or one that does not load: nothing to tell
            logger.debug("run %s: its definition does not load", run_id, exc_info=True)
            return None


__all__ = ["ACTIVE_STATUSES", "JOURNAL_FORMAT", "TRANSIENT_ERRORS", "LiveRun", "RunContext", "RunManager",
           "failed_transiently", "key_steps"]
