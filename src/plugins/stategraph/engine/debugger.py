"""Breakpoints, watchpoints and cooperative pausing (docs/stategraph_design.md §5).

Hooks sit at step boundaries only -- ``enter`` (a state is entered, its
activity not started), ``exit`` (the activity finished, ``out`` is known, no
transition chosen yet) and ``error``. A running agent call is never frozen:
``pause`` takes effect at the next hook. Command names follow the Debug
Adapter Protocol so a VS Code adapter can be added later.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Optional

from agent_system.utils.text import shorten
from plugins.stategraph.model.code import CodeError, jsonable, plain

if TYPE_CHECKING:
    from .interpreter import Event, Frame
    from .machine import Machine, Node
    from .run_state import RunState  # what the debugger touches of a run: its state, status and trace

logger = logging.getLogger(__name__)

HOOKS = ("enter", "exit", "error")
MODES = ("run", "pause", "step")
_MISSING = object()


def _fields(raw: dict[str, Any], names: tuple[str, ...], what: str) -> dict[str, Any]:
    """The known fields of a point, each of its type -- a wrong one fails here, not later in the live run."""
    known = {}
    for name in names:
        value = raw.get(name)
        if value is None:  # absent or null: the default
            continue
        kind = bool if name == "enabled" else str
        if not isinstance(value, kind):
            raise ValueError(f"{what} {name} must be {'true or false' if kind is bool else 'a string'}, "
                             f"not {value!r}")
        known[name] = value
    return known


@dataclass
class Breakpoint:
    state: str
    at: str = "enter"
    machine: Optional[str] = None
    condition: Optional[str] = None
    enabled: bool = True
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    @classmethod
    def parse(cls, raw: Any) -> "Breakpoint":
        if isinstance(raw, str):  # "state" or "state@exit"
            state, _, at = raw.partition("@")
            raw = {"state": state, "at": at or "enter"}
        if not isinstance(raw, dict) or not raw.get("state"):
            raise ValueError(f"a breakpoint names a state: {raw!r}")
        point = cls(**_fields(raw, ("state", "at", "machine", "condition", "enabled", "id"), "breakpoint"))
        if point.at not in HOOKS:
            raise ValueError(f"breakpoint at must be one of {', '.join(HOOKS)}, not {point.at!r}")
        return point


@dataclass
class Watchpoint:
    expr: str
    machine: Optional[str] = None
    condition: Optional[str] = None
    enabled: bool = True
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    @classmethod
    def parse(cls, raw: Any) -> "Watchpoint":
        if isinstance(raw, str):
            raw = {"expr": raw}
        if not isinstance(raw, dict) or not raw.get("expr"):
            raise ValueError(f"a watchpoint has an expression: {raw!r}")
        return cls(**_fields(raw, ("expr", "machine", "condition", "enabled", "id"), "watchpoint"))


def parse_points(raw: Any, kind: type[Breakpoint] | type[Watchpoint]) -> list[Any]:
    """Breakpoints or watchpoints from a list of their forms; anything else is a ValueError (a string is not
    taken apart into one point per character)."""
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{kind.__name__.lower()}s must be a list, not {type(raw).__name__}")
    return [kind.parse(item) for item in raw]


class UnknownState(ValueError):
    """A breakpoint or run_to names no state of the run's machines."""


def known_states(*machines: "Machine") -> dict[str, dict[str, "Node"]]:
    """The states of machines and of every submachine they import, by machine id and name."""
    states: dict[str, dict[str, "Node"]] = {}
    pending = list(machines)
    while pending:
        current = pending.pop()
        if current.id not in states:
            states[current.id] = dict(current.nodes)
            pending.extend(current.imports.values())
    return states


def hooks_of(node: "Node") -> tuple[str, ...]:
    """The hooks that can stop in a state (§6; the panel's hooksOf says the same): a pseudostate is decided within
    a transition, a top-level final ends the run as it is entered, a nested final completes its composite (exit
    only), a composite stops in the states inside it (error, when its max_visits is exceeded)."""
    if node.type in ("choice", "junction"):
        return ()
    if node.type == "final":
        return ("exit",) if node.parent is not None else ()
    if node.composite:
        return ("error",) if node.spec.max_visits else ()
    return HOOKS


def check_points(machines: "Machine | list[Machine]", breakpoints: Any = None, run_to: Optional[str] = None,
                 run_to_machine: Optional[str] = None) -> None:
    """Refuse (UnknownState) breakpoints or a run_to that name no state of ``machines`` or their submachines."""
    states = known_states(*(machines if isinstance(machines, list) else [machines]))
    wanted = [(p.state, p.machine, p.at, f"breakpoint {p.state}@{p.at}")
              for p in parse_points(breakpoints, Breakpoint)]
    if run_to:
        wanted.append((run_to, run_to_machine, "enter", f"run_to {run_to}"))
    for state, machine_id, at, what in wanted:
        problem = unknown_state(states, state, machine_id, at, what)
        if problem:
            raise UnknownState(problem)


def unknown_state(states: dict[str, dict[str, "Node"]], state: str, machine: Optional[str], at: str,
                  what: str) -> Optional[str]:
    """Why a breakpoint or run_to at hook ``at`` of ``state`` (of ``machine``) would never stop the run; None when
    it can. A typo there looks like a condition that did not hold."""
    if machine is not None and machine not in states:
        return f"{what}: no machine {machine!r} in this run (machines: {', '.join(sorted(states))})"
    nodes = [found[state] for machine_id, found in states.items() if machine in (None, machine_id) and state in found]
    if not nodes:
        return f"{what}: no state {state!r} in " + (f"machine {machine}" if machine else "the machine or its submachines")
    if not any(at in hooks_of(node) for node in nodes):
        offered = sorted({hook for node in nodes for hook in hooks_of(node)})
        return (f"{what}: {state!r} never stops at {at} -- its hooks: {', '.join(offered) or 'none'} (a pseudostate, a "
                "top-level final and a composite stop nowhere; set it on a state inside the composite)")
    return None


def stored_points(raw: Any, kind: type[Breakpoint] | type[Watchpoint], run: str = "") -> list[Any]:
    """The points a run's row holds. One that no longer parses -- stored before points were checked -- is dropped
    with a warning: else neither a resume nor a terminate (which resumes) of its run would get past it."""
    if raw is not None and not isinstance(raw, (list, tuple)):  # a string would be one point per character
        logger.warning("stategraph: run %s: dropped stored %ss that are no list: %r", run or "?",
                       kind.__name__.lower(), raw)
        return []
    points = []
    for item in raw or ():
        try:
            points.append(kind.parse(item))
        except ValueError as exc:
            logger.warning("stategraph: run %s: dropped a stored %s that is no longer valid: %s", run or "?",
                           kind.__name__.lower(), exc)
    return points


def _related(prefix: str, other: str) -> bool:
    """One frame runs inside the other (frame prefixes nest: a child's starts with its parent's)."""
    return prefix.startswith(other) or other.startswith(prefix)


class Debugger:
    def __init__(self, *, breakpoints: Any = (), watchpoints: Any = (), pause_at_start: bool = False):
        self.breakpoints: list[Breakpoint] = parse_points(breakpoints, Breakpoint)
        self.watchpoints: list[Watchpoint] = parse_points(watchpoints, Watchpoint)
        self.mode = "pause" if pause_at_start else "run"   # run | pause | step (a step is pending: steps)
        self.steps: set[str] = set()  # prefixes of the frames a pending step belongs to; "" (the top): any frame
        self.run_to: Optional[str] = None
        self.run_to_machine: Optional[str] = None
        self.paused: Optional[dict[str, Any]] = None
        self.paused_frame: Optional["Frame"] = None
        self.paused_event: Optional["Event"] = None
        self._resume = asyncio.Event()
        self._pausing = asyncio.Lock()   # one visible pause at a time; a second frame waits its turn
        self._values: dict[tuple[str, str], Any] = {}
        self.watch: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------ state
    def state(self) -> dict[str, Any]:
        return {"breakpoints": [asdict(b) for b in self.breakpoints],
                "watchpoints": [asdict(w) for w in self.watchpoints],
                "watch": self.watch, "paused": self.paused, "mode": self.mode, "steps": sorted(self.steps),
                "run_to": self.run_to,
                "run_to_machine": self.run_to_machine}

    @classmethod
    def from_state(cls, debug: Optional[dict[str, Any]], run: str = "") -> "Debugger":
        """The debugger a run's row stored: its points (``stored_points``), and what held the run -- a run that
        stopped while paused pauses again at its first live hook; a pending pause, step or run_to still applies (§6).
        """
        debug = debug or {}
        debugger = cls()
        debugger.breakpoints = stored_points(debug.get("breakpoints"), Breakpoint, run)
        debugger.watchpoints = stored_points(debug.get("watchpoints"), Watchpoint, run)
        mode = debug.get("mode")
        debugger.mode = "pause" if debug.get("paused") else (mode if mode in MODES else "run")
        if debugger.mode == "step":  # a row without its frames (written before steps were per frame): any frame
            stored = debug.get("steps")
            debugger.steps = {s for s in stored if isinstance(s, str)} if isinstance(stored, list) else set()
            debugger.steps = debugger.steps or {""}
        debugger.run_to = debug.get("run_to") if isinstance(debug.get("run_to"), str) else None
        debugger.run_to_machine = (debug.get("run_to_machine") if isinstance(debug.get("run_to_machine"), str)
                                   else None)
        return debugger

    def set_points(self, *, breakpoints: Any = None, watchpoints: Any = None) -> None:
        if breakpoints is not None:
            self.breakpoints = parse_points(breakpoints, Breakpoint)
        if watchpoints is not None:
            self.watchpoints = parse_points(watchpoints, Watchpoint)
            live = {w.id for w in self.watchpoints}
            self._values = {k: v for k, v in self._values.items() if k[0] in live}
            self.watch = {k: v for k, v in self.watch.items() if k in live}

    # ------------------------------------------------------------ hooks
    async def at_hook(self, run: "RunState", frame: "Frame", node: Optional["Node"], point: str,
                      event: Optional["Event"]) -> None:
        reason = None
        if self.mode == "pause" or any(_related(frame.prefix, mine) for mine in self.steps):
            reason = "paused" if self.mode == "pause" else "step"
            self._take(frame)  # taken by this hook at once: no other frame's hook takes it meanwhile
        elif (self.run_to and node is not None and node.name == self.run_to and point == "enter"
              and self.run_to_machine in (None, frame.machine.id)):
            reason = f"reached {self.run_to}"
            self.run_to = None
            self.run_to_machine = None
        else:
            for point_ in self.breakpoints:
                if not point_.enabled or point_.at != point or node is None or point_.state != node.name:
                    continue
                if point_.machine not in (None, frame.machine.id):
                    continue
                if point_.condition:
                    try:
                        hit = frame.machine.namespace.guard(point_.condition, frame.scope(event=event),
                                                            f"breakpoint {point_.id}")
                    except CodeError as exc:  # a broken condition stops rather than being ignored
                        reason = f"breakpoint {point_.id}: condition failed ({exc.message})"
                        break
                    if not hit:
                        continue
                reason = f"breakpoint {point_.id} at {point} of {node.name}"
                break
        if reason:
            await self.pause(run, frame, node, point, reason, event)

    async def after_step(self, run: "RunState", frame: "Frame", *, silent: bool) -> None:
        """Update the watchpoints' values; pause on a change unless ``silent`` (replay, or the run is ending)."""
        for point in self.watchpoints:
            if not point.enabled or point.machine not in (None, frame.machine.id):
                continue
            scope = frame.scope()
            try:
                value = _data(frame.machine.namespace.evaluate(point.expr, scope, f"watchpoint {point.id}"))
                shown: dict[str, Any] = {"value": value}
            except CodeError as exc:
                value, shown = {"$error": exc.message}, {"error": exc.message}
            key = (point.id, frame.prefix)
            old = self._values.get(key, _MISSING)
            self._values[key] = value
            self.watch[point.id] = {**shown, "frame": frame.prefix or "top", "step": frame.step}
            if old is _MISSING or old == value or silent:
                continue
            if point.condition:
                check = dict(scope, old=old, new=value)
                try:
                    if not frame.machine.namespace.guard(point.condition, check, f"watchpoint {point.id}"):
                        continue
                except CodeError:
                    pass
            await self.pause(run, frame, frame.leaf, "watch",
                             f"watchpoint {point.id}: {point.expr} changed {_short(old)} -> {_short(value)}", None)

    async def pause(self, run: "RunState", frame: "Frame", node: Optional["Node"], point: str, reason: str,
                    event: Optional["Event"]) -> None:
        self._take(frame)  # a watchpoint's halt too: a pending pause is answered, not held again elsewhere
        async with self._pausing:
            if run.ending:  # the run began to end while this pause waited its turn: nothing holds it (§3.10)
                return
            record = {"frame": frame.prefix or "", "machine": frame.machine.id,
                      "state": node.name if node else None, "hook": point, "step": frame.step, "reason": reason,
                      "out": plain(event.out) if event is not None else None,
                      "error": event.error if event is not None else None}
            self.paused = record
            self.paused_frame = frame
            self.paused_event = event
            self._resume.clear()
            run.refresh_status()
            run.trace(frame, "paused", state=node.name if node else None, data={"reason": reason, "hook": point},
                      tag=point)  # an enter and an exit pause of one step keep a row each
            try:
                await self._resume.wait()
            finally:
                # never wipe another frame's pause -- nor one the process stops in: the row keeps it, and the
                # resume pauses there again (from_state) instead of running on
                if self.paused is record and not run.stopping:
                    self.paused = None
                    self.paused_frame = None
                    self.paused_event = None
                run.refresh_status()

    # ------------------------------------------------------------ commands
    def command(self, action: str, *, state: Optional[str] = None, machine: Optional[str] = None) -> None:
        if action == "continue":
            # the paused frame's own step goes; a step another frame is still on its way to (a parallel branch) stays
            here = self.paused_frame.prefix if self.paused_frame is not None else None
            self.steps = set() if here is None else {mine for mine in self.steps if not _related(here, mine)}
            self.mode = "step" if self.steps else "run"
            self._resume.set()
        elif action == "step":
            # the paused frame's next hook -- or one of a frame it runs, or of one it returns to; not a parallel
            # branch's: that one's own breakpoint must not take the step away from it, nor its step this one's
            self.steps.add(self.paused_frame.prefix if self.paused_frame is not None else "")
            self.mode = "step"
            self._resume.set()
        elif action == "pause":
            self.mode = "pause"
        elif action == "run_to":
            if not state:
                raise ValueError("run_to needs a state")
            self.run_to = state
            self.run_to_machine = machine  # a state of that machine only, not a same-named state of a submachine
            self.mode, self.steps = "run", set()
            self._resume.set()
        else:
            raise ValueError(f"unknown debugger action {action!r}")

    def _take(self, frame: "Frame") -> None:
        """``frame`` halts: that answers a pending pause, and the steps of this frame, of a frame inside it or of
        one it runs in -- not a parallel branch's."""
        self.steps = {mine for mine in self.steps if not _related(frame.prefix, mine)}
        self.mode = "step" if self.steps else "run"

    def release(self) -> None:
        """The run is ending: a pause lets go, and no step or run_to holds it again."""
        self.mode, self.steps = "run", set()
        self.run_to = None
        self.run_to_machine = None
        self._resume.set()

    def evaluate(self, expr: str) -> Any:
        frame = self._paused()
        return _data(frame.machine.namespace.evaluate(expr, frame.scope(event=self.paused_event), "evaluate"))

    def assign(self, run: "RunState", path: str, expr: str) -> Any:
        """``ctx.<path> = <expr>`` in the paused frame -- or ``out = <expr>`` at an activity's exit or error hook:
        the activity then completes with that out (a failure too); journaled so replay applies it again."""
        frame = self._paused()
        if self.paused and self.paused.get("hook") == "wait":  # mid-activity: no hook a replay could apply it at
            raise ValueError("the run is paused while it waits for a semaphore slot: set takes effect at a hook -- "
                             "step to the state's exit, or pause at a breakpoint")
        value = jsonable(frame.machine.namespace.evaluate(expr, frame.scope(event=self.paused_event), "set"))
        if path.strip() == "out":
            hook = self.paused["hook"] if self.paused else None
            event = self.paused_event
            if hook not in ("exit", "error") or event is None or not event.repairable:
                raise ValueError("out is an activity's result: set it at the exit or error breakpoint of a state with "
                                 "do (ctx.out is the context's)")
            run.record_edit(frame, hook, "out", value, repair=True)  # fenced
            event.repair(value)
            return value
        check_edit(frame.ctx, path)  # a bad path fails before anything is journaled
        run.record_edit(frame, self.paused["hook"] if self.paused else "enter", path, value)  # fenced
        apply_edit(frame.ctx, path, value)  # only once the journal took it: a lost run keeps its ctx
        return value

    def _paused(self) -> "Frame":
        if self.paused_frame is None:
            raise ValueError("the run is not paused")
        return self.paused_frame


def check_edit(ctx: dict[str, Any], path: str) -> list[str]:
    """The parts of a dotted path inside a context dict (``a.b.0.c``) once every hop is valid; else ValueError."""
    parts = [p for p in path.removeprefix("ctx.").split(".") if p]
    if not parts:
        raise ValueError("set needs a path below ctx, e.g. ctx.draft")
    target: Any = ctx
    walked = "ctx"
    for part in parts[:-1]:
        target = _step(target, part, walked, create=False)
        walked += f".{part}"
    _step(target, parts[-1], walked, create=True)  # validates the last hop
    return parts


def apply_edit(ctx: dict[str, Any], path: str, value: Any) -> None:
    """Assign ``value`` at a dotted path inside a context dict; a bad path is a ValueError.

    The whole path is checked before anything is written, so a refused edit leaves ctx untouched.
    """
    parts = check_edit(ctx, path)
    target: Any = ctx
    for part in parts[:-1]:
        if isinstance(target, dict) and part not in target:
            target[part] = {}
        target = target[int(part)] if isinstance(target, list) else target[part]
    last = parts[-1]
    if isinstance(target, list):
        target[int(last)] = value
    else:
        target[last] = value


def _step(target: Any, part: str, walked: str, *, create: bool) -> Any:
    if isinstance(target, list):
        if not part.isdigit() or int(part) >= len(target):
            raise ValueError(f"{walked} is a list of {len(target)}; {part!r} is not an index in it")
        return target[int(part)]
    if isinstance(target, dict):
        return target.get(part, {}) if not create else None
    raise ValueError(f"{walked} is a {type(target).__name__}; set cannot assign below it")


def _data(value: Any) -> Any:
    """What an expression of the operator's gave, as JSON data: a function, a module or any other object becomes
    its text -- an answer and a watch value are shown and stored, and must never fail the call or the run."""
    try:
        return jsonable(value)
    except Exception:  # not even deep-copyable (a module, a lock)
        return repr(value)


def _short(value: Any) -> str:
    return shorten(repr(value), 60, ellipsis="...")
