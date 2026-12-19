"""What every part of a frame stands on: its machine, params, context and resources, its
scope and view, the error it raises, its vars."""

from __future__ import annotations

import copy
import datetime
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from plugins.stategraph.kinds import ActivityError
from plugins.stategraph.kinds.base import vars_object
from plugins.stategraph.model.code import (
    NAMESPACE_FIELDS,
    CodeError,
    Scope,
    jsonable,
    namespace_of,
    plain,
)
from plugins.stategraph.model.spec import (
    TRIGGER_DONE,
    TRIGGER_ERROR,
    ParamSpec,
    is_expression,
    parse_duration,
)

from .machine import Machine, Node

if TYPE_CHECKING:
    from .interpreter import Frame
    from .run_context import RunContext



ACTIVITY_DEFAULTS = {**{name: None for name in NAMESPACE_FIELDS["activity"]}, "mocked": False}


#: Meta the journal keeps but code must not see: it differs between a live run and its replay.
_HIDDEN_META = ("replayed",)


ERROR_DEFAULTS = {name: None for name in NAMESPACE_FIELDS["error"]}


#: Error types that end the run instead of being dispatched (§3.5).
UNCATCHABLE = frozenset({"step_limit", "timed_out", "cancelled", "diverged"})


@dataclass
class Event:
    name: str
    out: Any = None
    error: Optional[dict[str, Any]] = None
    data: Any = None
    activity: Optional[dict[str, Any]] = None
    source: Optional[Node] = None      # composite completion: the composite whose final was entered
    replayed: bool = False
    exception: Optional[BaseException] = None  # what a call's own code raised (ActivityError.original)

    @property
    def repairable(self) -> bool:
        """The end of an activity: an operator may give it another out (§6)."""
        return self.activity is not None and self.name in (TRIGGER_DONE, TRIGGER_ERROR)

    def repair(self, out: Any) -> None:
        """An operator's out for this activity's end, set at its exit or error breakpoint: it completes with it --
        a failure too -- and its completion transitions go on (§6)."""
        self.name, self.out, self.error, self.exception = TRIGGER_DONE, out, None, None


class MachineFailed(Exception):
    """An error no transition handled, an error while handling an error, or a hard limit."""

    def __init__(self, error: dict[str, Any], exception: Optional[BaseException] = None):
        super().__init__(error.get("message", ""))
        self.error = error
        self.exception = exception


class _TransitionFailed(Exception):
    def __init__(self, type_: str, message: str, state: Optional[str], *,
                 location: Optional[dict[str, Any]] = None):
        super().__init__(message)
        self.type = type_
        self.message = message
        self.state = state
        self.location = location or {}  # CodeError.location: where (entry, exit, which effect), file, line, code


def _activity_view(meta: Optional[dict[str, Any]]) -> dict[str, Any]:
    return {**ACTIVITY_DEFAULTS, **{k: v for k, v in (meta or {}).items() if k not in _HIDDEN_META}}


def bind_params(declared: dict[str, ParamSpec], given: Optional[dict[str, Any]], machine_id: str, *,
                null_is_value: bool = False) -> dict[str, Any]:
    """Parameters with defaults applied and types checked; values are deep copies (§3.6).
    ``null_is_value``: an explicit null stays the value, unchecked -- how a run of journal format 1 was bound, so its
    replay renders what it recorded (run_constants.JOURNAL_FORMAT)."""
    given = jsonable(given or {})
    unknown = sorted(set(given) - set(declared))
    if unknown:
        raise ActivityError("params_invalid", f"{machine_id} has no parameter(s) {', '.join(unknown)}")
    bound: dict[str, Any] = {}
    for name, param in declared.items():
        if null_is_value and name in given and given[name] is None:
            bound[name] = None
            continue
        value = given.get(name)  # an explicit null is no value: the default applies, a required param is missing
        if value is None and param.default is not None:
            value = copy.deepcopy(param.default)
        if value is None:
            if param.required:
                raise ActivityError("params_invalid", f"{machine_id} requires parameter {name!r}")
            if name in given and param.enum is not None and None not in param.enum:
                raise ActivityError("params_invalid", f"{machine_id}.{name}: null is not one of {param.enum}")
        else:
            problem = param.misfit(value)
            if problem:
                raise ActivityError("params_invalid", f"{machine_id}.{name}: {problem}")
        bound[name] = value
    return bound


def _stamp(seconds: Optional[float]) -> Optional[str]:
    """A time.time() value as the UTC time the journal writes."""
    if seconds is None:
        return None
    return datetime.datetime.fromtimestamp(seconds, datetime.timezone.utc).isoformat(timespec="milliseconds")


def _token_pairs(real: Any, name: str) -> list[tuple[Any, str]]:
    """(value, token) pairs of one resource value: the whole value, and for an object or a list also each
    distinctive string inside it (6+ characters: a short one would also replace unrelated text)."""
    pairs: list[tuple[Any, str]] = []
    if isinstance(real, str):
        if len(real) >= 6:
            pairs.append((real, f"\u27e8{name}\u27e9"))
    elif isinstance(real, (dict, list)) and real:
        pairs.append((real, f"\u27e8{name}\u27e9"))
        items = real.items() if isinstance(real, dict) else enumerate(real)
        for key, item in items:
            pairs.extend(_token_pairs(item, f"{name}.{key}"))
    return pairs


def _substitute(value: Any, pairs: list[tuple[Any, Any]]) -> Any:
    for real, token in pairs:
        if not isinstance(real, str) and value == real:
            return token
    if isinstance(value, str):
        for real, token in pairs:
            if isinstance(real, str) and real in value:
                value = value.replace(real, token)
        return value
    if isinstance(value, dict):
        return {key: _substitute(item, pairs) for key, item in value.items()}
    if isinstance(value, list):
        return [_substitute(item, pairs) for item in value]
    return value


def jsonable_strict(value: Any) -> Any:
    """ctx after an action: must already be JSON data (no default=str rescue); returns a normalised copy."""
    import json

    return json.loads(json.dumps(plain(value), ensure_ascii=False, allow_nan=False))


class FrameBase:
    """What every part of a frame stands on: its machine, params, context and resources, its
    scope and view, the error it raises, its vars."""

    def __init__(self, run: "RunContext", machine: Machine, params: Optional[dict[str, Any]], *,
                 prefix: str = "", path: str = "", parent: Optional["Frame"] = None, finalizer: bool = False,
                 ending_only: bool = False):
        self.run = run
        self.machine = machine
        self.prefix = prefix
        self.path = path                  # state path of the activity that started this frame ("" = root)
        self.parent = parent
        self.params = bind_params(machine.spec.params, params, machine.id, null_is_value=run.null_params_kept)
        self.ctx: dict[str, Any] = copy.deepcopy(machine.spec.context)
        self.vars: dict[str, Any] = {}
        self.config: list[Node] = []
        self.visits: dict[str, int] = {}
        self.entered_step: dict[str, int] = {}   # state -> the step it was (last) entered at
        self.step = 0
        self.pending_error: Optional[dict[str, Any]] = None
        self.last_event: Optional[Event] = None
        self._enter_hooked = False
        self.finalizer = finalizer        # the frame of a finally activity: runs on while the run is cancelled
        self.ending_only = ending_only    # replays into its end, never runs live (a branch a join had cancelled,
                                          # a frame a cancel reached while it replayed, §3.10)
        self.resources: dict[str, Any] = {}
        self._chain_passed = 0  # a fork's root: the points of its resource chain it has passed
        self._fork_opening = False  # ... and whether it began to open its own at its fork point
        # the finally activities of the states the last transition left: (state, error, journal key)
        self._pending_finally: list[tuple[Node, Optional[dict[str, Any]], str]] = []
        self._left: dict[str, int] = {}   # state -> times left within step ``_left_step`` (keys stay unique)
        self._left_step = -1
        self._finalized = False
        self._terminating = False       # a terminate reached this frame: finally activities run within the bound
        self.guards: list[dict[str, Any]] = []  # the guards the last dispatch evaluated, with their results (§6)
        self.waiting_since: Optional[float] = None  # a wait state's wait: since when, and until when (timeout)
        self.wait_deadline: Optional[float] = None
        self.ctx_keys: Optional[dict[str, str]] = None  # each ctx key's hash after the last step (RunContext.after_step)

    # ------------------------------------------------------------ helpers
    @property
    def leaf(self) -> Optional[Node]:
        return self.config[-1] if self.config else None

    def key(self, suffix: str = "") -> str:
        return f"{self.prefix}s{self.step}{suffix}"

    def state_path(self, node: Node) -> str:
        return f"{self.path}/{node.name}" if self.path else node.name

    def scope(self, *, event: Optional[Event] = None, writable: bool = False) -> dict[str, Any]:
        """Names for code (§2.6). ``event`` binds out/activity, error or event depending on its trigger."""
        leaf = self.leaf
        scope: dict[str, Any] = {
            "ctx": Scope(self.ctx, frozen=not writable, label="ctx"),
            "params": Scope(self.params, frozen=True, label="params"),
            "run": namespace_of({"id": self.run.id, "origin": self.run.origin, "step": self.step,
                                 "machine": self.machine.id,
                                 "state": leaf.name if leaf else None, "visits": dict(self.visits),
                                 "entered": dict(self.entered_step),
                                 "frame": self.prefix, "cost": round(self.run.cost, 6),
                                 "output_tokens": self.run.output_tokens}, "run"),
            # a resource not opened (its open failed, or has not run yet) reads as None: a finally can check it
            "resources": namespace_of({**dict.fromkeys(self.machine.spec.resources), **self.resources}, "resources"),
            "out": None, "error": None, "event": None, "activity": None,
        }
        if event is not None:
            if event.name == TRIGGER_DONE:
                scope["out"] = event.out
                scope["activity"] = namespace_of(_activity_view(event.activity), "activity")
            elif event.name == TRIGGER_ERROR:
                scope["error"] = namespace_of({**ERROR_DEFAULTS, **(event.error or {})}, "error")
                scope["activity"] = namespace_of(_activity_view(event.activity), "activity")
            else:
                scope["event"] = namespace_of({"name": event.name, "data": event.data}, "event")
        return scope

    def accepts(self) -> set[str]:
        """Named events some active state of this frame has a transition for."""
        names: set[str] = set()
        for node in self.config:
            names.update(t.trigger for t in node.transitions if t.trigger not in (TRIGGER_DONE, TRIGGER_ERROR))
        return names

    def takes_now(self) -> set[str]:
        """The events this frame takes now: only a wait or timer state takes events -- its own and its composite
        ancestors' (§3.4); a state running an activity takes none until it waits."""
        return self.accepts() if self._waiting() else set()

    def view(self) -> dict[str, Any]:
        return {"machine": self.machine.id, "prefix": self.prefix, "path": self.path, "step": self.step,
                "state": self.leaf.name if self.leaf else None, "config": [n.name for n in self.config],
                "visits": dict(self.visits), "ctx": self.ctx, "params": self.params,
                "accepts": sorted(self.takes_now()),
                "waiting_since": _stamp(self.waiting_since), "deadline": _stamp(self.wait_deadline)}

    def bound(self, value: Any, where: str) -> Any:
        """max_visits, a wait's timeout, after, an activity's timeout: the literal, or its ``{{ }}`` expression over
        params evaluated now -- params are fixed per frame, so a replay gets the same value. Raises CodeError."""
        if not is_expression(value):
            return value
        return self.machine.namespace.render(value, {"params": Scope(self.params, frozen=True, label="params")}, where)

    def duration(self, value: Any, where: str) -> Optional[float]:
        """``bound`` for a duration: seconds, or None for none. Raises CodeError."""
        rendered = self.bound(value, where)
        try:
            return parse_duration(rendered)
        except ValueError as exc:
            raise CodeError(where, str(exc)) from None

    def _waiting(self) -> bool:
        leaf = self.leaf
        return leaf is not None and (self.is_wait_state(leaf) or self.is_timer(leaf))

    @staticmethod
    def is_timer(node: Node) -> bool:
        """A timer state (``after``): it waits for its time -- or an event it takes -- then completes."""
        return node.type == "state" and not node.composite and node.kind is None and node.spec.after is not None

    @staticmethod
    def is_wait_state(node: Node) -> bool:
        return (node.type == "state" and not node.composite and node.kind is None
                and not any(t.trigger == TRIGGER_DONE for t in node.transitions))

    def _error(self, type_: str, message: str, state: Optional[str], *,
               location: Optional[dict[str, Any]] = None, **extra: Any) -> dict[str, Any]:
        """``location`` (CodeError.location): ``where`` -- the code field that failed (``one.exit``,
        ``one.transitions[1].effect``, ``m.vars``) -- and ``file``, ``line``, ``code`` where known; only when code
        failed: the error of an older journal stays as it was."""
        return {"type": type_, "message": message, "state": state, "data": None, "cause": None, **(location or {}),
                **extra}

    # ------------------------------------------------------------ resource tokens (§2.8, §5.4)
    def tokenized(self: "Frame", value: Any) -> Any:
        """``value`` with every resource value of this frame and its parents replaced by its token.

        Hashes are taken over this form (§5.4): a fork's resources differ from its source's on purpose, and
        the replayed prefix -- rendered with the source's values -- must still match. Only distinctive values
        count (strings of 6+ characters, objects, lists); a short one would also replace unrelated text.
        """
        pairs: list[tuple[Any, str]] = []
        frame: Optional[Frame] = self
        while frame is not None:
            values = [dict(frame.resources)]
            if frame.parent is None:  # a fork's replayed outputs hold the source's -- and its chain's -- values
                values += [self.run.resource_sources, *(entry["values"] for entry in self.run.resource_chain)]
            for name, real in (item for each in values for item in each.items()):
                pairs.extend(_token_pairs(real, f"resources.{name}"))
            frame = frame.parent
        pairs.sort(key=lambda pair: -len(json.dumps(pair[0], sort_keys=True, default=str)))  # longest first
        return _substitute(value, pairs) if pairs else value

    # ------------------------------------------------------------ paths, ctx, vars and keys
    def _own_path(self, suffix: str) -> str:
        return f"{self.path}/{suffix}" if self.path else suffix

    def _check_context(self, node: Node) -> None:
        try:
            self.ctx = jsonable_strict(self.ctx)
        except (TypeError, ValueError) as exc:
            raise _TransitionFailed("not_serialisable", f"ctx must stay JSON data: {exc}", node.name) from exc

    def _init_vars(self) -> None:
        spec = self.machine.spec
        merged = dict(self.parent.vars) if self.parent else {}
        if spec.vars_from:
            try:
                merged.update(self.run.agent_vars(spec.vars_from))
            except ActivityError as exc:  # an agent that is not configured: a config error, not an engine crash
                raise MachineFailed(self._error("config", exc.message, None)) from exc
        if spec.vars:
            try:
                merged.update(vars_object(self.machine.namespace.render(spec.vars, self.scope(), f"{self.machine.id}.vars"),
                                          f"{self.machine.id}.vars"))
            except CodeError as exc:
                raise MachineFailed(self._error("template_failed", exc.message, None, location=exc.location)) from exc
            except ActivityError as exc:
                raise MachineFailed(self._error(exc.type, exc.message, None)) from exc
        self.vars = merged

    def _left_key(self, node: Node) -> str:
        """Journal key of the finally of ``node``, left by this step's transition: ``s<N>.fin.<state>`` -- beside
        the step's activity ``s<N>``, not below it (a key below it would count as that activity's child, §5.5).
        A state left again within the same step (through initial pseudostates) gets ``.2``, ``.3``, ..."""
        if self._left_step != self.step:
            self._left_step, self._left = self.step, {}
        count = self._left[node.name] = self._left.get(node.name, 0) + 1
        key = f"{self.prefix}s{self.step}.fin.{node.name}"
        return key if count == 1 else f"{key}.{count}"
