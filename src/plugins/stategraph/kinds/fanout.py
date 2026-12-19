"""The kinds that start child frames: machine (a submachine), parallel and map, and joining their branches."""

from __future__ import annotations

import asyncio
import math
from typing import TYPE_CHECKING, Any, Literal, Optional, Union

from pydantic import ConfigDict, Field, field_validator, model_validator

from plugins.stategraph.model.code import jsonable
from plugins.stategraph.model.spec import Strict, check_name

from .base import ActivityError, ActivityKind, KindSpec, register

if TYPE_CHECKING:
    from plugins.stategraph.engine.activity import ActivityRun


# ---------------------------------------------------------------------- machine

class SubmachineSpec(KindSpec):
    machine: str = Field(description="import alias of the submachine, or a template that renders to a machine id "
                                     "(then implements is required)")
    implements: Optional[str] = Field(
        None, description="the interface the machine must implement (./x.yaml, a machine id, <id>.<name>, an import "
                          "alias): required with a templated machine, which is checked against it at run time")
    params: dict[str, Any] = Field(default_factory=dict, description="parameters (templates)")

    @field_validator("machine")
    @classmethod
    def _machine(cls, value: str) -> str:
        return value if "{{" in value else check_name(value, "submachine reference")

    @model_validator(mode="after")
    def _bound(self) -> "SubmachineSpec":
        if self.dynamic and self.implements is None:
            raise ValueError("a machine chosen at run time ({{ ... }}) needs implements: the interface it is checked "
                             "against -- its params and its output")
        return self

    @property
    def dynamic(self) -> bool:
        return "{{" in self.machine


@register
class MachineKind(ActivityKind):
    key = "machine"
    spec_model = SubmachineSpec
    template_fields = ("machine", "params")
    title = "Submachine"
    icon = "layers"
    summary = ("Run an imported machine -- or one chosen at run time by id, checked against an interface -- with "
               "parameters in its own frame; out = the output of its final state (a failed final raises error "
               "submachine_failed with error.data = that output); a chosen id that renders to null runs nothing")

    def submachine(self, spec: SubmachineSpec) -> Optional[str]:
        return spec.machine

    def label(self, spec: SubmachineSpec) -> str:
        return f"{spec.implements} (chosen at run time)" if spec.dynamic else spec.machine

    async def run(self, spec: SubmachineSpec, act: "ActivityRun") -> Any:
        params = act.render(spec.params, "params")
        if not spec.dynamic:
            return await act.run_submachine(spec.machine, params)
        chosen = act.render(spec.machine, "machine")
        if chosen is None or chosen == "":
            act.meta["machine"] = None  # the slot was empty: the journal says so, and nothing ran
            return None
        if not isinstance(chosen, str):
            raise ActivityError("machine_rejected", f"{act.path}: machine renders to {chosen!r}, not a machine id",
                                data={"machine": jsonable(chosen), "reason": "not a machine id"})
        act.meta["machine"] = chosen
        return await act.run_chosen_machine(chosen, spec.implements or "", params)


# --------------------------------------------------------------------- parallel

class JoinCount(Strict):
    count: int = Field(ge=1, description="how many branches must succeed")


class ParallelSpec(KindSpec):
    parallel: dict[str, dict[str, Any]] = Field(description="branch name -> activity")
    fail: Literal["fast", "collect"] = Field(
        "fast", description="fast: the first failure cancels the rest and is the error; "
                            "collect: out[branch] = {status, out | error}")
    join: Union[Literal["all", "first"], JoinCount] = Field(
        "all", description="all: every branch; first: the first branch that succeeds ends it, the others are "
                           "cancelled -- out = {that branch: out}; {count: n}: the first n that succeed. With first or "
                           "count a failed branch only counts against them: too many raise join_failed")

    @model_validator(mode="after")
    def _join(self) -> "ParallelSpec":
        if self.join != "all":
            if "fail" in self.model_fields_set:
                raise ValueError("fail belongs to join: all -- with first or count a failed branch only counts "
                                 "against the branches still to succeed")
            if self.needed() > len(self.parallel):
                raise ValueError(f"join: count {self.needed()} is more than the {len(self.parallel)} branch(es)")
        return self

    def needed(self) -> int:
        return len(self.parallel) if self.join == "all" else 1 if self.join == "first" else self.join.count

    @field_validator("parallel")
    @classmethod
    def _branches(cls, value: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        if len(value) < 1:
            raise ValueError("parallel needs at least one branch")
        for name in value:
            check_name(name, "branch name")
        return value


@register
class ParallelKind(ActivityKind):
    key = "parallel"
    spec_model = ParallelSpec
    title = "Parallel"
    icon = "git-branch"
    summary = "Run several activities at once and join; out = {branch: out}"
    nested_map = ("parallel",)

    def label(self, spec: ParallelSpec) -> str:
        return ", ".join(spec.parallel)

    async def run(self, spec: ParallelSpec, act: "ActivityRun") -> Any:
        labels = list(spec.parallel)
        children = [(f"b.{label}", spec.parallel[label], None) for label in labels]
        if spec.join != "all":
            return await quorum(act, children, spec.needed())
        results = await join(act, children, spec.fail, concurrency=len(labels))
        return dict(zip(labels, results))


# -------------------------------------------------------------------------- map

class MapSpec(KindSpec):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    map: str = Field(description="Python expression giving the list of items")
    as_: str = Field("item", alias="as", description="name of the item variable in each's templates")
    each: dict[str, Any] = Field(description="the activity run per item")
    concurrency: int = Field(1, ge=1, le=64, description="items at once; 1 = strictly in list order")
    fail: Literal["fast", "collect"] = Field("fast", description="as in parallel")
    until: Optional[str] = Field(
        None, description="Python expression over out (and the item, index): the first item in list order it holds "
                          "for ends the map -- out = the results up to it; later items are cancelled or never start")

    @field_validator("as_")
    @classmethod
    def _as(cls, value: str) -> str:
        from plugins.stategraph.model.code import SCOPE_NAMES

        if value in SCOPE_NAMES or value == "index":
            raise ValueError(f"as: {value!r} would shadow a name in scope; pick another item name")
        return check_name(value, "map variable")


@register
class MapKind(ActivityKind):
    key = "map"
    spec_model = MapSpec
    title = "Map"
    icon = "list-todo"
    summary = ("Run one activity per item of a list; out = list of results in item order (with until: up to the "
               "first item it holds for)")
    code_fields = ("map", "until")
    nested_one = ("each",)

    def label(self, spec: MapSpec) -> str:
        return f"for {spec.as_} in {spec.map}"[:80]

    def child_scope_names(self, spec: MapSpec) -> tuple[str, ...]:
        return (spec.as_, "index")

    def extra_inputs(self, spec: MapSpec, act: "ActivityRun") -> dict[str, Any]:
        return {"items": _items(spec, act)}

    async def run(self, spec: MapSpec, act: "ActivityRun") -> Any:
        items = _items(spec, act)

        def until(index: int, out: Any) -> bool:
            return bool(act.evaluate(spec.until, "until", out=out, **{spec.as_: items[index], "index": index}))

        return await join(act, [(f"i.{i}", spec.each, {spec.as_: item, "index": i}) for i, item in enumerate(items)],
                          spec.fail, concurrency=spec.concurrency, until=until if spec.until else None)


def _items(spec: MapSpec, act: "ActivityRun") -> list[Any]:
    """The map's items: a list (a tuple, a generator, a dict's .items() count as one) -- None is no items. A string
    or a dict would run one child per character or key: that is refused."""
    items = act.plain(act.evaluate(spec.map, "map"))
    if items is None:
        return []
    if not isinstance(items, list):
        hint = " (for a dict's entries write .items())" if isinstance(items, dict) else ""
        raise ActivityError("template_failed", f"{act.path}: map must give a list, got {type(items).__name__}{hint}",
                            where=f"{act.path}.do.map")
    return items


async def join(act: "ActivityRun", children: list[tuple[str, dict[str, Any], Optional[dict[str, Any]]]],
               fail: str, *, concurrency: int, until: Optional[Any] = None) -> list[Any]:
    """Run children with a concurrency bound; results in child order.

    ``fail: fast`` -- a replayed failure ends the join before anything runs live
    (so replay reproduces the original outcome), and a live failure cancels the
    rest. ``fail: collect`` -- every child runs; a result is {status, out|error}.
    With ``concurrency`` 1 the children run strictly one after another in order.

    ``until(index, out)`` (a map's until): the first child in order whose out it holds for ends the join -- the
    results up to it; the children after it are cancelled at once (within the step that cut them: none of them ends
    after the cut), or never start. By index, not by time: a replay cuts where the recorded run did.

    A cancel ends the children; one that is still replaying replays on into the
    end its journal gives it (docs/stategraph_design.md §3.10), and one the crashed
    run had started that the cancel stopped before it began here replays into its
    end afterwards.
    """
    if fail == "fast":
        for label, _, _ in children:
            error = act.recorded_error(label)
            if error is not None:
                _count_unreplayed(act, children)
                _name_child(error, label)
                await _end_branches(act, [child for child in children if child[0] != label])
                raise error
    gate = asyncio.Semaphore(concurrency)
    results: list[Any] = [None] * len(children)
    begun: set[str] = set()
    failed: list[str] = []  # fail: fast -- a child failed: none begins after it (its slot frees before gather sees it)
    cut: dict[str, Optional[int]] = {"at": None}  # the first index until held for
    past = lambda index: cut["at"] is not None and index > cut["at"]  # noqa: E731

    def held(index: int, result: Any) -> None:
        """until on a child's result: where it holds, the children after it are cut."""
        succeeded = fail == "fast" or result["status"] == "succeeded"
        if until is None or past(index) or not succeeded:
            return
        if until(index, result if fail == "fast" else result["out"]):
            cut["at"] = index
            for later, task in enumerate(tasks):  # only the begun: a task cancelled before its first step never
                # reaches one()'s except and fails the gather -- the rest sees past() when it gets its turn
                if later > index and not task.done() and children[later][0] in begun:
                    task.cancel()

    async def one(index: int, label: str, raw: dict[str, Any], extra: Optional[dict[str, Any]]) -> None:
        try:
            async with gate:
                if past(index) or failed:
                    return  # never started: the cut, or a failed sibling, is before it
                begun.add(label)
                if fail == "fast":
                    try:
                        results[index] = await act.child(label, raw, extra)
                    except ActivityError as exc:
                        _name_child(exc, label)
                        failed.append(label)
                        raise
                else:
                    try:
                        results[index] = {"status": "succeeded", "out": await act.child(label, raw, extra)}
                    except ActivityError as exc:
                        results[index] = {"status": "failed", "error": exc.as_dict()}
                held(index, results[index])
        except asyncio.CancelledError:
            if past(index):
                return  # cut by until: not the join's cancel
            raise

    tasks: list["asyncio.Future[None]"] = []
    tasks.extend(asyncio.ensure_future(one(i, *child)) for i, child in enumerate(children))
    try:
        await asyncio.gather(*tasks)
    except BaseException as exc:
        from plugins.stategraph.engine.activity import ReplayDivergence, RunAbort

        for task in tasks:  # the rest ends; a branch's finally activities run to their end (§3.10)
            if not task.done() and not task.cancelling():
                task.cancel()
        # an abort (step_limit) or a divergence keeps its outcome: a terminate that comes while the rest ends
        # does not replace it -- only a halt does
        keep = isinstance(exc, (RunAbort, ReplayDivergence))
        while True:
            try:
                await asyncio.gather(*tasks, return_exceptions=True)
                await _end_branches(act, [child for child in children if child[0] not in begun])
                break
            except asyncio.CancelledError:
                if not keep or act.run.stopping or act.run.lost:
                    raise
        raise exc
    if cut["at"] is not None:
        await _end_branches(act, [child for child in children if child[0] not in begun])  # cut before they began
        results = results[:cut["at"] + 1]
    # fail: collect -- every child ran to its end, each kept its outcome (its journal row); a resumable failure among
    # them ends the join after all (docs/stategraph_design.md §5.3): a resume runs that child again, the others replay
    stopped = next((r["error"] for r in results if isinstance(r, dict) and r.get("status") == "failed"
                    and (r.get("error") or {}).get("resumable")), None) if fail == "collect" else None
    if stopped is not None:
        raise ActivityError.from_dict(stopped)
    return results


async def quorum(act: "ActivityRun", children: list[tuple[str, dict[str, Any], Optional[dict[str, Any]]]],
                 needed: int) -> dict[str, Any]:
    """``join: first | {count}``: every child at once, until ``needed`` succeeded -- {name: out} of those, in child
    order -- or so many failed that ``needed`` cannot: join_failed with every failure. The rest is cancelled; its
    finally and close activities run (§3.10).

    Which children decided is the journal's: the join writes a row as it sees each child end (``joined``: an
    activity's own row keeps the seq it started with), and a replay reads their order first and ends as the
    recorded run did -- the children it did not decide by replay into their ends. Undecided, the recorded ones
    replay and the rest runs live.
    """
    allowed = len(children) - needed  # failures it survives
    won: list[str] = []
    lost: dict[str, ActivityError] = {}

    def order(index: int, label: str) -> tuple[float, int]:  # an end without its row (a kill between the two
        seen = act.run.joined.get(act.child_key(label))       # writes) counts after the ones with theirs
        return (math.inf if seen is None else seen, index)

    ends = sorted((order(index, label), label) for index, (label, _, _) in enumerate(children)
                  if act.child_key(label) in act.run.recorded)
    for _, label in ends:
        error = act.recorded_error(label)
        if error is None:
            won.append(label)
        else:
            lost[label] = error
        if len(won) >= needed or len(lost) > allowed:
            decided = set(won) | set(lost)
            _count_unreplayed(act, children, replayed=set(won) if len(won) >= needed else set())
            await _end_branches(act, [child for child in children if child[0] not in decided])
            if len(won) < needed:
                raise _join_failed(act, needed, lost)
            outs = {label: await act.child(label, raw, extra) for label, raw, extra in children if label in won}
            return {label[2:]: out for label, out in outs.items()}
    won, lost = [], {}
    outs: dict[str, Any] = {}
    begun: set[str] = set()
    fatal: list[BaseException] = []
    over = asyncio.Event()
    finished = {"n": 0}

    def ended(label: str, failed: bool) -> None:
        key = act.child_key(label)
        if key not in act.run.joined:  # once: a replayed child keeps the place it ended at
            act.run.joined[key] = None
            act.run.write("trace", f"{key}:joined", state=act.state, status="joined", data={"child": key, "failed": failed})

    async def one(label: str, raw: dict[str, Any], extra: Optional[dict[str, Any]]) -> None:
        begun.add(label)
        try:
            outs[label] = await act.child(label, raw, extra)
            ended(label, False)
            won.append(label)
            if len(won) >= needed:
                over.set()
        except ActivityError as exc:
            ended(label, True)
            lost[label] = exc
            if len(lost) > allowed:
                over.set()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # an abort (step_limit) or a divergence: it ends the run
            fatal.append(exc)
            over.set()
        finally:
            finished["n"] += 1
            if finished["n"] == len(children):
                over.set()

    tasks = [asyncio.ensure_future(one(*child)) for child in children]
    try:
        await over.wait()
    finally:  # decided, or cancelled from outside: the rest is cut, and a branch's finally runs to its end
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await _end_branches(act, [child for child in children if child[0] not in begun])
    if fatal:
        raise fatal[0]
    if len(won) < needed:
        raise _join_failed(act, needed, lost)
    winners = set(won[:needed])  # the first to end: a later one that ended before the cut does not count
    return {label[2:]: outs[label] for label, _, _ in children if label in winners}


def _join_failed(act: "ActivityRun", needed: int, lost: dict[str, ActivityError]) -> ActivityError:
    stopped = next((error for error in lost.values() if error.extra.get("resumable")), None)
    if stopped is not None:  # one of them ended on a resumable failure: so does the join (§5.3)
        return stopped
    return ActivityError("join_failed", f"{act.path}: {len(lost)} branch(es) failed -- {needed} cannot succeed any more",
                         data={label[2:]: error.as_dict() for label, error in lost.items()})


def _name_child(error: ActivityError, label: str) -> None:
    """``error.branch`` / ``error.index``: the child of THIS join that failed -- set, not defaulted, and the other
    one dropped, so a join nested in a branch or an item leaves no name of its own for the outer state to read."""
    branch = label.startswith("b.")
    error.extra.pop("index" if branch else "branch", None)
    error.extra["branch" if branch else "index"] = label[2:] if branch else int(label[2:])


def _count_unreplayed(act: "ActivityRun", children: list[tuple[str, dict[str, Any], Optional[dict[str, Any]]]],
                      replayed: frozenset[str] | set[str] = frozenset()) -> None:
    """A join that ends from the journal does not replay the children that had ended: what they spent counts into
    run.cost all the same, as it did live (``replayed``: the ones it replays, counted by their replay). A child in
    flight is not counted here: _end_branches replays its frame, whose activities count as they replay."""
    for label, _, _ in children:
        key = act.child_key(label)
        if label not in replayed and key in act.run.recorded:
            act.run.count_recorded(key)


async def _end_branches(act: "ActivityRun", children: list[tuple[str, dict[str, Any], Optional[dict[str, Any]]]]) -> None:
    """Branches the crashed run had started that do not run here -- a fail-fast join had cancelled them, or a
    cancel stopped them before they began: each replays into its frame's end, never live, so its finally and
    close activities complete (docs/stategraph_design.md §3.10). A branch the crashed run never started has
    nothing to end. A cancel from outside meanwhile lets the ones that began end; the rest follow, then it
    raises on."""
    ending = [child for child in children if act.child_key(child[0]) in act.run.started]
    act.run.cancelled_below.update(act.child_key(child[0]) for child in ending)  # their endings are bounded
    arrived = False
    while ending and act.run.may_finalize():
        begun: set[str] = set()

        async def one(label: str, raw: dict[str, Any], extra: Optional[dict[str, Any]]) -> None:
            begun.add(label)
            await act.child(label, raw, extra, ending_only=True)

        tasks = [asyncio.ensure_future(one(*child)) for child in ending]
        try:
            await asyncio.gather(*tasks, return_exceptions=True)
        except asyncio.CancelledError:
            arrived = True
            await asyncio.gather(*tasks, return_exceptions=True)
        ending = [child for child in ending if child[0] not in begun]
    if arrived:
        raise asyncio.CancelledError()
