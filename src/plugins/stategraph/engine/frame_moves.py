"""A frame's transitions: dispatching an event, guards, choices and junctions, effects,
leaving and entering states."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Optional

from plugins.stategraph.model.code import (
    CodeError,
)
from plugins.stategraph.model.spec import (
    GUARD_ELSE,
    TRIGGER_DONE,
    TRIGGER_ERROR,
    TransitionSpec,
    is_expression,
)

from .activity import RunAbort
from .frame_base import Event, FrameBase, MachineFailed, _TransitionFailed
from .machine import Node, lca

if TYPE_CHECKING:
    from .interpreter import Frame



class FrameMoves(FrameBase):
    """A frame's transitions: dispatching an event, guards, choices and junctions, effects,
    leaving and entering states."""

    # ------------------------------------------------------------ dispatch
    async def _dispatch(self: "Frame", event: Event) -> None:
        self.last_event = event
        self.guards = []
        leaf = self.leaf
        assert leaf is not None
        await self.run.hook("error" if event.name == TRIGGER_ERROR else "exit", self, leaf, event)
        self.run.before_step(self)  # an ending run: past the journal the frame ends here, in the state it stands in
        self.step += 1
        limit = self.machine.spec.limits.max_steps
        if self.step > limit:
            raise RunAbort(self._error("step_limit", f"{self.machine.id}: more than {limit} steps", leaf.name))
        if event.name == TRIGGER_DONE:  # completion is local (§3.2)
            owner = event.source or leaf
            candidates = [(owner, t) for t in owner.transitions if t.trigger == TRIGGER_DONE]
        else:
            candidates = [(node, t) for node in reversed(leaf.chain()) for t in node.transitions
                          if t.trigger == event.name]
            if event.name == TRIGGER_ERROR and (event.error or {}).get("resumable"):
                # A resumable failure (docs/stategraph_design.md §5.3) is no answer the machine handles: it ends the
                # frame -- and the run -- as unhandled, and a resume runs that activity again
                candidates = []
        snapshot = (copy.deepcopy(self.ctx), list(self.config), dict(self.visits))
        for owner, transition in candidates:
            try:
                segments = self._resolve(owner, transition, event)
            except CodeError as exc:
                self._abort(snapshot, event, "guard_failed", exc.message, owner.name, location=exc.location)
                return
            if segments is None:
                continue
            try:
                target = await self._fire(segments, event)
            except _TransitionFailed as failed:
                self._abort(snapshot, event, failed.type, failed.message, failed.state or leaf.name, location=failed.location)
                return
            self.run.trace(self, "transition", state=owner.name,
                           data={"from": owner.name, "to": target.name if target else None, "event": event.name,
                                 "index": owner.transitions.index(transition),
                                 **({"guards": self.guards} if self.guards else {})})
            if event.name == TRIGGER_ERROR and self.pending_error is not None:
                # the error transition entered a state past its max_visits: an error raised while an error
                # transition is executed ends the frame, it is not handled again (§3.5)
                error, self.pending_error = self.pending_error, None
                raise MachineFailed({**error, "cause": event.error})
            return
        if event.name == TRIGGER_ERROR:
            raise MachineFailed(event.error or self._error("error", "unhandled error", leaf.name), event.exception)
        if event.name == TRIGGER_DONE:
            owner = event.source or leaf
            self.pending_error = self._error("no_transition", f"{owner.name} completed and no completion "
                                             "transition is enabled", owner.name, data=self._guard_data())
            return
        self.run.trace(self, "event_discarded", state=leaf.name,
                       data={"event": event.name, **({"guards": self.guards} if self.guards else {})})

    def _abort(self, snapshot: tuple[dict[str, Any], list[Node], dict[str, int]], event: Event, type_: str,
               message: str, state: Optional[str], *, location: Optional[dict[str, Any]] = None) -> None:
        """Atomic transitions: restore ctx, configuration and visits, then raise the error in the source leaf."""
        self.ctx, self.config, self.visits = copy.deepcopy(snapshot[0]), list(snapshot[1]), dict(snapshot[2])
        self._pending_finally = []  # the states were not left after all
        self._left = {}
        error = self._error(type_, message, state, data=self._guard_data(), location=location)
        if event.name == TRIGGER_ERROR:  # failing while handling an error: nothing is left to handle it
            error["cause"] = event.error
            raise MachineFailed(error)
        self.pending_error = error

    def _guard(self: "Frame", transition: TransitionSpec, event: Event, where: str) -> bool:
        if transition.guard is None or transition.guard.strip() == GUARD_ELSE:
            return True
        seen = {"at": where, "guard": transition.guard}
        recorded = self.run.recorded_guard(self, len(self.guards))
        if recorded is not None:
            # a step the journal holds: its guards answer as they did -- a guard calls live code (an imported
            # helper) a restart may have changed, and the transition the run took is history (§5.3)
            if (recorded.get("at"), recorded.get("guard")) != (where, transition.guard):
                was = (f"was {recorded.get('guard')!r} at {recorded.get('at')}" if recorded
                       else f"does not exist: it evaluated {len(self.guards)}")
                raise self.run.diverged(
                    f"replay of {self.key()}: guard {len(self.guards) + 1} of the recorded step {was}; the machine "
                    f"now evaluates {transition.guard!r} at {where} (the definition changed)")
            if "error" in recorded:  # it raised then: it raises again -- the step aborted as journaled
                raised = {k: recorded[k] for k in ("file", "line", "code") if recorded.get(k) is not None}
                self.guards.append({**seen, "error": recorded["error"], **raised})
                raise CodeError(where, recorded["error"], **raised)  # with the location it had: error.line ...
            self.guards.append({**seen, "result": bool(recorded.get("result"))})
            return bool(recorded.get("result"))
        try:
            result = self.machine.namespace.guard(transition.guard, self.scope(event=event), where)
        except CodeError as exc:
            self.guards.append({**seen, "error": exc.message,
                                **{k: v for k, v in exc.location.items() if k != "where"}})
            raise
        self.guards.append({**seen, "result": bool(result)})
        return result

    def _guard_data(self) -> Optional[dict[str, Any]]:
        """The guards the dispatch evaluated, for an error that says no transition was taken."""
        return {"guards": list(self.guards)} if self.guards else None

    def _resolve(self, owner: Node, transition: TransitionSpec, event: Event) -> Optional[list[tuple[Node, TransitionSpec]]]:
        """Guard, then through junctions (static branches). None = not enabled."""
        if not self._guard(transition, event, f"{owner.name}.transitions"):
            return None
        segments = [(owner, transition)]
        target = transition.target
        seen: set[str] = set()
        while target is not None and self.machine.nodes[target].type == "junction":
            junction = self.machine.nodes[target]
            if junction.name in seen:
                raise CodeError(junction.name, "junctions form a cycle")
            seen.add(junction.name)
            for branch in junction.transitions:
                if self._guard(branch, event, f"{junction.name}.transitions"):
                    segments.append((junction, branch))
                    target = branch.target
                    break
            else:
                return None
        return segments

    async def _fire(self, segments: list[tuple[Node, TransitionSpec]], event: Event) -> Optional[Node]:
        first_owner, first = segments[0]
        if first.target is None:  # internal transition: effect only, no exit, no entry
            self._effect(first, event, first_owner)
            return None
        source: Node = first_owner
        target: Node = first_owner
        for segment_owner, transition in segments:
            target = self.machine.nodes[transition.target]
            await self._exit_to(lca(source, target), event)
            self._effect(transition, event, segment_owner)
            source = target
        while target.type == "choice":  # dynamic branch: its guards see the effects already run
            choice = target
            more = self._first_branch(choice, event)
            if more is None:
                raise _TransitionFailed("no_transition", f"no branch of choice {choice.name!r} holds", choice.name)
            for segment_owner, transition in more:
                target = self.machine.nodes[transition.target]
                await self._exit_to(lca(source, target), event)
                self._effect(transition, event, segment_owner)
                source = target
        await self._enter_to(target, event)
        return target

    def _first_branch(self, pseudo: Node, event: Event) -> Optional[list[tuple[Node, TransitionSpec]]]:
        """The segments of the first branch of a choice or junction that holds -- through the junctions behind it: a
        junction that holds no branch disables that branch, and the next one (an ``else``) is tried. Each guard is
        evaluated once."""
        try:
            return next((segments for branch in pseudo.transitions
                         if (segments := self._resolve(pseudo, branch, event)) is not None), None)
        except CodeError as exc:
            raise _TransitionFailed("guard_failed", exc.message, pseudo.name, location=exc.location) from exc

    def _effect(self, transition: TransitionSpec, event: Event, owner: Node) -> None:
        if not transition.effect:
            return
        try:
            self.machine.namespace.execute(transition.effect, self.scope(event=event, writable=True),
                                           f"{owner.name}.transitions[{owner.transitions.index(transition)}].effect")
        except CodeError as exc:
            raise _TransitionFailed("action_failed", exc.message, owner.name, location=exc.location) from exc
        self._check_context(owner)

    # ------------------------------------------------------------ exit / entry
    async def _exit_to(self: "Frame", ancestor: Optional[Node], event: Optional[Event]) -> None:
        if ancestor is not None and ancestor not in self.config:
            return  # already left below it
        while self.config and self.config[-1] is not ancestor:
            node = self.config[-1]
            if node.spec.exit:
                try:
                    self.machine.namespace.execute(node.spec.exit, self.scope(event=event, writable=True),
                                                   f"{node.name}.exit")
                except CodeError as exc:
                    raise _TransitionFailed("action_failed", exc.message, node.name, location=exc.location) from exc
                self._check_context(node)
            self.config.pop()
            self.run.trace(self, "exit", state=node.name)
            if node.spec.finally_ is not None:  # runs once the transition committed (_run_pending_finally)
                self._pending_finally.append((node, event.error if event is not None and event.name == TRIGGER_ERROR
                                              else None, self._left_key(node)))

    async def _enter_to(self, target: Node, event: Optional[Event]) -> None:
        if target.is_pseudo:
            await self._enter_pseudo(target, event)
            return
        chain = target.chain()
        start = 0
        while start < len(self.config) and start < len(chain) and self.config[start] is chain[start]:
            start += 1
        for node in chain[start:]:
            if not self._enter_node(node, event):
                return
        node = target
        while node.composite:
            initial = node.children[node.spec.initial]
            if initial.is_pseudo:
                await self._enter_pseudo(initial, event)
                return
            if not self._enter_node(initial, event):
                return
            node = initial

    async def _enter_pseudo(self, pseudo: Node, event: Optional[Event]) -> None:
        """Entered a choice/junction as an initial state: take its first enabled branch."""
        ev = event or Event(TRIGGER_DONE)
        segments = self._first_branch(pseudo, ev)
        if segments is None:
            raise _TransitionFailed("no_transition", f"no branch of {pseudo.name!r} holds", pseudo.name)
        source, target = pseudo, pseudo
        for owner, branch in segments:
            target = self.machine.nodes[branch.target]
            await self._exit_to(lca(source, target), event)  # a branch that leaves the composite leaves it first
            self._effect(branch, ev, owner)
            source = target
        await self._enter_to(target, event)

    def _enter_node(self: "Frame", node: Node, event: Optional[Event]) -> bool:
        """Activate a state. False stops the descent (loop_limit is raised in the state)."""
        where = f"{node.name}.max_visits"
        try:
            limit = self.bound(node.spec.max_visits, where)
            # an expression that gives nothing (an optional param left out) is no bound: refused, not unbounded
            if (limit is not None or is_expression(node.spec.max_visits)) and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
                raise CodeError(where, f"must give a whole number >= 1, gave {limit!r}")
        except CodeError as exc:
            raise _TransitionFailed("template_failed", exc.message, node.name, location=exc.location) from exc
        self.config.append(node)
        self._enter_hooked = False
        self.entered_step[node.name] = self.step
        visits = self.visits.get(node.name, 0) + 1
        self.visits[node.name] = visits
        for descendant in node.descendants():  # max_visits counts per activation of the parent region
            self.visits.pop(descendant.name, None)
        self.run.trace(self, "enter", state=node.name, data={"visit": visits})
        if limit is not None and visits > limit:
            self.pending_error = self._error("loop_limit", f"{node.name} entered {visits} times "
                                             f"(max_visits {limit})", node.name, visits=visits)
            return False
        if node.spec.entry:
            try:
                self.machine.namespace.execute(node.spec.entry, self.scope(event=event, writable=True),
                                               f"{node.name}.entry")
            except CodeError as exc:
                raise _TransitionFailed("action_failed", exc.message, node.name, location=exc.location) from exc
            self._check_context(node)
        return True
