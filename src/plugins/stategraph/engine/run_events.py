"""Events into a run and between its frames: sending, checking a payload, waiting, frames starting and ending, events released to a frame."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any, Optional

from plugins.stategraph.model import loader
from plugins.stategraph.model.code import jsonable

from .interpreter import Frame
from .machine import Machine, compile_tree
from .run_history import (
    _times_out,
)
from .run_state import RunState, _Pending

logger = logging.getLogger("plugins.stategraph.engine.runner")  # one logger for the runner, as before the split


class RunEvents(RunState):
    """Events into a run and between its frames: sending, checking a payload, waiting, frames starting and ending, events released to a frame."""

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
            queued = name not in named.takes_now()
        else:
            accepting = [f.prefix for f in self.frames if name in f.takes_now()]
            if len(accepting) > 1:
                return {"accepted": False, "reason": f"several frames accept {name!r}: {', '.join(accepting)}; "
                                                     "name one with frame"}
            target = accepting[0] if accepting else None
            queued = target is None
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
        return {"accepted": True, "frame": target, "queued": queued}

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
                    tree = loader.load_snapshot(recorded["definition"])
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
