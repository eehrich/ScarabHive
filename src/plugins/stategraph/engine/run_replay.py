"""A run's journal read back and replayed: where the replay ends, the chosen machine, an agent's variables, and the hooks before and after each step."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Optional

from plugins.stategraph.kinds import ActivityError
from plugins.stategraph.model import loader
from plugins.stategraph.model.code import fingerprint, jsonable

from .debugger import apply_edit
from .interpreter import Frame
from .machine import Machine, compile_tree
from .run_history import (
    _ATTEMPT_BELOW,
    REWOUND,
    _ctx_changes,
    _deduplicated,
    _head,
    _key_hashes,
    _step_difference,
    key_steps,
)
from .run_state import RunState, _Pending

logger = logging.getLogger("plugins.stategraph.engine.runner")  # one logger for the runner, as before the split


class RunReplay(RunState):
    """A run's journal read back and replayed: where the replay ends, the chosen machine, an agent's variables, and the hooks before and after each step."""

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
                tree = await asyncio.to_thread(loader.load_snapshot, recorded["definition"])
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
