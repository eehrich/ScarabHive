"""A machine as an agent -- the agent facade of docs/stategraph_design.md §10.

``type: stategraph_machine`` (the plugin folder ``src/plugins/stategraph_machine``) builds a
``MachineAgent``. Everything that addresses agents -- a SAM spawn, AgentCaller, a job queue's
``/events`` -- keeps doing so; the agent runs ONE configured machine through the
StateGraphServer instance and answers with the run's output as a JSON object.

Config (flat keys next to ``type``; ``agent_config`` forbids unknown keys)::

    report_machine:
      type: stategraph_machine
      enabled: true
      machine: report_flow       # the machine id -- never taken from the message
      stategraph: stategraph     # the StateGraphServer instance whose RunManager runs it
      input: text                # text: the message goes into params[task_param]; json: it IS the params
      task_param: task
      params: {}                 # literal params, under the ones from the message
      promote: [record_id]       # output keys copied onto the final event (a job queue reads them there)
      on_wait: block             # ask: a wait state asks in the conversation (as a tool it blocks); blocking,
                                 # the wait is put to the person who watches the request, if any (wait_questions)

Request ids: the run key is ``<agent>:<request id>`` (and belongs to the user who started the
run), the run id ``<request id>_sg<n>``. So a re-dispatch of the same request attaches to its
run, resumes it after a crash, or -- once it ended -- answers its outcome again: the output, the
failure, the cancel; only a transient failure goes on, resumed where it failed (service.start_run); cancel, status
lines and cost accounting stay under the caller; and a cancel of the caller reaches the run's token,
which terminates the run (its ``finally`` activities run). A bare task cancel -- the process
stops, the SSE client left -- leaves the run alone: it ends ``interrupted`` and the next
dispatch resumes it. Which run a session belongs to is kept in runs.db, so a continue in any
process finds it. As another agent's tool, every call is a request of its own.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, AsyncIterator, Optional, Union

from agent_system.core import turn_runs
from agent_system.core.cancellation import SHUTDOWN, get_cancellation_manager
from agent_system.core.request_context import (current_run_session, get_request_user, register_request_user,
                                               run_is_attended)
from agent_system.core.session_presence import stop_noted
from agent_system.llm.model_tiers import current_llm_tiers, without_own_profile
from agent_system.llm.models import ChatMessage
from agent_system.servers.agent.components.status_forwarding import StatusEventForwarder
from agent_system.servers.agent.server import SESSION_LOCKED, Agent
from agent_system.tools.status import current_request_id, status_bus, status_scope
from agent_system.utils.id import short_id

from .wait_questions import WaitAsker, declared, discarded, event_spec, last_seq, waits_of

logger = logging.getLogger(__name__)

#: A run another process still holds (its lease is live after a crash): how long to wait for it.
ATTACH_PATIENCE = 90.0
ENDED = ("succeeded", "failed", "cancelled", "interrupted")


class MachineAgent(Agent):
    """A plain Agent whose ``run_events`` runs a machine instead of an LLM loop."""

    def __init__(self, name: str, system_config: Any, server_config: Any, registry: Any):
        super().__init__(name, system_config, server_config, registry)
        # A lazy type must build without its own keys (tests/bootstrap/test_runtime_lazy_contract.py):
        # a config mistake is the answer of every request, not a failed start.
        self.machine_id = str(getattr(server_config, "machine", None) or "")
        self.stategraph_name = str(getattr(server_config, "stategraph", None) or "stategraph")
        self.input_mode = str(getattr(server_config, "input", None) or "text")
        self.task_param = str(getattr(server_config, "task_param", None) or "task")
        # ask: a run that waits for an event ends the turn with the question; the next message answers it.
        # block (the default): the request waits until the run ends -- a caller such as a job queue takes any
        # answer for the result
        self.on_wait = str(getattr(server_config, "on_wait", None) or "block")
        params = getattr(server_config, "params", None)
        promote = getattr(server_config, "promote", None)
        self.fixed_params = dict(params) if isinstance(params, dict) else {}
        self.promote = [str(key) for key in promote] if isinstance(promote, list) else []
        self._as_tool: set[str] = set()  # the requests of call(): another agent's tool has no conversation to ask in
        problems = config_problems(server_config)
        self.config_error = f"{name}: " + "; ".join(problems) if problems else None
        if self.config_error:
            logger.warning("%s", self.config_error)

    async def call(self, tool: str, params: dict[str, Any]) -> Any:
        """As another agent's tool every call is a request of its own: the caller's session is not ours to
        continue, and its request id gets a suffix -- else a second task would get the first run's answer.
        The suffix keeps the run under the caller's prefix (cost, status lines, cancel)."""
        caller = params.get("request_id") or params.get("_request_id")
        own = {key: value for key, value in params.items()
               if key not in ("session_id", "_session_id", "request_id", "_request_id")}
        own["_request_id"] = f"{caller}_{short_id(6)}" if caller else short_id()
        if caller:
            user = params.get("_user_id") or get_request_user(str(caller), default="")
            if user:  # the run belongs to the caller's user (released with the caller's request tree)
                register_request_user(own["_request_id"], str(user))
        # A question would end the call, and the reply would come as a new call -- a new run: a wait blocks
        self._as_tool.add(own["_request_id"])
        try:
            return await super().call(tool, own)
        finally:
            self._as_tool.discard(own["_request_id"])

    # ------------------------------------------------------------ the one method every caller uses
    #: A caller that waits for a run of it is not freed by a message (run_events below): the sub-agent manager asks.
    pauses_for_callers = False

    async def run_events(self, task: Union[str, ChatMessage], request_id: Optional[str] = None,
                         session_id: Optional[str] = None, llm_override: Any = None,
                         llm_profile_info_override: Optional[str] = None,
                         use_advanced_model: bool = False,
                         tool_bindings: Optional[dict] = None,
                         pauses_for: Optional[str] = None, model_tier: Optional[str] = None,
                         llm_tiers: Optional[dict] = None) -> AsyncIterator[dict[str, Any]]:
        # pauses_for (a caller that waits, Agent.run_events) is not taken: a machine has no step of its own
        # to pause between -- it runs to its end, as before. Nor are the tiers for itself (model_tier, as
        # llm_override and use_advanced_model): no model answers here. What the session chose for its sub-agents
        # (llm_tiers) holds for the agents its steps run.
        request_id = request_id or short_id()
        # The role gate Agent.run_events asks first -- this override does not call it.
        refusal = self._refusal_event(request_id, session_id)
        if refusal:
            yield refusal
            yield {"type": "end"}
            return
        if tool_bindings:
            # Its steps run agents of their own (Agent.run_events(tool_bindings=...) is the run's, not its
            # sub-runs'): taken, the bindings would hold nothing. Refused, so the caller knows.
            yield {"type": "error", "request_id": request_id,
                   "message": f"{self.name}: a machine cannot hold tool bindings -- its steps run agents of their own"}
            yield {"type": "end"}
            return
        if not session_id:
            # A session this turn creates says whose it is from here on, as an agent's does (Agent.run_events).
            # Its caller says so too, at the start event -- read by the stream, some time after this turn went
            # on: what the turn writes as it begins (_keep_question) would depend on which came first.
            session_id = short_id()
            self._session_tracker.set_session_metadata(session_id, {
                "user_id": get_request_user(request_id), "agent_name": self.name,
                "llm_profile": self.agent_config.default_llm_profile})
        text = task if isinstance(task, str) else task.get_text_content()
        entry: dict[str, Any] = {"cancel": asyncio.Event()}
        self._request_manager.register_active_request(request_id, entry)
        self._session_tracker.register_request(request_id, session_id, entry)
        try:
            locked = await self._session_tracker.acquire_session_lock(session_id, request_id, timeout=5.0)
        except BaseException:
            # Cancelled while waiting (its caller gone): registered above, and nothing below runs to let go of it
            self._request_manager.unregister_active_request(request_id)
            self._session_tracker.unregister_request(request_id)
            raise
        if not locked:
            self._request_manager.unregister_active_request(request_id)
            self._session_tracker.unregister_request(request_id)
            yield {"type": "error", "request_id": request_id, "error_type": SESSION_LOCKED,
                   "message": f"session {session_id} is busy with another request; send again when it is done"}
            yield {"type": "end"}
            return
        entry["appended"] = []  # from here on it takes messages (SessionTracker.append_user_message)
        cancellation = get_cancellation_manager()
        token = cancellation.create_token(request_id)  # a cancel of the caller's prefix reaches us here
        if stop_noted(request_id):   # stopped before there was a token to cancel
            cancellation.cancel_request(request_id)
        reset = current_request_id.set(request_id)
        # The session this run works in, for what it starts: an agent a step runs is told as a run below this one
        # (core/turn_runs.py), as a sub-agent is below the turn that called it.
        above = current_run_session.get()
        current_run_session.set(session_id)
        tiers_before = current_llm_tiers.get()
        if llm_tiers is not None:
            current_llm_tiers.set(without_own_profile(llm_tiers, self.agent_config) or None)
        turn: Optional[turn_runs.Turn] = None
        forwarder = StatusEventForwarder()
        outcome: dict[str, Any] = {"type": "error", "request_id": request_id,
                                   "message": f"{self.name}: ended without an answer"}
        unanswered = outcome
        try:
            await forwarder.start_forwarding(request_id)
            yield {"type": "start", "task": text, "request_id": request_id, "session_id": session_id}
            self._presence_hold(session_id, request_id)
            turn = await turn_runs.started(
                agent=self.name, system_config=self.system_config, session_id=session_id,
                user_id=str(get_request_user(request_id) or ""), task=text,
                parent=above or "", attended=run_is_attended(request_id),
                request_id=request_id)
            async with status_scope(status_bus, self.name, request_id) as status:
                async for event in self._drive(text, request_id, session_id, token, entry, status, forwarder):
                    if event.get("type") == "_outcome":
                        outcome = event["event"]
                    else:
                        yield event
            for event in forwarder.get_pending_events():  # our own end line, and the run's last lines
                yield event
        finally:
            try:
                await forwarder.stop_forwarding()
            except Exception:
                logger.debug("status forwarder of %s did not stop cleanly", request_id, exc_info=True)
            cancellation.unregister_request(request_id)
            self._request_manager.unregister_active_request(request_id)
            self._session_tracker.unregister_request(request_id)
            self._presence_release(request_id)
            # The run's end as its answer says it: an answer or an error. Without one it was cancelled, its reader
            # left -- or it broke, which is what is being raised here.
            broke = sys.exc_info()[1]
            if outcome is not unanswered:
                told = ({"summary": outcome.get("summary")} if outcome.get("type") == "final"
                        else {"errors": [outcome.get("message")]} if outcome.get("type") == "error" else {})
            elif broke is not None and not isinstance(broke, (GeneratorExit, asyncio.CancelledError)):
                told = {"errors": [f"{type(broke).__name__}: {broke}"]}
            else:
                told = {}
            turn_runs.ended(turn, session_id, told, token.is_cancelled)
            current_run_session.set(above)
            current_llm_tiers.set(tiers_before)
            try:
                current_request_id.reset(reset)
            except ValueError:  # closed from another task (a consumer that stopped early): nothing to restore
                pass
        if token.reason == SHUTDOWN and outcome.get("type") != "final":
            outcome = {**outcome, "cancel_reason": SHUTDOWN}  # the process stopped the run: its caller resumes it
        yield outcome
        yield {"type": "end"}

    # ------------------------------------------------------------ one request
    async def _drive(self, text: str, request_id: str, session_id: str, token: Any, entry: dict[str, Any],
                     status: Any, forwarder: StatusEventForwarder) -> AsyncIterator[dict[str, Any]]:
        async def refuse(message: str, kind: str = "error") -> dict[str, Any]:
            await status.error(message[:140])
            self._remember(session_id, text, message)
            event = {"type": kind, "request_id": request_id}
            event["reason" if kind == "cancelled" else "message"] = message
            return {"type": "_outcome", "event": event}

        if self.config_error:
            yield await refuse(self.config_error)
            return
        server = self._stategraph()
        if server is None:
            yield await refuse(f"{self.name}: no stategraph instance {self.stategraph_name!r} is running")
            return
        user_id = self._user_id(session_id, request_id)
        caller = f"{self.name}:{session_id}"
        stopped = lambda: token.is_cancelled or entry["cancel"].is_set()  # noqa: E731
        ask = self.on_wait == "ask" and request_id not in self._as_tool
        run_id = server.run_store.run_of_caller(caller)
        row = server.run_store.get_run(run_id) if run_id is not None else None
        if row is not None and not server.sees_run(user_id, row.get("user_id")):
            yield await refuse(f"{self.name}: session {session_id} holds another user's run")
            return
        asked: Optional[frozenset[tuple[str, int]]] = None  # the waits a reply of this request answered
        since: Optional[int] = None  # the journal's last row before the reply: what the run made of it comes after
        if run_id is not None:  # the session has an exchange already: keep it
            unread = await self._load_transcript(session_id, user_id)
            if unread:  # not refuse(): the caller saves what that puts into the tracker over the stored transcript
                await status.error(unread[:140])
                yield {"type": "_outcome", "event": {"type": "error", "request_id": request_id, "message": unread}}
                return
        if run_id is None or (row or {}).get("run_key") == f"{self.name}:{request_id}":
            # a create -- or the same request again, which start_run answers with its run (or a new one after a
            # transient failure): never the continue path's "no new run"
            if stopped():
                yield await refuse(f"{self.name}: cancelled before the run started", "cancelled")
                return
            await self._keep_question(session_id, text)
            try:
                run_id = await self._start(server, self._params(text, server), f"{self.name}:{request_id}", request_id,
                                           user_id, session_id, token, entry)
            except _Refused as refused:
                yield await refuse(f"{self.name}: {refused}")
                return
            server.run_store.set_caller(caller, run_id)
        else:  # a continue: never a second run
            await self._keep_question(session_id, text)
            state = (row or {}).get("status")
            if ask and state == "waiting" and run_id not in server.run_manager.live:
                # a wait no process here runs -- agent-cli is a process per message, or the API restarted before
                # the sweep: resume it (refused while another process's lease holds it), then answer its wait
                state = "interrupted"
            if state == "interrupted":
                if stopped():
                    yield await refuse(f"{self.name}: cancelled before run {run_id} resumed", "cancelled")
                    return
                try:
                    await server.service.control_run(run_id, "resume", user_id=user_id)
                except Exception as exc:  # ServiceError: another process holds it, or it no longer loads
                    yield await refuse(f"{self.name}: run {run_id} cannot resume: {exc}")
                    return
                if ask:  # the replay stands in the wait again: the message answers it, not a question anew
                    row = await self._settled(server, run_id, stopped)
                    state = row["status"]
            elif state in ("failed", "cancelled") or state is None:
                yield await refuse(f"{self.name}: run {run_id} is {state or 'gone'}; a continue does not start "
                                   "a new run")
                return
            server.service.take_tiers(run_id)
            # the message answers the question the run asked -- a timer that takes no event is waited out below
            if ask and state == "waiting" and waits_of(row):
                since = last_seq(server.run_store, run_id)
                problem = self._reply(server, row, text, user_id)
                if problem is not None:
                    yield {"type": "_outcome", "event": {"request_id": request_id,
                                                         **await self._ask(server, row, text, session_id, status,
                                                                           problem)}}
                    return
                asked = waits_of(row)  # the wait answered: the next question is a new wait, not this one again

        stopping = False
        last_state = None
        # blocking -- on_wait: block, or as a tool -- a wait is put to the person who watches this request, if any
        asker = WaitAsker(server.wait_questions, request_id=request_id, session_id=session_id, owner=user_id,
                          agent_name=self.name, machine=self.machine_id, token=token,
                          answer_url=server.wait_answer_url, store=server.run_store, stopped=stopped)
        try:
            while True:
                row, ended_here = await self._tick(server, run_id)
                for event in forwarder.get_pending_events():
                    yield event
                if row is None:
                    yield await refuse(f"{self.name}: run {run_id} disappeared")
                    return
                if not ask:
                    await asker.look(row)
                if row["status"] in ENDED and ended_here:
                    break
                # a wait with events to answer -- a timer state (after) that takes none waits out its time
                if ask and row["status"] == "waiting" and waits_of(row) and waits_of(row) != asked:
                    yield {"type": "_outcome", "event": {"request_id": request_id,
                                                         **await self._ask(server, row, text, session_id, status,
                                                                           since=since)}}
                    return
                if not stopping and stopped():
                    stopping = True  # an explicit cancel of this request: the run ends terminated, finally included
                    # -- not when the process stops (SHUTDOWN): the run is not over; interrupted, the next dispatch
                    # resumes it
                    if token.reason == SHUTDOWN:
                        server.run_manager.interrupt(run_id, ending=True)
                    else:
                        try:  # the panel's path: a run no process runs is resumed into its termination (§3.10)
                            await server.service.control_run(run_id, "terminate", user_id=user_id)
                        except Exception:  # idempotent where live; another process's run is refused (409)
                            logger.debug("terminate of %s from the facade not applied", run_id, exc_info=True)
                state = _root_state(row)
                if state and state != last_state:
                    last_state = state
                    await status.progress(f"{self.machine_id} {run_id}: {state}"[:140])
                    turn_runs.step(session_id, f"{self.machine_id}: {state}")
        finally:
            await asker.close()
        yield {"type": "_outcome", "event": {"request_id": request_id,
                                             **await self._answer(row, text, session_id, status)}}

    async def _ask(self, server: Any, row: dict[str, Any], text: str, session_id: str, status: Any,
                   problem: Optional[str] = None, since: Optional[int] = None) -> dict[str, Any]:
        """The turn's answer while the run waits: what for, which events it takes, and how to reply -- and, after
        a reply, why it did not move the run (``since``: the journal's last row before it)."""
        waits = [frame for frame in (row.get("view") or {}).get("frames") or [] if frame.get("accepts")]
        names = sorted({name for frame in waits for name in frame["accepts"]})
        events, states = declared(row, [(frame.get("machine"), frame.get("state")) for frame in waits],
                                  server.run_store)
        lines = [f"Not sent: {problem}." if problem else "", *discarded(server.run_store, row["id"], since),
                 f"{self.machine_id} waits for an answer in {', '.join(f'{name!r}' for name, _ in states) or 'a wait state'}."]
        lines += [f"{name}: {description}" for name, description in states if description]
        lines.append("It takes:")
        shared = False
        for name in names:
            spec = event_spec(events, next(frame.get("machine") for frame in waits if name in frame["accepts"]), name)
            data = f" (data: {json.dumps(spec['data'], ensure_ascii=False)[:300]})" if spec.get("data") else ""
            frames = [f"{frame.get('prefix', '')!r} in {frame.get('state')!r}" for frame in waits
                      if name in frame["accepts"]]
            shared = shared or len(frames) > 1
            where = f" (in frames {', '.join(frames)})" if len(frames) > 1 else ""
            lines.append(f"- {name}{': ' + spec['description'] if spec.get('description') else ''}{data}{where}")
        lines.append('Reply with the event\'s name, or with JSON {"event": "<name>", "data": ...} to send data along'
                     + ('; name the frame of an event several frames take: {"event": ..., "frame": "<frame>"}.'
                        if shared else '.'))
        question = "\n".join(line for line in lines if line)
        self._remember(session_id, text, question)
        await status.end(f"{self.machine_id} {row['id']}: waits for {', '.join(names)}"[:140])
        return {"type": "final", "summary": question, "run_id": row["id"],
                "waiting": {"states": [name for name, _ in states], "events": names}}

    def _reply(self, server: Any, row: dict[str, Any], text: str, user_id: Optional[str]) -> Optional[str]:
        """Send the event a reply names; why not, when it names none the run takes or the run refuses it."""
        frames = (row.get("view") or {}).get("frames") or []
        accepts = sorted({name for frame in frames for name in frame.get("accepts") or []})
        found = _event_of(text, accepts)
        if isinstance(found, str):
            return found
        name, data, frame = found
        if frame is None:  # to the one frame that waits for it: a parent's invoking state may take it too
            takers = [waiting.get("prefix", "") for waiting in frames if name in (waiting.get("accepts") or [])]
            frame = takers[0] if len(takers) == 1 else None
        try:
            answer = server.service.send_event(row["id"], name, data, frame, user_id=user_id)
        except Exception as exc:  # ServiceError: the run is gone, another user's, ...
            return str(exc)
        return None if answer.get("accepted") else str(answer.get("reason") or "the run did not take it")

    async def _answer(self, row: dict[str, Any], text: str, session_id: str, status: Any) -> dict[str, Any]:
        run_id, state = row["id"], row.get("final_state") or _root_state(row) or "-"
        if row["status"] == "succeeded":
            output = row.get("output")
            answer = json.dumps(output if isinstance(output, dict) else {"output": output}, ensure_ascii=False)
            self._remember(session_id, text, answer)
            await status.end(f"{self.machine_id} {run_id}: succeeded in {state}, {len(answer)} chars"[:140])
            promoted = {key: output[key] for key in self.promote if isinstance(output, dict) and key in output}
            return {"type": "final", "summary": answer, "run_id": run_id, **promoted}
        error = row.get("error") or {}
        if row["status"] == "cancelled":
            message = f"run {run_id} was cancelled in {state}"
            await status.error(f"{self.machine_id} {run_id}: cancelled in {state}"[:140])
            self._remember(session_id, text, message)
            return {"type": "cancelled", "reason": message, "run_id": run_id}
        if row["status"] == "interrupted":
            message = (f"{self.name}: run {run_id} was interrupted in {state}; send the same request again to "
                       "resume it")
            await status.error(f"{self.machine_id} {run_id}: interrupted in {state}"[:140])
            self._remember(session_id, text, message)
            return {"type": "error", "run_id": run_id, "message": message}
        detail = f"{error.get('type') or 'failed'}: {error.get('message') or ''}".strip()
        output = row.get("output")
        if output not in (None, "", {}, []):  # a failed final's own output says why (e.g. {reason: ...})
            detail += f" -- {json.dumps(output, ensure_ascii=False)[:500]}"
        message = f"{self.name}: run {run_id} failed in {state}: {detail}"
        await status.error(f"{self.machine_id} {run_id}: failed in {state}: {detail}"[:140])
        self._remember(session_id, text, message)
        return {"type": "error", "run_id": run_id, "message": message}

    # ------------------------------------------------------------ helpers
    async def _start(self, server: Any, params: dict[str, Any], run_key: str, request_id: str,
                     user_id: Optional[str], session_id: str, token: Any, entry: dict[str, Any]) -> str:
        """The run of this request: started, attached to, resumed, or the one that ended (its outcome is the answer
        again; start_run decides, also after another process's run we waited for ended meanwhile); wait out
        another process's live lease."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + ATTACH_PATIENCE
        while True:
            try:
                started = await server.service.start_run(self.machine_id, params=params, user_id=user_id,
                                                         run_key=run_key, run_id=f"{request_id}_sg{short_id(6)}",
                                                         caller_session=session_id, caller_request=request_id)
            except Exception as exc:  # ServiceError (unknown machine, invalid params, config, key of another user)
                takes = self._takes(server) if getattr(exc, "status", None) == 422 else ""  # the request's fault
                raise _Refused(f"the machine {self.machine_id} did not start: {exc}{takes}") from exc
            if started.get("attached") is not False:
                return str(started["run_id"])
            if token.is_cancelled or entry["cancel"].is_set() or loop.time() > deadline:
                raise _Refused(f"run {started['run_id']} of this request runs in {started.get('owner')}; "
                               "send the request there or again later")
            await asyncio.sleep(5.0)

    @staticmethod
    async def _settled(server: Any, run_id: str, stopped: Any) -> dict[str, Any]:
        """The run's row once it no longer runs (it waits, pauses or ended) -- or when the request stops."""
        while True:
            row = await server.run_manager.wait(run_id, timeout=1.0)
            if row["status"] != "running" or stopped():
                return row

    async def _tick(self, server: Any, run_id: str) -> tuple[Optional[dict[str, Any]], bool]:
        """At most a second of waiting for the run; then its row, and whether it really ended: a run that
        is live here ended when its task did -- a sweep that marked it interrupted meanwhile (the owner's
        loop stalled past its lease) is undone by its heartbeat and is not its end."""
        live = server.run_manager.live.get(run_id)
        if live is not None:
            try:
                await asyncio.wait_for(asyncio.shield(live.task), 1.0)
            except asyncio.TimeoutError:
                pass
        else:  # ended, or another process holds it: read the row, do not spin
            await asyncio.sleep(1.0)
        return server.run_store.get_run(run_id), live is None or live.task.done()

    def _params(self, text: str, server: Any = None) -> dict[str, Any]:
        if self.input_mode == "json":
            try:
                data = json.loads(text)
            except ValueError as exc:
                raise _Refused(f"the message must be a JSON object of params: {exc}{self._takes(server)}") from None
            if not isinstance(data, dict):
                raise _Refused(f"the message must be a JSON object of params, not {type(data).__name__}"
                               f"{self._takes(server)}")
            return {**self.fixed_params, **data}
        return {**self.fixed_params, self.task_param: text}

    def _takes(self, server: Any) -> str:
        """'; it takes: ...' -- the machine's params, what a caller has to send (empty when they cannot be read)."""
        try:
            tree = server.machines.load(self.machine_id)
            declared = tree.files[tree.root].spec.params
        except Exception:
            return ""
        given = set(self.fixed_params) | ({self.task_param} if self.input_mode == "text" else set())
        described = [f"{name} ({spec.type}{', required' if spec.required else ''}"
                     f"{', set by the agent' if name in given else ''})"
                     f"{' -- ' + spec.description if spec.description else ''}" for name, spec in declared.items()]
        return f"; it takes: {'; '.join(described)}" if described else "; it takes no params"

    def _stategraph(self) -> Any:
        """The StateGraphServer instance (its RunManager, so the panel sees and controls these runs)."""
        try:
            server = self.registry.get(self.stategraph_name) if self.registry is not None else None
        except KeyError:
            return None
        if server is None or not hasattr(server, "run_manager"):
            return None
        server.use_registry(self.registry)  # runs resolve their runner agent here
        return server

    def _user_id(self, session_id: str, request_id: str) -> Optional[str]:
        """The run's user: its registered request owner, else the session's stored user.

        The owner first, as Agent._run_denial and the tool user ask: the framework
        writes it. Where one is registered, the stored user is the same one when
        the run starts (Agent._foreign_session refuses another); asked first, the
        owner stays the run's user whatever the session's metadata says later:
        the metadata is state of the session id, shared by every run of it, and
        the registered owner is this run's.
        """
        owner = get_request_user(request_id, default=None)
        if owner:
            return owner
        metadata = self._session_tracker.get_session_metadata(session_id) or {}
        if metadata.get("user_id"):
            return str(metadata["user_id"])
        return get_request_user(request_id)

    async def _load_transcript(self, session_id: str, user_id: Optional[str]) -> Optional[str]:
        """A continue in a fresh process: the caller saves the tracker's list afterwards, which REPLACES the
        stored transcript -- load it first, or the create's exchange is lost. Answers why it could not be read."""
        service = getattr(self, "_session_service", None)
        if service is None or not user_id or self._session_tracker.get_session_messages(session_id):
            return None
        try:
            await service.load_and_restore_session(self, user_id, session_id)
        except Exception as exc:
            logger.warning("transcript of %s not loaded", session_id, exc_info=True)
            return f"{self.name}: session {session_id} could not be read ({type(exc).__name__}); nothing was run"
        return None

    async def _keep_question(self, session_id: str, text: str) -> None:
        """The turn as it begins, on disk before the machine runs -- as an agent's loop keeps its own
        (``_execute_llm_loop``). Told as a run it is looked for, and its session was first written by the caller
        after the outcome: until then, hours for a long machine, no such session could be opened or was listed.
        Only after the transcript is loaded -- the save replaces what is stored."""
        if not turn_runs.told(session_id) or not self._session_tracker.get_session_metadata(session_id):
            return  # nobody looks for it, or nobody opened the session: its caller keeps it
        messages = list(self._session_tracker.get_session_messages(session_id))
        await self._persist_conversation(session_id, messages + [ChatMessage(role="user", content=text)],
                                         to_disk=True, note="turn start")

    def _remember(self, session_id: str, text: str, answer: str) -> None:
        """The exchange in the session's transcript -- whatever the outcome: the caller saves the session only
        when it holds messages (an empty list saves nothing)."""
        try:
            messages = list(self._session_tracker.get_session_messages(session_id))
            last = messages[-1] if messages else None
            if last is None or last.role != "user" or last.content != text:  # else kept as the turn began
                messages.append(ChatMessage(role="user", content=text))
            messages.append(ChatMessage(role="assistant", content=answer))
            self._session_tracker.set_session_messages(session_id, messages)
        except Exception:  # bookkeeping must never fail the answer
            logger.debug("transcript of %s not recorded", session_id, exc_info=True)


class _Refused(Exception):
    """The request cannot run: its message is the error event's."""


def offered_servers(system_config: Any) -> dict[str, dict[str, Any]]:
    """The stategraph_machine type's offer (agent_system ``Runtime.declare``): per enabled stategraph instance, every
    machine whose file has an ``agent:`` block, as the ``plugins.servers`` entry that block stands for. A file that
    does not load offers nothing -- its validation says why (SG001, SG007); of two offers of one name the first
    counts (the second one's validation says it is taken)."""
    import re

    from agent_system.config.settings import _resolve_server_inheritance, get_tool_server_config

    from .model.loader import parse_yaml, to_plain, yaml_bounds
    from .model.spec import MachineSpec, agent_entry
    from .store import MachineStore, machine_dirs

    # cheap: most machine files have no agent: block -- the key quoted or after a BOM too; a flow document is read
    top_level_agent = re.compile(r"""^\ufeff?["']?agent["']?[ \t]*:""", re.M)

    servers = getattr(getattr(system_config, "plugins", None), "servers", None) or {}
    offered: dict[str, dict[str, Any]] = {}
    for instance in sorted(servers):
        try:
            if not servers[instance].enabled or _resolve_server_inheritance(instance, system_config)[0] != "stategraph":
                continue
            roots, _ = machine_dirs(get_tool_server_config(instance, system_config))
        except Exception:  # an entry that does not resolve: the runtime reports it
            continue
        for machine in MachineStore(roots, ()).list():
            if plugin_is_off(machine.path, servers):
                continue
            try:  # read as the loader reads it (YAML 1.2, duplicate keys refused), bounded before anything expands
                text = machine.path.read_text(encoding="utf-8")
                if not top_level_agent.search(text) and not text.lstrip("\ufeff \t\r\n").startswith("{"):
                    continue
                doc = parse_yaml(text)
                if not isinstance(doc, dict) or doc.get("agent") is None or doc.get("id") != machine.id \
                        or yaml_bounds(doc):
                    continue
                spec = MachineSpec.model_validate(to_plain(doc))
            except Exception:
                continue
            name, entry = agent_entry(spec, instance)
            offered.setdefault(name, entry)
    return offered


def plugin_is_off(path: Path, servers: dict[str, Any]) -> bool:
    """Whether a machine file lies in a plugin (``<plugin>/machines/...``) whose server of that name is off: its agent
    goes with the plugin, as the plugin's other agents do. A folder no server is named after decides nothing."""
    parts = path.parts
    folder = next((parts[at - 1] for at in range(len(parts) - 1, 0, -1) if parts[at] == "machines"), "")
    owner = servers.get(folder)
    return owner is not None and not owner.enabled


def config_problems(server_config: Any) -> list[str]:
    """What in a machine agent's own keys keeps it from running: the answer of its every request, and what the
    State Graph panel and the start's log say about it."""
    input_mode = str(getattr(server_config, "input", None) or "text")
    on_wait = str(getattr(server_config, "on_wait", None) or "block")
    params = getattr(server_config, "params", None)
    promote = getattr(server_config, "promote", None)
    problems = [
        "no machine configured (machine: <machine id>)" if not getattr(server_config, "machine", None) else "",
        f"input must be text or json, not {input_mode!r}" if input_mode not in ("text", "json") else "",
        f"on_wait must be ask or block, not {on_wait!r}" if on_wait not in ("ask", "block") else "",
        f"params must be a mapping, not {type(params).__name__}" if params is not None and not isinstance(params, dict)
        else "",
        f"promote must be a list of output keys, not {type(promote).__name__}"
        if promote is not None and not isinstance(promote, list) else ""]
    return [problem for problem in problems if problem]


#: A reply's event name, then its data: ``reject: {...}``, ``reject {...}``, the data on the next line.
_REPLY = re.compile(r"^(\S+?)(?::\s*|\s+|$)(.*)$", re.S)


def _event_of(text: str, accepts: list[str]) -> Union[tuple[str, Any, Optional[str]], str]:
    """``(name, data, frame)`` a reply sends -- ``{"event": name, "data": ..., "frame": ...}``, or the event's name
    with the data after it -- or why it names none the run takes now."""
    text = text.strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    frame = None
    if isinstance(parsed, dict) and isinstance(parsed.get("event"), str):
        name, data = parsed["event"], parsed.get("data")
        frame = parsed["frame"] if isinstance(parsed.get("frame"), str) else None
    else:
        found = _REPLY.match(text)
        name, rest = (found.group(1), found.group(2).strip()) if found else ("", "")
        try:
            data = json.loads(rest) if rest else None
        except ValueError:
            data = rest
    match = next((event for event in accepts if event.lower() == name.lower()), None)
    if match is None:
        return f"{name[:60]!r} is none of the events it takes now ({', '.join(accepts) or 'none'})"
    return match, data, frame


def _root_state(row: dict[str, Any]) -> Optional[str]:
    frames = (row.get("view") or {}).get("frames") or []
    return frames[0].get("state") if frames else None


__all__ = ["ATTACH_PATIENCE", "MachineAgent"]
