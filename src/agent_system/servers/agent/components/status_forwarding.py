"""
Status Event Forwarding for Agent Server

Simplified architecture: Direct synchronous handler without background task.
Events are pushed directly to the list by the StatusBus handler - no queue, no task, no race conditions.
The run events of runs started under this one are appended to the same list, as `sub_run`
envelopes, by relay_run_event (called from Agent.run_events).
"""
import asyncio
import json
import logging
import re
from collections import deque
from typing import Any, AsyncIterator, Callable, Deque, Dict, List, Optional, Set

from ....core.request_context import in_request_tree
from ....tools.status import status_bus, StatusHandler, StatusEvent
from ....utils.tree_hierarchy import parse_request_id_hierarchy

logger = logging.getLogger(__name__)

# Every forwarder that is streaming a run right now, for the run events of the runs
# started under it (see relay_run_event).
_live_forwarders: Set["StatusEventForwarder"] = set()

#: The status lines a step keeps for the session read back, at most; a line's text at most this long.
MAX_STEP_LINES = 200
MAX_LINE_CHARS = 300
#: The phases that end an operation: its line does not change after one.
_FINAL_PHASES = frozenset({"end", "error"})
#: The level of a request id that says "a run started under the one before it" (utils/tree_hierarchy.py: the
#: forms sub_agent_manager and a coding CLI's view give their runs).
_RUN_BELOW = re.compile(r"_(?:sub_cont|sub|async|minlen)_[0-9a-zA-Z]+(?=_|$)")
#: The runs under another whose status lines nothing else keeps, by run id: the run above keeps them with its step.
#: True once the run has ended: what it said is still in no message until the run above stamps its lines on one
#: (or ends), and a stream joined again until then sends it again (of_a_run_kept_nowhere).
_HOMELESS: Dict[str, bool] = {}


def lines_stay_with_the_caller(run_id: str, stay: bool = True) -> None:
    """Say that no session of its own keeps the status lines of the run ``run_id`` (a coding CLI answering as
    the model: one run per model call, kept nowhere), so the run it works under keeps them with its step
    (StatusEventForwarder.keep_line). ``stay=False`` once it has ended: no line of it is kept from then on."""
    if stay:
        _HOMELESS[run_id] = False
    elif run_id in _HOMELESS:
        _HOMELESS[run_id] = True


def _homeless_above(request_id: str) -> List[str]:
    """The runs kept nowhere that ``request_id`` is or is under."""
    return [kept for kept in list(_HOMELESS) if request_id == kept or request_id.startswith(f"{kept}_")]


def of_a_run_kept_nowhere(event: Any) -> bool:
    """Whether ``event``, one a run's stream sent, is of a run under it that no session keeps and that is still at
    work (``lines_stay_with_the_caller``): its tool calls (``sub_run``) and their status lines are in no message
    until the run is done, so a stream joined again after them has to send them again."""
    if not isinstance(event, dict) or not _HOMELESS:
        return False
    run_id = str(event.get("run_id") if event.get("type") == "sub_run" else event.get("request_id") or "")
    # its own calls, not a run started under it: that one keeps (and is shown from) its own session
    return any(not _RUN_BELOW.search(run_id, len(kept)) for kept in _homeless_above(run_id))

# Not relayed: status lines reach every ancestor over the status bus already, a
# sub_run envelope was relayed by the run that produced it, and a heartbeat only
# keeps ONE connection alive.
_NOT_RELAYED = frozenset({"status", "sub_run", "heartbeat"})


def relay_run_event(forwarder: "StatusEventForwarder", event: Dict[str, Any], agent_name: str) -> None:
    """Hand one event of a run to the runs streaming above it (the run's `forwarder.listeners`).

    A sub-agent's run is consumed by whoever started it (sub_agent_manager reads it
    for its activity line and its answer), so its thinking, its steps and its tool
    calls never reached the stream of the run the viewer watches -- only its status
    lines did, because those travel over the process-wide status bus. This is the
    same path for the rest: the prefix a sub-run's id carries is the one the status
    handler already filters by.

    Said by the run itself rather than by the plugin that started it, so it holds for
    whatever starts runs under a run, and at any depth. Who is above was settled when
    the run started (StatusEventForwarder.start_forwarding), so it still holds for the
    run's last events, which come after its forwarder has stopped.
    """
    if not forwarder.request_id or event.get("type") in _NOT_RELAYED:
        return
    listeners = [f for f in forwarder.listeners if f in _live_forwarders]
    if not listeners:
        return
    hierarchy = parse_request_id_hierarchy(forwarder.request_id)
    for listener in listeners:
        listener.add_sub_run_event(forwarder.request_id, hierarchy, agent_name, event)


def in_line_with_a_live_run(request_id: str) -> bool:
    """Whether `request_id` extends the id of a run streaming now by `_…`, or one extends it.

    Either way the two would be taken for a run and its sub-run: the status handler
    and the relay both go by that prefix. The server names sub-runs so; an id a
    caller chooses must stay out of line with every live run.
    """
    return any(_is_above(f, request_id) or f.request_id.startswith(f"{request_id}_")
               for f in _live_forwarders if f.request_id)


def attended_stream_of(request_id: str, grace: float = 0.0) -> Optional[str]:
    """The id of the run stream a person watches that a status line of
    ``request_id`` reaches now, or None when none does.

    A line reaches the stream of every run streaming now whose id is ``request_id``
    or a prefix of it at a ``_`` (DirectStatusHandler's rule): a sub-agent's lines
    reach the stream of the run that started it. That stream is watched when the
    client that started its run said so (``request_context.set_run_attended``). A
    run whose stream has ended reaches nobody any more -- an async sub-agent that
    outlives the run above it asks no one, whatever that run's client was -- and
    neither does a run that goes on as a job nobody has read for ``grace``
    seconds (the tab was closed; a reload reads it again within moments). A run
    streamed inline, with no job, is read for as long as it runs.
    """
    if not request_id:
        return None
    from ....core.request_context import run_is_attended
    from ....services.background_job_manager import get_background_job_manager
    for forwarder in list(_live_forwarders):
        run_id = forwarder.request_id
        if run_id and in_request_tree(request_id, run_id) and run_is_attended(run_id):
            unread = get_background_job_manager().unread_for(run_id)
            if unread is None or unread == 0.0 or unread < grace:
                return run_id
    return None


def run_is_live(request_id: str) -> bool:
    """Whether the run ``request_id`` streams now, or a run started under it
    does (an async sub-agent outlives the run that started it)."""
    if not request_id:
        return False
    return any(f.request_id and in_request_tree(f.request_id, request_id) for f in list(_live_forwarders))


def run_streams(request_id: str) -> bool:
    """Whether the run ``request_id`` ITSELF streams now -- unlike run_is_live,
    not counting runs whose ids merely extend it: a client may name its next
    run "job_002" after "job", and that one streaming says nothing about "job"."""
    return bool(request_id) and any(f.request_id == request_id for f in list(_live_forwarders))


#: How many of its own events a sub-agent's run keeps for a viewer who joins it (RunSaid), and for how long after
#: its end it is found.
SAID_KEPT = 2000
SAID_KEPT_AFTER_END_S = 60.0
_said: Dict[str, "RunSaid"] = {}


class RunSaid:
    """What a sub-agent's run has said on its own stream, for a viewer of its session to follow (api/event_routes).

    Such a run has no job of its own. While its caller's turn streams, its events reach that stream as boxes; once
    the caller has ended its turn -- it started the run with blocking=false and was to be woken -- nothing streamed
    them at all, and the sub-agent's session showed a run at work and nothing of it. Kept here as the run yields
    them, numbered like a job's events: a session load counts how many it has shown (session_live), a viewer reads
    on from there. Whose it is and where it works are kept with it: the trackers forget an ended run before its
    record goes.
    """

    def __init__(self, run_id: str, session_id: str = "", agent: str = "", user_id: Optional[str] = None) -> None:
        self.run_id = run_id
        self.session_id = session_id
        self.agent = agent
        self.user_id = user_id
        self.events: Deque[Dict[str, Any]] = deque(maxlen=SAID_KEPT)
        self.count = 0
        self.ended = False
        self._news = asyncio.Event()

    def add(self, event: Dict[str, Any]) -> None:
        self.events.append(event)
        self.count += 1
        self._tell()

    def end(self) -> None:
        """The run is over (its stream has closed, with or without its ``end``): readers stop once they have read it
        all, and it is forgotten a while later. A run whose caller stopped reading it before its ``end`` (the
        sub-agent manager stops at an ``error``) says it all the same: without it a viewer's stream would just
        close, which the chat reads as a lost connection."""
        if self.ended:
            return
        if not self.events or self.events[-1].get("type") != "end":
            self.add({"type": "end"})
        self.ended = True
        self._tell()
        try:
            asyncio.get_running_loop().call_later(
                SAID_KEPT_AFTER_END_S, lambda: _said.pop(self.run_id, None) if _said.get(self.run_id) is self else None)
        except RuntimeError:   # no loop: nobody can follow it anyway
            _said.pop(self.run_id, None)

    def _tell(self) -> None:
        news, self._news = self._news, asyncio.Event()
        news.set()

    def since(self, cursor: int) -> tuple[List[Dict[str, Any]], int]:
        """The events from number ``cursor`` on that are still kept, and the number after the last of them."""
        first = self.count - len(self.events)
        return list(self.events)[max(0, cursor - first):], self.count

    async def follow(self, cursor: int, keepalive: float) -> AsyncIterator[Optional[Dict[str, Any]]]:
        """Every event from number ``cursor`` on as the run says it, until it is over; None each ``keepalive``
        seconds without one."""
        while True:
            news = self._news
            events, cursor = self.since(cursor)
            for event in events:
                yield event
            if events:
                continue
            if self.ended:
                return
            try:
                await asyncio.wait_for(news.wait(), keepalive)
            except asyncio.TimeoutError:
                yield None


def run_said(run_id: str, session_id: str = "", agent: str = "", user_id: Optional[str] = None) -> Optional[RunSaid]:
    """The record of what the sub-agent's run ``run_id`` says, kept from its start (None for a run with no caller:
    its job keeps its events) -- in ``session_id``, by ``agent``, for ``user_id``."""
    if not parse_request_id_hierarchy(run_id).get("parent_id"):
        return None
    said = _said[run_id] = RunSaid(run_id, session_id, agent, user_id)
    return said


def said_by(run_id: Optional[str]) -> Optional[RunSaid]:
    """What the sub-agent's run ``run_id`` has said so far, while it runs and for a while after; None otherwise."""
    return _said.get(run_id) if run_id else None


#: How much of a dispatched call's arguments or result its status line keeps for the session read back, as JSON.
MAX_CALL_CHARS = 8000


def _kept(value: Any) -> Any:
    """``value`` as a status line keeps it: whole while short, else its JSON cut, saying how much is missing."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= MAX_CALL_CHARS:
        return value if isinstance(value, str) else json.loads(text)
    return f"{text[:MAX_CALL_CHARS]}\n… {len(text) - MAX_CALL_CHARS} more characters"


def report_dispatched_call(request_id: str, action: str, arguments: Any, result: Any) -> None:
    """What a call made in process (Agent.dispatch_tool_call: a script's call) was asked and answered, to the
    run it was made in, as ``dispatched_call`` -- the page shows it as it shows the model's own calls.

    Its status line reached the stream over the status bus, its arguments and result went nowhere: the line
    of a script's call opened nothing. Said after the call, as the loop says the model's, so the line is
    there to hang them on. Queued with the nearest run streaming now whose id ``request_id`` extends -- the
    one that keeps the call's line (keep_line); its stream relays them further up -- and kept on that line,
    cut to MAX_CALL_CHARS, for the session read back, where the call is in no message's tool_calls.
    """
    if not request_id:
        return
    forwarder = max((f for f in list(_live_forwarders) if f.request_id and in_request_tree(request_id, f.request_id)),
                    key=lambda f: len(f.request_id or ""), default=None)
    if forwarder is None:
        return
    # A type of its own, not tool_call/tool_result: those the run's readers count as the MODEL's calls
    # (result["calls"], an eval's tool_calls, a sub-agent's activity), and a script is one call of the model.
    forwarder.status_events_to_forward.append(
        {"type": "dispatched_call", "action": action, "params": arguments, "result": result, "request_id": request_id})
    forwarder.keep_call(request_id, {"arguments": _kept(arguments), "result": _kept(result)})


def _is_above(forwarder: "StatusEventForwarder", request_id: str) -> bool:
    """Whether `request_id` reads as a run started under the one `forwarder` streams."""
    return bool(forwarder.request_id) and request_id.startswith(f"{forwarder.request_id}_")


class DirectStatusHandler(StatusHandler):
    """Handler that directly appends events to a list (no queue, no task)."""
    
    def __init__(self, request_id: str, events_list: List[Dict[str, Any]],
                 keep: Optional[Callable[[Dict[str, Any]], None]] = None):
        self.request_id = request_id
        self.events_list = events_list
        self.keep = keep
    
    async def process(self, event: StatusEvent) -> None:
        """Directly append matching events to the list."""
        # Filter: only events for this request (exact match or prefix for sub-requests).
        # One that names no request is nobody's and is dropped: let through, it reached
        # every run's stream in the process, whoever that run belonged to.
        event_request_id = event.request_id
        if not event_request_id:
            return
        if self.request_id and not in_request_tree(event_request_id, self.request_id):
            return  # Not our event
        
        # Convert to SSE format and append directly
        status_sse_event = {
            "type": "status",
            "server": event.server,
            "request_id": event.request_id,
            "message": event.message,
            "phase": event.phase.value,
            "level": event.level,
            "timestamp": event.timestamp.isoformat(),
            "meta": event.meta or {},
            # The same tree SSEStatusHandler sends. Without it the page never learns
            # that one operation ran under another: a sub-agent's lines sat flat
            # between the parent's own, and the whole nesting half of the status
            # display (depth, connectors, collapsing a sub-tree) was inert, because
            # this is the handler the run's own stream goes through.
            "tree": {
                "parent_id": event.parent_id,
                "depth_level": event.depth_level,
                "child_count": event.child_count,
                "is_leaf": event.is_leaf,
            },
        }
        self.events_list.append(status_sse_event)
        if self.keep is not None:
            self.keep(status_sse_event)

class StatusEventForwarder:
    """Manages forwarding of status events to SSE streams.
    
    Simplified design: Uses a direct handler that synchronously appends to the events list.
    No background task, no queue, no race conditions.
    """

    def __init__(self):
        self.request_id: Optional[str] = None
        # The streams this run's events are relayed to, settled when it starts.
        self.listeners: List["StatusEventForwarder"] = []
        self.status_events_to_forward: List[Dict[str, Any]] = []
        self._handler: Optional[DirectStatusHandler] = None
        # run id -> that run's token-delta envelope still in the queue, the one the
        # next delta of the same call is folded into (see add_sub_run_event).
        self._open_deltas: Dict[str, Dict[str, Any]] = {}
        # The status lines of the run's steps as the session keeps them (keep_line): each
        # step's list by its number, the step under way (None before the first), and each
        # operation's line by its id while it may still change.
        self._lines: Dict[int, List[Dict[str, Any]]] = {}
        self._step: Optional[int] = None
        self._open_lines: Dict[str, Dict[str, Any]] = {}
        # the run's messages as last stamped: where a step's first line finds its message
        self._messages: Optional[List[Any]] = None

    def keep_line(self, event: Dict[str, Any]) -> None:
        """Keep a status line of this run's own work for the session read back.

        What a tool did and how it ended went out on the run's stream and nowhere else:
        a session opened again showed its calls without their outcome, and a model call
        that ran tools by itself (a coding CLI as the model) as if nothing had been
        called. Kept is the last line of each operation, with the step it began in
        (``stamp`` puts a step's lines on its message, ChatMessage.status_lines); an
        operation still going changes its line there. One that began before the run's
        first step is the run's own frame (its coordinator and worker lines) and no
        step's: read back, a row "step 3/30" still going.

        Not the lines of a run started under this one: that run keeps its own, in its
        own session -- one that streams now (an agent called as a tool, whose id is its
        call's), and one whose id says so (``_sub_``, ``_async_`` ...), streaming or
        not: a coding CLI's view lets go of its stream at once. Unless nothing else
        keeps them (``lines_stay_with_the_caller``).
        """
        request_id = event["request_id"]
        if any(f.request_id and _is_above(self, f.request_id) and in_request_tree(request_id, f.request_id)
               for f in _live_forwarders):
            return
        below = _RUN_BELOW.search(request_id, len(self.request_id or ""))
        if below is not None and _HOMELESS.get(request_id[:below.end()]) is not False:   # not kept nowhere and at work
            return
        said = {"message": str(event.get("message") or "")[:MAX_LINE_CHARS], "phase": event.get("phase"),
                "timestamp": event.get("timestamp")}
        line = self._open_lines.get(request_id)
        if line is None:
            lines = self._lines.setdefault(self._step, []) if self._step is not None else None
            if lines is not None and len(lines) >= MAX_STEP_LINES:
                return
            tree = event.get("tree") or {}
            # Whole before it is in the list, and only its values change afterwards: the session is saved from
            # another thread, which may be reading this very line.
            line = {"request_id": request_id, "server": event.get("server"),
                    "tree": {"parent_id": tree.get("parent_id"), "depth_level": tree.get("depth_level")}, **said}
            self._open_lines[request_id] = line
            if lines is not None:
                lines.append(line)
                if len(lines) == 1:
                    self.stamp(self._messages)      # the step's first line: its message holds none yet
        else:
            line.update(said)
        if event.get("phase") in _FINAL_PHASES:
            del self._open_lines[request_id]

    def keep_call(self, request_id: str, call: Dict[str, Any]) -> None:
        """Put what the call ``request_id`` was asked and answered on its kept line (report_dispatched_call).

        A new line in the old one's place rather than a key added to it: the session is saved from another
        thread, which may be reading the old one just now."""
        for lines in self._lines.values():
            for index, line in enumerate(lines):
                if line["request_id"] == request_id:
                    lines[index] = {**line, "call": call}
                    if self._open_lines.get(request_id) is line:
                        self._open_lines[request_id] = lines[index]
                    return

    def begin_step(self, step: int, messages: List[Any]) -> None:
        """The run goes on to step ``step`` (numbered as ChatMessage.step): the lines said from here on are that
        step's. ``messages``: the run's list as it stands, stamped first -- what the step before left there."""
        self.stamp(messages)
        self._step = step

    def stamp(self, messages: Optional[List[Any]]) -> None:
        """Put each step's lines on the message of that step as the run holds it NOW.

        Not given to a message once and for all: hooks hand the run copies of its messages -- a compaction
        rebuilds every one, a pre-LLM hook that changes the list gets a deep copy of it -- and a copy held the
        lines as they were at that moment: an operation still going never ended on it, and what the step's tools
        said after it was missing. So the lines stay here, by step, and are put on whatever message carries
        that step's number: when the step's message is made, when the next step begins, and before the run's
        last save. From the end back to where this run began: the message that opened it (it carries the run's
        id, ChatMessage.request_id; in a session older than that, the one a person typed) or a step numbered
        higher than the one after it -- what stands before is the run before this one, whose steps are numbered
        from one as well. A message that holds more lines than its step's (two messages merged into one) keeps
        them.
        """
        self._messages = messages
        after: Optional[int] = None
        for message in reversed(messages or []):
            role, step = getattr(message, "role", None), getattr(message, "step", None)
            if getattr(message, "request_id", None) or (role == "user" and not getattr(message, "injected_by", None)):
                break
            if role != "assistant" or not isinstance(step, int):
                continue
            if after is not None and step == after:
                continue    # the tool steps a coding CLI made, before its answer in the same step
            if after is not None and step > after:
                break
            after = step
            lines = self._lines.get(step)
            if lines and len(getattr(message, "status_lines", None) or ()) <= len(lines):
                message.status_lines = lines
                for line in lines:     # an ended run kept nowhere: what it said is in a message now
                    for kept in _homeless_above(line["request_id"]):
                        if _HOMELESS.get(kept):
                            del _HOMELESS[kept]

    async def start_forwarding(self, request_id: str) -> None:
        """Start forwarding status events for a specific request."""
        self.request_id = request_id
        self._lines, self._step, self._open_lines, self._messages = {}, None, {}, None
        # Above this run: the nearest run streaming now whose id it extends, and the
        # runs above that one. Settled now, not per event, because "above" is a
        # question of when as much as of ids: a stream begun later under an id this
        # one extends is another run -- a job queue dispatches a job again under its
        # old id while a sub-agent of the old run is still at work, and neither that
        # sub-agent nor anything it starts afterwards is the new run's.
        nearest = max((f for f in _live_forwarders if _is_above(f, request_id)),
                      key=lambda f: len(f.request_id or ""), default=None)
        self.listeners = [*nearest.listeners, nearest] if nearest else []
        self.status_events_to_forward.clear()
        self._open_deltas.clear()
        
        # Create and register direct handler
        self._handler = DirectStatusHandler(request_id, self.status_events_to_forward, keep=self.keep_line)
        status_bus.add_handler(self._handler)
        _live_forwarders.add(self)
        logger.debug("Request %s registered direct status handler", request_id)

    async def stop_forwarding(self) -> None:
        """Stop forwarding and cleanup."""
        _live_forwarders.discard(self)
        if self.request_id:    # the runs kept nowhere under this one: nobody joins its stream again
            for kept in [k for k in list(_HOMELESS) if k.startswith(f"{self.request_id}_")]:
                _HOMELESS.pop(kept, None)
        if self._handler:
            status_bus.remove_handler(self._handler)
            logger.debug("Request %s removed direct status handler", self.request_id)
            self._handler = None

    def add_sub_run_event(self, run_id: str, hierarchy: Dict[str, Any], agent_name: str,
                          event: Dict[str, Any]) -> None:
        """Queue one event of a run started under this one, wrapped as `sub_run`.

        `spawned_by` is the id the run hangs from (the parent in its id): the tool call
        that started it for a sub_agent_manager run (`<call>_sub_`, `_async_`,
        `_sub_cont_`), the caller's run for an agent called as a tool (whose run id is
        the call's own), the run it retries for a `_minlen_` retry. The page puts the
        run where it was started, not where its events happen to arrive: an async
        sub-agent's lines are delivered while the parent waits for it, steps later.

        Token streams are folded into the run's own delta still in the queue: three
        sub-agents reasoning at once would otherwise put one queued event per token
        into the stream. Per run, not "the last entry": sub-agents running side by side
        take turns token by token, and with a single last entry nothing would ever
        fold. A reasoning delta extends the previous one of the same call; an answer
        delta carries the whole answer so far, so the newest replaces the one before.
        Anything else the run says closes its delta, so nothing it says later is moved
        in front of what it said in between.
        """
        kind = event.get("type")
        open_delta = self._open_deltas.get(run_id)
        if (open_delta is not None and kind in ("reasoning_delta", "thinking_delta")
                and open_delta["event"].get("type") == kind
                and open_delta["event"].get("step") == event.get("step")):
            if kind == "reasoning_delta":
                open_delta["event"]["delta"] = (open_delta["event"].get("delta") or "") + (event.get("delta") or "")
            else:
                open_delta["event"] = dict(event)
            return
        copied = dict(event)
        if isinstance(copied.get("assistant"), dict):
            # Delivered to every reader, long after the run yielded it -- and the
            # run goes on using that dict (thinking_complete's is the one it keeps).
            copied["assistant"] = dict(copied["assistant"])
        envelope = {
            "type": "sub_run",
            "run_id": run_id,
            "spawned_by": hierarchy.get("parent_id"),
            "depth_level": hierarchy.get("depth", 0),
            "agent": agent_name,
            # A copy: the delta above is extended in place, and the dict the run
            # yielded is its consumer's.
            "event": copied,
        }
        self.status_events_to_forward.append(envelope)
        if kind in ("reasoning_delta", "thinking_delta"):
            self._open_deltas[run_id] = envelope
        else:
            self._open_deltas.pop(run_id, None)

    def get_pending_events(self) -> List[Dict[str, Any]]:
        """Get and clear all pending status events.
        
        This is now reliable - events are added synchronously by the handler
        during StatusBus.publish(), so they're immediately available.
        """
        events = self.status_events_to_forward.copy()
        self.status_events_to_forward.clear()
        self._open_deltas.clear()  # handed on: what follows is folded into nothing sent already
        return events

    async def drain_pending_events(self, max_wait_ms: float = 100) -> List[Dict[str, Any]]:
        """Drain all pending events.

        With the direct handler design, events are immediately available.
        This method is kept for API compatibility but simply returns get_pending_events().
        """
        # Small yield to let any in-flight publish() calls complete
        import asyncio
        await asyncio.sleep(0.001)
        return self.get_pending_events()