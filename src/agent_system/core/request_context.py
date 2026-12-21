"""Request -> user ownership mapping (process-wide).

Single owner of the ``request_id -> user_id`` map used for:

- **Status-stream authorization**: the app layer registers ownership when a
  request starts (``/run``, ``/events``) and releases it when the request
  completes, so status streams can be restricted to the owning user.
- **Session metadata**: the agent server resolves the user for a request when
  creating session metadata (needed by sub-agents and multi-user tools).
- **Sub-agent propagation**: tool execution and the sub_agent_manager plugin
  register sub-request ids under the parent's user.

Lives in ``core`` so that BOTH the app layer and the agent/server layer can
use it without upward imports (``servers/agent`` previously imported
``agent_system.app`` at use-site to break the resulting import cycle).
``app.py`` re-exports the dict as ``_request_user_map`` for existing importers.
"""
from __future__ import annotations

from contextvars import Context, ContextVar, copy_context
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

_RUN_VALUES: list[ContextVar] = []


def run_value(var: ContextVar) -> ContextVar:
    """Mark ``var`` as a value of the run this code runs in (its user, its wake depth, the LLM profile it was switched
    to): a call made for the run from outside its context -- a tool a CLI the run started calls through the MCP gateway
    -- is made with what the run holds (run_values, run_context). A module marks its own var where it defines it, and
    nothing that carries a run's values has to know it; a value of one call (its status scope) is not one."""
    _RUN_VALUES.append(var)
    return var


def run_values() -> tuple[tuple[ContextVar, Any], ...]:
    """What the run this code runs in holds, of every var marked run_value."""
    return tuple((var, var.get()) for var in _RUN_VALUES)


def run_context(values: Iterable[tuple[ContextVar, Any]]) -> Context:
    """A copy of the current context holding ``values`` (run_values, the later of two for one var)."""
    context = copy_context()
    for var, value in values:
        context.run(var.set, value)
    return context


#: The user of the run this code runs in: set where a run begins, next to
#: current_request_id (Agent, a stategraph run). A call that reaches the hooks
#: without an agent -- a decision, TTS -- reads its owner here first
#: (llm/hook_notify.py): its run's id may be one nobody registered (a
#: stategraph run's own id).
current_run_user: ContextVar[Optional[str]] = run_value(ContextVar("current_run_user", default=None))
#: The session of the agent run this code runs in, set and reset beside
#: current_run_user. A model call that is not an API request but a run of its
#: own (a coding CLI as an LLM, plugins/llm_coding_cli) hands it to that run:
#: the tools the run calls belong to the agent's session, as the agent's own
#: calls do. None outside an agent run.
current_run_session: ContextVar[Optional[str]] = run_value(ContextVar("current_run_session", default=None))
#: The agent of that run, set and reset beside current_run_session: such a model call hands the session's
#: template vars (a record's id) on to the tools its run calls through the gateway (plugins/coding_cli).
#: Not a value of the run (run_value): a call through the gateway is dispatched by the grant's runner, which need not be
#: this agent -- what reads it there would take this agent's tools for the runner's.
current_run_agent: ContextVar[Optional[Any]] = ContextVar("current_run_agent", default=None)
#: The tool bindings of the agent run this code runs in ({tool pattern: {parameter: value}},
#: servers/agent/components/tool_bindings.py), set and reset beside current_run_session -- None for a run
#: without, so a sub-agent's run never takes over its caller's. The run's tool calls are held to them, and so
#: are those of a model call that is a run of its own (llm_coding_cli hands them on).
current_tool_bindings: ContextVar[Optional[dict]] = run_value(ContextVar("current_tool_bindings", default=None))


class OutsideContent:
    """The tools whose outside content a run has read (servers/agent/components/data_notice.py): what it writes
    to a store a later run is given (OKF, memory) is marked as written after that. A sub-agent's run started
    from inside it counts for it too -- what the sub-agent read comes back in its answer -- and what its caller
    had read counts for the sub-agent's writes: its task was written from it (outside_content_read)."""

    def __init__(self, caller: Optional["OutsideContent"] = None):
        self.sources: set[str] = set()
        #: Reads counted so far, and the count at each source's latest read: what a call read while it ran is
        #: told apart by it -- a source read again too, which the names alone hide (data_notice.model_copy).
        self.reads = 0
        self.read_at: dict[str, int] = {}
        self._caller = caller

    def add(self, source: str) -> None:
        run: Optional[OutsideContent] = self
        while run is not None:
            run.sources.add(source)
            run.reads += 1
            run.read_at[source] = run.reads
            run = run._caller


#: That of the agent run this code runs in, set and reset beside current_tool_bindings (Agent.run_events, seeded
#: from the history it carries); None outside a run.
current_outside_content: ContextVar[Optional[OutsideContent]] = run_value(
    ContextVar("current_outside_content", default=None))


def outside_content_read() -> frozenset[str]:
    """The tools whose outside content the run this code runs in has read, or the runs that started it had; none
    outside a run."""
    found: set[str] = set()
    run = current_outside_content.get()
    while run is not None:
        found |= run.sources
        run = run._caller
    return frozenset(found)
#: The tool scope of that run (layers of tool patterns, servers/agent/components/tool_scope.py), set and reset
#: beside current_tool_bindings -- None for a run without: its calls reach every tool its allowlist gives.
current_tool_scope: ContextVar[Optional[tuple]] = run_value(ContextVar("current_tool_scope", default=None))
#: Skills that run has on top of its agent's configured ``always`` ones (names), set and reset beside it -- None
#: for a run without. The system prompt of each of its model calls appends them (prompt_strategies).
current_run_skills: ContextVar[Optional[tuple]] = run_value(ContextVar("current_run_skills", default=None))
#: The tool call whose caller waits for this run (a blocking sub-agent's: its caller's call id), set and reset
#: beside current_tool_scope -- None for a run nobody waits on. The run pauses at its next step once the person
#: wrote to a run above that call (session_tree.written_above): the caller is free to read it. Not a value of the
#: run (run_value): a run it starts is waited on by it, not by this caller.
current_run_pauses_for: ContextVar[Optional[str]] = ContextVar("current_run_pauses_for", default=None)
#: Set in the context of one model call of the agent loop only (llm_call._polled_call): takes the tool steps a
#: model that is a run of its own (a coding CLI) made during the call, as history messages, into the run's
#: history -- before its answer, whatever way the call ends. Not a value of the run (run_value): a call the run's
#: tools or hooks make is no model call of this run. Answers whether the history took them.
current_model_steps: ContextVar[Optional[Callable[[list], bool]]] = ContextVar("current_model_steps", default=None)


@dataclass(frozen=True)
class ExternalCall:
    """The call of an external (MCP) tool this code runs in -- what a server's question to the person
    (MCP elicitation, plugins/mcp_client/elicitation.py) needs to reach them: the external call's params
    carry none of it, they leave the process."""

    #: The id the tool call runs under (its cancellation id): whose run the
    #: question belongs to, and whether anybody reads it.
    request_id: str
    session_id: str
    user_id: str
    agent_name: str
    #: The call's cancellation token.
    token: Any


#: Set by the agent's tool invocation around an external tool call; None outside one.
current_external_call: ContextVar[Optional[ExternalCall]] = ContextVar("current_external_call", default=None)

# The shared map. Mutating module-level state is intentional here: the map is
# process-wide by design (one HTTP request may be served by app code, agent
# code and plugins, all needing the same view).
request_user_map: dict[str, str] = {}

# FIFO backstop against unbounded growth: tool calls and sub-agents register
# SUFFIXED ids (``<parent>_001``, ``<parent>_sub_...``) under the parent's
# user, and not every such id reaches a teardown path. The app layer releases
# whole trees on request completion (release_request_user_tree); this cap only
# catches ids whose parent never completes cleanly. Insertion order == dict
# order, so the oldest (= longest-finished) entries are evicted first. An
# evicted-but-still-active id degrades to the "anonymous" default on lookup.
_MAX_ENTRIES = 10000


def register_request_user(request_id: str, user_id: str) -> None:
    """Register (or overwrite) the owning user for a request id."""
    if request_id not in request_user_map and len(request_user_map) >= _MAX_ENTRIES:
        # the oldest entry -- but not one a run at work keeps: a long run is among the oldest by nature. A kept one
        # met at the front goes to the back, out of the next eviction's way (a scan from the front on every call
        # cost 25 ms with a full map and 30 runs at work); all of them kept, the oldest goes after all.
        for _ in range(len(request_user_map)):
            oldest = next(iter(request_user_map))
            if not any(in_request_tree(oldest, run) for run in _at_work):
                break
            request_user_map[oldest] = request_user_map.pop(oldest)
        request_user_map.pop(next(iter(request_user_map)), None)
    request_user_map[request_id] = user_id


def get_request_user(request_id: str, default: str = "anonymous") -> str:
    """Resolve the owning user for a request id (``default`` if unknown)."""
    return request_user_map.get(request_id, default)


def release_request_user(request_id: str) -> None:
    """Remove a single request id from the map (idempotent)."""
    request_user_map.pop(request_id, None)


def in_request_tree(request_id: str, root: str) -> bool:
    """Whether ``request_id`` is ``root`` or an id derived from it (``<root>_...``):
    tool calls, sub-agents and agent-as-tool runs carry their run's id as a prefix
    at a ``_``. An empty root has no tree."""
    return bool(root) and (request_id == root or request_id.startswith(root + "_"))


#: Runs at work in this process, by request id (an agent's active request: run_at_work / run_done). A run may
#: outlive the request that started it -- a background sub-agent works on after its caller's turn has ended --
#: and keeps its owner meanwhile: a tree's release leaves it and what lies below it, and it lets go of them as it
#: ends. Counted: one id at work in two places is at work until both are done.
_at_work: dict[str, int] = {}
#: Runs whose entries a tree's release left because they were at work: released when they end.
_left_at_work: set[str] = set()


def run_at_work(request_id: str) -> None:
    """A run of ``request_id`` begins: its owner stays known until it ends (run_done)."""
    if request_id:
        _at_work[request_id] = _at_work.get(request_id, 0) + 1


def run_done(request_id: str) -> None:
    """A run of ``request_id`` ends: what a tree's release left for it goes now."""
    if not request_id or request_id not in _at_work:
        return
    _at_work[request_id] -= 1
    if _at_work[request_id] > 0:
        return
    del _at_work[request_id]
    if request_id in _left_at_work:
        _left_at_work.discard(request_id)
        release_request_user_tree(request_id)


def release_request_user_tree(request_id: str) -> None:
    """Remove a request id AND all ids derived from it (``<id>_...``) -- but not
    a run below it that is still at work, nor what lies below that run: it
    keeps its owner and releases its own tree as it ends (run_done).

    Tool execution suffixes ids per tool call and sub-agent spawns derive
    their ids from the parent — releasing only the top-level id would leak
    one entry per tool call / sub-agent for the process lifetime. Called by
    the app layer at request teardown.
    """
    working = [run for run in _at_work if run != request_id and in_request_tree(run, request_id)]
    _left_at_work.update(working)
    for rid in [k for k in request_user_map if in_request_tree(k, request_id)]:
        if not any(in_request_tree(rid, run) for run in working):
            request_user_map.pop(rid, None)


#: Runs whose client shows a person what the run asks while it runs, and lets
#: that person answer: the web chat says so when it starts a run (``attended``
#: on POST /events and on /run with files), the API for a turn it wakes, which
#: the chat follows like any run (api/woken_runs.py), and ``agent-cli chat`` for a turn
#: whose status and typed lines it shows (cli_utils/chat/turn.py ``_execute_turn``).
#: Nothing else is: the openai_api plugin, agent-run, a one-shot agent-cli, a
#: run woken in a process of its own (--woken) and a job queue's dispatches read
#: the stream as programs. A hook that would ask a person (tool_approval) asks
#: only under such a run, see ``status_forwarding.attended_stream_of``. Insertion-ordered
#: and capped like the user map; a start sets the entry either way, so an id
#: a client reuses never inherits an old run's answer.
_attended_runs: dict[str, None] = {}


def set_run_attended(request_id: str, attended: bool) -> None:
    """Record whether the client that starts the run ``request_id`` shows its
    questions to a person."""
    _attended_runs.pop(request_id, None)
    if not attended:
        return
    if len(_attended_runs) >= _MAX_ENTRIES:
        _attended_runs.pop(next(iter(_attended_runs)), None)
    _attended_runs[request_id] = None


def run_is_attended(request_id: str) -> bool:
    """Whether the run ``request_id`` itself was started as attended (its
    sub-runs are not looked up here -- they have ids of their own)."""
    return bool(request_id) and request_id in _attended_runs


def release_run_attended(request_id: str) -> None:
    """Forget the mark of a run that ended (idempotent)."""
    _attended_runs.pop(request_id, None)
