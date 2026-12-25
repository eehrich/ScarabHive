"""The sessions of every agent's tracker taken together: which run below which.

An agent called as a tool runs on a session of its own below its caller's (Agent.tool_session_id); its metadata names
the caller's session and agent as its parent. These queries walk that tree across every SessionTracker of the process,
whichever agent's tracker holds each level; a tracker answers for one agent's sessions only.
"""
from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from .session_tracking import SessionTracker


#: Every tracker of this process, one per agent.
_trackers: "weakref.WeakSet[SessionTracker]" = weakref.WeakSet()


#: The sets watch_appended_sessions hands out, each collecting the ids of the sessions a message is appended to.
_append_watches: list[set[str]] = []


def watch_appended_sessions() -> set[str]:
    """A set that collects the id of every session a message is appended to from now on, in any agent's tracker --
    beside its runs (append_to_session) or handed to a run of it (append_user_message) -- until
    unwatch_appended_sessions. For a request that puts back sessions it does not know yet: openai_api's turn, for
    the sessions of the agents its run calls as tools (a message the person appended there is theirs)."""
    seen: set[str] = set()
    _append_watches.append(seen)
    return seen


def unwatch_appended_sessions(seen: set[str]) -> None:
    _append_watches[:] = [other for other in _append_watches if other is not seen]


def session_chain(session_id: str) -> list[str]:
    """*session_id* and every session above it, nearest first: an agent called as a tool runs on one of its
    own below its caller's (Agent.tool_session_id; its metadata names the caller's as its parent), through
    every level, whichever agent's tracker holds each. The last one is where the chain started; just
    *session_id* for any other session (none for an empty id)."""
    chain: list[str] = []
    while session_id and session_id not in chain:
        chain.append(session_id)
        session_id = next((metadata["parent_session_id"] for tracker in list(_trackers)
                           for metadata in (tracker._session_metadata.get(session_id),)
                           if isinstance(metadata, dict) and metadata.get("parent_session_id")), None)
    return chain


def callers_session(session_id: str) -> str:
    """The session a session run below another belongs to (the top of its session_chain), through every
    level. Itself for any other session."""
    chain = session_chain(session_id)
    return chain[-1] if chain else session_id


def _children(session_id: str, agent_name: Optional[str]) -> list[tuple["SessionTracker", str]]:
    """The sessions run below *session_id* of *agent_name* -- the agents it called as tools: their metadata names
    that session and that agent as their parent (Agent._open_tool_session) -- with the tracker of each. The agent
    counts: another agent's run on the same session id has children of its own."""
    return [(tracker, child) for tracker in list(_trackers)
            for child, metadata in list(tracker._session_metadata.items())
            if isinstance(metadata, dict) and metadata.get("parent_session_id") == session_id
            and metadata.get("parent_agent") == agent_name]


def held_below(session_id: str, agent_name: Optional[str]) -> list[tuple["SessionTracker", str]]:
    """Every session run below *session_id* of *agent_name*, through every level, with the tracker that holds
    it: what goes with it (discard_session), and what openai_api's turn deletes or puts back with it."""
    below: list[tuple["SessionTracker", str]] = []
    for tracker, child in _children(session_id, agent_name):
        below.append((tracker, child))
        below.extend(held_below(child, tracker.agent_name))
    return below


def sessions_below(session_id: str, agent_name: Optional[str]) -> list[str]:
    """The ids of held_below."""
    return [child for _, child in held_below(session_id, agent_name)]


def a_run_has(session_id: str) -> bool:
    """Whether a run of this process has *session_id* right now, in whichever agent's tracker (run_has)."""
    return any(tracker.run_has(session_id) for tracker in list(_trackers))


def run_holding(session_id: str) -> Optional[str]:
    """The request that has the lock of *session_id* for a run, in whichever agent's tracker; None for none, or for
    a write no run makes. Unlike a_run_has also one whose run is not registered yet: an API turn and the sub-agent
    manager take the lock before their run starts."""
    return next((tracker._session_lock_owners[session_id] for tracker in list(_trackers)
                 if session_id in tracker._session_lock_owners and not tracker.held_by_a_writer(session_id)), None)


def writer_holding(session_id: str) -> Optional[SessionTracker]:
    """The tracker currently holding *session_id* for a non-run write (writer=True), or None."""
    return next((tracker for tracker in list(_trackers)
                 if session_id in tracker._session_lock_owners and tracker.held_by_a_writer(session_id)), None)


def _parent_held(metadata: dict) -> bool:
    """Whether the session a child session runs below is still in its agent's tracker."""
    parent, agent_name = metadata.get("parent_session_id"), metadata.get("parent_agent")
    return any(tracker.agent_name == agent_name and parent in tracker._session_metadata
               for tracker in list(_trackers))


def message_waits_for(request_id: str) -> bool:
    """Whether a message the person wrote into the active run ``request_id``
    waits for that run's next step, whichever agent runs it."""
    return bool(request_id) and any(tracker.has_appended(request_id) for tracker in list(_trackers))


def runs_above(call_request_id: str) -> list[str]:
    """The runs a tool call belongs to, nearest first: the call's own run (a call runs as ``<run>_<nnn>``,
    Agent.next_internal_tool_request_id), then every run above it by request-id ancestry -- ``<call>_sub_<id>``
    is a sub-agent's run started by that call. Empty for an id that is no call of a run."""
    run_id = call_request_id.rsplit("_", 1)[0] if "_" in call_request_id else call_request_id
    if run_id == call_request_id:
        return []
    parts = run_id.split("_")
    return [run_id] + ["_".join(parts[:end]) for end in range(len(parts) - 1, 0, -1)]


# Runs whose caller waits for them, by request id -> the id of the caller's tool call (Agent.run_events(pauses_for)).
_pausing: dict[str, str] = {}


def pauses_for_caller(request_id: str, call_request_id: str) -> None:
    """Record that the run ``request_id`` is waited for by the tool call ``call_request_id`` and pauses when
    the person writes above it (written_above follows these links up)."""
    _pausing[request_id] = call_request_id


def stops_pausing(request_id: str) -> None:
    """Forget pauses_for_caller for a run that ended."""
    _pausing.pop(request_id, None)


def written_above(call_request_id: Optional[str]) -> bool:
    """Whether the person wrote to the run of ``call_request_id``, or to a run its run is waited for by (and
    so on up), and the message waits for that run's next step (message_waits_for) -- whichever agent runs each.

    Only waiting links count: a run above that does not wait for this one (a background job, a machine's
    step, a script's sub-run) is not freed by stopping here, so a message to it gives no reason to stop."""
    seen: set[str] = set()
    while call_request_id:
        runs = runs_above(call_request_id)
        if not runs or runs[0] in seen:
            return False
        run = runs[0]
        if message_waits_for(run):
            return True
        seen.add(run)
        call_request_id = _pausing.get(run)
    return False
