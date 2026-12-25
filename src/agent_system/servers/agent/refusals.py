"""The refusals a run, or a call of an agent as a tool, answers with: their ``error_type``s.

Callers compare them to tell a refusal from a run that failed. A module of its own so that the mixins that answer with
them need not import each other.
"""
from __future__ import annotations

from typing import Any

#: Another request of this process holds the session's lock.
SESSION_LOCKED = "session_locked"
#: The caller may not run this agent (metadata.min_role).
AGENT_ROLE_GATE = "agent_role_gate"
#: The session is held for another user (_foreign_session).
FOREIGN_SESSION = "foreign_session"
#: The refusals a run ends with before it has started. Its caller must not save the session after one: what the
#: tracker holds is the live state of the run that has it.
REFUSED_BEFORE_THE_RUN = frozenset({SESSION_LOCKED, AGENT_ROLE_GATE, FOREIGN_SESSION})
#: An agent called as a tool runs above the call already, directly or through other agents called as tools
#: (Agent._open_tool_session). Across a sub-agent manager or a stategraph run it is not recognized; there the
#: sub-agent nesting budget ends such a circle. This and the next are answers of a tool call, not events of a run:
#: no session was opened.
RECURSIVE_CALL = "recursive_call"
#: The session for a call of an agent as a tool could not be stored with the caller's sub-agent budget
#: (Agent._file_tool_session). Run without it, a manager below would count from its own maximum again.
TOOL_SESSION_UNAVAILABLE = "tool_session_unavailable"


def refused_before_the_run(event: dict[str, Any]) -> bool:
    """Whether *event* says that a run was refused before it started."""
    return event.get("type") == "error" and event.get("error_type") in REFUSED_BEFORE_THE_RUN
