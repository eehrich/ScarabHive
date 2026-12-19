"""The runner's settings and the rules of a run's journal: formats, leases and polls, which failures a request tries anew."""
from __future__ import annotations

import re
from typing import Any

#: A run's journal format (its runs row, kept for its forks): 1 bound an explicit null param as the value, 2 as
#: no value (the default applies). The engine reads both: a run replays with the binding it started with.
JOURNAL_FORMAT = 2
READABLE_FORMATS = (1, 2)


def null_params_kept(row: dict[str, Any]) -> bool:
    """Whether the run binds an explicit null param as the value (journal format 1; a row without one predates it)."""
    return int(row.get("journal_format") or 1) == 1


LEASE_SECONDS = 60
#: The lease says the PROCESS lives, so it is renewed from a thread of its own: a call that holds the event loop
#: (synchronous work of minutes -- a caller's long passes) must not lose its run to another process.
HEARTBEAT_SECONDS = 20
#: How often the owner of live runs takes the control requests of other processes (RunStore.request_control).
CONTROL_POLL_SECONDS = 1.0
#: How often a run waiting for a semaphore slot looks again (FEAT-2): its holders may be runs of other processes.
SLOT_POLL_SECONDS = 1.0
#: How long an interrupted holder keeps its semaphore slot (the instance's semaphore_hold_seconds overrides it):
#: a restart resumes it within that time and it goes on with its slot; after it the slot is free for others.
SEMAPHORE_HOLD_SECONDS = 300.0
#: The control actions another process may ask the owner for: no arguments to check against the owner's machine.
REMOTE_CONTROLS = ("pause", "continue", "step", "terminate")
#: Pauses between the tries of a run's end write: the view may fail to store, the end must not (§5.7).
END_WRITE_DELAYS = (0.5, 1.0, 2.0, 4.0, 8.0)
#: the runs whose param defaults describe() keeps read (a panel polls one run: each poll would parse its definition)
DEFAULTS_KEPT = 256
_STEP = re.compile(r"s(\d+)")
#: A frame's keys without a step of their own: its resources (``r.<name>``) and its end (``end.<reason>...``).
#: A submachine frame below one of them still counts its steps.
_STEPLESS = ("r.", "end.")
NO_MOCK = object()
#: Error types of a failed run that the same request again (its ``run_key``) tries anew instead of getting the
#: failure again -- failures the machine did not cause: an attempt's own deadline (``timeout``), the two kinds that
#: end at a provider -- an agent's run and a decision model's call: a transport or provider error reaches the engine
#: only as their failure (an agent reports it as text), so every failure of theirs counts --, the engine itself
#: (``internal``: e.g. one "database is locked" on a journal write) and a replay that went another way (``diverged``: only a resume or fork replays). Not the run's own ``timed_out``: a
#: new run would spend the same budget. Not ``schema_invalid``, ``parse_failed`` or ``tool_failed``: the answer had
#: its feedback rounds, and a tool's error answers the same inputs the same way. Not ``interrupted`` either: a
#: non-idempotent activity a crash cut off is not started twice, and a new run would start every finished one again
#: -- the machine's error transition reconciles it, or the caller takes a new key. Every other failure is the
#: machine's answer.
TRANSIENT_ERRORS = frozenset({"timeout", "agent_failed", "decision_failed", "internal", "diverged"})


def failed_transiently(error: Any) -> bool:
    """Whether a failed run's error, or one of its unhandled causes, is transient (``TRANSIENT_ERRORS``)."""
    for _ in range(50):
        if not isinstance(error, dict):
            return False
        if error.get("type") in TRANSIENT_ERRORS:
            return True
        error = error.get("cause")
    return False
