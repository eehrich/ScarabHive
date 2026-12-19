"""One run while it executes: its journal and replay, its steps, events, semaphore slots, cost, status and end."""

from __future__ import annotations

from .run_events import RunEvents
from .run_replay import RunReplay


class RunContext(RunReplay, RunEvents):
    """What every frame of one run shares.

    Put together from RunState (state, cost, status, rows, slots, stopping), RunReplay (the journal
    and the step hooks) and RunEvents (events and frames)."""
