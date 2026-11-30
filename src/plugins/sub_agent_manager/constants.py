"""Constants and sentinel values for the sub_agent_manager server."""

from __future__ import annotations

#: An aborted run comes back as TEXT ("Error: ..."/"Cancelled: ..."), while
#: `status` said "completed" regardless -- so a failed reviewer read like a
#: clean result, and every consumer had to re-derive the truth from the prefix.
#: The outcome now travels in its OWN field, next to the lifecycle status.
#:
#: Deliberately not in `status` itself, though that is where it belongs: the
#: caller (agent_caller._invoke) raises the moment `status` names a failure,
#: and it raises BEFORE the transport-failure counter runs -- the counter that
#: tells a run which survived thirty network errors from a clean one. Moving
#: the verdict into `status` would silently switch that guard off. Counting
#: comes before judging; until the caller counts first, the verdict lives here
#: and `status` keeps meaning "the run is over".
_ABORT_STATUS = (("Error:", "error"), ("Cancelled:", "cancelled"))

#: An aborted outcome as the job status it gives and the status it stores on the instance --
#: the same word in both, and in the background and the blocking way alike.
_ABORTED_AS = {"error": "failed", "cancelled": "cancelled"}

#: What a run's ``opening`` holds before its run is prepared: nothing of its session to let go of
#: (_let_go_after_abort) -- last_opened itself may be None.
_NOT_PREPARED = object()

#: How many instance ids a 'not found' names -- the most recently used ones.
HINT_IDS = 30

#: The longest a `wait` waits between two looks at a sub-agent this process has no job for --
#: reached by doubling from half a second. Each of those looks reads the parent's session file
#: (see `_handle_wait`), so the cadence of the cheap turn would be paid in disk here.
WAIT_DB_POLL_MAX = 8.0

#: How long this process keeps a background job's ending after the job ended, when nobody takes
#: it: no poll, no wait, no woken caller, no continue or delete -- a caller that polls much later,
#: or a throwaway turn that never comes back. Kept for good, each held its whole result for the
#: life of the API process. A STORED ending goes after this: a poll then answers from the
#: sub-session's stored state, as after a restart.
FINISHED_JOB_RETENTION_SECONDS = 3600.0

#: An ending that could not be stored is the only answer there is, so it stays much longer --
#: but not for good: a parent deleted while its job ran is the usual reason a write fails, and
#: then no caller can read the entry at all (poll and wait answer only the parent).
UNSTORED_JOB_RETENTION_SECONDS = 86400.0
