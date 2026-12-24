"""Session presence: which sessions run right now, and waking an idle one (docs/session_management.md,
"Session Presence").

A process holds a session by an OS lock on <sessions>/<user>/<session>.lock while the conversation is in its hands;
another one that wants it gets SessionBusy, as both would write the conversation. notify() is for input that waits for
a session: a held one reads it on its next step, one nobody holds is woken. A session whose last run its user stopped
is not woken; sub-agents' sessions never are.

From the bottom up: lockfile.py (the OS locks), process.py (whether a process still runs, how a woken run is started),
presence.py (SessionPresence: holds, markers, notify(), stop marks), wake.py (wake_session() for work that outlives its
turn). What the rest of the system uses is imported from here.
"""
from .presence import (
    STOPPED,
    SessionBusy,
    SessionPresence,
    forget_stop,
    note_stop,
    presence_for,
    remove_session_files,
    sessions_dir,
    set_local_waker,
    stop_noted,
    stopped_by_user,
)
from .process import (
    INPUT_WAITING,
    WAKE_DEPTH_ENV,
    WAKE_TASK,
    alive,
    spawn_wake,
    wake_command,
    wake_depth,
    wake_text,
    woken_at,
    woken_process,
)
from .wake import PRESENCE_OFF, process_ends_with_its_run, wake_blocked, wake_session

__all__ = [
    "INPUT_WAITING",
    "PRESENCE_OFF",
    "STOPPED",
    "SessionBusy",
    "SessionPresence",
    "WAKE_DEPTH_ENV",
    "WAKE_TASK",
    "wake_text",
    "alive",
    "forget_stop",
    "note_stop",
    "presence_for",
    "process_ends_with_its_run",
    "remove_session_files",
    "sessions_dir",
    "set_local_waker",
    "spawn_wake",
    "stop_noted",
    "stopped_by_user",
    "wake_blocked",
    "wake_command",
    "wake_depth",
    "wake_session",
    "woken_at",
    "woken_process",
]
