"""The two tool hooks that record file changes, and the rewinder the chat asks.

``record_before_change`` (pre_tool_call) runs for every call of an agent that
switched it on. A call whose writes can be named (``targets.plan_for``) gets
the state of each path it is about to change recorded -- once per turn and
path, so a file edited twenty times in one turn costs one copy, and a file
nobody touches costs nothing. A call that changes files without naming them
(a shell command, a coding CLI) gets the directories of the agent's file tools
looked at before and after it instead (``snapshot``), and what differs is
recorded the same way; over the limits it is counted. ``record_after_change``
(post_tool_call) then records what the call left: that is how a rewind later
tells the agent's own change from one made outside it since.

A sub-agent's changes belong to the turn that started it: a run whose request
id extends one this plugin has seen (``<run>_003_sub_x``, the scheme tool
approvals use too) records into the session and turn of that run -- provided
its agent has the hooks on as well.

The rewinder (``agent_system.file_rewind``) serves /undo files, /rewind and
their endpoints. Every surface passes the conversation as it holds it; the
record is placed in it by ``turns.position``."""

from __future__ import annotations

from .rewinding import Rewinding


class FileCheckpointsPlugin(Rewinding):
    """Records what the agent changes on disk, and puts it back on request.

    One chain of layers: base.py (config, store, locks, retention), runs.py (which run a
    call belongs to), recording.py (the two hooks), listing.py, rewinding.py; the rewind
    plan and its texts are in rewind_plan.py.
    """
