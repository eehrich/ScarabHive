"""The built-in activity kinds: agent, tool, decide, call, emit, callback, acquire, release, machine, parallel, map.

Importing this module registers them: ``agent`` (agent, tool), ``decide``, ``calls`` (call, emit, callback),
``semaphores`` (acquire, release), ``fanout`` (machine, parallel, map). What they share is in ``support``.
"""

from __future__ import annotations

from . import agent, calls, decide, fanout, semaphores  # noqa: F401  -- each registers its kinds

__all__: list[str] = []
