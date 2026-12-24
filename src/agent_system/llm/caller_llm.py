"""The LLM profile a run was switched to, as the sub-agents it starts see it.

A run can be put on another LLM than its agent's own (the API's llm_profile, --llm, /model, use_advanced_model). A
sub-agent runs its own configuration unless it asks for its caller's: ``agent_config.inherit_parent_llm``.

The profile travels in a ContextVar and not through the spawner, which any plugin can be. The loop runs each tool call
as a task whose context holds it (``context_for_tool``), so whatever the tool awaits, starts as a task or sends through
``asyncio.to_thread`` sees it. ``loop.run_in_executor`` and a bare ``threading.Thread`` copy no context and see nothing;
tools dispatched outside the loop (a hook, a command) see what the run around them was started with.

Set per tool task, never in the run itself: ``Agent.run_events`` is an async generator, and a value set there would
stay in the context of a caller that stops iterating, for the next sibling to inherit. Each run hands on its own
profile, None when it runs its own configuration, so a grandchild follows its parent and not a run above it. It does
not cross processes: a run woken in a new one starts without it.
"""
from __future__ import annotations

import contextvars
from typing import Optional

from ..core.request_context import run_value

#: A value of the run (run_value): a sub-agent a CLI the run started spawns through the MCP gateway sees it too.
_caller_profile: contextvars.ContextVar[Optional[str]] = run_value(contextvars.ContextVar(
    "caller_llm_profile", default=None))


def caller_llm_profile() -> Optional[str]:
    """The profile the calling run was switched to, or None."""
    return _caller_profile.get()


def context_for_tool(profile: Optional[str]) -> contextvars.Context:
    """A copy of the current context in which a tool call sees *profile*."""
    context = contextvars.copy_context()
    context.run(_caller_profile.set, profile)
    return context
