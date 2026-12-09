"""Tool scope of a run: the tools its calls may reach, narrower than the agent's allowlist.

A run may carry a scope (``Agent.run_events(tool_scope=...)``): a list of layers, each a list of tool patterns. A
call of the run's model runs only when every layer has a pattern that matches the tool -- so a layer added on top
(a follow-up that narrows further) can only take tools away. Patterns are the allowlist's
(``tool_matches_patterns``: ``server/tool``, ``server/*``, a wildcard on the full path or the bare name), and the
bare tool name besides. A pattern grants nothing: the allowlist stays the ceiling, and a tool it does not allow is
refused as before.

A refused call is answered like a call of a tool outside the allowlist, with the scope named; the model keeps seeing
every tool its allowlist gives (schemas are shared by every session of an agent, for the prompt cache). The scope
holds the run's own calls, whichever way they come: the model's tool loop (``ToolInvoker.execute_tool``),
``dispatch_tool_call`` (scripts, hooks) and a coding CLI as the model (plugins/llm_coding_cli), which is handed only
the tools the scope lets through.

It is the run's and no other's: a run it starts -- a sub-agent through a SAM (only where a pattern lets the SAM's tool
through), an agent or a machine called as a tool -- runs with its own allowlist. Every later run of the session must
be handed it again; nothing reads it from the session (a stategraph machine keeps an instance's in its metadata).
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

from ..tool_schema_builder import tool_matches_patterns

Scope = tuple[tuple[str, ...], ...]


def form_problem(scope: Any) -> Optional[str]:
    """What is wrong with *scope* as a run's tool scope (a list of layers, each a list of patterns), or None."""
    if not isinstance(scope, (list, tuple)) or not scope:
        return "tool_scope must be a non-empty list of layers, each a list of tool patterns"
    for layer in scope:
        if not isinstance(layer, (list, tuple)):
            return f"tool_scope: a layer is a list of tool patterns, not {type(layer).__name__}"
        for pattern in layer:
            if not isinstance(pattern, str) or not pattern.strip():
                return f"tool_scope: {pattern!r} is no tool pattern"
    return None


def scope_of(layers: Optional[Sequence[Sequence[str]]]) -> Optional[Scope]:
    """*layers* as a scope (tuples, so no caller can change the run's afterwards); None for none."""
    return tuple(tuple(layer) for layer in layers) if layers else None


def admits(scope: Optional[Scope], tool_name: str, server_name: Optional[str]) -> bool:
    """Whether every layer of *scope* has a pattern that matches *tool_name* (None: no scope, every tool)."""
    if scope is None:
        return True
    return all(any(pattern == tool_name or tool_matches_patterns(tool_name, server_name or "", [pattern])
                   for pattern in layer) for layer in scope)


def refusal(scope: Optional[Scope], tool_name: str, server_name: Optional[str]) -> Optional[str]:
    """Why *tool_name* may not run in this run, or None."""
    if admits(scope, tool_name, server_name):
        return None
    shown = " and ".join(f"[{', '.join(layer)}]" for layer in scope or ())
    return (f"{tool_name} is not callable in this run: the run is narrowed to the tools matching {shown}. "
            "Use one of those tools.")
