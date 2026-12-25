"""Tool scope of a run: the tools its calls may reach, narrower than the agent's allowlist.

A list of layers, each a list of tool patterns (``Agent.run_events(tool_scope=...)``): a tool runs only when every
layer has a pattern that matches it, so a layer added on top can only take tools away. It holds the run's own calls,
whichever way they come, and not those of a run it starts; every later run of the session must be handed it again.
Asked before the pre_tool_call hooks. The whole: docs/tool_execution.md, "Runs with fewer tools".
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

from ..tool_schema_builder import tool_matches_patterns, warn_about_capitals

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
    warn_about_capitals("tool_scope", (pattern for layer in scope or () for pattern in layer),
                        [(server_name or "", tool_name)])
    shown = " and ".join(f"[{', '.join(layer)}]" for layer in scope or ())
    return (f"{tool_name} is not callable in this run: the run is narrowed to the tools matching {shown}. "
            "Use one of those tools.")
