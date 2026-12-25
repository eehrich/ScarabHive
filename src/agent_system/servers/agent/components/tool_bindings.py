"""Tool bindings of a run: parameters its tool calls are held to.

``{pattern: {parameter: value}}`` (``Agent.run_events(tool_bindings=...)``): every call of a tool a pattern matches
gets those values and may ask for no other. An external MCP tool a pattern matches does not run: nothing can be put
into its call. One function holds a call to them (``hold``), whichever way the call comes, and after the
pre_tool_call hooks, so no hook can change a bound value. Every later run of the session must be handed them again.
What they reach of the runs a bound run starts, and the whole: docs/tool_execution.md, "Runs with fewer tools".
"""
from __future__ import annotations

from typing import Any, Collection, Optional

from ..tool_schema_builder import tool_matches_patterns, warn_about_capitals
from .tool_call_contract import FRAMEWORK_REQUEST_ID_KEYS

Bindings = dict[str, dict[str, Any]]


def form_problem(bindings: Any) -> Optional[str]:
    """What is wrong with *bindings* as a run's bindings, or None. Values are JSON scalars; a key the framework
    owns (``_session_id``, request_id ...) cannot be bound -- the run's own values stand there."""
    if not isinstance(bindings, dict):
        return f"tool_bindings must be a mapping of tool pattern to parameters, not {type(bindings).__name__}"
    for pattern, values in bindings.items():
        if not isinstance(pattern, str) or not pattern:
            return f"tool_bindings: {pattern!r} is no tool pattern"
        if not isinstance(values, dict) or not values:
            return f"tool_bindings[{pattern!r}] must map parameters to values"
        for key, value in values.items():
            if not isinstance(key, str) or not key or key.startswith("_") or key in FRAMEWORK_REQUEST_ID_KEYS:
                return f"tool_bindings[{pattern!r}]: {key!r} cannot be bound"
            if not isinstance(value, (str, int, float, bool)):
                return f"tool_bindings[{pattern!r}][{key!r}] must be a string, number or boolean"
    return None


def inherited(own: Optional[Bindings]) -> tuple[Optional[Bindings], Optional[str]]:
    """The bindings of a run this run starts: this run's (the context's, set by code, never by a model) with *own*
    on top, or the problem -- *own* holding a parameter this run holds to another value. A pattern of both keeps
    the values of each; two patterns that meet on one tool with different values are refused at its call."""
    from ....core.request_context import current_tool_bindings

    merged = {pattern: dict(values) for pattern, values in (current_tool_bindings.get() or {}).items()}
    for pattern, values in (own or {}).items():
        held = merged.setdefault(pattern, {})
        for key, value in values.items():
            if key in held and held[key] != value:
                return None, (f"tool_bindings[{pattern!r}][{key!r}]: this run holds it to {held[key]!r}; a run it "
                              f"starts cannot have {value!r}")
            held[key] = value
    return merged or None, None


def values_for(bindings: Optional[Bindings], tool_name: str, server_name: Optional[str]) -> tuple[dict, Optional[str]]:
    """The values *tool_name* is held to (every matching pattern's, merged), and the conflict, if two patterns
    hold one parameter to different values."""
    values: dict[str, Any] = {}
    for pattern, bound in (bindings or {}).items():
        # The bare tool name too, which the allowlist reads as a server's: written that way (a gateway's `tools` are),
        # a binding would hold nothing. Matching more only binds more.
        if pattern != tool_name and not tool_matches_patterns(tool_name, server_name or "", [pattern]):
            warn_about_capitals("tool_bindings", [pattern], [(server_name or "", tool_name)])
            continue
        for key, value in bound.items():
            if key in values and values[key] != value:
                return values, (f"{tool_name} is not callable in this run: its tool bindings hold {key} to both "
                                f"{values[key]!r} and {value!r}")
            values[key] = value
    return values, None


def hold(bindings: Optional[Bindings], tool_name: str, server_name: Optional[str], params: dict[str, Any],
         declared: Optional[Collection[str]], hidden: Collection[str] = ()) -> tuple[dict[str, Any], Optional[str]]:
    """*params* with the bound values in, or the refusal the caller hands back instead of running the call.

    *declared* are the parameters the tool takes (None: unknown, an external tool). A bound tool that does not
    take a bound parameter is refused: it would ignore the value, and the binding would hold nothing. *hidden* are
    the ones it takes only from a binding (its server's ``bound_only_parameters``): their values go under
    ``_bound``, which no caller can set (drop_runtime_params)."""
    values, problem = values_for(bindings, tool_name, server_name)
    if problem or not values:
        return params, problem
    missing = sorted(key for key in values if key not in hidden and (declared is None or key not in declared))
    if missing:
        return params, (f"{tool_name} is not callable in this run: it does not take {', '.join(missing)}, which "
                        "this run's tool bindings fix")
    shown = {key: value for key, value in values.items() if key not in hidden}
    for key, value in shown.items():
        # A model fills optional parameters with '' or null: that asks for no value, and the bound one goes in.
        asked = params.get(key)
        blank = asked is None or (isinstance(asked, str) and not asked.strip())
        if not blank and asked != value:
            return params, (f"{key} is fixed to {value!r} for this run; this call asked for {asked!r}. "
                            f"Leave {key} out.")
    bound = {key: value for key, value in values.items() if key in hidden}
    return {**params, **shown, **({"_bound": bound} if bound else {})}, None


def without_bound(parameters: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """A tool's parameter schema without the bound ones: they are the run's, not the caller's to choose."""
    shown = dict(parameters)
    properties = {k: v for k, v in (parameters.get("properties") or {}).items() if k not in values}
    if "properties" in parameters:
        shown["properties"] = properties
    if isinstance(parameters.get("required"), list):
        shown["required"] = [k for k in parameters["required"] if k not in values]
    return shown
