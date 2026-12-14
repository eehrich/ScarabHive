"""Eager-budget selection and on-demand schema lookup for agy MCP gateway tools.

Antigravity (agy) enforces a global eager-tool schema budget of ~58-60 KB across all MCP servers
(measured 2026-12-14 on agy 1.5.27: 57,000 B and 58,784 B kept every tool eager; 60,000-62,639 B
silently dropped the largest schemas into lazy mode, hiding their parameter/enum declarations from
the model). There is no per-tool cap (a single 5,200 B schema loads eager cleanly).

When an agent's gateway tools fit within ``AGY_EAGER_BUDGET_BYTES`` nothing changes: every tool
stays eager and no extra tool is added. When they exceed the budget, ``select_eager`` keeps the
largest, most complex tools eager first (the exact opposite of agy's silent drop) and moves only
the smallest, simplest tools into controlled lazy loading -- accompanied by compact 1-line
parameter/enum signatures in ``agy_note`` and a run-scoped ``describe_tool`` local tool on the
gateway for fetching full, unshortened documentation on demand.
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from plugins.mcp_gateway.grants import LocalTool

#: Default bare MCP tool name exposed on the run's gateway grant when tools are deferred.
TOOL_NAME = "describe_tool"
#: Fallback bare tool name if the run's other gateway tools already contain TOOL_NAME.
TOOL_FALLBACK_NAME = "coding_cli_describe_tool"
#: Conservative global eager-schema byte cap for agy (measured 2026-12-14 on agy 1.5.27:
#: 57,000 B and 58,784 B passed; >60,000 B silently evicted the largest tools).
AGY_EAGER_BUDGET_BYTES = 54_000
#: Reserved bytes for always-eager local tools (describe_tool, coding_cli_transcript, read_task_part).
LOCAL_TOOL_RESERVE_BYTES = 2_400
#: Maximum UTF-8 byte length of a serialized ``describe_tool`` response:
#: agy truncates any MCP tool result over ~10k characters to head and tail.
RESULT_BYTES = 9_000
#: Maximum enum values shown inline in a compact 1-line signature.
_MAX_INLINE_ENUMS = 12


def schema_size(name: str, description: str, parameters: Mapping[str, Any]) -> int:
    """UTF-8 byte length of a tool schema as agy serializes it in ``mcp/<server>/<name>.json``."""
    payload = {"name": name, "description": description, "parameters": parameters}
    return len(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8"))


def pick_tool_name(existing: Sequence[str]) -> str:
    """Pick a bare MCP tool name for schema lookup that does not collide with the run's other tools."""
    taken = set(existing)
    return TOOL_FALLBACK_NAME if TOOL_NAME in taken else TOOL_NAME


def select_eager(
    schemas: Mapping[str, tuple[str, dict[str, Any]]],
    *,
    budget_bytes: int = AGY_EAGER_BUDGET_BYTES,
    reserved_bytes: int = 0,
) -> tuple[list[str], list[str]]:
    """Split ``schemas`` into ``(eager_names, lazy_names)``, both sorted alphabetically.

    When all schemas fit within ``budget_bytes - reserved_bytes``, every tool stays eager.
    Otherwise, the largest/most complex schemas are packed into the eager budget first so that
    multi-operation tools with many parameters and enums remain directly declared, while only the
    smallest, simplest tools are deferred to lazy loading.
    """
    if not schemas:
        return [], []
    sizes = {name: schema_size(name, desc, params) for name, (desc, params) in schemas.items()}
    limit = max(0, budget_bytes - max(0, reserved_bytes))
    if sum(sizes.values()) <= limit:
        return sorted(schemas), []

    # Pack largest schemas first (tie-break alphabetically for a stable cache prefix).
    eager: list[str] = []
    lazy: list[str] = []
    used = 0
    for name in sorted(schemas, key=lambda n: (-sizes[n], n)):
        cost = sizes[name]
        if used + cost <= limit:
            eager.append(name)
            used += cost
        else:
            lazy.append(name)
    return sorted(eager), sorted(lazy)


def _format_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value).replace("\r", " ").replace("\n", " ")
    return '""' if text == "" else text


def compact_signature(name: str, parameters: Mapping[str, Any]) -> str:
    """Compact 1-line signature of a tool's parameters, required flags, enums, and scalar defaults."""
    props = parameters.get("properties") if isinstance(parameters, Mapping) else None
    if not isinstance(props, Mapping) or not props:
        return f"{name}()"
    raw_req = parameters.get("required") if isinstance(parameters, Mapping) else None
    required = set(raw_req) if isinstance(raw_req, (list, tuple, set)) else set()

    ordered_keys = [k for k in props if k in required] + [k for k in props if k not in required]
    parts: list[str] = []
    for key in ordered_keys:
        spec = props.get(key)
        spec_map = spec if isinstance(spec, Mapping) else {}
        token = f"{key}*" if key in required else str(key)
        if spec_map.get("type") == "array":
            token += "[]"
        enum = spec_map.get("enum")
        if isinstance(enum, list) and enum:
            shown = [_format_scalar(v) for v in enum[:_MAX_INLINE_ENUMS]]
            if len(enum) > _MAX_INLINE_ENUMS:
                shown.append("...")
            token += f"[{'|'.join(shown)}]"
        elif "default" in spec_map and spec_map["default"] is not None and isinstance(
            spec_map["default"], (str, int, float, bool)
        ):
            default_str = _format_scalar(spec_map["default"])
            if len(default_str) <= 24:
                token += f"={default_str}"
        parts.append(token)
    return f"{name}({', '.join(parts)})"


def lazy_note(
    lazy_schemas: Mapping[str, tuple[str, dict[str, Any]]],
    describe_tool_name: str,
    *,
    server: str = "gateway",
) -> str:
    """Prompt note listing controlled-lazy tools with 1-line signatures and the schema lookup tool."""
    if not lazy_schemas:
        return ""
    lines = [f"- {compact_signature(name, params)}" for name, (_desc, params) in sorted(lazy_schemas.items())]
    lookup = f" Call mcp_{server}_{describe_tool_name}(names=[\"<tool>\"]) for full documentation." if describe_tool_name else ""
    return (
        f"Additional MCP tools on server `{server}` (call via call_mcp_tool(server=\"{server}\", "
        f"name=\"<tool>\", arguments={{...}}); `*` marks required parameters):{lookup}\n"
        + "\n".join(lines)
        + "\n\n"
    )


def _strip_prefix(name: str, server: str) -> str:
    prefix = f"mcp_{server}_"
    return name[len(prefix):] if name.startswith(prefix) else name


def _json_bytes(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"))


def _fit_description(
    bare: str,
    desc: str,
    params: dict[str, Any],
    envelope_base: dict[str, Any],
    result_bytes: int,
) -> str:
    """Binary-search the longest prefix of ``desc`` (plus truncation marker) that fits within ``result_bytes``."""
    suffix = "... [truncated]"
    lo, hi = 0, len(desc)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        trial_desc = (desc[:mid] + suffix) if mid < len(desc) else desc
        candidate = {**envelope_base, "tools": {bare: {"description": trial_desc, "parameters": params}}, "truncated": True}
        if _json_bytes(candidate) <= result_bytes:
            best = trial_desc
            lo = mid + 1
        else:
            hi = mid - 1
    return best or suffix


def local_tool(
    schemas: Mapping[str, tuple[str, dict[str, Any]]],
    *,
    server: str = "gateway",
    result_bytes: int = RESULT_BYTES,
) -> LocalTool:
    """Run-scoped gateway tool returning full, unshortened tool descriptions and JSON schemas on demand."""
    catalog = {name: (str(desc or ""), params) for name, (desc, params) in sorted(schemas.items())}
    more_note = "Some requested tools did not fit in one response; request `remaining` in a follow-up call."

    def handle(arguments: dict[str, Any]) -> dict[str, Any]:
        raw_names = arguments.get("names")
        if not isinstance(raw_names, list) or not raw_names:
            return {"status": "error", "error": "names must be a non-empty list of tool names (or ['*'] to list all)."}
        if any(n == "*" for n in raw_names):
            all_names = sorted(catalog)
            note = "Call again with specific tool names in `names` to read their full descriptions and schemas."
            out: dict[str, Any] = {"status": "ok", "available": all_names, "note": note}
            if _json_bytes(out) > result_bytes:
                kept: list[str] = []
                for name in all_names:
                    trial = {"status": "ok", "available": [*kept, name], "truncated": True,
                             "total": len(all_names), "note": note}
                    if _json_bytes(trial) > result_bytes:
                        break
                    kept.append(name)
                out = {"status": "ok", "available": kept, "truncated": True, "total": len(all_names), "note": note}
            return out

        known: list[str] = []
        unknown: list[str] = []
        seen: set[str] = set()
        for raw in raw_names:
            if not isinstance(raw, str) or not raw.strip():
                continue
            bare = _strip_prefix(raw.strip(), server)
            if bare in seen:
                continue
            seen.add(bare)
            if bare in catalog:
                known.append(bare)
            else:
                unknown.append(bare)

        if not known and not unknown:
            return {"status": "error", "error": "names must contain at least one non-empty tool name."}

        tools_out: dict[str, dict[str, Any]] = {}
        remaining: list[str] = []
        truncated = False
        base_envelope: dict[str, Any] = {"status": "ok"}
        if unknown:
            base_envelope["unknown"] = unknown

        for idx, bare in enumerate(known):
            desc, params = catalog[bare]
            entry = {"description": desc, "parameters": params}
            tail = known[idx + 1:]
            candidate: dict[str, Any] = {**base_envelope, "tools": {**tools_out, bare: entry}}
            if tail:
                candidate["remaining"] = tail
                candidate["note"] = more_note
            if _json_bytes(candidate) <= result_bytes:
                tools_out[bare] = entry
            elif not tools_out:
                env_for_single = dict(base_envelope)
                if tail:
                    env_for_single["remaining"] = tail
                    env_for_single["note"] = more_note
                trimmed = _fit_description(bare, desc, params, env_for_single, result_bytes)
                tools_out[bare] = {"description": trimmed, "parameters": params}
                truncated = True
                remaining.extend(tail)
                break
            else:
                remaining.extend(known[idx:])
                break

        out = {**base_envelope, "tools": tools_out}
        if truncated:
            out["truncated"] = True
        if remaining:
            out["remaining"] = remaining
            out["note"] = more_note
        return out

    return LocalTool(
        description=(
            "Return the full, unshortened description and JSON parameter schema for one or more MCP gateway tools "
            "(useful for lazy tools called via call_mcp_tool). Pass names=['*'] to list all available gateway tools."
        ),
        parameters={
            "type": "object",
            "properties": {
                "names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Tool names to describe (e.g. ['file_ops_read_file'] or ['*'] to list all).",
                }
            },
            "required": ["names"],
        },
        handler=handle,
    )
