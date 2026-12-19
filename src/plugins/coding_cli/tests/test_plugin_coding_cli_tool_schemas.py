"""Unit tests for coding_cli.tool_schemas and mcp_gateway.tool_schemas."""
from __future__ import annotations

import json

import pytest

from plugins.coding_cli import cli_agy
from plugins.coding_cli import tool_schemas
from plugins.mcp_gateway import grants
from plugins.mcp_gateway.gateway import Gateway


def _schema(name: str, *, desc_len: int = 100, props: dict | None = None, required: list[str] | None = None):
    parameters = {
        "type": "object",
        "properties": props if props is not None else {"arg": {"type": "string", "description": "x" * 20}},
    }
    if required:
        parameters["required"] = required
    return ("d" * desc_len, parameters)


def test_select_eager_under_budget_keeps_all():
    schemas = {f"tool_{i}": _schema(f"tool_{i}", desc_len=100) for i in range(10)}
    eager, lazy = tool_schemas.select_eager(schemas, budget_bytes=54_000, reserved_bytes=2_400)
    assert eager == sorted(schemas)
    assert lazy == []


def test_select_eager_over_budget_prioritizes_largest_tools():
    # An agent with ~75 KB across 57 tools, 4 of them big multi-op tools.
    schemas = {
        "big_mod": _schema("big_mod", desc_len=4800),
        "coder_sam_manage_sub_agent": _schema("coder_sam_manage_sub_agent", desc_len=3900),
        "big_debug": _schema("big_debug", desc_len=3700),
        "big_session": _schema("big_session", desc_len=3600),
    }
    for i in range(53):
        schemas[f"small_tool_{i:02d}"] = _schema(f"small_tool_{i:02d}", desc_len=1000)

    eager, lazy = tool_schemas.select_eager(
        schemas, budget_bytes=tool_schemas.AGY_EAGER_BUDGET_BYTES, reserved_bytes=tool_schemas.LOCAL_TOOL_RESERVE_BYTES
    )
    assert set(eager) & set(lazy) == set()
    assert set(eager) | set(lazy) == set(schemas)
    # All 4 big tools MUST stay eager (the exact opposite of agy's silent drop).
    for big in ("big_mod", "coder_sam_manage_sub_agent", "big_debug", "big_session"):
        assert big in eager
    assert lazy  # Some small tools were deferred
    eager_bytes = sum(tool_schemas.schema_size(n, *schemas[n]) for n in eager)
    assert eager_bytes <= tool_schemas.AGY_EAGER_BUDGET_BYTES - tool_schemas.LOCAL_TOOL_RESERVE_BYTES


def test_compact_signature_formats_required_enums_arrays_defaults():
    params = {
        "type": "object",
        "properties": {
            "blocking": {"type": "boolean", "default": True},
            "instance_ids": {"type": "array", "items": {"type": "string"}},
            "operation": {"type": "string", "enum": ["create", "poll", "wait", "cancel"]},
            "task": {"type": "string"},
        },
        "required": ["operation"],
    }
    sig = tool_schemas.compact_signature("sam", params)
    assert sig == "sam(operation*[create|poll|wait|cancel], blocking=true, instance_ids[], task)"
    assert tool_schemas.compact_signature("ping", {"type": "object", "properties": {}}) == "ping()"


def test_pick_tool_name_avoids_collision():
    assert tool_schemas.pick_tool_name(["foo", "bar"]) == tool_schemas.TOOL_NAME
    assert tool_schemas.pick_tool_name(["foo", tool_schemas.TOOL_NAME]) == tool_schemas.TOOL_FALLBACK_NAME


def test_local_tool_describe_returns_full_schema_and_respects_budget():
    schemas = {
        "alpha": ("Full alpha docs", {"type": "object", "properties": {"op": {"enum": ["a", "b"]}}}),
        "beta": ("B" * 5000, {"type": "object", "properties": {"x": {"type": "integer"}}}),
        "gamma": ("G" * 5000, {"type": "object", "properties": {"y": {"type": "string"}}}),
    }
    lt = tool_schemas.local_tool(schemas, result_bytes=9_000)

    # List all via ['*']
    listed = lt.handler({"names": ["*"]})
    assert listed["status"] == "ok"
    assert listed["available"] == ["alpha", "beta", "gamma"]

    # Prefix stripping + unknown handling
    res = lt.handler({"names": ["mcp_gateway_alpha", "nope"]})
    assert res["status"] == "ok"
    assert res["tools"]["alpha"]["description"] == "Full alpha docs"
    assert res["unknown"] == ["nope"]

    # Multi-tool batch exceeding result_bytes splits cleanly into `remaining` even with trailing unknowns
    batch = lt.handler({"names": ["beta", "gamma", "unknown_tail_1", "unknown_tail_2"]})
    assert batch["status"] == "ok"
    assert "beta" in batch["tools"]
    assert batch["remaining"] == ["gamma"]
    assert batch["unknown"] == ["unknown_tail_1", "unknown_tail_2"]
    assert len(json.dumps(batch, ensure_ascii=False).encode("utf-8")) <= 9_000

    # Blank / whitespace-only names return an error
    blank = lt.handler({"names": ["", "   "]})
    assert blank["status"] == "error"


def test_local_tool_single_oversized_multibyte_truncates_within_byte_budget():
    # 4-byte emoji + newlines + quotes expand heavily in UTF-8 JSON
    huge_desc = ('äöü😀\n"' * 3000)
    schemas = {"giant": (huge_desc, {"type": "object", "properties": {"op": {"type": "string"}}})}
    lt = tool_schemas.local_tool(schemas, result_bytes=2_000)
    res = lt.handler({"names": ["giant", "missing_one"]})
    assert res["status"] == "ok"
    assert res.get("truncated") is True
    assert res["tools"]["giant"]["description"].endswith("... [truncated]")
    assert res["tools"]["giant"]["parameters"] == {"type": "object", "properties": {"op": {"type": "string"}}}
    assert res["unknown"] == ["missing_one"]
    assert len(json.dumps(res, ensure_ascii=False).encode("utf-8")) <= 2_000


def test_local_tool_star_listing_respects_result_bytes():
    schemas = {f"tool_{i:04d}": ("d", {"type": "object", "properties": {}}) for i in range(400)}
    lt = tool_schemas.local_tool(schemas, result_bytes=1_000)
    res = lt.handler({"names": ["*"]})
    assert res["status"] == "ok"
    assert res.get("truncated") is True
    assert res["total"] == 400
    assert len(res["available"]) < 400
    assert len(json.dumps(res, ensure_ascii=False).encode("utf-8")) <= 1_000


def test_compact_signature_sanitizes_newlines_empty_default_and_long_enums():
    params = {
        "type": "object",
        "properties": {
            "empty_def": {"type": "string", "default": ""},
            "multiline": {"type": "string", "default": "a\nb"},
            "many": {"type": "string", "enum": [f"v{i}" for i in range(15)]},
        },
    }
    sig = tool_schemas.compact_signature("clean", params)
    assert "\n" not in sig
    assert 'empty_def=""' in sig
    assert "multiline=a b" in sig
    assert "v11|...]" in sig
    assert "v12" not in sig


def test_agy_note_separates_eager_and_lazy_tools():
    lazy_schemas = {
        "okf_list": ("List concepts", {"type": "object", "properties": {"bundle": {"type": "string"}}, "required": ["bundle"]}),
    }
    note = cli_agy.agy_note(
        ["big_session", "okf_list"],
        eager=["big_session"],
        lazy_schemas=lazy_schemas,
        describe_tool="describe_tool",
    )
    assert "mcp_gateway_big_session" in note
    assert "mcp_gateway_okf_list" not in note
    assert 'call_mcp_tool(server="gateway"' in note
    assert "mcp_gateway_describe_tool" in note
    assert "- okf_list(bundle*)" in note

    # Zero-eager with lazy_schemas does not duplicate tool names
    zero_eager = cli_agy.agy_note(
        ["okf_list"],
        eager=[],
        lazy_schemas=lazy_schemas,
        describe_tool="describe_tool",
    )
    assert zero_eager.count("okf_list") == 1
    assert "mcp_gateway_describe_tool" in zero_eager

    # Without lazy_schemas, agy_note stays identical to before.
    plain = cli_agy.agy_note(["big_session"], eager=["big_session"])
    assert "Additional MCP tools" not in plain


@pytest.mark.asyncio
async def test_gateway_tool_schemas_strips_bound_params():
    class FakeRunner:
        async def build_llm_tool_schemas(self):
            return [
                {
                    "type": "function",
                    "function": {
                        "name": "my_tool",
                        "description": "Does things",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "project": {"type": "string"},
                                "action": {"type": "string", "enum": ["run", "stop"]},
                            },
                            "required": ["project", "action"],
                        },
                    },
                }
            ]

        def _resolve_flat_tool_name(self, name):
            return (object(), "my_srv")

        def tool_bound_only(self, name):
            return ()

    gw = Gateway("test_gw", "unused", 60000)
    schemas = await gw.tool_schemas(("my_*",), {"my_tool": {"project": "demo"}}, runner=FakeRunner())
    assert "my_tool" in schemas
    desc, params = schemas["my_tool"]
    assert desc == "Does things"
    assert "project" not in params["properties"]
    assert "action" in params["properties"]

    grants.schemas_by("test_gw_schemas", gw.tool_schemas)
    try:
        via_grants = await grants.tool_schemas("test_gw_schemas", ["my_*"], {"my_tool": {"project": "demo"}}, runner=FakeRunner())
        assert via_grants == schemas
    finally:
        grants.schemas_by("test_gw_schemas", None, gw.tool_schemas)
