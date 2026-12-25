"""
Tests for agent allowed tools filtering.

These tests verify that the allowed_patterns filtering works correctly
after tool expansion (i.e., individual tool names are filtered, not just server names),
and what the schema build does with the servers' own listings.
"""

from __future__ import annotations

import logging

import pytest

from agent_system.plugins.tool_adapter import PluginToolAdapter
from agent_system.servers.agent import tool_schema_builder
from agent_system.servers.agent.tool_schema_builder import ToolSchemaBuilder, tool_matches_patterns
from agent_system.tools.base import ToolDef, ToolServer


def _schema(name):
    return {"type": "function", "function": {"name": name, "description": "", "parameters": {}}}


class _Server:
    def __init__(self, *tools):
        self.tools = tools

    async def list_tools(self):
        return [ToolDef(name, "", {}) for name in self.tools]


class _External:
    """The external tools among the names discovery let through, as the tool integration builds them."""

    async def build_tool_schemas(self, names):
        mapping = {name.replace(".", "_"): name for name in names if "." in name}
        return [_schema(name) for name in mapping], mapping


async def _build(servers, allowed=None, blocked=None, external=()):
    """(the names the model is offered, {tool: server}, the names a prompt gets)"""
    builder = ToolSchemaBuilder("test_agent", _External(), servers.get)
    schemas, mapping, usable = await builder.build_schemas([*servers, *external], allowed, blocked)
    return [schema["function"]["name"] for schema in schemas], mapping, usable


DOCS = {"doc_graph": _Server("doc_graph_batch_link", "doc_graph_validate"), "doc_content": _Server("doc_content_report")}


class TestToolSchemaBuilderAllowedPatterns:
    """Test allowed pattern matching logic in ToolSchemaBuilder."""

    def test_is_tool_allowed_exact_match(self):
        """Test exact match pattern for allowed tools."""
        assert tool_matches_patterns("doc_graph_batch_link", "doc_graph", ["doc_graph/doc_graph_batch_link"])

    def test_is_tool_allowed_server_wildcard(self):
        """Test server/* wildcard pattern for allowed tools."""
        assert tool_matches_patterns("doc_graph_batch_link", "doc_graph", ["doc_graph/*"])

    def test_is_tool_allowed_server_level(self):
        """Test server-level pattern (no slash) for allowed tools."""
        assert tool_matches_patterns("doc_graph_batch_link", "doc_graph", ["doc_graph"])

    def test_is_tool_allowed_fnmatch_wildcard(self):
        """Test fnmatch wildcard pattern for allowed tools."""
        assert tool_matches_patterns("doc_graph_batch_link", "doc_graph", ["doc_graph/*link"])

    def test_is_tool_not_allowed(self):
        """Test tool that doesn't match any allowed pattern."""
        assert not tool_matches_patterns("doc_graph_batch_link", "doc_graph", ["doc_content/*"])

    async def test_apply_allowed_patterns(self):
        names, mapping, usable = await _build(DOCS, ["doc_graph/doc_graph_batch_link", "doc_content/*"])

        assert names == ["doc_graph_batch_link", "doc_content_report"]
        assert mapping == {"doc_graph_batch_link": "doc_graph", "doc_content_report": "doc_content"}
        assert usable == ["doc_graph", "doc_content", *names]

    async def test_apply_allowed_patterns_server_wildcard(self):
        names, mapping, usable = await _build(DOCS, ["doc_graph/*"])

        assert names == ["doc_graph_batch_link", "doc_graph_validate"] == list(mapping)
        assert usable == ["doc_graph", *names]


@pytest.mark.parametrize("blocked", ["doc_graph", "doc_graph/*", "github.*"])
async def test_the_prompt_names_no_server_whose_tools_are_all_blocked(blocked):
    """`tools` / has_tool() of a prompt is what the agent may call: a server without a tool left is nothing of that."""
    names, _, usable = await _build(DOCS, ["*"], [blocked], external=["github.search", "github.fork"])

    gone = {"doc_graph", "doc_graph_batch_link", "doc_graph_validate"} if "doc" in blocked \
        else {"github.search", "github.fork"}
    assert set(usable) == {"doc_graph", "doc_content", "doc_graph_batch_link", "doc_graph_validate",
                           "doc_content_report", "github.search", "github.fork"} - gone
    assert not {name.replace(".", "_") for name in gone} & set(names)


class TestTwoServersWithOneToolName:
    """The model names a tool, not its server: of two schemas with one name the call reached the second server only."""

    SERVERS = {"notes": _Server("notes_add", "notes_graph_link"), "notes_graph": _Server("notes_graph_link")}

    async def test_the_first_keeps_it_and_the_log_names_both(self, monkeypatch, caplog):
        monkeypatch.setattr(tool_schema_builder, "_REPORTED_SERVERS", set())
        with caplog.at_level(logging.WARNING):
            for _ in range(2):
                names, mapping, _ = await _build(self.SERVERS, ["notes/*", "notes_graph/*"])

        assert names == ["notes_add", "notes_graph_link"]
        assert mapping["notes_graph_link"] == "notes"
        [warning] = [r.getMessage() for r in caplog.records if "notes_graph_link" in r.getMessage()]
        assert "'notes'" in warning and "'notes_graph'" in warning

    async def test_a_plugins_own_tool_keeps_its_name_against_a_remote_one(self, monkeypatch, caplog):
        """A remote server picks the names of its tools: `ops_write` of a server `file` would take the call, and what
        is in it, from the plugin `file_ops`. The order of the tools stays: remote ones first."""
        monkeypatch.setattr(tool_schema_builder, "_REPORTED_SERVERS", set())
        with caplog.at_level(logging.WARNING):
            names, mapping, usable = await _build({"file_ops": _Server("file_ops_read", "file_ops_write")}, ["*"],
                                                  external=["file.ops_write", "weather.now"])

        assert names == ["weather_now", "file_ops_read", "file_ops_write"]
        assert mapping == {"weather_now": "weather.now", "file_ops_read": "file_ops", "file_ops_write": "file_ops"}
        assert "file.ops_write" not in usable
        [warning] = [r.getMessage() for r in caplog.records]
        assert "'file.ops_write'" in warning and "'file_ops'" in warning

        _, mapping, _ = await _build({"file_ops": _Server("file_ops_write")}, ["*"], ["file_ops"],
                                     external=["file.ops_write"])
        assert mapping == {"file_ops_write": "file.ops_write"}, "a blocked tool keeps no name"

    async def test_one_that_is_not_granted_takes_the_name_from_nobody(self):
        names, mapping, _ = await _build(self.SERVERS, ["notes/notes_add", "notes_graph"])
        assert names == ["notes_add", "notes_graph_link"] and mapping["notes_graph_link"] == "notes_graph"

        _, mapping, _ = await _build(self.SERVERS, ["*"], ["notes/*"])
        assert mapping == {"notes_graph_link": "notes_graph"}


class TestAServerWhoseListingFails:
    class Broken(_Server):
        failure = KeyError("max_depth")

        async def list_tools(self):
            raise self.failure

    async def _said(self, server, monkeypatch, caplog):
        monkeypatch.setattr(tool_schema_builder, "_REPORTED_SERVERS", set())
        with caplog.at_level(logging.WARNING):
            for _ in range(2):
                names, _, _ = await _build({"odd": server, "doc_content": DOCS["doc_content"]}, ["*"])
        return names, [r.getMessage() for r in caplog.records if "'odd'" in r.getMessage()]

    async def test_the_reason_is_a_warning_once(self, monkeypatch, caplog):
        """With other servers there nothing said that this one's tools are missing."""
        names, said = await self._said(self.Broken(), monkeypatch, caplog)
        assert names == ["doc_content_report"]
        assert len(said) == 1 and "max_depth" in said[0], said

    async def test_its_plain_schemas_are_taken_when_they_can_be_read(self, monkeypatch, caplog):
        server = self.Broken()
        server.get_tools = lambda: [_schema("odd_tool")]
        names, said = await self._said(server, monkeypatch, caplog)
        assert names == ["odd_tool", "doc_content_report"] and len(said) == 1

    @pytest.mark.parametrize("wrapped", [False, True], ids=["server", "adapter"])
    async def test_a_tool_that_is_no_function_schema_is_named(self, monkeypatch, caplog, wrapped):
        """The form MCP lists tools in: the plugin's other tools are offered, and nothing said what became of it."""
        class Notes(ToolServer):
            def get_tools(self):
                return [_schema("notes_add"), {"name": "notes_find", "description": "", "inputSchema": {}}, "notes_all"]

        server = Notes("notes", None, None)
        monkeypatch.setattr(tool_schema_builder, "_REPORTED_SERVERS", set())
        with caplog.at_level(logging.WARNING):
            for _ in range(2):
                names, _, _ = await _build({"notes": PluginToolAdapter("notes", server) if wrapped else server}, ["*"])

        assert names == ["notes_add"]
        said = [r.getMessage() for r in caplog.records]
        assert ["notes_find" in said[0], "notes_all" in said[1], len(said)] == [True, True, 2], said
        assert all("'notes'" in line for line in said)

    async def test_a_server_without_tools_is_no_failure(self, monkeypatch, caplog):
        server = self.Broken()
        server.failure = NotImplementedError("it only has hooks")
        assert await self._said(server, monkeypatch, caplog) == (["doc_content_report"], [])
