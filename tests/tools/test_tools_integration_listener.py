"""The process-wide tool-catalog listeners, and the small tools.base helpers."""

from agent_system.plugins import capabilities
from agent_system.tools.base import (
    strip_server_prefix,
    tool_def_from_function,
    tool_defs_from_openai,
)


def test_removing_an_unknown_listener_is_harmless():
    capabilities.remove_tool_catalog_listener(lambda: None)


def test_strip_server_prefix():
    assert strip_server_prefix("doc", "doc_path_doc_x") == "path_doc_x"
    assert strip_server_prefix("doc", "search") == "search"
    assert strip_server_prefix("doc", "doc") == "doc"


def test_tool_defs_from_openai():
    tools = tool_defs_from_openai([
        {"type": "function", "function": {"name": "a", "parameters": {"type": "object"}}},
        {"name": "not_openai"},
    ])
    assert [(t.name, t.description, t.input_schema) for t in tools] == [
        ("a", "Tool a", {"type": "object"})]
    assert tool_def_from_function({"name": "b", "description": "d"}).input_schema == {}
