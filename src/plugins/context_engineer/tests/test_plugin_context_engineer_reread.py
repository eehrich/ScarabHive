"""The way back a tool names for its answer reaches the placeholder only when it is short enough to be a call."""
import json

from plugins.context_engineer.compaction_tool_results import _REREAD_MAX_CHARS, _reread_of


def test_a_call_is_taken_and_content_under_the_key_is_not():
    assert _reread_of(json.dumps({"reread": 'kb_read({"name": "x"})', "content": "..."})) == 'kb_read({"name": "x"})'
    assert _reread_of(json.dumps({"reread": "y" * (_REREAD_MAX_CHARS + 1)})) is None
    assert _reread_of(json.dumps({"reread": ""})) is None
    assert _reread_of(json.dumps([{"reread": "a"}])) is None
