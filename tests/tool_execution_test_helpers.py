"""Shared test helper: collect ToolExecutionManager.execute_tools_streaming output.

Production only ever consumes the streaming generator; tests that just want
what came out of it use this collector.

Importable from any test dir via ``pythonpath = src tests`` (pytest.ini).
"""
from typing import Any, Dict, List, Optional, Tuple

from agent_system.llm.models import ChatMessage


async def execute_tools_collect(
    manager: Any,
    tool_calls: List[Dict],
    tool_name_mapping: Dict[str, str],
    step: int,
    request_id: Optional[str] = None,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> Tuple[List[ChatMessage], List[Dict]]:
    """Run execute_tools_streaming to completion and return (tool_messages, events)."""
    tool_messages: List[ChatMessage] = []
    events: List[Dict] = []
    async for item in manager.execute_tools_streaming(
            tool_calls, tool_name_mapping, step, request_id,
            session_id=session_id, user_id=user_id):
        if item["type"] == "tool_events":
            events.extend(item["events"])
        elif item["type"] == "complete":
            tool_messages = item["messages"]
    return tool_messages, events
