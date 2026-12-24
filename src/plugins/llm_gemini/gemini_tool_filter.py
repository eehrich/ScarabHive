"""Tool calls in the history whose tool the request does not offer, turned into text: Gemini answers
UNEXPECTED_TOOL_CALL when it sees one."""
from __future__ import annotations

import logging
from typing import Any

from agent_system.llm.token_utils import extract_text_from_content
from agent_system.llm.tool_pairs import tool_call_owners

__all__ = ["extract_available_tool_names", "filter_unavailable_tool_calls"]

logger = logging.getLogger(__name__)


def extract_available_tool_names(tools: list[dict[str, Any]]) -> set[str]:
    """The names of the functions among *tools*."""
    return {name for tool in tools or () if tool.get("type") == "function"
            and (name := (tool.get("function") or {}).get("name"))}


def filter_unavailable_tool_calls(messages: list[Any], available: set[str]) -> list[Any]:
    """*messages* (``ChatMessage`` or dicts) with every call of a tool not *available* told as text.

    The call is told in the message that made it. What the tool answered becomes a user message after the
    answers of that step: it may be anyone's text, which must not read as the model's own words.
    """
    gone = {_name(call) for message in messages if _get(message, "role") == "assistant"
            for call in _get(message, "tool_calls") or ()} - available
    if not gone:
        return messages
    logger.debug("Told as text, their tools are not offered: calls of %s", sorted(gone))
    owners = tool_call_owners(messages)
    kept, answers = [], []
    for position, message in enumerate(messages):
        role = _get(message, "role")
        if role == "tool":
            name = _tool_of(message, messages[owners[position]]) if position in owners else None
            if name in gone:
                told = [f"[Answer of the tool {name}]", extract_text_from_content(_get(message, "content"))]
                if missing := [_get(item, "description") or _get(item, "type") or "media" for item in
                               _get(message, "multimodal_content") or ()]:  # only a tool's answer carries media
                    told.append(f"[Not shown, it came with this answer: {', '.join(missing)}]")
                answers.append(_changed(message, role="user", content="\n".join(told), tool_call_id=None, name=None,
                                        multimodal_content=None, injected_by="llm_gemini"))
                continue
        else:
            kept += answers
            answers = []
        if role == "assistant" and (calls := _get(message, "tool_calls")):
            told = [f"[Previously called {_name(call)} with args: {_get(_get(call, 'function') or {}, 'arguments') or '{}'}]"
                    for call in calls if _name(call) in gone]
            if told:
                message = _changed(
                    message, content="\n".join([extract_text_from_content(_get(message, "content")), *told]).strip(),
                    tool_calls=[call for call in calls if _name(call) not in gone] or None)
        kept.append(message)
    return kept + answers


def _tool_of(answer: Any, step: Any) -> str:
    """The tool whose call in *step* the message *answer* answers."""
    call_id = _get(answer, "tool_call_id")
    names = [_name(call) for call in _get(step, "tool_calls") if call_id and _get(call, "id") == call_id]
    return names[0] if names else _get(answer, "name") or ""


def _changed(message: Any, **change: Any) -> Any:
    return {**message, **change} if isinstance(message, dict) else message.model_copy(update=change)


def _name(call: Any) -> str:
    return _get(_get(call, "function") or {}, "name") or ""


def _get(message: Any, name: str) -> Any:
    return message.get(name) if isinstance(message, dict) else getattr(message, name, None)
