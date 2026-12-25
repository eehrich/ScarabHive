"""The developer messages of a request, as its endpoint takes them."""
from __future__ import annotations

from typing import Any, Optional

from agent_system.llm.message_roles import (
    DEVELOPER,
    NOTE_CLOSE,
    NOTE_OPEN,
    USER,
    as_note,
    conversation_opener,
    notes_that_ask,
    resolve_rung,
    rung_for_position,
)

__all__ = ["place_developer_notes"]


def place_developer_notes(messages: list[dict[str, Any]], declared: Optional[str], *, default: str, route: str,
                          ceiling: str = DEVELOPER, text_type: str = "text") -> None:
    """Give each developer message of *messages* the role that *route* takes, in place.

    *declared* is the entry's ``capabilities.developer_role``, *default* what goes without one, *ceiling* the highest
    role the route has. A note that asks goes as a user turn on any route (``message_roles.rung_for_position``), in
    tags that say no person speaks. ``injected_by``, which tells a wake from a note, is read here and goes.
    """
    rung = resolve_rung(declared, ceiling=ceiling, default=default, route=route)
    asking, opener = notes_that_ask(messages), conversation_opener(messages)
    for message in messages:
        message.pop("injected_by", None)
        if message.get("role") != DEVELOPER:
            continue
        message["role"] = rung_for_position(rung, last=id(message) in asking, opens=message is opener)
        if message["role"] != USER:
            continue
        content = message.get("content")
        if isinstance(content, list):  # part by part: a note can carry an image
            message["content"] = [{"type": text_type, "text": NOTE_OPEN}, *content,
                                  {"type": text_type, "text": NOTE_CLOSE}]
        else:
            message["content"] = as_note(content if isinstance(content, str) else "")
