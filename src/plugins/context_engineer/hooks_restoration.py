"""The restoration block: what the context engineer tells the model it stored.

Split out of hooks.py.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from agent_system.llm.message_roles import DEVELOPER
from agent_system.llm.models import ChatMessage


#: Marks the plugin's own system injection ("Stored Information") so that it
#: is REPLACED on the next turn instead of inserted a second time. Same
#: convention as ``debate_forum`` (INJECTION_MARKER + ChatMessage.injected_by).
_RESTORATION_MARKER = "context_engineer_restoration"

#: Heading of the block -- fallback for sessions whose history still holds
#: unmarked copies from before the marker existed. Must match the text in
#: ``LayeredCompactionStrategy.get_restoration_context``.
_RESTORATION_HEADER = "# Context Engineer - Stored Information"


@dataclass
class _ShownBlock:
    """The restoration block a session's prompt carries, and what followed it.

    ``conversation_length`` and ``head`` describe the conversation this hook
    handed on last time (_conversation_probe). An incoming conversation that is
    shorter, or starts differently, was rewritten after this hook — by
    context_summarizer, typically.
    """

    text: str
    conversation_length: int
    head: bytes


def _conversation_probe(messages: list[dict[str, Any]]) -> tuple[int, bytes]:
    """Length of the non-system part, and a digest of its first message.

    A digest, not the text: the first message of an upload session carries the
    image as base64, and a verbatim copy of it stayed in _shown_blocks for up to
    _MAX_HYSTERESIS_MARKS sessions.
    """
    conversation = [m for m in messages if m.get("role") != "system"]
    if not conversation:
        return 0, b""
    first = conversation[0]
    head = f"{first.get('role')}:{first.get('content')}".encode("utf-8", "replace")
    return len(conversation), hashlib.blake2b(head, digest_size=16).digest()


def _inject_restoration_block(new_messages: list[ChatMessage], restoration_context: str) -> None:
    """Put the restoration block into ``new_messages``, in place: legacy copies out, a changed block appended."""
    # REMOVE the previous injection before inserting anew
    # (convention as in debate_forum: marked via `injected_by`).
    # Without this the block grew: the compacted messages are
    # persisted, so the injection of the last turn is already part of
    # the history on the next one -- and since it is itself a system
    # message, the insertion point moves on by one every time.
    # Measured on a sub-agent with 109 calls: request 21 = 15 copies,
    # request 61 = 55, request 109 = 103 copies in 201 messages.
    # Result: half the context was duplicates, and the shifted
    # insertion point broke the prompt cache in 103 of 108 turns
    # (cache rate 8-13 % instead of 50-65 %).
    # The content match is NOT redundant: sessions that ran before
    # this fix carry unmarked copies in their persisted history --
    # without it those would stay there.
    for i in range(len(new_messages) - 1, -1, -1):
        msg = new_messages[i]
        # The legacy copies were system messages, and only those match
        # by content. Matching every role deleted whatever merely
        # CONTAINED the header — a tool result of an agent reading this
        # very file, or a user quoting it — before the LLM call, and the
        # conversation was persisted without it.
        content = getattr(msg, "content", None)
        if (getattr(msg, "role", None) == "system" and isinstance(content, str)
                and _RESTORATION_HEADER in content):
            new_messages.pop(i)

    previous_block = next(
        (m for m in reversed(new_messages)
         if getattr(m, "injected_by", None) == _RESTORATION_MARKER), None)
    # NOT "fresh_block when nothing of ours stands here": a request whose
    # history holds none (a new session, one compacted or stored before
    # answered notes were kept) would switch the hysteresis off for it.
    # What it holds back is deliberate and measured (see the restoration
    # paragraph in engineer_context, hooks_engineer.py), and the reason it
    # gives -- do not rewrite the front for a fact that is still readable
    # in its store_fact call -- is weaker now that the block sits at the
    # end, but it is not mine to overrule as a side effect of moving it.
    if restoration_context and (previous_block is None
                                or previous_block.content != restoration_context):
        # Appended, not inserted behind the system prompt: there a
        # provider hoists it into the prompt head, and rebuilding it
        # per call invalidated the cache for everything behind it.
        # An earlier block keeps its place -- what it said was true
        # when it was written -- and an unchanged one is not written
        # again at all. Once the model answered it, it is persisted
        # with the conversation where it stood (session_tracking.
        # answered_history): the next request then starts with the
        # prefix this one sent. So across requests, too, a new copy
        # comes only when the context changed; the old ones stay what
        # they were when written, until a compaction takes them.
        new_messages.append(ChatMessage(
            role=DEVELOPER,
            content=restoration_context,
            injected_by=_RESTORATION_MARKER,
        ))
