"""Pure transcript formatting, pagination, and stored-result lookup for sub-agent sessions."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

from agent_system.llm.token_utils import extract_text_from_content
from agent_system.servers.agent.components.data_notice import outside_content_in

from .common import _count_reads

if TYPE_CHECKING:
    from .manager import SubAgentManager

logger = logging.getLogger(__name__)


def clip_text(text: str, max_chars: int) -> str:
    """Truncate *text* to *max_chars*, saying so. `max_chars <= 0` means unlimited."""
    if max_chars > 0 and len(text) > max_chars:
        omitted = len(text) - max_chars
        return (
            f"{text[:max_chars]}\n"
            f"... [{omitted} more chars omitted -- raise 'max_chars' to see the rest]"
        )
    return text


def format_message(index: int, msg: dict[str, Any], max_chars: int) -> dict[str, Any]:
    """One transcript entry, readable on its own: text, and what a tool did.

    Assistant messages that only call a tool have empty `content` -- the
    tool name and arguments are the actually useful part, so they are
    surfaced explicitly rather than left for the caller to notice is
    missing. Multimodal content (text_file attachments, etc.) is
    flattened with the same helper token-counting uses elsewhere, so an
    image block does not come back as a raw Python repr.
    """
    entry: dict[str, Any] = {
        "index": index,
        "role": msg.get("role"),
        "content": clip_text(extract_text_from_content(msg.get("content")), max_chars),
    }

    tool_calls = msg.get("tool_calls")
    if tool_calls:
        entry["tool_calls"] = [
            {
                "name": (tc.get("function") or {}).get("name"),
                "arguments": clip_text(
                    str((tc.get("function") or {}).get("arguments", "")), max_chars
                ),
            }
            for tc in tool_calls
            if isinstance(tc, dict)
        ]

    if msg.get("role") == "tool" and msg.get("name"):
        entry["tool_name"] = msg["name"]

    # Which backend answered (a fallback link of the profile chain, say): a caller that keeps a
    # result for later must be able to tell a fallback's answer from the primary's.
    if msg.get("role") == "assistant" and msg.get("served_by"):
        entry["served_by"] = msg["served_by"]

    return entry


def paginate_messages(
    messages: list[dict[str, Any]],
    params: dict[str, Any],
    *,
    default_limit: int,
    max_limit: int,
    default_max_chars: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Slice *messages* per the caller's limit/offset/max_chars, formatted for an LLM.

    Two modes, chosen by whether 'offset' was given:
    - tail (default, no 'offset'): the most recent `limit` messages --
      what a coordinator almost always wants right after a run.
    - paging ('offset' >= 0): an absolute window from the start, so a
      caller can walk the ENTIRE transcript in order, `limit` at a time.
    """
    total = len(messages)

    limit = params.get("limit")
    if not isinstance(limit, int) or limit <= 0:
        limit = default_limit
    limit = min(limit, max_limit)

    offset = params.get("offset")
    if isinstance(offset, int) and offset >= 0:
        mode = "offset"
        start = min(offset, total)
    else:
        mode = "tail"
        start = max(0, total - limit)

    max_chars = params.get("max_chars")
    if not isinstance(max_chars, int):
        max_chars = default_max_chars

    window = messages[start:start + limit]
    formatted = [
        format_message(start + i, msg, max_chars)
        for i, msg in enumerate(window)
    ]

    return formatted, {
        "mode": mode,
        "start_index": start,
        "returned": len(formatted),
        "total": total,
        "has_more_before": start > 0,
        "has_more_after": (start + len(formatted)) < total,
    }


async def stored_result(manager: SubAgentManager, user_id: str,
                        instance_id: str, said: Optional[str] = None) -> Optional[str]:
    """The answer a finished run left behind, read from its own transcript.

    The job in memory holds that text only until somebody reads it, and there are three ways
    to arrive here without one: after a restart, after an archiving, and after this process
    handed the job to whoever polled first. Saying "execution completed (session persisted)"
    in those cases is not an answer -- a model reads it AS the sub-agent's answer, and the
    real one sits one `info` call away that nobody knows to make.

    The outside content its transcript holds is counted for the run it is handed to, as the job's
    reads are (_count_reads): no job here remembers them. With *said*, only when the answer is that text -- a
    failed run's stored error, which is the answer only when the run's own model said it.
    """
    try:
        data = await manager._session_service.session_manager.load_session(user_id, instance_id)
    except Exception as e:
        # Every reason to fail here ends the same way: the caller keeps the answer it would
        # have had without this, so a missing transcript must not turn a poll into an error.
        logger.debug("No stored result for %s: %s", instance_id, e)
        return None

    messages = data.get("messages") if isinstance(data, dict) else None
    if not isinstance(messages, list):
        return None
    answer = _last_answer(messages)
    if answer is not None and (said is None or answer.strip().startswith(said.strip())):
        _count_reads(outside_content_in(messages))
    return answer


def _last_answer(messages: list[Any]) -> Optional[str]:
    """The last thing a transcript's run said, or None (stored_result)."""
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        # The LAST thing the run said, and only that. Looking further up when it says
        # nothing reads an earlier step as the answer: measured in this repo's own sessions,
        # a run that ended inside a tool call then hands its mid-run self-check to the
        # coordinator as the sub-agent's result. A run cut off there has no answer.
        if message.get("tool_calls"):
            # It asked for a tool and never got to say anything after it. What stands next to
            # the call is what a model narrates BEFORE working ("Let me look at the config
            # first"), and that sentence read as a result is worse than no result: the caller
            # takes it for the answer instead of reading the transcript.
            return None
        content = message.get("content")
        if isinstance(content, str):
            return content.strip() or None
        if isinstance(content, list):
            # Parts: a raw session file gives dicts, pydantic gives ContentItem objects.
            return "".join((part.get("text") if isinstance(part, dict)
                            else getattr(part, "text", None)) or "" for part in content).strip() or None
        return None
    return None
