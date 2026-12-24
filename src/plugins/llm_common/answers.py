"""The text of an answer, for callers that see nothing else of it."""
from __future__ import annotations

from typing import Any

from agent_system.llm.models import LLMServerError

__all__ = ["answer_text"]


def answer_text(result: dict[str, Any], *, provider: str = "", model: str = "") -> str:
    """The text of what ``chat_tools`` returned, for a client's ``chat()``.

    An answer that is none -- an error, a filter's stop, an end before the first word -- raises:
    ``""`` or half a sentence would pass for the model's own words.
    """
    assistant = result.get("assistant") or {}
    text, reason, error = assistant.get("content") or "", result.get("finish_reason"), assistant.get("error")
    if error:
        why = error.get("message") or error.get("type") if isinstance(error, dict) else str(error)
    elif reason == "content_filter":
        why = f"stopped by a content filter: {result.get('refusal') or 'no reason given'}"
    elif reason in ("length", "incomplete_stream") and not text:
        why = f"no text before the end ({reason})"
    else:
        return text
    raise LLMServerError(why or "the answer is an error", provider=provider, model=model)
