"""An answer that is none: what the request loops repeat, what the agent loop reads, what ``chat()`` raises."""
from __future__ import annotations

import re
from typing import Any, Optional

from agent_system.llm.models import LLMServerError

from .http_status import body_rate_limit, error_words

__all__ = ["AnswerFailed", "answer_text", "error_answer", "passing_failure"]

#: Upstream errors named by a word that pass; what is wrong with the request itself does not.
_PASSES = re.compile(r"server|internal|overload|unavailable|time.?out|connection|network|malformed|^unknown$|^error$",
                     re.IGNORECASE)


#: How much of an upstream's words an error quotes.
_QUOTED = 2000


class AnswerFailed(LLMServerError):
    """A 200 without an answer that another attempt may better; ``status_code`` is the upstream's, if it is named."""

    #: Whether its text is the upstream's own. Any other may quote what the model wrote.
    upstream = False


def _read(error: Any) -> tuple[str, str]:
    """Code and message of an ``error`` as gateways write it: an object, or only a text."""
    if not isinstance(error, dict):
        error = {"message": error}
    code = str(error.get("code") or error.get("type") or "unknown")
    return code, error_words(error)[:_QUOTED] or code


def passing_failure(error: Any, *, provider: str = "", model: str = "") -> Optional[AnswerFailed]:
    """The exception for an upstream *error* inside a 200 when it is one that passes: a rate limit, a timeout, a 5xx."""
    code, message = _read(error)
    kind = error.get("type") if isinstance(error, dict) else None
    status = 0
    if limit := body_rate_limit(error):
        message, status = limit, 429
    elif code.isdecimal():
        if code != "408" and not (len(code) == 3 and code >= "500"):
            return None
        status = int(code)
    elif _PASSES.search(code) or _PASSES.search(str(kind or "")):
        message = f"{code}: {message}"
    else:
        return None
    failure = AnswerFailed(message, provider=provider, model=model, status_code=status)
    failure.upstream = True
    return failure


def error_answer(error: Any, retried: bool = False) -> dict[str, Any]:
    """The assistant message for an upstream *error*: the agent loop asks once more, or, when that was *retried*
    or the answer was filtered, moves on to the next profile."""
    code, message = _read(error)
    # Prefixed: the agent hands it on as its run's error type, which a type of the framework's own would misname.
    kind = code if code.startswith("content_filter") else f"upstream_error_{code}"
    return {"role": "assistant", "content": "",
            "error": {"message": message, "type": kind, **({"retried": True} if retried else {})}}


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
