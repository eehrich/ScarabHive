"""What the parts of an answer in the REST shape say beside its text: the filter that stopped it, its usage, and
whether the model still gets anywhere."""
from __future__ import annotations

from collections import deque
from typing import Any, Optional

import httpx

from plugins.llm_common.refusal import refusal_reason

#: So many chunks of thoughts alone, a few minutes' worth, and the model is stuck.
MAX_THINKING_CHUNKS = 100
#: The same thought this often among the last ones is a loop.
_REPEATS = 5
_LAST_THOUGHTS = 20
#: Shorter pieces repeat by chance.
_MIN_THOUGHT = 20


class ThinkingWatch:
    """Ends a stream in which the model only repeats itself or thinks without end; another attempt thinks less."""

    def __init__(self) -> None:
        self._thoughts: deque[str] = deque(maxlen=_LAST_THOUGHTS)
        self._chunks = 0

    def see(self, deltas: list[dict[str, Any]], ended: bool) -> None:
        """Take note of what a chunk brought; *ended* when it was the last."""
        progress = False
        for delta in deltas:
            if delta["type"] != "thinking_delta":
                progress = True
                self._thoughts.clear()
            elif len(delta["delta"]) >= _MIN_THOUGHT:
                thought = delta["delta"].strip().lower()
                self._thoughts.append(thought)
                if self._thoughts.count(thought) >= _REPEATS:
                    raise httpx.RemoteProtocolError(
                        f"Gemini repetitive thinking loop: same text repeated {_REPEATS} times")
        self._chunks = 0 if progress or ended else self._chunks + 1
        if self._chunks >= MAX_THINKING_CHUNKS:
            raise httpx.RemoteProtocolError("Gemini infinite thinking loop: too many chunks without progress")


#: The finish reasons of an answer Google's filters stopped.
_FILTERED = frozenset({"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY",
                       "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION"})


def content_filter_reason(response: dict[str, Any]) -> Optional[str]:
    """Why Google's filters stopped this answer or chunk, or None: the finish reason with the categories that were
    blocked, or, when the prompt itself was refused, its block reason."""
    candidates = response.get("candidates") or []
    candidate = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
    finish = candidate.get("finishReason")
    if finish in _FILTERED:
        blocked = ", ".join(str(rating.get("category")) for rating in candidate.get("safetyRatings") or []
                            if isinstance(rating, dict) and rating.get("blocked"))
        return refusal_reason(finish, candidate.get("finishMessage"), blocked)
    feedback = response.get("promptFeedback")
    if isinstance(feedback, dict) and feedback.get("blockReason"):
        return refusal_reason(f"prompt {feedback['blockReason']}", feedback.get("blockReasonMessage"))
    return None


def usage_of(metadata: Any) -> dict[str, Any]:
    """An answer's ``usageMetadata`` in the OpenAI shape; {} when there is none.

    Gemini counts the thinking apart from the answer and bills it as output, so it is part of ``completion_tokens``.
    """
    if not isinstance(metadata, dict) or not metadata:
        return {}

    def count(name: str) -> int:
        value = metadata.get(name)
        return value if isinstance(value, int) else 0

    thoughts = count("thoughtsTokenCount")
    usage: dict[str, Any] = {"prompt_tokens": count("promptTokenCount"),
                             "completion_tokens": count("candidatesTokenCount") + thoughts,
                             "total_tokens": count("totalTokenCount")}
    if cached := count("cachedContentTokenCount"):
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    if thoughts:
        usage["completion_tokens_details"] = {"reasoning_tokens": thoughts}
    return usage
