"""Which HTTP statuses a provider call should try again.

Every client here reaches its provider through Cloudflare, and Cloudflare
answers with its own 52x range when the origin is the problem: 520 is the
catch-all for an unexpected origin response, 521-524 name the origin being
down, refusing, unreachable or too slow. All of them are transient by
definition, and none of them is a 5xx the origin itself sent.

They belong next to the classic 429/50x because leaving them out is not a
missing retry but a hard failure: the client raises, and a caller that fans
out loses the whole series to one flaky call. Measured on the decisions
endpoint (2026-09-23): a 520 under six concurrent calls, dead on the spot.

529 is "overloaded": TypeSafe's API reference names it beside 429 as the one
to retry with backoff, and Anthropic uses the code the same way.
"""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Optional

from .quota import quota_exhausted

__all__ = ["RETRYABLE_STATUS", "body_error", "body_rate_limit", "retry_after_seconds"]

#: Worth another attempt: rate limit, origin 5xx, Cloudflare's 52x range, overload.
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 529})

#: Whole markers only: a bare "rate" is in "generate" and "moderate" too, and no wait helps those errors.
_RATE_LIMIT_WORDS = re.compile(r"rate[ _-]limit|too[ _-]many[ _-]requests", re.IGNORECASE)


def body_error(body: dict) -> Any:
    """The error a 200 body of Chat Completions carries: its own, or that of its first choice (a gateway that had begun
    the choice). A choice that still has tool calls is an answer: Gemini marks a malformed call beside usable ones so.
    """
    choice = next(iter(body.get("choices") or []), None)
    if body.get("error") or not isinstance(choice, dict) or (choice.get("message") or {}).get("tool_calls"):
        return body.get("error")
    return choice.get("error")


def body_rate_limit(error: Any) -> Optional[str]:
    """What the ``error`` of a 200 body says when it is its upstream's 429 (``quota_exhausted`` tells the cap from the
    throttle), else None.

    A gateway wraps an upstream's 429 that way, so no status says so. A number in the code is that status: a 4xx beside
    429 is a refusal, whatever it quotes. A name counts like the message, and so does the message beside a 5xx.
    """
    if not isinstance(error, dict):
        error = {"message": error}
    code, message = str(error.get("code") or ""), str(error.get("message") or "")
    if code == "429":
        # OpenRouter's own message is "Provider returned error"; which limit it was stands in the upstream's text.
        metadata = error.get("metadata")
        raw = metadata.get("raw") if isinstance(metadata, dict) else None
        return ": ".join(str(part) for part in (message, raw) if part) or code
    if code.isdecimal():
        refused = len(code) == 3 and code[0] == "4"   # not by int(), which raises for a number of 5,000 digits
        said, limited = message, not refused and _RATE_LIMIT_WORDS.search(message)
    else:
        said = ": ".join(filter(None, (code, message)))
        # The bare number only in the code: in a message it may be a piece of an id or of an amount.
        limited = "429" in code or _RATE_LIMIT_WORDS.search(said) or quota_exhausted(code)
    return said if limited else None


_UNIT_SECONDS = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}


def retry_after_seconds(value: Any, *, cap: Optional[float] = None,
                        now: Optional[datetime] = None) -> Optional[float]:
    """A Retry-After (or rate-limit reset) header as seconds to wait, else None.

    Reads plain seconds (``20``, ``1.5``), duration forms (``1.5s``, ``200ms``,
    ``6m0s``) and the HTTP-date form RFC 9110 allows (``Wed, 21 Oct 2026
    07:28:00 GMT``). The answer is finite and >= 0 -- inf, nan, a negative
    number or unreadable text is no hint at all -- and at most ``cap`` when
    one is given: a server's ``Retry-After: 3600`` must not park a turn.
    """
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    seconds: Optional[float]
    try:
        seconds = float(text)
    except ValueError:
        # Matched whole first: a search tries every digit of an endless number as the beginning of one.
        if re.fullmatch(r"(?:\d+(?:\.\d+)?(?:ms|h|m|s))+", text):
            seconds = sum(float(number) * _UNIT_SECONDS[unit]
                          for number, unit in re.findall(r"([\d.]+)(ms|h|m|s)", text))
        else:
            try:
                when = parsedate_to_datetime(text)
            except (TypeError, ValueError, IndexError):
                return None
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            seconds = max(0.0, (when - (now or datetime.now(timezone.utc))).total_seconds())
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return min(seconds, cap) if cap is not None else seconds
