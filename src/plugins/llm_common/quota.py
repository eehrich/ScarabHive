"""Whether a 429 is an account cap, which no wait helps, or a throttle, which a short wait does.

Read as a cap, the answer blocks the model for every agent; read as a throttle, it costs one short wait. So a body
that names a per-minute or a rate limit is a throttle, whatever else it says.
Google words its per-minute and its per-day limit the same ("You exceeded your current quota", "Resource has been
exhausted"); its quota id tells them apart (...PerMinute..., ...PerDay...).

Patterns after opencode's provider-error.ts (MIT).
"""
from __future__ import annotations

import re
from typing import Optional

__all__ = ["quota_exhausted"]

#: What names no limit: a link (Google's ".../rate-limits" in every quota message), and the type of every 429 of
#: Anthropic's API.
_NO_LIMIT = re.compile(r"https?://\S+|rate_limit_error")
#: A throttle, whatever else the text says.
_THROTTLE = re.compile(
    r"per[-_\s]?minute|perminute|rate[-_\s]?limit|too[-_\s]?many[-_\s]?requests|rate increased too quickly"
    r"|token_quota_exceeded", re.IGNORECASE)  # Cerebras' per-minute limit
#: A day's quota: Google names a short wait with it, too, which does not bring it back.
_PER_DAY = re.compile(r"per[-_\s]?day", re.IGNORECASE)
#: An account cap: credits, billing, a plan's or a day's quota.
_CAP = re.compile(
    r"insufficient[-_\s]?(?:quota|balance|credits?|funds)|(?<!token_)quota[-_\s]?exceeded"
    r"|exceeded your current quota|credit balance is too low|out of credits|billing|payment required"
    r"|budget exceeded|spending limit|used all available credits|usage limit|limit exhausted|credit ?limit ?exceeded"
    r"|package has expired|plan does not yet include", re.IGNORECASE)

#: Google's 429 names its wait in the text ("Please retry in 23.4s.").
_RETRY_IN = re.compile(r"retry in (\d+(?:\.\d+)?)\s*s\b", re.IGNORECASE)
#: The longest wait still read as a throttle, in seconds.
THROTTLE_WAIT_S = 60.0


def quota_exhausted(text: str, wait: Optional[float] = None) -> bool:
    """True when a rate-limit answer's *text* says an account cap is reached; False for a throttle or nothing known.

    *wait* is what the answer asks for outside its text (``Retry-After``), in seconds.
    """
    plain = _NO_LIMIT.sub(" ", str(text or ""))
    if _THROTTLE.search(plain):
        return False
    if _PER_DAY.search(plain):
        return True
    if wait is None and (named := _RETRY_IN.search(plain)):
        wait = float(named.group(1))
    if wait is not None and wait <= THROTTLE_WAIT_S:
        return False
    return bool(_CAP.search(plain))
