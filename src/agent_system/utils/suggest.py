"""Near-miss suggestions for paths an agent got slightly wrong: ``reference/x.md`` for ``references/x.md``.

Names that differ only in digits are never suggested: ``chapter_16.md`` is another document than ``chapter_15.md``, and
an agent pointed at it writes the right content into the wrong file.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Iterable, List, Optional, Sequence

#: Below this ratio a suggestion is a guess, and a wrong one costs more than a plain "not found".
DEFAULT_CUTOFF = 0.72

_DIGITS_RE = re.compile(r"\d+")


def _digits_stripped(text: str) -> str:
    return _DIGITS_RE.sub("", text)


def differ_only_in_digits(a: str, b: str) -> bool:
    """Whether two different names are the same apart from their digits."""
    return a != b and _digits_stripped(a) == _digits_stripped(b)


def suggest_path(wanted: str, candidates: Iterable[str],
                 cutoff: float = DEFAULT_CUTOFF) -> Optional[str]:
    """The one candidate ``wanted`` was probably meant to be, or None.

    For the error path only: it compares every candidate, about 0.1 s for 5000.
    """
    wanted = (wanted or "").strip()
    pool = [c for c in candidates if c]
    if not wanted or not pool:
        return None

    lowered = wanted.lower()
    for c in pool:  # another case is not a guess
        if c.lower() == lowered:
            return c

    best, best_score = None, 0.0
    for c in pool:
        if differ_only_in_digits(lowered, c.lower()):
            continue
        score = SequenceMatcher(None, lowered, c.lower()).ratio()
        if score > best_score:
            best, best_score = c, score
    return best if best_score >= cutoff else None


def siblings_of(wanted: str, candidates: Sequence[str], limit: int = 20) -> List[str]:
    """What exists in the folder of ``wanted``, or anywhere if that is nothing: the answer where no typo explains the
    missing file."""
    wanted = (wanted or "").strip()
    prefix = wanted.rsplit("/", 1)[0] + "/" if "/" in wanted else ""
    same_dir = [c for c in candidates if c.rsplit("/", 1)[0] + "/" == prefix] \
        if prefix else list(candidates)
    return sorted(same_dir)[:limit] or sorted(candidates)[:limit]
