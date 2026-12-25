"""Small text helpers shared by the terminal, the chat and the run views."""
from __future__ import annotations

import unicodedata
from typing import Any

from .json_utils import dumps_lenient


def shorten(text: str, limit: int, *, ellipsis: str = "…") -> str:
    """*text* as it is when it fits in *limit* characters, else cut so that it
    and *ellipsis* together are *limit* long."""
    return text if len(text) <= limit else text[: limit - len(ellipsis)] + ellipsis


def _char_width(ch: str) -> int:
    """Display columns one character occupies."""
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def display_width(text: str) -> int:
    """Columns `text` occupies on a terminal -- not len(): a CJK character or an emoji takes two."""
    return sum(_char_width(ch) for ch in text)


def cut_to_width(text: str, limit: int) -> str:
    """Longest prefix of `text` that fits into `limit` columns."""
    if limit <= 0:
        return ""
    out: list[str] = []
    used = 0
    for ch in text:
        w = _char_width(ch)
        if used + w > limit:
            break
        out.append(ch)
        used += w
    return "".join(out)


def fit_to_width(text: str, limit: int, *, ellipsis: str = "…") -> str:
    """:func:`shorten`, counted in columns: `text`, cut with `ellipsis` where it is wider than `limit`."""
    if display_width(text) <= limit:
        return text
    return cut_to_width(cut_to_width(text, limit - display_width(ellipsis)) + ellipsis, limit)


def pad_to_width(text: str, width: int) -> str:
    """`text` with spaces up to `width` columns -- what ``{text:<width}`` does for characters."""
    return text + " " * (width - display_width(text))


#: What a terminal acts on instead of showing it: the control characters (ESC and the C1 range start
#: escape sequences) and the bidi controls, which reorder the rest of the line. Not all of category Cf:
#: joined emoji and Persian words need the zero-width joiners.
_ACTED_ON = frozenset(map(chr, (*range(0x20), *range(0x7F, 0xA0), *range(0x202A, 0x202F),
                                *range(0x2066, 0x206A))))


def printable(text: str, *, multiline: bool = False) -> str:
    """Text from somewhere else (a title, a stored message), safe to print: the terminal shows it and
    does nothing it says. One line with its whitespace collapsed; ``multiline`` keeps the line breaks,
    the tabs and every gap."""
    if multiline:
        return "".join(ch for ch in text.replace("\r\n", "\n") if ch in "\n\t" or ch not in _ACTED_ON)
    return " ".join("".join(ch for ch in text if ch.isspace() or ch not in _ACTED_ON).split())


def one_line(value: Any, limit: int = 60, *, ellipsis: str = "…") -> str:
    """*value* on a single line of at most *limit* characters, safe to print; what is no string is shown as JSON."""
    text = value if isinstance(value, str) else dumps_lenient(value)
    shown = printable(text[:4 * limit])  # a tool's result of a megabyte is not read for its first line
    return shorten(shown if len(shown) > limit else printable(text), limit, ellipsis=ellipsis)
