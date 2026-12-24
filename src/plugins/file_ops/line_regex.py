"""A search's regular expression: read by ``re``, matched line by line by ``regex``.

``re`` holds the GIL for a whole match and cannot be stopped, so one pattern that backtracks badly stands still every
run of the process. ``regex`` lets go of the GIL and takes a timeout, but reads some patterns otherwise (``\\w`` takes
combining marks, ``{e}`` is fuzzy, ``[[:alpha:]]`` a class). So ``re`` parses the query, and what it understood is
written out in terms both agree on.

Written out, nothing in the pattern takes a line end: one run over a whole file finds the lines that match on their
own, look-around and ``\\A`` / ``\\Z`` / ``\\z`` included. One reading stays apart: ``(?a:...)`` around a part
of the pattern does not keep "k" from the Kelvin sign and "s" from the long s when case does not count.
"""
from __future__ import annotations

import re
import threading
import time
from re import _constants as sre  # type: ignore[attr-defined]
from re import _parser  # type: ignore[attr-defined]
from typing import Any, Iterator, List, NamedTuple, Sequence, Tuple

import regex

#: Seconds the matching of one search, all its files together, may fall behind _USUAL_PACE. Not a limit on the
#: whole time: a large tree takes long with any pattern.
MATCH_SECONDS = 5.0
#: Seconds a character may take.
_USUAL_PACE = 3e-6


class RegexTooSlow(Exception):
    """The matching of this search fell MATCH_SECONDS behind."""


class _Classes(NamedTuple):
    """How a class body spells what ``re`` calls a word character, a blank and a digit, line ends left out."""
    word: str
    space: str
    digit: str


_UNICODE = _Classes(r"\p{L}\p{N}_", r"\t\x0b-\r\x1c- \x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000",
                    r"\p{Nd}")
_ASCII = _Classes("a-zA-Z0-9_", r"\t\x0b-\r ", "0-9")      # under (?a)
_PLAIN = _Classes(r"\w", r"\t\x0b-\r\x1c- ", "0-9")         # the same as _UNICODE on an ASCII text, and faster

_POSITIVE = {sre.CATEGORY_WORD: "word", sre.CATEGORY_SPACE: "space", sre.CATEGORY_DIGIT: "digit"}
_NEGATIVE = {sre.CATEGORY_NOT_WORD: "word", sre.CATEGORY_NOT_SPACE: "space", sre.CATEGORY_NOT_DIGIT: "digit"}
#: Letters ``re`` takes for one another when case does not count, and ``regex`` does not.
_THE_I = "iI\u0130\u0131"
_NOTHING = "(?!)"


class LineRegex:
    """The regex *query* for one search. Raises ``re.error`` when ``re`` cannot read it."""

    def __init__(self, query: str, case_sensitive: bool):
        # "\z" is new in Python 3.14; "\Z" means the same everywhere.
        query = re.sub(r"\\.", lambda m: "\\Z" if m[0] == "\\z" else m[0], query, flags=re.DOTALL)
        flags = 0 if case_sensitive else re.IGNORECASE
        re.compile(query, flags)    # some errors only show here, a look-behind of variable width for one
        self._tree = _parser.parse(query, flags)
        self.flags = self._tree.state.flags
        self._compiled: dict = {}
        self._left = MATCH_SECONDS
        self._lock = threading.Lock()

    def matches(self, line: str) -> bool:
        """Whether *line*, given without its line end, matches."""
        return self._search(line, 0) is not None

    def lines(self, text: str) -> Iterator[int]:
        """The lines of *text* that match, counted from 0; a line ends at "\\n"."""
        at = number = 0
        while (found := self._search(text, at)) is not None:
            start = found.start()
            if start == len(text) and (not text or text[-1] == "\n"):
                return    # behind the last line end there is no line
            number += text.count("\n", at, start)
            yield number
            at = text.find("\n", start) + 1
            if not at:
                return
            number += 1

    def _search(self, text: str, at: int) -> Any:
        """The first match from *at* on; RegexTooSlow once the search has spent its time."""
        plain = text.isascii()
        pattern = self._compiled.get(plain)
        if pattern is None:
            pattern = self._compiled[plain] = regex.compile(
                _sequence(self._tree, self.flags, plain), regex.V0 | regex.MULTILINE
                | (regex.IGNORECASE if self.flags & re.IGNORECASE else 0)
                | (regex.ASCII if self.flags & re.ASCII else 0))
        if self._left <= 0:
            raise RegexTooSlow
        allowed = patience = self._left + (len(text) - at) * _USUAL_PACE
        began = time.thread_time()
        while True:
            try:
                found = pattern.search(text, at, concurrent=True, timeout=patience)
                break
            except TimeoutError:
                # The clock of ``regex`` runs on while others have the processor: what this thread used decides.
                if time.thread_time() - began > 0.75 * allowed:
                    self._left = float("-inf")    # no quicker file makes up for this
                    raise RegexTooSlow from None
                patience *= 2
        read = (len(text) if found is None else found.end()) - at
        behind = time.thread_time() - began - read * _USUAL_PACE
        with self._lock:
            self._left = min(MATCH_SECONDS, self._left - behind)
        return found


def _sequence(nodes: Any, flags: int, plain: bool) -> str:
    return "".join(_written(op, value, flags, plain) for op, value in nodes)


def _written(op: Any, value: Any, flags: int, plain: bool) -> str:
    """One node of ``re``'s tree as a ``regex`` pattern; *plain*: for an ASCII text."""
    def inner(nodes: Any) -> str:
        return _sequence(nodes, flags, plain)

    if op is sre.LITERAL or op is sre.NOT_LITERAL:
        turned = [(sre.NEGATE, None)] if op is sre.NOT_LITERAL else []
        if turned or value == 10 or chr(value) in _the_i(flags, plain):
            return _class([*turned, (sre.LITERAL, value)], flags, plain)
        return _char(value)
    if op is sre.IN:
        return _class(value, flags, plain)
    if op is sre.ANY:
        return "."
    if op is sre.AT:
        return _place(value, flags, plain)
    if op is sre.BRANCH:
        return "(?:" + "|".join(map(inner, value[1])) + ")"
    if op is sre.SUBPATTERN:
        group, added, dropped, nodes = value
        if group is not None:
            return f"({inner(nodes)})"
        if added & re.ASCII or added & re.UNICODE:
            flags &= ~re.ASCII
        flags = (flags | added) & ~dropped
        case = "i" if flags & re.IGNORECASE else "-i"
        return f"(?{case}:{inner(nodes)})"    # inner reads the flags set just above
    if op in (sre.MAX_REPEAT, sre.MIN_REPEAT, sre.POSSESSIVE_REPEAT):
        low, high, nodes = value
        how = {sre.MAX_REPEAT: "", sre.MIN_REPEAT: "?", sre.POSSESSIVE_REPEAT: "+"}[op]
        return f"(?:{inner(nodes)}){{{low},{'' if high is sre.MAXREPEAT else high}}}{how}"
    if op is sre.ATOMIC_GROUP:
        return f"(?>{inner(value)})"
    if op is sre.ASSERT or op is sre.ASSERT_NOT:
        direction, nodes = value
        return f"(?{'<' if direction < 0 else ''}{'=' if op is sre.ASSERT else '!'}{inner(nodes)})"
    if op is sre.GROUPREF:
        return f"(?:\\{value})"
    if op is sre.GROUPREF_EXISTS:
        group, yes, no = value
        return f"(?({group}){inner(yes)}|{inner(no or [])})"
    if op is sre.FAILURE:
        return _NOTHING
    raise re.error(f"the search does not know {str(op).lower()}")


def _place(value: Any, flags: int, plain: bool) -> str:
    """An anchor; the ends of the text are those of a line."""
    if value in (sre.AT_BEGINNING, sre.AT_BEGINNING_STRING):
        return "^"
    if value in (sre.AT_END, sre.AT_END_STRING):
        return "$"
    if value is sre.AT_BOUNDARY and plain:
        return r"\b"
    word = f"[{_classes(flags, plain).word}]"
    return (f"(?:(?<={word})(?!{word})|(?<!{word})(?={word}))" if value is sre.AT_BOUNDARY else
            f"(?:(?<={word})(?={word})|(?<!{word})(?!{word}))")


def _classes(flags: int, plain: bool) -> _Classes:
    return _ASCII if flags & re.ASCII else _PLAIN if plain else _UNICODE


def _the_i(flags: int, plain: bool) -> str:
    """The letters that need _THE_I spelled out: in an ASCII text ``regex`` pairs "i" and "I" itself."""
    if not flags & re.IGNORECASE or flags & re.ASCII:
        return ""
    return _THE_I[2:] if plain else _THE_I


def _class(items: Sequence[Tuple[Any, Any]], flags: int, plain: bool) -> str:
    """A character class, which never takes a line end."""
    negated = items[0][0] is sre.NEGATE
    classes = _classes(flags, plain)
    body = ""
    beside: List[str] = []    # \W, \S and \D: a flat class cannot hold what others exclude
    ranges: List[Tuple[int, int]] = []
    for op, value in items[negated:]:
        if op is sre.CATEGORY:
            if value in _POSITIVE:
                body += getattr(classes, _POSITIVE[value])
            else:
                beside.append(f"[^{getattr(classes, _NEGATIVE[value])}\\n]")
        else:
            ranges.append(value if op is sre.RANGE else (value, value))
    for low, high in ranges:
        for first, last in ((low, min(high, 9)), (max(low, 11), high)):    # 10 is the line end
            if first <= last:
                body += _char(first) if first == last else f"{_char(first)}-{_char(last)}"
    if any(low <= ord(char) <= high for low, high in ranges for char in _the_i(flags, plain)):
        body += _THE_I
    if negated and not beside:
        return f"[^{body}\\n]"
    either = "|".join(([f"[{body}]"] if body else []) + beside) or _NOTHING
    return f"(?:(?!{either})[^\\n])" if negated else f"(?:{either})"


def _char(code: int) -> str:
    return chr(code) if chr(code).isascii() and chr(code).isalnum() else f"\\U{code:08x}"
