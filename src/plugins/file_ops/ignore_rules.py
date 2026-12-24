"""What one ignore file says about an entry, read as git reads it (its dir.c and wildmatch.c).

The last rule that names the entry decides. A rule names the entry itself, never what lies below it: a folder that is
ignored is not walked, and one a ``!rule`` brings back does not bring back the files in it. POSIX classes such as
``[[:space:]]`` are read as plain characters, as ripgrep reads them.
"""
from __future__ import annotations

import functools
import itertools
import re
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


class IgnoreRules:
    """The rules of one ignore file, for paths relative to its folder, written with forward slashes."""

    def __init__(self, rules: Sequence[Tuple[bool, bool, str]]):
        self._for_files = _runs([rule for rule in rules if not rule[1]])
        self._for_folders = _runs(rules)

    def verdict(self, rel: str, is_dir: bool) -> Optional[bool]:
        """True: ignored; False: brought back by a ``!rule``; None: no rule names it."""
        for negated, named in self._for_folders if is_dir else self._for_files:
            if named.fullmatch(rel):
                return not negated
        return None


def rules_of(ignore_file: Path) -> Optional[IgnoreRules]:
    """The rules in *ignore_file*, or None when it has none or cannot be read."""
    try:
        data = ignore_file.read_bytes()
    except OSError:
        return None
    # A byte that is no UTF-8 stays one no name has: dropped, it left a rule that names other files.
    return _parsed(data.decode("utf-8-sig", "surrogateescape"))


@functools.lru_cache(maxsize=256)
def _parsed(text: str) -> Optional[IgnoreRules]:
    rules = [rule for rule in map(_rule, text.split("\n")) if rule is not None]
    return IgnoreRules(rules) if rules else None


def _runs(rules: Sequence[Tuple[bool, bool, str]]) -> List[Tuple[bool, "re.Pattern[str]"]]:
    """*rules* from the last to the first, each run of equal sign as one regex."""
    runs = [(negated, re.compile("|".join(body for _, _, body in run), re.DOTALL))
            for negated, run in itertools.groupby(rules, key=lambda rule: rule[0])]
    return runs[::-1]


def _rule(line: str) -> Optional[Tuple[bool, bool, str]]:
    """One line as (negated, names folders only, regex), or None when it names nothing."""
    line = line.removesuffix("\r")
    bare = line.rstrip(" ")
    if len(bare) < len(line) and (len(bare) - len(bare.rstrip("\\"))) % 2:
        bare += " "   # "\ ": this blank belongs to the name
    if bare.startswith("#"):
        return None
    negated = bare.startswith("!")
    bare = bare.removeprefix("!")
    folders_only = bare.endswith("/")
    bare = bare.removesuffix("/")
    by_path = "/" in bare   # without a slash the rule names an entry at any depth
    body = _glob(bare.removeprefix("/"))
    if not body:
        return None
    return negated, folders_only, body if by_path else "(?:.*/)?" + body


def _glob(pattern: str) -> Optional[str]:
    """A rule's glob as a regex body, or None when it can match no name (it ends in a backslash, a class stays open)."""
    out: List[str] = []
    index, length = 0, len(pattern)
    while index < length:
        char = pattern[index]
        if char == "*":
            end = index
            while pattern.startswith("*", end):
                end += 1
            # Only "**" between slashes crosses folders; "a**b" is "a*b".
            if end - index > 1 and pattern[index - 1:index] in ("", "/") and (
                    end == length or pattern.startswith(("/", "\\/"), end)):
                none_at_all = pattern.startswith("/", end)
                out.append("(?:.*/)?" if none_at_all else ".*")
                index = end + none_at_all
            else:
                out.append("[^/]*")
                index = end
        elif char == "?":
            out.append("[^/]")
            index += 1
        elif char == "[":
            found = _class(pattern, index + 1)
            if found is None:
                return None
            body, index = found
            out.append(body)
        else:
            if char == "\\":
                index += 1
                if index == length:
                    return None
            out.append(re.escape(pattern[index]))
            index += 1
    return "".join(out)


def _class(pattern: str, index: int) -> Optional[Tuple[str, int]]:
    """The class whose "[" stands before *index*, as (regex, the index behind it), or None when it is not closed."""
    negated = pattern[index:index + 1] in ("!", "^")
    first = index = index + negated
    members: List[str] = []
    before: Optional[str] = None   # what a "-" makes a range of
    while index < len(pattern) and (pattern[index] != "]" or index == first):
        ranged = (pattern[index] == "-" and before is not None
                  and pattern[index + 1:index + 2] not in ("", "]"))
        index += ranged
        if pattern[index] == "\\":
            index += 1
        char = pattern[index:index + 1]
        if not char:
            return None
        if not ranged:
            members.append(re.escape(char))
        elif before <= char:   # "[z-a]" holds nothing
            members.append(f"{re.escape(before)}-{re.escape(char)}")
        before = None if ranged else char
        index += 1
    if index >= len(pattern):
        return None
    body = "".join(members)
    if negated:
        return f"[^/{body}]", index + 1
    return (f"(?!/)[{body}]" if body else "(?!)"), index + 1
