"""Glob patterns: relative to a root, with braces and **, and the exclusion matchers a walk applies."""
from __future__ import annotations

import functools
import re
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from .security import from_git_bash


def relativize_pattern(pattern: str, root: Path) -> str:
    """Strip a leading path that merely repeats the root's own tail.

    A model writes ``data/workspace/*.txt`` while the allowed root already IS
    ``.../data/workspace``. Without this the search looks for
    ``data/workspace/data/workspace/*.txt`` and finds nothing — a pinned
    regression in ``test_plugin_file_ops_search.py``.

    Backslashes and a leading ``./`` are normalised first. Both are how a
    path is written on Windows or in a shell, and as a glob both matched
    nothing: ``./`` was taken literally, and a backslash pattern has no ``/``
    and fell back to matching the file name.

    The root may be spelt in any case, as the rest of a pattern, and on
    Windows as Git Bash writes it (``/c/Users/...``).
    """
    alternatives = _expand_braces(pattern)
    if len(alternatives) > 1:
        return "{" + ",".join(relativize_pattern(one, root) for one in alternatives) + "}"
    pattern = from_git_bash(pattern.replace("\\", "/"))
    while pattern.startswith("./"):
        pattern = pattern[2:]
    parts = Path(pattern).parts
    spelt = [part.casefold() for part in parts]
    base_parts = [part.casefold() for part in root.parts]
    if not parts or not base_parts:
        return pattern
    matching = 0
    for i in range(len(base_parts)):
        suffix = base_parts[-(i + 1):]
        if len(parts) > i and spelt[:i + 1] == suffix:
            matching = i + 1
    if matching:
        rest = parts[matching:]
        # Forward slashes, never the platform separator: the result is matched
        # as a GLOB, and on Windows ``str(Path(...))`` produced "sub\\*.txt",
        # where the backslash is an escape rather than a separator. Measured:
        # "data/workspace/godot/*" found 0 files instead of 5.
        return "/".join(rest) if rest else "*"
    return pattern


def names_another_place(pattern: str, roots: Sequence[Path]) -> bool:
    """Whether *pattern* is an absolute path none of *roots* holds, so that it can match nothing."""
    return bool(roots) and all(Path(one).anchor for root in roots
                               for one in _expand_braces(relativize_pattern(pattern, root)))


@functools.lru_cache(maxsize=512)
def compile_glob(pattern: str, ignore_case: bool = True) -> "re.Pattern[str]":
    """Translate a glob into a regex that understands PATH SEPARATORS.

    ``fnmatch`` does not: its ``*`` matches slashes too, so ``a/**/b.py``
    silently requires an intermediate directory and ``a/*.py`` happily matches
    ``a/deep/b.py``. Measured on this repository, same query, same directory:
    ``src/agent_system/hooks/**/*.py`` found 0 matches while
    ``src/agent_system/hooks/*.py`` found 61 in 6 files. The idiomatic pattern
    — the one an agent writes — was the one that failed, and it failed
    silently.

    The rules follow git:

        ``**/``   zero OR MORE directories (this is the one fnmatch gets wrong)
        ``**``    anything, separators included
        ``*``     anything within one path segment
        ``?``     exactly one character, never a separator

    Case-insensitive by default, as the filename index before it was: an
    agent writes ``readme.md`` for ``README.md``, and a miss there reads as
    "the file does not exist". Exclude globs pass ``ignore_case=False``: there
    a loose match HIDES files, and ``**/build/**`` must not take a Unity or
    Unreal ``Build/`` source tree with it.

    ``{ts,tsx}`` is an alternative and ``[!a]`` a negated class, as in git and
    ripgrep. Both used to be taken literally: ``*.{ts,tsx}`` -- the example
    opencode puts in its tool description -- matched no file at all.
    """
    alternatives = _expand_braces(pattern)
    body = "|".join(_glob_regex(alternative) for alternative in alternatives)
    return re.compile("^(?:" + body + ")$", re.IGNORECASE if ignore_case else 0)


def _expand_braces(pattern: str) -> List[str]:
    """``a{b,c}d`` -> ``[abd, acd]``; an unclosed or comma-less brace stays literal."""
    depth, start = 0, -1
    for index, char in enumerate(pattern):
        if char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth:
            depth -= 1
            if depth == 0:
                inner = pattern[start + 1:index]
                parts, level, last = [], 0, 0
                for position, inner_char in enumerate(inner):
                    if inner_char == "{":
                        level += 1
                    elif inner_char == "}":
                        level -= 1
                    elif inner_char == "," and level == 0:
                        parts.append(inner[last:position])
                        last = position + 1
                if not parts:
                    continue  # "{x}" is no alternative
                parts.append(inner[last:])
                head, tail = pattern[:start], pattern[index + 1:]
                return [expanded for part in parts
                        for expanded in _expand_braces(head + part + tail)]
    return [pattern]


def _glob_regex(pattern: str) -> str:
    """One brace-free glob as a regex body (see :func:`compile_glob`)."""
    out: List[str] = []
    index, length = 0, len(pattern)
    while index < length:
        if pattern.startswith("**/", index):
            # Zero or more directories. Not "(?:[^/]+/)*": two of those in a
            # row ("**/" put in front of "**/.git/**") backtracked so hard
            # that the excludes were 1.2 of the 1.6 s a listing took.
            out.append("(?:.*/)?")
            index += 3
        elif pattern.startswith("**", index):
            out.append(".*")
            index += 2
        elif pattern[index] == "*":
            out.append("[^/]*")
            index += 1
        elif pattern[index] == "?":
            out.append("[^/]")
            index += 1
        elif pattern[index] == "[":
            content = index + 1
            negated = pattern[content:content + 1] in ("!", "^")
            if negated:
                content += 1
            # The first character of a class may be "]" itself ("[]a]").
            close = pattern.find("]", content + 1)
            if close == -1:
                out.append(re.escape(pattern[index]))
                index += 1
            else:
                out.append(("[^" if negated else "[") + pattern[content:close] + "]")
                index = close + 1
        else:
            out.append(re.escape(pattern[index]))
            index += 1
    return "".join(out)


def path_matches(rel: str, name: str, pattern: str,
                 ignore_case: bool = True) -> bool:
    """Whether a file matches the pattern.

    A pattern without a separator matches the FILE NAME at any depth — that is
    what makes ``*.py`` useful. A pattern with a separator is matched against
    the path relative to the search root, and once more with an implicit
    ``**/`` in front, so ``hooks/*.py`` still works from a root above it.
    """
    if "/" not in pattern:
        return compile_glob(pattern, ignore_case).match(name) is not None
    if compile_glob(pattern, ignore_case).match(rel) is not None:
        return True
    if pattern.startswith("**/"):
        return False   # already matched at any depth
    return compile_glob("**/" + pattern, ignore_case).match(rel) is not None


def _is_excluded(rel: str, name: str, excludes: Sequence[str]) -> bool:
    """Whether a path, RELATIVE to its search root, matches an exclude glob.

    Relative only. Matching the absolute path as well made the root's own
    ancestors count: a repository checked out under ``/srv/build/`` lost every
    file to the ``**/build/**`` exclude the coder harness configures.
    """
    by_name, by_path = _exclusion_matchers(tuple(excludes))
    return bool((by_name is not None and by_name.match(name))
                or (by_path is not None and by_path.match(rel)))


@functools.lru_cache(maxsize=64)
def _exclusion_matchers(excludes: Tuple[str, ...]
                        ) -> Tuple[Optional["re.Pattern[str]"], Optional["re.Pattern[str]"]]:
    """The exclude globs as two regexes: one for the name, one for the path.

    The same rules as :func:`path_matches`, case-sensitive, but one match per
    entry instead of two per pattern: the per-pattern loop was a third of a
    walk over the coder tree, ten patterns for each of 45.000 entries.
    """
    names: List[str] = []
    paths: List[str] = []
    for pattern in excludes:
        # "**/x/**" also excludes the directory x itself — which is what lets
        # the walker prune it instead of opening it.
        for variant in ([pattern, pattern[:-3]] if pattern.endswith("/**") else [pattern]):
            for alternative in _expand_braces(variant):
                if "/" not in alternative:
                    names.append(_glob_regex(alternative))
                else:
                    paths.append(_glob_regex(alternative))
                    if not alternative.startswith("**/"):
                        paths.append(_glob_regex("**/" + alternative))
    by_name = re.compile("^(?:" + "|".join(names) + ")$") if names else None
    by_path = re.compile("^(?:" + "|".join(paths) + ")$") if paths else None
    return by_name, by_path
