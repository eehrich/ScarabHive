"""Turning ``/skill-name some args`` into the message the agent receives.

The skill's body becomes the instruction of the turn: the text that ``always`` puts into a system prompt, started
by a person.

The placeholder rules are Claude Code's (its skills documentation, "Available
string substitutions"), because skills are meant to be portable between tools:

* ``$ARGUMENTS`` is replaced by everything after the skill name, as typed,
* ``$ARGUMENTS[N]`` and its shorthand ``$N`` take one argument by 0-based
  index -- ``$0`` is the first -- split shell-style (quoted groups stay
  together),
* ``$name`` takes the argument at the position of ``name`` in the skill's
  ``arguments`` frontmatter, and is empty when nothing was typed there,
* an indexed placeholder without an argument at its position stays as it is
  written, so a price like ``$100`` or a hex constant like ``$0180`` survives;
  one with a letter behind its digits (``$0F00``) is no placeholder at all,
* a single backslash before a placeholder (``\\$1.00``) keeps it literal and
  drops the backslash; a doubled one (``\\\\$1``) stays and does not escape,
* when no placeholder received an argument, the input is appended as
  ``ARGUMENTS: …``, or what the person typed would be lost without a word.
"""
from __future__ import annotations

import re
from typing import List, Sequence

from .registry import Skill

#: ``$ARGUMENTS[2]``, ``$ARGUMENTS`` and ``$2``; the longest form first, or ``$ARGUMENTS[2]`` would leave a ``[2]``.
#: All digits belong to the index and no word character may follow: ``$100`` is not ``$1`` and ``00``, nor is
#: ``$0F00`` ``$0`` and ``F00``.
_INDEXED = r"\$ARGUMENTS\[(?P<index>\d+)\]|\$ARGUMENTS\b|\$(?P<short>\d+)(?!\w)"

#: One word. A quoted group is one where the word opens with it or it is the whole value of a ``key=``; punctuation may
#: follow it. A quote that does not close is an ordinary character: "don't" is no error.
_WORD = re.compile(r"""(?P<key>[^\s"'=]*=)?(?:"(?P<double>[^"]*)"|'(?P<single>[^']*)')(?=[\s,;.:!?)\]]|\Z)|\S+""")


def split_arguments(arguments: str) -> List[str]:
    """Split an argument string into words: ``"two words"`` and ``key="two words"`` are one, without their quotes.

    Not shlex: its POSIX mode takes the backslashes out of a typed Windows path, its other one tears ``key="two words"``
    apart, and both raise on the apostrophe of ordinary prose.
    """
    return [_unquoted(match) for match in _WORD.finditer(arguments)]


def _unquoted(match: re.Match) -> str:
    quoted = match["double"] if match["double"] is not None else match["single"]
    return match[0] if quoted is None else (match["key"] or "") + quoted


def _pattern(names: Sequence[str]) -> re.Pattern:
    """The placeholders of a skill with the declared argument *names*."""
    forms = _INDEXED
    if names:
        # Longest first and no word character behind it: $issue must not take the front of $issue_id
        alternatives = "|".join(re.escape(n) for n in sorted(set(names), key=len, reverse=True))
        forms += rf"|\$(?P<name>{alternatives})(?!\w)"
    return re.compile(rf"(?P<escape>\\)?(?:{forms})")


def expand(body: str, arguments: str, names: Sequence[str] = ()) -> str:
    """Put *arguments* in the place of the placeholders in *body*; *names* are the skill's declared ``arguments``."""
    typed = arguments.strip()
    positional: Sequence[str] = split_arguments(arguments)
    position_of = {name: i for i, name in reversed(list(enumerate(names)))}
    received = False

    def replace(match: re.Match) -> str:
        token = match.group(0)
        if match.group("escape"):
            if match.start() > 0 and body[match.start() - 1] == "\\":
                # A doubled backslash escapes nothing and stays
                return "\\" + replace_token(match, token[1:])
            return token[1:]
        return replace_token(match, token)

    def replace_token(match: re.Match, token: str) -> str:
        nonlocal received
        name = match.groupdict().get("name")
        if name is not None:
            received = True  # also without a value
            offset = position_of[name]
            return positional[offset] if offset < len(positional) else ""
        index = match.group("index") or match.group("short")
        if index is None:
            received = received or bool(typed)
            return typed
        offset = int(index)
        if offset >= len(positional):
            return token
        received = True
        return positional[offset]

    expanded = _pattern(names).sub(replace, body)
    if not received and typed:
        expanded = f"{expanded.rstrip()}\n\nARGUMENTS: {typed}"
    return expanded


def invoke(skill: Skill, arguments: str = "") -> str:
    """The full message for *skill*, with *arguments* substituted."""
    return expand(skill.body(), arguments, skill.argument_names)
