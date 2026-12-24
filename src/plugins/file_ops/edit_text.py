"""Text helpers of the edit primitive: line-ending spans, encodings, matching and the diagnosis of a miss."""
from __future__ import annotations

import bisect
import codecs
import difflib
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import regex as _regex

from agent_system.llm.text_sanitizer import sanitize_for_llm

logger = logging.getLogger(__name__)

#: Typographic characters a model types plainly (and the other way round), each mapped to ONE character, so a
#: position in the translated text is the same position in the original.
_PLAIN_TYPOGRAPHY = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"', "«": '"', "»": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
    " ": " ", " ": " ", " ": " ", " ": " ",
})


#: A byte that is no UTF-8, as an edit reads it (surrogateescape) and writes it back.
_DAMAGED = re.compile("[\udc80-\udcff]")
#: The text of a file sanitize_for_llm gets to see: JSON has escaped the control characters of a result before
#: (the model reads \u0001), and a damaged byte is no character.
_SANITIZED = re.compile("[^\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f\udc80-\udcff]+")
#: Characters _visible takes at a time, up to the next line end.
_VISIBLE_CHUNK = 65536
#: Lines named where an oldString fits in several places.
_LINES_NAMED = 10

#: Beyond this many lines the closest-line hint is skipped: difflib compares every line.
_CLOSEST_LINES_MAX_FILE_LINES = 20000


def _lf_span_in_original(content: str, start: int, end: int) -> tuple[int, int]:
    """Where [start, end) of ``content`` with every CRLF read as LF lies in ``content`` itself."""
    collapsed: list[int] = []      # each CRLF's position in the LF view
    index = content.find("\r\n")
    while index != -1:
        collapsed.append(index - len(collapsed))
        index = content.find("\r\n", index + 2)
    # A CRLF before a position adds its \r; one AT the end position belongs to the span only if its \n does.
    return start + bisect.bisect_left(collapsed, start), end + bisect.bisect_left(collapsed, end)


def _line_ending_at(content: str, start: int, end: int) -> str:
    """The line ending new text takes where it replaces content[start:end]: that of the span, else of its line,
    else of the file."""
    span = content[start:end]
    if "\n" in span:
        return "\r\n" if "\r\n" in span else "\n"
    after = content.find("\n", end)
    if after != -1:
        return "\r\n" if after > 0 and content[after - 1] == "\r" else "\n"
    return "\r\n" if "\r\n" in content else "\n"


def _utf16_codec(path: Path) -> Optional[str]:
    """The codec of a file that starts with a UTF-16 BOM -- the one that keeps the BOM as a character, so a
    rewrite keeps the byte order -- else None."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(2)
    except OSError:
        return None
    return {codecs.BOM_UTF16_LE: "utf-16-le", codecs.BOM_UTF16_BE: "utf-16-be"}.get(head)


#: Wall clock a regex edit may take on one file. The stdlib `re` holds the GIL for a whole match, so a
#: pattern that backtracks badly froze every run in the process even off the event loop; `regex` releases
#: the GIL (concurrent) and stops at a deadline.
_REGEX_SECONDS = 5.0


def _nonempty_matches(pattern: Any, text: str) -> list:
    """Every non-empty match, overlapping ones included -- the exact path counts them too, and "q\nq\nq\n"
    holds two of "\nq\n" although finditer sees one. Not one that ends within the match before it: "0 retries"
    is the tail of the "10 retries" that \\d+ found, no second place. Raises TimeoutError past _REGEX_SECONDS."""
    found: list = []
    deadline = time.monotonic() + _REGEX_SECONDS
    pos = 0
    while pos <= len(text):
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        m = pattern.search(text, pos, concurrent=True, timeout=left)
        if m is None:
            break
        if m.end() > m.start() and (not found or m.end() > found[-1].end()):
            found.append(m)
        pos = m.start() + 1
    return found


def _occurrences(text: str, part: str) -> int:
    """How often ``part`` occurs in ``text``, overlapping matches included (str.count skips them)."""
    if not part:
        return len(text) + 1   # as str.count
    count, at = 0, text.find(part)
    while at != -1:
        count += 1
        at = text.find(part, at + 1)
    return count


def _closest_lines(content: str, wanted: str, count: int = 3) -> list[str]:
    """The lines of ``content`` most like the first non-blank line of ``wanted``, as "line N: text".

    Lines split at \\n only: splitlines() also splits at form feeds and U+2028, and its numbers were not
    read_file's."""
    probe = next((line.strip() for line in wanted.split("\n") if line.strip()), "")
    lines = content.split("\n")
    if not probe or len(lines) > _CLOSEST_LINES_MAX_FILE_LINES:
        return []
    stripped = [line.strip() for line in lines]
    found = difflib.get_close_matches(probe, stripped, n=count, cutoff=0.6)
    hits = []
    for text in dict.fromkeys(found):
        number = stripped.index(text) + 1
        hits.append(f"line {number}: {_shown(lines[number - 1][:200])}")
    return hits


def _shown(text: str) -> str:
    """``text`` as read_file shows it: a damaged byte as the replacement character."""
    return _DAMAGED.sub("\ufffd", text)


def _regex_span(path: Path, flat: str, old_string: str) -> Union[Dict[str, Any], Tuple[int, int]]:
    """Where the one match of the pattern lies in ``flat``, the file with \\n line endings -- a pattern written
    with \\n finds CRLF lines too -- or the error answer."""
    try:
        pattern = _regex.compile(old_string.replace('\r\n', '\n'))
    except _regex.error as e:
        return {
            "status": "error",
            "error": f"oldString is not a valid regex: {e}",
            "error_type": "RegexError",
            "file_path": str(path),
        }
    try:
        matches = _nonempty_matches(pattern, flat)
    except TimeoutError:
        return {
            "status": "error",
            "error": f"The regex took over {_REGEX_SECONDS:g} s on this file and was stopped.",
            "error_type": "RegexError",
            "file_path": str(path),
            "hint": "Use a narrower pattern: no repeated group whose branches overlap, such as (a|aa)+.",
        }
    if not matches:
        return {
            "status": "error",
            "error": "The regex matches no text in the file.",
            "error_type": "StringNotFoundError",
            "file_path": str(path),
            "hint": "Read the file and loosen the pattern; escape regex characters such as . ( [ \\ "
                    "that are meant literally.",
        }
    if len(matches) > 1:
        return _ambiguous(path, len(matches))
    return matches[0].span()


def _exact_span(path: Path, content: str, flat: str, old_string: str,
                new_string: str) -> Union[Dict[str, Any], Tuple[int, int]]:
    """Where the one occurrence of ``old_string`` lies in ``flat``, the file with \\n line endings, or the error
    answer. Counted there: the model writes \\n for both, so a place with CRLF is as good a match as one with LF."""
    wanted = old_string.replace('\r\n', '\n')
    if '\r\n' in old_string and _occurrences(content, old_string) == 1:   # it names the CRLF place itself
        at = content.find(old_string)
        start = at - content.count('\r\n', 0, at + 1)
        return start, start + len(wanted)
    count = _occurrences(flat, wanted)
    if count > 1:
        return _ambiguous(path, count)
    if count == 0:
        return _not_found(path, old_string, flat, wanted, new_string.replace('\r\n', '\n'))
    start = flat.find(wanted)
    return start, start + len(wanted)


def _ambiguous(path: Path, count: int) -> Dict[str, Any]:
    # The schema promises ONE occurrence and asks for a unique oldString.
    # Replacing all of them edited places the model never looked at.
    return {
        "status": "error",
        "error": (f"oldString occurs {count} times in the file. "
                  "Include more surrounding lines so it matches exactly once."),
        "error_type": "AmbiguousMatchError",
        "file_path": str(path),
        "occurrences": count
    }


def edited(path: Path, content: str, old_string: str, new_string: str,
           regex: bool) -> Union[Dict[str, Any], Tuple[str, Dict[str, Any]]]:
    """``content`` with the one place ``old_string`` names replaced, and what changed -- or the error answer.

    Blocking work on the whole text, for a worker thread. Matched on the LF view of the file, applied to the span
    in the file itself: only that changes, in its own line endings, so a file with mixed ones keeps them."""
    visible = _visible(content)
    if not old_string and visible:   # in an empty file the empty text is all there is, and the edit fills it
        return {
            "status": "error",
            "error": "oldString is empty: send the text to replace. To add text, quote the line it goes next to and "
                     "repeat that in newString.",
            "error_type": "ValidationError",
            "file_path": str(path),
        }
    flat = content.replace('\r\n', '\n')
    added = new_string.replace('\r\n', '\n')
    if visible == content:
        place = None
    elif not old_string:   # nothing in it a read shows, a BOM say: the text goes behind that
        place = (len(flat), len(flat), added, len(flat), 0)
    else:
        place = _place_in_visible(path, visible, flat, old_string, new_string, added, regex)
    if place is None:
        span = (_regex_span(path, flat, old_string) if regex
                else _exact_span(path, content, flat, old_string, new_string))
        place = span if isinstance(span, dict) else (*span, added, span[0], 0)
    if isinstance(place, dict):
        return place
    flat_start, flat_end, put, first, unseen = place
    start, end = _lf_span_in_original(content, flat_start, flat_end)
    new_content = content[:start] + put.replace('\n', _line_ending_at(content, start, end)) + content[end:]
    if new_content == content:
        return _nothing_changes(path)
    changes: Dict[str, Any] = {"replacements": 1, "lines": _new_text_lines(flat, added, first)}
    if unseen:
        changes["note"] = (f"The replaced text also held {unseen} invisible character(s) no tool result shows; "
                           "they went with it.")
    return new_content, changes


# --- a file with characters no tool result shows --------------------------------------------------------------------

def _visible(text: str) -> str:
    """``text`` as the model reads it in a tool result: the agent loop takes invisible characters out of every one.
    Some whole lines at a time, so a large file does not hold the interpreter lock for long."""
    parts, start = [], 0
    while start < len(text):
        end = text.find('\n', start + _VISIBLE_CHUNK) + 1 or len(text)
        parts.append(_SANITIZED.sub(lambda part: sanitize_for_llm(part[0]), text[start:end]))
        start = end
    return ''.join(parts)


def _place_in_visible(path: Path, visible: str, flat: str, old_string: str, new_string: str, added: str,
                      regex: bool) -> Union[None, Dict[str, Any], Tuple[int, int, str, int, int]]:
    """Where an edit of a file with invisible characters goes: (start, end, the text to put there, where the old
    text starts, the invisible characters lost), positions in ``flat``. The error answer, or None: search the file
    itself -- for an oldString that names such characters, and where the two texts cannot be laid side by side.

    Only what differs between old and new text is replaced: the invisible characters beside it (direction marks of
    a Hebrew line) are the file's, and the caller cannot repeat what it was not shown."""
    seen = visible.replace('\r\n', '\n')
    wanted = old_string if regex else _visible(old_string)
    if wanted != old_string and _occurrences(flat, old_string.replace('\r\n', '\n')) == 1:
        return None
    span = (_regex_span(path, seen, wanted) if regex
            else _exact_span(path, visible, seen, wanted, new_string) if wanted else None)
    if span is None:
        return None
    if isinstance(span, dict):
        if span["error_type"] != "StringNotFoundError":
            return span
        if regex:
            itself = _regex_span(path, flat, old_string)
            named = not isinstance(itself, dict) or itself["error_type"] != "StringNotFoundError"
        else:
            named = _occurrences(flat, old_string.replace('\r\n', '\n')) > 0
        return None if named else span
    start, end = span
    lines = flat.split('\n')
    if len(lines) != seen.count('\n') + 1:
        return None
    first = _in_file(lines, seen, start)
    old = seen[start:end]
    before = len(os.path.commonprefix([old, added]))
    after = len(os.path.commonprefix([old[before:][::-1], added[before:][::-1]]))
    start, end = start + before, end - after
    if start < end:
        at, to = _in_file(lines, seen, start), _after(_in_file(lines, seen, end - 1))
    else:   # an insertion: right behind the character before it
        at = to = _after(_in_file(lines, seen, start - 1)) if before else first
    if first is None or at is None or to is None:
        return None
    return at, to, added[before:len(added) - after], first, (to - at) - (end - start)


def _after(position: Optional[int]) -> Optional[int]:
    return None if position is None else position + 1


def _in_file(lines: list[str], seen: str, index: int) -> Optional[int]:
    """Where the character ``seen[index]`` stands in the file of these ``lines``; None where its line is spelled
    otherwise. Line by line: what is invisible is never a line end."""
    number = seen.count('\n', 0, index)
    begin = seen.rfind('\n', 0, index) + 1
    line = lines[number]
    line_at = sum(map(len, lines[:number])) + number
    if index == len(seen) or seen[index] == '\n':
        return line_at + len(line)
    # Equal runs are compared as slices, doubled and halved: character by character a line of megabytes takes seconds.
    at, left = 0, index + 1 - begin
    while left:
        step = 64
        while step <= left and line[at:at + step] == seen[begin:begin + step]:
            at, begin, left, step = at + step, begin + step, left - step, step * 2
        while step := step // 2:
            if step <= left and line[at:at + step] == seen[begin:begin + step]:
                at, begin, left = at + step, begin + step, left - step
        if left:   # line[at] is not shown
            at += 1
            if at >= len(line):
                return None
    return line_at + at - 1


def _nothing_changes(path: Path) -> Dict[str, Any]:
    return {
        "status": "error",
        "error": "newString is the text the file already has there: nothing would change.",
        "error_type": "ValidationError",
        "file_path": str(path),
    }


def _at_nonblank(text: str, number: int) -> int:
    """Where the character of ``text`` stands that has ``number`` others before it, spaces and tabs not counted.

    By halving, each step counted by str.count: a loop over the characters of a large file takes seconds."""
    low, high = number, len(text) - 1
    while low < high:
        middle = (low + high) // 2
        if middle + 1 - text.count(' ', 0, middle + 1) - text.count('\t', 0, middle + 1) > number:
            high = middle
        else:
            low = middle + 1
    return low


def _whitespace_mismatch(path: Path, flat: str, wanted: str) -> Optional[Dict[str, Any]]:
    """The answer for an oldString that matches the file once spaces and tabs are left out, else None."""
    bare_content = flat.replace(' ', '').replace('\t', '')
    bare = wanted.replace(' ', '').replace('\t', '')
    if not bare.strip():
        return None   # blanks alone fit everywhere
    count = _occurrences(bare_content, bare)
    if count == 0:
        return None
    at = bare_content.find(bare)
    if count > 1:
        numbers = []
        while at != -1 and len(numbers) < _LINES_NAMED:
            numbers.append(bare_content.count('\n', 0, at) + 1)
            at = bare_content.find(bare, at + 1)
        lines = ", ".join(map(str, dict.fromkeys(numbers))) + (", ..." if count > len(numbers) else "")
        return {
            "status": "error",
            "error": f"String not found with exact whitespace: with other spaces or tabs it is in the file "
                     f"{count} times (lines {lines}).",
            "error_type": "WhitespaceMatchError",
            "file_path": str(path),
            "occurrences": count,
            "hint": "Whitespace (spaces/tabs) doesn't match exactly. Read the place you mean and copy its exact text, "
                    "with enough lines around it to match once.",
        }

    # The file's own text for the same characters; blanks at its ends where oldString has some there, too.
    start = _at_nonblank(flat, at)
    end = _at_nonblank(flat, at + len(bare) - 1) + 1
    if wanted[0] in ' \t':
        while start > 0 and flat[start - 1] in ' \t':
            start -= 1
    if wanted[-1] in ' \t':
        while end < len(flat) and flat[end] in ' \t':
            end += 1
    found = flat[start:end]
    first = flat.count('\n', 0, start) + 1
    step, has, sent = next((i, a, b) for i, (a, b) in enumerate(zip(found.split('\n'), wanted.split('\n'))) if a != b)
    line_start = flat.rfind('\n', 0, start) + 1 if step == 0 else start + sum(map(len, found.split('\n')[:step])) + step
    line_end = flat.find('\n', line_start)
    result = {
        "status": "error",
        "error": f"String not found with exact whitespace. Line {first + step} has {_shown(has)[:80]!r}, oldString "
                 f"has {sent[:80]!r}: spaces or tabs differ.",
        "error_type": "WhitespaceMatchError",
        "file_path": str(path),
        "file_sample": _shown(flat[line_start:line_end if line_end != -1 else len(flat)])[:200],
        "search_sample": sent[:200],
        "corrected_old_string": found,
        "hint": "Whitespace (spaces/tabs) doesn't match exactly. Send 'corrected_old_string' as oldString; newString "
                "then takes the place of exactly that text.",
    }
    logger.info("String found with whitespace differences in %s, line %d", path, first + step)
    return result


def _not_found(path: Path, old_string: str, normalized_content: str, normalized_old_string: str,
               normalized_new_string: str) -> Dict[str, Any]:
    """The answer for an oldString the file does not hold, with what comes closest."""
    whitespace = _whitespace_mismatch(path, normalized_content, normalized_old_string)
    if whitespace is not None:
        return whitespace

    # Typographic quotes, dashes or spaces where oldString has plain ones (or the other way
    # round). Not applied: the replacement would silently swap the file's characters.
    plain_content = normalized_content.translate(_PLAIN_TYPOGRAPHY)
    plain_old = normalized_old_string.translate(_PLAIN_TYPOGRAPHY)
    if plain_old and _occurrences(plain_content, plain_old) == 1:
        at = plain_content.find(plain_old)
        return {
            "status": "error",
            "error": "String not found with exact characters: the file has different quotes, "
                     "dashes or spaces there.",
            "error_type": "CharacterMatchError",
            "file_path": str(path),
            "corrected_old_string": normalized_content[at:at + len(plain_old)],
            "hint": "Use 'corrected_old_string' as oldString, and keep the file's characters "
                    "in newString."
        }

    # True not found.
    closest = _closest_lines(normalized_content, normalized_old_string)
    result: Dict[str, Any] = {
        "status": "error",
        "error": f"String not found in file: {old_string[:50]}...",
        "error_type": "StringNotFoundError",
        "file_path": str(path),
        "hint": "String does not exist in file. Check spelling and ensure you have the correct content."
    }
    if closest:
        result["closest_lines"] = closest
        result["hint"] = ("String does not exist in file. The closest lines are in "
                          "'closest_lines': read around them and copy the exact text.")
    if '\ufffd' in old_string and _DAMAGED.search(normalized_content):
        result["hint"] = ("The replacement characters (U+FFFD) read_file showed stand for damaged bytes of the file: "
                          "leave them out of oldString and quote the text beside them. An edit keeps the bytes.")
    # A retry of an edit that went through (a timeout, a lost answer) finds only its result. Said
    # beside "not found", never instead of it, and only for a newString that is more than a word.
    new_text = normalized_new_string.strip()
    if (new_text != normalized_old_string.strip() and new_text in normalized_content
            and ('\n' in new_text or len(new_text) >= 12)):
        result["new_string_present"] = True
        result["hint"] = ("newString is already in the file: the edit may have been made already. "
                          "Read the file before editing again.")
    return result


def _new_text_lines(flat: str, added: str, at: int) -> list[int]:
    """Where the new text now stands: first and last line, 1-indexed. ``flat`` and ``added`` with \\n line endings,
    ``at`` where the old text starts in ``flat``.

    Compared line by line instead, every line after an inserted one
    counted as modified -- measured up to 53k characters of line
    numbers in one answer, 28 of 133 answers over 2k."""
    # Newlines the new text opens with end the line before it: it
    # starts that many lines further down. A closing newline ends its
    # last line, it does not start another.
    lead = len(added) - len(added.lstrip('\n'))
    first = flat.count('\n', 0, at) + 1 + lead
    added = added[lead:]
    added = added[:-1] if added.endswith('\n') else added
    return [first, first + added.count('\n')]
