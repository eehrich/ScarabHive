"""Text helpers of the edit primitive: line-ending spans, encodings, matching and the diagnosis of a miss."""
from __future__ import annotations

import asyncio
import bisect
import codecs
import difflib
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import regex as _regex

logger = logging.getLogger(__name__)

#: Typographic characters a model types plainly (and the other way round), each mapped to ONE character, so a
#: position in the translated text is the same position in the original.
_PLAIN_TYPOGRAPHY = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"', "«": '"', "»": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
    " ": " ", " ": " ", " ": " ", " ": " ",
})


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
    holds two of "\nq\n" although finditer sees one. Raises TimeoutError past _REGEX_SECONDS."""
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
        if m.end() > m.start():
            found.append(m)
        pos = m.start() + 1
    return found


def _occurrences(text: str, part: str) -> int:
    """How often ``part`` occurs in ``text``, overlapping matches included (str.count skips them)."""
    if not part:
        return len(text) + 1   # as str.count: an empty oldString is ambiguous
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
        hits.append(f"line {number}: {lines[number - 1][:200]}")
    return hits


async def _regex_replace(path: Path, content: str, old_string: str,
                         new_string: str) -> Union[Dict[str, Any], Tuple[int, str, Optional[int]]]:
    """A regex edit: the error answer, or (matches, new content, where the match starts in the LF view).

    The new content is built for exactly one match only; for more the caller refuses the edit."""
    # Matched on the LF view, so a pattern written with \n finds CRLF lines too; the edit
    # then goes back to the original span in that span's own line endings.
    try:
        pattern = _regex.compile(old_string.replace('\r\n', '\n'))
    except _regex.error as e:
        return {
            "status": "error",
            "error": f"oldString is not a valid regex: {e}",
            "error_type": "RegexError",
            "file_path": str(path),
        }
    flat_content = content.replace('\r\n', '\n')
    try:
        matches = await asyncio.to_thread(_nonempty_matches, pattern, flat_content)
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
    if len(matches) == 1:
        flat_at = matches[0].start()
        start, end = _lf_span_in_original(content, flat_at, matches[0].end())
        ending = _line_ending_at(content, start, end)
        new_content = (content[:start]
                       + new_string.replace('\r\n', '\n').replace('\n', ending)
                       + content[end:])
        return 1, new_content, flat_at
    return len(matches), content, None


def _whitespace_mismatch(path: Path, normalized_content: str, normalized_old_string: str) -> Optional[Dict[str, Any]]:
    """The answer for an oldString that matches the file once spaces and tabs are left out, else None."""
    # Check if it's only whitespace difference (informative error)
    stripped_content = normalized_content.replace(' ', '').replace('\t', '')
    stripped_old_string = normalized_old_string.replace(' ', '').replace('\t', '')

    if stripped_old_string not in stripped_content:
        return None
    # Content matches but whitespace differs - provide detailed analysis
    # Find the position where content matches
    pos = stripped_content.find(stripped_old_string)

    # Reconstruct position in original content
    char_count = 0
    for i, char in enumerate(normalized_content):
        if char not in (' ', '\t'):
            if char_count == pos:
                # Found start position - extract a few lines for comparison
                lines_before = normalized_content[:i].count('\n')
                start_line = max(0, lines_before)

                # Get the relevant lines from file
                file_lines = normalized_content.splitlines()
                search_lines = normalized_old_string.splitlines()

                if start_line < len(file_lines) and search_lines:
                    # Build corrected oldString with proper whitespace
                    corrected_lines = []
                    for j, search_line in enumerate(search_lines):
                        file_idx = start_line + j
                        if file_idx < len(file_lines):
                            file_line = file_lines[file_idx]
                            # Extract leading whitespace from file
                            file_leading = len(file_line) - len(file_line.lstrip())
                            file_ws = file_line[:file_leading]
                            # Apply to search line content
                            search_content = search_line.lstrip()
                            corrected_lines.append(file_ws + search_content)
                        else:
                            corrected_lines.append(search_line)

                    corrected_old_string = '\n'.join(corrected_lines)

                    # Show first mismatched line with detailed whitespace info
                    file_line = file_lines[start_line]
                    search_line = search_lines[0]

                    # Analyze whitespace
                    file_leading = len(file_line) - len(file_line.lstrip())
                    search_leading = len(search_line) - len(search_line.lstrip())

                    file_ws = file_line[:file_leading]
                    search_ws = search_line[:search_leading]

                    ws_details = f"Line {start_line + 1}: "
                    if file_leading != search_leading:
                        ws_details += f"Expected {file_leading} leading whitespace chars, got {search_leading}. "

                    file_tabs = file_ws.count('\t')
                    file_spaces = file_ws.count(' ')
                    search_tabs = search_ws.count('\t')
                    search_spaces = search_ws.count(' ')

                    if file_tabs != search_tabs or file_spaces != search_spaces:
                        ws_details += f"File has {file_tabs} tabs + {file_spaces} spaces, search has {search_tabs} tabs + {search_spaces} spaces."

                    logger.warning(f"String found with whitespace differences in {path}: {ws_details}")
                    return {
                        "status": "error",
                        "error": f"String not found with exact whitespace. {ws_details}",
                        "error_type": "WhitespaceMatchError",
                        "file_path": str(path),
                        "file_sample": file_line,
                        "search_sample": search_line,
                        "corrected_old_string": corrected_old_string,
                        "hint": "Whitespace (spaces/tabs) doesn't match exactly. Use the 'corrected_old_string' value for oldString parameter."
                    }
                break
            char_count += 1

    # Fallback if detailed analysis fails
    logger.warning(f"String found with whitespace differences in {path}")
    return {
        "status": "error",
        "error": "String not found with exact whitespace. Content matches but spaces/tabs differ.",
        "error_type": "WhitespaceMatchError",
        "file_path": str(path),
        "hint": "Whitespace (spaces/tabs) doesn't match exactly. Copy the exact indentation from the file."
    }


async def _not_found(path: Path, old_string: str, normalized_content: str, normalized_old_string: str,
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

    # True not found. difflib compares every line: off the event loop.
    closest = await asyncio.to_thread(_closest_lines, normalized_content, normalized_old_string)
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
    # A retry of an edit that went through (a timeout, a lost answer) finds only its result. Said
    # beside "not found", never instead of it, and only for a newString that is more than a word.
    new_text = normalized_new_string.strip()
    if (new_text != normalized_old_string.strip() and new_text in normalized_content
            and ('\n' in new_text or len(new_text) >= 12)):
        result["new_string_present"] = True
        result["hint"] = ("newString is already in the file: the edit may have been made already. "
                          "Read the file before editing again.")
    return result


def _new_text_lines(content: str, old_string: str, new_string: str, flat_at: Optional[int]) -> list[int]:
    """Where the new text now stands: first and last line, 1-indexed.

    Compared line by line instead, every line after an inserted one
    counted as modified -- measured up to 53k characters of line
    numbers in one answer, 28 of 133 answers over 2k."""
    flat = content.replace('\r\n', '\n')
    added = new_string.replace('\r\n', '\n')
    # Newlines the new text opens with end the line before it: it
    # starts that many lines further down. A closing newline ends its
    # last line, it does not start another.
    lead = len(added) - len(added.lstrip('\n'))
    if flat_at is None:
        flat_at = max(flat.find(old_string.replace('\r\n', '\n')), 0)
    first = flat.count('\n', 0, flat_at) + 1 + lead
    added = added[lead:]
    added = added[:-1] if added.endswith('\n') else added
    return [first, first + added.count('\n')]
