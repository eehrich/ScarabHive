"""Index-free file and text search: ripgrep, and the pruning walk behind it.

WHY THERE IS NO INDEX HERE
==========================
The previous implementation built an in-memory filename+word index and every
search AWAITED it. Measured on this repo with the coder harness config (four
allowed roots, the last of them the repository itself): one
``search_files("**/agent_continuation/**")`` had not returned after 150
seconds. The same glob without the index takes under a second. The index was
not slow because it was badly written — it was reading 152.664 files / 127 GB
before answering a question about six paths.

Two properties of the old design made it worse than its size suggests:

* exclusions were applied to the RESULT of the walk, so an excluded directory
  was still descended into. Pruning has to happen before the descent or it
  saves nothing.
* overlapping roots were walked once each. ``.`` contains ``src/``, so the same
  tree was indexed several times per instance.

Both are fixed here: roots are deduplicated, and the walker prunes directories
on the way down. The index itself stays in ``index_pass.py``, used by semantic
search alone — that one genuinely needs a corpus.

RIPGREP, AND THE WALKER BEHIND IT
=================================
ripgrep was built once, measured at 0.8 s against the walker's 0.8 s, and
removed: the speed was not where the cost was, and a second engine was a
second set of answers. That measurement aged. On 12.11.2026 the coder harness
tree held 45.920 files -- nine checkouts of this repository under
data/workspace -- and a grep that matched nothing took 24 s warm and 251 s
cold in the walker, against 0.8 s in ripgrep. The coder runs one grep before
every turn (tool_preload), so that was the wait on every message.

So ``grep`` and ``find_files`` run ripgrep when ``ripgrep.locate`` finds one,
and the walker when it does not. The second set of answers is what the old
attempt got wrong, and every way it got them wrong is closed here rather than
lived with:

* globs: an include pattern is never handed to ripgrep. A positive
  ``--glob`` there is a whitelist that overrides the ignore files and the
  hidden-file rule -- measured: ``*`` brought a gitignored log back. ripgrep
  lists, :func:`path_matches` decides; the excludes go to ripgrep (a negative
  glob can only drop) and are checked once more on every hit;
* ignore files: both read ``.gitignore``, ``.ignore`` and ``.rgignore`` in
  every directory, none above the search root, none global, with or without
  a ``.git`` (``--no-require-git --no-ignore-parent --no-ignore-global
  --no-ignore-exclude``), in ripgrep's precedence (:func:`walk_rules._ignored`),
  the walker each file as git does (:mod:`ignore_rules`);
* hidden: a dot name, and on Windows the hidden attribute, which ripgrep
  honours as well; what a ``!rule`` brings back of them there is dropped;
* line ends: a line ends at LF only, as read_file counts, and the CRs before
  it belong to the end. ripgrep gets its anchors written that way
  (:data:`textsearch_rg._RG_ANCHORS`); a UTF-8 BOM is not part of line 1 on
  either engine;
* binary files: ripgrep reads them as text (``--text``) and a hit goes
  through :func:`text_sniff.is_searchable` like a walked file -- left to itself, ripgrep
  drops a file with a NUL byte without a word, and ``--binary`` turned the
  NUL into a line break, which moved every later line number;
* non-UTF-8 lines arrive as bytes in ripgrep's JSON and are decoded as
  read_file shows them (``text_sniff.single_byte_codec``), damaged UTF-8 without the
  broken bytes; a non-ASCII letter of the query is also looked for as the
  byte latin-1 and cp1252 write (:func:`textsearch_rg._rg_query`); a UTF-16
  file is read by its BOM on both;
* a regex ripgrep's dialect rejects (look-around, back references) is answered
  by the walker, not with "0 matches"; ``\\<``, ``\\>``, ``[[:`` and ``(?x)``
  mean something else in each dialect and go to the walker too, and every line
  ripgrep reports is held against Python's reading of the query, which is
  stopped when it falls behind (:mod:`line_regex`);
* an include pattern lists its files first (through the same filters as
  search_files), and ripgrep reads exactly those -- so ``total_files`` counts
  what the include names, not the whole tree;
* links: ripgrep follows them (``--follow``), and a hit behind a linked
  directory, or a linked file whose target lies outside the sandbox, is
  dropped -- the walker never enters the one and never yields the other;
* order: both sort their hits, so a search that collects fewer than its
  ceiling answers the same on either engine and after every restart.

What is left differs on purpose: ripgrep cannot say how many files it skipped
for size, so that note exists only on the walker; and it counts the binary
files that held a match, where the walker counts every binary file it met.
``--follow`` has a price the walker does not pay: ripgrep walks a linked directory and
the hits from it are dropped afterwards, so a link to a large tree costs its
walk (none in the coder tree on 12.11.2026).

The functions here are synchronous and walk the disk. Callers in an event loop
must run them in a worker thread: with ``include_ignored`` a walk over this
repository takes around 15 s, and a blocked loop stalls every other tool call
of the server for that long.

WHAT THIS REPORTS THAT OTHERS DO NOT
====================================
Every comparable agent tool reports truncation, and none of them reports why a
file was never looked at. That is the difference between "there is no such
code" and "the code is there, behind an ignore rule" — and the model cannot
tell them apart from an empty result. So every answer here carries ``skipped``:
which filters were active, and whether anything was cut off. When a search
finds nothing while filters were on, that is stated in the answer instead of
being left to look like absence.

WHERE THE PARTS LIVE
====================
This module holds find_files, grep and list_directory and the walk-based grep.
Beside it: search_globs (patterns and excludes), text_sniff (text or binary,
and the codec), ignore_rules (what one ignore file says), walk_rules (ignore
files, hidden entries, the secret seam), file_walk (the walk), line_regex (a
regex over lines, in bounded time), search_hits (the report and a hit's entry)
and textsearch_rg (the ripgrep path).
"""

from __future__ import annotations

import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from . import ripgrep, walk_rules
from .file_walk import walk_files
from .line_regex import MATCH_SECONDS, LineRegex, RegexTooSlow
from .search_globs import _is_excluded  # noqa: F401 -- a caller outside the plugin imports it from here
from .search_globs import path_matches, relativize_pattern
from .search_hits import SearchReport, _match_entry, sub_roots
from .text_sniff import SNIFF_BYTES, codec_of, is_searchable, is_utf16
from .textsearch_rg import _find_with_rg, _grep_with_rg, _RipgrepFailed
from .walk_rules import _hidden

logger = logging.getLogger(__name__)
#: Never worth descending into for a code search. Pruned by the walker.
DEFAULT_EXCLUDES: Tuple[str, ...] = (
    "**/.git/**",
    "**/__pycache__/**",
    "**/node_modules/**",
    "**/.venv/**",
    "**/*.pyc",
    "**/*.min.js",
    "**/*.min.css",
    "**/*.map",
)

#: Pruned even under include_ignored.
ALWAYS_EXCLUDED: Tuple[str, ...] = ("**/.git/**",)

#: Largest file grep opens when the caller sets no ceiling of its own; keeps
#: the search from paging in a database.
_DEFAULT_MAX_FILE_BYTES = 8 * 1024 * 1024


#: Hits collected before sorting, at least. A search that finds fewer answers
#: the same on both engines; one that finds more is cut, says so, and the cut
#: may fall differently.
_COLLECT_AT_LEAST = 1000

#: Pass ``rg=USE_LOCATED`` (the default) to search with whatever
#: ``ripgrep.locate()`` finds; None forces the walker.
USE_LOCATED = "located"

#: Outside a character class: syntax both dialects accept and read differently
#: (a word boundary to ripgrep, a literal "<" to Python).
_DIALECT_TOKENS = ("\\<", "\\>")
#: Inside one: ripgrep's POSIX classes, nested classes and set operations,
#: all of them plain characters to Python ("[_[:alnum:]]" is "_", "[", ":"...).
_CLASS_TOKENS = ("[", "&&", "--", "~~")
#: A repeat to ripgrep, plain text to Python -- the initialiser "{ 1, 2 }" of a C array.
_BLANKS_IN_REPEAT = re.compile(r"\{(?=[^}]*\s)[\d,\s]*\d[\d,\s]*\}")


def _reads_differently(query: str, flags: int) -> bool:
    """Whether ripgrep would read the regex *query* otherwise than Python.

    ``accept`` drops a line ripgrep reports and Python would not; a line that
    ripgrep never reports it cannot bring back -- so these go to the walker.
    Under (?x) ripgrep leaves out the blanks in a class as well.
    """
    if flags & re.VERBOSE or any(token in query for token in _DIALECT_TOKENS):
        return True
    index, inside = 0, False
    while index < len(query):
        char = query[index]
        if char == "\\":
            index += 2
            continue
        if not inside and char == "[":
            inside = True
            index += 1
            if query[index:index + 1] == "^":
                index += 1
            if query[index:index + 1] == "]":
                index += 1   # a "]" first in a class is literal
            continue
        if not inside and char == "{" and _BLANKS_IN_REPEAT.match(query, index):
            return True
        if inside:
            if char == "]":
                inside = False
            elif any(query.startswith(token, index) for token in _CLASS_TOKENS):
                return True
        index += 1
    return False


def deduplicate_roots(roots: Sequence[Path]) -> List[Path]:
    """Drop every root that another root already contains.

    ``[., src, src/plugins/coder/skills, data/workspace]`` becomes ``[.]``.
    Without this the same tree is searched once per entry, which is where a
    fourfold walk of the repository came from.
    """
    resolved = []
    for root in roots:
        try:
            resolved.append(Path(root).resolve())
        except OSError:
            continue
    kept: List[Path] = []
    # Deterministic: ties used to be broken by set iteration order, which
    # depends on the per-process string hash seed. Measured — five processes,
    # five orders — and with a truncated result that means the same query
    # answers differently after a restart.
    for root in sorted(set(resolved), key=lambda p: (len(p.parts), str(p))):
        if any(root == other or other in root.parents for other in kept):
            continue
        kept.append(root)
    return kept


def _begin(roots: Sequence[Path], excludes: Sequence[str], include_ignored: bool,
           include_hidden: bool) -> Tuple[List[Path], List[Path], Sequence[str], bool, "SearchReport"]:
    """What both searches start from: (deduplicated roots, configured roots, excludes, hidden, report)."""
    # The configured roots, kept BEFORE the collapse: a directory that the
    # configuration named as searchable must not be hidden by an ignore rule
    # inherited from an ancestor root.
    configured = [Path(r).resolve() for r in roots]
    deduplicated = deduplicate_roots(roots)
    if include_ignored:
        # "Search everything" has to mean everything. Lifting only the
        # .gitignore rules while the configured excludes kept filtering made
        # the answer say "pass include_ignored=true" to a caller who already
        # had — measured on a file under node_modules/. Hidden files count as
        # filtered too: the note offers include_ignored for them as well.
        #
        # .git stays pruned: compressed objects and packfiles are never what
        # a search is looking for, and walking them is pure cost.
        excludes = ALWAYS_EXCLUDED
        include_hidden = True
    report = SearchReport(
        excluded_patterns=list(excludes),
        hidden_files_skipped=not include_hidden,
    )
    return deduplicated, configured, excludes, include_hidden, report


def _collect_ceiling(max_results: int) -> int:
    """How many hits a search gathers before it sorts and cuts (see _COLLECT_AT_LEAST)."""
    return max(max_results * 10, _COLLECT_AT_LEAST)


def find_files(
    roots: Sequence[Path],
    pattern: str,
    *,
    max_results: int = 50,
    excludes: Sequence[str] = DEFAULT_EXCLUDES,
    include_ignored: bool = False,
    include_hidden: bool = False,
    rg: Optional[str] = USE_LOCATED,
) -> Dict[str, Any]:
    """Files whose path matches *pattern*, searched under the allowed roots."""
    roots, configured, excludes, include_hidden, report = _begin(
        roots, excludes, include_ignored, include_hidden)
    ceiling = _collect_ceiling(max_results)
    binary = ripgrep.locate() if rg == USE_LOCATED else rg
    if binary and not ripgrep.still_trusted(binary):
        binary = None
    found: Optional[List[str]] = None
    engine = "python"
    if binary:
        try:
            found = _find_with_rg(binary, roots, configured, pattern, ceiling,
                                  excludes, include_hidden, include_ignored)
            engine = "ripgrep"
        except _RipgrepFailed as exc:
            logger.info("FILE_OPS: ripgrep could not list files (%s) -- walking in Python", exc)
    if found is None:
        found = []
        for root in roots:
            if len(found) > ceiling:
                break
            if not root.exists():
                continue
            local_pattern = relativize_pattern(pattern, root)
            for path in walk_files(root, excludes, include_hidden=include_hidden,
                                   respect_ignore=not include_ignored,
                                   protected=sub_roots(root, configured),
                                   allowed=roots):
                rel = path.relative_to(root).as_posix()
                if path_matches(rel, path.name, local_pattern):
                    found.append(str(path))
                    if len(found) > ceiling:
                        break

    # One more than asked for decides truncation: collecting exactly
    # max_results cannot tell "there were more" from "that was all", and the
    # answer then tells the caller to narrow a pattern that was already complete.
    report.respected_ignore_files = not include_ignored
    report.truncated = len(found) > max_results
    return {
        "status": "success",
        "files": sorted(found)[:max_results],
        "total_found": min(len(found), max_results),
        "truncated": report.truncated,
        "skipped": report.as_dict(len(found)),
        "engine": engine,
    }


def grep(
    roots: Sequence[Path],
    query: str,
    *,
    is_regex: bool = False,
    case_sensitive: bool = False,
    include_pattern: Optional[str] = None,
    context_lines: int = 2,
    max_results: int = 100,
    excludes: Sequence[str] = DEFAULT_EXCLUDES,
    include_ignored: bool = False,
    include_hidden: bool = False,
    max_filesize_bytes: Optional[int] = None,
    rg: Optional[str] = USE_LOCATED,
) -> Dict[str, Any]:
    """Lines matching *query*, searched under the allowed roots."""
    roots, configured, excludes, include_hidden, report = _begin(
        roots, excludes, include_ignored, include_hidden)
    compiled: Optional[LineRegex] = None
    if is_regex:
        try:
            compiled = LineRegex(query, case_sensitive)
        except re.error as exc:
            return {"status": "error", "error": f"Invalid regex: {exc}",
                    "error_type": "RegexError"}
    size_ceiling = max_filesize_bytes or _DEFAULT_MAX_FILE_BYTES
    ceiling = _collect_ceiling(max_results)
    binary = ripgrep.locate() if rg == USE_LOCATED else rg
    if binary and not ripgrep.still_trusted(binary):
        binary = None

    result: Optional[Tuple[List[Dict[str, Any]], int]] = None
    engine = "python"
    needle = query if case_sensitive else query.lower()

    def accept(line: str) -> bool:
        """Python's reading of the query, held against a line ripgrep reported."""
        if compiled is not None:
            return compiled.matches(line)
        return needle in (line if case_sensitive else line.lower())

    # A newline never matches one line, and ripgrep would read it as two
    # patterns; the rest of the list means one thing to ripgrep and another
    # to Python (\< is a word boundary there and a "<" here).
    try:
        if binary and "\n" not in query and not (
                compiled is not None and _reads_differently(query, compiled.flags)):
            try:
                result = _grep_with_rg(binary, roots, configured, query, is_regex=is_regex,
                                       case_sensitive=case_sensitive,
                                       include_pattern=include_pattern,
                                       context_lines=context_lines, size_ceiling=size_ceiling,
                                       ceiling=ceiling, excludes=excludes,
                                       include_hidden=include_hidden,
                                       include_ignored=include_ignored, report=report,
                                       accept=accept)
                engine = "ripgrep"
            except _RipgrepFailed as exc:
                # A pattern of Python's dialect that ripgrep's rejects (look-around,
                # back references) is answered by the walker, not with "0 matches".
                logger.info("FILE_OPS: ripgrep could not run this search (%s) -- walking in Python", exc)
                report.binary_skipped = 0
        if result is None:
            result = _grep_with_walk(roots, configured, query, compiled, case_sensitive=case_sensitive,
                                     include_pattern=include_pattern, context_lines=context_lines,
                                     size_ceiling=size_ceiling, ceiling=ceiling, excludes=excludes,
                                     include_hidden=include_hidden, include_ignored=include_ignored,
                                     report=report)
    except RegexTooSlow as exc:
        return {"status": "error", "error_type": "RegexError",
                "error": f"The regex was stopped after {MATCH_SECONDS:g} s of trying in {exc}: there is no answer. "
                         "Use a narrower pattern, without a repeated group whose branches overlap, such as (a|aa)+, "
                         "and without two repeats in a row that take the same characters, such as \\s+\\s+; or leave "
                         "that file out with include_pattern."}
    matches, files_searched = result
    matches.sort(key=lambda m: (m["file_path"], m["line_number"]))
    report.respected_ignore_files = not include_ignored

    report.truncated = len(matches) > max_results
    return {
        "status": "success",
        "matches": matches[:max_results],
        "total_matches": min(len(matches), max_results),
        "total_files": files_searched,
        "truncated": report.truncated,
        "skipped": report.as_dict(len(matches)),
        "engine": engine,
    }


#: Files read per batch by the walker's grep. Reading is what the walker waits
#: for on a cold disk, and the threads overlap that wait.
_READ_BATCH = 64
_READ_THREADS = 8


def _grep_with_walk(roots: List[Path], configured: List[Path], query: str,
                    compiled: Optional[LineRegex], *, case_sensitive: bool,
                    include_pattern: Optional[str], context_lines: int, size_ceiling: int,
                    ceiling: int, excludes: Sequence[str], include_hidden: bool,
                    include_ignored: bool, report: SearchReport
                    ) -> Tuple[List[Dict[str, Any]], int]:
    """The grep without ripgrep: walk, read, match -- (hits, files searched)."""
    needle = query if case_sensitive else query.lower()

    def matching(path: Path, text: str) -> Iterator[int]:
        try:
            yield from compiled.lines(text)
        except RegexTooSlow:
            raise RegexTooSlow(path) from None

    def load(path: Path) -> Tuple[str, Optional[str]]:
        # Both guards run BEFORE the file counts as searched: a file that was
        # never opened must not appear in "searched N files", or the number
        # quietly claims coverage it does not have.
        try:
            if os.stat(path).st_size > size_ceiling:
                return "size", None
            # One open per file, not two (sniff, then read): opening is what a
            # walk over many files on Windows mostly waits for.
            data = path.read_bytes()
        except OSError:
            return "error", None
        if not data:
            return "miss", ""   # empty: searched, and nothing in it
        if not is_searchable(data[:SNIFF_BYTES]):
            return "binary", None
        # What read_file shows: a latin-1, cp1252 or UTF-16 file in its own encoding, the codec asked only where
        # UTF-8 fails, which few files do. In a damaged UTF-8 file the broken bytes are dropped.
        try:
            text = data.decode("utf-16", "replace") if is_utf16(data) else data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode(codec_of([data]) or "utf-8", "ignore")
        # A line ends at "\n"; the "\r" before it belong to the end. A lone "\r" is a character of its line.
        while "\r\n" in text:
            text = text.replace("\r\n", "\n")
        text = text.removeprefix("\ufeff")   # a BOM is not part of line 1 -- not to ripgrep either
        # Whole-file test first, the lines only where it hits: most files of a tree do not contain the query, and
        # splitting each of them into lines was most of the walker's time.
        if compiled is None:
            hit = needle in (text if case_sensitive else text.lower())
        else:
            hit = next(matching(path, text), None) is not None
        return ("text" if hit else "miss"), text

    matches: List[Dict[str, Any]] = []
    files_searched = 0

    def search(path: Path, text: str) -> None:
        # Split on newline only, never splitlines(): that one also breaks on
        # form feed, the \x1c-\x1e separators and U+2028, and the line numbers
        # then stop matching what read_file shows.
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        hits = (matching(path, text) if compiled else
                (index for index, line in enumerate(lines)
                 if needle in (line if case_sensitive else line.lower())))
        numbered: Optional[Dict[int, str]] = None
        for index in hits:
            if numbered is None:
                numbered = dict(enumerate(lines, start=1))
            matches.append(_match_entry(path, numbered, index + 1, context_lines))
            if len(matches) > ceiling:
                return

    with ThreadPoolExecutor(max_workers=_READ_THREADS) as pool:
        for root in roots:
            if len(matches) > ceiling:
                break
            if not root.exists():
                continue
            # Resolved once per root, not once per file: this sat in the hot
            # loop, and the loop runs over every file in the tree.
            local_include = (relativize_pattern(include_pattern, root)
                             if include_pattern else None)
            walk = walk_files(root, excludes, include_hidden=include_hidden,
                              respect_ignore=not include_ignored,
                              protected=sub_roots(root, configured), allowed=roots)
            exhausted = False
            while not exhausted and len(matches) <= ceiling:
                batch: List[Path] = []
                for path in walk:
                    if local_include and not path_matches(
                            path.relative_to(root).as_posix(), path.name, local_include):
                        continue
                    batch.append(path)
                    if len(batch) >= _READ_BATCH:
                        break
                else:
                    exhausted = True
                for path, (kind, text) in zip(batch, pool.map(load, batch)):
                    if kind == "size":
                        report.size_skipped += 1
                    elif kind == "binary":
                        report.binary_skipped += 1
                    elif kind in ("text", "miss"):
                        files_searched += 1
                        if kind == "text" and len(matches) <= ceiling:
                            search(path, text or "")
    return matches, files_searched


def list_directory(
    directory: Path,
    *,
    recursive: bool = False,
    pattern: Optional[str] = None,
    max_results: int = 200,
    excludes: Sequence[str] = DEFAULT_EXCLUDES,
    include_hidden: bool = False,
    include_ignored: bool = False,
) -> Dict[str, Any]:
    """Files and directories under *directory*, capped, with what was skipped.

    Uncapped, a recursive listing of a repository is the whole repository in
    the model's context; it also used ``rglob``, which descends into every
    ignored and excluded tree first. Recursive listings therefore use the same
    pruning walk as the searches, and every listing stops at *max_results*
    entries and says so.
    """
    if include_ignored:
        excludes = ALWAYS_EXCLUDED   # see find_files
        include_hidden = True
    report = SearchReport(
        excluded_patterns=list(excludes) if recursive else [],
        hidden_files_skipped=not include_hidden,
    )
    files: List[str] = []
    directories: List[str] = []
    limit = max_results + 1   # see find_files: truncation must be a fact
    if pattern:
        # Same spellings as the searches accept: ./, backslashes, a repeated root.
        pattern = relativize_pattern(pattern, directory)

    def full() -> bool:
        return len(files) + len(directories) >= limit

    def wanted(path: Path) -> bool:
        if not pattern:
            return True
        rel = path.relative_to(directory).as_posix()
        return path_matches(rel, path.name, pattern)

    if recursive:
        report.respected_ignore_files = not include_ignored

        def on_directory(path: Path) -> None:
            if not full() and wanted(path):
                directories.append(str(path))

        for path in walk_files(directory, excludes, include_hidden=include_hidden,
                               respect_ignore=not include_ignored,
                               on_directory=on_directory):
            if full():
                break
            if wanted(path):
                files.append(str(path))
    else:
        private = walk_rules.private_names()
        with os.scandir(directory) as entries:
            for entry in entries:
                if full():
                    break
                if not include_hidden and _hidden(entry.name, entry):
                    continue
                path = Path(entry.path)
                if walk_rules.might_be_private(entry.name, private) and walk_rules.is_secret(path):
                    continue   # as in the walk
                if not wanted(path):
                    continue
                try:
                    if entry.is_dir():
                        directories.append(str(path))
                    elif entry.is_file():
                        files.append(str(path))
                except OSError:
                    continue

    total = len(files) + len(directories)
    report.truncated = total > max_results
    if report.truncated:
        # Drop the one extra entry that proved there were more.
        (files if files else directories).pop()
    return {
        "status": "success",
        "dir_path": str(directory),
        "files": sorted(files),
        "directories": sorted(directories),
        "total_files": len(files),
        "total_directories": len(directories),
        "truncated": report.truncated,
        "skipped": report.as_dict(total),
    }
