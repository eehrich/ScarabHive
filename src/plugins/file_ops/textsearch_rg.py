"""The ripgrep path of find_files and grep: scopes, filters, the run, and the filter its hits pass."""
from __future__ import annotations

import base64
import json
import os
import re
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple


from . import walk_rules
from .line_regex import RegexTooSlow
from .search_globs import _is_excluded, path_matches, relativize_pattern
from .search_hits import SearchReport, _match_entry, sub_roots
from .text_sniff import is_searchable, single_byte_codec, text_verdict
from .walk_rules import _HIDDEN_ATTRIBUTE, IGNORE_FILES, IgnoreChain, _below, _chain_for, _hidden, _ignored, _prefix

#: Files an include pattern may name for ripgrep to read one by one; past
#: this ripgrep reads the tree and the include is held against each hit.
_EXPLICIT_FILES = 2000


class _RipgrepFailed(Exception):
    """ripgrep did not answer this search; the walker does."""


class _RipgrepRun:
    """One ripgrep process: its stdout line by line, its stderr afterwards."""

    def __init__(self, binary: str, cwd: Path, args: List[str]):
        self._stderr = tempfile.TemporaryFile()
        try:
            self._process = subprocess.Popen(
                [binary, *args], cwd=str(cwd), stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=self._stderr,
                # A console window per search when the API runs without one.
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as exc:
            self._stderr.close()
            raise _RipgrepFailed(f"cannot start {binary}: {exc}") from exc
        self.stopped = False

    def lines(self) -> Iterator[bytes]:
        assert self._process.stdout is not None
        for raw in self._process.stdout:
            yield raw.rstrip(b"\r\n")

    def stop(self) -> None:
        self.stopped = True
        self._process.kill()

    def finish(self) -> None:
        """Wait for the process; a message on stderr raises _RipgrepFailed."""
        assert self._process.stdout is not None
        self._process.stdout.close()
        code = self._process.wait()
        self._stderr.seek(0)
        message = self._stderr.read().decode("utf-8", "replace").strip()
        self._stderr.close()
        # Exit 2 also follows an unreadable file in the tree (a Windows "nul"
        # in a checkout, say) -- with --no-messages those say nothing, and the
        # hits found before are good. A message is a pattern ripgrep rejected.
        if not self.stopped and code not in (0, 1) and message:
            raise _RipgrepFailed(" ".join(message.split())[:300])


def _hidden_from(root: Path, target: Path, excludes: Sequence[str], include_hidden: bool,
                 respect_ignore: bool) -> bool:
    """Whether *root*'s walk prunes a directory on the way down to *target*."""
    current: Path = root
    chain: IgnoreChain = ()
    for part in target.relative_to(root).parts:
        if respect_ignore:
            chain = _chain_for(chain, current,
                               {name for name in IGNORE_FILES if (current / name).is_file()})
        child = current / part
        rel = child.relative_to(root).as_posix()
        if ((not include_hidden and _hidden(part, path=child))
                or _is_excluded(rel, part, excludes)
                or (chain and _ignored(chain, str(child), True))):
            return True
        current = child
    return False


def _rg_scopes(root: Path, configured: Sequence[Path], excludes: Sequence[str],
               include_hidden: bool, respect_ignore: bool) -> List[Path]:
    """One ripgrep run each: *root*, and every configured root below it that
    *root*'s walk prunes -- the walker searches those as roots of their own."""
    hidden = [p for p in sub_roots(root, configured)
              if _hidden_from(root, p, excludes, include_hidden, respect_ignore)]
    scopes = [root]
    for scope in sorted(p for p in hidden if not any(o in p.parents for o in hidden)):
        scopes += _rg_scopes(scope, configured, excludes, include_hidden, respect_ignore)
    return scopes


def _glob_variants(pattern: str) -> List[str]:
    """*pattern* as ripgrep needs it to match at least what path_matches does:
    a glob with a separator is anchored there, and path_matches also tries it
    with ``**/`` in front. Only ever used negated."""
    if "/" in pattern and not pattern.startswith("**/"):
        return [pattern, "**/" + pattern]
    return [pattern]


def _rg_filters(scope: Path, excludes: Sequence[str], include_hidden: bool,
                include_ignored: bool) -> List[str]:
    """The filter flags of one run -- negative globs only (see the module head)."""
    args = ["--no-config", "--no-messages", "--follow", "--no-require-git",
            "--no-ignore-parent", "--no-ignore-global", "--no-ignore-exclude"]
    if include_ignored:
        args.append("--no-ignore")
    if include_hidden:
        args.append("--hidden")
    for pattern in excludes:
        for variant in _glob_variants(pattern):
            args += ["--glob", "!" + variant]
            if variant.endswith("/**"):
                # The directory itself, so ripgrep prunes it instead of
                # opening it and dropping every file inside.
                args += ["--glob", "!" + variant[:-3]]
    # Never read, not only never shown: the hits are checked again below, but
    # a session store is a hundred thousand files to open for nothing.
    _, _, folders = walk_rules.private_places()
    for folder in folders:
        try:
            rel = Path(folder).resolve().relative_to(scope).as_posix()
        except (OSError, ValueError):
            continue
        # Anchored: "!sessions" alone dropped every folder of that name at
        # any depth when the scope was the private folder's parent.
        args += ["--iglob", f"!/{rel}/**", "--iglob", f"!/{rel}"]
    return args


def _rg_name(data: Dict[str, Any]) -> str:
    """The path of a ripgrep JSON ``path`` object, as ripgrep printed it."""
    if "text" in data:
        return data["text"]
    return os.fsdecode(base64.b64decode(data.get("bytes", "")))


def _rg_rel(data: Dict[str, Any]) -> str:
    """The path of a ripgrep JSON ``path`` object, relative to its cwd, with forward slashes."""
    return _rg_relative(_rg_name(data))


def _rg_relative(raw: str) -> str:
    """A path ripgrep printed ("./a/b" or ".\\a\\b") as "a/b"."""
    rel = raw.replace("\\", "/") if os.sep == "\\" else raw
    while rel.startswith("./"):
        rel = rel[2:]
    return rel


#: Anchors as ripgrep needs them: it reads line by line, and the "\r" before a line's end belongs to the end. Not
#: --crlf, which makes a lone "\r" a line end too, one that "." does not cross.
_RG_ANCHORS = {"$": "(?:\\r*$)", "\\Z": "(?:\\r*$)", "\\z": "(?:\\r*$)"}


def _rg_query(query: str, is_regex: bool, case_sensitive: bool) -> str:
    """*query* as a ripgrep regex, its anchors at the ends of a line (_RG_ANCHORS), that finds its non-ASCII letters
    in latin-1 and cp1252 files too.

    ripgrep reads every file as UTF-8, where the single byte of an old file's umlaut matches nothing. What the
    byte hits by chance in another encoding fails Python's reading of the line (``accept``). A letter in a
    character class keeps its UTF-8 reading alone.
    """
    def either(match: "re.Match[str]") -> str:
        char = match.group()
        if char.isascii():   # an escape or a class of a regex, or what a plain text has to escape
            return _RG_ANCHORS.get(char, char) if is_regex else "\\" + char
        found = set()
        for variant in {char} if case_sensitive else {char, char.lower(), char.upper()}:
            for codec in ("latin-1", "cp1252"):
                try:
                    found.add(variant.encode(codec))
                except UnicodeEncodeError:
                    pass
        single = "|".join(f"\\x{byte[0]:02x}" for byte in sorted(found) if len(byte) == 1)
        return f"(?:{char}|(?-u:{single}))" if single else char

    special = r"\\.|\$|\[\^?\]?(?:\\.|[^\]\\])*\]" if is_regex else r"[\\.+*?()|\[\]{}^$#&~-]"
    return re.sub(special + r"|[^\x00-\x7f]", either, query)


def _rg_text(data: Dict[str, Any], codec: str = "utf-8") -> str:
    """A line from ripgrep's JSON; *codec* reads one that is not UTF-8, without the bytes it cannot."""
    if "text" in data:
        text = data["text"]
    else:
        text = base64.b64decode(data.get("bytes", "")).decode(codec, "ignore")
    # The "\r" before a line end belongs to it; without one it is a character of the line.
    return text[:-1].rstrip("\r") if text.endswith("\n") else text


def _file_admissible(full: str, roots: Sequence[Path], include_hidden: bool) -> bool:
    """A linked file is read only when its target lies in the sandbox and is no secret; one with Windows' hidden
    attribute not at all, unless *include_hidden*. One lstat for both."""
    try:
        info = os.lstat(full)
    except OSError:
        return True
    if not include_hidden and getattr(info, "st_file_attributes", 0) & _HIDDEN_ATTRIBUTE:
        return False
    if not stat.S_ISLNK(info.st_mode):
        return True
    target = Path(full).resolve()
    # The link's name told nothing: a harmless "notes.txt" may point at config/*.env.
    return not walk_rules.is_secret(target) and any(target == r or r in target.parents for r in roots)


class _HitFilter:
    """The walker's filters, held against a path ripgrep reported.

    ripgrep reaches further than the walker in three ways -- --follow enters
    linked directories, a ``!rule`` of an ignore file brings back a hidden
    entry, and the include pattern is never handed to it -- and each is taken
    back here. In strings, for the reason _prefix gives: a listing of the
    coder tree is 45.000 paths.
    """

    def __init__(self, root: Path, scope: Path, roots: Sequence[Path],
                 excludes: Sequence[str], include_hidden: bool, pattern: Optional[str],
                 file_links: bool = True):
        self._scope_prefix = _prefix(scope)
        # The include pattern is relative to the root, the paths to the scope.
        self._to_root = "" if scope == root else _below(_prefix(root), str(scope)) + "/"
        self._roots = roots
        self._excludes = excludes
        self._include_hidden = include_hidden
        self._pattern = pattern
        # False: the caller asks _file_admissible itself, for the files
        # it reads -- one lstat per listed file was most of a listing's cost.
        self._file_links = file_links
        self._closed: Dict[str, bool] = {}

    def __call__(self, rel: str) -> Optional[Path]:
        """The absolute path when the walker would have yielded it, else None."""
        name = rel.rsplit("/", 1)[-1]
        if _is_excluded(rel, name, self._excludes):
            return None
        if self._pattern and not path_matches(self._to_root + rel, name, self._pattern):
            return None
        parts = rel.split("/")
        if not self._include_hidden and any(part.startswith(".") for part in parts):
            return None
        full = self._scope_prefix + (rel.replace("/", os.sep) if os.sep != "/" else rel)
        path = Path(full)
        # As cheap as the walker's test: a name that cannot be private is not
        # resolved. The private folders inside the scope are excluded by glob.
        if any(walk_rules.might_be_private(part) for part in parts) and walk_rules.is_secret(path):
            return None
        directory = self._scope_prefix
        for part in parts[:-1]:
            directory += part + os.sep
            if self._is_closed(directory):
                return None
        if self._file_links and not _file_admissible(full, self._roots, self._include_hidden):
            return None
        return path

    def _is_closed(self, directory: str) -> bool:
        """Whether the walker would not enter *directory* (a prefix string): a link, a junction or hidden; cached."""
        known = self._closed.get(directory)
        if known is None:
            bare = directory.rstrip(os.sep)
            junction = getattr(os.path, "isjunction", None)
            known = (os.path.islink(bare) or bool(junction and junction(bare))
                     or (not self._include_hidden and _hidden(os.path.basename(bare), path=Path(bare))))
            self._closed[directory] = known
        return known


def _find_with_rg(binary: str, roots: List[Path], configured: List[Path], pattern: str,
                  ceiling: Optional[int], excludes: Sequence[str], include_hidden: bool,
                  include_ignored: bool, file_links: bool = True) -> List[str]:
    """search_files through ``rg --files`` -- the paths, unsorted; None: no ceiling.

    *file_links* False leaves linked files unchecked (see _HitFilter): the
    caller checks the ones it reads.
    """
    found: List[str] = []
    seen: set = set()
    for root in roots:
        if not root.exists():
            continue
        local_pattern = relativize_pattern(pattern, root)
        for scope in _rg_scopes(root, configured, excludes, include_hidden, not include_ignored):
            if not scope.is_dir():
                # A configured root that is not there: Popen would fail on its
                # cwd, and the whole search fell back to the walker for it.
                continue
            admit = _HitFilter(root, scope, roots, excludes, include_hidden, local_pattern, file_links)
            # One path per line, not --null: the lines are what lets the
            # listing stop at the ceiling instead of being read to its end.
            args = (["--files"]
                    + _rg_filters(scope, excludes, include_hidden, include_ignored)
                    + ["."])
            run = _RipgrepRun(binary, scope, args)
            try:
                for raw in run.lines():
                    if not raw:
                        continue
                    path = admit(_rg_relative(os.fsdecode(raw)))
                    if path is None or path in seen:
                        continue
                    seen.add(path)
                    found.append(str(path))
                    if ceiling is not None and len(found) > ceiling:
                        run.stop()
                        break
            finally:
                run.finish()
            if ceiling is not None and len(found) > ceiling:
                return found
    return found


def _explicit_batches(files: List[str], budget: int = 24_000) -> Iterator[List[str]]:
    """*files* in batches whose command line stays below Windows' 32.767 characters."""
    batch: List[str] = []
    used = 0
    for name in files:
        if batch and used + len(name) + 3 > budget:
            yield batch
            batch, used = [], 0
        batch.append(name)
        used += len(name) + 3
    if batch:
        yield batch


def _consume(run: "_RipgrepRun", to_path: Callable[[Dict[str, Any]], Optional[Path]],
             accept: Callable[[str], bool], context_lines: int, ceiling: int,
             matches: List[Dict[str, Any]], seen: set, report: SearchReport) -> int:
    """Read one run's JSON into *matches*; returns the files it searched."""
    searched = 0
    current: Optional[Path] = None
    codec: Optional[str] = None     # of the current file, asked at its first line that is not UTF-8
    lines: Dict[int, str] = {}
    hits: List[int] = []
    try:
        for raw in run.lines():
            try:
                message = json.loads(raw)
            except ValueError:
                continue
            kind, data = message.get("type"), message.get("data") or {}
            if kind == "begin":
                current = to_path(data.get("path") or {})
                codec, lines, hits = None, {}, []
                if current is not None and current in seen:
                    current = None
                if current is not None and not text_verdict(current, is_searchable):
                    # ripgrep only knows NUL bytes; the walker also counts
                    # control characters (see is_text_file).
                    report.binary_skipped += 1
                    current = None
            elif kind in ("match", "context") and current is not None:
                number = data.get("line_number")
                if number is not None:
                    line = data.get("lines") or {}
                    if codec is None and "text" not in line:
                        codec = single_byte_codec(current) or "utf-8"
                    lines[number] = _rg_text(line, codec or "utf-8")
                    if kind == "match":
                        hits.append(number)
            elif kind == "end":
                if current is not None:
                    seen.add(current)
                    for number in hits:
                        if accept(lines[number]):
                            matches.append(_match_entry(current, lines, number, context_lines))
                current = None
                if len(matches) > ceiling:
                    run.stop()
                    break
            elif kind == "summary":
                searched += int((data.get("stats") or {}).get("searches", 0))
    except RegexTooSlow:
        run.stop()
        raise RegexTooSlow(current) from None
    finally:
        run.finish()
    return searched


def _grep_with_rg(binary: str, roots: List[Path], configured: List[Path], query: str, *,
                  is_regex: bool, case_sensitive: bool, include_pattern: Optional[str],
                  context_lines: int, size_ceiling: int, ceiling: int,
                  excludes: Sequence[str], include_hidden: bool, include_ignored: bool,
                  report: SearchReport, accept: Callable[[str], bool]
                  ) -> Tuple[List[Dict[str, Any]], int]:
    """The grep through ripgrep's JSON output -- (hits, files searched)."""
    matches: List[Dict[str, Any]] = []
    seen: set = set()
    searched = 0
    search = (["--json", "--context", str(context_lines), "--max-filesize", str(size_ceiling),
               "--text",
               "--case-sensitive" if case_sensitive else "--ignore-case"]
              + ([] if is_regex or not query.isascii() else ["--fixed-strings"]))
    pattern = _rg_query(query, is_regex, case_sensitive) if is_regex or not query.isascii() else query

    def floor() -> int:
        # A run stopped before its summary: the files it got to are a floor.
        return searched + len({m["file_path"] for m in matches})

    if include_pattern:
        # The include is never a ripgrep glob (see the module head). Its files
        # are listed through search_files' filters, and ripgrep reads exactly
        # those -- the file names it is given are not filtered again.
        listed = _find_with_rg(binary, roots, configured, include_pattern, None, excludes,
                               include_hidden, include_ignored, file_links=False)
        if len(listed) <= _EXPLICIT_FILES:
            # What ripgrep's walk would have applied itself: --max-filesize
            # does not hold for a file it is given by name.
            kept = []
            for name in listed:
                try:
                    if os.stat(name).st_size > size_ceiling:
                        report.size_skipped += 1
                        continue
                except OSError:
                    continue
                if _file_admissible(name, roots, include_hidden):
                    kept.append(name)
            listed = kept
            # Any root that exists will do as the cwd: the names are absolute,
            # and a missing first root failed Popen and sent the search to the walker.
            cwd = next((root for root in roots if root.is_dir()), None)
            if cwd is None:
                return matches, 0
            for batch in _explicit_batches(sorted(listed)):
                run = _RipgrepRun(binary, cwd, search + [
                    "--no-config", "--no-messages", "--regexp", pattern, "--", *batch])
                searched += _consume(run, lambda data: Path(_rg_name(data)), accept,
                                     context_lines, ceiling, matches, seen, report)
                if run.stopped:
                    return matches, floor()
            return matches, searched
        # Too many to name: ripgrep reads the tree and the include is held
        # against each hit, as below; the count is what the include names.
        searched = len(listed)
    count_runs = not include_pattern
    for root in roots:
        if not root.exists():
            continue
        local_include = relativize_pattern(include_pattern, root) if include_pattern else None
        for scope in _rg_scopes(root, configured, excludes, include_hidden, not include_ignored):
            if not scope.is_dir():
                continue   # see _find_with_rg
            admit = _HitFilter(root, scope, roots, excludes, include_hidden, local_include)
            run = _RipgrepRun(binary, scope, search
                              + _rg_filters(scope, excludes, include_hidden, include_ignored)
                              + ["--regexp", pattern, "--", "."])
            files = _consume(run, lambda data, admit=admit: admit(_rg_rel(data)), accept,
                             context_lines, ceiling, matches, seen, report)
            if count_runs:
                searched += files
            if run.stopped:
                return matches, floor() if count_runs else searched
    return matches, searched
