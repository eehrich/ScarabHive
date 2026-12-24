"""The regex of the walk's grep: the lines ``re`` finds one by one, found in the whole file at once and in bounded time."""
from __future__ import annotations

import re
import threading
from pathlib import Path

import pytest

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from plugins.file_ops import line_regex
from plugins.file_ops.server import FileOpsServer

LINES = ["needle", "needle at start", "ends with needle", "the needle ", "a needle b", "NEEDLE", "", "  ",
         "x\u00b2 needle", "nai\u0308ve needle", "stra\u00dfe", "STRA\u1e9eE", "\u0130zmir", "\u0131zmir", "izmir",
         "needle\x1ce", "needle\u00a0f", "{e}", "need{e}", "[:alpha:]", "a]", "b]", "&]", "bb", "x\u203fy", "7 \u0667",
         "0%\r50%\rdone", "tab\tneedle", "\u212a", "k", "a.b"]

PATTERNS = [
    # look-around, possessive and atomic parts at the ends of a line
    r"needle(?!\s)", r"needle(?!\s*\w)", r"(?<!\W)needle", r"(?<![\s\S])needle", r"needle(?=$)", r"(?<=^)needle",
    r"needle\s*+$", r"(?>needle\s*)$", r"needle(?!.)", r"[^\n]needle", r"[\s\S]needle", r"needle\s", r"needle[^x]",
    # what a word, a blank, a digit and a boundary are
    r"\w needle", r"\W needle", r"\bneedle\b", r"\Bve", r"x\w", r"x\W", r"[^\W_]\W", r"[\W\d]k?$", r"^\s*$", r"\d$", r"\s\S",
    # letters that are one another's case
    r"i", r"^\u0131", r"^[\u0130-\u0132]", r"[a-j]zmir", r"stra\u00dfe", r"k$", r"(?-i:needle)", r"(?a)\w needle", r"(?a)k",
    # what regex reads as something else
    r"(?:need){e}", r"x{e}|\{e\}", r"[[:alpha:]]$", r"[a-z&&[b]]", r"b{,2}$", r"[]a]", r"(b)\1", r"(x)?(?(1).\w|7)",
    # the whole text and other lines
    r"\Aneedle\Z", r"^needle$", r"(?s)needle.+", r"(?m)^the", r"0%.*done", r"needle\n|bb", r"$^", r"\n|a\.b", r"(?!)|k",
]


@pytest.fixture
async def grep(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    config = ToolServerConfig(type="file_ops", enabled=True)
    config.allowed_directories = [str(root)]
    config.search = {"enable_indexing": False, "chroma_db_path": str(tmp_path / "vectors")}
    server = FileOpsServer("fs", AgentSystemConfig(), config)

    async def call(query, **more):
        return await server.call_with_status(
            "fs_grep_search", {"query": query, "is_regex": True, "max_results": 500, **more})

    call.root = root
    yield call
    await server.search_engine.stop()


@pytest.mark.filterwarnings("ignore:Possible (nested set|set intersection):FutureWarning")
@pytest.mark.parametrize("case_sensitive", [False, True])
async def test_a_file_is_matched_as_python_matches_each_of_its_lines(grep, case_sensitive):
    (grep.root / "all.txt").write_bytes("\n".join(LINES).encode("utf-8") + b"\n")
    # A file of ASCII alone is matched by a pattern of its own.
    ascii_lines = [line for line in LINES if line.isascii()]
    (grep.root / "ascii.txt").write_bytes("\n".join(ascii_lines).encode("utf-8"))
    different, told = [], 0

    for pattern in PATTERNS:
        reading = re.compile(pattern, 0 if case_sensitive else re.IGNORECASE)
        wanted = {(name, number) for name, lines in (("all.txt", LINES), ("ascii.txt", ascii_lines))
                  for number, line in enumerate(lines, start=1) if reading.search(line)}
        result = await grep(pattern, case_sensitive=case_sensitive)
        found = {(Path(m["file_path"]).name, m["line_number"]) for m in result.get("matches", [])}
        told += 0 < len(wanted) < len(LINES) + len(ascii_lines)
        if found != wanted:
            different.append((pattern, sorted(wanted ^ found), result.get("error")))

    assert told > len(PATTERNS) * 0.8, "most patterns match nothing here or everything: they tell nothing"
    assert not different


async def test_what_python_refuses_is_refused(grep):
    (grep.root / "a.txt").write_text("needle\n")

    for pattern in (r"(needle", r"\p{L}", r"(?<=a+)b", r"(?P>name)", "a**"):
        result = await grep(pattern)
        assert result["error_type"] == "RegexError" and result["error"].startswith("Invalid regex"), (pattern, result)


class _Clock:
    """``time.thread_time``, by which every search costs *seconds*."""

    def __init__(self, seconds):
        self.threads, self.seconds = threading.local(), seconds

    def __call__(self):
        self.threads.now = getattr(self.threads, "now", 0.0) + self.seconds
        return self.threads.now


async def test_a_large_tree_is_no_slow_pattern(grep, monkeypatch):
    """The limit is on falling behind, not on the time all files take together: their number is no fault of the
    pattern. Slow in each of many small files, it is."""
    for number in range(30):
        (grep.root / f"{number}.txt").write_text("x" * 100_000)

    monkeypatch.setattr(line_regex.time, "thread_time", _Clock(0.25))
    honest = await grep(r"y\d")
    monkeypatch.setattr(line_regex.time, "thread_time", _Clock(0.6))
    slow = await grep(r"y\d")

    assert honest["status"] == "success" and honest["total_files"] == 30, honest
    assert slow["status"] == "error" and slow["error_type"] == "RegexError", slow


async def test_a_file_without_a_line_has_no_match(grep):
    (grep.root / "empty.txt").write_bytes(b"")
    (grep.root / "bom.txt").write_bytes(b"\xef\xbb\xbf")
    (grep.root / "one.txt").write_bytes(b"\n")

    result = await grep("^$")

    assert [(Path(m["file_path"]).name, m["line_number"]) for m in result["matches"]] == [("one.txt", 1)]


def test_a_search_that_had_no_processor_is_not_stopped_as_slow(monkeypatch):
    """The timeout of ``regex`` runs on while other threads or programs have the processor."""
    waited = []

    class Starved:
        def search(self, text, at, concurrent, timeout):
            waited.append(timeout)
            if len(waited) < 4:
                raise TimeoutError
            return re.search("needle", text)

    query = line_regex.LineRegex("needle", False)
    query._compiled[True] = Starved()
    assert query.matches("a needle") and waited[3] == 8 * waited[0]

    waited.clear()
    monkeypatch.setattr(line_regex.time, "thread_time", _Clock(line_regex.MATCH_SECONDS))
    with pytest.raises(line_regex.RegexTooSlow):
        query.matches("a needle")
    assert len(waited) == 1, "it had its time and was tried again"
