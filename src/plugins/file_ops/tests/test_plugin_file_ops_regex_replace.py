"""replace_string_in_file with regex: true -- through the server's own tool method.

The case it exists for: a control character in the file reaches the model as the JSON escape \\u0001, the model
copies those six characters, and an exact match can never hit. As a regex the same six characters are the
character. The new text stays literal, so an assembler macro argument \\1 lands as written.
"""
from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent_system.config import AgentSystemConfig, ToolServerConfig
from plugins.file_ops.server import FileOpsServer


@pytest.fixture
async def ops(tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    system_config = Mock(spec=AgentSystemConfig)
    system_config.project_root = str(tmp_path)
    server_config = ToolServerConfig(type="file_ops", enabled=True)
    server_config.allowed_directories = [str(root)]
    server_config.search = {"enable_indexing": False, "chroma_db_path": str(tmp_path / "vector_store")}
    server = FileOpsServer("file_ops", system_config, server_config)
    yield server, root
    await server.search_engine.stop()


def put(path: Path, text: str) -> None:
    path.write_bytes(text.encode("utf-8"))


def text_of(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


async def edit(server, path: Path, old: str, new: str, **extra) -> dict:
    return await server.replace_string_in_file(
        {"filePath": str(path), "oldString": old, "newString": new, **extra})


CORRUPT = "LTEX    MACRO\n        XREF    \x02\n        move.l  #tx_\x01,\x02\n        ENDM\n"


async def test_a_control_character_copied_as_its_json_escape_is_matched_by_regex(ops):
    server, root = ops
    f = root / "part.s"
    put(f, CORRUPT)
    old = r"        XREF    \u0002" + "\n" + r"        move.l  #tx_\u0001,\u0002"
    new = "        XREF    \\2\n        move.l  #tx_\\1,\\2"

    exact = await edit(server, f, old, new)
    assert exact["status"] == "error", "the exact path must still miss, or this test proves nothing"

    result = await edit(server, f, old, new, regex=True)
    assert result["status"] == "success", result
    # literal new text: \1 and \2 are characters, not backreferences
    assert text_of(f) == "LTEX    MACRO\n        XREF    \\2\n        move.l  #tx_\\1,\\2\n        ENDM\n"
    assert result["changes"]["lines"] == [2, 3]


async def test_a_regex_matching_twice_edits_nothing(ops):
    server, root = ops
    f = root / "a.txt"
    put(f, "alpha 1\nalpha 2\n")
    result = await edit(server, f, r"alpha \d", "beta", regex=True)
    assert result["error_type"] == "AmbiguousMatchError"
    assert result["occurrences"] == 2
    assert text_of(f) == "alpha 1\nalpha 2\n"


@pytest.mark.parametrize("pattern, error_type", [
    (r"gamma \d", "StringNotFoundError"),
    (r"alpha (", "RegexError"),
    (r"x*", "StringNotFoundError"),   # only empty matches: nothing to replace
])
async def test_a_regex_that_misses_or_does_not_compile_edits_nothing(ops, pattern, error_type):
    server, root = ops
    f = root / "a.txt"
    put(f, "alpha 1\n")
    result = await edit(server, f, pattern, "beta", regex=True)
    assert result["status"] == "error"
    assert result["error_type"] == error_type
    assert text_of(f) == "alpha 1\n"


async def test_a_regex_written_with_lf_edits_a_crlf_span_in_its_own_line_endings(ops):
    server, root = ops
    f = root / "a.txt"
    put(f, "one\r\ntwo\r\nthree\nfour\n")
    result = await edit(server, f, r"tw.\nthr", "2\n3", regex=True)
    assert result["status"] == "success", result
    assert f.read_bytes() == b"one\r\n2\r\n3ee\nfour\n"
    assert result["changes"]["lines"] == [2, 3]


async def test_overlapping_regex_matches_are_ambiguous(ops):
    server, root = ops
    f = root / "a.txt"
    put(f, "q\nq\nq\n")
    result = await edit(server, f, r"\nq\n", "Z", regex=True)
    assert result["error_type"] == "AmbiguousMatchError", result
    assert result["occurrences"] == 2
    assert text_of(f) == "q\nq\nq\n"


async def test_a_pattern_with_a_real_crlf_matches_a_crlf_file(ops):
    server, root = ops
    f = root / "a.txt"
    put(f, "a\r\nb\r\n")
    result = await edit(server, f, "a\r\nb", "A\nB", regex=True)
    assert result["status"] == "success", result
    assert f.read_bytes() == b"A\r\nB\r\n"


async def test_a_pattern_that_backtracks_badly_is_stopped_without_freezing_the_loop(ops, monkeypatch):
    import asyncio

    from plugins.file_ops import edit_text
    monkeypatch.setattr(edit_text, "_REGEX_SECONDS", 1.0)   # room for the ticks on a busy machine
    server, root = ops
    f = root / "a.txt"
    put(f, "a" * 40 + "!")
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.02)
            ticks += 1

    task = asyncio.create_task(ticker())
    try:
        result = await edit(server, f, r"(a|aa)+$", "b", regex=True)
    finally:
        task.cancel()
    assert result["error_type"] == "RegexError", result
    assert ticks >= 5, "the event loop stood still while the regex ran"
    assert text_of(f) == "a" * 40 + "!"


async def test_regex_null_means_off(ops):
    server, root = ops
    f = root / "a.txt"
    put(f, "alpha 1\n")
    result = await edit(server, f, "alpha 1", "beta", regex=None)
    assert result["status"] == "success", result
    assert text_of(f) == "beta\n"


async def test_regex_must_be_a_boolean(ops):
    server, root = ops
    f = root / "a.txt"
    put(f, "alpha 1\n")
    result = await edit(server, f, "alpha", "beta", regex="yes")
    assert result["error_type"] == "ValidationError"
    assert text_of(f) == "alpha 1\n"


@pytest.mark.parametrize("pattern", [r"\d+ retries", r"\s*after \d+", r".*retries", r"\w+\(", r"[a-z ]*after"])
async def test_the_tails_of_one_match_are_no_further_matches(ops, pattern):
    """A pattern that opens with a repetition matches again from every later character of its one place."""
    server, root = ops
    f = root / "a.txt"
    put(f, "first\nstop(  after 100 retries\nlast\n")
    place = re.compile(pattern).search(text_of(f))
    assert place and place.end() - place.start() > 2, "nothing for a tail to match"

    result = await edit(server, f, pattern, "X", regex=True)

    assert result["status"] == "success", result
    assert text_of(f) == "first\nstop(  after 100 retries\nlast\n".replace(place.group(), "X", 1)


async def test_two_places_of_such_a_pattern_are_still_two(ops):
    server, root = ops
    f = root / "a.txt"
    put(f, "10 retries, then 20 retries\n")
    result = await edit(server, f, r"\d+ retries", "X", regex=True)
    assert result["error_type"] == "AmbiguousMatchError" and result["occurrences"] == 2, result
