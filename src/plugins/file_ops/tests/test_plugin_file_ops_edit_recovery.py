"""Edits that miss, reads that would flood, paths that are wrong -- through the server's own tool methods.

A missed edit says why and where to look instead of only "not found"; an edit that only matches with its line
endings read loosely changes that span and nothing else; a read refuses binary content and stops a page at the
size an unpaginated read may have; a wrong path names the files it may have meant.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

from agent_system.config import AgentSystemConfig, ToolServerConfig
from agent_system.servers.agent.components.data_notice import model_copy
from plugins.file_ops import base as server_module  # _similar_paths reads is_secret there
from plugins.file_ops import edit_text
from plugins.file_ops.server import FileOpsServer

PAGE_KB = 4


@pytest.fixture
async def ops(tmp_path):
    root = tmp_path / "allowed"
    root.mkdir()
    system_config = Mock(spec=AgentSystemConfig)
    system_config.project_root = str(tmp_path)
    server_config = ToolServerConfig(type="file_ops", enabled=True)
    server_config.allowed_directories = [str(root)]
    server_config.max_unpaginated_file_size_kb = PAGE_KB
    server_config.search = {"enable_indexing": False, "chroma_db_path": str(tmp_path / "vector_store")}
    server = FileOpsServer("file_ops", system_config, server_config)
    yield server, root
    await server.search_engine.stop()


def put(path: Path, text: str) -> None:
    """Exactly these characters on disk: write_text would turn every \\n into CRLF on Windows."""
    path.write_bytes(text.encode("utf-8"))


def text_of(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


async def edit(server, path: Path, old: str, new: str) -> dict:
    return await server.replace_string_in_file({"filePath": str(path), "oldString": old, "newString": new})


@pytest.mark.parametrize("old, new, expected", [
    # the span's own CRLF for the new text, the LF line after it untouched
    ("two\nthree", "TWO\nTHREE", b"one\r\nTWO\r\nTHREE\nfour\n"),
    # a span that ends on a CRLF takes it along, and a span that starts on one too
    ("one\ntwo\n", "ONE\nTWO\n", b"ONE\r\nTWO\r\nthree\nfour\n"),
    ("\ntwo\nthree", "\n2\n3", b"one\r\n2\r\n3\nfour\n"),   # not exact: "\ntwo\r\nthree" is
    # a span that ends right before a CRLF leaves it in place
    ("one\ntwo", "ONE\nTWO", b"ONE\r\nTWO\r\nthree\nfour\n"),
    # an exact match: the model's \n becomes the CRLF of the line it lands in
    ("two", "two\nextra", b"one\r\ntwo\r\nextra\r\nthree\nfour\n"),
    # an exact match that starts on the \n of a CRLF takes its \r along: no \r\r\n, no lone \r
    ("\ntwo", "\nTWO\nextra", b"one\r\nTWO\r\nextra\r\nthree\nfour\n"),
    ("\ntwo", " two", b"one two\r\nthree\nfour\n"),
])
async def test_an_edit_matched_across_line_endings_changes_only_its_span(ops, old, new, expected):
    server, root = ops
    path = root / "mixed.txt"
    path.write_bytes(b"one\r\ntwo\r\nthree\nfour\n")

    result = await edit(server, path, old, new)

    assert result["status"] == "success", result
    assert path.read_bytes() == expected


async def test_an_edit_whose_result_is_already_there_says_so_beside_not_found(ops):
    server, root = ops
    path = root / "done.py"
    put(path, "retries = 5  # default\nb = 3\n")

    result = await edit(server, path, "retries = 3  # default", "retries = 5  # default")

    assert result["error_type"] == "StringNotFoundError" and result["new_string_present"] is True, result
    assert "made already" in result["hint"]
    assert text_of(path) == "retries = 5  # default\nb = 3\n"


async def test_a_short_new_string_found_inside_another_word_is_no_sign_of_a_done_edit(ops):
    server, root = ops
    path = root / "auth.py"
    put(path, "password = read()\n")

    result = await edit(server, path, "    raise", "    pass")

    assert result["error_type"] == "StringNotFoundError" and "new_string_present" not in result, result


async def test_typographic_characters_are_named_even_when_the_new_text_stands_elsewhere(ops):
    server, root = ops
    path = root / "story.md"
    put(path, "Sie lachte – leise.\nSie lachte.\n")

    result = await edit(server, path, "Sie lachte - leise.", "Sie lachte.")

    assert result["error_type"] == "CharacterMatchError", result


async def test_overlapping_matches_are_ambiguous(ops):
    server, root = ops
    path = root / "q.txt"
    put(path, "q\nq\nq\n")

    result = await edit(server, path, "\nq\n", "\nX\n")

    assert result["error_type"] == "AmbiguousMatchError" and result["occurrences"] == 2, result
    assert text_of(path) == "q\nq\nq\n"


async def test_plain_quotes_against_typographic_ones_get_the_exact_text_and_change_nothing(ops):
    server, root = ops
    path = root / "prose.md"
    line = "Er sagte: „Hallo“ – und ging."
    put(path, f"Anfang.\n{line}\nEnde.\n")

    result = await edit(server, path, 'Er sagte: "Hallo" - und ging.', 'Er sagte: "Tschuess" - und ging.')

    assert result["error_type"] == "CharacterMatchError", result
    assert result["corrected_old_string"] == line
    assert text_of(path) == f"Anfang.\n{line}\nEnde.\n"


async def test_a_missed_edit_names_the_closest_lines(ops):
    server, root = ops
    path = root / "calc.py"
    put(path, "import math\n\n\ndef compute_total(items):\n    return sum(items)\n")

    result = await edit(server, path, "def compute_totals(items):\n    return sum(items)", "x")

    assert result["error_type"] == "StringNotFoundError", result
    assert result["closest_lines"][0] == "line 4: def compute_total(items):"


async def test_closest_lines_count_lines_as_read_file_does(ops):
    """splitlines() also split at a form feed: the number was one too high."""
    server, root = ops
    path = root / "paged.c"
    put(path, "a\nb\x0cc\nint x = 1;\n")

    result = await edit(server, path, "int x = 2;", "int x = 3;")

    assert result["closest_lines"][0] == "line 3: int x = 1;", result


async def test_a_binary_file_is_refused_and_an_empty_one_reads(ops):
    server, root = ops
    (root / "blob.bin").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" * 20)
    (root / "empty.txt").write_bytes(b"")

    binary = await server.read_file({"filePath": str(root / "blob.bin")})
    empty = await server.read_file({"filePath": str(root / "empty.txt")})

    assert binary["error_type"] == "BinaryFileError", binary
    assert empty["status"] == "success" and empty["content"] == ""


async def test_utf16_and_coloured_logs_are_text(ops):
    server, root = ops
    (root / "out.txt").write_bytes("Grüße aus PowerShell\r\n".encode("utf-16"))   # with its BOM
    put(root / "pytest.log", "\x1b[32m.\x1b[0m" * 300 + "\n")

    utf16 = await server.read_file({"filePath": str(root / "out.txt")})
    log = await server.read_file({"filePath": str(root / "pytest.log")})

    assert utf16["status"] == "success" and utf16["content"] == "Grüße aus PowerShell\r\n", utf16
    assert log["status"] == "success" and log["content"].startswith("\x1b[32m."), log


async def test_a_file_that_cannot_be_sniffed_is_not_called_binary(ops, monkeypatch):
    """os.access says yes for every existing file on Windows: a locked one read as binary."""
    from plugins.file_ops import operations
    server, root = ops
    put(root / "locked.txt", "inside\n")

    def refusing_open(path, mode="r", *args, **kwargs):
        raise PermissionError(13, "locked", str(path))

    monkeypatch.setattr(operations, "open", refusing_open, raising=False)
    result = await server.read_file({"filePath": str(root / "locked.txt")})

    assert result.get("error_type") != "BinaryFileError", result


async def test_a_page_stops_at_the_unpaginated_size_and_says_where_to_go_on(ops):
    server, root = ops
    lines = [f"{i:04d} " + "x" * 94 + "\n" for i in range(200)]   # 100 characters a line, 20 KB in all
    path = root / "wide.txt"
    put(path, "".join(lines))

    first = await server.read_file({"filePath": str(path)})
    assert 0 < first["lines_read"] < 200 and len(first["content"]) <= PAGE_KB * 1024, first["lines_read"]
    next_offset = first["lines_read"] + 1
    assert f"offset={next_offset}" in first["note"] and first["line_cut"] is False

    second = await server.read_file({"filePath": str(path), "offset": next_offset})
    assert second["content"].startswith(lines[first["lines_read"]])


async def test_a_page_of_umlauts_stops_at_the_size_in_bytes(ops):
    server, root = ops
    put(root / "umlaut.txt", ("ä" * 49 + "\n") * 200)   # 50 characters, 99 bytes a line

    page = await server.read_file({"filePath": str(root / "umlaut.txt")})

    assert len(page["content"].encode("utf-8")) <= PAGE_KB * 1024 and page["lines_read"] == PAGE_KB * 1024 // 99


async def test_a_line_longer_than_a_page_is_cut_and_said_so(ops):
    server, root = ops
    path = root / "minified.js"
    put(path, "a" * (3 * PAGE_KB * 1024) + "\ntail\n")

    first = await server.read_file({"filePath": str(path)})
    rest = await server.read_file({"filePath": str(path), "offset": 2})

    assert first["line_cut"] is True and len(first["content"]) == PAGE_KB * 1024 and "offset=2" in first["note"]
    assert rest["content"] == "tail\n"


async def test_a_wrong_path_names_the_files_meant_but_never_a_secret(ops, monkeypatch):
    server, root = ops
    put(root / "report.txt", "r")
    put(root / "secrets.env", "KEY=1")
    monkeypatch.setattr(server_module, "is_secret", lambda path: Path(path).name == "secrets.env")

    typo = await server.read_file({"filePath": str(root / "reprot.txt")})
    near_secret = await server.read_file({"filePath": str(root / "secret.env")})

    assert typo["error_type"] == "FileNotFoundError" and str(root / "report.txt") in typo["error"], typo
    assert near_secret["error_type"] == "FileNotFoundError" and "secrets.env" not in near_secret["error"]


@pytest.mark.skipif(os.name != "nt", reason="Git Bash paths are a Windows form")
async def test_a_wrong_git_bash_path_gets_suggestions_too(ops):
    server, root = ops
    put(root / "report.txt", "r")
    drive, rest = str(root).split(":", 1)
    bash_path = f"/{drive.lower()}{rest.replace(chr(92), '/')}/reprot.txt"

    result = await server.read_file({"filePath": bash_path})

    assert result["error_type"] == "FileNotFoundError" and "report.txt" in result["error"], result
    suggested = result["error"].split("Did you mean: ", 1)[1].rstrip("?").split(", ")[0]
    again = await server.read_file({"filePath": suggested})
    assert again["status"] == "success" and again["content"] == "r", (suggested, again)


@pytest.mark.parametrize("codec", ["utf-16-le", "utf-16-be"])
async def test_a_utf16_file_is_edited_in_its_own_byte_order(ops, codec):
    server, root = ops
    path = root / "settings.reg"
    path.write_bytes(("﻿Grüße\r\nZeile\r\n").encode(codec))

    result = await edit(server, path, "Zeile", "Linie")

    assert result["status"] == "success", result
    assert path.read_bytes() == ("﻿Grüße\r\nLinie\r\n").encode(codec)


@pytest.mark.parametrize("codec, text", [
    ("latin-1", "; H\u00f6he \xa9 1992\r\nmove.w d0,d1\r\n"),
    ("cp1252", "; \u201eH\u00f6he\u201c 5 \u20ac\r\nmove.w d0,d1\r\n"),
])
@pytest.mark.parametrize("pad", [0, 3000], ids=["whole", "paged"])
async def test_a_single_byte_file_is_read_as_text_and_keeps_its_bytes(ops, codec, text, pad):
    """An old source: read_file showed replacement characters and the edit was refused, so it was edited past
    the tool with a script."""
    server, root = ops
    path = root / "old.s"
    text += "nop\r\n" * pad
    path.write_bytes(text.encode(codec))

    shown = await server.read_file({"filePath": str(path)})
    assert shown["encoding"] == codec and shown["content"].split("\r\n")[0] == text.split("\r\n")[0], shown
    result = await edit(server, path, "H\u00f6he", "Gr\u00f6\u00dfe")

    assert result["status"] == "success", result
    assert path.read_bytes() == text.replace("H\u00f6he", "Gr\u00f6\u00dfe").encode(codec)


async def test_a_character_the_files_encoding_lacks_changes_nothing(ops):
    server, root = ops
    path = root / "old.s"
    path.write_bytes("; H\u00f6he\n".encode("latin-1"))

    result = await edit(server, path, "H\u00f6he", "5 \u20ac")

    assert result["error_type"] == "EncodingError" and "latin-1" in result["error"] and "\u20ac" in result["error"], result
    assert path.read_bytes() == "; H\u00f6he\n".encode("latin-1") and [p.name for p in root.iterdir()] == ["old.s"]


async def test_one_damaged_character_does_not_make_a_utf8_file_latin1(ops):
    """Read as latin-1 every umlaut of it would come back as two wrong characters."""
    server, root = ops
    path = root / "notes.txt"
    path.write_bytes("Gr\u00fc\u00dfe, H\u00f6he\n".encode("utf-8") + b"\xff\n")

    shown = await server.read_file({"filePath": str(path)})

    assert shown["encoding"] == "utf-8" and shown["content"].startswith("Gr\u00fc\u00dfe, H\u00f6he\n"), shown


async def test_a_binary_file_is_not_edited_as_latin1(ops):
    server, root = ops
    path = root / "data.bin"
    path.write_bytes(b"\x00\xff\xfename\x00")

    result = await edit(server, path, "name", "game")

    assert result["status"] == "error" and path.read_bytes() == b"\x00\xff\xfename\x00", result


async def test_a_utf8_character_across_the_first_chunk_is_not_damage(ops):
    server, root = ops
    path = root / "long.txt"
    path.write_bytes(b"a" * 4095 + "\u00e4 \u00e4\n".encode("utf-8"))

    assert (await server.read_file({"filePath": str(path), "limit": 1}))["encoding"] == "utf-8"


@pytest.mark.parametrize("tool, params", [
    ("list_directory", {}),
    ("read_file", {}),
    ("replace_string_in_file", {"filePath": "x.txt", "oldString": "a"}),
    ("grep_search", {}),
])
async def test_a_missing_required_argument_is_named(ops, tool, params):
    """The framework does not check required: the model got "error: 'dir_path'" from a bare KeyError."""
    server, root = ops

    result = await getattr(server, tool)(params)

    assert result["status"] == "error" and "Missing required argument '" in result["error"], result


# --- pages ----------------------------------------------------------------------------------------------------------

async def test_a_page_of_a_long_file_is_read_in_one_go(ops, monkeypatch):
    """With a hop to a worker thread per line a page of a large file takes minutes on a busy machine."""
    server, root = ops
    path = root / "long.txt"
    put(path, "x\n" * 3000)
    loop, hops = asyncio.get_running_loop(), []
    real = loop.run_in_executor
    monkeypatch.setattr(loop, "run_in_executor", lambda *args: hops.append(args) or real(*args))

    page = await server.read_file({"filePath": str(path), "offset": 2000, "limit": 20})
    whole = await server.read_file({"filePath": str(path)})

    assert page["lines_read"] == 20 and page["total_lines"] == whole["total_lines"] == 3000, (page, whole)
    assert 1 <= len(hops) <= 4, f"{len(hops)} thread hops for two reads"


async def test_a_lone_carriage_return_is_no_line_end_on_any_page(ops):
    """The progress bar in a log: line 3 of a page is line 3 of the whole file, and of an edit."""
    server, root = ops
    path = root / "build.log"
    put(path, "start\r\n10%\r50%\r100%\r\ndone\nbye\n")

    whole = await server.read_file({"filePath": str(path)})
    page = await server.read_file({"filePath": str(path), "offset": 2, "limit": 2})
    changed = await edit(server, path, "done", "over")

    assert whole["total_lines"] == page["total_lines"] == 4, (whole, page)
    assert page["content"] == "10%\r50%\r100%\r\ndone\n"
    assert changed["changes"]["lines"] == [3, 3], changed


async def test_an_offset_before_the_first_line_is_the_first_and_one_past_the_end_says_so(ops):
    server, root = ops
    path = root / "short.txt"
    put(path, "one\ntwo\n")

    before = await server.read_file({"filePath": str(path), "offset": -5, "limit": 1})
    after = await server.read_file({"filePath": str(path), "offset": 3})
    last = await server.read_file({"filePath": str(path), "offset": 2})

    assert before["content"] == "one\n" and before["offset"] == 0, before
    assert after["status"] == "success" and after["content"] == "" and "2 lines" in after["note"], after
    assert "offset=3" in after["note"] and "note" not in last and last["content"] == "two\n", (after, last)


# --- blanks that differ -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, old, exact", [
    ("if (a ==  b) {\nend\n", "if (a == b) {", "if (a ==  b) {"),              # inside the line
    ("one  \ntwo\n", "one\ntwo", "one  \ntwo"),                              # trailing blanks
    ("x = 1\n\tfoo(  1)  # why\n", "foo( 1)", "foo(  1)"),                    # from the middle of a line
    ("a:\n\t\tdeep\n\t\tdeeper\n", "        deep\n        deeper", "\t\tdeep\n\t\tdeeper"),
    ("a\tb \nc\n", "a b\t\nc", "a\tb \nc"),                                  # blanks at the end of its line, too
    ("one  two   \nx\n", "one two ", "one  two   "),                           # blanks at its own end
    ("a =  1\r\nb\r\n", "a = 1\nb", "a =  1\nb"),                            # quoted with \n, as every oldString
])
async def test_the_exact_text_for_other_blanks_is_the_file_s_and_the_edit_with_it_succeeds(ops, text, old, exact):
    server, root = ops
    path = root / "a.txt"
    put(path, text)

    missed = await edit(server, path, old, "NEW")
    assert missed["error_type"] == "WhitespaceMatchError" and text_of(path) == text, missed
    assert missed["corrected_old_string"] == exact and exact in text.replace("\r\n", "\n"), missed

    assert (await edit(server, path, missed["corrected_old_string"], "NEW"))["status"] == "success"
    assert text_of(path).replace("\r\n", "\n") == text.replace("\r\n", "\n").replace(exact, "NEW")


async def test_other_blanks_in_several_places_are_counted_not_guessed(ops):
    server, root = ops
    path = root / "a.py"
    put(path, "class A:\n\t\tlimit = 1\n\nclass B:\n  limit = 1\n")

    missed = await edit(server, path, "    limit = 1", "    limit = 2")

    assert missed["error_type"] == "WhitespaceMatchError" and missed["occurrences"] == 2, missed
    assert "corrected_old_string" not in missed and "lines 2, 5" in missed["error"], missed


async def test_blanks_alone_are_no_near_match(ops):
    server, root = ops
    path = root / "a.txt"
    put(path, "one two\n")
    assert (await edit(server, path, "\t\t\t", "x"))["error_type"] == "StringNotFoundError"


async def test_the_search_for_a_near_match_runs_off_the_event_loop(ops, monkeypatch):
    server, root = ops
    path = root / "a.txt"
    put(path, "one  two\n")
    ran, real = [], edit_text._whitespace_mismatch

    def recording(*args):
        ran.append(threading.current_thread())
        return real(*args)

    monkeypatch.setattr(edit_text, "_whitespace_mismatch", recording)
    assert (await edit(server, path, "one two", "x"))["error_type"] == "WhitespaceMatchError"
    assert ran and threading.main_thread() not in ran


# --- damaged bytes, mixed line endings, texts that name nothing --------------------------------------------------------

DAMAGED = "Gr\u00fc\u00dfe\n".encode("utf-8") + b"torn \xff\xe9 line\nlast\n"


async def test_an_edit_keeps_the_damaged_bytes_of_a_utf8_file(ops):
    server, root = ops
    path = root / "notes.txt"
    path.write_bytes(DAMAGED)

    beside = await edit(server, path, " line\nlast", " row\nend \u00e4")

    assert beside["status"] == "success", beside
    assert path.read_bytes() == DAMAGED.replace(b" line\nlast", " row\nend \u00e4".encode("utf-8"))


async def test_a_replacement_character_in_old_string_is_explained(ops):
    """read_file shows U+FFFD for a damaged byte: quoted back, it is not in the file."""
    server, root = ops
    path = root / "notes.txt"
    path.write_bytes(DAMAGED)
    shown = (await server.read_file({"filePath": str(path)}))["content"].split("\n")[1]
    assert "\ufffd" in shown

    missed = await edit(server, path, shown, "x")

    assert missed["error_type"] == "StringNotFoundError" and "damaged bytes" in missed["hint"], missed
    json.dumps(missed, ensure_ascii=False).encode("utf-8")   # no half character of ours in the answer
    assert path.read_bytes() == DAMAGED


async def test_a_text_that_stands_with_both_line_endings_is_ambiguous(ops):
    server, root = ops
    path = root / "mixed.txt"
    put(path, "x\ny\n--\nx\r\ny\r\n")

    either = await edit(server, path, "x\ny", "z")
    assert either["error_type"] == "AmbiguousMatchError" and either["occurrences"] == 2, either

    named = await edit(server, path, "x\r\ny", "z")   # only one place has it with these
    assert named["status"] == "success" and text_of(path) == "x\ny\n--\nz\r\n", named


@pytest.mark.parametrize("arguments, said", [
    ({"oldString": "", "newString": "x"}, "oldString is empty"),
    ({"oldString": "one", "newString": "one"}, "nothing would change"),
    ({"oldString": "nowhere", "newString": "nowhere"}, "nothing would change"),
    ({"oldString": "one\r\ntwo", "newString": "one\ntwo"}, "nothing would change"),
    ({"oldString": "one", "newString": 1}, "newString has to be the text itself"),
    ({"oldString": ["one"], "newString": "x"}, "oldString has to be the text itself"),
    ({"oldString": "one", "newString": "\ud83d"}, "half a character"),
])
async def test_an_edit_that_names_nothing_to_change_says_so(ops, arguments, said):
    server, root = ops
    path = root / "a.txt"
    put(path, "one\r\ntwo\r\n")
    result = await server.replace_string_in_file({"filePath": str(path), **arguments})
    assert result["error_type"] == "ValidationError" and said in result["error"], result
    assert text_of(path) == "one\r\ntwo\r\n"


async def test_an_empty_file_is_filled_by_an_empty_old_string(ops):
    server, root = ops
    path = root / "new.txt"
    put(path, "")
    assert (await edit(server, path, "", "text"))["status"] == "success" and text_of(path) == "text"


# --- characters the model is not shown ------------------------------------------------------------------------------

async def as_the_model_reads(server, path: Path) -> str:
    """The file's text after read_file and what the agent loop does to every result."""
    result = await server.read_file({"filePath": str(path)})
    return json.loads(model_copy(result, "file_ops_read_file", None))["content"]


@pytest.mark.parametrize("line", [
    "- \U0001F469\u200D\U0001F4BB guide", "title: \u0645\u06CC\u200C\u062E\u0648\u0627\u0647\u0645",
    "\u0641\u0627\u06CC\u0644 PDF\u200C\u0647\u0627", "\u0D05\u0D35\u0D28\u0D4D\u200D \u0D35\u0D28\u0D4D\u0D28\u0D41",
    "Mu\u0308ller GmbH",
], ids=["joined emoji", "Persian", "Persian plural of a Latin word", "Malayalam", "decomposed umlaut"])
async def test_the_model_reads_a_line_whose_joiners_and_marks_carry_meaning_as_the_file_has_it(ops, line):
    server, root = ops
    path = root / "notes.md"
    put(path, f"first\n{line}\nlast\n")
    copied = next(row for row in (await as_the_model_reads(server, path)).splitlines() if row.endswith(line))
    assert (await edit(server, path, copied.split("\t")[-1], "changed"))["status"] == "success"
    assert text_of(path) == "first\nchanged\nlast\n"


@pytest.mark.parametrize("text, old, new, after", [
    ("a\nfoo\u200bbar baz\nc\n", "foobar baz", "foobar qux", "a\nfoo\u200bbar qux\nc\n"),
    # direction marks beside the changed word are the file's, also in a line quoted for context only
    ("\u200fshalom\u200e = 1\u200e;\n", "shalom = 1;", "shalom = 2;", "\u200fshalom\u200e = 2\u200e;\n"),
    ("one\u200b two\nthree\n", "one two\nthree\n", "one two\nTHREE\n", "one\u200b two\nTHREE\n"),
    ("a\u200bb\r\nc\u200bd\r\n", "ab\ncd\n", "ab\nnew\ncd\n", "a\u200bb\r\nnew\r\nc\u200bd\r\n"),
    ("ab\u200e\ncd\n", "ab\n", "abX\n", "abX\u200e\ncd\n"),   # inserted behind the character before it
    ("\ufefffirst\nsecond\n", "first", "1st", "\ufeff1st\nsecond\n"),
    ("y" * 300 + "\u200b" + "z" * 300 + " end\n", "zz end", "zz END", "y" * 300 + "\u200b" + "z" * 300 + " END\n"),
])
async def test_a_text_as_the_model_reads_it_is_found_and_the_file_keeps_its_invisible_characters(
        ops, text, old, new, after):
    server, root = ops
    target = root / "a.txt"
    put(target, text)
    assert old in (await as_the_model_reads(server, target)).replace("\r\n", "\n"), "the model never saw this text"

    result = await edit(server, target, old, new)
    assert result["status"] == "success", result
    assert text_of(target) == after
    assert "note" not in result["changes"], result


async def test_invisible_characters_inside_the_replaced_text_go_with_it_and_are_counted(ops):
    server, root = ops
    target = root / "a.txt"
    put(target, "x = o\u200bl\u200bd;\n")
    result = await edit(server, target, "x = old;", "x = new;")
    assert text_of(target) == "x = new;\n", result
    assert "2 invisible" in result["changes"]["note"], result


async def test_two_places_the_model_reads_alike_are_ambiguous(ops):
    server, root = ops
    target = root / "a.txt"
    put(target, "foo bar\nfoo\u200b bar\n")
    for regex in (False, True):
        result = await server.replace_string_in_file(
            {"filePath": str(target), "oldString": "foo bar", "newString": "x", "regex": regex})
        assert result["error_type"] == "AmbiguousMatchError" and result["occurrences"] == 2, (regex, result)
    assert text_of(target) == "foo bar\nfoo\u200b bar\n"


async def test_the_exact_text_for_other_blanks_beside_an_invisible_character_can_be_sent_back(ops):
    server, root = ops
    target = root / "a.txt"
    put(target, "a\u200b  b\n")
    missed = await edit(server, target, "a b", "c d")
    assert missed["error_type"] == "WhitespaceMatchError", missed
    assert (await edit(server, target, missed["corrected_old_string"], "c d"))["status"] == "success"
    assert text_of(target) == "c d\n"


async def test_an_old_string_that_names_an_invisible_character_finds_it(ops):
    server, root = ops
    target = root / "a.txt"
    for old, regex in (("a\u200bb", False), (r"a\u200bb", True)):
        put(target, "ab a\u200bb\n")
        result = await server.replace_string_in_file(
            {"filePath": str(target), "oldString": old, "newString": "X", "regex": regex})
        assert text_of(target) == "ab X\n", (old, result)


async def test_a_pattern_that_names_an_invisible_character_at_several_places_is_ambiguous(ops):
    server, root = ops
    target = root / "a.txt"
    put(target, "a\u200bb c\u200bd\n")
    result = await server.replace_string_in_file(
        {"filePath": str(target), "oldString": r"\u200b", "newString": "", "regex": True})
    assert result["error_type"] == "AmbiguousMatchError" and result["occurrences"] == 2, result


async def test_a_file_that_holds_nothing_but_a_bom_is_filled_behind_it(ops):
    server, root = ops
    target = root / "a.txt"
    put(target, "\ufeff")
    result = await edit(server, target, "", "text\n")
    assert result["status"] == "success" and text_of(target) == "\ufefftext\n", result


async def test_a_control_character_is_shown_and_tells_two_places_apart(ops):
    server, root = ops
    target = root / "a.txt"
    put(target, "foo bar\u200b\nfoo\x01 bar\n")
    assert "foo\x01 bar" in await as_the_model_reads(server, target), "the loop takes control characters out now"
    result = await edit(server, target, "foo bar", "x")
    assert result["status"] == "success" and text_of(target) == "x\u200b\nfoo\x01 bar\n", result
