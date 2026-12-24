"""What grep_search, search_files and list_directory answer, on both engines, driven through call_with_status."""
from __future__ import annotations

import asyncio
import os
import subprocess
from pathlib import Path

import pytest

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from agent_system.tools.status import StatusHandler, get_status_bus
from agent_system.utils import path_sandbox
from plugins.file_ops import line_regex
from plugins.file_ops.server import FileOpsServer

windows_only = pytest.mark.skipif(os.name != "nt", reason="the hidden attribute and Git Bash's drives are Windows'")


class _LastLines(StatusHandler):
    """The status lines that closed a call."""

    def __init__(self):
        self.closing = []

    async def process(self, event):
        if event.phase.value in ("end", "error"):
            self.closing.append(event.message)


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / "Root"
    folder.mkdir()
    return folder


@pytest.fixture
async def ask(root, tmp_path):
    """``ask(tool, **params)`` through a real server; every call closes with one short status line."""
    def server(**search):
        config = ToolServerConfig(type="file_ops", enabled=True)
        config.allowed_directories = [str(root)]
        config.search = {"enable_indexing": False, "enable_semantic_search": False,
                         "chroma_db_path": str(tmp_path / "vectors"), **search}
        return FileOpsServer("fs", AgentSystemConfig(), config)

    lines = _LastLines()
    bus = get_status_bus()
    bus.add_handler(lines)
    plain = server()

    async def call(tool, _server=plain, **params):
        lines.closing.clear()
        result = await _server.call_with_status(f"fs_{tool}", params)
        assert len(lines.closing) == 1 and len(lines.closing[0]) <= 140, lines.closing
        return result

    call.server = server
    yield call
    bus.remove_handler(lines)


def hits(result, root):
    assert result["status"] == "success", result
    return {(Path(m["file_path"]).relative_to(root).as_posix(), m["line_number"]) for m in result["matches"]}


def names(result, root, kind="files"):
    assert result["status"] == "success", result
    return {Path(p).relative_to(root).as_posix() for p in result[kind]}


# --- a pattern that backtracks badly ---------------------------------------------------------------------------------

async def test_a_regex_that_never_ends_is_stopped_and_the_loop_goes_on(ask, root, monkeypatch):
    """ripgrep finds the "ab" at the end of the line at once; Python's reading of that line does not come back."""
    monkeypatch.setattr(line_regex, "MATCH_SECONDS", 1.0)
    (root / "first.txt").write_text("ab\n")
    (root / "trap.txt").write_text("a" * 60 + "! ab\n")
    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    ticking = asyncio.create_task(tick())
    result = await ask("grep_search", query="(a|aa)+b", is_regex=True)
    ticking.cancel()

    assert result["status"] == "error" and result["error_type"] == "RegexError", result
    assert "matches" not in result, "a part of the answer reads as all of it"
    assert "trap.txt" in result["error"] and "narrower" in result["error"], result
    assert ticks >= 5, f"the event loop stood still ({ticks} ticks in a second)"


# --- lines -----------------------------------------------------------------------------------------------------------

async def test_a_lone_cr_is_a_character_of_its_line(ask, root, search_engine):
    """A progress bar in a log: the number a search gives is the line read_file shows there."""
    (root / "build.log").write_bytes(b"start\n0%\r50%\r100%\nERROR disk full\n")

    found = await ask("grep_search", query="ERROR")
    page = await ask("read_file", filePath=str(root / "build.log"), offset=found["matches"][0]["line_number"], limit=1)
    across = await ask("grep_search", query="^0%.*100%$", is_regex=True, context_lines=0)

    assert page["content"] == "ERROR disk full\n", (found, page)
    assert [(m["line_number"], m["line_content"]) for m in across["matches"]] == [(2, "0%\r50%\r100%")]
    assert found["engine"] == across["engine"] == search_engine


async def test_every_cr_before_a_line_end_belongs_to_it(ask, root, search_engine):
    (root / "twice.txt").write_bytes(b"one\r\r\ntwo needle\r\r\nthree\r\n")

    result = await ask("grep_search", query="needle$", is_regex=True)

    assert [(m["line_number"], m["line_content"], m["context_before"], m["context_after"])
            for m in result["matches"]] == [(2, "two needle", ["one"], ["three"])]


@pytest.mark.parametrize("query, lines", [
    (r"needle\z", {1, 3, 4}), (r"needle\Z", {1, 3, 4}), ("needle$", {1, 3, 4}), (r"\Aneedle", {2, 3}),
    (r"needle(\z| at)", {1, 2, 3, 4}), (r"[$]\z", {5}), (r"\\z$", {6}),
])
async def test_the_ends_of_the_text_are_the_ends_of_a_line(ask, root, search_engine, query, lines):
    text = "a needle\nneedle at start\nneedle\nthe needle\n5 $\n5 \\z\nnone"
    (root / "unix.txt").write_text(text, newline="\n")
    (root / "windows.txt").write_text(text, newline="\r\n")

    result = await ask("grep_search", query=query, is_regex=True)

    assert hits(result, root) == {(name, line) for name in ("unix.txt", "windows.txt") for line in lines}
    assert result["engine"] == search_engine


async def test_blanks_in_braces_are_text(ask, root):
    """ripgrep takes "{ 2 }" for a repeat of what stands before it."""
    (root / "a.c").write_text("int m[2] = { 1, 2 };\nint n[] = { 2 };\n")

    for query, line in ((r"\] = { 1, 2 };", 1), (r"n\[\] = { 2 }", 2), (r"^int{1,2} m", 1)):
        assert hits(await ask("grep_search", query=query, is_regex=True), root) == {("a.c", line)}, query


async def test_a_class_under_the_verbose_flag_keeps_its_blank(ask, root):
    (root / "a.txt").write_text("x needle\nneedle\n")

    result = await ask("grep_search", query="(?x) [ y] needle", is_regex=True)

    assert hits(result, root) == {("a.txt", 1)}


# --- UTF-16 ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bom, codec", [(b"\xff\xfe", "utf-16-le"), (b"\xfe\xff", "utf-16-be")])
async def test_a_utf16_file_is_searched_as_read_file_shows_it(ask, root, search_engine, bom, codec):
    (root / "out.txt").write_bytes(bom + "Größe needle\r\nzweite Zeile\r\nneedle am Ende\r\n".encode(codec))
    (root / "wide.txt").write_bytes("needle".encode("utf-32"))      # the same first bytes, and NUL characters in it

    plain = await ask("grep_search", query="NEEDLE")
    regex = await ask("grep_search", query=r"^größe\b", is_regex=True, include_pattern="*.txt")

    assert hits(plain, root) == {("out.txt", 1), ("out.txt", 3)}
    assert plain["matches"][0]["line_content"] == "Größe needle"
    assert hits(await ask("grep_search", query="n.e.e.d", is_regex=True), root) == set()
    assert hits(regex, root) == {("out.txt", 1)}
    assert plain["engine"] == regex["engine"] == search_engine


# --- hidden and private ----------------------------------------------------------------------------------------------

async def test_an_ignore_file_brings_no_hidden_entry_back(ask, root):
    """ripgrep takes a "!rule" as a wish to see the entry; the walk leaves hidden files out for a reason of their own."""
    (root / ".gitignore").write_text(".env*\n!.env.example\n!.github/\n")
    (root / ".github").mkdir()
    for name in (".env.example", ".github/ci.yml", "plain.txt"):
        (root / name).write_text("needle\n")

    assert names(await ask("search_files", pattern="**/*"), root) == {"plain.txt"}
    assert hits(await ask("grep_search", query="needle"), root) == {("plain.txt", 1)}
    assert hits(await ask("grep_search", query="needle", include_pattern="*"), root) == {("plain.txt", 1)}
    everything = await ask("search_files", pattern="**/*", include_ignored=True)
    assert {".env.example", ".github/ci.yml"} <= names(everything, root)


@windows_only
async def test_nor_one_with_the_hidden_attribute(ask, root):
    (root / ".gitignore").write_text("!shy.txt\n!closed/\n")
    (root / "closed").mkdir()
    for name in ("shy.txt", "closed/in.txt", "plain.txt"):
        (root / name).write_text("needle\n")
    for name in ("shy.txt", "closed"):
        subprocess.run(["attrib", "+h", str(root / name)], check=True)

    assert names(await ask("search_files", pattern="**/*"), root) == {"plain.txt"}
    assert hits(await ask("grep_search", query="needle"), root) == {("plain.txt", 1)}
    assert hits(await ask("grep_search", query="needle", include_pattern="*.txt"), root) == {("plain.txt", 1)}


@pytest.mark.parametrize("more", [{}, {"recursive": True}, {"include_ignored": True}])
async def test_a_listing_names_no_private_file(ask, root, monkeypatch, more):
    (root / "local.env").write_text("TOKEN=secret")
    (root / "settings.yaml").write_text("a: 1")
    (root / "sessions").mkdir()
    (root / "notes").mkdir()
    monkeypatch.setattr(path_sandbox, "SECRETS_DIR", root)
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(root / "sessions"))

    result = await ask("list_directory", dir_path=str(root), **more)

    assert names(result, root) == {"settings.yaml"} and names(result, root, "directories") == {"notes"}


# --- patterns as they are sent ---------------------------------------------------------------------------------------

def _git_bash(path: Path) -> str:
    drive, rest = str(path.resolve()).split(":", 1)
    return f"/{drive.lower()}{rest.replace(chr(92), '/')}"


@pytest.mark.parametrize("spelt", [
    lambda root: str(root),
    lambda root: str(root).lower(),
    lambda root: root.as_posix().upper(),
    lambda root: root.name.lower(),       # the folder's own name in front
    pytest.param(_git_bash, marks=windows_only),
], ids=["as it is", "lower", "upper", "tail", "git bash"])
async def test_a_pattern_names_the_folder_in_any_spelling(ask, root, spelt):
    (root / "Src").mkdir()
    (root / "Src" / "Main.py").write_text("needle\n")
    (root / "other.py").write_text("needle\n")
    pattern = f"{spelt(root)}/src/*.py"

    assert names(await ask("search_files", pattern=pattern), root) == {"Src/Main.py"}
    assert names(await ask("search_files", pattern=[pattern, "*.md"]), root) == {"Src/Main.py"}
    assert hits(await ask("grep_search", query="needle", include_pattern=pattern), root) == {("Src/Main.py", 1)}
    listed = await ask("list_directory", dir_path=str(root), recursive=True, pattern=pattern)
    assert names(listed, root) == {"Src/Main.py"}


async def test_a_pattern_for_another_place_is_refused(ask, root, tmp_path):
    """It can match nothing here, and "0 matches" reads as "there is no such file"."""
    (root / "a.py").write_text("needle\n")
    elsewhere = f"{tmp_path.as_posix()}/elsewhere/*.py"

    for result in (await ask("search_files", pattern=elsewhere),
                   await ask("grep_search", query="needle", include_pattern=elsewhere),
                   await ask("list_directory", dir_path=str(root), pattern=elsewhere)):
        assert result["status"] == "error" and result["error_type"] == "ValidationError", result
        assert "relative" in result["error"], result
    assert names(await ask("search_files", pattern=[elsewhere, "*.py"]), root) == {"a.py"}


@pytest.mark.parametrize("given", [["*.py", "docs/*.md"], '["*.py", "docs/*.md"]', "{*.py,docs/*.md}"])
async def test_several_globs_are_any_of_them(ask, root, given):
    (root / "docs").mkdir()
    for name in ("a.py", "docs/b.md", "docs/c.txt", "d.md"):
        (root / name).write_text("needle\n")

    wanted = {"a.py", "docs/b.md"}
    assert names(await ask("search_files", pattern=given), root) == wanted
    assert hits(await ask("grep_search", query="needle", include_pattern=given), root) == {(n, 1) for n in wanted}
    listed = await ask("list_directory", dir_path=str(root), recursive=True, pattern=given)
    assert names(listed, root) == wanted


@pytest.mark.parametrize("tool, params, named", [
    ("grep_search", {"query": ""}, "query"),
    ("grep_search", {"query": "", "is_regex": True}, "query"),
    ("grep_search", {"query": 5}, "query"),
    ("grep_search", {"query": ["needle"]}, "query"),
    ("semantic_search", {"query": 5}, "query"),
    ("grep_search", {"query": "needle", "include_pattern": 5}, "include_pattern"),
    ("grep_search", {"query": "needle", "include_pattern": ["*.py", 5]}, "include_pattern"),
    ("search_files", {"pattern": ""}, "pattern"),
    ("search_files", {"pattern": "  "}, "pattern"),
    ("search_files", {"pattern": {"glob": "*.py"}}, "pattern"),
    ("list_directory", {"dir_path": ".", "pattern": 5}, "pattern"),
    ("list_directory", {"dir_path": 5}, "dir_path"),
])
async def test_an_argument_that_names_nothing_is_said_by_name(ask, root, tool, params, named):
    (root / "a.py").write_text("needle\n")
    params = {**params, "dir_path": str(root)} if params.get("dir_path") == "." else params

    result = await ask(tool, **params)

    assert result["status"] == "error" and result["error_type"] == "ValidationError", result
    assert result["error"].startswith(named), result


async def test_a_blank_include_is_none_and_a_blank_query_is_itself(ask, root):
    (root / "a.txt").write_text("one two\nthree  four\n\tfive\n")

    assert hits(await ask("grep_search", query="three", include_pattern=" "), root) == {("a.txt", 2)}
    assert hits(await ask("grep_search", query="  "), root) == {("a.txt", 2)}
    assert hits(await ask("grep_search", query="\t"), root) == {("a.txt", 3)}


async def test_one_exclude_pattern_without_its_list_hides_only_what_it_names(ask, root):
    (root / "build").mkdir()
    for name in ("a.py", "build/b.py"):
        (root / name).write_text("needle\n")
    server = ask.server(exclude_patterns="**/build/**")

    assert names(await ask("search_files", server, pattern="*.py"), root) == {"a.py"}
    assert hits(await ask("grep_search", server, query="needle"), root) == {("a.py", 1)}
