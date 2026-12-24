"""Which hits of the shared index an instance may see, and what filter_pattern lets through."""
from __future__ import annotations

import os
import weakref
from pathlib import Path

import pytest

from plugins.file_ops import index_pass, search_base
from plugins.file_ops.tests.index_testkit import call, hits, make, words, write

pytestmark = pytest.mark.slow


@pytest.fixture(autouse=True)
def _cheap_model(monkeypatch):
    monkeypatch.setattr(index_pass, "compute_embeddings", words)


async def _no_pass(budget=None):
    return None


def link_folder(link: Path, target: Path) -> None:
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


# --- whose files ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("same_process", [True, False])
async def test_a_reader_gets_no_hit_from_a_folder_it_may_not_read(tmp_path, monkeypatch, same_process):
    """The nearest twelve lie in the builder's other folder; the reader gets its own all the same."""
    twin = "def salary_table():\n    return 1\n"
    tree = write(tmp_path / "tree", {
        **{f"closed/s{i:02d}.py": f"def salary(salary_{i}):\n    return salary\n" for i in range(12)},
        "open/list.py": "def salary_open():\n    pass\n", "open/x/twin.py": twin, "closed/twin.py": twin})
    owner = make(tree, tmp_path / "store", collection_name="shared")
    await owner.search_engine.rebuild_index()
    reader = make(tree / "open", tmp_path / "store", "ro", collection_name="shared", enable_indexing=False)
    if not same_process:
        monkeypatch.setattr(search_base, "_BUILDERS", weakref.WeakValueDictionary())

    answer = await call(reader, "semantic_search", query="salary", max_results=5)

    assert {hit["filename"] for hit in answer["results"]} == {"list.py", "twin.py"}
    assert "closed" not in str(answer), answer
    everything = await hits(owner, "salary", max_results=5)
    assert all("closed" in hit["file_path"] for hit in everything), "fixture: the nearest lie elsewhere"
    await reader.stop_plugin()
    await owner.stop_plugin()


async def test_a_reader_whose_folder_has_nothing_near_is_told_so(tmp_path, monkeypatch):
    tree = write(tmp_path / "tree", {"closed/salary.py": "def salary():\n    pass\n", "open/notes.txt": "tea\n"})
    owner = make(tree / "closed", tmp_path / "store", collection_name="shared")
    await owner.search_engine.rebuild_index()
    monkeypatch.setattr(search_base, "_BUILDERS", weakref.WeakValueDictionary())
    reader = make(tree / "open", tmp_path / "store", "ro", collection_name="shared", enable_indexing=False)

    answer = await call(reader, "semantic_search", query="salary")

    assert answer["count"] == 0 and "none in a file this tool may read" in answer["message"]
    assert "salary.py" not in str(answer)
    await reader.stop_plugin()
    await owner.stop_plugin()


async def test_a_secret_file_in_the_index_is_no_hit(tmp_path, monkeypatch):
    tree = write(tmp_path / "tree", {"payroll.py": "def salary():\n    pass\n", "tea.py": "def tea():\n    pass\n"})
    server = make(tree, tmp_path / "store")
    await server.search_engine.rebuild_index()
    monkeypatch.setattr(search_base, "is_secret", lambda path: Path(path).name == "payroll.py")

    assert [hit["filename"] for hit in await hits(server, "salary")] == ["tea.py"]
    await server.stop_plugin()


async def test_a_hit_behind_a_link_out_of_the_tree_is_none(tmp_path):
    """The folder was indexed, then replaced by a link to somewhere else that holds a file of the name."""
    tree = write(tmp_path / "tree", {"pay/salary.py": "def salary():\n    pass\n", "tea.py": "def tea():\n    pass\n"})
    outside = write(tmp_path / "outside", {"salary.py": "def private():\n    pass\n"})
    server = make(tree, tmp_path / "store")
    await server.search_engine.rebuild_index()
    server.search_engine.freshen = _no_pass
    (tree / "pay" / "salary.py").unlink()
    (tree / "pay").rmdir()
    link_folder(tree / "pay", outside)
    assert (tree / "pay" / "salary.py").is_file(), "fixture"

    assert [hit["filename"] for hit in await hits(server, "salary")] == ["tea.py"]
    await server.stop_plugin()


async def test_a_copy_named_by_a_hit_has_its_own_name(tmp_path):
    """The document is the original's; the filter wants the copy."""
    text = "salary rules\n"
    tree = write(tmp_path / "tree", {"rules.txt": text, "old/rules_2019.md": text})
    server = make(tree, tmp_path / "store")
    await server.search_engine.rebuild_index()

    [hit] = await hits(server, "salary", filter_pattern="*.md")
    assert Path(hit["file_path"]).name == hit["filename"] == "rules_2019.md" and hit["extension"] == ".md"
    await server.stop_plugin()


async def test_hits_in_files_that_are_gone_make_room_for_the_next(tmp_path):
    tree = write(tmp_path / "tree", {
        **{f"gone{i}.py": f"def salary(salary_{i}):\n    pass\n" for i in range(3)},
        **{f"here{i}.py": f"def pay_salary_{i}(of, whom, when):\n    pass\n" for i in range(3)}})
    server = make(tree, tmp_path / "store")
    await server.search_engine.rebuild_index()
    server.search_engine.freshen = _no_pass
    for path in tree.glob("gone*.py"):
        path.unlink()

    assert len(await hits(server, "salary", max_results=3)) == 3
    for path in tree.glob("*.py"):
        path.unlink()
    answer = await call(server, "semantic_search", query="salary")
    assert answer["count"] == 0 and "6 of them are in files that are gone" in answer["message"]
    await server.stop_plugin()


async def test_a_document_without_metadata_is_no_error(tmp_path):
    tree = write(tmp_path / "tree", {"tea.py": "def tea():\n    pass\n"})
    server = make(tree, tmp_path / "store")
    await server.search_engine.rebuild_index()
    store = server.search_engine._vector_store
    real = store.query
    store.query = lambda **kwargs: {**real(**kwargs), "metadatas": [[None]]}

    [hit] = await hits(server, "tea")
    assert hit["file_path"] == str(tree / "tea.py") and hit["line"] == 1
    await server.stop_plugin()


# --- filter_pattern -------------------------------------------------------------------------------------------------

@pytest.fixture
async def two_searches(tmp_path):
    """The files a pattern leaves of a semantic search, and of a grep over the same tree."""
    names = ["src/api/login.py", "src/web/login.ts", "tests/test_login.py", "login.md", "src/setup.cfg"]
    tree = write(tmp_path / "tree", {name: "login = 1\n" for name in names})
    for name in names:       # no two of the same content, or one is named with the other
        (tree / name).write_text(f"login = 1 of {name}\n")
    server = make(tree, tmp_path / "store")
    await server.search_engine.rebuild_index()

    async def search(pattern):
        semantic = await hits(server, "login", filter_pattern=pattern)
        grep = await call(server, "grep_search", query="login", include_pattern=pattern)
        return {Path(hit["file_path"]).relative_to(tree).as_posix() for hit in semantic}, \
            {Path(match["file_path"]).relative_to(tree).as_posix() for match in grep["matches"]}

    yield search
    await server.stop_plugin()


@pytest.mark.parametrize("pattern, files", [
    ("*.py", 2), ("src/**/*.py", 1), ("src/api/*.py", 1), ("*.{py,ts}", 3), ("tests/*", 1), ("**/api/**", 1),
    ("test_*.py", 1), ("SRC/API/*.PY", 1), ("tree/src/**", 3), ("./tests/*.py", 1), ('["*.ts", "*.md"]', 2)])
async def test_filter_pattern_reads_a_glob_as_grep_does(two_searches, pattern, files):
    semantic, grep = await two_searches(pattern)
    assert semantic == grep and len(semantic) == files


async def test_a_filter_that_can_match_nothing_says_what_to_write(tmp_path):
    tree = write(tmp_path / "tree", {"tea.py": "def tea():\n    pass\n"})
    server = make(tree, tmp_path / "store")
    for wrong, advice in [(str(tmp_path / "elsewhere" / "*.py"), "relative"), (7, "glob")]:
        answer = await call(server, "semantic_search", query="tea", filter_pattern=wrong)
        assert answer["status"] == "error" and advice in answer["error"], answer
    await server.stop_plugin()


async def test_the_disk_is_asked_once_about_every_place_of_a_hit(tmp_path, monkeypatch):
    """Ten hits in one file with many copies: asked for each hit anew, a search took seconds."""
    text = "".join(f"def salary_{i}():\n    pass\n" for i in range(10))
    tree = write(tmp_path / "tree", {f"copy{i}/pay.py": text for i in range(5)})
    server = make(tree, tmp_path / "store")
    await server.search_engine.rebuild_index()
    asked, real = [], server.search_engine._may_name

    def may_name(path, roots):
        asked.append(str(path))
        return real(path, roots)

    monkeypatch.setattr(server.search_engine, "_may_name", may_name)
    found = await hits(server, "salary", max_results=10)

    assert len(found) == 10 and found[0]["same_content_count"] == 4, "fixture"
    assert len(asked) == len(set(asked)) == 5
    await server.stop_plugin()
