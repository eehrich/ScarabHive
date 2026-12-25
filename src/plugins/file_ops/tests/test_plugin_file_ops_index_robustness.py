"""The semantic index with files, processes and settings that do not behave: one odd file does not end it, a process
that is stopped keeps what it stored, and nothing of it holds the event loop."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
import types
from pathlib import Path

import pytest

from agent_system import paths
from agent_system.utils.vector_store import VectorStore
from plugins.file_ops import index_driver, index_pass, index_records, search_base, symbols
from plugins.file_ops.tests.index_testkit import age, call, hits, look, make, until, words, write

pytestmark = pytest.mark.slow


@pytest.fixture(autouse=True)
def _cheap_model(monkeypatch):
    monkeypatch.setattr(index_pass, "compute_embeddings", words)


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "tree"
    root.mkdir()
    return root


def stored(engine) -> int:
    return engine._vector_store.count(engine._collection_name)


def booked(engine) -> int:
    return sum(map(len, engine.file_symbol_ids.values()))


def state_of(engine) -> dict:
    return json.loads(engine._state_path.read_text(encoding="utf-8"))


async def test_a_rebuild_does_not_go_on_over_a_collection_that_cannot_be_deleted(tmp_path, tree, monkeypatch):
    write(tree, {"gone.py": "def old_teapot():\n    pass\n", "good.py": "def good_kettle():\n    pass\n"})
    server = make(tree, tmp_path / "store")
    engine = server.search_engine
    await engine.rebuild_index()
    (tree / "gone.py").unlink()
    with monkeypatch.context() as patched:
        patched.setattr(engine._vector_store, "delete_collection", lambda name: False)
        with pytest.raises(index_pass.VectorStoreError, match="could not be cleared"):
            await engine.rebuild_index(incremental=False)

    await engine.rebuild_index()

    assert stored(engine) == booked(engine) > 0
    assert [hit["filename"] for hit in await hits(server, "old teapot", max_results=5)] == ["good.py"]
    await server.stop_plugin()


# --- one odd file ---------------------------------------------------------------------------------------------------

async def test_a_file_no_parser_reads_does_not_end_the_index(tmp_path, tree):
    chain = "def dispatch(op):\n    if op == 0:\n        return 0\n" + "".join(
        f"    elif op == {i}:\n        return {i}\n" for i in range(1, 6000))
    write(tree, {"dispatch.py": chain, "good.py": "def good_kettle():\n    pass\n"})
    server = make(tree, tmp_path / "store")
    await server.search_engine.rebuild_index()

    assert server.search_engine._index_built
    assert [hit["filename"] for hit in await hits(server, "good kettle", max_results=1)] == ["good.py"]
    assert (await hits(server, "dispatch op", max_results=1))[0]["filename"] == "dispatch.py"
    await server.stop_plugin()


async def test_a_file_that_fails_is_left_out_counted_and_read_again_once_it_changes(
        tmp_path, tree, monkeypatch, caplog):
    write(tree, {"odd.py": "def odd_teapot():\n    pass\n", "good.py": "def good_kettle():\n    pass\n"})
    cut = symbols.documents

    def documents(path, text):
        if path.name == "odd.py":
            raise RecursionError("too deep")
        return cut(path, text)

    monkeypatch.setattr(symbols, "documents", documents)
    server = make(tree, tmp_path / "store")
    engine = server.search_engine
    told = []

    async def progress(message):
        told.append(message)

    with caplog.at_level(logging.WARNING):
        await engine.rebuild_index(progress)

    assert engine._index_built and tree / "good.py" in engine.file_mtimes
    assert "1 left out" in told[-1]
    assert "odd.py" in caplog.text and "too deep" in caplog.text
    caplog.clear()
    await engine.rebuild_index()
    assert "too deep" not in caplog.text, "read again although it has not changed"

    monkeypatch.setattr(symbols, "documents", cut)
    (tree / "odd.py").write_text("def mended_teapot():\n    pass\n")
    assert (await hits(server, "mended teapot", max_results=1))[0]["filename"] == "odd.py"
    await server.stop_plugin()


async def test_a_name_that_is_no_text_costs_only_its_own_file(tmp_path, tree):
    """A file name of another encoding on POSIX: half characters, which neither the store nor the model takes."""
    try:
        write(tree, {"caf\udce9.py": "def odd_teapot():\n    pass\n"})
    except (OSError, UnicodeError):
        pytest.skip("this disk takes no such name")
    write(tree, {"good.py": "def good_kettle():\n    pass\n"})
    server = make(tree, tmp_path / "store")
    engine = server.search_engine
    await engine.rebuild_index()

    assert engine._index_built and set(engine.file_mtimes) == {tree / "good.py"}
    assert stored(engine) == booked(engine) == 1

    os.rename(tree / "caf\udce9.py", tree / "tea\udce9.py")
    messages, lines = await look(server)
    assert any("tea" in line for line in lines), lines
    messages[-1].content.encode("utf-8")
    await server.stop_plugin()


async def test_two_pieces_of_one_line_are_two_documents(tmp_path, tree):
    write(tree, {"book.txt": "first kettle " + "word " * 300 + "last teapot\n"})
    server = make(tree, tmp_path / "store")
    await server.search_engine.rebuild_index()

    assert stored(server.search_engine) == booked(server.search_engine) > 1
    await server.stop_plugin()


# --- a build that is stopped ----------------------------------------------------------------------------------------

def modules(count: int) -> dict:
    return {f"m{i:02d}.py": f"def step_{i}():\n    pass\n" for i in range(count)}


class Model:
    """The stand-in model, which can be held in one of its batches."""

    def __init__(self, monkeypatch, hold: int = 0):
        self.batches, self.hold = [], hold
        self.held, self.go = threading.Event(), threading.Event()
        monkeypatch.setattr(index_pass, "compute_embeddings", self)

    def __call__(self, texts):
        self.batches.append(len(texts))
        if len(self.batches) == self.hold:
            self.held.set()
            assert self.go.wait(30)
        return words(texts)


async def test_a_build_that_is_stopped_goes_on_where_it_was(tmp_path, tree, monkeypatch):
    """Nothing is due to be written yet (30 s): what the stop finds stored is booked, the batch in work included."""
    monkeypatch.setattr(index_pass, "EMBED_BATCH_SIZE", 2)
    monkeypatch.setattr(index_pass, "_STATE_SAVE_SHARE", float("inf"))      # after the first, only every 30 s
    write(tree, modules(12))
    model = Model(monkeypatch, hold=3)
    server = make(tree, tmp_path / "store")
    server.search_engine.config["index_on_startup"] = True
    server.search_engine._ensure_indexing_started()
    await until(model.held.is_set)
    stopping = asyncio.create_task(server.stop_plugin())
    await asyncio.sleep(0.1)
    assert not stopping.done(), "the store was closed under a batch being written"
    model.go.set()
    await stopping

    model.batches.clear()
    again = make(tree, tmp_path / "store")
    engine = again.search_engine
    await engine._opened()
    assert stored(engine) == booked(engine) == 6, "stored but not booked, or the other way round"
    await engine.rebuild_index()
    assert sum(model.batches) == 6, "what was embedded was embedded again"
    assert engine._index_built and stored(engine) == booked(engine) == 12
    await again.stop_plugin()


async def test_the_first_batch_of_a_first_build_is_on_disk_at_once(tmp_path, tree, monkeypatch):
    """A process that is killed after a few seconds has got somewhere all the same."""
    monkeypatch.setattr(index_pass, "EMBED_BATCH_SIZE", 2)
    write(tree, modules(8))
    model = Model(monkeypatch, hold=2)
    server = make(tree, tmp_path / "store")
    engine = server.search_engine
    building = asyncio.create_task(engine.rebuild_index())
    try:
        await until(model.held.is_set)
        state = state_of(engine)
        assert len(state["files"]) == 2 and state["complete"] is False
    finally:
        model.go.set()
        await building
    await server.stop_plugin()


async def test_a_file_changed_but_not_stored_in_time_is_not_new_to_the_next_process(tmp_path, tree, monkeypatch):
    monkeypatch.setattr(index_pass, "EMBED_BATCH_SIZE", 2)
    write(tree, modules(4))
    server = make(tree, tmp_path / "store")
    engine = server.search_engine
    await engine.rebuild_index()
    for path in sorted(tree.iterdir()):
        path.write_text(path.read_text() + "\n\ndef and_more():\n    pass\n")
    age(tree, 300)
    batches = []

    def fails_on_the_second(texts):
        batches.append(texts)
        if len(batches) == 2:
            raise RuntimeError("no model right now")
        return words(texts)

    monkeypatch.setattr(index_pass, "compute_embeddings", fails_on_the_second)
    with pytest.raises(RuntimeError):
        await engine.rebuild_index()
    assert state_of(engine)["mended"], "fixture: a changed file waited for the store"
    await server.stop_plugin()

    monkeypatch.setattr(index_pass, "compute_embeddings", words)
    again = make(tree, tmp_path / "store").search_engine
    await again._opened()
    await again.rebuild_index()
    assert {(kind, Path(path).name) for kind, path in again.changes_since(0)} == {
        ("modified", f"m{i:02d}.py") for i in range(4)}
    assert stored(again) == booked(again) == 8
    await again.stop()


async def test_a_pass_cut_short_keeps_what_it_found_of_files_without_documents(tmp_path, tree, monkeypatch):
    """A copy is not read again, and a file that left the index is not new to the next process."""
    write(tree, modules(3))
    server = make(tree, tmp_path / "store")
    engine = server.search_engine
    await engine.rebuild_index()
    (tree / "copy.py").write_bytes((tree / "m01.py").read_bytes())
    (tree / "m00.py").write_bytes(b"\0\1" * 50)
    age(tree, 300)

    async def cut(*args):
        raise RuntimeError("stopped")

    monkeypatch.setattr(engine, "_finish_pass", cut)
    with pytest.raises(RuntimeError):
        await engine.rebuild_index()
    await server.stop_plugin()

    again = make(tree, tmp_path / "store").search_engine
    await again._opened()
    assert tree / "copy.py" in again.file_aliases and tree / "m00.py" in again.file_skipped
    await again.rebuild_index()
    assert sorted((kind, Path(path).name) for kind, path in again.changes_since(0)) == [
        ("added", "copy.py"), ("modified", "m00.py")]
    await again.stop()


async def test_a_copy_that_was_to_take_its_originals_place_still_does(tmp_path, tree, monkeypatch):
    """Two originals go, and the store takes the documents of the first copy only."""
    monkeypatch.setattr(index_pass, "EMBED_BATCH_SIZE", 1)
    write(tree, {**modules(2), **{f"copy/{name}": text for name, text in modules(2).items()}})
    server = make(tree, tmp_path / "store")
    engine = server.search_engine
    await engine.rebuild_index()
    assert len(engine.file_aliases) == 2, "fixture: the copies are aliases"
    for name in modules(2):
        (tree / name).unlink()
    batches = []

    def fails_on_the_second(texts):
        batches.append(texts)
        if len(batches) == 2:
            raise RuntimeError("no model right now")
        return words(texts)

    monkeypatch.setattr(index_pass, "compute_embeddings", fails_on_the_second)
    with pytest.raises(RuntimeError):
        await engine.rebuild_index()
    await server.stop_plugin()

    monkeypatch.setattr(index_pass, "compute_embeddings", words)
    again = make(tree, tmp_path / "store").search_engine
    await again._opened()
    await again.rebuild_index()
    assert [len(again.file_symbol_ids[tree / "copy" / name]) for name in modules(2)] == [1, 1]
    assert stored(again) == 2
    await again.stop()


# --- the event loop -------------------------------------------------------------------------------------------------

async def test_opening_loading_and_emptying_the_store_leave_the_event_loop_alone(tmp_path, tree, monkeypatch):
    write(tree, modules(3))
    loop_thread, on_loop, ran = threading.get_ident(), [], set()

    def watched(owner, name):
        real = getattr(owner, name)

        def wrapper(*args, **kwargs):
            ran.add(name)
            if threading.get_ident() == loop_thread:
                on_loop.append(name)
            return real(*args, **kwargs)

        monkeypatch.setattr(owner, name, wrapper)

    engine_class = type(make(tree, tmp_path / "other").search_engine)
    for name in ("_init_vector_store", "_load_state", "_save_state"):
        watched(engine_class, name)
    for name in ("get_or_create_collection", "delete_collection", "count", "delete", "add"):
        watched(VectorStore, name)

    server = make(tree, tmp_path / "store", index_on_startup=True)
    await call(server, "semantic_search", query="step")
    await until(lambda: server.search_engine._index_built)
    (tree / "m00.py").write_text("def other():\n    pass\n")
    await hits(server, "step")
    await server.search_engine.rebuild_index(incremental=False)
    await server.stop_plugin()

    assert ran >= {"_init_vector_store", "_load_state", "_save_state", "delete_collection", "count", "delete", "add"}, \
        f"fixture: not all of it ran: {ran}"
    assert on_loop == []


async def test_searches_that_come_together_open_the_store_once(tmp_path, tree, monkeypatch):
    write(tree, modules(3))
    first = make(tree, tmp_path / "store")
    await first.search_engine.rebuild_index()
    await first.stop_plugin()
    server = make(tree, tmp_path / "store")
    engine = server.search_engine
    opened, real = [], engine._init_vector_store
    monkeypatch.setattr(engine, "_init_vector_store", lambda: (opened.append(1), time.sleep(0.2), real())[-1])

    found = await asyncio.gather(*(hits(server, f"step {i}") for i in range(4)))

    assert opened == [1] and all(found)
    await server.stop_plugin()


# --- encodings ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("encoding, bom", [("latin-1", b""), ("cp1252", b""), ("utf-16-le", b"\xff\xfe")])
async def test_a_file_from_before_utf8_is_indexed_with_its_letters(tmp_path, tree, encoding, bom):
    def text(city):
        return bom + f'def berechne_gebühr(größe):\n    """Müll in {city} \u2013"""\n'.replace(
            "\u2013", "\u2013" if encoding != "latin-1" else "-").encode(encoding)

    write(tree, {"preise.py": text("Köln")})
    server = make(tree, tmp_path / "store")
    await server.search_engine.rebuild_index()
    [hit] = await hits(server, "gebühr größe")
    assert hit["symbol"] == "def berechne_gebühr(größe)"

    # One letter that is no UTF-8 is all that changes.
    (tree / "preise.py").write_bytes(text("Käln"))
    messages, lines = await look(server)
    assert len(lines) == 1 and "changed: " in lines[0] and "preise.py" in lines[0]
    await server.stop_plugin()


# --- two processes started in different folders ----------------------------------------------------------------------

async def test_each_folder_an_agent_is_started_in_has_its_own_index(tmp_path, monkeypatch):
    shared = write(tmp_path / "shared", modules(2))
    here, there = (write(tmp_path / name, {f"{name}.py": f"def only_{name}():\n    pass\n"})
                   for name in ("here", "there"))

    async def started_in(folder):
        monkeypatch.setattr(paths, "_launch_dir", folder)
        server = make([shared, "."], tmp_path / "store")
        await server.search_engine._opened()
        await server.search_engine.rebuild_index()
        return server, {path.name for path in server.search_engine.file_mtimes}

    first, files = await started_in(here)
    assert files == {"m00.py", "m01.py", "here.py"}
    second, files = await started_in(there)
    assert files == {"m00.py", "m01.py", "there.py"}
    assert first.search_engine._collection_name != second.search_engine._collection_name
    assert (await hits(first, "only here", max_results=1))[0]["filename"] == "here.py"
    assert first.search_engine.changes_since(0) == second.search_engine.changes_since(0) == []
    for server in (first, second):
        await server.stop_plugin()


def test_started_in_the_installation_an_index_keeps_its_name(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "_launch_dir", paths.PROJECT_ROOT)
    assert make(["."], tmp_path)._validator.allowed_dirs == [paths.PROJECT_ROOT], "fixture"
    name = f"file_ops_idx_f{symbols.DOCUMENT_FORMAT}"
    assert make(["."], tmp_path).search_engine._collection_name == name
    monkeypatch.setattr(paths, "_launch_dir", tmp_path)
    assert make([tmp_path], tmp_path).search_engine._collection_name == name, "'.' is not allowed there"


async def test_a_long_name_is_cut_and_stays_one_of_its_own(tmp_path, tree, monkeypatch):
    """The store takes 63 characters, the folder and the format included."""
    write(tree, modules(2))
    monkeypatch.setattr(paths, "_launch_dir", tree)
    names = set()
    for end in "ab":
        server = make(["."], tmp_path / "store", collection_name="n" * 59 + end)
        await server.search_engine.rebuild_index()
        names.add(server.search_engine._collection_name)
        assert await hits(server, "step")
        await server.stop_plugin()
    assert len(names) == 2


# --- two versions on one store --------------------------------------------------------------------------------------

async def test_another_document_format_is_an_index_of_its_own(tmp_path, tree, monkeypatch):
    """One index for both, and each version embeds everything again after the other's last pass."""
    write(tree, modules(3))
    model, this = Model(monkeypatch), symbols.DOCUMENT_FORMAT

    async def runs(version):
        monkeypatch.setattr(symbols, "DOCUMENT_FORMAT", version)
        server = make(tree, tmp_path / "store")
        await server.search_engine._opened()
        await server.search_engine.rebuild_index()
        await server.stop_plugin()

    await runs(this)
    await runs(this + 1)
    assert sum(model.batches) == 6, "fixture: each builds its own"
    model.batches.clear()
    for version in (this, this + 1, this):
        await runs(version)
    assert model.batches == []


async def test_the_index_older_versions_left_goes_once_none_of_them_runs(tmp_path, tree, monkeypatch):
    write(tree, modules(2))
    old = VectorStore(persist_path=tmp_path / "store")
    old.get_or_create_collection("file_ops_idx")
    old.close()
    state = tmp_path / "store" / "file_ops_idx_state.json"
    state.write_text("{}")
    deleted, real = [], VectorStore.delete_collection
    monkeypatch.setattr(VectorStore, "delete_collection",
                        lambda self, name: (deleted.append(name), real(self, name))[1])
    server = make(tree, tmp_path / "store")

    await server.search_engine.rebuild_index()
    assert deleted == [] and state.is_file(), "an older version may be running: its last pass wrote this just now"
    weeks_ago = time.time() - 20 * 86400
    os.utime(state, (weeks_ago, weeks_ago))
    with monkeypatch.context() as locked:
        locked.setattr(VectorStore, "delete_collection", lambda self, name: False)
        await server.search_engine.rebuild_index()
    assert state.is_file(), "without it no later pass would try again"
    await server.search_engine.rebuild_index()

    assert deleted == ["file_ops_idx"] and not state.exists()
    assert await hits(server, "step"), "its own is there"
    await server.stop_plugin()


# --- settings and stamps --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value, waits, warned", [
    (0, index_driver._MIN_INTERVAL_SECONDS, False), ("300", 300.0, False), (None, 300.0, False),
    ("soon", 300.0, True), (True, 300.0, True)])
async def test_the_interval_between_passes_is_a_number_with_a_floor(
        tmp_path, tree, monkeypatch, caplog, value, waits, warned):
    write(tree, modules(1))
    engine = make(tree, tmp_path / "store", auto_reindex_interval=value).search_engine
    slept = []

    async def sleep(seconds):
        slept.append(seconds)
        if len(slept) == 2:
            await asyncio.Event().wait()

    monkeypatch.setattr(index_driver, "asyncio", types.SimpleNamespace(**{**vars(asyncio), "sleep": sleep}))
    with caplog.at_level(logging.WARNING):
        indexer = asyncio.create_task(engine._background_indexer())
        await until(lambda: len(slept) == 2 or indexer.done())
    indexer.cancel()
    await asyncio.gather(indexer, return_exceptions=True)

    assert slept == [waits, waits] and engine._index_error is None
    assert caplog.text.count("auto_reindex_interval") == int(warned), caplog.text
    await engine.stop()


async def test_other_numbers_of_the_configuration_are_read_the_same(tmp_path, tree):
    engine = make(tree, tmp_path / "store", max_file_size_for_indexing_kb="2", index_wait_seconds="0.5").search_engine
    assert engine._max_search_filesize_bytes() == 2048 and engine._wait_budget() == 0.5
    engine = make(tree, tmp_path / "store", max_file_size_for_indexing_kb="big", index_wait_seconds=-1).search_engine
    assert engine._max_search_filesize_bytes() == 1024 * 1024
    assert engine._wait_budget() == index_driver._DEFAULT_WAIT_SECONDS


async def test_a_store_inside_the_tree_is_no_part_of_it(tmp_path, tree):
    write(tree, modules(2))
    server = make(tree, tree / "cache" / "index")
    engine = server.search_engine
    await engine._opened()
    await engine.rebuild_index()
    for folder in (tree, tree / "cache"):       # made just now, and still too young to trust
        os.utime(folder, (time.time() - 300,) * 2)
    await engine.rebuild_index()

    assert set(engine.file_mtimes) | set(engine.file_skipped) == {tree / "m00.py", tree / "m01.py"}
    assert index_records._changes_since(engine._stamps, engine._state_path) == 0
    assert (await look(server))[1] == []
    await server.stop_plugin()


async def test_a_file_dated_in_the_future_is_no_reason_for_a_pass(tmp_path, tree):
    write(tree, modules(2))
    ahead = time.time() + 86400
    (tree / "sub").mkdir()
    for path in (tree / "m00.py", tree / "sub"):
        os.utime(path, (ahead, ahead))
    age_of_root = time.time() - 600
    os.utime(tree, (age_of_root, age_of_root))
    engine = make(tree, tmp_path / "store").search_engine
    await engine.rebuild_index()

    assert index_records._changes_since(engine._stamps, engine._state_path) == 0
    assert engine._triage([(path, tree) for path in engine.file_mtimes]) == []
    (tree / "m00.py").write_text("def changed():\n    pass\n")
    assert index_records._changes_since(engine._stamps, engine._state_path) == 1
    await engine.stop()


async def test_a_reader_does_not_recreate_the_collection_of_its_builder(tmp_path, tree):
    write(tree, modules(3))
    owner = make(tree, tmp_path / "store", collection_name="shared")
    await owner.search_engine.rebuild_index()
    await owner.stop_plugin()
    reader = make(tree, tmp_path / "store", "ro", collection_name="shared", enable_indexing=False,
                  force_recreate_chroma_collection=True)

    assert len(await hits(reader, "step")) == 3
    assert reader.search_engine._state_path.is_file()
    await reader.stop_plugin()


async def test_a_pass_and_a_stop_wait_for_the_store_that_is_being_opened(tmp_path, tree, monkeypatch):
    write(tree, modules(2))
    engine = make(tree, tmp_path / "store").search_engine
    log, real = [], engine._load_state

    def slow_load(mend=False):
        log.append("in")
        time.sleep(0.2)
        real(mend)
        log.append("out")

    monkeypatch.setattr(engine, "_load_state", slow_load)
    opening = asyncio.create_task(engine._opened())
    await until(lambda: log == ["in"])
    await engine.rebuild_index()
    assert log[:4] == ["in", "out", "in", "out"], "two readings of the state at once"
    await opening
    await engine.stop()

    log.clear()
    late = make(tree, tmp_path / "store").search_engine
    monkeypatch.setattr(late, "_load_state", slow_load)
    opening = asyncio.create_task(late._opened())
    await until(lambda: log == ["in"])
    await late.stop()
    await opening
    assert late._vector_store is None, "the thread opened the store after it was closed"


async def test_a_stop_leaves_the_loop_running_while_a_late_pass_has_the_store(tmp_path, tree, monkeypatch):
    """The store is closed once the pass lets go of it, and what the pass may still save stays booked."""
    write(tree, modules(2))
    engine = make(tree, tmp_path / "store").search_engine
    await engine.rebuild_index()
    monkeypatch.setattr(search_base, "_STOP_SECONDS", 0.2)
    store, held, go = engine._vector_store, threading.Event(), threading.Event()

    def late():
        with store._lock:
            held.set()
            go.wait(8)

    await engine._index_lock.acquire()
    passing = asyncio.get_running_loop().run_in_executor(None, late)
    await until(held.is_set)
    try:
        before = time.monotonic()
        await engine.stop()
        assert time.monotonic() - before < 5
        assert not store._released and len(engine.file_hashes) == 2
    finally:
        go.set()
        engine._index_lock.release()
    await passing
    await until(lambda: store._released)
    await engine.stop()
    assert engine.file_hashes == {}


@pytest.mark.parametrize("cancelled", [False, True])
async def test_a_stop_does_not_wait_for_ever_for_a_batch(tmp_path, tree, monkeypatch, cancelled):
    """The model may be busy for minutes, and the plugins after this one wait for its stop."""
    write(tree, modules(2))
    model = Model(monkeypatch, hold=1)
    if not cancelled:
        monkeypatch.setattr(search_base, "_STOP_SECONDS", 0.3)
    engine = make(tree, tmp_path / "store", index_on_startup=True).search_engine
    await engine._opened()
    engine._ensure_indexing_started()
    await until(model.held.is_set)
    try:
        stopping = asyncio.create_task(engine.stop())
        await asyncio.sleep(0.1)
        assert not stopping.done(), "fixture: there is a batch to wait for"
        if cancelled:
            stopping.cancel()
        done, _ = await asyncio.wait({stopping}, timeout=5)
        assert done and stopping.cancelled() is cancelled
    finally:
        model.go.set()
    await until(lambda: not engine._index_lock.locked())
    await engine.stop()
