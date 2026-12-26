"""One index pass: walk, triage against the stamps, read and cut into documents, embed in batches, and the
state it checkpoints -- stamps, digests and the journal of changes found."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from agent_system.utils.io import replace_file
from agent_system.utils.params import as_bool
from agent_system.utils.vector_store import (
    VectorStore,
    VectorStoreError,
    compute_embeddings,
)

from . import file_walk, index_records, search_hits, symbols, text_sniff, textsearch
from .index_records import (
    _PassProgress,
    _PendingFile,
    _relative_to,
    _Stamps,
    _stat_ns,
    _state_stamp,
    content_digest,
    latest_per_path,
)
from .safe_write import _in_thread
from .search_base import SearchEngineBase

logger = logging.getLogger(__name__)

#: Documents per embedding batch: what one is stored and booked with, and what
#: a stop waits for (some seconds on a CPU). Module level so a test can shrink it.
EMBED_BATCH_SIZE = 500

#: Files stat'ed, read and cut into documents per worker-thread call.
_PREPARE_BATCH = 200

#: How often a pass writes its checkpoint. The state of the coder tree is
#: megabytes of JSON, so not after every batch...
_STATE_SAVE_SECONDS = 30.0
#: ...but a small one more often: after so many times what the last one took. A
#: first build writes one at once, or a process that lives for seconds saves nothing.
_STATE_SAVE_SHARE = 20.0

#: What the index remembers of the changes it found, for the agent's
#: changed-files notice: the newest entries, none older than a day.
_JOURNAL_LIMIT = 2000
_JOURNAL_SECONDS = 24 * 3600.0

#: An index of an older document format goes once its state has not been written for so long.
_FORMER_SECONDS = 7 * 24 * 3600.0


class _IndexRun:
    """One pass's working state: the walk and what the files were before it, the documents waiting for the
    store and the ids to delete there, the content hashes already indexed, and what the journal hears."""

    def __init__(self, engine: "IndexPass", *, full: bool, store_ready: bool,
                 paths: List[Tuple[Path, Path]]) -> None:
        self.engine = engine
        self.store_ready = store_ready
        self.paths = paths
        self.seen = {path for path, _ in paths}
        self.max_size = engine._max_search_filesize_bytes()
        self.before_skipped, self.before_unreadable = engine.file_skipped, engine.file_unreadable
        self.skipped = {path: mtime for path, mtime in self.before_skipped.items() if path in self.seen}
        self.unreadable: Set[Path] = set()
        # A build finds everything "added" -- a full one, and as much one that
        # carries on a first build that never finished. That is not news, and
        # 2.000 of it would push the real changes out of the journal. NOT
        # `_index_built`: every checkpoint writes "unfinished", so any pass cut
        # short would have silenced the next one -- real changes included.
        self.quiet = full or not engine._built_once
        # What a pass after the last complete one already found -- one that
        # died, perhaps after it was told: found again at the same mtime, it
        # is not news again. At any other mtime it is -- a copy can carry an
        # OLDER one, so "not newer than when it was found" would not do.
        self.found_before = dict(engine._pass_found)
        self.pending: List[_PendingFile] = []
        self.to_delete: List[str] = []
        self.pending_docs = 0
        self.updated = self.removed = self.failed = 0
        self.former: Dict[Path, str] = {}       # taken out in this pass -> the content hash it was booked with
        self.unsaved = False                    # something was booked since the state was last written
        self.last_save = time.time()
        self.save_every = _STATE_SAVE_SECONDS if engine._built_once else 0.0
        self.known: Dict[str, Path] = self.originals()   # content hash -> the file whose documents it has

    def note(self, kind: str, path: Path, mtime: Optional[float] = None) -> None:
        # Straight into the journal, so a checkpoint keeps it: a pass that
        # dies has booked some of what it found, and the next one will not
        # find those again.
        if self.quiet:
            return
        engine = self.engine
        key = (kind, str(path))
        if key in self.found_before and (kind == "removed" or self.found_before[key] == mtime):
            return
        # A removal ends what was found of the path before, and back again
        # it ends the removal: a second one is news.
        for other in ("added", "modified", "removed"):
            engine._pass_found.pop((other, str(path)), None)
        engine._pass_found[key] = mtime
        engine._journal.append((time.time(), kind, str(path)))
        if len(engine._journal) > 2 * _JOURNAL_LIMIT:
            engine._trim_journal()      # bounded even where nothing is saved

    def forget(self, path: Path) -> None:
        """Take *path* out of the bookkeeping; its documents go with the next flush."""
        engine = self.engine
        self.to_delete.extend(engine.file_symbol_ids.pop(path, []))
        engine.file_mtimes.pop(path, None)
        digest = engine.file_hashes.pop(path, None)
        engine.file_aliases.discard(path)
        self.former[path] = digest or ""
        if digest and self.known.get(digest) == path:
            del self.known[digest]

    def queue(self, item: Optional[_PendingFile]) -> None:
        assert item is not None, "a file read has its documents"
        self.pending.append(item)
        self.pending_docs += len(item.ids)

    def originals(self) -> Dict[str, Path]:
        engine = self.engine
        return {digest: path for path, digest in engine.file_hashes.items()
                if digest and path not in engine.file_aliases}

    async def flush(self) -> None:
        """Take the old documents out, then store and book what waits, a group of whole files at a time: a pass
        that ends between two groups has booked all it stored, and nothing else."""
        engine = self.engine
        if self.store_ready and self.to_delete:
            # Before the adds: a changed file's new documents reuse the
            # ids of its old ones ("path#line").
            await _in_thread(lambda stop: engine._vector_store.delete(
                engine._collection_name, list(self.to_delete)))
        self.to_delete.clear()
        while self.pending:
            size = count = 0
            while count < len(self.pending) and size < EMBED_BATCH_SIZE:
                size += len(self.pending[count].ids)
                count += 1
            group = self.pending[:count]
            stored = [not self.store_ready]
            try:
                if self.store_ready:
                    await _in_thread(lambda stop: stored.append(self._store(group, stop)))
            finally:
                if stored[-1]:          # also when a cancel came while it was written
                    self._book(group)
            if not stored[-1] or engine._closing:
                return
            if self.store_ready and time.time() - self.last_save >= self.save_every:
                await self.save()

    def _store(self, group: List[_PendingFile], stop: threading.Event) -> bool:
        """Embed and store the documents of *group*; False when a stop came before the last. Blocking.

        Nothing is caught here: a batch that fails (no model, a full disk) ends the pass, or its files would be
        booked as written and no later pass looked at them again."""
        ids = [doc_id for item in group for doc_id in item.ids]
        texts = [text for item in group for text in item.texts]
        metadatas = [meta for item in group for meta in item.metadatas]
        # One batch as a rule; a file with more documents than that in several of about the size.
        size = -(-len(ids) // (round(len(ids) / EMBED_BATCH_SIZE) or 1)) or 1
        for i in range(0, len(ids), size):
            batch = slice(i, i + size)
            if stop.is_set() or self.engine._add_embedded(ids[batch], texts[batch], metadatas[batch]) is False:
                return False
        return True

    def _book(self, group: List[_PendingFile]) -> None:
        """The files of *group* are indexed: their documents are in the store."""
        engine = self.engine
        for item in group:
            engine.file_mtimes[item.path] = item.mtime
            engine.file_symbol_ids[item.path] = item.ids
            engine.file_hashes[item.path] = item.digest
            engine.file_aliases.discard(item.path)      # an alias that took its original's place
            self.pending_docs -= len(item.ids)
        del self.pending[:len(group)]
        self.unsaved = True

    async def save(self) -> None:
        """Write a checkpoint. A changed file whose old documents are out and whose new ones wait is noted like
        one a mend dropped: read again by the next pass, it is not new."""
        engine = self.engine
        engine._mended.update((item.path, self.former[item.path]) for item in self.pending
                              if item.path in self.former)
        started = time.monotonic()
        self.unsaved = False
        await _in_thread(lambda stop: engine._save_state(False))
        self.last_save = time.time()
        self.save_every = min(_STATE_SAVE_SECONDS, _STATE_SAVE_SHARE * (time.monotonic() - started))

    async def leave(self) -> None:
        """The pass is over, however it ended: what it booked is on disk, so the next one carries on there."""
        if self.store_ready and self.unsaved:
            await self.save()


class IndexPass(SearchEngineBase):
    """One index pass: walk, triage against the stamps, read and cut into documents, embed in batches, and the
    state it checkpoints -- stamps, digests and the journal of changes found."""

    def _init_vector_store(self):
        """Initialize VectorStore for semantic search."""
        if self._vector_store_initialized:
            return

        try:
            logger.info("FILE_OPS: Initializing VectorStore for semantic search...")
            
            persist_path = self._persist_path()
            self._vector_store = VectorStore(persist_path=persist_path)
            self._state_path = persist_path / f"{self._collection_name}_state.json"

            # Force recreate collection if configured. Not by a reader: the collection is its builder's.
            if (as_bool(self.config.get("force_recreate_chroma_collection", False))
                    and as_bool(self.config.get("enable_indexing", True))):
                logger.info(f"FILE_OPS: Force recreating collection '{self._collection_name}'")
                self._vector_store.delete_collection(self._collection_name)
                self._state_path.unlink(missing_ok=True)

            # Initialize collection
            self._vector_store.get_or_create_collection(self._collection_name)
            self._load_state()

            self._vector_store_initialized = True
            logger.info(f"FILE_OPS: VectorStore initialized (backend: {self._vector_store.backend})")

        except Exception as e:
            logger.error(f"Failed to initialize VectorStore: {e}", exc_info=True)
            raise VectorStoreError(f"VectorStore initialization failed: {e}")

    async def _opened(self) -> None:
        """The vector store open and its state read, in a thread: both take seconds for a large index. One
        opening at a time; who comes meanwhile waits for it, and who is cancelled does not cancel it."""
        if self._vector_store_initialized:
            return
        if self._opening is None or self._opening.done():
            self._opening = asyncio.create_task(asyncio.to_thread(self._init_vector_store))
        await asyncio.shield(self._opening)

    async def _run_index_pass(self, status_callback=None, incremental=True):
        """Full or incremental pass over the SEMANTIC index.

        What is tracked besides the vectors is one mtime and one content hash
        per file, which is what makes the incremental pass incremental and lets
        identical files share their documents.

        The walk is the same pruning walk the text search uses, with the same
        excludes and the same ignore files. Two walkers meant two readings of
        "which files exist", and the old one still descended into every
        excluded directory.

        WHY IT CHECKPOINTS. Measured on 12.11.2026 on the coder tree: 44.563
        indexable files, 735.841 documents -- about 100 minutes of embedding.
        The pass used to hold every document in memory and write the
        bookkeeping once, at its very end. No process lived that long, every
        restart began again from nothing, and the index stayed "being built"
        for good (its state file was from 18.09.). Now each batch is embedded,
        stored and booked as it fills, the state is written every
        ``_STATE_SAVE_SECONDS`` at the latest and when the pass is stopped, and
        the next process carries on where this one stopped (see _load_state for
        the store and the state disagreeing).

        WHY IDENTICAL FILES ARE INDEXED ONCE. 88 % of those documents were
        nine checkouts of the same repository under data/workspace. Indexed
        nine times, every question found the same function nine times over and
        the build took nine times as long. A file whose content an indexed file
        already has is booked as an alias of it: no documents of its own, and a
        hit on the original names it (``same_content``). Files are walked
        shallowest first, so the original is the one nearest a root. When an
        original changes or goes, one of its aliases is indexed in its place.

        Args:
            status_callback: Optional callback function for progress updates
            incremental: If True, only update modified files (default). If False, full rebuild.
        """
        full = not (incremental and self.file_mtimes)
        start_time, seq, progress = await self._begin_pass(full, status_callback)
        store_ready = await self._open_store(full, status_callback)

        entries: Dict[str, Optional[int]] = {}
        paths = await asyncio.to_thread(self._walk_for_index, entries)
        # Only what changed is read: on the coder tree that is a few dozen of
        # 45.856 files, and the count is what a waiting search can be told.
        todo = await asyncio.to_thread(self._triage, paths)
        progress.total, progress.phase = len(todo), "reading"
        progress.reading_since = time.monotonic()
        run = _IndexRun(self, full=full, store_ready=store_ready, paths=paths)
        try:
            if not await self._index_changed(run, todo, progress, status_callback):
                return
            await self._drop_vanished(run)
            await run.flush()
            if not await self._index_heirs(run, entries):
                return
            await run.flush()
            if self._closing:
                return
            await self._finish_pass(run, entries, start_time, seq, status_callback)
        finally:
            await run.leave()

    async def _begin_pass(self, full: bool, status_callback) -> Tuple[float, int, _PassProgress]:
        """Log the start, number the pass and give it its progress record: (start time, number, progress)."""
        logger.info("=" * 60)
        logger.info("FILE_OPS: Starting %s...",
                    "full index rebuild" if full else "incremental index update")
        logger.info("=" * 60)
        start_time = time.time()
        self._pass_seq += 1
        seq = self._pass_seq
        progress = self._progress = _PassProgress(seq)
        if status_callback:
            await status_callback("Starting full index rebuild..." if full
                                  else "Starting incremental index update...")
        return start_time, seq, progress

    async def _open_store(self, full: bool, status_callback) -> bool:
        """The vector store, if semantic search is on; a full pass starts from empty bookkeeping. True: the
        pass has a store to write to."""
        semantic_enabled = as_bool(self.config.get("enable_semantic_search", True))
        if semantic_enabled:
            await self._opened()
        if full:
            # Cleared below: nothing may call the index fresh meanwhile.
            self._stamps = None
            self.file_mtimes, self.file_symbol_ids = {}, {}
            self.file_hashes, self.file_aliases = {}, set()
            self.file_skipped, self.file_unreadable = {}, set()
            if semantic_enabled and self._vector_store:
                await self._clear_collection(status_callback)
        return bool(semantic_enabled and self._vector_store)

    async def _index_changed(self, run: "_IndexRun", todo, progress: _PassProgress, status_callback) -> bool:
        """Read the files the triage picked, a chunk per worker-thread call, and book each. False: the
        engine is closing and the pass stops."""
        done = 0
        for offset in range(0, len(todo), _PREPARE_BATCH):
            if self._closing:
                return False
            chunk = todo[offset:offset + _PREPARE_BATCH]
            # Forced: the triage already decided these need reading, racy
            # ones included, whose booked mtime still matches.
            prepared = await asyncio.to_thread(
                self._prepare_for_index, chunk, run.max_size, run.store_ready, True)
            for (path, base_dir), (kind, mtime, digest, item) in zip(chunk, prepared):
                done += 1
                await self._book_file(run, path, kind, mtime, digest, item)
            progress.done = done
            if status_callback:
                await status_callback(f"Indexed {done} of {len(todo)} changed files...")
        return True

    async def _book_file(self, run: "_IndexRun", path: Path, kind: str, mtime, digest, item) -> None:
        """One file the pass read: left out (gone, unreadable, too large, binary, failed), touched only, an
        alias of a file with the same content, or documents queued for the store -- and what the journal hears."""
        booked = path in self.file_mtimes
        was_skipped = path in run.before_skipped
        if kind == "same":
            return
        run.skipped.pop(path, None)
        run.failed += kind == "failed"
        if kind in ("gone", "unreadable", "large", "binary", "failed"):
            # Growing past the ceiling means leaving the index, not
            # freezing in it: just skipping the file left its old
            # documents in the store and its mtime in the bookkeeping,
            # and the index kept answering with rewritten code.
            if booked:
                run.forget(path)
                run.updated += 1
            if kind == "gone":
                if (booked or was_skipped or path in run.before_unreadable
                        or self._mended.pop(path, None) is not None):
                    run.note("removed", path)
                return
            if booked or (was_skipped and run.before_skipped[path] != mtime):
                run.note("modified", path, mtime)
            elif (not was_skipped and path not in run.before_unreadable
                  and (kind == "unreadable" or self._skipped_known)):
                run.note("added", path, mtime)
            if kind == "unreadable":
                # Not stamped: a locked file is read again by every
                # pass, where "binary" would have left it out for good.
                run.unreadable.add(path)
            else:
                run.skipped[path] = mtime
            if booked:   # a pass that ends before its end keeps it known: found by the next one, it is not new
                if kind == "unreadable":
                    self.file_unreadable.add(path)
                else:
                    self.file_skipped[path] = mtime
            return
        old_digest = self.file_hashes.get(path)
        if booked:
            if old_digest == digest and digest:
                # Touched, not changed: the documents stand.
                self.file_mtimes[path] = mtime
                return
            if (digest and not old_digest and self.file_mtimes[path] == mtime
                    and path not in self.file_aliases
                    and run.known.get(digest, path) == path):
                # Booked before hashes were kept, and unchanged: its
                # documents stand, and its hash is learned.
                self.file_hashes[path] = digest
                run.known[digest] = path
                return
            run.updated += 1
            run.forget(path)
            run.note("modified", path, mtime)
        elif was_skipped:
            run.note("modified", path, mtime)        # binary or empty until now
        elif path in self._mended:
            # Dropped by a mend, read again: news only if it changed.
            if self._mended.pop(path) != digest:
                run.note("modified", path, mtime)
        elif path not in run.before_unreadable:
            run.note("added", path, mtime)
        original = run.known.get(digest)
        if digest and original is not None and original != path:
            self.file_mtimes[path] = mtime
            self.file_symbol_ids[path] = []
            self.file_hashes[path] = digest
            self.file_aliases.add(path)
            run.unsaved = True
            return
        if digest:
            run.known[digest] = path
        run.queue(item)
        if run.pending_docs >= EMBED_BATCH_SIZE:
            await run.flush()

    async def _drop_vanished(self, run: "_IndexRun") -> None:
        """Files booked but no longer walked leave the index. The journal hears of those that are gone -- not of
        one an ignore file, an exclude pattern or an attribute hides now."""
        booked = [path for path in self.file_mtimes if path not in run.seen]
        # ...and those a mend dropped, which no longer count as booked.
        others = [path for path in {*run.before_skipped, *run.before_unreadable, *self._mended}
                  if path not in run.seen]
        gone = await asyncio.to_thread(
            lambda: {path for path in (*booked, *others) if not os.path.lexists(path)})
        for path in booked:
            run.forget(path)
            run.removed += 1
        for path in (*booked, *others):
            self._mended.pop(path, None)
            if path in gone:
                run.note("removed", path)

    async def _index_heirs(self, run: "_IndexRun", entries: Dict[str, Optional[int]]) -> bool:
        """Aliases whose original changed or went -- in this pass, or in one that died before its original
        was stored -- have no documents: the shallowest of each is indexed in its place. False: the engine
        is closing and the pass stops."""
        run.known = run.originals()
        heirs: Dict[str, Path] = {}
        for path, digest in self.file_hashes.items():
            if path in self.file_aliases and digest not in run.known:
                best = heirs.get(digest)
                if best is None or (len(path.parts), str(path)) < (len(best.parts), str(best)):
                    heirs[digest] = path
        base_of = dict(run.paths)
        queue = sorted(heirs.items(), key=lambda item: str(item[1]))
        for offset in range(0, len(queue), _PREPARE_BATCH):
            if self._closing:
                return False
            chunk = queue[offset:offset + _PREPARE_BATCH]
            prepared = await asyncio.to_thread(
                self._prepare_for_index,
                [(heir, base_of.get(heir, heir.parent)) for _, heir in chunk],
                run.max_size, run.store_ready, True)
            for (digest, heir), (kind, _, new_digest, item) in zip(chunk, prepared):
                if kind == "read" and new_digest == digest:
                    run.queue(item)       # an alias until its documents are stored
                else:
                    run.forget(heir)   # changed meanwhile: the next pass takes it as new
                    # ...and the stamps must not call the index fresh before
                    # it does: an absent stamp on a file that exists counts.
                    entries[str(heir)] = None
            if run.pending_docs >= EMBED_BATCH_SIZE:
                await run.flush()
        return True

    async def _finish_pass(self, run: "_IndexRun", entries: Dict[str, Optional[int]], start_time: float,
                           seq: int, status_callback) -> None:
        """A pass that ran through: its bookkeeping becomes the index's, the state is saved, the stamps are
        taken, and the result is told."""
        # The caller holds `_index_lock` for the whole pass, so the bookkeeping
        # is changed by nobody else meanwhile.
        self._built_once = True
        self._mended = {}
        self._pass_found = {}
        self._index_error = None
        self.file_skipped, self.file_unreadable = run.skipped, run.unreadable
        self._skipped_known = True
        self._last_pass_started = start_time
        if run.store_ready:
            run.unsaved = False
            await _in_thread(lambda stop: self._save_state(True))
        # After the save: whoever sees the index built finds its state on disk too.
        self._index_built = True
        # Only now, at the end of a pass that ran through: a pass that died
        # left no stamps, so the next search runs one instead of trusting them.
        files = dict(self.file_mtimes)
        files.update(run.skipped)
        self._stamps = _Stamps(taken_at=start_time, entries=entries, files=files,
                               state=_state_stamp(self._state_path) if run.store_ready else None,
                               unreadable=tuple(run.unreadable))
        self._completed_seq = seq
        self._progress = None
        if run.store_ready:
            await _in_thread(lambda stop: self._drop_former())

        final_msg = (f"FILE_OPS: index pass complete: {len(run.paths)} files walked, "
                     f"{run.updated} updated, {run.removed} removed, "
                     f"{len(self.file_aliases)} identical to another, "
                     f"{f'{run.failed} left out (see the warnings), ' if run.failed else ''}"
                     f"in {time.time() - start_time:.2f}s")
        logger.info("=" * 60)
        logger.info(final_msg)
        logger.info("=" * 60)
        if status_callback:
            await status_callback(final_msg)

    def _drop_former(self) -> None:
        """Delete this index as older versions called it, once none of them has written it for _FORMER_SECONDS: each
        pass writes the state, so none is running. The state goes last: without it nobody tries again. Blocking."""
        for name in self._former_names:
            state = self._state_path.with_name(f"{name}_state.json")
            try:
                if (time.time() - state.stat().st_mtime > _FORMER_SECONDS
                        and self._vector_store.delete_collection(name)):
                    state.unlink()
            except OSError:
                continue

    async def _clear_collection(self, status_callback=None) -> None:
        """Empty the collection before a full rebuild."""
        # An index that cannot even be counted is unreadable — persisted by an
        # older chromadb, say ('PersistentData' object has no attribute
        # 'max_seq_id'). Dropping and recreating it IS the recovery. What must
        # not happen is carrying on regardless: the rebuild then writes into a
        # broken collection, and semantic search answers "found nothing"
        # instead of "index is broken".
        store, name = self._vector_store, self._collection_name

        def counted(stop) -> Optional[int]:
            try:
                return store.count(name)
            except Exception as e:
                logger.warning(f"FILE_OPS: semantic index '{name}' is unreadable ({e}) — recreating it")
                return None

        def emptied(stop) -> None:
            if not store.delete_collection(name):
                raise VectorStoreError(f"semantic index '{name}' could not be cleared for the rebuild: "
                                       "it is unreadable or in use")
            store.get_or_create_collection(name)
            try:
                store.count(name)
            except Exception as e:
                raise VectorStoreError(
                    f"semantic index '{name}' is unreadable and could not be recreated: {e}") from e
            logger.info("FILE_OPS: Cleared existing documents from VectorStore")

        count = await _in_thread(counted)
        if count == 0:
            return
        if count:
            logger.info(f"FILE_OPS: Clearing {count} existing documents from index...")
            if status_callback:
                await status_callback(f"Clearing {count} existing documents from index...")
        await _in_thread(emptied)

    def _walk_for_index(self, stamps: Optional[Dict[str, Optional[int]]] = None
                        ) -> List[Tuple[Path, Path]]:
        """(file, the root it was found under), shallowest first. Blocking: a worker thread runs it.

        With *stamps*, every directory the walk enters, every ignore file it
        reads and every configured root -- present or not -- is stamped there
        (see _Stamps), each before the walk looks inside. The store itself, in
        an allowed folder, is left out: every pass writes to it.
        """
        options = self._search_backend_options()
        configured = [Path(d).resolve() for d in self.allowed_dirs]
        bases = textsearch.deduplicate_roots(self.allowed_dirs)
        store = self._persist_path().resolve()
        # Asked for every path of the tree, so only where the answer may be yes.
        store_inside = any(store == base or base in store.parents for base in bases)

        def of_the_store(path: Path) -> bool:
            return store_inside and path.is_relative_to(store)

        def record(path: Path) -> None:
            if not of_the_store(path):
                stamps[str(path)] = _stat_ns(path)

        stamp = record if stamps is not None else None
        if stamp is not None:
            for root in {*configured, *bases}:
                stamp(root)
        found: List[Tuple[Path, Path]] = []
        for base_dir in bases:
            if not base_dir.exists():
                continue
            for path in file_walk.walk_files(
                    base_dir, options["excludes"],
                    include_hidden=options["include_hidden"],
                    respect_ignore=True,
                    protected=search_hits.sub_roots(base_dir, configured),
                    on_directory=stamp, on_ignore_file=stamp):
                if not of_the_store(path):
                    found.append((path, base_dir))
        found.sort(key=lambda item: (len(item[0].parts), str(item[0])))
        return found

    def _triage(self, paths: List[Tuple[Path, Path]]) -> List[Tuple[Path, Path]]:
        """The walked files a pass has to read. Blocking: a worker thread runs it.

        New ones, changed ones (mtime moved, in either direction: copying over
        a file can set an OLDER one), booked ones without a hash, unreadable
        ones, and racy ones -- an mtime within _RACY_SECONDS of the start of
        the pass that booked it may hide a change in the same tick.
        """
        racy, now = self._last_pass_started - index_records._RACY_SECONDS, time.time()
        todo: List[Tuple[Path, Path]] = []
        for path, base in paths:
            booked = self.file_mtimes.get(path)
            known = booked if booked is not None else self.file_skipped.get(path)
            if (known is None or path in self.file_unreadable
                    or (booked is not None and not self.file_hashes.get(path))):
                todo.append((path, base))
                continue
            try:
                mtime = os.stat(path).st_mtime
            except OSError:
                todo.append((path, base))     # gone since the walk: the pass says so
                continue
            if mtime != known or racy <= mtime <= now:
                todo.append((path, base))
        return todo

    def _prepare_for_index(self, chunk: List[Tuple[Path, Path]], max_size: int,
                           embed: bool, force: bool = False
                           ) -> List[Tuple[str, float, str, Optional["_PendingFile"]]]:
        """Stat, read and cut a batch of files into documents -- off the event loop.

        Returns ``(kind, mtime, content hash, documents)`` per file, kind one
        of same / gone / unreadable / large / binary / failed / read. *force*
        reads a file whose mtime is booked (an alias taking an original's
        place, a file the triage found racy).
        """
        out: List[Tuple[str, float, str, Optional[_PendingFile]]] = []
        for path, base_dir in chunk:
            try:
                stat = path.stat()
            except OSError:
                out.append(("gone", 0.0, "", None))
                continue
            digest, item = "", None
            # A booked file without a hash (a state from before they were
            # kept) is read once more: identical files are found by it.
            if stat.st_size > max_size:
                kind = "large"
            elif (not force and self.file_mtimes.get(path) == stat.st_mtime
                    and self.file_hashes.get(path)):
                kind = "same"
            else:
                try:
                    kind, digest, item = self._read_for_index(path, base_dir, stat, embed)
                except Exception as e:  # noqa: BLE001 - one file must not end the index: left out until it changes
                    logger.warning("FILE_OPS: %a is left out of the semantic index: %s: %.200s",
                                   str(path), type(e).__name__, e)
                    kind = "failed"
            out.append((kind, stat.st_mtime, digest, item))
        return out

    @staticmethod
    def _read_for_index(path: Path, base_dir: Path, stat: os.stat_result,
                        embed: bool) -> Tuple[str, str, Optional["_PendingFile"]]:
        """(kind, content hash, documents) of one file: unreadable, binary or read."""
        str(path).encode("utf-8")       # a name that is no text (POSIX) fits neither the store nor the model
        verdict = text_sniff.text_verdict(path, text_sniff.is_searchable)
        if verdict is None:
            # Locked, say. "binary" would have left it out until it changes.
            return "unreadable", "", None
        if not verdict:
            return "binary", "", None
        try:
            data = path.read_bytes()
        except OSError:
            return "unreadable", "", None
        digest = content_digest([data])
        item = _PendingFile(path, stat.st_mtime, digest)
        content = text_sniff.text_of(data) if embed else ""
        # One document per symbol, not per file: the model reads 256
        # tokens, so a whole file would be indexed by its head alone
        # (see `symbols`). The path relative to its root: the part a
        # question can name.
        on_line: Counter[int] = Counter()
        for doc in symbols.documents(_relative_to(path, base_dir), content):
            on_line[doc.line] += 1          # a long line makes several
            item.ids.append(f"{path}#{doc.line}" + (f".{on_line[doc.line]}" if on_line[doc.line] > 1 else ""))
            item.texts.append(doc.text)
            item.metadatas.append({
                "file_path": str(path),
                "filename": path.name,
                "extension": path.suffix,
                "size_bytes": str(stat.st_size),
                "mtime": str(stat.st_mtime),
                "line": str(doc.line),
                "symbol": doc.label,
            })
        return "read", digest, item

    def _add_embedded(self, ids: List[str], documents: List[str],
                      metadatas: List[Dict[str, Any]]) -> bool:
        """Embed a batch and hand the vectors to the store; False when it did not, the engine being closed.

        Blocking on purpose: the caller runs it in a worker thread.
        """
        # Checked here because this runs in a thread that shutdown cannot
        # interrupt: without it a late batch reopens the store that stop() has
        # just closed.
        if not self._vector_store or self._closing:
            return False
        self._vector_store.add(
            collection=self._collection_name,
            ids=ids,
            documents=documents,
            embeddings=compute_embeddings(documents),
            metadatas=metadatas,
        )
        return True

    def _load_state(self, mend: bool = False) -> None:
        """Read back which files are already in the store, and as what.

        Without this every restart of the API was a full rebuild: the vectors
        survived on disk, the knowledge of what they cover did not, so the
        first semantic search paid for the whole tree again (measured on this
        repository: 51.730 documents, 423 s).

        A state that disagrees with its store is MENDED, not thrown away. It
        used to be thrown away, and the first pass then cleared the store and
        began again from nothing -- which is what an index that checkpoints
        meets after every process that dies between a batch and the next state
        write. Mending keeps the promise the old check kept: the bookkeeping
        claims nothing that is not in the store. A file with a document the
        store lacks is dropped (its other documents too) and indexed again by
        the next pass; documents nobody books are deleted. Only an instance
        that builds may mend -- a reader of a shared index must not write it,
        and keeps the old answer: nothing trusted.

        And only with *mend*, which the pass sets while it holds the pass lock.
        Without the lock -- the load when the store opens -- another process
        may be in the middle of a pass whose last checkpoint is up to 30 s old:
        its newest documents look unbooked, and deleting them is the one thing
        a mend must not do. That load uses the state as it stands, marked
        unfinished; the next pass mends it.
        """
        if not (self._vector_store and self._state_path
                and self._state_path.is_file()):
            return
        read_at = time.time()
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            files = raw["files"]
            booked = {doc_id for entry in files.values() for doc_id in entry["ids"]}
            count = self._vector_store.count(self._collection_name)
        except Exception as e:
            logger.warning(f"FILE_OPS: index state unreadable ({e}) — rebuilding")
            return
        # Documents of another format would sit next to the new ones: only
        # the files that change are re-embedded, and the ranking would compare
        # vectors of two kinds of text.
        if raw.get("format") != symbols.DOCUMENT_FORMAT:
            logger.info(f"FILE_OPS: index built from document format {raw.get('format', 1)}, "
                        f"now {symbols.DOCUMENT_FORMAT} — rebuilding")
            return

        complete = bool(raw.get("complete", True))  # states before checkpoints were written at the end
        mended: Dict[Path, str] = {}
        if count != len(booked) and not as_bool(self.config.get("enable_indexing", True)):
            logger.info(f"FILE_OPS: index state books {len(booked)} documents, the store "
                        f"holds {count} — not trusted by this reader")
            return
        if count != len(booked) and not mend:
            complete = False
        elif mend and (count != len(booked) or not complete):
            # The ids, not only their number, once a build died or the counts
            # differ: a document missing and one unbooked cancel out in a count.
            try:
                present = set(self._vector_store.list_ids(self._collection_name))
                if count and not present:
                    # list_ids answers [] when it cannot read: mending
                    # from that would drop every file and rebuild it all.
                    raise VectorStoreError("the store's ids could not be listed")
                dropped = [p for p, entry in files.items()
                           if any(doc_id not in present for doc_id in entry["ids"])]
                stray = present - booked
                for path in dropped:
                    entry = files.pop(path)
                    mended[Path(path)] = entry.get("hash", "")
                    stray.update(doc_id for doc_id in entry["ids"] if doc_id in present)
                stray_ids = sorted(stray)
                for i in range(0, len(stray_ids), EMBED_BATCH_SIZE):
                    self._vector_store.delete(self._collection_name,
                                              stray_ids[i:i + EMBED_BATCH_SIZE])
            except Exception as e:
                logger.warning(f"FILE_OPS: index state could not be mended ({e}) — used "
                               "as it stands, mended at the next pass")
                complete = False
            else:
                logger.info(f"FILE_OPS: index state mended — {len(dropped)} files to index "
                            f"again, {len(stray)} documents nobody books deleted")
                complete = complete and not dropped

        self.file_mtimes = {Path(p): entry["mtime"] for p, entry in files.items()}
        self.file_symbol_ids = {Path(p): entry["ids"] for p, entry in files.items()}
        self.file_hashes = {Path(p): entry.get("hash", "") for p, entry in files.items()}
        self.file_aliases = {Path(p) for p, entry in files.items() if entry.get("alias")}
        self.file_skipped = {Path(p): float(m) for p, m in (raw.get("skipped") or {}).items()}
        # A state written before skipped files were kept knows none of them:
        # its next pass would report every binary in the tree as new.
        self._skipped_known = "skipped" in raw
        self.file_unreadable = {Path(p) for p in raw.get("unreadable") or ()}
        journal = [(float(t), str(kind), str(p)) for t, kind, p in raw.get("journal") or ()]
        if mend:
            # Merged, not replaced: what this process found in a pass that
            # died before its checkpoint is not on disk, and was perhaps told.
            journal = sorted(set(journal) | set(self._journal))
        self._journal = journal
        self._journal_trimmed_until = float(raw.get("journal_trimmed_until") or 0.0)
        # States from before the key: a finished one was built once.
        self._built_once = bool(raw.get("built_once", raw.get("complete", True)))
        # A state from before the pass start was kept: its own mtime stands in
        # -- it was written when its pass ended. Unknown, every file would be
        # racy and the first pass would read the whole tree again (5.5 min
        # on the coder tree, 12.11.2026). The price: a file written twice in
        # one tick exactly while that older pass read it slips through once.
        started = raw.get("pass_started")
        if started is None:
            try:
                started = self._state_path.stat().st_mtime
            except OSError:
                started = 0.0
        self._last_pass_started = float(started or 0.0)
        found = {(str(kind), str(p)): (None if m is None else float(m))
                 for kind, p, m in raw.get("pass_found") or ()}
        # What this process found and did not save counts only if no complete
        # pass started after it -- another process's, which saw it all anew.
        stands = mend and self._pass_found_at >= self._last_pass_started
        self._pass_found = {**found, **(self._pass_found if stands else {})}
        mended = {**{Path(p): str(digest) for p, digest in (raw.get("mended") or {}).items()},
                  **(self._mended if stands else {}), **mended}
        self._mended = {path: digest for path, digest in mended.items() if path not in self.file_mtimes}
        kinds: Dict[str, List[str]] = {}
        for kind, p in self._pass_found:
            kinds.setdefault(p, []).append(kind)
        if any(len(of) > 1 for of in kinds.values()):
            # One kind per path: the one the (merged, time-ordered) journal found last.
            latest = {p: kind for _, kind, p in sorted(self._journal)}
            for p, of in kinds.items():
                for kind in of:
                    if len(of) > 1 and latest.get(p, kind) != kind:
                        del self._pass_found[(kind, p)]
        self._pass_found_at = self._last_pass_started
        if mend:
            # Under the pass lock no other process is half way through a pass,
            # so everything found before this moment is in the journal now.
            self._journal_synced_at = read_at
        self._index_built = complete
        logger.info(f"FILE_OPS: index state loaded — {len(files)} files, "
                    f"{sum(len(e['ids']) for e in files.values())} documents"
                    f"{'' if complete else ', a build still to finish'}")

    def _save_state(self, complete: bool = True) -> None:
        """Persist mtimes, hashes and document ids next to the vectors.

        *complete* is False for the checkpoints a pass writes on its way: a
        process that reads such a state answers, and says the index is still
        being built.
        """
        if not self._vector_store or not self._state_path:
            return
        try:
            payload = {
                "collection": self._collection_name,
                "format": symbols.DOCUMENT_FORMAT,
                "complete": complete,
                "files": {
                    str(path): {"mtime": mtime,
                                "ids": self.file_symbol_ids.get(path, []),
                                "hash": self.file_hashes.get(path, ""),
                                **({"alias": True} if path in self.file_aliases else {})}
                    for path, mtime in list(self.file_mtimes.items())
                },
                "unreadable": sorted(str(path) for path in list(self.file_unreadable)),
                "journal": self._trim_journal(),
                "journal_trimmed_until": self._journal_trimmed_until,
                "pass_started": self._last_pass_started,
                "built_once": self._built_once,
                "pass_found": [[kind, p, m] for (kind, p), m in list(self._pass_found.items())],
                "mended": {str(path): digest for path, digest in list(self._mended.items())},
            }
            if self._skipped_known:
                # Not before: a checkpoint of the first pass on an older state
                # would write "none skipped", and the next process would take
                # every binary in the tree for new.
                payload["skipped"] = {str(path): mtime
                                      for path, mtime in list(self.file_skipped.items())}
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            replace_file(tmp, self._state_path)  # never a half-written state file
            stamps = self._stamps
            if stamps is not None:
                # This process's own write: the state stamp is there to notice
                # ANOTHER process's, and must not send every search during this
                # pass's checkpoints looking for one.
                self._stamps = dataclasses.replace(stamps, state=_state_stamp(self._state_path))
        except Exception as e:
            logger.warning(f"FILE_OPS: could not persist index state: {e}")

    def _trim_journal(self) -> List[Tuple[float, str, str]]:
        """The journal without what is too old or too much; returns it.

        What it drops is remembered by time (``_journal_trimmed_until``), so a
        list asked for from before then can say it is incomplete.
        """
        cutoff = time.time() - _JOURNAL_SECONDS
        journal = self._journal
        kept = [entry for entry in journal[-_JOURNAL_LIMIT:] if entry[0] >= cutoff]
        if len(kept) < len(journal):
            still = set(kept)
            dropped = max(entry[0] for entry in journal if entry not in still)
            self._journal_trimmed_until = max(self._journal_trimmed_until, dropped)
        self._journal = kept
        return kept

    def has_booked(self, path: Path, info: os.stat_result) -> bool:
        """Whether the last pass booked the file at *path* as it is now -- true, too, while there is no built index
        that could say otherwise, false while the index is not even opened. Blocking."""
        if not self._vector_store_initialized:
            return False
        if not self._built_once:
            return True
        mtime = self.file_mtimes.get(path, self.file_skipped.get(path))
        if mtime is None or mtime == info.st_mtime:
            return mtime is not None
        digest = self.file_hashes.get(path)
        if not digest:   # left out of the index, for its size maybe
            return False
        try:
            with open(path, "rb") as handle:
                return content_digest(iter(lambda: handle.read(1 << 20), b"")) == digest
        except OSError:
            return False

    def findings_after(self, since: float) -> List[Tuple[float, str, str]]:
        """The journal's (found, kind, path) entries found after *since* (wall clock)."""
        return [entry for entry in list(self._journal) if entry[0] > since]

    def changes_since(self, since: float) -> List[Tuple[str, str]]:
        """(kind, path) of what the passes found changed after *since*, the
        latest finding per path. Oldest first."""
        return latest_per_path(self.findings_after(since))
