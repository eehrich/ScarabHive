"""The engine's configuration and shared parts: the store and its owner in this process, the cross-process
pass lock, the vector store, file reading and the sandbox check, the text-search options, and stopping."""

from __future__ import annotations

import asyncio
import logging
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, cast, Any, Dict, List, Optional, Set, Tuple

import aiofiles
from filelock import FileLock

from agent_system.paths import data_path
from agent_system.utils.vector_store import (
    VectorStore,
)

from . import ripgrep, text_sniff, textsearch
from .index_records import _PassProgress, _Stamps

if TYPE_CHECKING:
    from .search import FileSearchEngine

logger = logging.getLogger(__name__)

#: One index pass at a time across processes -- see rebuild_index.
_PASS_LOCK_NAME = ".file_ops_index_pass.lock"  # noqa: S105 -- a name or marker, not a secret

#: The instance that builds each index in this process, by (store, collection).
#: A reader of a shared index (``enable_indexing: false`` -- the coder's
#: sub-agents search through one) runs no pass and could only answer from a
#: stale index without knowing it; with its builder in the same process it
#: asks the builder instead.
_BUILDERS: "weakref.WeakValueDictionary[Tuple[str, str], FileSearchEngine]" = \
    weakref.WeakValueDictionary()


class SearchEngineBase:
    """The engine's configuration and shared parts: the store and its owner in this process, the cross-process
    pass lock, the vector store, file reading and the sandbox check, the text-search options, and stopping."""

    def __init__(self, allowed_dirs: List[Path], config: Dict[str, Any]):
        """
        Initialize search engine with background indexing.

        Args:
            allowed_dirs: List of directories to index
            config: Search configuration (enable_indexing, exclude_patterns, etc.)
        """
        self.allowed_dirs = allowed_dirs
        self.config = config

        # What the semantic index has seen, for incremental updates
        self.file_mtimes: Dict[Path, float] = {}
        #: The document ids each file contributed, so an update can take the
        #: old ones out. A file is many documents now (see :mod:`symbols`), and
        #: its id is no longer derivable from its path alone.
        self.file_symbol_ids: Dict[Path, List[str]] = {}
        #: The content hash of each file, and the files booked as aliases of
        #: another file with the same content (see _run_index_pass).
        self.file_hashes: Dict[Path, str] = {}
        self.file_aliases: Set[Path] = set()
        #: Files the walk yields that have no documents: binary, empty or too
        #: large -> the mtime they were found with. Remembered so a pass does
        #: not read their heads again and the freshness check does not count
        #: them as new every time (1.316 of them on the coder tree).
        self.file_skipped: Dict[Path, float] = {}
        #: Files that could not be read (locked, say). NOT stamped: every pass
        #: tries them again, and they are not reported as new each time.
        self.file_unreadable: Set[Path] = set()
        #: False after loading a state from before file_skipped was kept.
        self._skipped_known = True
        #: Whether a build of this index has EVER run to its end. Not
        #: _index_built: every checkpoint writes "unfinished", so a pass that
        #: is cut short leaves that behind even on an index built long ago --
        #: and a pass after it must still report what changed.
        self._built_once = False
        #: Files a mend dropped from the bookkeeping -> their hash then: read
        #: again, they are news only if their content differs.
        self._mended: Dict[Path, str] = {}
        #: What passes since the last complete one found: (kind, path) -> the
        #: mtime they saw (None for a removal). Persisted: a pass that died was
        #: perhaps told, and the next one finds the same again.
        self._pass_found: Dict[Tuple[str, str], Optional[float]] = {}
        #: Start of the last complete pass when they were loaded (passes run
        #: one at a time under the pass lock): a complete pass of another
        #: process that started later has seen all of it anew.
        self._pass_found_at = 0.0
        #: What the passes found changed: (wall time found, kind, path), kind
        #: one of added / modified / removed. Persisted with the state, so the
        #: process whose pass sees a change first is not the only one that can
        #: tell an agent about it.
        self._journal: List[Tuple[float, str, str]] = []
        #: The newest finding the journal has dropped (too old, too many).
        self._journal_trimmed_until = 0.0
        #: When the journal was last read back under the pass lock: findings
        #: of another process from before then are in it, later ones may not
        #: be yet (0: never, in this process).
        self._journal_synced_at = 0.0
        #: Wall-clock start of the last complete pass, for the racy rule of
        #: the triage (persisted: the next process judges the same stamps).
        self._last_pass_started = 0.0
        #: The disk as the last complete pass left it (see _Stamps).
        self._stamps: Optional[_Stamps] = None
        #: Passes started / the last one that ran to its end. A search that
        #: finds the disk changed waits for a pass that STARTED after it came:
        #: one already running may have walked past the change.
        self._pass_seq = 0
        self._completed_seq = 0
        #: Set when the last attempt to start a pass found another PROCESS
        #: holding the pass lock (as opposed to a pass in this one).
        self._busy_elsewhere = False
        #: The running pass, for the answer a search gives meanwhile.
        self._progress: Optional[_PassProgress] = None

        # Indexing control
        self._indexing_task: Optional[asyncio.Task] = None
        self._index_lock = asyncio.Lock()
        self._indexing_started = False

        # VectorStore for semantic search (replaces direct ChromaDB usage)
        self._vector_store: Optional[VectorStore] = None
        self._vector_store_initialized = False
        self._state_path: Optional[Path] = None
        #: Set by stop(), read by the worker thread that shutdown cannot cancel
        self._closing = False
        #: True once a pass has finished or a COMPLETE state was read back. NOT
        #: `count() > 0`: the first batch of a full build lands long before the
        #: tree is covered. While it is False and the bookkeeping holds files,
        #: a search answers from them and says the index is still being built.
        self._index_built = False
        #: Why the background indexer's last pass failed. Read only while no
        #: index is built: a build that failed every time (no embedding model,
        #: say) answered "being built, try again in a minute" forever, and the
        #: reason stood only in the log.
        self._index_error: Optional[str] = None
        #: The freshness pass a search kicks off, so shutdown can cancel it
        self._fresh_task: Optional[asyncio.Task] = None
        # Per instance, because two file_ops instances are two different trees:
        # with one shared name a full rebuild of the second CLEARED the first,
        # and both answered about files the other one could not even read.
        # The server passes its instance name; the default keeps old stores
        # readable for a lone instance.
        self._collection_name = str(self.config.get("collection_name")
                                    or "file_ops_semantic_index")
        if (self.config.get("enable_semantic_search", True)
                and self.config.get("enable_indexing", True)):
            # Only the composed engine is ever built, so this is one.
            _BUILDERS[self._store_key()] = cast("FileSearchEngine", self)

    def _store_key(self) -> Tuple[str, str]:
        return (str(self._persist_path().resolve()), self._collection_name)

    def _owner(self) -> Optional["FileSearchEngine"]:
        """The instance in this process that builds the index this one reads."""
        if self.config.get("enable_indexing", True):
            return None
        owner = _BUILDERS.get(self._store_key())
        return owner if owner is not None and owner is not self and not owner._closing else None

    def _persist_path(self) -> Path:
        """Where the semantic index lives -- one answer for the store and its lock."""
        # "chroma_db_path": the old config name, kept for compatibility
        return Path(self.config.get("chroma_db_path")
                    or data_path("cache", "file_ops_chromadb"))

    def _pass_lock(self) -> Optional[FileLock]:
        """The cross-process lock for one index pass, next to the store it writes.

        Derived from the config, NOT from the opened store: the store opens
        inside the first pass, so a lock that waited for it would have let
        exactly that pass -- the first one of every process -- run unguarded.

        thread_local=False: a full rebuild takes it in a worker thread and lets
        go on the event loop, and filelock counts per thread by default -- the
        release would not have released anything.
        """
        if not self.config.get("enable_semantic_search", True):
            return None
        persist_path = self._persist_path()
        persist_path.mkdir(parents=True, exist_ok=True)
        return FileLock(str(persist_path / _PASS_LOCK_NAME), thread_local=False)

    def _is_text_file(self, path: Path) -> bool:
        """Whether the file should be indexed for text search.

        ONE implementation, shared with the index-free search
        (``text_sniff``, used by ``textsearch``): two readings of "is this text" drift apart, and the
        drift shows up as a file that one tool finds and the other does not.
        The rule, and why it is decided by content rather than by extension,
        lives there.
        """
        return text_sniff.is_text_file(path)

    async def _read_content(self, file_path: Path) -> Optional[str]:
        """File content for the vector store, or None when unreadable."""
        try:
            async with aiofiles.open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                return await f.read()
        except Exception as e:
            logger.debug(f"Failed to read {file_path} for indexing: {e}")
            return None

    def _within_sandbox(self, answer: Dict[str, Any], roots: Optional[List[Path]] = None) -> Dict[str, Any]:
        """*answer* from the builder, without paths outside this instance's roots.

        Instances that share a collection are configured to share a tree; this
        keeps a narrower reader from naming files it may not open even if
        they are not.
        """
        roots = [Path(d).resolve() for d in (roots or self.allowed_dirs)]

        def inside(path: str) -> bool:
            target = Path(path)
            return any(target == root or root in target.parents for root in roots)

        if isinstance(answer.get("results"), list):
            kept = []
            for hit in answer["results"]:
                if not inside(hit.get("file_path", "")):
                    continue
                if "same_content" in hit:
                    hit["same_content"] = [p for p in hit["same_content"] if inside(p)]
                kept.append(hit)
            answer["results"], answer["count"] = kept, len(kept)
        return answer

    def _shared_build_finished(self) -> bool:
        """Whether the state the owning instance wrote last says its build finished.

        The head of the file is enough: ``complete`` is written before the
        megabytes of ``files``.
        """
        try:
            with open(self._state_path, "rb") as handle:
                return b'"complete": true' in handle.read(512)
        except (OSError, TypeError):
            return False

    def _progress_text(self) -> str:
        progress = self._progress
        if progress is None:
            return ""
        if progress.phase != "reading":
            return " (checking the workspace for changes)"
        eta = progress.eta()
        return (f" ({progress.done} of {progress.total} files read"
                + (f", about {round(eta)} s left" if eta else "") + ")")

    def _search_backend_options(self) -> Dict[str, Any]:
        """Configuration both index-free searches share.

        In one place on purpose: glob and grep used to carry their own reading
        of what to skip, and a file that one tool found was invisible to the
        other.
        """
        return {
            "excludes": tuple(self.config.get("exclude_patterns")
                              or textsearch.DEFAULT_EXCLUDES),
            "include_hidden": bool(self.config.get("search_hidden", False)),
        }

    def _with_ripgrep(self, search, *args, **kwargs):
        """Run *search* with the ripgrep this instance is configured for.

        Called in the worker thread, not before it: finding ripgrep may mean
        downloading it once, and that must not hold the event loop.
        """
        return search(*args, rg=ripgrep.locate(self.config.get("ripgrep_path"),
                                               bool(self.config.get("ripgrep_download", True))),
                      **kwargs)

    def _max_search_filesize_bytes(self) -> int:
        """Ceiling for files the CONTENT search opens.

        Grep only. A glob never opens a file — it matches paths — so handing
        it a size ceiling would be a parameter that means nothing, and a
        parameter that means nothing is the kind of thing someone later
        "fixes" by making it do something.

        The guard used to apply to indexing alone. Now that grep reads files
        directly it has to hold there too, or the configured ceiling quietly
        stops bounding anything.
        """
        return int(self.config.get("max_file_size_for_indexing_kb", 1024)) * 1024

    async def stop(self):
        """Stop background indexing task and cleanup resources."""
        # Cancel background indexing
        if self._fresh_task and not self._fresh_task.done():
            self._fresh_task.cancel()
            self._fresh_task = None
        if self._indexing_task:
            self._indexing_task.cancel()
            try:
                await self._indexing_task
            except asyncio.CancelledError:
                pass
            self._indexing_task = None
            self._indexing_started = False

        # Cancelling the task above does NOT stop the worker thread it was
        # waiting on -- asyncio.to_thread cannot be interrupted, so a batch of
        # 2000 documents keeps writing while we close the store underneath it.
        # The store would then be reopened lazily by that thread, after the
        # close that was supposed to release it. Waiting for the pass to leave
        # the lock is what makes the shutdown ordered.
        self._closing = True
        try:
            await asyncio.wait_for(self._index_lock.acquire(), timeout=30)
            self._index_lock.release()
        except (asyncio.TimeoutError, RuntimeError) as e:
            logger.warning(f"FILE_OPS: index pass did not finish before shutdown: {e}")

        # Cleanup VectorStore resources
        if self._vector_store:
            try:
                self._vector_store.close()
                self._vector_store = None
                self._vector_store_initialized = False
            except Exception as e:
                logger.debug(f"VectorStore cleanup warning: {e}")

        self.file_mtimes.clear()
        self.file_hashes.clear()
        self.file_aliases.clear()
