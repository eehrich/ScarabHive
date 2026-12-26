"""The engine's configuration and shared parts: the store and its owner in this process, the cross-process
pass lock, the vector store, file reading and the sandbox check, the text-search options, and stopping."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, cast, Any, Dict, List, Optional, Set, Tuple

from filelock import FileLock

from agent_system.paths import PROJECT_ROOT, data_path
from agent_system.utils.params import as_bool
from agent_system.utils.vector_store import (
    VectorStore,
)

from . import ripgrep, symbols, text_sniff, textsearch
from .index_records import _PassProgress, _Stamps
from .walk_rules import is_secret

if TYPE_CHECKING:
    from .search import FileSearchEngine

logger = logging.getLogger(__name__)

#: One index pass at a time across processes -- see rebuild_index.
_PASS_LOCK_NAME = ".file_ops_index_pass.lock"  # noqa: S105 -- a name or marker, not a secret

#: How long a collection name may be (chromadb).
_NAME_CHARS = 63

#: How long stop() waits for a pass: a batch may wait minutes for the model or the store.
_STOP_SECONDS = 30.0

#: The instance that builds each index in this process, by (store, collection).
#: A reader of a shared index (``enable_indexing: false`` -- the coder's
#: sub-agents search through one) runs no pass and could only answer from a
#: stale index without knowing it; with its builder in the same process it
#: asks the builder instead.
_BUILDERS: "weakref.WeakValueDictionary[Tuple[str, str], FileSearchEngine]" = \
    weakref.WeakValueDictionary()


def _short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "replace"), usedforsecurity=False).hexdigest()[:10]


def _index_name(name: str, ending: str) -> str:
    """*name* + *ending* as chromadb takes it: a name too long is cut and told apart by its hash."""
    room = _NAME_CHARS - len(ending)
    return (name if len(name) <= room else f"{name[:room - 11]}_{_short_hash(name)}") + ending


class SearchEngineBase:
    """The engine's configuration and shared parts: the store and its owner in this process, the cross-process
    pass lock, the vector store, file reading and the sandbox check, the text-search options, and stopping."""

    def __init__(self, allowed_dirs: List[Path], config: Dict[str, Any],
                 started_in: Optional[Path] = None):
        """
        Initialize search engine with background indexing.

        Args:
            allowed_dirs: List of directories to index
            config: Search configuration (enable_indexing, exclude_patterns, etc.)
            started_in: The folder "." stands for in allowed_dirs; None: it is not among them
        """
        self.allowed_dirs = allowed_dirs
        self.config = config
        #: Config values already reported as no number (_number).
        self._no_numbers: Set[str] = set()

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
        #: again, they are news only if their content differs. Also changed files
        #: whose new documents a pass did not get to store before it ended.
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
        #: The opening of the store that runs or ran last (IndexPass._opened).
        self._opening: Optional[asyncio.Task] = None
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
        name = str(self.config.get("collection_name") or "file_ops_semantic_index")
        # "." is another tree in every folder a process is started in: under one name each would throw the
        # others' documents out. Started in the installation, nothing is added.
        folder = ""
        if started_in is not None and Path(started_in).resolve() != PROJECT_ROOT.resolve():
            folder = "_" + _short_hash(os.path.normcase(Path(started_in).resolve()))
        # Each document format is an index of its own: a process of an older version still running would write its
        # state over this one, and both would embed everything again at every start.
        self._collection_name = _index_name(name, f"{folder}_f{symbols.DOCUMENT_FORMAT}")
        #: What older versions called this index; before format 3 the names told neither folder nor format.
        self._former_names = [name, *(_index_name(name, f"{folder}_f{number}")
                                      for number in range(3, symbols.DOCUMENT_FORMAT))]
        if (as_bool(self.config.get("enable_semantic_search", True))
                and as_bool(self.config.get("enable_indexing", True))):
            # Only the composed engine is ever built, so this is one.
            _BUILDERS[self._store_key()] = cast("FileSearchEngine", self)

    def _store_key(self) -> Tuple[str, str]:
        return (str(self._persist_path().resolve()), self._collection_name)

    def _owner(self) -> Optional["FileSearchEngine"]:
        """The instance in this process that builds the index this one reads."""
        if as_bool(self.config.get("enable_indexing", True)):
            return None
        owner = _BUILDERS.get(self._store_key())
        return owner if owner is not None and owner is not self and not owner._closing else None

    def _number(self, key: str, default: float) -> float:
        """The config value *key* as a number, also one written as text; *default* where it is unset. One that
        is no number says so once in the log, and *default* holds."""
        value = self.config.get(key)
        if value is None:
            return default
        try:
            number = math.nan if isinstance(value, bool) else float(value)
        except (TypeError, ValueError):
            number = math.nan
        if math.isfinite(number):
            return number
        if key not in self._no_numbers:
            self._no_numbers.add(key)
            logger.warning("FILE_OPS: search.%s has to be a number, not %r -- %g is used", key, value, default)
        return default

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
        if not as_bool(self.config.get("enable_semantic_search", True)):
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

    @staticmethod
    def _may_name(path: str | Path, roots: List[Path]) -> bool:
        """Whether an answer may name *path*: it leads into one of *roots* (resolved), and to nothing the file
        tools keep secret. Looks at the disk: ask in a thread."""
        try:
            target = Path(path).resolve()
        except (OSError, RuntimeError, ValueError):
            return False
        return any(target == root or root in target.parents for root in roots) and not is_secret(target)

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
        excludes = self.config.get("exclude_patterns") or textsearch.DEFAULT_EXCLUDES
        return {
            # One pattern without its list: read letter by letter, its "*" hid every file.
            "excludes": (excludes,) if isinstance(excludes, str) else tuple(excludes),
            "include_hidden": as_bool(self.config.get("search_hidden", False)),
        }

    def _with_ripgrep(self, search, *args, **kwargs):
        """Run *search* with the ripgrep this instance is configured for.

        Called in the worker thread, not before it: finding ripgrep may mean
        downloading it once, and that must not hold the event loop.
        """
        return search(*args, rg=ripgrep.locate(self.config.get("ripgrep_path"),
                                               as_bool(self.config.get("ripgrep_download", True))),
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
        return int(self._number("max_file_size_for_indexing_kb", 1024) * 1024)

    async def stop(self):
        """Stop background indexing task and cleanup resources. Waits _STOP_SECONDS at most for what runs."""
        # First, so that a pass between two batches ends there. One in a batch
        # stores it, books it and saves the state before it lets go of the lock
        # (_in_thread, _IndexRun.leave); only then may the store be closed, or
        # the late thread would open it again.
        self._closing = True
        if self._fresh_task and not self._fresh_task.done():
            self._fresh_task.cancel()
            self._fresh_task = None
        indexing, self._indexing_task, self._indexing_started = self._indexing_task, None, False
        loop = asyncio.get_running_loop()
        until = loop.time() + _STOP_SECONDS
        # wait, not await: that would raise what the task raises, and take a cancel of this call for the task's.
        running = {task for task in (indexing, self._opening)
                   if task is not None and not task.done() and task.get_loop() is loop}
        if indexing in running:
            indexing.cancel()
        late = True
        try:
            if running:
                await asyncio.wait(running, timeout=_STOP_SECONDS)
            await asyncio.wait_for(self._index_lock.acquire(), timeout=max(0.1, until - loop.time()))
            self._index_lock.release()
            late = False
        except (asyncio.TimeoutError, RuntimeError, ValueError) as e:
            logger.warning(f"FILE_OPS: index pass did not finish before shutdown: {e}")

        if self._vector_store:
            # In a thread: the store is locked while a late pass is at it, and closes once that lets go.
            closing = loop.run_in_executor(None, self._vector_store.close)
            await asyncio.wait({closing}, timeout=max(1.0, until - loop.time()))
            if closing.done():
                if closing.exception() is not None:
                    logger.debug(f"VectorStore cleanup warning: {closing.exception()}")
                self._vector_store = None
                self._vector_store_initialized = False
        if late:   # it may be saving the state from what is booked here
            return
        self.file_mtimes.clear()
        self.file_hashes.clear()
        self.file_aliases.clear()
