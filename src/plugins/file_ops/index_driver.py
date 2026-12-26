"""When passes run: the background indexer, a rebuild under the pass lock, and freshening the index before
a search answers -- or saying it answers from a partial one."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Optional

from filelock import Timeout as LockTimeout

from agent_system.utils.vector_store import (
    VectorStoreError,
)

from agent_system.utils.params import as_bool

from .index_pass import IndexPass
from .index_records import _changes_since
from .safe_write import _in_thread

logger = logging.getLogger(__name__)

#: How long a FULL rebuild waits for another process's pass. A full pass over
#: this repository measured 423 s; twice that is a pass that is stuck.
_FULL_PASS_WAIT = 900.0

#: How long the background indexer waits after a pass that failed.
_RETRY_SECONDS = 60.0

#: auto_reindex_interval: unset, and the least it can be -- every pass walks the tree.
_DEFAULT_INTERVAL_SECONDS = 300.0
_MIN_INTERVAL_SECONDS = 10.0

#: How long a semantic search waits for the index to catch up with changed
#: files before it answers from what is there and says so. A pass over the
#: coder tree with a few changed files takes about four seconds (walk 2.6-3.5
#: s, 12.11.2026); a copied-in folder takes minutes and is not waited for.
_DEFAULT_WAIT_SECONDS = 10.0

#: How often a waiting search looks at the pass it waits for.
_WAIT_POLL_SECONDS = 0.1


class IndexDriver(IndexPass):
    """When passes run: the background indexer, a rebuild under the pass lock, and freshening the index before
    a search answers -- or saying it answers from a partial one."""

    def _ensure_indexing_started(self):
        """Start background indexing if not already started and if enabled.

        Called from the first semantic_search of an instance, and only there.
        Starting it when the server is BUILT was tried and taken back: measured
        on 18.09.2026 it kicked off four full builds at once, one per instance
        that has semantic search configured (file_ops,
        agent_file_ops, coder_fs), for trees nobody had asked about yet.

        The consequence is worth knowing: an instance that only READS a shared
        index (enable_indexing: false) starts nothing of its own, so that index
        exists once the instance that owns it has been asked a question -- or
        once the reader is, when the owner runs in the same process: the reader
        then hands its searches to the owner (see _owner). In the coder harness
        the owner is coder_fs, which the main agent uses.

        Semantic search is the only consumer of the index, so an instance
        without it walks the tree for nothing.
        """
        if (not self._indexing_started and
            as_bool(self.config.get("enable_semantic_search", True)) and
            as_bool(self.config.get("enable_indexing", True)) and
            as_bool(self.config.get("index_on_startup", True))):
            try:
                # Try to create task if event loop is running
                self._indexing_task = asyncio.create_task(self._background_indexer())
                self._indexing_started = True
            except RuntimeError:
                # No event loop running yet, will be started on first use
                pass

    async def _background_indexer(self):
        """Periodically rebuild index in background."""
        # A full rebuild CLEARS the collection before it refills it, so it may
        # only run when there is nothing worth keeping. Reading the state first
        # is what tells the two apart: a store this instance already filled
        # needs the incremental pass, and a first run after a restart used to
        # wipe the warm index and then answer nothing for minutes while it
        # built the same vectors again.
        #
        # Every pass asks for an INCREMENTAL one, the first too: the pass turns
        # into a full one by itself when the state it loads under the pass lock
        # books nothing. Asking for a full one on the first run threw away a
        # build that had died half way in this very process -- the retry a
        # minute later cleared the collection the checkpoints had kept.
        if as_bool(self.config.get("enable_semantic_search", True)):
            try:
                await self._opened()
            except VectorStoreError as e:
                logger.error(f"FILE_OPS: no vector store, indexing stops: {e}")
                return

        while True:
            try:
                await self.rebuild_index(incremental=True)

                # `auto_reindex_interval` is the configured name; the other one is from old configurations.
                interval = self._number("auto_reindex_interval", self._number(
                    "auto_reindex_interval_seconds", _DEFAULT_INTERVAL_SECONDS))
                await asyncio.sleep(max(interval, _MIN_INTERVAL_SECONDS))

            except Exception as e:
                logger.error(f"Indexing error: {e}", exc_info=True)
                self._index_error = f"{type(e).__name__}: {e}"[:300]
                await asyncio.sleep(_RETRY_SECONDS)

    async def rebuild_index(self, status_callback=None, incremental=True):
        """Run one index pass, and never two at the same time.

        Measured live on 18.09.2026: after a restart the background indexer and
        the freshness check of the first search each started a pass, and both
        walked the same 3.648 files at the same time. They delete a changed
        file's old documents and add its new ones -- interleaved, one pass can
        delete what the other has just written, and the file is then missing
        from the index until something changes it again.

        A second INCREMENTAL pass is dropped rather than queued: it would only
        repeat the work the running one is already doing. A full rebuild waits,
        because it is always asked for on purpose.

        Returns whether a pass actually ran, so a caller that keeps a "last
        refreshed" stamp does not record a pass that was dropped.
        """
        self._busy_elsewhere = False
        if incremental and self._index_lock.locked():
            logger.debug("FILE_OPS: an index pass is already running — skipping this one")
            return False
        async with self._index_lock:
            if self._opening is not None and not self._opening.done():
                # It reads the state, too: two readings would mix.
                await asyncio.wait({self._opening})
            # The same rule across PROCESSES. Every agent-cli that loads
            # file_ops runs its own background indexer over the same store, so
            # N processes walked the same tree N times, each writing on its own
            # stale view of the index (VectorStore now keeps that from losing
            # vectors, but only by reopening the store per batch) and each
            # writing the state file from its own memory.
            pass_lock = self._pass_lock()
            if pass_lock is not None:
                try:
                    if incremental:
                        pass_lock.acquire(timeout=0)      # one syscall, no need for a thread
                    else:
                        await asyncio.to_thread(pass_lock.acquire, timeout=_FULL_PASS_WAIT)
                except LockTimeout:
                    if incremental:
                        logger.debug("FILE_OPS: another process is indexing — skipping this pass")
                        self._busy_elsewhere = True
                        return False
                    raise VectorStoreError(
                        f"another process held the index for {_FULL_PASS_WAIT:.0f}s -- "
                        "the full rebuild did not run")
            try:
                if pass_lock is not None:
                    # Another process may have indexed since this one read the
                    # state -- start from what is on disk, not from memory.
                    # Under the pass lock, so this is where a disagreeing state
                    # may be mended (see _load_state).
                    before = (self.file_mtimes, self.file_hashes, self.file_aliases)
                    await _in_thread(lambda stop: self._load_state(True))
                    if (self.file_mtimes, self.file_hashes, self.file_aliases) != before:
                        # The bookkeeping changed without a file changing: a
                        # mend dropped files, or another process indexed. The
                        # stamps would still match the disk, and a pass that
                        # dies after this point would leave a search calling
                        # an index fresh that now lacks those files.
                        self._stamps = None
                await self._run_index_pass(status_callback, incremental)
            finally:
                # A pass that died must not stand as "running" with a rate
                # that only grows: a search would stop waiting on its ETA.
                self._progress = None
                if pass_lock is not None:
                    pass_lock.release()
        return True

    def _wait_budget(self) -> float:
        """``index_wait_seconds``; anything but a number >= 0 is the default."""
        value = self._number("index_wait_seconds", _DEFAULT_WAIT_SECONDS)
        return value if value >= 0 else _DEFAULT_WAIT_SECONDS

    async def _fresh_pass(self) -> bool:
        """One incremental pass for a waiting caller.

        True when it ran -- a failure is recorded, not raised, and counts as
        run: the caller must not start the same failing pass again at once.
        False when it was refused because a pass already holds the lock.
        """
        try:
            return await self.rebuild_index(incremental=True)
        except Exception as e:
            logger.warning(f"FILE_OPS: Incremental update failed: {e}")
            # It may be the pass that carries an unfinished build on.
            self._index_error = f"{type(e).__name__}: {e}"[:300]
            return True

    async def freshen(self, budget: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """Bring the index up to the disk as it is NOW, waiting at most *budget* s.

        Returns None when the index is current, else what an answer from it
        has to say (the ``index_update`` of a search): how far the pass that
        catches up has got. That pass is never cancelled -- it goes on after
        the caller stops waiting.

        Measured on 12.11.2026 on the coder tree: asking the disk whether
        anything changed costs 0.3-0.4 s (_Stamps); a pass with a few changed
        files about 4 s. The search used to start the pass and answer at once
        from the old index, which looked current and was not -- the file
        copied in a minute ago simply did not exist for semantic search.

        Waiting is for a pass that STARTED after this call came: one already
        running may have walked past the change. While the first build is not
        finished there is nothing to wait for -- the answer says it is partial.
        """
        # A consumer, not a builder: `enable_indexing: false` is how an
        # instance says it only READS an index another one keeps. Updating it
        # here anyway would put two writers on one collection.
        if not (as_bool(self.config.get("enable_indexing", True))
                and as_bool(self.config.get("enable_semantic_search", True))):
            return None
        if not self.file_mtimes:
            # Nothing booked: the first build is the background indexer's, and
            # only its -- a search starting it paid for the whole tree while
            # the agent waited (423 s for 51.730 documents), and a pass started
            # with nothing booked is a FULL one, which clears the collection.
            return None
        budget = self._wait_budget() if budget is None else max(0.0, budget)
        if not self._index_built:
            budget = 0.0
        loop = asyncio.get_running_loop()
        deadline = loop.time() + budget
        changed: Optional[int] = None
        stamps = self._stamps
        if stamps is not None:
            changed = await asyncio.to_thread(_changes_since, stamps, self._state_path)
            if changed == 0:
                return None
        target = self._pass_seq + 1
        attempt: Optional[asyncio.Task] = None
        retry_at = 0.0
        while self._completed_seq < target and not self._closing:
            if attempt is not None and attempt.done():
                if attempt.cancelled() or attempt.result():
                    break                       # it ran and did not finish: it failed
                attempt = None                  # refused: a pass holds the lock
                if self._busy_elsewhere:
                    retry_at = loop.time() + 0.5
            if (attempt is None and not self._index_lock.locked()
                    and loop.time() >= retry_at):
                attempt = self._fresh_task = asyncio.create_task(self._fresh_pass())
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            progress = self._progress
            eta = progress.eta() if progress is not None else None
            if eta is not None and eta > remaining:
                break
            await asyncio.sleep(min(_WAIT_POLL_SECONDS, remaining))
        if self._completed_seq >= target:
            return None
        info: Dict[str, Any] = {}
        if changed is not None:
            info["changed_entries"] = changed
        progress = self._progress
        if progress is not None and progress.phase == "reading":
            info["files_done"], info["files_total"] = progress.done, progress.total
            eta = progress.eta()
            if eta is not None:
                info["eta_seconds"] = round(eta)
        elif progress is not None:
            info["phase"] = "checking the workspace"
        if self._busy_elsewhere:
            info["another_process"] = True
        if self._index_error:
            info["error"] = self._index_error
        return info

    def _mark_partial(self, answer: Dict[str, Any],
                      stale: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Say so in *answer* when the index it came from is not finished, or
        not caught up with the disk (*stale*, from :meth:`freshen`)."""
        if stale is not None and self._index_built:
            answer["index_fresh"] = False
            answer["index_update"] = stale
            if stale.get("another_process"):
                what = "Another process is updating the semantic index right now"
            elif stale.get("error"):
                what = f"The pass that updates the semantic index failed ({stale['error']})"
            else:
                what = f"The semantic index is catching up with changed files{self._progress_text()}"
            answer["note"] = (f"{what}: until it has, these results may miss files that "
                              "changed or show their old content. grep_search reads the "
                              "files themselves.")
            return answer
        if not self._index_built and not as_bool(self.config.get("enable_indexing", True)):
            # A reader runs no pass, so nothing else would ever tell it that
            # the owner's build has finished since it opened the store.
            self._index_built = self._shared_build_finished()
        if not self._index_built:
            answer["index_complete"] = False
            if self._index_error:
                # "Still being built" is a promise only a build on its way keeps.
                answer["note"] = (f"The semantic index is unfinished, and its last pass "
                                  f"failed: {self._index_error}. It is retried; these "
                                  "results cover only the files indexed so far. "
                                  "grep_search searches everything.")
            else:
                answer["note"] = (f"The semantic index is still being built{self._progress_text()}: these "
                                  "results cover only the files indexed so far. grep_search "
                                  "searches everything.")
        return answer
