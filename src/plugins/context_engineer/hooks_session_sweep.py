"""Session data TTL: the sweep that removes idle session directories.

Split out of hooks.py as the ``SessionDataSweep`` mixin of
``ContextEngineerPlugin``. The bookkeeping is process-wide (see below);
hooks.py re-exports the same objects.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
from typing import TYPE_CHECKING

from agent_system.core.session_ids import is_session_id
from agent_system.utils.vector_store import chroma_holds

from .archival_records import ARCHIVAL_COLLECTION
from .hooks_shared_vectors import _SHARED_VECTORS_DIRNAME, _shared_vector_store

if TYPE_CHECKING:
    from .hooks import ContextEngineerPlugin

logger = logging.getLogger(__name__)


# A directory under the storage base is a session directory iff it holds one
# of these. The TTL sweep deletes nothing else — not the shared vector
# directory, not history.json, not whatever another plugin may drop there.
# media/metadata.json is rewritten on every store and every reuse. Without it a
# session that only evicted media in the last days looked idle by its database
# timestamps, and the sweep deleted files a live hint still pointed at.
_SESSION_MARKERS = ("archive.db", "tool_results.db", "core_memory.json", "media/metadata.json")
# A directory is renamed to <session_id> + this before rmtree. The rename is
# atomic, so a session coming alive meanwhile gets a fresh directory instead
# of writing into one being torn down — and a sweep stopped mid-rmtree (the
# thread is a daemon; interpreter shutdown does not wait) leaves a leftover
# the next run recognises, not a marker-less directory it would skip forever.
_SWEEPING_SUFFIX = ".sweeping"
# Sweep bookkeeping per storage base, process-wide: however many plugin
# instances exist, one base is swept by one thread at a time, once per
# interval. Per-instance state let a test process with dozens of instances
# run dozens of concurrent sweeps against the same directory.
_SWEEP_LOCK = threading.Lock()
_SWEEP_LAST_RUN: dict[str, float] = {}
_SWEEP_RUNNING: set[str] = set()


class SessionDataSweep:
    """Mixin of ContextEngineerPlugin: deletes session directories idle past session_data_ttl_days."""

    # ------------------------------------------------------------------
    # Session data TTL
    #
    # Nothing ever deleted a session directory: 1833 of them on one production
    # host since June, one per (mostly short-lived) sub-agent run. The
    # sweep removes directories idle for longer than session_data_ttl_days,
    # together with the session's vectors in the shared store — one criterion
    # for both, so neither can outlive the other. Rate-limited and on its own
    # thread: the first run after a deploy meets every legacy directory at
    # once, and rmtree does not belong on the event loop.
    # ------------------------------------------------------------------
    _SWEEP_INTERVAL_SECONDS = 3600.0

    def _maybe_start_sweep(self: ContextEngineerPlugin) -> None:
        if self._session_data_ttl_days <= 0:
            return
        key = str(self._storage_base.resolve())
        now = time.time()
        with _SWEEP_LOCK:
            # The interval check below already keeps sweeps apart — this one
            # only matters when a sweep outlasts the interval (a huge backlog
            # on a slow disk). Then it is the only thing preventing two
            # threads from rmtree-ing the same directories.
            if key in _SWEEP_RUNNING:
                return
            if now - _SWEEP_LAST_RUN.get(key, 0.0) < self._SWEEP_INTERVAL_SECONDS:
                return
            _SWEEP_LAST_RUN[key] = now
            _SWEEP_RUNNING.add(key)
        try:
            self._start_sweep_thread(key)
        except Exception as exc:  # noqa: BLE001 — whatever start() throws, the flag must clear
            # Thread exhaustion. The flag must not stick — it would silence
            # every later sweep in this process — and the session creation
            # that triggered this must not fail over housekeeping.
            with _SWEEP_LOCK:
                _SWEEP_RUNNING.discard(key)
            logger.error("session data sweep thread could not start (%s)", exc)

    def _start_sweep_thread(self: ContextEngineerPlugin, key: str) -> None:
        threading.Thread(
            target=self._run_sweep, args=(key,),
            name="context_engineer_sweep", daemon=True,
        ).start()

    def _run_sweep(self: ContextEngineerPlugin, key: str) -> None:
        try:
            self._sweep_stale_session_dirs()
        except Exception:  # noqa: BLE001 — a failed sweep must not leave the flag stuck
            logger.exception("session data sweep failed")
        finally:
            with _SWEEP_LOCK:
                _SWEEP_RUNNING.discard(key)

    def _is_session_live(self: ContextEngineerPlugin, session_id: str) -> bool:
        """Known to THIS instance as live. A second plugin instance on the same
        base is not consulted: for one of its sessions to be hit, it would
        have to be idle for longer than the TTL by file mtime and still
        registered there, which the 2 h eviction makes a corner case — and
        the outcome would be logged write failures for that session, not a
        crash."""
        return (
            session_id in self._session_components
            or session_id in self._active_compactions
            or session_id in self._creating
        )

    def _sweep_stale_session_dirs(self: ContextEngineerPlugin) -> int:
        """Delete session directories idle longer than the TTL; returns the count.

        Idle = the newest of the directory's own mtime and its marker files'
        mtimes lies before the cutoff. The directory mtime alone would not do:
        rewriting a file in place leaves it untouched, and
        it only moves for the databases because SQLite's default DELETE
        journal adds and removes a -journal entry per commit — switching the
        stores to WAL would freeze it. The file mtimes depend on neither.
        """
        ttl_days = self._session_data_ttl_days
        cutoff = time.time() - ttl_days * 86400
        base = self._storage_base
        if not base.is_dir():
            return 0
        started = time.monotonic()
        removed = 0
        scanned = 0
        for path in list(base.iterdir()):
            if not path.is_dir():
                continue
            leftover = path.name.endswith(_SWEEPING_SUFFIX)
            if leftover:
                # A previous run got as far as the rename. Its markers may be
                # gone already, so neither age nor allow-list apply: finish it.
                session_id = path.name[: -len(_SWEEPING_SUFFIX)]
                scanned += 1
            else:
                markers = [path / m for m in _SESSION_MARKERS if (path / m).exists()]
                if not markers:
                    continue
                scanned += 1
                try:
                    newest = max(p.stat().st_mtime for p in [path, *markers])
                except OSError:
                    continue
                if newest >= cutoff:
                    continue
                session_id = path.name
                # Checked right here and again right before the rename, not
                # when the listing was taken: the session may come alive at
                # any point in between.
                if self._is_session_live(session_id):
                    continue
                # Vectors first. Were the directory removed first and this
                # failed, no later sweep would ever see the session_id again
                # and its vectors would stay forever. This way a failure
                # leaves the directory in place and the next run retries
                # both. A leftover never gets here: its vectors went in the
                # run that renamed it — touching them again would hit the
                # fresh vectors of a session that has since come back.
                if not self._forget_session_vectors(session_id):
                    continue
            try:
                if not leftover:
                    if self._is_session_live(session_id):
                        continue
                    target = path.with_name(path.name + _SWEEPING_SUFFIX)
                    path.rename(target)
                    path = target
                shutil.rmtree(path)
            except OSError as exc:
                # Windows refuses to rename or unlink an open SQLite file; one
                # busy directory must not end the whole sweep.
                logger.warning("sweep: %s not removed (%s)", path.name, exc.__class__.__name__)
                continue
            removed += 1
        # Always, even for 0: after the first deploy nothing is left to remove,
        # and "ran, nothing to do" must stay distinguishable from "never ran".
        logger.info(
            "session data sweep: removed %d of %d session directories idle for "
            "more than %d days (%.1fs)",
            removed, scanned, ttl_days, time.monotonic() - started,
        )
        return removed

    def remove_sessions(self: ContextEngineerPlugin, session_ids: list[str]) -> int:
        """Delete the data of sessions whose user was deleted (agent_system/services/user_data.py): the
        session's directory and its vectors, as the sweep does, but now and whatever their age. A session
        being compacted right now raises after the rest: the app tries again at its next start."""
        base = self._storage_base
        removed = 0
        busy = []
        for session_id in session_ids:
            path = base / session_id
            if not is_session_id(session_id) or not path.is_dir():
                continue
            if session_id in self._active_compactions or session_id in self._creating:
                busy.append(session_id)
                continue
            self.cleanup_session(session_id)  # closes its databases: Windows removes no open file
            if not self._forget_session_vectors(session_id):
                busy.append(session_id)
                continue
            shutil.rmtree(path, ignore_errors=True)
            removed += not path.exists()
        if busy:
            raise RuntimeError(f"{len(busy)} sessions busy or their vectors not removed; tried again at the next start")
        return removed

    def _forget_session_vectors(self: ContextEngineerPlugin, session_id: str) -> bool:
        """Drop a session's vectors from the shared store; False if they are
        still there.

        A process that has not opened the store looks into its file first: it
        is opened only for a session with vectors in it. Where chromadb does
        not run (any more), those stay until it does or the directory
        _shared_vectors is deleted by hand.
        """
        store = _shared_vector_store(self._storage_base, create=False)
        if store is None:
            if not chroma_holds(self._storage_base / _SHARED_VECTORS_DIRNAME, ARCHIVAL_COLLECTION,
                                ("session_id", session_id)):
                return True
            store = _shared_vector_store(self._storage_base)
        if store is None:
            logger.warning("sweep: vectors of %s not removed, their store does not open here; directory kept for the "
                           "next run", session_id)
            return False
        try:
            store.delete(ARCHIVAL_COLLECTION, where={"session_id": session_id})
            return True
        except Exception as exc:  # noqa: BLE001 — reported; the directory stays for a retry
            logger.warning(
                "sweep: vectors of %s not removed (%s); directory kept for the next run",
                session_id, exc.__class__.__name__,
            )
            return False
