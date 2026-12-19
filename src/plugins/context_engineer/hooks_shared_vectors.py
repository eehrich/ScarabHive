"""The process-wide vector store shared by every session of a storage base.

Split out of hooks.py. Its state is process-wide on purpose (see below);
hooks.py re-exports the same objects for its callers and tests.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

from .archival_records import ARCHIVAL_COLLECTION

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Shared vector store
#
# chromadb parks one System per persist directory in a process-global
# registry, and each System owns a tokio runtime (~6 descriptors, 4 threads).
# Giving every session its own directory therefore meant one runtime PER
# SESSION — 229 of them on one production host, which exhausted the API's
# descriptor limit and turned every API-key request into a 401. The vectors
# never needed separate directories: every write carries the session_id and
# every query filters on it. So all sessions — and all plugin instances in
# the process — share one store per storage base, and the runtime count stays
# constant however many sessions run.
# ---------------------------------------------------------------------------
_SHARED_VECTOR_STORES: dict[str, Any] = {}
_SHARED_VECTOR_STORES_LOCK = threading.Lock()
_SHARED_VECTORS_DIRNAME = "_shared_vectors"
# A failed store construction is retried after this long. Caching it for
# good would pin every session to its own store — the leak this exists to
# end — over a transient cause such as another process on the file.
_SHARED_STORE_RETRY_SECONDS = 600.0
_SHARED_STORE_FAILED_AT: dict[str, float] = {}


def _shared_vector_store(storage_base: Path, create: bool = True) -> Any | None:
    """The process-wide VectorStore for *storage_base*, or None.

    None means "keep the per-session layout": either the backend is not
    chromadb (sqlite-vec ignores metadata filters, and without them a shared
    store would rank other sessions' messages — final, a property of the
    installation), or the store could not be built just now (logged, retried
    after _SHARED_STORE_RETRY_SECONDS). Each session then builds its own
    store as before and degrades to text search if that fails too — the hook
    itself never goes down over it.
    """
    key = str(storage_base.resolve())
    with _SHARED_VECTOR_STORES_LOCK:
        if key in _SHARED_VECTOR_STORES:
            return _SHARED_VECTOR_STORES[key]
        if not create:
            return None
        failed_at = _SHARED_STORE_FAILED_AT.get(key)
        if failed_at is not None and time.time() - failed_at < _SHARED_STORE_RETRY_SECONDS:
            return None
        store: Any | None = None
        try:
            from agent_system.utils.vector_store import VectorStore, get_vector_backend
            if get_vector_backend() != "chromadb":
                _SHARED_VECTOR_STORES[key] = None
                return None
            store = VectorStore(persist_path=storage_base / _SHARED_VECTORS_DIRNAME)
            store.get_or_create_collection(ARCHIVAL_COLLECTION)
        except Exception as exc:  # noqa: BLE001 — degrade, never take the hook down
            logger.error(
                "shared VectorStore unavailable (%s: %s); sessions fall back to "
                "their own stores or text search, retry in %ds",
                exc.__class__.__name__, exc, _SHARED_STORE_RETRY_SECONDS,
            )
            if store is not None:
                # Built but not usable: it already holds a Chroma runtime, and
                # dropping the reference would leak it — in the very function
                # that exists to stop that.
                try:
                    store.close()
                except Exception:  # noqa: BLE001 — best effort on a failed store
                    pass
            _SHARED_STORE_FAILED_AT[key] = time.time()
            return None
        _SHARED_STORE_FAILED_AT.pop(key, None)
        _SHARED_VECTOR_STORES[key] = store
        logger.info("shared VectorStore initialized at %s", store.persist_path)
        return store
