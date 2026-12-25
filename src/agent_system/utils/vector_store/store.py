"""`VectorStore`: one API over the two vector backends, safe to call from any thread.

The store holds what is the same whichever backend runs (the path, its lock, closing) and hands every operation to
`ChromaBackend` or `SqliteVecBackend`.
"""

import functools
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .base import VectorBackend, get_vector_backend
from .chroma import ChromaBackend, _acquire_access, _release_access
from .sqlite_vec import SqliteVecBackend

logger = logging.getLogger(__name__)


def _synchronized(method):
    """One operation at a time per path (VectorStore._lock).

    A closed store refuses: the client an operation would open then is one that nobody closes again. Such a call was
    bound before the close, by an owner that is stopping (``to_thread(owner.store.add, ...)``).
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            if self._released:
                raise RuntimeError(
                    f"VectorStore at {self.persist_path} is closed; "
                    f"{method.__name__}() needs a new one"
                )
            return method(self, *args, **kwargs)
    return wrapper


class VectorStore:
    """The vector store in the folder ``persist_path``, on the backend `get_vector_backend` names.

        store = VectorStore("data/cache/vectors")
        store.add("docs", ids=["1"], documents=["Hello world"])
        results = store.query("docs", "Hi there", n_results=5)

    A collection that does not exist reads as empty; whatever fails raises.
    """
    
    def __init__(self, persist_path: Union[str, Path]):
        self.persist_path = Path(persist_path)
        self.persist_path.mkdir(parents=True, exist_ok=True)

        backend = get_vector_backend()

        # Shared with every other VectorStore of this process on the same folder, whichever backend runs.
        self._access, self._access_key = _acquire_access(self.persist_path)
        self._released = False
        self._backend: VectorBackend
        if backend == "chromadb":
            self._backend = ChromaBackend(self.persist_path, self._access)
        else:
            self._backend = SqliteVecBackend(self.persist_path)

        # Callers reach the store through asyncio.to_thread: without a lock two threads use the one sqlite connection,
        # or chroma's handles, at once. Reentrant, for operations that call others. The path's and not the instance's:
        # an instance that replaces the shared client must not do it under another one's running query.
        self._lock = self._access.lock

        logger.info(f"VectorStore initialized: path={persist_path}, backend={backend}")
    
    def close(self) -> None:
        """Close connections and release resources; a second close does nothing."""
        with self._lock:  # not @_synchronized: that refuses a closed store
            if self._released:
                return
            self._backend.close()
            self._released = True
            if _release_access(self._access, self._access_key):
                self._access.close_client()
        logger.debug("VectorStore closed")

    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
    
    @property
    def backend(self) -> str:
        """"chromadb" or "sqlite-vec"."""
        return self._backend.name
    
    # ===== Public API =====
    
    @_synchronized
    def add(
        self,
        collection: str,
        ids: List[str],
        documents: Optional[List[str]] = None,
        embeddings: Optional[List[List[float]]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        """Add documents to a collection, replacing those whose id it already holds.

        Args:
            ids: One per document
            documents: The texts, embedded here unless ``embeddings`` brings their vectors
            embeddings: Vectors computed before, see `compute_embeddings`
            metadatas: One dict per document
        """
        self._backend.add(collection, ids, documents, embeddings, metadatas)
    
    @_synchronized
    def query(
        self,
        collection: str,
        query_text: Optional[str] = None,
        query_embedding: Optional[List[float]] = None,
        n_results: int = 10,
        where: Optional[Dict[str, Any]] = None,
        include: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """The entries nearest to a text or a vector, the nearest first.

        Args:
            query_text: Embedded here; or
            query_embedding: the query's vector
            n_results: At most as many; sqlite-vec knows no more than 4096
            where: Metadata filter: ``{key: value}``, or ``{"$and": [...]}`` of several. ChromaDB takes
                its other operators too; sqlite-vec raises on them
            include: What to include in results (ChromaDB only)

        Returns:
            ``ids``, ``distances`` (cosine), ``documents`` and ``metadatas``, each a list with one list per query: this
            one's is the first
        """
        return self._backend.query(collection, query_text, query_embedding, n_results, where, include)
    
    @_synchronized
    def delete(
        self,
        collection: str,
        ids: Optional[List[str]] = None,
        where: Optional[Dict[str, Any]] = None
    ) -> None:
        """Delete documents by their ids, or by a metadata filter as in ``query``; with both given, both must hold."""
        self._backend.delete(collection, ids, where)
    
    @_synchronized
    def get_or_create_collection(self, name: str) -> Any:
        """Make sure the collection is there. Its handle with ChromaDB, None with sqlite-vec."""
        return self._backend.get_or_create_collection(name)
    
    @_synchronized
    def refresh_collection(self, name: str) -> Any:
        """Drop the cached handle for *name* and fetch it again.

        Each VectorStore caches its own: once another one has dropped and recreated the collection (a full rebuild),
        every call through the old handle fails, until this.
        """
        return self._backend.refresh_collection(name)

    @_synchronized
    def list_ids(self, collection: str) -> List[str]:
        """All ids of a collection; of one that does not exist, none."""
        return self._backend.list_ids(collection)

    @_synchronized
    def list_entries(self, collection: str) -> List[Dict[str, Any]]:
        """One dict per entry with its ``id`` and its ``metadata`` (empty when none was stored): what an index needs to
        see which entries are still current. Of a collection that does not exist, none."""
        return self._backend.list_entries(collection)

    @_synchronized
    def count(self, collection: str) -> int:
        """The number of documents in a collection."""
        return self._backend.count(collection)
    
    @_synchronized
    def delete_collection(self, name: str) -> bool:
        """Delete an entire collection; whether it is gone, as one that never was is. A failure is logged, not raised."""
        try:
            self._backend.delete_collection(name)
        except Exception as e:  # whatever it is, the collection is still there
            logger.warning("Vector collection %s could not be deleted: %s", name, e)
            return False
        return True
    
    @_synchronized
    def reset(self) -> None:
        """Reset/clear all data (for testing)."""
        self._backend.reset()


def create_vector_store(persist_path: Union[str, Path]) -> VectorStore:
    """``VectorStore(persist_path)``, under a name plugins import."""
    return VectorStore(persist_path)
