"""The ChromaDB backend of `VectorStore`, and the cross-process guards a chroma store needs.

A store on disk is shared by every `VectorStore` of this process on the same path (one client, `_ChromaAccess`) and by
every process that opens it (the locks and the write counter below). `ChromaBackend` is one instance's part: its
collection handles and the operations.
"""

import contextlib
import logging
import platform
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from filelock import FileLock, Timeout

from .base import VectorBackend
from .embeddings import compute_embedding, compute_embeddings, get_available_onnx_providers

logger = logging.getLogger(__name__)

#: Held while a process opens a store and while it gets or creates a collection: both write chroma's schema, and of
#: several processes that do it at once all but one fail with "table ... already exists". Writes have their own lock.
_CHROMA_INIT_LOCK = ".agent_system_init.lock"
#: Long: a first open after an upgrade of chroma migrates the whole store.
_CHROMA_INIT_TIMEOUT = 600.0
#: Held for every write, across processes; the counter beside it says how many writes the store has seen, and a process
#: whose view is older reopens the store before it writes. Each process keeps a collection's vector index in memory and
#: saves it as complete: written on a view without the others' documents, those are counted and never found again. The
#: lock alone makes that worse, as each writer in line saves its stale view over the one before. At the sizes of a unit
#: test the race does not happen; scripts/measure_vector_store_processes.py measures it.
_CHROMA_WRITE_LOCK = ".agent_system_write.lock"
_CHROMA_GENERATION = ".agent_system_generation"
_CHROMA_WRITE_TIMEOUT = 600.0
#: A query takes the write lock too, where its view is older than the counter or the collection's index is not loaded
#: yet, and loads under it: an open store never hears of another process's writes, and a load beside another process's
#: save may read half a file. This long a query waits for the writers; then it answers from the view it has. Counts and
#: listings come from SQLite, always as it is now.
_CHROMA_READ_PATIENCE = 5.0


class _ChromaAccess:
    """What this process holds for one store path, shared by every VectorStore on it.

    chromadb keeps one System per directory and stops it only when the last client on it closes: with a client per
    instance, one that reopens the store gets the same stale view back while another instance holds it. So the client,
    the write counter it has seen and the lock are the path's, and ``epoch`` tells each instance to drop the collection
    handles that came from a replaced client.
    """

    # Whether a chromadb without Client.close() has been reported.
    _close_unsupported_warned: bool = False

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.client: Any = None
        self.seen_generation: Optional[int] = None
        self.epoch = 0
        self.users = 0
        #: The collections whose vector index this client loaded while nobody wrote.
        self.loaded: Set[str] = set()

    def close_client(self) -> None:
        """Stop the path's chroma client, for every instance on it; the next access opens a new one."""
        self.epoch += 1
        self.loaded.clear()
        if self.client is not None:
            # Dropping the reference is not enough: chromadb keeps every System in a registry of its own, each with a
            # runtime of its own threads and descriptors. Where every session has its own path, the dropped ones pile
            # up to the process's descriptor limit.
            close = getattr(self.client, "close", None)
            if close is None:
                # chromadb < 1.5: the leak cannot be avoided there, so it is said once and not at every cleanup.
                if not _ChromaAccess._close_unsupported_warned:
                    _ChromaAccess._close_unsupported_warned = True
                    logger.warning(
                        "This chromadb version has no Client.close(); every "
                        "VectorStore leaks its tokio runtime (~6 file "
                        "descriptors, ~5 threads). Upgrade to chromadb >= 1.5 "
                        "on any host that opens one store per session."
                    )
            else:
                try:
                    close()
                except Exception as exc:  # cleanup must not raise
                    logger.warning(
                        "ChromaDB client close failed (%s) — its tokio runtime "
                        "stays alive and keeps leaking file descriptors",
                        exc.__class__.__name__,
                    )
            self.client = None
        self.seen_generation = None


_CHROMA_ACCESS: Dict[str, _ChromaAccess] = {}
_CHROMA_ACCESS_GUARD = threading.Lock()


def _acquire_access(persist_path: Path) -> tuple:
    """The access for this path, with one more user on it; and its registry key."""
    key = str(persist_path.resolve())
    with _CHROMA_ACCESS_GUARD:
        access = _CHROMA_ACCESS.get(key)
        if access is None:
            access = _CHROMA_ACCESS[key] = _ChromaAccess()
        access.users += 1
    return access, key


def _release_access(access: _ChromaAccess, key: str) -> bool:
    """One user less on the path's access; True when it was the last, which also leaves the registry."""
    with _CHROMA_ACCESS_GUARD:
        access.users -= 1
        last = access.users == 0
        if last:
            _CHROMA_ACCESS.pop(key, None)
    return last


class ChromaBackend(VectorBackend):
    """A chroma store at one path, through the path's shared client (`_ChromaAccess`).

    Every write runs under `_write` (_CHROMA_WRITE_LOCK), every query under `_on_current_vectors`
    (_CHROMA_READ_PATIENCE), opening the store and making a collection under `_init_lock` (_CHROMA_INIT_LOCK).
    """

    name = "chromadb"

    def __init__(self, persist_path: Path, access: _ChromaAccess) -> None:
        self.persist_path = persist_path
        self._access = access
        # This instance's handles, valid as long as the client they came from (epoch).
        self._collections: Dict[str, Any] = {}
        self._epoch = access.epoch
        #: The write counter these handles were fetched at: a collection made anew since is another one.
        self._handles_generation: Optional[int] = None
        self._embedding_fn = None

    def close(self) -> None:
        """Drop this instance's collection handles; the client is the path's (_ChromaAccess.close_client)."""
        self._collections.clear()

    @property
    def _client(self) -> Any:
        return self._access.client

    @_client.setter
    def _client(self, client: Any) -> None:
        self._access.client = client

    @property
    def _seen_generation(self) -> Optional[int]:
        """The write counter as it stood when the shared client opened, or after this process's own last write."""
        return self._access.seen_generation

    @_seen_generation.setter
    def _seen_generation(self, value: Optional[int]) -> None:
        self._access.seen_generation = value

    def _close_client(self) -> None:
        """Drop this instance's handles and stop the path's chroma client, for every instance on it."""
        self._collections.clear()
        self._access.close_client()

    # ===== Operations =====

    def add(
        self,
        collection: str,
        ids: List[str],
        documents: Optional[List[str]],
        embeddings: Optional[List[List[float]]],
        metadatas: Optional[List[Dict[str, Any]]],
    ) -> None:
        """Embed the documents that come without vectors, then upsert them under the write lock."""
        if documents and not embeddings:
            # The same vectors as the collection's own function gives, faster (_OnnxMiniLM). Before the write lock: a
            # first use may wait minutes for another process to ready the model, and one that fails has written nothing
            # the other processes must reopen for.
            embeddings = compute_embeddings(documents)
        with self._write():
            self._upsert(collection, ids, documents, embeddings, metadatas)

    def query(
        self,
        collection: str,
        query_text: Optional[str],
        query_embedding: Optional[List[float]],
        n_results: int,
        where: Optional[Dict[str, Any]],
        include: Optional[List[str]]
    ) -> Dict[str, Any]:
        """The nearest entries, as a list of lists."""
        if query_text and not query_embedding:
            query_embedding = compute_embedding(query_text)  # as add embeds the documents: before the store's lock
        with self._on_current_vectors(collection):
            return self._query(collection, query_embedding, n_results, where, include)

    def _query(
        self,
        collection: str,
        query_embedding: Optional[List[float]],
        n_results: int,
        where: Optional[Dict[str, Any]],
        include: Optional[List[str]]
    ) -> Dict[str, Any]:
        """The query itself, on the view it finds."""
        coll = self._get_collection(collection)

        # chromadb warns when asked for more results than there are.
        count = coll.count()
        actual_n_results = min(n_results, max(1, count)) if count > 0 else n_results
        
        kwargs: Dict[str, Any] = {"n_results": actual_n_results}
        if query_embedding:
            kwargs["query_embeddings"] = [query_embedding]
        if where:
            kwargs["where"] = where
        if include:
            kwargs["include"] = include
        
        results = coll.query(**kwargs)
        
        # ChromaDB 0.6 answers with flat lists, 1.x with a list of lists.
        if results.get('ids'):
            if not isinstance(results['ids'][0], list):
                return {
                    "ids": [results.get("ids", [])],
                    "distances": [results.get("distances", [])],
                    "documents": [results.get("documents", [])],
                    "metadatas": [results.get("metadatas", [])],
                }
        
        return results

    def delete(
        self,
        collection: str,
        ids: Optional[List[str]],
        where: Optional[Dict[str, Any]],
    ) -> None:
        """Delete under the write lock."""
        with self._write():
            self._delete(collection, ids, where)

    def get_or_create_collection(self, name: str) -> Any:
        """The collection object."""
        return self._get_collection(name)

    def refresh_collection(self, name: str) -> Any:
        """Drop the cached handle for *name* and fetch it again (see VectorStore.refresh_collection)."""
        self._collections.pop(name, None)
        return self.get_or_create_collection(name)

    def list_ids(self, collection: str) -> List[str]:
        """All ids of the collection."""
        return list(self._get_collection(collection).get(include=[]).get("ids") or [])

    def list_entries(self, collection: str) -> List[Dict[str, Any]]:
        """All ids with their metadata, from chroma's ``get``."""
        got = self._get_collection(collection).get(include=["metadatas"])
        ids = list(got.get("ids") or [])
        metadatas = list(got.get("metadatas") or [])
        return [
            {"id": item_id,
             "metadata": dict(metadatas[i]) if i < len(metadatas) and metadatas[i] else {}}
            for i, item_id in enumerate(ids)
        ]

    def count(self, collection: str) -> int:
        """The number of documents in a collection."""
        coll = self._get_collection(collection)
        return coll.count()

    def delete_collection(self, name: str) -> None:
        """Delete an entire collection. Whether it exists is asked before the write, which would have every
        other process reopen the store."""
        from chromadb.errors import NotFoundError
        try:
            self._get_client().get_collection(name)
        except NotFoundError:
            return
        except Exception as error:  # one that cannot be read is there, and deleting it is the cure
            logger.debug("%s is there but does not open: %s", name, error)
        try:
            # chromadb's Python implementation (_get_client) deletes what it has loaded: the texts and the index of a
            # collection that this process has not read would stay on the disk.
            self._drop(name, load=platform.system() == "Windows")
        except Exception as error:
            # Windows deletes no file that somebody has open, and by then the texts are gone. The failed write has the
            # store opened anew; with no index loaded the collection goes and its files stay.
            logger.info("Deleting %s without its index files: %s", name, error)
            with contextlib.suppress(NotFoundError):
                self._drop(name, load=False)
        self._collections.pop(name, None)
        logger.info(f"Deleted ChromaDB collection: {name}")

    def _drop(self, name: str, *, load: bool) -> None:
        """One try at deleting a collection, with its index loaded first or not."""
        with self._write():
            client = self._get_client()
            if load:
                try:
                    client.get_collection(name).get(limit=1, include=["embeddings"])
                except Exception as error:
                    logger.debug("%s is deleted without its files: %s", name, error)
            client.delete_collection(name)

    def reset(self) -> None:
        """Reset/clear all data (for testing)."""
        with self._write():
            self._get_client().reset()
        self._collections.clear()
        logger.info("ChromaDB reset complete")

    # ===== Internals =====

    def _get_client(self):
        """The path's client, opened at its first use."""
        if self._client is None:
            import chromadb
            from chromadb.config import Settings

            with self._init_lock():
                # Read before the open: a write in between then costs one reopen too many at the next write, never one
                # too few.
                self._seen_generation = self._read_generation()
                if platform.system() == "Windows":  # get_vector_backend says why
                    settings = Settings(
                        anonymized_telemetry=False,
                        allow_reset=True,
                        chroma_api_impl="chromadb.api.segment.SegmentAPI",
                        persist_directory=str(self.persist_path),
                        is_persistent=True
                    )
                    self._client = chromadb.Client(settings)
                    logger.info(f"ChromaDB client initialized (SegmentAPI) at {self.persist_path}")
                else:
                    self._client = chromadb.PersistentClient(
                        path=str(self.persist_path),
                        settings=Settings(
                            anonymized_telemetry=False,
                            allow_reset=True
                        )
                    )
                    logger.info(f"ChromaDB client initialized at {self.persist_path}")
        return self._client

    def _init_lock(self) -> FileLock:
        """The cross-process lock for opening this store and making collections."""
        return FileLock(str(self.persist_path / _CHROMA_INIT_LOCK), timeout=_CHROMA_INIT_TIMEOUT)

    def _read_generation(self) -> int:
        """How many writes this store has seen. Unreadable counts as 0: that can cost a reopen, never skip one."""
        try:
            return int((self.persist_path / _CHROMA_GENERATION).read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return 0

    @contextlib.contextmanager
    def _on_current_vectors(self, collection: str):
        """One query: on a view with every write before it, its index loaded while no process saves it."""
        def current() -> bool:
            return self._client is not None and self._read_generation() == self._seen_generation

        if current() and collection in self._access.loaded:
            yield
            return
        lock = FileLock(str(self.persist_path / _CHROMA_WRITE_LOCK), timeout=_CHROMA_READ_PATIENCE)
        try:
            lock.acquire()
        except Timeout:
            logger.warning("ChromaDB at %s: other processes have been writing for %.0f s; this query answers "
                           "without what they wrote last", self.persist_path, _CHROMA_READ_PATIENCE)
            try:
                yield
            finally:
                self._let_go_of_index_files()
            return
        try:
            if not current():
                self._close_client()
            yield
            self._access.loaded.add(collection)
        finally:
            self._let_go_of_index_files()
            lock.release()

    def _let_go_of_index_files(self) -> None:
        """Close the index files a load or a write opened. chroma leaves them open, and on Windows no other process
        can delete the collection then; it opens them again itself for the next write (hint_use_collection)."""
        manager = getattr(getattr(self._client, "_server", None), "_manager", None)  # only the SegmentAPI has one
        for segment in list(getattr(manager, "_instances", {}).values()):
            close = getattr(segment, "close_persistent_index", None)
            if close is not None:
                close()

    @contextlib.contextmanager
    def _write(self):
        """One chroma write: alone across processes, on a view with every write before it."""
        with FileLock(str(self.persist_path / _CHROMA_WRITE_LOCK), timeout=_CHROMA_WRITE_TIMEOUT):
            current = self._read_generation()
            if self._client is not None and current != self._seen_generation:
                # Somebody wrote since this client opened: the write below opens the store as it is now.
                self._close_client()
            counter = self.persist_path / _CHROMA_GENERATION
            # Before the write as well, for a process killed in it, and once more after it, for whoever opened the store
            # meanwhile.
            counter.write_text(str(current + 1), encoding="utf-8")
            if self._handles_generation == current:
                self._handles_generation = current + 1
            try:
                try:
                    yield
                finally:
                    self._let_go_of_index_files()
            except BaseException:
                # Part of it may be in the store: every process must reopen, this one too.
                counter.write_text(str(current + 2), encoding="utf-8")
                self._seen_generation = None
                raise
            counter.write_text(str(current + 2), encoding="utf-8")
            self._seen_generation = current + 2
            if self._handles_generation == current + 1:
                self._handles_generation = current + 2  # the write was this instance's own
    
    def _get_embedding_fn(self):
        """The embedding function chromadb wants on every collection."""
        if self._embedding_fn is None:
            from chromadb.utils import embedding_functions
            
            providers = get_available_onnx_providers()
            self._embedding_fn = embedding_functions.ONNXMiniLM_L6_V2(
                preferred_providers=providers
            )
            logger.debug("ChromaDB embedding function created")
        return self._embedding_fn
    
    def _get_collection(self, name: str):
        """The collection's handle, created when missing."""
        generation = self._read_generation()  # before the fetch: too old costs one fetch more, never a stale handle
        if self._epoch != self._access.epoch or generation != self._handles_generation:
            # Another instance on this path replaced the client, or somebody wrote and may have made a collection anew.
            self._collections.clear()
            self._epoch = self._access.epoch
            self._handles_generation = generation
        if name not in self._collections:
            client = self._get_client()
            embedding_fn = self._get_embedding_fn()

            # Under the init lock: of two processes that both miss the get, the second one's create would raise.
            with self._init_lock():
                try:
                    self._collections[name] = client.get_collection(
                        name=name,
                        embedding_function=embedding_fn
                    )
                    logger.debug(f"Loaded ChromaDB collection: {name}")
                except Exception:
                    self._collections[name] = client.create_collection(
                        name=name,
                        metadata={"hnsw:space": "cosine"},
                        embedding_function=embedding_fn
                    )
                    logger.info(f"Created ChromaDB collection: {name}")
        
        return self._collections[name]
    
    def _upsert(
        self,
        collection: str,
        ids: List[str],
        documents: Optional[List[str]],
        embeddings: Optional[List[List[float]]],
        metadatas: Optional[List[Dict[str, Any]]]
    ) -> None:
        """Upsert in batches of the size chroma takes."""
        coll = self._get_collection(collection)
        kwargs: Dict[str, Any] = {"ids": ids}
        if documents:
            kwargs["documents"] = documents
        if embeddings:
            kwargs["embeddings"] = embeddings
        if metadatas:
            kwargs["metadatas"] = metadatas

        size = self._max_batch_size()
        if len(ids) <= size:
            coll.upsert(**kwargs)
            return
        for i in range(0, len(ids), size):
            coll.upsert(**{key: values[i:i + size] for key, values in kwargs.items()})

    def _max_batch_size(self) -> int:
        """How many records chroma takes in one call; more raise."""
        return max(1, int(self._get_client().get_max_batch_size()))

    def _delete(
        self,
        collection: str,
        ids: Optional[List[str]],
        where: Optional[Dict[str, Any]]
    ) -> None:
        """Delete in batches of the size chroma takes."""
        coll = self._get_collection(collection)
        
        if where:
            # As ids: a filter that matches more than one batch raises in chroma's delete.
            ids = coll.get(ids=ids or None, where=where, include=[])["ids"]
        if not ids:
            return
        size = self._max_batch_size()
        for i in range(0, len(ids), size):
            coll.delete(ids=ids[i:i + size])
