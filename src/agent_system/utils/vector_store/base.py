"""What a vector backend is, and which one this process uses."""

import importlib
import importlib.util
import logging
import platform
import sqlite3
from abc import ABC, abstractmethod
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# The answers of get_vector_backend and chromadb_imports
_VECTOR_BACKEND: Optional[str] = None
_CHROMADB_IMPORTS: Optional[bool] = None


def _loads(module: str) -> bool:
    """Whether *module* is installed and loads here. Finding it is not enough: one built for another
    Python, or whose DLL the system refuses, is found and fails at its first use."""
    try:
        importlib.import_module(module)
    except Exception as error:  # whatever its import runs
        if not (isinstance(error, ModuleNotFoundError) and error.name == module):
            logger.warning("%s is installed but does not load here: %s", module, error)
        return False
    return True


def chromadb_imports() -> bool:
    """Whether chromadb is installed and loads here (asked once per process)."""
    global _CHROMADB_IMPORTS
    if _CHROMADB_IMPORTS is None:
        _CHROMADB_IMPORTS = _loads("chromadb")
    return _CHROMADB_IMPORTS


def get_vector_backend() -> str:
    """The vector backend of this process: "chromadb" where it runs, else "sqlite-vec".

    On Windows chromadb's Rust bindings hang or crash (chromadb issue 5937), so it runs on its Python implementation
    (SegmentAPI) there. That one needs hnswlib, which chromadb does not install and which has no wheel for every Python.
    """
    global _VECTOR_BACKEND
    if _VECTOR_BACKEND is not None:
        return _VECTOR_BACKEND

    windows = platform.system() == "Windows"
    if chromadb_imports() and (not windows or _loads("hnswlib")):
        _VECTOR_BACKEND = "chromadb"
        logger.info("Vector backend: chromadb%s", " (SegmentAPI mode for Windows)" if windows else "")
        return _VECTOR_BACKEND

    if importlib.util.find_spec("sqlite_vec") is not None:
        _VECTOR_BACKEND = "sqlite-vec"
        missing = "hnswlib, which chromadb needs on Windows," if chromadb_imports() else "chromadb"
        logger.info("Vector backend: sqlite-vec (%s is not installed or does not load)", missing)
        return _VECTOR_BACKEND

    raise RuntimeError(
        "No vector backend available. Install one of:\n"
        "  pip install chromadb  (recommended)\n"
        "  pip install sqlite-vec sentence-transformers  (fallback: without chromadb,\n"
        "  the embedding model runs on sentence-transformers)"
    )


def chroma_holds(folder: Path, collection: str, metadata: Optional[Tuple[str, str]] = None) -> bool:
    """Whether the chroma store in *folder* has the collection -- with *metadata*, an entry of that key and value in it.

    Read from chroma's own file, for a process that does not run chromadb or has not opened the store. True when the
    file does not say: what may be there must not be reported as gone.
    """
    file = folder / "chroma.sqlite3"
    if not file.is_file():
        return False
    try:
        with closing(sqlite3.connect(f"{file.resolve().as_uri()}?mode=ro", uri=True)) as conn:
            if metadata is None:
                row = conn.execute("SELECT 1 FROM collections WHERE name = ? LIMIT 1", (collection,)).fetchone()
            else:
                row = conn.execute(
                    "SELECT 1 FROM embedding_metadata AS m JOIN embeddings AS e ON e.id = m.id"
                    " JOIN segments AS s ON s.id = e.segment_id JOIN collections AS c ON c.id = s.collection"
                    " WHERE c.name = ? AND m.key = ? AND m.string_value = ? LIMIT 1", (collection, *metadata)).fetchone()
    except sqlite3.Error as error:
        logger.warning("%s cannot be read (%s): %s may still be in it", file, error, collection)
        return True
    return row is not None


class VectorStoreError(Exception):
    """A request a backend cannot serve."""
    pass


class VectorBackend(ABC):
    """One engine behind `VectorStore`, for one persist path. The arguments: see the `VectorStore` methods.

    Called only under the path's lock (`_synchronized`), so never from two threads at once. The answers have one shape
    across backends: a query returns ChromaDB's list of lists, a missing collection lists as empty. Whatever fails
    raises: a caller must not take it for an empty or an emptied store (only `VectorStore.delete_collection` answers
    False instead).
    """

    #: The name `get_vector_backend` reports for this backend.
    name: str = ""

    @abstractmethod
    def add(
        self,
        collection: str,
        ids: List[str],
        documents: Optional[List[str]],
        embeddings: Optional[List[List[float]]],
        metadatas: Optional[List[Dict[str, Any]]],
    ) -> None:
        """Upsert *ids*, all or nothing; documents without vectors are embedded before the store is locked."""

    @abstractmethod
    def query(
        self,
        collection: str,
        query_text: Optional[str],
        query_embedding: Optional[List[float]],
        n_results: int,
        where: Optional[Dict[str, Any]],
        include: Optional[List[str]],
    ) -> Dict[str, Any]:
        """The nearest entries among those *where* matches; *include* only where the backend supports it."""

    @abstractmethod
    def delete(
        self,
        collection: str,
        ids: Optional[List[str]],
        where: Optional[Dict[str, Any]],
    ) -> None:
        """Remove *ids*, or what *where* matches, or with both the ids it matches."""

    @abstractmethod
    def get_or_create_collection(self, name: str) -> Any:
        """The collection's handle, created when missing; None where there is no handle."""

    def refresh_collection(self, name: str) -> Any:
        """Fetch *name* again: a backend that caches no handle has nothing to drop first."""
        return self.get_or_create_collection(name)

    @abstractmethod
    def list_ids(self, collection: str) -> List[str]:
        """Every id in the collection; empty when it does not exist."""

    @abstractmethod
    def list_entries(self, collection: str) -> List[Dict[str, Any]]:
        """Every id with its metadata; empty when the collection does not exist."""

    @abstractmethod
    def count(self, collection: str) -> int:
        """The number of entries in the collection."""

    @abstractmethod
    def delete_collection(self, name: str) -> None:
        """Drop the collection; one that does not exist is left at that."""

    @abstractmethod
    def reset(self) -> None:
        """Drop every collection of the store."""

    @abstractmethod
    def close(self) -> None:
        """Release what this instance holds; what the path shares is the store's to release."""
