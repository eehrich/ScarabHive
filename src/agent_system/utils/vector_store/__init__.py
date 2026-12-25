"""Search by meaning: one API over ChromaDB and, where that does not run, sqlite-vec.

    store = VectorStore(persist_path="data/cache/my_vectors")
    store.add("collection", ids=["doc1"], documents=["Hello world"])
    results = store.query("collection", query_text="Hi there", n_results=5)
    store.delete("collection", ids=["doc1"])

- ``embeddings``: the embedding model of the process and the helpers that embed without a store
- ``base``: which backend runs (`get_vector_backend`), the backend contract, `VectorStoreError`
- ``chroma``, ``sqlite_vec``: the two backends
- ``store``: `VectorStore`, which hands every operation to one of the two
"""

from .base import VectorStoreError, chroma_holds, get_vector_backend
from .embeddings import (  # noqa: F401 - _load_embedding_model: imported from here outside this repository
    EMBEDDING_DIM,
    _load_embedding_model,
    compute_embedding,
    compute_embeddings,
    cosine_similarity,
    get_available_onnx_providers,
    get_embedding_model,
    texts_are_duplicate,
)
from .store import VectorStore, create_vector_store

__all__ = [
    "EMBEDDING_DIM",
    "VectorStore",
    "VectorStoreError",
    "chroma_holds",
    "compute_embedding",
    "compute_embeddings",
    "cosine_similarity",
    "create_vector_store",
    "get_available_onnx_providers",
    "get_embedding_model",
    "get_vector_backend",
    "texts_are_duplicate",
]
