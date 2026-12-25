"""Helpers without a home of their own. The names re-exported here are resolved at their first use (PEP 562), so that
``agent_system.utils.id`` and the like do not import the vector store."""
from __future__ import annotations

from .lazy_exports import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, {
    "atomic_write_text": "io",
    "VectorStore": "vector_store",
    "VectorStoreError": "vector_store",
    "get_vector_backend": "vector_store",
    "get_available_onnx_providers": "vector_store",
    "create_vector_store": "vector_store",
})
