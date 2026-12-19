"""OKF tool server — tools + consumer hook for the Open Knowledge Format.

Thin IO/dispatch layer over :mod:`plugins.okf.core` (which owns the format).
The server adds: a sandboxed filesystem (reuses the file_ops ``allowed_directories``
pattern), bundle loading from disk, the tool surface, and the opt-in
``pre_llm_call`` consumer hook that folds a bundle into agent context
(graph-anchored + lexical retrieval).

Retrieval note: ``okf_search`` and the hook rank concepts by a lexical relevance
score today. Embedding/semantic retrieval is a documented seam (``_rank_lexical``
is the single ranking entry point) — deliberately NOT a rushed second ChromaDB
consumer (file_ops disables its own semantic search to avoid ChromaDB conflicts)."""

from __future__ import annotations

from .hooks import OkfHook
from .tools_read import ReadTools
from .tools_write import WriteTools


class OkfServer(ReadTools, WriteTools, OkfHook):
    """Sandboxed read/write/validate/graph/search over OKF bundles, plus a
    context-injection hook."""
