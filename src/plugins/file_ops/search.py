"""The semantic index, and the thin seam to the index-free text search.

Glob and grep do NOT live here any more: they delegate to ``textsearch``,
which walks the file system on demand. What remains in this module is the
semantic index, and its one consumer,
:meth:`FileSearchEngine.semantic_search`, which needs a corpus to compare
against.

The split has a measured reason. ``search_files`` used to await a full index
build before answering: with the coder configuration (four allowed roots, the
last of them the repository itself, 152.664 files / 127 GB) one call had not
returned after 150 seconds, while the same glob takes under a second when
nobody indexes first. A question about six paths does not need every file in
the tree read.

Layers: index_records.py (pure: stamps, digests, progress); search_base.py
(config, owner, pass lock, sandbox, stop); on it index_pass.py (one pass and
its state), index_driver.py (when passes run), search_queries.py (the three
searches). This module composes ``FileSearchEngine``.
"""

from __future__ import annotations

from .search_queries import SearchQueries


class FileSearchEngine(SearchQueries):
    """Fast file search with background indexing."""
