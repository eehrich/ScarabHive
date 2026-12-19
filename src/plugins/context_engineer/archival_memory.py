"""Archival Memory - Full conversation history storage with search.

This module provides archival storage for conversation messages that have
been paged out of the active context. It supports both simple text search
and optional semantic search via VectorStore (ChromaDB/sqlite-vec).

Key features:
- SQLite-based persistent storage
- Message summarization before archiving
- Semantic search via VectorStore (ChromaDB or sqlite-vec backend)
- Session-scoped archives

Layers: archival_records.py (records, pure helpers); archival_base.py (database,
vector store, summary, close); on it archival_writes.py, archival_search.py,
archival_reads.py.
"""

from __future__ import annotations

from .archival_reads import ArchivalReads
from .archival_search import ArchivalSearch
from .archival_writes import ArchivalWrites


class ArchivalMemory(ArchivalWrites, ArchivalSearch, ArchivalReads):
    """Archival storage for paged-out conversation messages.
    
    When messages are paged out of the active context, they are stored here
    with a summary. The LLM can search this archive to recall past conversations
    and decisions.
    
    Supports two search modes:
    - Text search: Simple substring/keyword matching via SQLite FTS5
    - Semantic search: Vector similarity search via VectorStore (optional)
    
    Usage:
        archive = ArchivalMemory(storage_path)
        
        # Store a message
        archive.store(message, summary="User asked about Python optimization")
        
        # Search for relevant messages
        results = archive.search("optimization", limit=5)
        
        # Get all messages for context reconstruction
        messages = archive.get_session_messages(session_id)
    """
