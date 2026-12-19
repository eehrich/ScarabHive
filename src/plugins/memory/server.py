"""Memory Plugin - Tool Server Implementation

Provides persistent memory storage and retrieval for agent conversations.
Uses ChromaDB for semantic vector search and JSON for metadata.

Key features:
- Simple design: 1 tool (memory) with multi-mode detection (store/recall/search/list/delete)
- ChromaDB integration for semantic search
- JSON file persistence for metadata (access counts, timestamps, importance)
- System prompt injection hook (auto-inject memory titles before LLM calls)
- Web UI for viewing and managing memories"""


from .hooks import MemoryHooks


class MemoryServer(MemoryHooks):
    """Memory Management Server with ChromaDB vector search.
    
    Implements:
    - tool: 'memory' with operations (store/recall/search/list/delete)
    - Hook: inject_memory_context (pre_llm_call)
    - Storage: ChromaDB (vectors) + JSON (metadata)"""
