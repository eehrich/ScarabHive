"""What every memory part shares: collections on disk and their cache, memory ids and keywords, the vector store."""

import asyncio
import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional

from agent_system.core.session_ids import is_session_id
from agent_system.paths import data_path
from agent_system.tools.hook_tool_server import SchemaBasedHookToolServer
from agent_system.utils.io import atomic_write_json
from agent_system.utils.params import as_bool
from agent_system.utils.vector_store import VectorStore

from .models import ChromaDBError, Memory, MemoryCollection, StorageError, highest_number

if TYPE_CHECKING:
    from agent_system.config import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


class MemoryBase(SchemaBasedHookToolServer):
    """What every memory part shares: collections on disk and their cache, memory ids and keywords, the vector store."""

    def __init__(
        self,
        name: str,
        system_config: "AgentSystemConfig",
        server_config: "ToolServerConfig"
    ):
        super().__init__(name, system_config, server_config)

        # Storage paths (use config if available, otherwise default)
        config_storage = getattr(server_config, 'storage_path', None)
        if config_storage:
            self.storage_path = Path(config_storage)
        else:
            self.storage_path = data_path("memories")
        
        self.vector_store_path = self.storage_path / "vectors"

        # Create directories
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.vector_store_path.mkdir(parents=True, exist_ok=True)

        # Initialize vector store
        self._vector_store: Optional[VectorStore] = VectorStore(persist_path=str(self.vector_store_path))

        # In-memory cache for metadata (session_id -> MemoryCollection)
        # Limited to prevent memory leaks
        self._collections_cache: Dict[str, MemoryCollection] = {}
        # One save at a time per session (_save_collection); a lock per session id ever saved.
        self._save_locks: Dict[str, asyncio.Lock] = {}
        self._cache_access_times: Dict[str, float] = {}  # session_id -> last_access_time
        self._max_cache_size = 100  # Maximum cached collections
        self._cache_ttl = 1800.0  # 30 minutes TTL

        # Memory ID counters per session (session_id -> int)
        self._memory_counters: Dict[str, int] = {}

        # Behavioral config from schema.yaml (defaults mirror schema). Previously
        # these were dead config — the inject hook hardcoded values and the
        # per-session cap was never enforced (unbounded growth).
        self.max_memories = int(getattr(server_config, 'max_memories', None) or 10)
        _cap = getattr(server_config, 'max_memories_per_session', None)
        self.max_memories_per_session = 5000 if _cap is None else int(_cap)  # 0: no cap
        self.search_n_results = int(getattr(server_config, 'search_n_results', None) or 5)
        _semantic = getattr(server_config, 'use_semantic_injection', None)
        self.use_semantic_injection = True if _semantic is None else as_bool(_semantic)
        _auto_kw = getattr(server_config, 'auto_extract_keywords', None)
        self.auto_extract_keywords = True if _auto_kw is None else as_bool(_auto_kw)

        logger.info(
            f"MemoryServer initialized with storage_path={self.storage_path}, "
            f"max_memories={self.max_memories}, "
            f"max_memories_per_session={self.max_memories_per_session}, "
            f"use_semantic_injection={self.use_semantic_injection}"
        )

    def remove_sessions(self, session_ids: list[str]) -> int:
        """Delete the memories of sessions whose user was deleted (agent_system/services/user_data.py): the
        vector collection, which holds each memory's text, and the metadata file of each. The sessions that had
        memories. One whose vectors cannot be deleted raises after the rest: the app tries again at its next start."""
        removed = 0
        failed: list[str] = []
        for session_id in session_ids:
            try:
                path = self._get_metadata_path(session_id)
            except StorageError:
                continue
            self._collections_cache.pop(session_id, None)
            self._cache_access_times.pop(session_id, None)
            self._memory_counters.pop(session_id, None)
            if not self.vector_store.delete_collection(self._get_collection_name(session_id)):
                failed.append(session_id)
                continue
            if path.exists():
                path.unlink(missing_ok=True)
                removed += 1
        if failed:
            raise StorageError(f"the memories of {len(failed)} sessions were not deleted; tried again at the next start")
        return removed

    def export_sessions(self, session_ids: list[str]) -> dict[str, bytes]:
        """The memories of these sessions as they are stored (the metadata file holds each memory's text),
        by file name -- for a user's export (agent_system/services/user_data.py)."""
        found: dict[str, bytes] = {}
        for session_id in session_ids:
            try:
                path = self._get_metadata_path(session_id)
            except StorageError:
                continue
            if path.is_file():
                found[path.name] = path.read_bytes()
        return found

    def _get_collection_name(self, session_id: str) -> str:
        """Get collection name for session"""
        # Sanitize session_id for collection name
        return f"session_{session_id.replace('-', '_')}"

    async def _generate_memory_id(self, session_id: str) -> str:
        """
        Generate unique memory ID for session using counter.

        Format: mem_001, mem_002, etc.

        Args:
            session_id: Session identifier

        Returns:
            Memory ID (e.g., "mem_042")
        """
        # Initialize counter from existing memories if not set
        if session_id not in self._memory_counters:
            # Check if we have existing memories in cache or storage
            try:
                collection = self._collections_cache.get(session_id)
                if not collection:
                    # Try to load from storage (async)
                    collection = await self._load_collection(session_id)

                if collection and (collection.memories or collection.last_number):
                    # Find highest memory number, also of memories deleted since
                    max_num = collection.last_number
                    for memory_id in collection.memories.keys():
                        if memory_id.startswith("mem_"):
                            try:
                                num = int(memory_id.split("_")[1])
                                max_num = max(max_num, num)
                            except (IndexError, ValueError):
                                pass
                    # setdefault: another store may have counted on while this one waited for the file
                    self._memory_counters.setdefault(session_id, max_num)
                else:
                    self._memory_counters.setdefault(session_id, 0)
            except Exception:
                self._memory_counters.setdefault(session_id, 0)

        # Increment counter
        counter = self._memory_counters.get(session_id, 0)
        counter += 1
        self._memory_counters[session_id] = counter

        return f"mem_{counter:03d}"

    def _extract_keywords(self, text: str, max_keywords: int = 10) -> List[str]:
        """
        Extract keywords from text using language-agnostic statistical approach.

        Strategy:
        1. Extract all words (Unicode-aware for multilingual support)
        2. Calculate TF (term frequency) for each word
        3. Filter very common words using document frequency heuristic
        4. For short texts, use word length as additional signal

        Args:
            text: Text to extract keywords from
            max_keywords: Maximum number of keywords to extract

        Returns:
            List of keywords (lowercased, unique)
        """
        from collections import Counter

        # Split into sentences for document frequency calculation
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return []

        # Extract words (Unicode-aware for any language)
        all_words = re.findall(r'\b\w{3,}\b', text.lower(), re.UNICODE)

        if not all_words:
            return []

        # Calculate word frequency
        word_counts = Counter(all_words)
        total_words = len(all_words)

        # Calculate document frequency (how many sentences contain each word)
        word_doc_freq = {}
        for word in word_counts.keys():
            word_doc_freq[word] = sum(1 for s in sentences if word in s.lower())

        # Score each word based on:
        # - Term frequency (how often it appears)
        # - Document frequency (avoid words in every sentence - likely stopwords)
        # - Word length (longer words are usually more meaningful)
        scored_keywords = []
        for word, count in word_counts.items():
            tf = count / total_words
            df_ratio = word_doc_freq[word] / len(sentences)

            # Skip words that appear in all or most sentences (>= 80% = likely stopwords)
            # For single sentence texts, skip words appearing more than 3 times
            if len(sentences) == 1:
                if count > 3:
                    continue
            else:
                if df_ratio >= 0.8:
                    continue

            # Calculate score: TF * inverse DF * length bonus
            # Longer words get slight preference (max 1.5x bonus for 10+ char words)
            length_bonus = min(1.5, 1.0 + len(word) / 20)
            score = tf * (1 - df_ratio) * length_bonus

            scored_keywords.append((word, score))

        # Sort by score and return top N
        scored_keywords.sort(key=lambda x: x[1], reverse=True)
        return [word for word, _ in scored_keywords[:max_keywords]]

    # Storage methods will be added in next task
    # Tool implementation will be added in next task
    # Hook implementation will be added in next task

    # =========================================================================
    # Storage Layer (ChromaDB + JSON hybrid)
    # =========================================================================

    def _get_metadata_path(self, session_id: str) -> Path:
        """Get path to JSON metadata file for session.

        The id names a file: anything but letters, digits, ``_`` and ``-`` is
        refused here, for every caller (the tool's session_id fallback and the
        hook did not check it).
        """
        if not is_session_id(session_id):
            raise StorageError(f"invalid session id for memory storage: {session_id!r}")
        return self.storage_path / f"{session_id}.json"

    def has_memories(self, session_id: str) -> bool:
        """Whether ``session_id`` holds a memory, as ``_load_collection`` would answer: from the cache where it has the
        session, else from its file -- per session, not per user. The file read is not cached: asking is not using."""
        collection = self._collections_cache.get(session_id)
        if collection is not None:
            return bool(collection.memories)
        if not is_session_id(session_id):  # the id names a file
            return False
        path = self._get_metadata_path(session_id)
        if not path.exists():
            return False
        with open(path, "r", encoding="utf-8") as f:
            return bool(json.load(f).get("memories"))

    def _load_collection_sync(self, session_id: str) -> MemoryCollection:
        """Load memory collection from JSON - sync version for thread pool."""
        metadata_path = self._get_metadata_path(session_id)

        if not metadata_path.exists():
            return MemoryCollection(session_id=session_id)

        with open(metadata_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        return MemoryCollection(**data)

    async def _load_collection(self, session_id: str) -> MemoryCollection:
        """Load memory collection from JSON metadata file"""
        import time as _time
        
        # Check cache first
        if session_id in self._collections_cache:
            self._cache_access_times[session_id] = _time.time()
            return self._collections_cache[session_id]

        metadata_path = self._get_metadata_path(session_id)

        if not metadata_path.exists():
            # Create new collection
            collection = MemoryCollection(session_id=session_id)
            self._add_to_cache(session_id, collection)
            return collection

        try:
            # Run sync file I/O in thread pool
            collection = await asyncio.to_thread(self._load_collection_sync, session_id)
            cached = self._collections_cache.get(session_id)
            if cached is not None:  # another call loaded it meanwhile: its copy is the one changes go to
                return cached
            self._add_to_cache(session_id, collection)
            return collection

        except Exception as e:
            logger.error(f"Failed to load collection {session_id}: {e}")
            raise StorageError(f"Failed to load memories: {e}")

    def _add_to_cache(self, session_id: str, collection: MemoryCollection) -> None:
        """Add collection to cache with LRU eviction."""
        import time as _time
        
        # Evict old entries if at capacity
        self._cleanup_cache()
        
        self._collections_cache[session_id] = collection
        self._cache_access_times[session_id] = _time.time()

    def _cleanup_cache(self) -> None:
        """Clean up old cache entries using TTL and LRU."""
        import time as _time
        now = _time.time()
        
        # Remove expired entries (older than TTL)
        expired = [
            sid for sid, ts in self._cache_access_times.items()
            if now - ts > self._cache_ttl
        ]
        for sid in expired:
            self._collections_cache.pop(sid, None)
            self._cache_access_times.pop(sid, None)
            # the counter stays: a store still under way may hold a number the file does not have yet
        
        if expired:
            logger.debug(f"MemoryServer: Cleaned up {len(expired)} expired cache entries")
        
        # LRU eviction if still over limit
        while len(self._collections_cache) >= self._max_cache_size:
            if not self._cache_access_times:
                break
            # Find least recently used
            oldest = min(self._cache_access_times, key=self._cache_access_times.get)  # type: ignore[arg-type]
            self._collections_cache.pop(oldest, None)
            self._cache_access_times.pop(oldest, None)
            logger.debug(f"MemoryServer: Evicted cache entry {oldest} (LRU)")

    def _save_collection_sync(self, collection: MemoryCollection, data: Optional[dict] = None) -> None:
        """Save memory collection to JSON - sync version for thread pool.

        Atomic (temp file, then replace): parallel tool calls of one turn save
        the same session from two threads, and an open('w') of each truncated
        the other's file mid-write -- invalid JSON, and every later load failed.
        ``data`` is the snapshot taken on the event loop; dumping the model in
        the thread raced the loop's changes to the collection.
        """
        metadata_path = self._get_metadata_path(collection.session_id)
        atomic_write_json(metadata_path, collection.model_dump(mode="json") if data is None else data)

    async def _save_collection(self, collection: MemoryCollection):
        """Save memory collection to JSON metadata file"""
        import time as _time
        
        try:
            # Update timestamp and count
            collection.updated_at = datetime.now(UTC)
            collection.total_memories = len(collection.memories)
            collection.last_number = highest_number(collection.last_number, collection.memories)

            # One save of a session at a time, its snapshot taken on the loop
            # INSIDE the lock: the write that lands last then also holds the
            # latest state (two parallel stores each saved, and the earlier
            # snapshot could land last and drop the other's memory).
            lock = self._save_locks.setdefault(collection.session_id, asyncio.Lock())
            async with lock:
                snapshot = collection.model_dump(mode="json")
                await asyncio.to_thread(self._save_collection_sync, collection, snapshot)

            # Update cache with access time
            self._collections_cache[collection.session_id] = collection
            self._cache_access_times[collection.session_id] = _time.time()

            logger.debug(f"Saved collection {collection.session_id} with {collection.total_memories} memories")

        except Exception as e:
            logger.error(f"Failed to save collection {collection.session_id}: {e}")
            raise StorageError(f"Failed to save memories: {e}")

    async def _store_memory_in_chroma(
        self,
        session_id: str,
        memory: Memory
    ):
        """Store memory content in vector store for semantic search"""
        try:
            collection_name = self._get_collection_name(session_id)

            # Store in vector store with metadata (run sync call in thread pool)
            await asyncio.to_thread(
                self.vector_store.add,
                collection=collection_name,
                ids=[memory.memory_id],
                documents=[memory.content],
                metadatas=[{
                    "title": memory.title,
                    "keywords": ",".join(memory.keywords),
                    "importance": str(memory.importance),
                    "created_at": memory.created_at.isoformat(),
                    "tags": ",".join(memory.tags)
                }]
            )

            logger.debug(f"Stored memory {memory.memory_id} in vector store")

        except Exception as e:
            logger.error(f"Failed to store memory in vector store: {e}")
            raise ChromaDBError(f"Vector store storage failed: {e}")

    async def _delete_memory_from_chroma(
        self,
        session_id: str,
        memory_id: str
    ):
        """Delete memory from vector store"""
        try:
            collection_name = self._get_collection_name(session_id)
            # Run sync call in thread pool
            await asyncio.to_thread(
                self.vector_store.delete,
                collection=collection_name,
                ids=[memory_id]
            )
            logger.debug(f"Deleted memory {memory_id} from vector store")
        except Exception as e:
            logger.error(f"Failed to delete memory from vector store: {e}")
            # Don't raise - non-critical if vector store delete fails

    # =========================================================================
    # Memory Operations (Tool Implementation)
    # =========================================================================

    async def stop_plugin(self) -> None:
        """Release the vector store -- the framework's one teardown hook (capabilities.stop_plugin),
        reached through the hybrid plugin. Left open, every server that goes (a plugin reload, a test)
        keeps its chroma client with the store's files and its runtime's threads."""
        store, self._vector_store = self._vector_store, None
        if store is not None:
            await asyncio.to_thread(store.close)

    @property
    def vector_store(self) -> VectorStore:
        """The store; opened afresh after stop_plugin closed it -- a plugin stopped at shutdown stays
        startable (PluginToolRegistry.shutdown_all)."""
        if self._vector_store is None:
            self._vector_store = VectorStore(persist_path=str(self.vector_store_path))
        return self._vector_store

    @vector_store.setter
    def vector_store(self, store: VectorStore) -> None:
        self._vector_store = store
