"""The archive's database and vector store: opening, the summary written with each row, closing."""

from __future__ import annotations

import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any

from agent_system.utils.synchronized import synchronized

from .archival_records import ARCHIVAL_COLLECTION, _message_text

logger = logging.getLogger(__name__)


class ArchivalBase:
    """The archive's database and vector store: opening, the summary written with each row, closing."""

    def __init__(
        self,
        storage_path: Path,
        session_id: str | None = None,
        enable_semantic_search: bool = False,
        vector_store_path: Path | None = None,
        vector_store: Any | None = None,
    ):
        """Initialize archival memory.

        Args:
            storage_path: Path to SQLite database file
            session_id: Default session ID
            enable_semantic_search: Enable VectorStore semantic search
            vector_store_path: Path for VectorStore storage (if enabled and
                no store is injected). The store built from it belongs to
                this instance and is closed with it.
            vector_store: A VectorStore SHARED with other sessions. Every
                vector this instance writes carries its session_id, and
                every query filters on it, so one store serves all sessions
                — that is what keeps the process at one Chroma runtime
                instead of one per session. An injected store is never
                closed here; it belongs to whoever handed it in.
        """
        self.storage_path = storage_path
        self.session_id = session_id
        self.enable_semantic_search = enable_semantic_search
        self._db: sqlite3.Connection | None = None
        self._vector_store = None
        self._owns_vector_store = False
        self._vector_collection = ARCHIVAL_COLLECTION
        # Serializes connection access across event-loop + to_thread threads
        # (see synchronized). Reentrant for nested synchronized calls.
        self._lock = threading.RLock()

        self._init_db()

        if enable_semantic_search:
            if vector_store is not None:
                self._vector_store = vector_store
            else:
                self._init_vector_store(vector_store_path or storage_path.parent / "vectors")

    def _init_db(self) -> None:
        """Initialize SQLite database."""
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        
        self._db = sqlite3.connect(str(self.storage_path), check_same_thread=False)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS archived_messages (
                id TEXT PRIMARY KEY,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                summary TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                session_id TEXT NOT NULL,
                token_count INTEGER NOT NULL,
                metadata TEXT,
                tool_call_id TEXT,
                tool_name TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_archived_session 
            ON archived_messages(session_id)
        """)
        self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_archived_timestamp 
            ON archived_messages(timestamp)
        """)
        self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_archived_role 
            ON archived_messages(role)
        """)
        # Full-text search index
        self._db.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS archived_fts USING fts5(
                id, summary, content, session_id,
                content='archived_messages',
                content_rowid='rowid'
            )
        """)
        # Rows archived before the store knew its session_id are tagged "default",
        # and list/search/read query the real id: they were in the prompt's count
        # but out of the agent's reach. The file is per session, so every row is
        # this session's (as ToolResultStore._init_db re-tags). Looked for first:
        # an UPDATE takes the write lock even when it matches nothing, and this
        # runs on every open, on the event loop, behind any other writer.
        # archived_fts indexes session_id from the rows: rebuilt, or it no
        # longer matches its content table. A session named "default" writes
        # "default" itself: nothing to re-tag, and it would match on every open.
        if self.session_id not in (None, "", "default") and self._db.execute(
                "SELECT 1 FROM archived_messages WHERE session_id = 'default' LIMIT 1").fetchone():
            self._db.execute(
                "UPDATE archived_messages SET session_id = ? WHERE session_id = 'default'",
                (self.session_id,),
            )
            self._db.execute("INSERT INTO archived_fts(archived_fts) VALUES('rebuild')")
        self._db.commit()

    def _init_vector_store(self, vector_path: Path) -> None:
        """Initialize VectorStore for semantic search."""
        try:
            from agent_system.utils.vector_store import VectorStore
            
            self._vector_store = VectorStore(persist_path=vector_path)
            self._owns_vector_store = True
            # Ensure collection is created
            self._vector_store.get_or_create_collection(self._vector_collection)
            
            logger.info(
                f"VectorStore initialized at {vector_path} "
                f"(backend: {self._vector_store.backend})"
            )
            
        except Exception as e:
            logger.error(f"Failed to initialize VectorStore: {e}")
            self.enable_semantic_search = False
            self._vector_store = None

    def _generate_summary(self, message: dict[str, Any]) -> str:
        """Generate a summary for a message.
        
        Args:
            message: The message dict
            
        Returns:
            Brief summary string
        """
        role = message.get("role", "unknown")
        content = _message_text(message)

        # Handle tool calls. Same shape trap as in store(): the key is present
        # with value None far more often than it holds a list, so an ``in`` test
        # both raises here AND used to produce the empty "called tools: ".
        # Falling through to the content summary is the better answer anyway.
        tool_calls = message.get("tool_calls") or []
        if role == "assistant" and tool_calls:
            tools = [
                tc.get("function", {}).get("name", "unknown")
                for tc in tool_calls
            ]
            return f"Assistant called tools: {', '.join(tools)}"
        
        # Handle tool responses
        if role == "tool":
            tool_name = message.get("name", "unknown")
            return f"Tool response from {tool_name}: {content[:100]}..."
        
        # Regular messages - first sentence or line
        if content:
            first_part = content.split('\n')[0][:150]
            if len(first_part) < len(content):
                first_part += "..."
            return f"{role.title()}: {first_part}"
        
        return f"{role.title()} message (empty)"

    @property
    def is_open(self) -> bool:
        """Whether this archive still has its connections.

        Asked by work that outlives the request that started it: a background
        embedding runs for up to a minute, and a session evicted meanwhile
        closes the stores under it. Without this the next chunk would report a
        refused batch, and the log would blame the vector store.

        Deliberately NOT ``@synchronized``: it is read from the event loop, and
        this lock is held across seconds of another session's embedding.
        """
        return self._db is not None

    @synchronized
    def close(self) -> None:
        """Close database connections."""
        if self._db:
            self._db.close()
            self._db = None
        if self._vector_store:
            if self._owns_vector_store:
                self._vector_store.close()
            else:
                # Shared store: closing it here would stop the ONE Chroma
                # runtime every other session is using at that moment — a
                # process-wide interruption every time a session ends. (It
                # does heal: chromadb >= 1.5 drops the stopped System from its
                # registry on close, so the next access rebuilds it.) Only the
                # owner, the plugin, closes it.
                logger.debug(
                    "ArchivalMemory %s released its shared VectorStore without closing it",
                    self.session_id,
                )
            self._vector_store = None
