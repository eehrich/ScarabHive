"""What every todo part shares: sessions, their cache and locks, loading and saving the task files, task ids."""

import asyncio
import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional
from uuid import uuid4

from agent_system.core.session_ids import is_session_id
from agent_system.paths import data_path
from agent_system.tools.hook_tool_server import SchemaBasedHookToolServer
from agent_system.utils.params import as_bool

from .models import StorageError, TaskCollection

if TYPE_CHECKING:
    from agent_system.config import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


class TodoBase(SchemaBasedHookToolServer):
    """What every todo part shares: sessions, their cache and locks, loading and saving the task files, task ids."""

    #: Said once when nothing is left to show, so an older block stops
    #: claiming tasks. Neutral on purpose: the list may have emptied by
    #: completion, cancellation or deletion, or a configured filter matches none.
    NOTHING_OPEN = "## Todo list\n\nNothing open."

    def __init__(self, name: str, system_config: "AgentSystemConfig", server_config: "ToolServerConfig"):
        """
        Initialize TODO Management server.

        Args:
            name: Plugin instance name
            system_config: System-wide configuration
            server_config: Plugin-specific configuration with:
                - storage_path: Path to JSON storage directory
                - max_tasks_per_session: Limit on tasks per session
                - enable_dependencies: Whether to enforce dependencies
                - auto_save: Auto-save on modifications
        """
        # Tool server and hook in one: the base class initialises both
        # halves and builds the hook config (schema defaults, plugins.yaml on top).
        super().__init__(name, system_config, server_config)

        # Configuration (using getattr like sequential_thinking)
        self._storage_path = Path(
            getattr(server_config, "storage_path", None) or data_path("todos")
        )
        self._max_tasks = int(getattr(server_config, "max_tasks_per_session", 1000))
        self._enable_deps = as_bool(getattr(server_config, "enable_dependencies", True))
        self._auto_save = as_bool(getattr(server_config, "auto_save", True))

        # In-memory cache: session_id → TaskCollection
        # Limited to prevent memory leaks - sessions are persisted to disk
        self._sessions: Dict[str, TaskCollection] = {}
        self._max_cache_size = int(getattr(server_config, 'max_cache_size', 50))

        # Task ID counter per session
        self._task_counters: Dict[str, int] = {}

        # Per-session asyncio locks (event-loop only) to serialize load/save of
        # the SAME session. NOTE: these are never evicted (see
        # _evict_cache_if_needed) so that mutual exclusion can never be broken.
        self._session_locks: Dict[str, asyncio.Lock] = {}

        # Guards all structural access to _sessions / _task_counters. These dicts
        # are mutated from worker threads (load/save/evict run via
        # asyncio.to_thread) AND read on the event loop, so a plain threading
        # lock is required — an asyncio.Lock would not serialize the threads.
        # RLock because _load_session holds it and calls _evict_cache_if_needed.
        # Only ever held around fast dict ops, never around disk I/O.
        self._cache_lock = threading.RLock()

        # Create storage directory
        self._storage_path.mkdir(parents=True, exist_ok=True)

        logger.info(
            f"TodoServer initialized (storage={self._storage_path}, "
            f"max_tasks={self._max_tasks})"
        )

    def _get_session_id(self, context: Optional[Dict[str, Any]] = None) -> str:
        """
        Extract or generate session ID from context.

        Args:
            context: tool call context with session metadata

        Returns:
            Session ID string
        """
        if context:
            # Priority 1: Agent-provided session ID (internal, from agent's session tracker)
            if "_session_id" in context:
                return context["_session_id"]

            # Priority 2: Explicit session_id (from CLI or direct calls)
            if "session_id" in context:
                return context["session_id"]

        # Fallback: generate session ID
        return f"session_{uuid4().hex[:12]}"

    def _evict_cache_if_needed(self) -> None:
        """Evict oldest sessions from cache if over limit.

        Sessions are persisted to disk, so eviction only removes from memory.
        They will be reloaded on next access.

        Concurrency: acquires self._cache_lock (RLock) so the snapshot+delete
        cannot race other threads mutating the dicts; re-entrant, so it is also
        safe when called from _load_session which already holds the lock.
        Sessions whose per-session lock is currently held are SKIPPED — they have
        an in-flight load/save and evicting them would drop state another
        coroutine is using. The per-session asyncio.Lock objects are
        intentionally NOT evicted: popping a lock that another coroutine holds
        (or is about to acquire) would let a fresh Lock be created and break
        mutual exclusion.
        """
        with self._cache_lock:
            if len(self._sessions) < self._max_cache_size:
                return

            # Oldest first; skip sessions with an in-flight (locked) lock.
            sessions_by_time = sorted(
                self._sessions.items(),
                key=lambda x: x[1].updated_at or datetime.min.replace(tzinfo=UTC)
            )

            target = len(self._sessions) - (self._max_cache_size // 2)
            evicted = 0
            for session_id, _ in sessions_by_time:
                if evicted >= target:
                    break
                lock = self._session_locks.get(session_id)
                if lock is not None and lock.locked():
                    continue  # in-flight load/save — do not evict
                del self._sessions[session_id]
                self._task_counters.pop(session_id, None)
                # NOTE: do not pop self._session_locks[session_id] (see docstring)
                evicted += 1
                logger.debug(f"Evicted session {session_id} from cache (LRU)")

        if evicted:
            logger.info(f"TodoServer: Evicted {evicted} sessions from cache")

    def _load_session(self, session_id: str) -> TaskCollection:
        """
        Load task collection from storage (lazy loading).

        Args:
            session_id: Session identifier

        Returns:
            TaskCollection (from cache or disk)

        Raises:
            StorageError: If file parsing fails
        """
        # Check cache + evict under the cache lock (fast dict ops only). Same-
        # session concurrency is already serialized by the per-session asyncio
        # lock held in _load_session_async, so the cache miss below cannot be
        # raced by another load of the SAME session; the lock only guards
        # cross-session mutation and eviction.
        with self._cache_lock:
            if session_id in self._sessions:
                return self._sessions[session_id]
            # Evict old entries before adding new one
            self._evict_cache_if_needed()

        # Load from disk (I/O OUTSIDE the cache lock so the event loop is never
        # blocked on file reads held by a worker thread).
        file_path = self._get_storage_path(session_id)

        if file_path.exists():
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                collection = TaskCollection(**data)
                with self._cache_lock:
                    self._sessions[session_id] = collection

                logger.debug(
                    f"Loaded session {session_id}: {len(collection.tasks)} tasks"
                )
                return collection

            except Exception as e:
                raise StorageError(
                    f"Failed to load session {session_id}: {e}"
                ) from e

        # Create new session
        collection = TaskCollection(session_id=session_id)
        with self._cache_lock:
            self._sessions[session_id] = collection
            self._task_counters[session_id] = 0

        logger.debug(f"Created new session {session_id}")
        return collection

    def has_tasks(self, session_id: str) -> bool:
        """Whether ``session_id`` holds a task, as ``_load_session`` would answer: from the cache where it has the
        session, else from its file. The file read is not cached: asking is not using."""
        with self._cache_lock:
            collection = self._sessions.get(session_id)
        if collection is not None:
            return bool(collection.tasks)
        path = self._get_storage_path(session_id)  # refuses an id that is no file name
        if not path.exists():
            return False
        with open(path, "r", encoding="utf-8") as f:
            return bool(json.load(f).get("tasks"))

    def _save_session(self, session_id: str, collection: Optional[TaskCollection] = None) -> None:
        """
        Persist task collection to JSON file.

        Args:
            session_id: Session identifier
            collection: The collection the caller changed. Looked up in the
                cache otherwise -- and another session's load may have evicted
                it between the caller's load and this save, which dropped the
                change without a word. So a tool that changed one hands it in.

        Raises:
            StorageError: If file write fails
        """
        # Resolve the collection atomically (membership check + fetch) so a
        # concurrent eviction cannot delete it between the two statements.
        if collection is None:
            with self._cache_lock:
                collection = self._sessions.get(session_id)
        if collection is None:
            logger.warning(f"Cannot save non-existent session {session_id}")
            return

        collection.updated_at = datetime.now(UTC)

        file_path = self._get_storage_path(session_id)

        try:
            # Ensure directory exists
            file_path.parent.mkdir(parents=True, exist_ok=True)

            # Write atomically (write to temp, then rename)
            # Use unique temp file to avoid race conditions between parallel saves
            import time
            temp_path = file_path.with_suffix(f".tmp.{int(time.time() * 1000000)}")

            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(
                    collection.model_dump(mode='json'),
                    f,
                    indent=2,
                    default=str,  # Handle datetime serialization
                )

            # On Windows, replace can fail if file is still open - retry a few times
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    # Verify temp file still exists before replacing
                    if not temp_path.exists():
                        raise FileNotFoundError(f"Temp file disappeared: {temp_path}")
                    temp_path.replace(file_path)
                    break
                except (PermissionError, FileNotFoundError):
                    if attempt < max_retries - 1:
                        time.sleep(0.01)  # 10ms delay
                    else:
                        raise

            logger.debug(
                f"Saved session {session_id}: {len(collection.tasks)} tasks"
            )

        except Exception as e:
            # Clean up temp file if it still exists
            try:
                if 'temp_path' in locals() and temp_path.exists():
                    temp_path.unlink()
            except Exception:
                pass
            raise StorageError(
                f"Failed to save session {session_id}: {e}"
            ) from e

    async def _load_session_async(self, session_id: str) -> TaskCollection:
        """Async wrapper for _load_session - runs in thread pool with locking."""
        # Get or create lock for this session
        if session_id not in self._session_locks:
            self._session_locks[session_id] = asyncio.Lock()
        
        async with self._session_locks[session_id]:
            return await asyncio.to_thread(self._load_session, session_id)

    async def _save_session_async(self, session_id: str,
                                  collection: Optional[TaskCollection] = None) -> None:
        """Async wrapper for _save_session - runs in thread pool with locking."""
        # Get or create lock for this session
        if session_id not in self._session_locks:
            self._session_locks[session_id] = asyncio.Lock()

        async with self._session_locks[session_id]:
            await asyncio.to_thread(self._save_session, session_id, collection)

    def remove_sessions(self, session_ids: list[str]) -> int:
        """Delete the task lists of sessions whose user was deleted (agent_system/services/user_data.py).
        The lists deleted."""
        removed = 0
        for session_id in session_ids:
            try:
                path = self._get_storage_path(session_id)
            except StorageError:
                continue
            with self._cache_lock:
                self._sessions.pop(session_id, None)
                self._task_counters.pop(session_id, None)
            if path.exists():
                path.unlink(missing_ok=True)
                removed += 1
        return removed

    def export_sessions(self, session_ids: list[str]) -> dict[str, bytes]:
        """The task lists of these sessions as they are stored, by file name -- for a user's export
        (agent_system/services/user_data.py)."""
        found: dict[str, bytes] = {}
        for session_id in session_ids:
            try:
                path = self._get_storage_path(session_id)
            except StorageError:
                continue
            if path.is_file():
                found[path.name] = path.read_bytes()
        return found

    def _get_storage_path(self, session_id: str) -> Path:
        """Get file path for session storage.

        SECURITY: session_id can reach this from the web router unvalidated
        (web_endpoints.py accepts session_id as a query param with no auth/IDOR
        check). Without sanitization a value like '../../tmp/evil' or an
        absolute path escapes the storage dir -> arbitrary JSON read/write.
        Allow only a safe charset and assert containment.
        """
        if not is_session_id(session_id):
            raise StorageError(f"Invalid session_id: {session_id!r}")
        path = (self._storage_path / f"{session_id}.json").resolve()
        if not path.is_relative_to(self._storage_path.resolve()):
            raise StorageError(f"session_id escapes storage directory: {session_id!r}")
        return path

    def _generate_task_id(self, session_id: str, collection: Optional[TaskCollection] = None) -> str:
        """
        Generate unique task ID for session.

        Args:
            session_id: Session identifier
            collection: The collection the task goes into. Looked up in the
                cache otherwise -- and an eviction since the caller's load
                dropped the counter with it: it started again at 0, and the
                new task took the id of an existing one.

        Returns:
            Task ID (e.g., "task_042")
        """
        # Counter init + increment under the cache lock so the read-modify-write
        # cannot race a concurrent eviction/load mutating the same dicts.
        with self._cache_lock:
            if collection is None:
                collection = self._sessions.get(session_id)
            # Initialize counter from existing tasks if not set
            if session_id not in self._task_counters and collection is not None:
                if collection.tasks:
                    # Find highest task number
                    max_num = 0
                    for task_id in collection.tasks.keys():
                        if task_id.startswith("task_"):
                            try:
                                num = int(task_id.split("_")[1])
                                max_num = max(max_num, num)
                            except (IndexError, ValueError):
                                pass
                    self._task_counters[session_id] = max_num

            counter = self._task_counters.get(session_id, 0)
            counter += 1
            self._task_counters[session_id] = counter

        return f"task_{counter:03d}"

    # =========================================================================
    # Dependency Management
    # =========================================================================
