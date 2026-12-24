"""Watching an execution to its end and waking the session, with a record on disk a new process can read."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from pathlib import Path
from typing import Any, Optional

from agent_system.core.session_ids import is_session_id
from agent_system.core.session_presence import (
    wake_session,
)
from agent_system.plugins.cache import PluginCache

from .base import (
    _EXECUTION_ID,
    _WORKFLOW_ID,
    WATCH_RECORD_TTL_S,
    N8nBase,
    _remove,
    _touch,
)
from .watch import wait_for_end

logger = logging.getLogger(__name__)

# Where watch outcomes and read marks live; None is PluginCache's data/cache. Tests set a tmp dir.
CACHE_ROOT: Optional[Path] = None


class ExecutionWatch(N8nBase):
    """Watching an execution to its end and waking the session, with a record on disk a new process can read."""

    def _watch(self, workflow_id: str, execution_id: str, session_id: str, user_id: str) -> None:
        key = self._watch_key(workflow_id, execution_id, session_id)
        entry: dict = {"status": None, "read": False}
        self._watched[key] = entry
        _touch(self._mark_path("watch", key))
        task = asyncio.create_task(self._run_watch(key, execution_id, entry, session_id, user_id))
        self._watches.add(task)
        task.add_done_callback(self._watches.discard)

    async def _run_watch(self, key: str, execution_id: str, entry: dict, session_id: str, user_id: str) -> None:
        """Waits for the end, records it, then rings the session unless the end
        was read already. n8n holds the run; the woken run -- a new process --
        reads it by id and gets the record with it (design §6.2)."""
        try:
            outcome = await wait_for_end(lambda: self._n8n().api_get(f"/executions/{execution_id}"),
                                         max_s=self.watch_max_hours * 3600)
            entry.update(outcome)
            record = {"status": outcome["status"]}
            if outcome.get("note"):
                record["note"] = outcome["note"] + ("; the watch has ended, no further wake comes"
                                                    if outcome["status"] in ("unknown", "not_found") else "")
            logger.info("n8n execution %s ended for the watch: %s", execution_id, record)
            store = self._store()
            if store is not None:
                await store.set(f"exec:{key}", record, ttl=WATCH_RECORD_TTL_S)
            if self._was_read(key, entry):
                return
            await wake_session(self.system_config, session_id, user_id,
                               what=f"n8n execution {execution_id} ({outcome['status']})",
                               still_needed=lambda: not self._was_read(key, entry))
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a broken watch costs its wake, never the process
            logger.exception("n8n watch of execution %s failed", execution_id)
        finally:
            self._watched.pop(key, None)
            _remove(self._mark_path("watch", key))
            await self._sweep()

    def _watch_key(self, workflow_id: Any, execution_id: Any, session_id: Any) -> Optional[str]:
        """One session's watch of one run on this n8n instance: the name of its
        record and marks, so an old mark of another instance, workflow or session
        silences nothing. None when a part could make an unsafe file name."""
        workflow_id, execution_id, session_id = str(workflow_id), str(execution_id), str(session_id)
        if not (_WORKFLOW_ID.fullmatch(workflow_id) and _EXECUTION_ID.fullmatch(execution_id)
                and is_session_id(session_id)):
            return None
        instance = hashlib.sha256(self.base_url.encode()).hexdigest()[:8]
        return f"{instance}-{workflow_id}-{execution_id}-{session_id}"

    def _store(self) -> Optional[PluginCache]:
        """Watch records and marks, visible to every process: a woken run is a new
        one (core/session_presence/). Best effort: without a writable cache a
        watch still rings, it only cannot see a read in another process."""
        if self._outcomes is None:
            try:
                self._outcomes = PluginCache(self.name, cache_dir=CACHE_ROOT)
            except OSError as exc:
                logger.warning("n8n: no watch records, the cache is not writable: %s", exc)
                return None
        return self._outcomes

    def _mark_path(self, kind: str, key: Optional[str]) -> Optional[Path]:
        store = self._store() if key else None
        return store.cache_dir / kind / key if store is not None else None

    async def _watch_record(self, key: Optional[str]) -> Optional[dict]:
        store = self._store() if key else None
        record = await store.get(f"exec:{key}") if store is not None else None
        return record if isinstance(record, dict) else None

    def _watched_somewhere(self, key: Optional[str]) -> bool:
        """A watch of this key runs here or in another process. Reads of runs
        nobody watches leave no mark."""
        mark = self._mark_path("watch", key)
        return key in self._watched or (mark is not None and mark.exists())

    def _mark_read(self, key: Optional[str]) -> None:
        entry = self._watched.get(key)
        if entry is not None:
            entry["read"] = True
        _touch(self._mark_path("read", key))

    def _was_read(self, key: str, entry: dict) -> bool:
        """Synchronous, as wake_session's still_needed must be: read here, or in
        another process (the woken run)."""
        mark = self._mark_path("read", key)
        return bool(entry["read"] or (mark is not None and mark.exists()))

    async def _sweep(self) -> None:
        """Marks and records past their TTL. PluginCache drops a record only when
        its key is read again, and nobody reads an old watch's key."""
        store = self._store()
        if store is None:
            return
        await store.cleanup_expired()
        cutoff = time.time() - WATCH_RECORD_TTL_S
        for kind in ("read", "watch"):
            try:
                folder = store.cache_dir / kind
                for mark in folder.glob("*") if folder.is_dir() else []:
                    if mark.stat().st_mtime < cutoff:
                        mark.unlink()
            except OSError as exc:
                logger.debug("n8n: %s marks not swept: %s", kind, exc)
