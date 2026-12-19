"""Documents in memory: a namespace's bucket, owners and write access, undo history, committing a change."""

from __future__ import annotations

import copy
import logging
import time
from collections import deque
from typing import Any, Dict, Optional, Tuple

from agent_system.utils.id import short_id
from agent_system.utils.suggest import suggest_path

from .values import JsonValues

logger = logging.getLogger(__name__)


class JsonDocuments(JsonValues):
    """Documents in memory: a namespace's bucket, owners and write access, undo history, committing a change."""

    def _bucket(self, params: Dict[str, Any]) -> Dict[str, Any]:
        ns = self._ns(params)
        now = time.time()
        if self._namespace_ttl_s > 0:
            # Memory-only eviction: the files stay and are lazily reloaded on
            # the next access — durable cleanup is file_retention_hours' job.
            expired = [k for k, ts in self._ns_last_access.items()
                       if k != ns and now - ts > self._namespace_ttl_s]
            for k in expired:
                self._docs.pop(k, None)
                self._doc_owners.pop(k, None)
                self._doc_history.pop(k, None)
                self._ns_last_access.pop(k, None)
                self._file_sigs.pop(k, None)
                logger.info("json_store: evicted idle namespace %r (TTL)", k)  # %r: a lone surrogate stays writable
        self._ns_last_access[ns] = now
        if ns not in self._docs:
            self._sync_namespace(ns)
        return self._docs.setdefault(ns, {})

    # ------------------------------------------------------------------
    # Disk persistence (per namespace, one file per document)
    # ------------------------------------------------------------------

    @staticmethod
    def _caller(params: Dict[str, Any]) -> str:
        """The calling session. Runtime-injected, not LLM-supplied."""
        return str(params.get("_session_id") or "global")

    def _owners(self, params: Dict[str, Any]) -> Dict[str, Optional[str]]:
        """doc name -> owning session id (None = shared, anyone may write)."""
        return self._doc_owners.setdefault(self._ns(params), {})

    def _write_guard(self, params: Dict[str, Any],
                     name: str) -> Optional[Dict[str, Any]]:
        """Reject a mutation of a document owned by a different session.

        Returns an error dict, or None when the write may proceed (document is
        new, shared, or owned by the caller). Reads never pass through here.

        Ownership is per SESSION, deliberately not per agent-role: a panel runs
        several sub-agents of the SAME type (e.g. three draft writers) in
        one namespace, and role-based takeover would let them overwrite each
        other's documents — exactly the confused-writer clobbering this guards
        against.
        """
        if name not in self._bucket(params):
            return None  # creating a new document — ownership is set on commit
        owner = self._owners(params).get(name)
        if owner is None or owner == self._caller(params):
            return None  # shared, or owned by the caller
        return {
            "status": "error",
            "error": f"Document '{name}' belongs to another agent and is "
                     f"read-only for you. Read it freely, but do not modify it: "
                     f"write your own document instead (omit 'doc' to get a "
                     f"fresh id) and let its owner merge your changes.",
        }

    def _resolve_write_access(self, params: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
        """(access, error) — the effective write_access for a create, validated.
        error is set for an invalid explicit value."""
        access = str(params.get("write_access") or self._default_write_access).lower()
        if access not in ("owner", "shared"):
            return None, "write_access must be 'owner' or 'shared'"
        return access, None

    def _register_owner(self, params: Dict[str, Any], name: str,
                        access: str) -> None:
        """Record ownership of a freshly created document (access pre-validated)."""
        self._owners(params)[name] = (
            self._caller(params) if access == "owner" else None)

    # ------------------------------------------------------------------
    # Undo history (snapshot before every mutation)
    # ------------------------------------------------------------------

    def _history(self, params: Dict[str, Any]) -> Dict[str, "deque[Dict[str, Any]]"]:
        return self._doc_history.setdefault(self._ns(params), {})

    def _snapshot(self, params: Dict[str, Any], name: str, op: str) -> None:
        """Capture a document's state BEFORE a mutation so ``undo`` can revert
        exactly this operation. Records existence, a deep copy of the value, and
        the owner (so undo restores ownership, and undo of a deleted doc knows
        who may do it). No-op when undo is disabled."""
        if self._undo_depth <= 0:
            return
        bucket = self._bucket(params)
        hist = self._history(params)
        # Re-insert the key at the end so dict order = recency (most-recently
        # touched last); _prune_history evicts the oldest first.
        stack = hist.pop(name, None) or deque(maxlen=self._undo_depth)
        existed = name in bucket
        stack.append({
            "op": op,
            "existed": existed,
            "value": copy.deepcopy(bucket[name]) if existed else None,
            "owner": self._owners(params).get(name),
        })
        hist[name] = stack
        self._prune_history(hist, bucket)

    def _pop_snapshot(self, params: Dict[str, Any], name: str) -> None:
        """Drop the most recent snapshot for ``name`` — used to undo a snapshot
        taken for a mutation that turned out to change nothing (a no-op), so a
        no-op never erodes the bounded undo depth. Removes the entry if empty."""
        hist = self._history(params)
        stack = hist.get(name)
        if stack:
            stack.pop()
            if not stack:
                del hist[name]

    def _prune_history(self, hist: Dict[str, "deque[Dict[str, Any]]"],
                       bucket: Dict[str, Any]) -> None:
        """Bound per-namespace history. Deleted docs keep their history so their
        deletion can be undone, but that would otherwise grow forever across
        doc-name churn (create/delete of ever-new auto-ids). Cap the number of
        tracked docs at 2x max_docs (room for the live set plus recently-deleted
        docs), evicting the oldest — dead docs (no longer in the bucket) first,
        then the least-recently-touched live ones."""
        cap = max(1, self._max_docs * 2)
        if len(hist) <= cap:
            return
        dead = [n for n in hist if n not in bucket]
        live = [n for n in hist if n in bucket]
        for n in dead + live:
            if len(hist) <= cap:
                break
            del hist[n]

    @staticmethod
    def _new_doc_id(bucket: Dict[str, Any]) -> str:
        """Mint a short, collision-free document id within ``bucket``. Used by
        ``write`` when the caller omits ``doc`` — parallel writers (e.g. a panel
        of synopsis writers) each get their own document and return its id
        upstream, so no name coordination is needed and nothing gets clobbered."""
        for _ in range(10000):
            candidate = f"doc_{short_id(8)}"
            if candidate not in bucket:
                return candidate
        return f"doc_{short_id(16)}"  # pragma: no cover — 8-char space exhausted

    # ------------------------------------------------------------------
    # Parsing / validation helpers
    # ------------------------------------------------------------------

    def _require_doc(self, params: Dict[str, Any]):
        """Common guard: 'doc' present and existing. Returns (bucket, name, error)."""
        name = (params.get("doc") or "").strip()
        bucket = self._bucket(params)
        if not name:
            return None, None, {"status": "error", "error": "'doc' (document name) is required"}
        if name not in bucket:
            existing = sorted(bucket.keys())
            hint = suggest_path(name, existing)
            shown = existing[:15]
            more = f" (+{len(existing) - 15} more)" if len(existing) > 15 else ""
            return None, None, {
                "status": "error",
                "error": f"Document '{name}' not found."
                         + (f" Did you mean '{hint}'?" if hint else "")
                         + f" Existing: {shown}{more}",
                "did_you_mean": hint,
                "existing": shown}
        return bucket, name, None

    def _commit(self, params: Dict[str, Any], name: str, value: Any,
                op: str = "write", **extra: Any) -> Dict[str, Any]:
        """Single gate for every store: write protection, max_docs (new docs),
        size limit and key model are enforced here, and a failed check never
        touches the stored document (callers pass fully-built candidate values).
        ``op`` labels the mutation for the undo history."""
        bucket = self._bucket(params)
        denied = self._write_guard(params, name)
        if denied:
            return denied
        created = name not in bucket
        if created and len(bucket) >= self._max_docs:
            return {"status": "error",
                    "error": f"Too many documents ({self._max_docs}). Delete unused ones."}
        access, access_error = (self._resolve_write_access(params)
                                if created else (None, None))
        if access_error:
            return {"status": "error", "error": access_error}
        # Key model: auto-remap known/typo'd keys, reject the rest.
        value, remaps, violations = self._apply_key_model(name, value)
        if violations:
            return self._key_model_error(violations)
        size = self._size(value)
        if size > self._max_doc_bytes:
            return {"status": "error",
                    "error": f"Document too large ({size} chars > limit "
                             f"{self._max_doc_bytes})."}
        # All checks passed — snapshot the prior state, then apply. Skip the
        # snapshot for a no-op (replace/merge/set_value that yields the same
        # value), which would only erode the bounded undo depth.
        if created or bucket.get(name) != value:
            self._snapshot(params, name, op)
        if created:
            self._register_owner(params, name, access)
        bucket[name] = value
        if remaps:
            extra["remapped"] = remaps
        persist_error = self._persist_doc(params, name)
        if persist_error:
            extra["persist_error"] = persist_error
        return self._summary(name, value, size, **extra)
