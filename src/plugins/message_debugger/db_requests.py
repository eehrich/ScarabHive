"""Raw LLM requests and responses: insert, list, read (payload included), count."""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import Any, Dict, List, Optional

from .db_base import LLM_REQUEST_COLUMN_NAMES
from .db_records import _pack
from .db_retention import DebuggerRetention

logger = logging.getLogger(__name__)


class DebuggerRequests(DebuggerRetention):
    """Raw LLM requests and responses: insert, list, read (payload included), count."""

    # Columns to select in list queries (excludes large JSON blobs)
    _LLM_REQUESTS_LIST_COLS = (
        "id, timestamp_ms, direction, agent_name, request_id, "
        "session_id, provider, model, url, is_streaming, "
        "error, duration_ms, usage_json, finish_reason, created_at, served_by, user_id"
    )

    def insert_llm_request(
        self,
        timestamp_ms: float,
        direction: str,  # 'request' or 'response'
        agent_name: str = '',
        request_id: str = '',
        session_id: str = '',
        provider: str = '',
        model: str = '',
        url: str = '',
        is_streaming: bool = False,
        payload: Optional[Dict[str, Any]] = None,
        response_data: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        duration_ms: Optional[float] = None,
        usage: Optional[Dict[str, Any]] = None,
        finish_reason: Optional[str] = None,
        served_by: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> int:
        """Insert an LLM API request or response log entry.

        ``served_by``: the backend a gateway routed the call to (OpenRouter: "Google AI Studio", "Google" for
        Vertex), as the LLM client read it from the response.

        Returns:
            Row ID of inserted entry
        """
        conn = self._get_conn()
        cursor = conn.execute(
            """INSERT INTO llm_requests
               (timestamp_ms, direction, agent_name, request_id, session_id,
                provider, model, url, is_streaming,
                error, duration_ms,
                usage_json, finish_reason, served_by, user_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                timestamp_ms,
                direction,
                agent_name,
                request_id,
                session_id,
                provider,
                model,
                url,
                1 if is_streaming else 0,
                error,
                duration_ms,
                json.dumps(usage, default=str) if usage else None,
                finish_reason,
                served_by,
                user_id,
            )
        )
        if payload or response_data:
            conn.execute("INSERT INTO llm_payloads (id, payload_z, response_z) VALUES (?, ?, ?)",
                         (cursor.lastrowid, _pack(payload), _pack(response_data)))
        conn.commit()
        self.maybe_enforce_retention()
        return cursor.lastrowid  # type: ignore[return-value]

    # ---- Async write pipeline ------------------------------------------------

    def get_llm_requests(
        self,
        *,
        owner: Any,
        agent_name: Optional[str] = None,
        session_id: Optional[str] = None,
        request_id: Optional[str] = None,
        direction: Optional[str] = None,
        provider: Optional[str] = None,
        max_id: Optional[int] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Query LLM request logs with optional filters.

        Returns lightweight rows (no payload_json/response_json) for list views.
        Use get_llm_request(id) to fetch full details.
        """
        where, params = self._where(owner, agent_name=agent_name, session_id=session_id, request_id=request_id,
                                    direction=direction, provider=provider, max_id=max_id)
        rows = self._get_conn().execute(
            f"SELECT {self._LLM_REQUESTS_LIST_COLS} FROM llm_requests{where} ORDER BY timestamp_ms DESC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def get_llm_request(self, req_id: int, *, owner: Any) -> Optional[Dict[str, Any]]:
        """Get a specific LLM request by ID, its payload and response with it (None: the retention deleted them,
        or there were none); None when it is not ``owner``'s either."""
        clauses, params = self._owner_clause(owner)
        mine = "".join(f" AND r.{clause}" for clause in clauses)
        columns = ", ".join(f"r.{column}" for column in LLM_REQUEST_COLUMN_NAMES)

        def read(inline: bool):
            payload, response = (("COALESCE(p.payload_z, r.payload_json)", "COALESCE(p.response_z, r.response_json)")
                                 if inline else ("p.payload_z", "p.response_z"))
            return self._get_conn().execute(
                f"SELECT {columns}, {payload} AS payload_json, {response} AS response_json FROM llm_requests r "
                f"LEFT JOIN llm_payloads p ON p.id = r.id WHERE r.id = ?{mine}", (req_id, *params)).fetchone()

        inline = self._needs_migration  # not moved over (yet): the old payloads are in their rows
        try:
            row = read(inline)
        except sqlite3.OperationalError:
            if not inline:
                raise
            row = read(False)  # moved over by another process meanwhile
            self._still_old(self._get_conn())
        return self._row_to_dict(row) if row else None

    def count_llm_requests(
        self,
        *,
        owner: Any,
        agent_name: Optional[str] = None,
        session_id: Optional[str] = None,
        request_id: Optional[str] = None,
        direction: Optional[str] = None,
        provider: Optional[str] = None,
        max_id: Optional[int] = None,
    ) -> int:
        """Count the LLM request logs get_llm_requests finds with the same filters."""
        where, params = self._where(owner, agent_name=agent_name, session_id=session_id, request_id=request_id,
                                    direction=direction, provider=provider, max_id=max_id)
        return self._get_conn().execute(f"SELECT COUNT(*) FROM llm_requests{where}", params).fetchone()[0]

    def submit_llm_request(self, **kwargs: Any) -> None:
        """Enqueue an llm_request insert for the background writer (never blocks)."""
        self._submit(lambda: self.insert_llm_request(**kwargs))
