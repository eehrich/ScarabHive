"""Agent-level message snapshots (pre_llm / post_llm): insert, list, read, count."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from .db_records import _pack
from .db_retention import DebuggerRetention

logger = logging.getLogger(__name__)


class DebuggerTurns(DebuggerRetention):
    """Agent-level message snapshots (pre_llm / post_llm): insert, list, read, count."""

    # Columns to select in list queries (excludes large JSON blobs; of the LLM response only its usage)
    _TURNS_LIST_COLS = (
        "id, timestamp_ms, snapshot_type, agent_name, request_id, "
        "session_id, step, message_count, total_tokens, context_window, "
        "json_extract(llm_response_json, '$.usage') AS usage_json, created_at, user_id"
    )

    def insert_turn(
        self,
        timestamp_ms: float,
        snapshot_type: str,
        agent_name: str = '',
        request_id: str = '',
        session_id: str = '',
        step: int = 0,
        message_count: int = 0,
        total_tokens: int = 0,
        context_window: Optional[int] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        llm_response: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
    ) -> int:
        """Insert a conversation turn snapshot.
        
        Returns:
            Row ID of inserted turn
        """
        conn = self._get_conn()
        cursor = conn.execute(
            """INSERT INTO turns 
               (timestamp_ms, snapshot_type, agent_name, request_id, session_id,
                step, message_count, total_tokens, context_window,
                messages_z, llm_response_json, user_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                timestamp_ms,
                snapshot_type,
                agent_name,
                request_id,
                session_id,
                step,
                message_count,
                total_tokens,
                context_window,
                _pack(messages),
                # kept as text: the list reads its usage with json_extract
                json.dumps(llm_response, default=str) if llm_response else None,
                user_id,
            )
        )
        conn.commit()
        self.maybe_enforce_retention()
        return cursor.lastrowid  # type: ignore[return-value]

    def get_turns(
        self,
        *,
        owner: Any,
        agent_name: Optional[str] = None,
        session_id: Optional[str] = None,
        request_id: Optional[str] = None,
        snapshot_type: Optional[str] = None,
        max_id: Optional[int] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Query turns with optional filters.

        Returns lightweight rows (no messages_json) for list views.
        Use get_turn(id) to fetch full details including messages.
        """
        where, params = self._where(owner, agent_name=agent_name, session_id=session_id, request_id=request_id,
                                    snapshot_type=snapshot_type, max_id=max_id)
        rows = self._get_conn().execute(
            f"SELECT {self._TURNS_LIST_COLS} FROM turns{where} ORDER BY timestamp_ms DESC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def get_turn(self, turn_id: int, *, owner: Any) -> Optional[Dict[str, Any]]:
        """Get a specific turn by ID; None when it is not ``owner``'s either."""
        return self._get_row("turns", turn_id, owner)

    def _get_row(self, table: str, row_id: int, owner: Any) -> Optional[Dict[str, Any]]:
        clauses, params = self._owner_clause(owner)
        mine = "".join(f" AND {clause}" for clause in clauses)
        row = self._get_conn().execute(f"SELECT * FROM {table} WHERE id = ?{mine}", (row_id, *params)).fetchone()
        return self._row_to_dict(row) if row else None

    def count_turns(
        self,
        *,
        owner: Any,
        agent_name: Optional[str] = None,
        session_id: Optional[str] = None,
        request_id: Optional[str] = None,
        snapshot_type: Optional[str] = None,
        max_id: Optional[int] = None,
    ) -> int:
        """Count the turns get_turns finds with the same filters."""
        where, params = self._where(owner, agent_name=agent_name, session_id=session_id, request_id=request_id,
                                    snapshot_type=snapshot_type, max_id=max_id)
        return self._get_conn().execute(f"SELECT COUNT(*) FROM turns{where}", params).fetchone()[0]
    
    # ---- LLM Request operations ----

    def submit_turn(self, **kwargs: Any) -> None:
        """Enqueue a turn insert for the background writer (never blocks)."""
        self._submit(lambda: self.insert_turn(**kwargs))
