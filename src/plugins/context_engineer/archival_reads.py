"""Reading the archive back: a session's messages, one entry, counts and stats."""

from __future__ import annotations

import logging
from typing import Any

from agent_system.utils.synchronized import synchronized

from .archival_base import ArchivalBase
from .archival_records import ArchivedMessage

logger = logging.getLogger(__name__)


class ArchivalReads(ArchivalBase):
    """Reading the archive back: a session's messages, one entry, counts and stats."""

    @synchronized
    def get_session_messages(
        self,
        session_id: str | None = None,
        limit: int | None = None,
        role: str | None = None,
        offset: int = 0
    ) -> list[ArchivedMessage]:
        """Get archived messages for a session, oldest first.

        Args:
            session_id: Session ID
            limit: Optional limit
            role: Optional role filter
            offset: Skip this many entries — the other half of paging. Without
                it a caller can only ever see the first page, which is why the
                agent-facing tools could not walk the history at all.

        Returns:
            List of archived messages
        """
        session_id = session_id or self.session_id or "default"

        query = """
            SELECT id, role, content, summary, timestamp, session_id,
                   token_count, metadata, tool_call_id, tool_name
            FROM archived_messages
            WHERE session_id = ?
        """
        params: list[Any] = [session_id]

        if role:
            query += " AND role = ?"
            params.append(role)

        # id as tiebreaker: same-second timestamps are common (a tool call and
        # its result), and an unstable order would make paging skip or repeat.
        query += " ORDER BY timestamp ASC, id ASC"

        if limit:
            query += " LIMIT ?"
            params.append(limit)
        elif offset:
            query += " LIMIT -1"  # SQLite requires a LIMIT before OFFSET
        if offset:
            query += " OFFSET ?"
            params.append(offset)

        cursor = self._db.execute(query, params)
        return [ArchivedMessage.from_row(row) for row in cursor.fetchall()]

    @synchronized
    def get(self, entry_id: str) -> ArchivedMessage | None:
        """One archived message by its id — a primary-key lookup.

        The context leaves ``{"type":"archived_ref","ref_id":"arch_…"}`` exactly
        where the message stood, so reading by that address is the shortest path
        back to the content. Going through the full-text index for it happens to
        work but is a coincidence of the id being indexed, not a contract.
        """
        row = self._db.execute(
            """
            SELECT id, role, content, summary, timestamp, session_id,
                   token_count, metadata, tool_call_id, tool_name
            FROM archived_messages WHERE id = ?
            """,
            (entry_id,),
        ).fetchone()
        return ArchivedMessage.from_row(row) if row else None

    @synchronized
    def count_session_messages(self, session_id: str | None = None,
                               role: str | None = None) -> int:
        """How many archived messages a session has — the total a pager needs
        to tell the agent whether more pages exist."""
        session_id = session_id or self.session_id or "default"
        query = "SELECT COUNT(*) FROM archived_messages WHERE session_id = ?"
        params: list[Any] = [session_id]
        if role:
            query += " AND role = ?"
            params.append(role)
        row = self._db.execute(query, params).fetchone()
        return int(row[0]) if row else 0

    @synchronized
    def get_stats(self, session_id: str | None = None) -> dict[str, Any]:
        """Get statistics about archived messages.
        
        Args:
            session_id: Optional session filter
            
        Returns:
            Dictionary with stats
        """
        if session_id:
            cursor = self._db.execute("""
                SELECT COUNT(*), SUM(token_count)
                FROM archived_messages WHERE session_id = ?
            """, (session_id,))
        else:
            cursor = self._db.execute("""
                SELECT COUNT(*), SUM(token_count) FROM archived_messages
            """)
        
        row = cursor.fetchone()
        count = row[0] or 0
        total_tokens = row[1] or 0
        
        # By role
        if session_id:
            cursor = self._db.execute("""
                SELECT role, COUNT(*) FROM archived_messages
                WHERE session_id = ? GROUP BY role
            """, (session_id,))
        else:
            cursor = self._db.execute("""
                SELECT role, COUNT(*) FROM archived_messages GROUP BY role
            """)
        
        by_role = {row[0]: row[1] for row in cursor.fetchall()}
        
        return {
            "total_messages": count,
            "total_tokens": total_tokens,
            "by_role": by_role,
            "semantic_search_enabled": self.enable_semantic_search
        }
