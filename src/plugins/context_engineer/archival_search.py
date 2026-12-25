"""Searching the archive: FTS5 text search, semantic search, and both fused."""

from __future__ import annotations

import logging

from agent_system.utils.synchronized import synchronized

from .archival_base import ArchivalBase
from .archival_records import ArchivedMessage, _fused

logger = logging.getLogger(__name__)


class ArchivalSearch(ArchivalBase):
    """Searching the archive: FTS5 text search, semantic search, and both fused."""

    def search(
        self,
        query: str,
        session_id: str | None = None,
        limit: int = 5,
        use_semantic: bool | None = None
    ) -> list[ArchivedMessage]:
        """Search archived messages.

        Not synchronized as a whole, on purpose — the same split as store():
        the vector query runs against the store shared by every session and
        can wait seconds for another session's batch embedding. Only the
        SQLite parts (_search_text, the row fetch in _search_semantic) take
        this instance's lock, so loop-synchronous readers never wait on
        another session's work.

        Args:
            query: Search query
            session_id: Optional session filter
            limit: Maximum results
            use_semantic: Use semantic search (default: auto-detect)

        Returns:
            List of matching archived messages
        """
        session_id = session_id or self.session_id
        
        # Determine search mode
        if use_semantic is None:
            use_semantic = self.enable_semantic_search
        
        if not (use_semantic and self._vector_store):
            return self._search_text(query, session_id, limit)
        semantic = self._search_semantic(query, session_id, limit)
        if not semantic:
            # Nothing indexed is not nothing archived: the shared store starts
            # empty for a session archived before semantic search was on. The
            # broad text search, exactly as without semantic search.
            return self._search_text(query, session_id, limit)
        # Both. The vector index is not the archive: a row is in it only once
        # its embedding landed, and a large prune embeds in the background, a
        # refused or cancelled batch never does. Asked alone, the index answers
        # over the part it holds and never says which part that was -- an exact
        # identifier from an unembedded message is then simply not there.
        #
        # The text half demands EVERY word. Its broad form ORs them, and fusion
        # weighs by rank alone: a row that matched nothing but "die" would take
        # a slot at the same weight as a strong vector hit. Demanding all of
        # them, it can only add what really contains everything asked for --
        # which is what the vector index may be missing.
        #
        # Text first: fusion breaks ties by list order, and the top of each list
        # scores the same. With the vector list first, limit=1 returned the
        # nearest neighbour and never the row that holds every word asked for.
        return _fused(self._search_text(query, session_id, limit, every_word=True),
                      semantic,
                      limit=limit)

    def _escape_fts5_query(self, query: str, every_word: bool = False) -> str:
        """Escape special characters for FTS5 MATCH syntax.
        
        FTS5 has special characters that need escaping:
        - Double quotes around phrases
        - Special operators: AND, OR, NOT, NEAR, *
        - Punctuation: . - : @ # etc.
        
        Strategy: Wrap each word in double quotes to treat as literal --
        except AND and OR written in capitals, which stay operators. NOT is not
        offered: the vector half of a search cannot exclude anything, so it
        would promise what half the answer does not keep. The word after it is
        left out instead -- looked for, it would find exactly what was meant
        to be excluded.
        """
        import re
        
        # OR for broader matching; AND where a row must hold all of them.
        default = ' AND ' if every_word else ' OR '
        # Split on whitespace, wrap each token in quotes
        # This makes FTS5 treat each word as a literal phrase
        tokens = query.split()
        # A filter made of nothing but operators is looked for as its words.
        operators = any(t not in ("AND", "OR", "NOT") for t in tokens)
        parts: list[str] = []
        operator = default
        leave_out = False
        for token in tokens:
            # An operator the filter spells out is one (FTS5 counts only the
            # capitals). Quoted like a word, "QS-4711 OR QS-4712" asked the
            # every-word search for rows holding "or" too, and found nothing.
            # One with no term before or after it has nothing to join.
            if operators and token in ("AND", "OR"):
                operator = f" {token} "
                continue
            if operators and token == "NOT":  # noqa: S105 -- a name or marker, not a secret
                leave_out = True
                continue
            # Remove/escape problematic chars
            # FTS5 doesn't like bare punctuation
            cleaned = re.sub(r'[^\w\s]', ' ', token).strip()
            if cleaned and leave_out:
                leave_out = False
            elif cleaned:
                if parts:
                    parts.append(operator)
                parts.append(f'"{cleaned}"')
                operator = default

        if not parts:
            # Fallback: just return original with dangerous chars removed
            return re.sub(r'[^\w\s]', ' ', query).strip()

        return ''.join(parts)

    @synchronized
    def _search_text(
        self,
        query: str,
        session_id: str | None,
        limit: int,
        every_word: bool = False
    ) -> list[ArchivedMessage]:
        """Full-text search using SQLite FTS5.

        Broad by default (any word). ``every_word`` demands all of them -- the
        form search() fuses with the vector index, where a row matching one
        common word would otherwise take a slot.

        FTS5 here matches whole words, without stemming; only when it finds
        nothing at all does the LIKE below look for the query as a substring
        (so "Pruefstueck" finds "Pruefstuecks" then, and not while any row
        holds the exact word). AND and OR in capitals are operators; see
        _escape_fts5_query for NOT.
        """
        # Escape query for FTS5 syntax safety
        fts_query = self._escape_fts5_query(query, every_word)
        
        try:
            # Build query
            if session_id:
                cursor = self._db.execute("""
                    SELECT am.id, am.role, am.content, am.summary, am.timestamp,
                           am.session_id, am.token_count, am.metadata, 
                           am.tool_call_id, am.tool_name
                    FROM archived_messages am
                    JOIN archived_fts fts ON am.id = fts.id
                    WHERE archived_fts MATCH ? AND am.session_id = ?
                    ORDER BY rank
                    LIMIT ?
                """, (fts_query, session_id, limit))
            else:
                cursor = self._db.execute("""
                    SELECT am.id, am.role, am.content, am.summary, am.timestamp,
                           am.session_id, am.token_count, am.metadata,
                           am.tool_call_id, am.tool_name
                    FROM archived_messages am
                    JOIN archived_fts fts ON am.id = fts.id
                    WHERE archived_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                """, (fts_query, limit))
            
            results = [ArchivedMessage.from_row(row) for row in cursor.fetchall()]
            
        except Exception as e:
            # FTS5 query failed - fall through to LIKE search
            logger.debug(f"FTS5 search failed for query '{query}': {e}")
            results = []
        
        # Fallback to LIKE if FTS returns nothing
        if not results:
            like_query = f"%{query}%"
            if session_id:
                cursor = self._db.execute("""
                    SELECT id, role, content, summary, timestamp, session_id,
                           token_count, metadata, tool_call_id, tool_name
                    FROM archived_messages
                    WHERE session_id = ? AND (summary LIKE ? OR content LIKE ?)
                    ORDER BY timestamp DESC
                    LIMIT ?
                """, (session_id, like_query, like_query, limit))
            else:
                cursor = self._db.execute("""
                    SELECT id, role, content, summary, timestamp, session_id,
                           token_count, metadata, tool_call_id, tool_name
                    FROM archived_messages
                    WHERE summary LIKE ? OR content LIKE ?
                    ORDER BY timestamp DESC
                    LIMIT ?
                """, (like_query, like_query, limit))
            
            results = [ArchivedMessage.from_row(row) for row in cursor.fetchall()]
        
        return results

    def _search_semantic(
        self,
        query: str,
        session_id: str | None,
        limit: int
    ) -> list[ArchivedMessage]:
        """Semantic search using VectorStore; [] when the index has nothing.

        [] and not the text search: search() decides what an empty answer
        means, and falling back HERE ran the text search twice on every query
        of a session whose index is empty -- once inside, once for the fusion.
        """
        if not self._vector_store:
            return []
        # The store is shared between sessions and only the session_id filter
        # keeps them apart. A query without one would rank OTHER sessions'
        # messages — in the per-session layout that was merely an empty
        # directory, here it would be a leak. Unreachable from the plugin
        # (hooks always set the id), guarded anyway.
        if not session_id:
            return []

        try:
            where = {"session_id": session_id}

            results = self._vector_store.query(
                collection=self._vector_collection,
                query_text=query,
                n_results=limit,
                where=where
            )

            if not results or not results.get("ids") or not results["ids"]:
                return []
            
            # Fetch full messages from SQLite.
            #
            # ChromaDB answers PER QUERY: {"ids": [[id, id, ...]]}. Binding that
            # nested form gives "Error binding parameter 1: type 'list' is not
            # supported", which the except below turned into a text-search
            # fallback — so semantic search never actually ran, while every
            # archive write still paid ~78 ms of embedding for an index nothing
            # read. Invisible for months because the config key that switches
            # this on was misspelled and the feature was simply never exercised.
            # sqlite-vec answers flat, so accept both shapes.
            ids = results["ids"]
            if ids and isinstance(ids[0], list):
                ids = ids[0]
            if not ids:
                # ChromaDB's empty answer is [[]] — truthy, so it passes the
                # check above and only shows here.
                return []
            placeholders = ",".join("?" * len(ids))
            # Only the row fetch needs this instance's lock; the vector query
            # above deliberately ran without it (see search()).
            with self._lock:
                cursor = self._db.execute(f"""
                    SELECT id, role, content, summary, timestamp, session_id,
                           token_count, metadata, tool_call_id, tool_name
                    FROM archived_messages
                    WHERE id IN ({placeholders})
                """, ids)
                rows = cursor.fetchall()

            # Maintain order from VectorStore results
            rows_by_id = {row[0]: row for row in rows}
            return [
                ArchivedMessage.from_row(rows_by_id[id_])
                for id_ in ids if id_ in rows_by_id
            ]
            
        except Exception as e:
            logger.error(f"Semantic search failed, falling back to text: {e}")
            return []
