"""Storing messages: one or a batch, rows first, the semantic index after."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from typing import Any

from agent_system.llm.token_utils import estimate_content_tokens
from agent_system.utils.synchronized import synchronized

from .archival_base import ArchivalBase
from .archival_records import _entry_id, _message_text

logger = logging.getLogger(__name__)


class ArchivalWrites(ArchivalBase):
    """Storing messages: one or a batch, rows first, the semantic index after."""

    def store(
        self,
        message: dict[str, Any],
        summary: str | None = None,
        session_id: str | None = None
    ) -> str:
        """Store a message in the archive.
        
        Args:
            message: Message dict with role, content, etc.
            summary: Optional summary (auto-generated if not provided)
            session_id: Session ID for isolation
            
        Returns:
            The archive entry ID
        """
        entry_id, document, vector_meta = self._store_row(message, summary, session_id)
        # Indexed OUTSIDE this instance's lock, as store_many already does. The
        # vector store is shared by every session, so its lock can be held for
        # seconds by another session's batch embedding; waiting for it while
        # holding the archive lock would stall every loop-synchronous reader of
        # this archive (stats, counts, reads) — and with them the event loop.
        if self.enable_semantic_search and self._vector_store:
            self._index_semantic([entry_id], [document], [vector_meta])
        return entry_id

    @synchronized
    def _store_row(
        self,
        message: dict[str, Any],
        summary: str | None,
        session_id: str | None,
    ) -> tuple[str, str, dict[str, Any]]:
        """Write the row and its FTS entry under the lock.

        Returns (entry_id, document to embed, vector metadata) for the caller
        to index once the lock is released.
        """
        session_id = session_id or self.session_id or "default"
        entry_id = _entry_id(session_id, message)
        
        # Extract message fields
        role = message.get("role", "unknown")
        # Never None: the column is NOT NULL, and an assistant message that only
        # makes tool calls carries content=None — that used to raise
        # IntegrityError and take Layer 2's whole archiving loop with it.
        content = _message_text(message)

        # Generate summary if not provided
        if not summary:
            summary = self._generate_summary(message)
        
        # Estimate tokens
        token_count = estimate_content_tokens(content)
        
        # Extract tool info
        tool_call_id = message.get("tool_call_id")
        tool_name = message.get("name")
        
        # Store metadata. ``tool_calls`` is routinely present WITH VALUE None:
        # measured over the 40 largest sessions, 5838 messages carry None
        # against 709 carrying a list. An ``in`` test says yes for those and the
        # iteration below then raises TypeError, killing the whole Layer-2
        # archival. Truthiness is the only safe test on this field.
        metadata = {}
        tool_calls = message.get("tool_calls") or []
        if tool_calls:
            metadata["tool_calls"] = [
                {"name": tc.get("function", {}).get("name")}
                for tc in tool_calls
            ]
        
        # Insert into SQLite -- rolled back on failure for the reason
        # _store_many_rows gives: a row left pending is saved by the next commit.
        try:
            inserted = self._db.execute("""
                INSERT OR IGNORE INTO archived_messages
                (id, role, content, summary, timestamp, session_id, token_count,
                 metadata, tool_call_id, tool_name)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                entry_id,
                role,
                content,
                summary,
                datetime.now().isoformat(),
                session_id,
                token_count,
                json.dumps(metadata) if metadata else None,
                tool_call_id,
                tool_name
            )).rowcount

            # Update FTS index -- not for a row that was already there (see
            # _entry_id), or search finds it twice.
            if inserted:
                self._db.execute("""
                    INSERT INTO archived_fts (id, summary, content, session_id)
                    VALUES (?, ?, ?, ?)
                """, (entry_id, summary, content, session_id))

            self._db.commit()
        except BaseException:
            if self._db is not None:
                self._db.rollback()
            raise

        logger.debug(
            f"Archived message: id={entry_id}, role={role}, "
            f"tokens={token_count}, summary='{summary[:50]}...'"
        )

        return entry_id, f"{summary}\n{content[:1000]}", {
            "session_id": session_id,
            "role": role,
            "timestamp": datetime.now().isoformat(),
        }

    def store_many(
        self,
        messages: list[dict[str, Any]],
        session_id: str | None = None
    ) -> list[str]:
        """Store many messages in ONE transaction. Returns ids, input order.

        ``store`` commits per message, which is the entire cost of archiving in
        bulk: measured on 4682 messages, 16.1 s of commits versus 0.08 s for the
        same rows written in a single transaction. Pre-Layer P archives whole
        blocks at once and cannot pay per-message commits.

        Embeds the batch before returning, so it costs its embedding
        (~17 ms/message). A caller that cannot pay that inside a request takes
        ``store_many_unindexed`` and schedules ``index_batch`` itself.

        NOT synchronized itself: the connection work is, the embedding must not
        be (see ``_index_semantic``).
        """
        if not messages:
            return []

        ids, documents, metadatas = self.store_many_unindexed(messages, session_id)
        self.index_batch(ids, documents, metadatas)
        return ids

    def store_many_unindexed(
        self,
        messages: list[dict[str, Any]],
        session_id: str | None = None
    ) -> tuple[list[str], list[str], list[dict[str, Any]]]:
        """The rows of ``store_many``, with the embedding left to the caller.

        For a batch too large to embed inside a request: the content is durable
        and readable by ref the moment this returns, and the caller hands
        ``index_batch`` the triple whenever it can afford the seconds. Skipping
        the embedding instead would leave the archive half indexed, and a
        similarity search over half an archive answers without saying so.

        Until the embedding lands -- or for good, if it never does -- ``search``
        still finds these rows through the text index. Where the vector index
        answers, the text half is fused in and demands every word of the
        filter; where it has nothing, the broad text search (any word) is the
        whole answer. Not by meaning.
        """
        return self._store_many_rows(messages, session_id)

    def index_batch(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]]
    ) -> bool:
        """Embed an already stored batch. True when it is in the index.

        Reports instead of raising, because the rows are committed before this
        runs: a failed embedding costs similarity search on those entries, never
        the content, and must not propagate into a caller that would then keep
        an over-long conversation. A background caller that logs "indexed" on a
        swallowed failure is the reason this returns anything at all.

        False also means "nothing to index" -- no vector store, semantic search
        off, no ids. Neither is an error, and neither is "indexed" either.
        """
        if not (ids and self.enable_semantic_search and self._vector_store):
            return False
        return self._index_semantic(ids, documents, metadatas)

    @synchronized
    def _store_many_rows(
        self,
        messages: list[dict[str, Any]],
        session_id: str | None
    ) -> tuple[list[str], list[str], list[dict[str, Any]]]:
        """The connection half of ``store_many``: rows + FTS in one transaction."""

        session_id = session_id or self.session_id or "default"

        # One timestamp per ROW, not one per batch. get_session_messages orders
        # by `timestamp ASC, id ASC` and the id is a hash — with a shared
        # timestamp the whole batch comes back in random order, and the prune
        # breadcrumb points the agent straight at that listing. The offsets keep
        # the conversation order of the input.
        base = datetime.now()
        stamps = [(base + timedelta(microseconds=i)).isoformat()
                  for i in range(len(messages))]

        rows: list[tuple] = []
        fts_rows: list[tuple] = []
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        occurrences: dict[str, int] = {}

        for position, message in enumerate(messages):
            now = stamps[position]
            entry_id = _entry_id(session_id, message)
            occurrence = occurrences.get(entry_id, 0)
            occurrences[entry_id] = occurrence + 1
            if occurrence:
                entry_id = _entry_id(session_id, message, occurrence)
            role = message.get("role", "unknown")
            content = _message_text(message)
            summary = self._generate_summary(message)

            metadata: dict[str, Any] = {}
            tool_calls = message.get("tool_calls") or []
            if tool_calls:
                metadata["tool_calls"] = [
                    {"name": tc.get("function", {}).get("name")}
                    for tc in tool_calls
                ]

            rows.append((
                entry_id, role, content, summary, now, session_id,
                estimate_content_tokens(content),
                json.dumps(metadata) if metadata else None,
                message.get("tool_call_id"), message.get("name"),
            ))
            fts_rows.append((entry_id, summary, content, session_id))
            ids.append(entry_id)
            documents.append(f"{summary}\n{content[:1000]}")
            metadatas.append({"session_id": session_id, "role": role,
                              "timestamp": now})

        # Row by row inside the one transaction: only a row that is really new
        # gets its FTS entry (see _entry_id). The cost of the batch was the
        # commits, never the statements.
        inserted = 0
        try:
            for row, fts_row in zip(rows, fts_rows):
                if self._db.execute("""
                    INSERT OR IGNORE INTO archived_messages
                    (id, role, content, summary, timestamp, session_id, token_count,
                     metadata, tool_call_id, tool_name)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, row).rowcount:
                    inserted += 1
                    self._db.execute("""
                        INSERT INTO archived_fts (id, summary, content, session_id)
                        VALUES (?, ?, ?, ?)
                    """, fts_row)
            self._db.commit()
        except BaseException:
            # sqlite3 opens a transaction implicitly and never closes it on an
            # error. What the first insert wrote would stay PENDING on this
            # shared connection -- visible to every reader of it, and saved by
            # the next commit, which is the retry compaction archiving the very
            # same messages again. One batch is only atomic with this line.
            # (No connection: the archive was closed under the call. Rolling
            # back None would raise over the real error and bury it.)
            if self._db is not None:
                self._db.rollback()
            raise

        logger.debug(f"Archived {len(ids)} messages in one transaction, {inserted} new")
        # All of them to embed, the ones already there too: a pass lost past the
        # cap wrote its rows but never scheduled their embedding. The vector
        # store upserts, so a row embedded before is only embedded again.
        return ids, documents, metadatas

    def _index_semantic(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]]
    ) -> bool:
        """Feed a stored batch to the VectorStore. NOT synchronized, on purpose.

        Embedding a full batch costs ~17 ms per message — up to several seconds
        — and this instance's lock is taken synchronously on the event loop by
        recall, context_list, context_read and stats. Holding it across the
        embedding freezes the loop for every concurrent request. The rows are
        already committed, the VectorStore has its own lock, and it never calls
        back into this object, so nothing here needs the connection.
        """
        try:
            self._vector_store.add(
                collection=self._vector_collection,
                ids=ids,
                documents=documents,
                metadatas=metadatas
            )
            return True
        except Exception as e:
            # The rows are already committed — a failed index costs similarity
            # search on these entries, not the content.
            logger.error(f"Failed to add batch of {len(ids)} to VectorStore: {e}")
            return False
