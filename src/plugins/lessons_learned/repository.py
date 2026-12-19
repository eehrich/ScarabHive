"""Lessons in the store: create, search, list, read, update, delete, clean up, evidence and confidence, applications, statistics, duplicate check."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any, Dict, List, Optional

from agent_system.core.request_context import outside_content_read

from .base import (
    AUTO_DEACTIVATE_THRESHOLD,
    AUTO_REACTIVATE_THRESHOLD,
    CONFIDENCE_BASE,
    VALID_EVIDENCE_TYPES,
    VALID_LESSON_STATUSES,
    VALID_SOURCE_TYPES,
    LessonsBase,
    _drop_unset_pin,
    _priority,
    _reason,
    _tags,
    _vector_entry,
)
from .models import (
    OUTSIDE_CONTENT_TAG,
    DeduplicationResult,
)

logger = logging.getLogger(__name__)


class LessonRepository(LessonsBase):
    """Lessons in the store: create, search, list, read, update, delete, clean up, evidence and confidence, applications, statistics, duplicate check."""

    async def store_lesson(
        self,
        agent_name: str,
        title: str,
        content: str,
        category: str = "general",
        priority: int = 5,
        tags: Optional[List[str]] = None,
        source_type: str = "manual",
        source_agent: Optional[str] = None,
        source_session: Optional[str] = None,
        status: str = "draft",
        confidence: Optional[float] = None,
        by_person: bool = False,
    ) -> Dict[str, Any]:
        """Store a new lesson in SQLite + VectorStore; `by_person`: from the panel, see update_lesson."""
        # Validate inputs
        if status not in VALID_LESSON_STATUSES:
            return {
                "error": f"Invalid status '{status}'. Must be one of: {', '.join(sorted(VALID_LESSON_STATUSES))}"
            }
        if source_type not in VALID_SOURCE_TYPES:
            return {
                "error": f"Invalid source_type '{source_type}'. Must be one of: {', '.join(sorted(VALID_SOURCE_TYPES))}"
            }
        priority = _priority(priority)

        if confidence is None:
            confidence = CONFIDENCE_BASE.get(source_type, 0.5)
        if not (0.0 <= confidence <= 1.0):
            return {"error": f"Invalid confidence {confidence}. Must be between 0.0 and 1.0."}
        
        tags = _tags(tags)
        if outside_content_read() and OUTSIDE_CONTENT_TAG not in tags:
            # Stored by a run that had read outside content: the lesson says so to every later run.
            tags.append(OUTSIDE_CONTENT_TAG)
        tags_json = json.dumps(tags)
        now = datetime.now(UTC).isoformat()

        conn = self._get_connection()
        try:
            conn.execute("BEGIN IMMEDIATE")  # count, id and insert as one: another process may store meanwhile
            # Check limit
            count = conn.execute(
                "SELECT COUNT(*) FROM lessons WHERE agent_name = ? AND status != 'archived'",
                (agent_name,),
            ).fetchone()[0]
            if count >= self.max_lessons_per_agent:
                return {"error": f"Lesson limit ({self.max_lessons_per_agent}) reached for agent '{agent_name}'. Archive or delete older lessons."}

            lesson_id = self._generate_lesson_id(conn, agent_name)
            try:
                conn.execute(
                    """INSERT INTO lessons
                       (lesson_id, agent_name, category, title, content, priority, confidence,
                        status, source_type, source_agent, source_session, tags,
                        last_confirmed_at, created_at, updated_at, inactive_by_person)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (lesson_id, agent_name, category, title, content, priority, confidence,
                     status, source_type, source_agent, source_session, tags_json,
                     now, now, now, int(by_person and status == "inactive")),
                )
                conn.commit()
            except sqlite3.IntegrityError as e:
                error_msg = str(e)
                if "confidence" in error_msg:
                    return {"error": f"Database constraint error: confidence must be between 0.0 and 1.0 (got {confidence})"}
                elif "status" in error_msg:
                    return {"error": f"Database constraint error: Invalid status '{status}'. Must be one of: {', '.join(sorted(VALID_LESSON_STATUSES))}"}
                elif "source_type" in error_msg:
                    return {"error": f"Database constraint error: Invalid source_type '{source_type}'. Must be one of: {', '.join(sorted(VALID_SOURCE_TYPES))}"}
                return {"error": f"Database integrity error: {error_msg}"}
        finally:
            conn.close()

        # Store in VectorStore for semantic search
        warnings: List[str] = []
        try:
            entry = _vector_entry(lesson_id, agent_name, category, title, content)
            await asyncio.to_thread(
                self.vector_store.add,
                collection=self._collection_name(agent_name),
                ids=[lesson_id],
                documents=[entry["document"]],
                metadatas=[entry["metadata"]],
            )
        except Exception as e:
            # The row stands, so "stored" is true -- but search and the
            # duplicate check read only the vectors and will never see it.
            logger.warning(f"VectorStore add failed: {e}")
            self._index_lost(agent_name)  # the next query heals it
            warnings.append(f"Not in the semantic index ({_reason(e)}): search and the "
                            "duplicate check miss this lesson until the store works again; list shows it.")

        logger.info(f"Stored lesson {lesson_id} for agent '{agent_name}': {title}")
        result: Dict[str, Any] = {
            "status": "stored",
            "lesson_id": lesson_id,
            "agent_name": agent_name,
            "title": title,
            "lesson_status": status,
        }
        if warnings:
            result["warnings"] = warnings
        return result

    async def search_lessons(
        self,
        query: str,
        agent_name: Optional[str] = None,
        category: Optional[str] = None,
        status: Optional[str] = "active",
        limit: int = 10,
    ) -> Dict[str, Any]:
        """Semantic search for lessons using VectorStore."""
        # Determine which agents to search
        if agent_name:
            agents_to_search = [agent_name]
        else:
            conn = self._get_connection()
            try:
                rows = conn.execute("SELECT DISTINCT agent_name FROM lessons").fetchall()
                agents_to_search = [r[0] for r in rows]
            finally:
                conn.close()

        # A status or category filter applies to the rows, after the vectors are
        # ranked: taking only the `limit` closest first left out every match
        # behind them -- "no active lesson" where the closest were drafts.
        # Filtered, every vector of the agent is ranked.
        sizes: Dict[str, int] = {}
        if status or category:
            conn = self._get_connection()
            try:
                sizes = dict(conn.execute("SELECT agent_name, COUNT(*) FROM lessons GROUP BY agent_name").fetchall())
            finally:
                conn.close()

        all_results: List[Dict[str, Any]] = []
        failed: List[str] = []
        for agent in agents_to_search:
            try:
                await self._heal_index(agent)
                results = await asyncio.to_thread(
                    self.vector_store.query,
                    collection=self._collection_name(agent),
                    query_text=query,
                    n_results=max(limit, sizes.get(agent, 0)),
                    include=["documents", "metadatas", "distances"],
                )
                if results["ids"] and len(results["ids"][0]) > 0:
                    for i in range(len(results["ids"][0])):
                        lid = results["ids"][0][i]
                        distance = results["distances"][0][i]
                        similarity = max(0.0, min(1.0, 1.0 - (distance / 2.0)))
                        all_results.append({
                            "lesson_id": lid,
                            "agent_name": agent,
                            "similarity": round(similarity, 3),
                        })
            except Exception as e:
                logger.warning(f"VectorStore query for {agent} failed: {e}")
                failed.append(f"{agent}: {_reason(e)}")

        # Sort by similarity; the top N are taken after the filter
        all_results.sort(key=lambda r: r["similarity"], reverse=True)
        top_ids = [r["lesson_id"] for r in (all_results if status or category else all_results[:limit])]

        if not top_ids:
            if failed:
                # "count 0" would read as "no such lesson" -- it is "not searched".
                return {"error": f"The semantic search failed ({'; '.join(failed[:3])}). "
                                 "List the lessons instead."}
            return {"query": query, "results": [], "count": 0}

        # Fetch full lesson data from SQLite
        conn = self._get_connection()
        try:
            placeholders = ",".join("?" * len(top_ids))
            sql = f"SELECT * FROM lessons WHERE lesson_id IN ({placeholders})"
            params: list[Any] = list(top_ids)
            if status:
                sql += " AND status = ?"
                params.append(status)
            if category:
                sql += " AND category = ?"
                params.append(category)
            rows = conn.execute(sql, params).fetchall()
        finally:
            conn.close()

        # Build results with similarity scores
        lessons_by_id = {dict(r)["lesson_id"]: dict(r) for r in rows}
        results = []
        for r in all_results:
            lesson = lessons_by_id.get(r["lesson_id"])
            if lesson and len(results) < limit:
                lesson["similarity"] = r["similarity"]
                lesson["tags"] = _tags(lesson.get("tags"))
                _drop_unset_pin(lesson)
                results.append(lesson)

        answer: Dict[str, Any] = {"query": query, "results": results, "count": len(results)}
        if failed:
            answer["warnings"] = [f"Not searched: {'; '.join(failed[:3])}"]
        return answer

    async def list_lessons(
        self,
        agent_name: Optional[str] = None,
        status: Optional[str] = None,
        category: Optional[str] = None,
        sort_by: str = "priority",
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """List lessons with filtering and pagination."""
        conn = self._get_connection()
        try:
            sql = "SELECT * FROM lessons WHERE 1=1"
            params: list[Any] = []
            if agent_name:
                sql += " AND agent_name = ?"
                params.append(agent_name)
            if status:
                sql += " AND status = ?"
                params.append(status)
            if category:
                sql += " AND category = ?"
                params.append(category)

            # Count total
            count_sql = sql.replace("SELECT *", "SELECT COUNT(*)")
            total = conn.execute(count_sql, params).fetchone()[0]

            # Sort
            sort_map = {
                "priority": "priority DESC, confidence DESC",
                "confidence": "confidence DESC",
                "evidence": "evidence_count DESC",
                "created": "created_at DESC",
                "updated": "updated_at DESC",
                "applied": "last_applied_at DESC NULLS LAST",
            }
            order = sort_map.get(sort_by, "priority DESC")
            sql += f" ORDER BY {order} LIMIT ? OFFSET ?"
            params.extend([limit, offset])

            rows = conn.execute(sql, params).fetchall()
            lessons = []
            for r in rows:
                lesson = dict(r)
                lesson["tags"] = _tags(lesson.get("tags"))
                _drop_unset_pin(lesson)
                lessons.append(lesson)

            return {"lessons": lessons, "total": total, "limit": limit, "offset": offset}
        finally:
            conn.close()

    async def get_lesson(self, lesson_id: str) -> Optional[Dict[str, Any]]:
        """Get a single lesson by ID with evidence summary."""
        conn = self._get_connection()
        try:
            row = conn.execute("SELECT * FROM lessons WHERE lesson_id = ?", (lesson_id,)).fetchone()
            if not row:
                return None
            lesson = dict(row)
            lesson["tags"] = _tags(lesson.get("tags"))
            lesson["context_filter"] = json.loads(lesson.get("context_filter", "{}"))

            # Get evidence summary
            evidence = conn.execute(
                """SELECT evidence_type, COUNT(*) as cnt
                   FROM lesson_evidence WHERE lesson_id = ?
                   GROUP BY evidence_type""",
                (lesson_id,),
            ).fetchall()
            lesson["evidence_summary"] = {r["evidence_type"]: r["cnt"] for r in evidence}

            return lesson
        finally:
            conn.close()

    async def update_lesson(self, lesson_id: str, by_person: bool = False, **updates: Any) -> Dict[str, Any]:
        """Update a lesson's fields.

        `by_person`: the panel, a person's hand. A lesson a person saves as inactive stays so
        whatever evidence comes; an agent's update is the model's judgement, which evidence
        may overrule, as it does the system's."""
        allowed = {"title", "content", "category", "priority", "status", "confidence",
                    "tags", "context_filter", "expires_at", "agent_name", "source_type"}
        to_update = {k: v for k, v in updates.items() if k in allowed and v is not None}
        if not to_update:
            return {"error": "No valid fields to update."}

        # Get old lesson data before update (needed for agent_name migration)
        conn = self._get_connection()
        try:
            old_lesson = conn.execute(
                "SELECT agent_name, title, content, category, tags, inactive_by_person FROM lessons WHERE lesson_id = ?",
                (lesson_id,),
            ).fetchone()
            if not old_lesson:
                return {"error": f"Lesson '{lesson_id}' not found."}
            if old_lesson["inactive_by_person"] and not by_person and to_update.get("status") not in (None, "inactive"):
                return {"error": f"A person switched lesson '{lesson_id}' off in the panel; only the panel can switch it on again."}
            old_agent_name = old_lesson["agent_name"]
            old_text = (old_lesson["title"], old_lesson["content"])
            old_category = old_lesson["category"]
            old_tags = _tags(old_lesson["tags"])
        finally:
            conn.close()

        # The outside-content mark stays: an agent's update neither drops it (an injected lesson could ask for
        # that) nor rewrites any prompt-rendered field in a run that read outside content without it. Only a person removes it.
        rewritten = (
            any(key in to_update and to_update[key] != old
                for key, old in (("title", old_text[0]), ("content", old_text[1]), ("category", old_category)))
            or ("tags" in to_update and _tags(to_update["tags"]) != old_tags)
        )
        if not by_person and (OUTSIDE_CONTENT_TAG in old_tags or (rewritten and outside_content_read())):
            kept = _tags(to_update.get("tags", old_tags))
            if OUTSIDE_CONTENT_TAG not in kept:
                to_update["tags"] = kept + [OUTSIDE_CONTENT_TAG]

        # A person saving it inactive pins it, any other status forgets the pin; an agent
        # setting it inactive leaves the pin as it was (none, unless inactive already).
        status = to_update.get("status")
        if status and (by_person or status != "inactive"):
            to_update["inactive_by_person"] = int(by_person and status == "inactive")

        if "tags" in to_update:
            to_update["tags"] = json.dumps(_tags(to_update["tags"]))
        if "priority" in to_update:
            to_update["priority"] = _priority(to_update["priority"])

        if "context_filter" in to_update and isinstance(to_update["context_filter"], dict):
            to_update["context_filter"] = json.dumps(to_update["context_filter"])
        to_update["updated_at"] = datetime.now(UTC).isoformat()

        set_clause = ", ".join(f"{k} = ?" for k in to_update)
        values = list(to_update.values()) + [lesson_id]

        conn = self._get_connection()
        try:
            conn.execute(f"UPDATE lessons SET {set_clause} WHERE lesson_id = ?", values)
            conn.commit()
        finally:
            conn.close()

        # Re-index when what the vector is made of changed. Not when the key is
        # merely there: the panel sends every field on every save, and each
        # re-embedded an unchanged text -- with the store down, warning that
        # search no longer sees a lesson it saw all along.
        warnings: List[str] = []
        agent_name_changed = "agent_name" in updates and updates["agent_name"] != old_agent_name
        text_changed = (to_update.get("title", old_text[0]), to_update.get("content", old_text[1])) != old_text
        if text_changed or agent_name_changed:
            lesson = await self.get_lesson(lesson_id)
            if lesson:
                new_agent_name = lesson["agent_name"]
                entry = _vector_entry(lesson_id, new_agent_name, lesson["category"], lesson["title"],
                                      lesson["content"])

                try:
                    # Add/update in the (new) collection first: deleting from
                    # the old one before an add that then failed left the
                    # lesson in no index at all.
                    await asyncio.to_thread(
                        self.vector_store.add,
                        collection=self._collection_name(new_agent_name),
                        ids=[lesson_id],
                        documents=[entry["document"]],
                        metadatas=[entry["metadata"]],
                    )
                    # Two names can share a collection (web-research, web_research):
                    # the delete would then remove the vector just written.
                    if agent_name_changed and (self._collection_name(old_agent_name)
                                               != self._collection_name(new_agent_name)):
                        try:
                            await asyncio.to_thread(
                                self.vector_store.delete,
                                collection=self._collection_name(old_agent_name),
                                ids=[lesson_id],
                            )
                        except Exception as e:
                            logger.debug(f"VectorStore delete from old collection failed: {e}")
                            self._index_lost(old_agent_name)
                except Exception as e:
                    logger.warning(f"VectorStore re-index failed: {e}")
                    self._index_lost(new_agent_name)
                    if agent_name_changed:  # its vector stays there until a heal of the old agent
                        self._index_lost(old_agent_name)
                    warnings.append(f"Not re-indexed ({_reason(e)}): search and the duplicate "
                                    "check do not see this version of the lesson.")

        result: Dict[str, Any] = {"status": "updated", "lesson_id": lesson_id,
                                  "updated_fields": list(updates.keys())}
        if warnings:
            result["warnings"] = warnings
        return result

    async def delete_lesson(self, lesson_id: str) -> Dict[str, Any]:
        """Delete a lesson from SQLite + VectorStore."""
        conn = self._get_connection()
        try:
            row = conn.execute("SELECT agent_name FROM lessons WHERE lesson_id = ?", (lesson_id,)).fetchone()
            if not row:
                return {"error": f"Lesson '{lesson_id}' not found."}
            agent_name = row["agent_name"]
            conn.execute("DELETE FROM lessons WHERE lesson_id = ?", (lesson_id,))
            conn.commit()
        finally:
            conn.close()

        try:
            await asyncio.to_thread(
                self.vector_store.delete,
                collection=self._collection_name(agent_name),
                ids=[lesson_id],
            )
        except Exception as e:
            logger.debug(f"VectorStore delete failed (non-critical): {e}")
            self._index_lost(agent_name)

        return {"status": "deleted", "lesson_id": lesson_id}

    async def cleanup_lessons(
        self,
        older_than_days: Optional[int] = None,
        max_evidence_count: Optional[int] = None,
        max_confidence: Optional[float] = None,
        status: Optional[str] = None,
        agent_name: Optional[str] = None,
        dry_run: bool = True,
        lesson_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Bulk-delete lessons matching filter criteria.

        Args:
            older_than_days: Delete lessons created more than N days ago.
            max_evidence_count: Delete lessons with evidence_count <= N.
            max_confidence: Delete lessons with confidence <= threshold.
            status: Only target lessons with this status.
            agent_name: Only target lessons for this agent.
            dry_run: If True, return matching lessons without deleting.
            lesson_ids: Only among these lessons (those a preview showed).

        Returns:
            Dict with matched count, deleted count, and lesson details.
        """
        conn = self._get_connection()
        try:
            sql = "SELECT lesson_id, agent_name, title, status, confidence, evidence_count, created_at FROM lessons WHERE 1=1"
            params: list[Any] = []

            if older_than_days is not None:
                cutoff = (datetime.now(UTC) - timedelta(days=older_than_days)).isoformat()
                sql += " AND created_at < ?"
                params.append(cutoff)

            if max_evidence_count is not None:
                sql += " AND evidence_count <= ?"
                params.append(max_evidence_count)

            if max_confidence is not None:
                sql += " AND confidence <= ?"
                params.append(max_confidence)

            if status:
                sql += " AND status = ?"
                params.append(status)

            if agent_name:
                sql += " AND agent_name = ?"
                params.append(agent_name)

            if lesson_ids is not None:
                sql += f" AND lesson_id IN ({','.join('?' * len(lesson_ids))})"
                params.extend(lesson_ids)

            rows = conn.execute(sql, params).fetchall()
            matched = [dict(r) for r in rows]

            if dry_run:
                return {
                    "dry_run": True,
                    "matched_count": len(matched),
                    "lessons": matched,
                }

            if not matched:
                return {"dry_run": False, "deleted_count": 0, "lessons": []}

            # Group by agent for vectorstore cleanup
            by_agent: Dict[str, list[str]] = {}
            ids_to_delete = []
            for lesson in matched:
                ids_to_delete.append(lesson["lesson_id"])
                agent = lesson["agent_name"]
                by_agent.setdefault(agent, []).append(lesson["lesson_id"])

            # Delete from DB
            placeholders = ",".join("?" * len(ids_to_delete))
            conn.execute(f"DELETE FROM lesson_evidence WHERE lesson_id IN ({placeholders})", ids_to_delete)
            conn.execute(f"DELETE FROM lesson_applications WHERE lesson_id IN ({placeholders})", ids_to_delete)
            conn.execute(f"DELETE FROM lessons WHERE lesson_id IN ({placeholders})", ids_to_delete)
            conn.commit()

            # Delete from VectorStore per agent collection
            for agent, lesson_ids in by_agent.items():
                try:
                    await asyncio.to_thread(
                        self.vector_store.delete,
                        collection=self._collection_name(agent),
                        ids=lesson_ids,
                    )
                except Exception as e:
                    logger.debug(f"VectorStore cleanup for agent '{agent}' failed (non-critical): {e}")
                    self._index_lost(agent)

            return {
                "dry_run": False,
                "deleted_count": len(matched),
                "lessons": matched,
            }
        finally:
            conn.close()

    async def add_evidence(
        self,
        lesson_id: str,
        session_id: str,
        agent_name: str,
        evidence_type: str = "confirm",
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Add evidence for/against a lesson and recalculate confidence."""
        # Validate evidence_type
        if evidence_type not in VALID_EVIDENCE_TYPES:
            return {
                "error": f"Invalid evidence_type '{evidence_type}'. Must be one of: {', '.join(sorted(VALID_EVIDENCE_TYPES))}"
            }
        
        conn = self._get_connection()
        try:
            conn.execute("BEGIN IMMEDIATE")  # the check below and the insert as one
            row = conn.execute("SELECT * FROM lessons WHERE lesson_id = ?", (lesson_id,)).fetchone()
            if not row:
                return {"error": f"Lesson '{lesson_id}' not found."}

            now = datetime.now(UTC).isoformat()
            # One evidence of a kind per lesson and session: a session read
            # again (the extraction, when a duplicate check failed or its
            # anchor was compacted away) or a lesson confirmed twice in one
            # conversation is one observation, not two.
            # Nor does the session a lesson came from confirm it: read again,
            # it would vouch for what it said itself.
            own = evidence_type == "confirm" and row["source_session"] == session_id
            if own or conn.execute(
                    "SELECT 1 FROM lesson_evidence WHERE lesson_id = ? AND session_id = ? AND evidence_type = ?",
                    (lesson_id, session_id, evidence_type)).fetchone():
                return {
                    "status": "evidence_exists",
                    "lesson_id": lesson_id,
                    "evidence_type": evidence_type,
                    "new_confidence": round(row["confidence"], 3),
                    "evidence_count": row["evidence_count"],
                }
            try:
                conn.execute(
                    """INSERT INTO lesson_evidence (lesson_id, session_id, agent_name, evidence_type, description)
                       VALUES (?, ?, ?, ?, ?)""",
                    (lesson_id, session_id, agent_name, evidence_type, description),
                )
            except sqlite3.IntegrityError as e:
                error_msg = str(e)
                if "evidence_type" in error_msg:
                    return {"error": f"Database constraint error: Invalid evidence_type. Must be one of: {', '.join(sorted(VALID_EVIDENCE_TYPES))}"}
                return {"error": f"Database integrity error: {error_msg}"}
            # Update counts and recalculate confidence
            evidence_count = conn.execute(
                "SELECT COUNT(*) FROM lesson_evidence WHERE lesson_id = ?", (lesson_id,)
            ).fetchone()[0]
            new_confidence = self._calculate_confidence(conn, lesson_id, dict(row))

            update_fields: Dict[str, Any] = {
                "evidence_count": evidence_count,
                "confidence": new_confidence,
                "updated_at": now,
            }
            if evidence_type == "confirm":
                update_fields["last_confirmed_at"] = now

            # Auto-activate/deactivate based on confidence
            current_status = row["status"]
            if new_confidence < AUTO_DEACTIVATE_THRESHOLD and current_status == "active":
                update_fields["status"] = "inactive"
            elif (new_confidence >= AUTO_REACTIVATE_THRESHOLD and current_status == "inactive"
                  and not row["inactive_by_person"]):
                update_fields["status"] = "active"

            set_clause = ", ".join(f"{k} = ?" for k in update_fields)
            conn.execute(
                f"UPDATE lessons SET {set_clause} WHERE lesson_id = ?",
                list(update_fields.values()) + [lesson_id],
            )
            conn.commit()
            return {
                "status": "evidence_added",
                "lesson_id": lesson_id,
                "evidence_type": evidence_type,
                "new_confidence": round(new_confidence, 3),
                "evidence_count": evidence_count,
            }
        finally:
            conn.close()

    def _calculate_confidence(self, conn: sqlite3.Connection, lesson_id: str, lesson: dict) -> float:
        """Calculate confidence score based on evidence and effectiveness.

        Uses asymptotic curve on net evidence (confirms - contradicts) so that
        each additional confirm gradually increases confidence (diminishing
        returns) instead of the old ratio-based formula which stayed flat
        once the first confirm was recorded.

        Evidence factor range: 0.5 (all contradicts) → 1.0 (no evidence) → 1.5 (many confirms)

        Examples for reflection (base=0.5):
            0 evidence → 0.500
            1 confirm  → 0.583
            3 confirms → 0.650
            5 confirms → 0.679
           10 confirms → 0.708
        """
        source_type = lesson.get("source_type", "auto")
        base = CONFIDENCE_BASE.get(source_type, 0.5)

        confirms = conn.execute(
            "SELECT COUNT(*) FROM lesson_evidence WHERE lesson_id = ? AND evidence_type = 'confirm'",
            (lesson_id,),
        ).fetchone()[0]
        contradicts = conn.execute(
            "SELECT COUNT(*) FROM lesson_evidence WHERE lesson_id = ? AND evidence_type = 'contradict'",
            (lesson_id,),
        ).fetchone()[0]

        # Evidence factor: asymptotic curve on net evidence (confirms - contradicts)
        # Each additional confirm/contradict has diminishing effect (1/(1+n*k) decay)
        total_evidence = confirms + contradicts
        if total_evidence == 0:
            evidence_factor = 1.0
        else:
            net = confirms - contradicts
            # Asymptotic approach: 0→0 at net=0, approaches ±0.5 at large |net|
            if net >= 0:
                evidence_factor = 1.0 + 0.5 * (1.0 - 1.0 / (1.0 + net * 0.5))
            else:
                evidence_factor = 1.0 - 0.5 * (1.0 - 1.0 / (1.0 + abs(net) * 0.5))

        eff = lesson.get("effectiveness")
        effectiveness_factor = (0.5 + 0.5 * eff) if eff is not None else 1.0

        return min(1.0, base * evidence_factor * effectiveness_factor)

    async def record_application(
        self,
        lesson_id: str,
        session_id: str,
        agent_name: str,
    ) -> None:
        """Record that a lesson was applied (injected into prompt).

        In a worker thread: it runs from the pre_llm_call hook, and a busy
        database would otherwise stall the event loop for every session.
        """
        def write() -> None:
            conn = self._get_connection()
            try:
                now = datetime.now(UTC).isoformat()
                conn.execute(
                    "INSERT INTO lesson_applications (lesson_id, session_id, agent_name) VALUES (?, ?, ?)",
                    (lesson_id, session_id, agent_name),
                )
                conn.execute(
                    "UPDATE lessons SET application_count = application_count + 1, last_applied_at = ?, updated_at = ? WHERE lesson_id = ?",
                    (now, now, lesson_id),
                )
                conn.commit()
            finally:
                conn.close()

        await asyncio.to_thread(write)

    async def get_active_lessons_for_agent(
        self,
        agent_name: str,
        min_confidence: float = 0.3,
        max_lessons: int = 15,
        categories: Optional[List[str]] = None,
        exclude_categories: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Get active lessons for injection into system prompt."""
        conn = self._get_connection()
        try:
            sql = "SELECT * FROM lessons WHERE agent_name = ? AND status = 'active' AND confidence >= ?"
            params: list[Any] = [agent_name, min_confidence]
            if categories:
                placeholders = ",".join("?" * len(categories))
                sql += f" AND category IN ({placeholders})"
                params.extend(categories)
            if exclude_categories:
                placeholders = ",".join("?" * len(exclude_categories))
                sql += f" AND category NOT IN ({placeholders})"
                params.extend(exclude_categories)
            sql += " ORDER BY evidence_count DESC, confidence DESC, priority DESC LIMIT ?"
            params.append(max_lessons)
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    async def get_stats(self, agent_name: Optional[str] = None) -> Dict[str, Any]:
        """Get dashboard statistics."""
        conn = self._get_connection()
        try:
            where = "WHERE agent_name = ?" if agent_name else ""
            params: list[Any] = [agent_name] if agent_name else []
            total = conn.execute(f"SELECT COUNT(*) FROM lessons {where}", params).fetchone()[0]
            by_status = conn.execute(
                f"SELECT status, COUNT(*) as cnt FROM lessons {where} GROUP BY status", params
            ).fetchall()
            by_category = conn.execute(
                f"SELECT category, COUNT(*) as cnt FROM lessons {where} GROUP BY category", params
            ).fetchall()
            agents = conn.execute("SELECT DISTINCT agent_name FROM lessons").fetchall()

            return {
                "total": total,
                "by_status": {r["status"]: r["cnt"] for r in by_status},
                "by_category": {r["category"]: r["cnt"] for r in by_category},
                "agents": [r["agent_name"] for r in agents],
                "agent_count": len(agents),
            }
        finally:
            conn.close()

    async def list_categories(self) -> List[Dict[str, Any]]:
        """List all categories."""
        conn = self._get_connection()
        try:
            rows = conn.execute("SELECT * FROM categories ORDER BY sort_order").fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    # ==========================================================================
    # Consolidation (LLM-powered merge of similar lessons)
    # ==========================================================================

    async def check_duplicate(
        self, agent_name: str, title: str, content: str
    ) -> DeduplicationResult:
        """Check if a similar lesson already exists using VectorStore."""
        try:
            await self._heal_index(agent_name)
            candidate_text = f"{title}. {content}"
            results = await asyncio.to_thread(
                self.vector_store.query,
                collection=self._collection_name(agent_name),
                query_text=candidate_text,
                n_results=3,
                include=["metadatas", "distances"],
            )
            if results["ids"] and len(results["ids"][0]) > 0:
                distance = results["distances"][0][0]
                similarity = max(0.0, min(1.0, 1.0 - (distance / 2.0)))
                if similarity >= self.dedup_similarity_threshold:
                    existing_id = results["metadatas"][0][0].get("lesson_id", results["ids"][0][0])
                    action = "confirm" if similarity >= self.exact_duplicate_threshold else "merge"
                    return DeduplicationResult(
                        is_duplicate=True,
                        existing_lesson_id=existing_id,
                        similarity=similarity,
                        action=action,
                    )
        except Exception as e:
            # Not "no duplicate": the check did not run, and a caller that
            # stores anyway has to say so.
            logger.warning(f"Dedup check failed: {e}")
            return DeduplicationResult(is_duplicate=False, action="create", error=_reason(e))

        return DeduplicationResult(is_duplicate=False, action="create")

    # ==========================================================================
    # MCP Tool Implementation (execute method dispatched by schema mixin)
    # ==========================================================================
