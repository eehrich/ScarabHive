"""Merging near-duplicate lessons: similar clusters, the LLM's verdict on a cluster, the merge."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import UTC, datetime
from typing import Any, Dict, List, Optional

from agent_system.utils.json_utils import repair_json

from .base import MAX_CONTENT, MAX_TITLE, _priority, _reason, _tags
from .models import (
    OUTSIDE_CONTENT_TAG,
)
from .repository import LessonRepository

logger = logging.getLogger(__name__)


class LessonConsolidation(LessonRepository):
    """Merging near-duplicate lessons: similar clusters, the LLM's verdict on a cluster, the merge."""

    async def consolidate_lessons(
        self,
        agent_name: Optional[str] = None,
        similarity_threshold: Optional[float] = None,
        dry_run: bool = False,
        progress_callback: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Find and merge similar lessons using LLM evaluation.

        1. Fetch all non-archived lessons (per agent or globally)
        2. Find clusters of similar lessons via VectorStore
        3. LLM evaluates each cluster: best title/content, merge recommendation
        4. Merge: keep primary, delete duplicates, move their evidence to it

        Returns summary of actions taken.
        """
        threshold = similarity_threshold or self.dedup_similarity_threshold

        # Determine agents to process
        if agent_name:
            agents_to_process = [agent_name]
        else:
            conn = self._get_connection()
            try:
                rows = conn.execute("SELECT DISTINCT agent_name FROM lessons WHERE status != 'archived'").fetchall()
                agents_to_process = [r[0] for r in rows]
            finally:
                conn.close()

        total_clusters = 0
        total_merged = 0
        total_skipped = 0
        merge_details: List[Dict[str, Any]] = []
        unscanned: List[str] = []  # agents whose lessons could not be compared at all

        async def _progress(phase: str, message: str, percent: int) -> None:
            if progress_callback:
                await progress_callback({"type": "progress", "phase": phase, "message": message, "percent": min(100, max(0, percent))})

        await _progress("init", f"Starting consolidation for {len(agents_to_process)} agent(s)...", 5)

        agent_idx = 0
        for agent in agents_to_process:
            agent_idx += 1
            agent_base_pct = 5 + int(90 * (agent_idx - 1) / max(1, len(agents_to_process)))
            agent_range_pct = int(90 / max(1, len(agents_to_process)))

            await _progress("scan", f"Scanning agent '{agent}' for similar lessons...", agent_base_pct)
            try:
                clusters = await self._find_similar_clusters(agent, threshold)
            except Exception as e:
                unscanned.append(f"{agent}: {_reason(e)}")
                continue
            if not clusters:
                continue

            total_clusters += len(clusters)
            await _progress("scan", f"Agent '{agent}': found {len(clusters)} cluster(s)", agent_base_pct + 5)

            cluster_idx = 0
            for cluster in clusters:
                cluster_idx += 1
                cluster_pct = agent_base_pct + int(agent_range_pct * cluster_idx / max(1, len(clusters)))

                if len(cluster) < 2:
                    continue

                await _progress("evaluate", f"Agent '{agent}': evaluating cluster {cluster_idx}/{len(clusters)} ({len(cluster)} lessons)...", cluster_pct)

                # Fetch full lesson data for cluster
                conn = self._get_connection()
                try:
                    placeholders = ",".join("?" * len(cluster))
                    rows = conn.execute(
                        f"SELECT * FROM lessons WHERE lesson_id IN ({placeholders})",
                        cluster,
                    ).fetchall()
                    lessons = [dict(r) for r in rows]
                finally:
                    conn.close()

                if len(lessons) < 2:
                    continue

                # Ask LLM to evaluate the cluster
                evaluation = await self._llm_evaluate_cluster(lessons)

                if not evaluation:
                    total_skipped += 1
                    merge_details.append({
                        "action": "skipped",
                        "reason": "LLM evaluation failed",
                        "lessons": [lesson["lesson_id"] for lesson in lessons],
                    })
                    continue

                groups = evaluation.get("groups", [])
                keep_separate = evaluation.get("keep_separate", [])

                if not groups:
                    total_skipped += 1
                    merge_details.append({
                        "action": "skipped",
                        "reason": evaluation.get("reason", "LLM decided not to merge"),
                        "lessons": [lesson["lesson_id"] for lesson in lessons],
                    })
                    continue

                lessons_by_id = {lesson["lesson_id"]: lesson for lesson in lessons}

                for group in groups:
                    merge_ids = group.get("merge_ids", [])
                    if len(merge_ids) < 2:
                        continue

                    group_lessons = [lessons_by_id[mid] for mid in merge_ids if mid in lessons_by_id]
                    if len(group_lessons) < 2:
                        continue

                    if dry_run:
                        merge_details.append({
                            "action": "would_merge",
                            "primary_id": group.get("primary_id"),
                            "merged_title": group.get("title"),
                            "deleted": [mid for mid in merge_ids if mid != group.get("primary_id")],
                            "reason": group.get("reason", ""),
                        })
                        total_merged += len(group_lessons) - 1
                    else:
                        result = await self._execute_merge(
                            agent=agent,
                            lessons=group_lessons,
                            merge_decision=group,
                        )
                        merge_details.append(result)
                        total_merged += result.get("deleted_count", 0)

                if keep_separate:
                    merge_details.append({
                        "action": "kept_separate",
                        "lessons": keep_separate,
                        "reason": evaluation.get("reason", ""),
                    })

        await _progress("done", f"Consolidation complete: {total_merged} lessons merged, {total_skipped} clusters skipped", 100)

        answer: Dict[str, Any] = {
            "status": "completed",
            "agents_processed": len(agents_to_process),
            "clusters_found": total_clusters,
            "lessons_merged": total_merged,
            "clusters_skipped": total_skipped,
            "dry_run": dry_run,
            "details": merge_details,
        }
        if unscanned:
            answer["warnings"] = [f"Not scanned for similar lessons: {'; '.join(unscanned[:3])}"]
        return answer

    async def _find_similar_clusters(
        self, agent_name: str, threshold: float
    ) -> List[List[str]]:
        """Find clusters of similar lessons for an agent using VectorStore."""
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT lesson_id, title, content FROM lessons "
                "WHERE agent_name = ? AND status != 'archived'",
                (agent_name,),
            ).fetchall()
            lessons = [dict(r) for r in rows]
        finally:
            conn.close()

        if len(lessons) < 2:
            return []
        await self._heal_index(agent_name)

        # Build adjacency: for each lesson, find similar ones
        adjacency: Dict[str, set] = {lesson["lesson_id"]: set() for lesson in lessons}
        failures: List[Exception] = []

        for lesson in lessons:
            try:
                query_text = f"{lesson['title']}. {lesson['content']}"
                results = await asyncio.to_thread(
                    self.vector_store.query,
                    collection=self._collection_name(agent_name),
                    query_text=query_text,
                    n_results=min(10, len(lessons)),
                    include=["metadatas", "distances"],
                )
                if results["ids"] and results["ids"][0]:
                    for i, rid in enumerate(results["ids"][0]):
                        if rid == lesson["lesson_id"]:
                            continue
                        if rid not in adjacency:
                            continue  # archived or unknown lesson in VectorStore
                        distance = results["distances"][0][i]
                        similarity = max(0.0, min(1.0, 1.0 - (distance / 2.0)))
                        if similarity >= threshold:
                            adjacency[lesson["lesson_id"]].add(rid)
                            adjacency[rid].add(lesson["lesson_id"])
            except Exception as e:
                # One failed query costs little: similarity is symmetric, the
                # other lessons' queries still find this one.
                logger.warning(f"Similarity query failed for {lesson['lesson_id']}: {e}")
                failures.append(e)
        if failures and len(failures) == len(lessons):
            # Nothing was compared -- "no cluster" would read as "no similar lessons".
            raise failures[0]

        # Union-Find to build clusters
        parent: Dict[str, str] = {lid: lid for lid in adjacency}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for lid, neighbors in adjacency.items():
            for nid in neighbors:
                union(lid, nid)

        # Group by root
        groups: Dict[str, List[str]] = {}
        for lid in adjacency:
            root = find(lid)
            groups.setdefault(root, []).append(lid)

        # Only return clusters with 2+ lessons
        return [members for members in groups.values() if len(members) >= 2]

    async def _llm_evaluate_cluster(
        self, lessons: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Use LLM to evaluate a cluster of similar lessons and decide on merging.
        
        If the cluster is too large for one LLM call, it is split into
        sub-clusters that each fit the token budget.
        """
        # Check total size and split if needed
        total_chars = sum(
            len(lesson.get('title', '')) + len(lesson.get('content', '')) + 120  # 120 for metadata
            for lesson in lessons
        )
        if total_chars > self.MAX_CLUSTER_CHARS and len(lessons) > 2:
            logger.info(
                f"Cluster too large ({total_chars} chars, {len(lessons)} lessons), "
                f"splitting into sub-clusters"
            )
            return await self._evaluate_large_cluster(lessons)

        return await self._llm_evaluate_cluster_single(lessons)

    async def _evaluate_large_cluster(
        self, lessons: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Split a large cluster into sub-clusters and evaluate each."""
        # Split into chunks that fit the token budget
        sub_clusters: List[List[Dict[str, Any]]] = []
        current_chunk: List[Dict[str, Any]] = []
        current_chars = 0

        for lesson in lessons:
            lesson_chars = len(lesson.get('title', '')) + len(lesson.get('content', '')) + 120
            if current_chars + lesson_chars > self.MAX_CLUSTER_CHARS and current_chunk:
                sub_clusters.append(current_chunk)
                current_chunk = []
                current_chars = 0
            current_chunk.append(lesson)
            current_chars += lesson_chars

        if current_chunk:
            sub_clusters.append(current_chunk)

        # Evaluate each sub-cluster
        combined_groups: List[Dict[str, Any]] = []
        combined_keep_separate: List[str] = []

        for sub in sub_clusters:
            if len(sub) < 2:
                combined_keep_separate.extend(lesson['lesson_id'] for lesson in sub)
                continue
            result = await self._llm_evaluate_cluster_single(sub)
            if result:
                combined_groups.extend(result.get('groups', []))
                combined_keep_separate.extend(result.get('keep_separate', []))
            else:
                combined_keep_separate.extend(lesson['lesson_id'] for lesson in sub)

        return {
            'groups': combined_groups,
            'keep_separate': combined_keep_separate,
            'reason': f'Large cluster split into {len(sub_clusters)} sub-clusters',
        }

    async def _llm_evaluate_cluster_single(
        self, lessons: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Use LLM to evaluate a single cluster of similar lessons."""
        try:
            from agent_system.llm.factory import close_client, create_llm_from_profile
            from agent_system.llm.models import ChatMessage as CM

            system_config = getattr(self, "_system_config", None)
            if not system_config:
                logger.warning("No system_config for LLM consolidation")
                return None

            llm = create_llm_from_profile(config=system_config, llm_profile=self.consolidation_llm_profile)

            # Build prompt with lesson details
            lessons_text = ""
            for lesson in lessons:
                lessons_text += (
                    f"\n---\n"
                    f"ID: {lesson['lesson_id']}\n"
                    f"Title: {lesson['title']}\n"
                    f"Content: {lesson['content']}\n"
                    f"Status: {lesson['status']} | Priority: {lesson['priority']} | "
                    f"Confidence: {lesson['confidence']:.2f} | Evidence: {lesson['evidence_count']} | "
                    f"Applications: {lesson['application_count']}\n"
                    f"Category: {lesson['category']} | Source: {lesson['source_type']}\n"
                )

            system_prompt = (
                "You are a lesson consolidation assistant. You evaluate groups of similar lessons "
                "and decide which ones should be merged.\n\n"
                "Rules:\n"
                "- Only merge if lessons truly cover the same insight or topic\n"
                "- Keep the best version: clearest title, most comprehensive content\n"
                "- Preserve important nuances from all lessons in the merged content\n"
                "- Pick the lesson with the highest evidence/confidence as the primary\n"
                "- If lessons are similar but cover DIFFERENT aspects, put them in separate groups or leave them alone\n"
                "- You can create multiple merge groups from one set of lessons\n\n"
                "- remove IDs or concreate details from the prompt, and focus on the core insight\n"
                "- save tokens by being concise, but keep the core meaning and insight of the lesson.\n"
                "Output valid JSON with a list of merge groups:\n"
                "```json\n"
                '{\n'
                '  "groups": [\n'
                '    {\n'
                '      "merge_ids": ["id1", "id2"],\n'
                '      "primary_id": "id1",\n'
                '      "title": "Best merged title (max 200 chars)",\n'
                '      "content": "Best merged content (max 2000 chars)",\n'
                '      "category": "best category",\n'
                '      "priority": 5,\n'
                '      "reason": "Why these belong together"\n'
                '    }\n'
                '  ],\n'
                '  "keep_separate": ["id3"],\n'
                '  "reason": "Overall explanation"\n'
                '}\n'
                "```\n"
                "Rules for groups:\n"
                "- Each group must have at least 2 lesson IDs in merge_ids\n"
                "- A lesson ID must appear in exactly one group or in keep_separate\n"
                "- If nothing should be merged, return {\"groups\": [], \"keep_separate\": [...all ids...], \"reason\": \"...\"}\n"
                "Return ONLY the JSON."
            )

            user_prompt = f"Evaluate these {len(lessons)} similar lessons and decide if they should be merged:\n{lessons_text}"

            messages = [
                CM(role="system", content=system_prompt, timestamp=datetime.now(UTC)),
                CM(role="user", content=user_prompt, timestamp=datetime.now(UTC)),
            ]

            try:
                response = await llm.chat(messages=messages)
            finally:
                await close_client(llm)

            # Parse response with repair_json for robustness
            text = response.strip()
            if text.startswith("```"):
                lines = text.split("\n")
                text = "\n".join(lines[1:])
                if text.endswith("```"):
                    text = text[:-3]
                text = text.strip()

            # Try standard JSON first, fall back to repair
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                logger.debug("Standard JSON parse failed, trying repair_json...")
                repaired = repair_json(text)
                if isinstance(repaired, dict):
                    return repaired
                logger.warning("repair_json did not produce a valid dict")
                return None

        except Exception as e:
            logger.error(f"LLM cluster evaluation failed: {e}", exc_info=True)
            return None

    async def _execute_merge(
        self,
        agent: str,
        lessons: List[Dict[str, Any]],
        merge_decision: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Execute a merge: update primary lesson, delete duplicates, move their evidence to it."""
        primary_id = merge_decision.get("primary_id", "")
        new_title = merge_decision.get("title", "")
        new_content = merge_decision.get("content", "")
        new_category = merge_decision.get("category")
        new_priority = merge_decision.get("priority")

        # Validate primary_id exists in cluster
        lesson_ids = [lesson["lesson_id"] for lesson in lessons]
        if primary_id not in lesson_ids:
            # Fallback: pick lesson with highest evidence_count
            primary_id = max(lessons, key=lambda lst: (lst["evidence_count"], lst["confidence"]))["lesson_id"]

        source_session = next(lesson.get("source_session") for lesson in lessons if lesson["lesson_id"] == primary_id)

        # Best confidence from the group (keeps strongest signal)
        best_confidence = max(lesson["confidence"] for lesson in lessons)

        # Update primary lesson
        update_fields: Dict[str, Any] = {}
        if new_title:
            update_fields["title"] = new_title[:MAX_TITLE]
        if new_content:
            update_fields["content"] = new_content[:MAX_CONTENT]
        if new_category:
            update_fields["category"] = new_category
        if new_priority:
            update_fields["priority"] = _priority(new_priority)
        primary_tags = _tags(next(lesson.get("tags") for lesson in lessons if lesson["lesson_id"] == primary_id))
        if OUTSIDE_CONTENT_TAG not in primary_tags and any(
                OUTSIDE_CONTENT_TAG in _tags(lesson.get("tags")) for lesson in lessons):
            update_fields["tags"] = primary_tags + [OUTSIDE_CONTENT_TAG]  # merged in, the mark comes along

        # update_lesson re-indexes the primary when its text changes, from the
        # row as it stands; with the text unchanged the vector is current
        # already (the scan before healed it). The merge used to write its own
        # vector afterwards, from the lessons read before the LLM call -- over
        # an edit made meanwhile.
        warnings: List[str] = []
        if update_fields:
            warnings = (await self.update_lesson(primary_id, **update_fields)).get("warnings", [])

        conn = self._get_connection()
        try:
            now = datetime.now(UTC).isoformat()
            # Delete duplicates and add merge evidence
            deleted_ids = []
            for lesson in lessons:
                if lesson["lesson_id"] == primary_id:
                    continue
                # The duplicate's evidence and applications go to the primary:
                # deleted, the primary's evidence_count (their sum) no longer
                # matched its rows, and the next confirm counted it down again.
                conn.execute("UPDATE lesson_evidence SET lesson_id = ? WHERE lesson_id = ?",
                             (primary_id, lesson["lesson_id"]))
                conn.execute("UPDATE lesson_applications SET lesson_id = ? WHERE lesson_id = ?",
                             (primary_id, lesson["lesson_id"]))
                # Delete the duplicate lesson
                conn.execute("DELETE FROM lessons WHERE lesson_id = ?", (lesson["lesson_id"],))
                # Add evidence record noting the merge on primary
                conn.execute(
                    """INSERT INTO lesson_evidence
                       (lesson_id, session_id, agent_name, evidence_type, description)
                       VALUES (?, ?, ?, ?, ?)""",
                    (primary_id, "consolidation", agent, "confirm",
                     f"Merged from {lesson['lesson_id']}: {lesson['title']}"),
                )
                deleted_ids.append(lesson["lesson_id"])

            # The moved rows may give the primary a second evidence of a kind
            # from one session; the first stays (the merge notes are the
            # merge's own record and stay whole).
            conn.execute(
                "DELETE FROM lesson_evidence WHERE lesson_id = ? AND session_id != 'consolidation' AND (id NOT IN "
                "(SELECT MIN(id) FROM lesson_evidence WHERE lesson_id = ? GROUP BY session_id, evidence_type) "
                # a confirm from the session the kept lesson came from, moved over from a duplicate
                "OR (evidence_type = 'confirm' AND session_id = ?))",
                (primary_id, primary_id, source_session))
            # Evidence and applications counted from the rows as they stand now:
            # the lessons were read before the LLM call, and a sum of those
            # lost what the hook recorded meanwhile.
            total_evidence = conn.execute("SELECT COUNT(*) FROM lesson_evidence WHERE lesson_id = ?",
                                          (primary_id,)).fetchone()[0]
            total_applications = conn.execute("SELECT COUNT(*) FROM lesson_applications WHERE lesson_id = ?",
                                              (primary_id,)).fetchone()[0]
            conn.execute(
                "UPDATE lessons SET evidence_count = ?, application_count = ?, "
                "confidence = ?, updated_at = ? WHERE lesson_id = ?",
                (total_evidence, total_applications, best_confidence, now, primary_id),
            )
            conn.commit()
        finally:
            conn.close()

        # Remove deleted lessons from VectorStore
        if deleted_ids:
            try:
                await asyncio.to_thread(
                    self.vector_store.delete,
                    collection=self._collection_name(agent),
                    ids=deleted_ids,
                )
            except Exception as e:
                logger.debug(f"VectorStore delete after merge failed: {e}")
                self._index_lost(agent)

        merged: Dict[str, Any] = {
            "action": "merged",
            "primary_id": primary_id,
            "merged_title": new_title,
            "deleted": deleted_ids,
            "deleted_count": len(deleted_ids),
            "total_evidence": total_evidence,
        }
        if warnings:
            merged["warnings"] = warnings
        return merged
