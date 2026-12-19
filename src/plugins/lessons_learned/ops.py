"""The lessons tool: one execute with its operations store, search, list, update, confirm, teach, delete."""

from __future__ import annotations

import logging
import sqlite3
from typing import Any, Dict

from .base import (
    _beyond_tool_schema,
    _limit,
    _outside_notice,
    _stored_line,
    _unchecked,
)
from .repository import LessonRepository

logger = logging.getLogger(__name__)


class LessonOps(LessonRepository):
    """The lessons tool: one execute with its operations store, search, list, update, confirm, teach, delete."""

    async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Main tool dispatcher for 'lessons_learned' tool."""
        operation = params.get("operation", "list")
        status_reporter = params.get("_status")
        session_id = params.get("_session_id", "default")
        agent_name = params.get("_agent_name", "")

        try:
            if operation == "store":
                if status_reporter:
                    await status_reporter.progress("Storing lesson...")
                result = await self._op_store(params, agent_name, session_id)
                if status_reporter:
                    if "error" in result:
                        await status_reporter.error(f"Failed to store lesson: {result['error']}")
                    else:
                        await status_reporter.end(_stored_line(result, "Lesson stored"))
            elif operation == "search":
                if status_reporter:
                    await status_reporter.progress("Searching lessons...")
                result = await self._op_search(params, agent_name)
                if status_reporter:
                    if "error" in result:
                        await status_reporter.error(f"Search failed: {result['error']}")
                    else:
                        await status_reporter.end(f"Found {result.get('count', 0)} lessons")
            elif operation == "list":
                if status_reporter:
                    await status_reporter.progress("Listing lessons...")
                result = await self._op_list(params, agent_name)
                if status_reporter:
                    if "error" in result:
                        await status_reporter.error(f"List failed: {result['error']}")
                    else:
                        await status_reporter.end(f"Retrieved {len(result.get('lessons', []))} lessons")
            elif operation == "update":
                if status_reporter:
                    await status_reporter.progress("Updating lesson...")
                result = await self._op_update(params)
                if status_reporter:
                    if "error" in result:
                        await status_reporter.error(f"Update failed: {result['error']}")
                    else:
                        await status_reporter.end(f"Lesson updated: {result.get('lesson_id', 'unknown')}")
            elif operation == "confirm":
                if status_reporter:
                    await status_reporter.progress("Adding evidence to lesson...")
                result = await self._op_confirm(params, agent_name, session_id)
                if status_reporter:
                    if "error" in result:
                        await status_reporter.error(f"Failed to add evidence: {result['error']}")
                    else:
                        said = ("Evidence added" if result.get("status") == "evidence_added"
                                else "Not counted, this session gave or made it")
                        await status_reporter.end(f"{said}: {result.get('evidence_type', 'unknown')} (confidence: {result.get('new_confidence', 'N/A')})")
            elif operation == "teach":
                if status_reporter:
                    await status_reporter.progress("Teaching lesson to target agent...")
                result = await self._op_teach(params, agent_name, session_id)
                if status_reporter:
                    if "error" in result:
                        await status_reporter.error(f"Failed to teach lesson: {result['error']}")
                    else:
                        await status_reporter.end(
                            _stored_line(result, f"Lesson taught to {params.get('target_agent', 'unknown')}"))
            elif operation == "delete":
                if status_reporter:
                    await status_reporter.progress("Deleting lesson...")
                result = await self._op_delete(params)
                if status_reporter:
                    if "error" in result:
                        await status_reporter.error(f"Delete failed: {result['error']}")
                    else:
                        await status_reporter.end(f"Lesson deleted: {params.get('lesson_id', 'unknown')}")
            else:
                result = {"error": f"Unknown operation: {operation}. Valid operations: store, search, list, update, confirm, teach, delete"}
                if status_reporter:
                    await status_reporter.error(result["error"])

            return result
        except sqlite3.IntegrityError as e:
            error_msg = f"Database integrity error in '{operation}': {str(e)}"
            logger.error(error_msg, exc_info=True)
            if status_reporter:
                await status_reporter.error(error_msg)
            return {"error": error_msg}
        except Exception as e:
            error_msg = f"Lesson operation '{operation}' failed: {str(e)}"
            logger.error(error_msg, exc_info=True)
            if status_reporter:
                await status_reporter.error(error_msg)
            return {"error": error_msg}

    async def _op_store(self, params: Dict[str, Any], agent_name: str, session_id: str) -> Dict[str, Any]:
        title = params.get("title", "")
        content = params.get("content", "")
        if not title or not content:
            return {"error": "Both 'title' and 'content' are required."}
        if refused := _beyond_tool_schema(params):
            return {"error": refused}

        # Check for duplicates (both exact and high-similarity)
        dedup = await self.check_duplicate(agent_name, title, content)
        if dedup.is_duplicate and dedup.action in ("confirm", "merge"):
            evidence_desc = (
                f"Duplicate lesson submitted: {title}"
                if dedup.action == "confirm"
                else f"Similar lesson submitted (similarity={dedup.similarity:.2f}): {title}"
            )
            result = await self.add_evidence(
                dedup.existing_lesson_id or "", session_id, agent_name,
                "confirm", evidence_desc
            )
            result["dedup_action"] = dedup.action
            result["similar_to"] = dedup.existing_lesson_id
            return result

        return _unchecked(await self.store_lesson(
            agent_name=agent_name,
            title=title,
            content=content,
            category=params.get("category", "general"),
            priority=params.get("priority", 5),
            tags=params.get("tags"),
            source_type="reflection",
            source_session=session_id,
            status="draft",
        ), dedup)

    async def _op_search(self, params: Dict[str, Any], agent_name: str) -> Dict[str, Any]:
        query = params.get("query", "")
        if not query:
            return {"error": "'query' is required for search."}
        target = params.get("agent_name") or agent_name
        found = await self.search_lessons(
            query=query,
            agent_name=target if target else None,
            category=params.get("category"),
            limit=_limit(params, 10),
        )
        return {**_outside_notice(found.get("results") or []), **found}

    async def _op_list(self, params: Dict[str, Any], agent_name: str) -> Dict[str, Any]:
        target = params.get("agent_name") or agent_name
        listed = await self.list_lessons(
            agent_name=target if target else None,
            status=params.get("status"),
            category=params.get("category"),
            sort_by=params.get("sort_by", "priority"),
            limit=_limit(params, 20),
        )
        return {**_outside_notice(listed.get("lessons") or []), **listed}

    async def _op_update(self, params: Dict[str, Any]) -> Dict[str, Any]:
        lesson_id = params.get("lesson_id", "")
        if not lesson_id:
            return {"error": "'lesson_id' is required."}
        if refused := _beyond_tool_schema(params):
            return {"error": refused}
        updates = {k: v for k, v in params.items()
                   if k in ("title", "content", "category", "priority", "status", "tags", "confidence", "source_type")}
        return await self.update_lesson(lesson_id, **updates)

    async def _op_confirm(self, params: Dict[str, Any], agent_name: str, session_id: str) -> Dict[str, Any]:
        lesson_id = params.get("lesson_id", "")
        if not lesson_id:
            return {"error": "'lesson_id' is required."}
        return await self.add_evidence(
            lesson_id=lesson_id,
            session_id=session_id,
            agent_name=agent_name,
            evidence_type=params.get("evidence_type", "confirm"),
            description=params.get("description"),
        )

    async def _op_teach(self, params: Dict[str, Any], source_agent: str, session_id: str) -> Dict[str, Any]:
        target = params.get("target_agent", "")
        title = params.get("title", "")
        content = params.get("content", "")
        if not target or not title or not content:
            return {"error": "'target_agent', 'title', and 'content' are required."}
        if refused := _beyond_tool_schema(params):
            return {"error": refused}

        # Check for duplicates in target agent (both exact and high-similarity)
        dedup = await self.check_duplicate(target, title, content)
        if dedup.is_duplicate and dedup.action in ("confirm", "merge"):
            evidence_desc = (
                f"Cross-agent confirmation from {source_agent}: {title}"
                if dedup.action == "confirm"
                else f"Similar cross-agent lesson from {source_agent} (similarity={dedup.similarity:.2f}): {title}"
            )
            result = await self.add_evidence(
                dedup.existing_lesson_id or "", session_id, source_agent,
                "confirm", evidence_desc,
            )
            result["dedup_action"] = dedup.action
            result["similar_to"] = dedup.existing_lesson_id
            return result

        return _unchecked(await self.store_lesson(
            agent_name=target,
            title=title,
            content=content,
            category=params.get("category", "general"),
            priority=params.get("priority", 5),
            tags=params.get("tags"),
            source_type="cross_agent",
            source_agent=source_agent,
            source_session=session_id,
            status="draft",
        ), dedup)

    async def _op_delete(self, params: Dict[str, Any]) -> Dict[str, Any]:
        lesson_id = params.get("lesson_id", "")
        if not lesson_id:
            return {"error": "'lesson_id' is required for delete."}
        return await self.delete_lesson(lesson_id)

    # ==========================================================================
    # Hook Implementations
    # ==========================================================================
