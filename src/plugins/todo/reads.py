"""Operations that read the list: list, get, progress summary."""

import logging
from typing import Any, Dict, List, Optional

from .dependencies import TodoDependencies
from .models import TaskPriority, TaskStatus, TodoError

logger = logging.getLogger(__name__)


class TodoReads(TodoDependencies):
    """Operations that read the list: list, get, progress summary."""

    async def list_todos(
        self,
        filter_status: Optional[List[str]] = None,
        filter_priority: Optional[List[str]] = None,
        filter_tags: Optional[List[str]] = None,
        only_unblocked: bool = False,
        sort_by: str = "created_at",
        limit: Optional[int] = None,
        offset: int = 0,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Query tasks with filters and pagination.

        Args:
            filter_status: Filter by status (can be list)
            filter_priority: Filter by priority (can be list)
            filter_tags: Filter by tags (OR logic)
            only_unblocked: Exclude tasks with incomplete dependencies
            sort_by: Sort field (priority/created_at/updated_at/progress)
            limit: Max results to return
            offset: Number of results to skip (for pagination)
            context: tool call context

        Returns:
            Filtered task list with metadata
        """
        session_id = self._get_session_id(context)

        # Get status for progress reporting
        status = context.get("_status") if context else None

        try:
            # Load session
            collection = await self._load_session_async(session_id)

            # Start with all tasks
            tasks = list(collection.tasks.values())

            # Apply filters
            if filter_status:
                status_set = {TaskStatus(s) for s in filter_status}
                tasks = [t for t in tasks if t.status in status_set]

            if filter_priority:
                priority_set = {TaskPriority(p.lower()) for p in filter_priority}
                tasks = [t for t in tasks if t.priority in priority_set]

            if filter_tags:
                tasks = [
                    t for t in tasks if any(tag in t.tags for tag in filter_tags)
                ]

            if only_unblocked:
                tasks = [t for t in tasks if not self._is_blocked(t, collection)]

            # Sort
            sort_key = {
                "priority": lambda t: (
                    ["critical", "high", "medium", "low"].index(t.priority.value),
                    t.created_at,
                ),
                "created_at": lambda t: t.created_at,
                "updated_at": lambda t: t.updated_at,
                "progress": lambda t: (-t.progress, t.created_at),
            }.get(sort_by, lambda t: t.created_at)

            tasks = sorted(tasks, key=sort_key)

            # Apply pagination (offset + limit)
            filtered_count = len(tasks)
            tasks_page = tasks[offset:]
            if limit and limit > 0:
                tasks_page = tasks_page[:limit]

            # Calculate pagination metadata
            has_more = (offset + len(tasks_page)) < filtered_count
            next_offset = offset + len(tasks_page) if has_more else None

            # Build response
            task_summaries = [
                {
                    "task_id": t.task_id,
                    "title": t.title,
                    "description": t.description,
                    "status": t.status.value,
                    "priority": t.priority.value,
                    "progress": t.progress,
                    "is_blocked": self._is_blocked(t, collection),
                    "created_at": t.created_at.isoformat().replace('+00:00', 'Z'),
                    "updated_at": t.updated_at.isoformat().replace('+00:00', 'Z'),
                    "started_at": t.started_at.isoformat().replace('+00:00', 'Z') if t.started_at else None,
                    "completed_at": t.completed_at.isoformat().replace('+00:00', 'Z') if t.completed_at else None,
                    "depends_on": t.depends_on,
                    "blocks": t.blocks,
                    "tags": t.tags,
                    **({"added_by": "user"} if t.metadata.get("added_by") == "user" else {}),
                }
                for t in tasks_page
            ]

            # Short status message
            if status:
                await status.end(f"Listed {len(task_summaries)} task(s)")

            return {
                "total_count": len(collection.tasks),
                "filtered_count": filtered_count,
                "returned_count": len(task_summaries),
                "offset": offset,
                "limit": limit,
                "has_more": has_more,
                "next_offset": next_offset,
                "tasks": task_summaries,
                "filters_applied": {
                    k: v
                    for k, v in {
                        "status": filter_status,
                        "priority": filter_priority,
                        "tags": filter_tags,
                        "only_unblocked": only_unblocked,
                    }.items()
                    if v is not None and v is not False
                },
            }

        except Exception as e:
            logger.error(f"Error listing tasks: {e}", exc_info=True)
            if status:
                await status.error(f"Internal error: {e}")
            raise TodoError(f"Failed to list tasks: {e}") from e

    async def get_todo(
        self,
        task_id: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Get complete task details.

        Args:
            task_id: Task identifier
            context: tool call context

        Returns:
            Full task object with dependency info

        Raises:
            ValidationError: If task not found
        """
        session_id = self._get_session_id(context)

        # Get status for progress reporting
        status = context.get("_status") if context else None

        try:
            # Load session
            collection = await self._load_session_async(session_id)

            # Find task
            if task_id not in collection.tasks:
                msg = f"Task '{task_id}' not found"
                logger.info(f"Get rejected (task not found): {task_id}")
                if status:
                    await status.error(msg)
                return {
                    "task_id": task_id,
                    "status": "not_found",
                    "message": msg,
                }

            task = collection.tasks[task_id]

            # Build dependency info
            blocked_by = []
            for dep_id in task.depends_on:
                if dep_id in collection.tasks:
                    dep_task = collection.tasks[dep_id]
                    if dep_task.status != TaskStatus.COMPLETED:
                        blocked_by.append({
                            "task_id": dep_id,
                            "title": dep_task.title,
                            "status": dep_task.status.value,
                        })

            blocking = []
            for block_id in task.blocks:
                if block_id in collection.tasks:
                    block_task = collection.tasks[block_id]
                    blocking.append({
                        "task_id": block_id,
                        "title": block_task.title,
                        "status": block_task.status.value,
                    })

            # Short status message
            if status:
                await status.end(f"Got {task_id}")

            return {
                "task_id": task_id,
                "task": task.model_dump(mode='json'),
                "dependency_info": {
                    "blocked_by": blocked_by,
                    "blocking": blocking,
                    "all_dependencies_met": len(blocked_by) == 0,
                },
            }

        except Exception as e:
            logger.error(f"Error getting task {task_id}: {e}", exc_info=True)
            if status:
                await status.error(f"Internal error: {e}")
            raise TodoError(f"Failed to get task: {e}") from e

    # =========================================================================
    # Delete Todo
    # =========================================================================

    async def get_progress_summary(
        self,
        group_by: str = "status",
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Get progress statistics and metrics.

        Args:
            group_by: Grouping field (status/priority)
            context: tool call context

        Returns:
            Progress summary with completion metrics
        """
        session_id = self._get_session_id(context)

        # Get status for progress reporting
        status = context.get("_status") if context else None

        try:
            # Load session
            collection = await self._load_session_async(session_id)

            if not collection.tasks:
                if status:
                    await status.end("No tasks")
                return {
                    "total_tasks": 0,
                    "by_status": {},
                    "by_priority": {},
                    "overall_progress": 0.0,
                    "completion_rate": "0/0 (0.0%)",
                }

            # Count by status
            by_status = {}
            for task_status in TaskStatus:
                count = sum(
                    1 for t in collection.tasks.values() if t.status == task_status
                )
                by_status[task_status.value] = count

            # Count by priority
            by_priority = {}
            for task_priority in TaskPriority:
                count = sum(
                    1 for t in collection.tasks.values() if t.priority == task_priority
                )
                by_priority[task_priority.value] = count

            # Calculate overall progress (average of all task progress)
            total_progress = sum(t.progress for t in collection.tasks.values())
            overall_progress = total_progress / len(collection.tasks)

            # Completion metrics
            completed_count = by_status.get("completed", 0)
            total_count = len(collection.tasks)
            completion_rate = (
                f"{completed_count}/{total_count} "
                f"({100 * completed_count / total_count:.1f}%)"
            )

            # Find next unblocked tasks
            unblocked_tasks = [
                t
                for t in collection.tasks.values()
                if t.status == TaskStatus.NOT_STARTED
                and not self._is_blocked(t, collection)
            ]
            unblocked_tasks.sort(
                key=lambda t: (
                    ["critical", "high", "medium", "low"].index(t.priority.value),
                    t.created_at,
                )
            )

            next_unblocked = [
                {
                    "task_id": t.task_id,
                    "title": t.title,
                    "priority": t.priority.value,
                }
                for t in unblocked_tasks[:5]  # Top 5
            ]

            # Short status message
            if status:
                await status.end(f"Summary: {completed_count}/{total_count} done")

            return {
                "total_tasks": total_count,
                "by_status": by_status,
                "by_priority": by_priority,
                "overall_progress": round(overall_progress, 1),
                "completion_rate": completion_rate,
                "blocked_count": by_status.get("blocked", 0),
                "next_unblocked": next_unblocked,
            }

        except Exception as e:
            logger.error(f"Error calculating progress: {e}", exc_info=True)
            if status:
                await status.error(f"Internal error: {e}")
            raise TodoError(f"Failed to calculate progress: {e}") from e

    # =========================================================================
    # Hook Implementation (PluginHook interface)
    # =========================================================================
