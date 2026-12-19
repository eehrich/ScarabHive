"""Rules between tasks: dependency checks and cycles, blocked status, similar titles, timestamps."""

import logging
from datetime import UTC, datetime
from difflib import SequenceMatcher
from typing import List, Optional, Set, Tuple

from .base import TodoBase
from .models import DependencyError, Task, TaskCollection, TaskPriority, TaskStatus

logger = logging.getLogger(__name__)


class TodoDependencies(TodoBase):
    """Rules between tasks: dependency checks and cycles, blocked status, similar titles, timestamps."""

    def _validate_dependencies(
        self, task: Task, collection: TaskCollection
    ) -> None:
        """
        Validate task dependencies exist and no circular refs.

        Args:
            task: Task to validate
            collection: Task collection context

        Raises:
            DependencyError: If validation fails
        """
        if not self._enable_deps:
            return

        # Check all dependencies exist
        for dep_id in task.depends_on:
            if dep_id not in collection.tasks:
                raise DependencyError(
                    f"Dependency '{dep_id}' does not exist"
                )

        # Check for circular dependencies
        self._detect_circular_deps(task, collection)

    def _detect_circular_deps(
        self, task: Task, collection: TaskCollection
    ) -> None:
        """
        Detect circular dependency chains.

        Args:
            task: Task to check
            collection: Task collection context

        Raises:
            DependencyError: If circular dependency detected
        """
        visited: Set[str] = set()
        path: List[str] = []

        def visit(task_id: str) -> None:
            if task_id in path:
                # Circular dependency found
                cycle = " → ".join(path[path.index(task_id):] + [task_id])
                raise DependencyError(
                    f"Circular dependency detected: {cycle}"
                )

            if task_id in visited:
                return

            visited.add(task_id)
            path.append(task_id)

            if task_id in collection.tasks:
                for dep in collection.tasks[task_id].depends_on:
                    visit(dep)

            path.pop()

        # Check from this task
        for dep_id in task.depends_on:
            visit(dep_id)

    def _update_refusal(
        self,
        task: Task,
        collection: TaskCollection,
        progress: Optional[int],
        priority: Optional[str],
        set_depends_on: Optional[List[str]],
        add_depends_on: Optional[List[str]],
        title: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Optional[str]:
        """Why an update would be refused, before it changes anything; None when it may go ahead."""
        if title is not None and not 1 <= len(title.strip()) <= 200:
            return "Title must be 1 to 200 characters"
        if description is not None and len(description.strip()) > 2000:
            return "Description must be at most 2000 characters"
        if progress is not None and not 0 <= progress <= 100:
            return "Progress must be between 0 and 100"
        if priority and priority.lower() not in {p.value for p in TaskPriority}:
            return f"Invalid priority '{priority}'. Must be: low, medium, high, critical"
        if set_depends_on is not None:
            asked, new_deps = set_depends_on, list(dict.fromkeys(set_depends_on))
        else:
            asked = add_depends_on or []
            new_deps = task.depends_on + [d for d in asked if d not in task.depends_on]
        missing = next((dep for dep in asked if dep not in collection.tasks), None)
        if missing is not None:
            return f"Dependency '{missing}' does not exist"
        if new_deps != task.depends_on:
            old_deps, task.depends_on = task.depends_on, new_deps
            try:
                self._detect_circular_deps(task, collection)
            except DependencyError as e:
                return str(e)
            finally:
                task.depends_on = old_deps
        return None

    def _is_blocked(self, task: Task, collection: TaskCollection) -> bool:
        """
        Check if task is blocked by incomplete dependencies.

        Args:
            task: Task to check
            collection: Task collection context

        Returns:
            True if blocked (has incomplete dependencies)
        """
        if not self._enable_deps or not task.depends_on:
            return False

        for dep_id in task.depends_on:
            if dep_id not in collection.tasks:
                return True  # Missing dependency = blocked

            dep_task = collection.tasks[dep_id]
            if dep_task.status != TaskStatus.COMPLETED:
                return True

        return False

    def _find_similar_tasks(
        self,
        title: str,
        collection: TaskCollection,
        threshold: float = 0.80,
        exclude_completed: bool = True,
    ) -> List[Tuple[str, float, Task]]:
        """
        Find tasks with similar titles using fuzzy string matching.

        Args:
            title: Title to search for
            collection: Task collection to search in
            threshold: Minimum similarity ratio (0.0-1.0, default: 0.80)
            exclude_completed: Skip completed tasks (default: True)

        Returns:
            List of (task_id, similarity_ratio, task) tuples, sorted by similarity (highest first)
        """
        title_normalized = title.lower().strip()
        similar: List[Tuple[str, float, Task]] = []

        for task_id, task in collection.tasks.items():
            # Skip finished tasks if requested: a cancelled one is no open task to point a new one at
            if exclude_completed and task.status in (TaskStatus.COMPLETED, TaskStatus.CANCELLED):
                continue

            # Calculate similarity ratio
            task_title_normalized = task.title.lower().strip()
            ratio = SequenceMatcher(None, title_normalized, task_title_normalized).ratio()

            # Add to results if above threshold
            if ratio >= threshold:
                similar.append((task_id, ratio, task))

        # Sort by similarity (highest first)
        similar.sort(key=lambda x: x[1], reverse=True)

        return similar

    def _update_blocked_status(
        self, task_id: str, collection: TaskCollection
    ) -> None:
        """
        Update blocked status for task and its dependents.

        When a task is completed, unblock dependent tasks.
        When a task becomes incomplete, mark dependent tasks as blocked.
        Also checks if the task itself should be blocked.

        Args:
            task_id: Task that changed
            collection: Task collection context
        """
        if not self._enable_deps:
            return

        changed_task = collection.tasks.get(task_id)
        if not changed_task:
            return

        # Check if THIS task should be blocked (new dependencies added)
        is_this_blocked = self._is_blocked(changed_task, collection)
        if is_this_blocked and changed_task.status == TaskStatus.IN_PROGRESS:
            changed_task.status = TaskStatus.BLOCKED
            changed_task.updated_at = datetime.now(UTC)
            logger.debug(
                f"Auto-blocked {changed_task.task_id} "
                f"(has incomplete dependencies)"
            )
        elif not is_this_blocked and changed_task.status == TaskStatus.BLOCKED:
            # Unblock if all dependencies are met
            changed_task.status = TaskStatus.NOT_STARTED
            changed_task.updated_at = datetime.now(UTC)
            logger.debug(
                f"Auto-unblocked {changed_task.task_id} "
                f"(all dependencies met)"
            )

        # Find tasks that depend on this task
        for other_task in collection.tasks.values():
            if task_id in other_task.depends_on:
                is_blocked = self._is_blocked(other_task, collection)

                # Auto-update blocked status
                if is_blocked and other_task.status == TaskStatus.IN_PROGRESS:
                    other_task.status = TaskStatus.BLOCKED
                    other_task.updated_at = datetime.now(UTC)
                    logger.debug(
                        f"Auto-blocked {other_task.task_id} "
                        f"(dependency {task_id} incomplete)"
                    )
                elif not is_blocked and other_task.status == TaskStatus.BLOCKED:
                    # Unblock if all dependencies are met
                    other_task.status = TaskStatus.NOT_STARTED
                    other_task.updated_at = datetime.now(UTC)
                    logger.debug(
                        f"Auto-unblocked {other_task.task_id} "
                        f"(dependency {task_id} completed)"
                    )

    # =========================================================================
    # Status Transition Validation
    # =========================================================================

    def _update_timestamps(self, task: Task, new_status: TaskStatus) -> None:
        """
        Update task timestamps based on status change.

        Args:
            task: Task to update
            new_status: New status
        """
        now = datetime.now(UTC)
        task.updated_at = now

        # Set started_at on first IN_PROGRESS
        if new_status == TaskStatus.IN_PROGRESS and not task.started_at:
            task.started_at = now

        # Set completed_at on COMPLETED
        if new_status == TaskStatus.COMPLETED:
            task.completed_at = now
            task.progress = 100

        # Clear completed_at if moving away from COMPLETED
        if task.status == TaskStatus.COMPLETED and new_status != TaskStatus.COMPLETED:
            task.completed_at = None

    # =========================================================================
    # Tool Implementations (Multi-Mode)
    # =========================================================================
