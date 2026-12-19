"""Operations that change the list: create, update, delete (with its cascade)."""

import logging
from datetime import UTC, datetime
from typing import Any, Dict, List, Optional

from .dependencies import TodoDependencies
from .models import DependencyError, Task, TaskPriority, TaskStatus, TodoError, ValidationError

logger = logging.getLogger(__name__)


class TodoWrites(TodoDependencies):
    """Operations that change the list: create, update, delete (with its cascade)."""

    async def create_todo(
        self,
        title: str,
        description: Optional[str] = None,
        priority: str = "medium",
        tags: Optional[List[str]] = None,
        depends_on: Optional[List[str]] = None,
        allow_duplicates: bool = False,
        idempotency_key: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        by_user: bool = False,
    ) -> Dict[str, Any]:
        """
        Create a new task with optional duplicate detection.

        Args:
            title: Task title (required, max 200 chars)
            description: Detailed description (optional, max 2000 chars)
            priority: Priority level (low/medium/high/critical)
            tags: List of tags for categorization
            depends_on: List of task IDs this task depends on
            allow_duplicates: Allow creating duplicate tasks (default: False)
            idempotency_key: Optional key to prevent duplicate creation on retries
            context: tool call context
            by_user: a person added it in the panel (not reachable from the tool): the agents' list says so

        Returns:
            Created task details with task_id OR existing task if duplicate found

        Raises:
            ValidationError: If validation fails or duplicate found (when allow_duplicates=False)
            DependencyError: If dependencies invalid
            StorageError: If save fails
        """
        session_id = self._get_session_id(context)

        # Get status for progress reporting
        status = context.get("_status") if context else None

        try:
            # Load session (async to avoid blocking event loop)
            collection = await self._load_session_async(session_id)

            # Check for idempotency key
            if idempotency_key:
                # Search for existing task with this idempotency key in metadata
                for task_id, task in collection.tasks.items():
                    if task.metadata.get("idempotency_key") == idempotency_key:
                        if status:
                            await status.end(f"Returned existing {task_id} (idempotency key)")
                        return {
                            "task_id": task_id,
                            "status": "exists",
                            "reason": "idempotency_key",
                            "is_blocked": self._is_blocked(task, collection),
                            "task": task.model_dump(mode='json'),
                        }

            # Check for duplicate titles (if not allowed)
            if not allow_duplicates:
                similar = self._find_similar_tasks(
                    title=title,
                    collection=collection,
                    threshold=0.80,  # 80% similarity
                    exclude_completed=True,
                )

                if similar:
                    # Found similar task(s)
                    best_match_id, similarity, best_match = similar[0]

                    # Exact match (100%) or very high similarity (>= 95%)
                    if similarity >= 0.95:
                        if status:
                            await status.end(
                                f"Returned existing {best_match_id} "
                                f"(title {similarity*100:.0f}% similar)"
                            )
                        return {
                            "task_id": best_match_id,
                            "status": "exists",
                            "reason": "duplicate_title",
                            "similarity": similarity,
                            "is_blocked": self._is_blocked(best_match, collection),
                            "task": best_match.model_dump(mode='json'),
                        }

                    # High similarity (80-95%) - inform but allow creation
                    elif similarity >= 0.80:
                        logger.warning(
                            f"Creating task similar to existing {best_match_id}: "
                            f"'{title}' vs '{best_match.title}' ({similarity*100:.0f}% similar)"
                        )
                        if status:
                            await status.progress(
                                f"⚠️  Similar task exists: {best_match_id} "
                                f"({similarity*100:.0f}% match)"
                            )

            # Check task limit
            if len(collection.tasks) >= self._max_tasks:
                msg = f"Session has reached max tasks limit ({self._max_tasks})"
                logger.info(f"Create rejected (max tasks limit): {session_id}")
                if status:
                    await status.error(msg)
                return {
                    "status": "limit_reached",
                    "message": msg,
                }

            # Parse priority
            try:
                priority_enum = TaskPriority(priority.lower())
            except ValueError:
                msg = (
                    f"Invalid priority '{priority}'. "
                    f"Must be: low, medium, high, critical"
                )
                logger.info(f"Create rejected (invalid priority): {priority}")
                if status:
                    await status.error(msg)
                return {
                    "status": "validation_failed",
                    "message": msg,
                }

            # A dependency that does not exist is refused, as on update, whether dependencies are enforced or not:
            # ids are handed out in order, and a missing one would later name a task nobody meant
            missing = next((dep for dep in depends_on or [] if dep not in collection.tasks), None)
            if missing is not None:
                msg = f"Dependency '{missing}' does not exist"
                logger.info(f"Create rejected (dependency error): {msg}")
                if status:
                    await status.error(msg)
                return {
                    "status": "validation_failed",
                    "message": msg,
                }

            # Prepare tags and metadata
            task_tags = tags or []
            task_metadata: Dict[str, str] = {}

            # Store idempotency key in metadata (not as tag)
            if idempotency_key:
                task_metadata["idempotency_key"] = idempotency_key
            if by_user:
                task_metadata["added_by"] = "user"

            # Create task: validated (title, description) before it takes an id, so a refused create takes none
            task = Task(
                task_id="",
                title=title,
                description=description,
                priority=priority_enum,
                tags=task_tags,
                depends_on=depends_on or [],
                session_id=session_id,
                agent_name=context.get("agent_name") if context else None,
                metadata=task_metadata,
            )

            # Validate dependencies
            try:
                self._validate_dependencies(task, collection)
            except DependencyError as e:
                msg = str(e)
                logger.info(f"Create rejected (dependency error): {msg}")
                if status:
                    await status.error(msg)
                return {
                    "status": "validation_failed",
                    "message": msg,
                }

            task_id = task.task_id = self._generate_task_id(session_id, collection)

            # Update reverse dependency (blocks) on parent tasks
            for dep_id in task.depends_on:
                dep_task = collection.tasks[dep_id]
                if task_id not in dep_task.blocks:
                    dep_task.blocks.append(task_id)

            # Check if blocked
            is_blocked = self._is_blocked(task, collection)
            if is_blocked:
                task.status = TaskStatus.BLOCKED

            # Add to collection
            collection.tasks[task_id] = task

            # Save
            if self._auto_save:
                await self._save_session_async(session_id, collection)

            # Short status message
            if status:
                await status.end(
                    f"Created {task_id}" + (" (blocked)" if is_blocked else "")
                    + f": {title[:60]}")

            return {
                "task_id": task_id,
                "status": "created",
                "is_blocked": is_blocked,
                "task": task.model_dump(mode='json'),
            }

        except Exception as e:
            logger.error(f"Error creating task: {e}", exc_info=True)
            if status:
                await status.error(f"Internal error: {e}")
            raise TodoError(f"Failed to create task: {e}") from e

    async def update_todo(
        self,
        task_id: str,
        new_status: Optional[str] = None,
        progress: Optional[int] = None,
        priority: Optional[str] = None,
        add_note: Optional[str] = None,
        add_tags: Optional[List[str]] = None,
        remove_tags: Optional[List[str]] = None,
        set_depends_on: Optional[List[str]] = None,
        add_depends_on: Optional[List[str]] = None,
        remove_depends_on: Optional[List[str]] = None,
        only_from: Optional[List[str]] = None,
        context: Optional[Dict[str, Any]] = None,
        title: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Update task fields.

        Args:
            task_id: Task identifier
            new_status: New status (validates transitions)
            progress: Completion percentage (0-100)
            priority: New priority level
            add_note: Append note to task history
            add_tags: Tags to add
            remove_tags: Tags to remove
            set_depends_on: Replace all dependencies (None = no change)
            add_depends_on: Dependencies to add (incremental)
            remove_depends_on: Dependencies to remove (incremental)
            only_from: Statuses the task must be in, else nothing changes and the answer is
                ``status_changed`` -- for a change decided on a view of the task that may be out of date
            context: tool call context
            title: New title (the panel's edit; not offered to the tool)
            description: New description, "" clears it (the panel's edit; not offered to the tool)

        Returns:
            Updated task with change summary

        Raises:
            ValidationError: If task not found or validation fails
            StorageError: If save fails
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
                logger.info(f"Update rejected (task not found): {task_id}")
                if status:
                    await status.error(msg)
                return {
                    "task_id": task_id,
                    "status": "not_found",
                    "message": msg,
                }

            task = collection.tasks[task_id]
            # no await between this check and the changes below: nothing else in the process changes the task in between
            if only_from is not None and task.status.value not in only_from:
                msg = f"Task '{task_id}' is {task.status.value} now"
                logger.info(f"Update rejected (status changed): {task_id}")
                if status:
                    await status.error(msg)
                return {
                    "task_id": task_id,
                    "status": "status_changed",
                    "message": msg,
                }

            changes = {}

            # Save old values BEFORE any updates (for accurate change tracking)
            old_progress = task.progress if progress is not None else None

            # Decided before anything changes: a refused update must leave the task as it was
            refusal = self._update_refusal(task, collection, progress, priority, set_depends_on, add_depends_on,
                                           title, description)
            if refusal:
                logger.info(f"Update rejected: {task_id}: {refusal}")
                if status:
                    await status.error(refusal)
                return {
                    "task_id": task_id,
                    "status": "validation_failed",
                    "message": refusal,
                }

            # Update status
            if new_status:
                try:
                    new_status_enum = TaskStatus(new_status)
                except ValueError:
                    raise ValidationError(
                        f"Invalid status '{new_status}'. "
                        f"Must be: not-started, in-progress, completed, blocked, cancelled"
                    )

                # Check if trying to manually set 'blocked' status
                if new_status_enum == TaskStatus.BLOCKED:
                    # Check if task actually has unmet dependencies
                    is_actually_blocked = self._is_blocked(task, collection)
                    if not is_actually_blocked:
                        msg = (
                            "Cannot manually set status to 'blocked'. "
                            "This status is automatically managed based on dependencies. "
                            "Task has no unmet dependencies."
                        )
                        logger.info(f"Update rejected (blocked is auto-managed): {task_id}")
                        if status:
                            await status.error(msg)
                        return {
                            "task_id": task_id,
                            "status": "validation_failed",
                            "message": msg,
                        }
                    # If task IS blocked, allow the status (it's redundant but harmless)

                old_status = task.status
                self._update_timestamps(task, new_status_enum)  # before the change: it compares with the old status
                task.status = new_status_enum

                changes["status"] = f"{old_status.value} → {new_status_enum.value}"

                # Update dependent tasks
                self._update_blocked_status(task_id, collection)

            # Update progress
            if progress is not None:
                task.progress = progress
                task.updated_at = datetime.now(UTC)

                changes["progress"] = f"{old_progress} → {progress}"

            if title is not None and title.strip() != task.title:
                changes["title"] = f"{task.title} → {title.strip()}"
                task.title = title.strip()
                task.updated_at = datetime.now(UTC)
            if description is not None and (description.strip() or None) != task.description:
                task.description = description.strip() or None
                task.updated_at = datetime.now(UTC)
                changes["description"] = "changed" if task.description else "cleared"

            # Update priority
            if priority:
                priority_enum = TaskPriority(priority.lower())
                old_priority = task.priority
                task.priority = priority_enum
                task.updated_at = datetime.now(UTC)

                changes["priority"] = f"{old_priority.value} → {priority_enum.value}"

            # Add note
            if add_note:
                timestamp = datetime.now(UTC).isoformat().replace('+00:00', 'Z')
                note = f"[{timestamp}] {add_note}"
                task.notes.append(note)
                task.updated_at = datetime.now(UTC)

                changes["notes"] = f"Added note: {add_note[:50]}..."

            # Manage tags
            if add_tags:
                for tag in add_tags:
                    if tag not in task.tags:
                        task.tags.append(tag)
                task.updated_at = datetime.now(UTC)
                changes["tags_added"] = ", ".join(add_tags)  # type: ignore[assignment]

            if remove_tags:
                for tag in remove_tags:
                    if tag in task.tags:
                        task.tags.remove(tag)
                task.updated_at = datetime.now(UTC)
                changes["tags_removed"] = ", ".join(remove_tags)  # type: ignore[assignment]

            # Manage dependencies - SET (replace all)
            if set_depends_on is not None:
                # Remove old dependencies (update reverse links)
                old_deps = task.depends_on.copy()
                for dep_id in old_deps:
                    if dep_id in collection.tasks and task_id in collection.tasks[dep_id].blocks:
                        collection.tasks[dep_id].blocks.remove(task_id)

                # Set new dependencies
                task.depends_on = list(dict.fromkeys(set_depends_on))

                # Add reverse dependencies (blocks)
                for dep_id in task.depends_on:
                    if task_id not in collection.tasks[dep_id].blocks:
                        collection.tasks[dep_id].blocks.append(task_id)

                task.updated_at = datetime.now(UTC)
                changes["depends_on"] = {
                    "from": old_deps,
                    "to": task.depends_on,
                    "added": [d for d in task.depends_on if d not in old_deps],
                    "removed": [d for d in old_deps if d not in task.depends_on]
                }

                # Update blocked status
                self._update_blocked_status(task_id, collection)

            # Manage dependencies - ADD (incremental) - only if set_depends_on was not used
            elif add_depends_on:
                added = []
                for dep_id in add_depends_on:
                    if dep_id not in task.depends_on:
                        task.depends_on.append(dep_id)
                        # Update reverse dependency
                        collection.tasks[dep_id].blocks.append(task_id)
                        added.append(dep_id)

                if added:
                    task.updated_at = datetime.now(UTC)
                    changes["dependencies_added"] = ", ".join(added)  # type: ignore[assignment]

                    # Update blocked status
                    self._update_blocked_status(task_id, collection)

            # Manage dependencies - REMOVE (incremental), after an ADD in the same call - only if set_depends_on
            # was not used
            if set_depends_on is None and remove_depends_on:
                removed = []
                for dep_id in remove_depends_on:
                    if dep_id in task.depends_on:
                        task.depends_on.remove(dep_id)
                        # Update reverse dependency
                        if dep_id in collection.tasks and task_id in collection.tasks[dep_id].blocks:
                            collection.tasks[dep_id].blocks.remove(task_id)
                        removed.append(dep_id)

                if removed:
                    task.updated_at = datetime.now(UTC)
                    changes["dependencies_removed"] = ", ".join(removed)  # type: ignore[assignment]

                    # Update blocked status
                    self._update_blocked_status(task_id, collection)

            # Save
            if self._auto_save:
                await self._save_session_async(session_id, collection)

            # Calculate is_blocked for response
            is_blocked = self._is_blocked(task, collection)

            # Build dependency info for response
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
                what = ", ".join(changes) if changes else "no changes"
                await status.end(f"Updated {task_id}: {what[:60]}")

            return {
                "task_id": task_id,
                "status": "updated",
                "changes": changes,
                "is_blocked": is_blocked,
                "dependency_info": {
                    "blocked_by": blocked_by,
                    "blocking": blocking,
                    "all_dependencies_met": len(blocked_by) == 0,
                },
                "task": task.model_dump(mode='json'),
            }

        except Exception as e:
            logger.error(f"Error updating task {task_id}: {e}", exc_info=True)
            if status:
                await status.error(f"Internal error: {e}")
            raise TodoError(f"Failed to update task: {e}") from e

    async def delete_todo(
        self,
        task_id: str,
        cascade: bool = False,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Delete a task (public API for web endpoints).

        Args:
            task_id: Task identifier
            cascade: If true, also delete dependent tasks
            context: tool call context

        Returns:
            Deletion summary with cascade list
        """
        return await self._delete_todo_impl(
            task_id=task_id,
            cascade=cascade,
            context=context,
        )

    async def _delete_todo_impl(
        self,
        task_id: str,
        cascade: bool = False,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Internal implementation for delete_todo (called by todo() wrapper).


        Args:
            task_id: Task identifier
            cascade: If true, also delete dependent tasks
            context: tool call context

        Returns:
            Deletion summary with cascade list

        Raises:
            ValidationError: If task not found
            DependencyError: If task has dependents and cascade=False
            StorageError: If save fails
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
                logger.info(f"Delete rejected (task not found): {task_id}")
                if status:
                    await status.error(msg)
                return {
                    "task_id": task_id,
                    "status": "not_found",
                    "message": msg,
                }

            task = collection.tasks[task_id]

            # Check for dependents - inform agent instead of raising error
            if task.blocks and not cascade:
                msg = (
                    f"Cannot delete task {task_id}: {len(task.blocks)} task(s) depend on it. "
                    f"Use cascade=True to delete all: {', '.join(task.blocks)}"
                )
                logger.info(f"Delete rejected (has dependencies): {task_id}")
                if status:
                    await status.error(msg)
                # Return informative response instead of raising exception
                return {
                    "task_id": task_id,
                    "status": "rejected",
                    "reason": "has_dependents",
                    "message": msg,
                    "dependent_tasks": task.blocks,
                }

            # Cascade delete
            cascade_deleted = []
            if cascade and task.blocks:
                for block_id in list(task.blocks):
                    if block_id in collection.tasks:
                        # Recursive cascade (call implementation directly).
                        # WITHOUT _status: all frames share one StatusScope,
                        # so the deepest child used to call status.end() and
                        # set ended=True -- the end line of the task that was
                        # actually requested was a no-op after that.
                        sub_context = {k: v for k, v in (context or {}).items()
                                       if k != "_status"}
                        sub_result = await self._delete_todo_impl(
                            task_id=block_id,
                            cascade=True,
                            context=sub_context
                        )
                        cascade_deleted.append(block_id)
                        cascade_deleted.extend(sub_result.get("cascade_deleted", []))

            # Remove from parent dependencies
            for dep_id in task.depends_on:
                if dep_id in collection.tasks:
                    dep_task = collection.tasks[dep_id]
                    if task_id in dep_task.blocks:
                        dep_task.blocks.remove(task_id)

            # Delete task
            del collection.tasks[task_id]

            # Save
            if self._auto_save:
                await self._save_session_async(session_id, collection)

            # Short status message
            if status:
                await status.end(
                    f"Deleted {task_id}"
                    + (f" + {len(cascade_deleted)} dependent task(s)"
                       if cascade_deleted else ""))

            return {
                "task_id": task_id,
                "status": "deleted",
                "cascade_deleted": cascade_deleted,
            }

        except Exception as e:
            logger.error(f"Error deleting task {task_id}: {e}", exc_info=True)
            if status:
                await status.error(f"Internal error: {e}")
            raise TodoError(f"Failed to delete task: {e}") from e
