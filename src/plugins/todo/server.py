"""TODO Management Plugin - Tool Server Implementation

Provides persistent task tracking and lifecycle management for agent workflows.
Complements sequential_thinking plugin: tracks WHAT to do (vs HOW to think).

Key features:
- Ultra-minimal design: 1 tool (todo) with multi-mode detection
- Unrestricted status transitions (no state machine)
- DELETE mode integrated (via delete=true parameter)
- Task dependency tracking (depends_on, blocks, circular detection)
- JSON file persistence (data/todos/{session_id}.json)
- System prompt injection hook (auto-inject tasks before LLM calls)
- Progress metrics and filtering"""

import logging
from typing import Any, Dict

from .models import ValidationError
from .prompt import TodoPrompt
from .writes import TodoWrites

logger = logging.getLogger(__name__)


class TodoServer(TodoPrompt, TodoWrites):
    """TODO Management Tool Server with Hook Integration
    
    Provides task lifecycle tracking with dependency management and persistence.
    Implements PluginHook to inject tasks into system prompts (hooks defined in schema.yaml).
    Hook configuration is loaded from schema.yaml config section."""

    async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Main tool entry point - called when tool name matches server name ({{name}}).

        Multi-mode task management tool with explicit operation parameter.

        Operations:
        - create: Create new task (requires: title)
        - update: Update existing task (requires: task_id + fields)
        - delete: Delete task (requires: task_id, optional: cascade)
        - list: Query tasks with filters (optional: filter_status, filter_priority, filter_tags, only_unblocked, limit)
        - get: Get single task details (requires: task_id)
        - summary: Get progress statistics (no parameters required)

        Args:
            params: Tool parameters dict containing:
                - operation: Required operation type (create/update/delete/list/get/summary)
                - title: Task title (required for CREATE)
                - task_id: Task ID (required for UPDATE/GET/DELETE)
                - description, status, progress, priority, tags, depends_on, note: Task fields
                - thinking_session_id, thought_number: Integration fields
                - filter_status, filter_priority, filter_tags, only_unblocked, limit: LIST query filters
                - cascade: Delete dependent tasks (for DELETE operation)
                - context: System parameters (includes _status for progress reporting)

        Returns:
            Dict with operation type and result (task/tasks/summary)
        """
        # Extract operation (required)
        operation = params.get("operation")
        if not operation:
            raise ValidationError(
                "Missing required parameter 'operation'. "
                "Must be one of: create, update, delete, list, get, summary"
            )

        # Extract common parameters
        task_id = params.get("task_id")
        title = params.get("title")
        description = params.get("description")
        status = params.get("status")
        progress = params.get("progress")
        priority = params.get("priority", "medium")
        tags = params.get("tags")
        depends_on = params.get("depends_on")
        add_depends_on = params.get("add_depends_on")
        remove_depends_on = params.get("remove_depends_on")
        note = params.get("note")
        filter_status = params.get("filter_status")
        filter_priority = params.get("filter_priority")
        filter_tags = params.get("filter_tags")
        only_unblocked = params.get("only_unblocked", False)
        limit = params.get("limit")
        cascade = params.get("cascade", False)
        allow_duplicates = params.get("allow_duplicates", False)
        idempotency_key = params.get("idempotency_key")
        context = params.get("context") or {}

        # Extract session_id from params and inject into context
        # Priority 1: _session_id (internal, from agent)
        if "_session_id" in params:
            context["_session_id"] = params["_session_id"]
        # Priority 2: session_id (from tool parameter or CLI)
        elif "session_id" in params:
            context["session_id"] = params["session_id"]

        # Inject agent_name from params into context
        if "_agent_name" in params:
            context["agent_name"] = params["_agent_name"]

        # Inject _status from params into context for helper methods
        if "_status" in params:
            context["_status"] = params["_status"]

        # ============================================================
        # Operation dispatch
        # ============================================================

        if operation == "create":
            if not title:
                msg = "CREATE operation requires 'title' parameter"
                logger.info("Manage rejected (missing title): operation=create")
                return {
                    "status": "validation_failed",
                    "message": msg,
                }
            return await self.create_todo(
                title=title,
                description=description,
                priority=priority,
                tags=tags,
                depends_on=depends_on,
                allow_duplicates=allow_duplicates,
                idempotency_key=idempotency_key,
                context=context,
            )

        elif operation == "update":
            if not task_id:
                msg = "UPDATE operation requires 'task_id' parameter"
                logger.info("Manage rejected (missing task_id): operation=update")
                return {
                    "status": "validation_failed",
                    "message": msg,
                }

            # Handle depends_on parameter: if passed directly, treat as "set" operation
            # (replace all dependencies), otherwise use add/remove for incremental changes
            set_depends_on = None
            final_add_depends_on = add_depends_on
            final_remove_depends_on = remove_depends_on

            if depends_on is not None:
                # User passed depends_on directly → replace all dependencies
                set_depends_on = depends_on if isinstance(depends_on, list) else [depends_on]

            return await self.update_todo(
                task_id=task_id,
                new_status=status,
                progress=progress,
                priority=params.get("priority"),  # the create default is no change here: medium must stay settable
                add_note=note,
                add_tags=tags,
                set_depends_on=set_depends_on,
                add_depends_on=final_add_depends_on,
                remove_depends_on=final_remove_depends_on,
                context=context,
            )

        elif operation == "delete":
            if not task_id:
                msg = "DELETE operation requires 'task_id' parameter"
                logger.info("Manage rejected (missing task_id): operation=delete")
                return {
                    "status": "validation_failed",
                    "message": msg,
                }
            return await self._delete_todo_impl(
                task_id=task_id,
                cascade=cascade,
                context=context,
            )

        elif operation == "list":
            return await self.list_todos(
                filter_status=filter_status,
                filter_priority=filter_priority,
                filter_tags=filter_tags,
                only_unblocked=only_unblocked,
                limit=limit,
                offset=params.get("offset") or 0,
                context=context,
            )

        elif operation == "get":
            if not task_id:
                msg = "GET operation requires 'task_id' parameter"
                logger.info("Manage rejected (missing task_id): operation=get")
                return {
                    "status": "validation_failed",
                    "message": msg,
                }
            return await self.get_todo(
                task_id=task_id,
                context=context,
            )

        elif operation == "summary":
            return await self.get_progress_summary(
                context=context,
            )

        else:
            msg = (
                f"Invalid operation '{operation}'. "
                f"Must be one of: create, update, delete, list, get, summary"
            )
            logger.info(f"Manage rejected (invalid operation): {operation}")
            return {
                "status": "validation_failed",
                "message": msg,
            }
