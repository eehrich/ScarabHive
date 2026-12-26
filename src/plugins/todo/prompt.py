"""The pre_llm_call hook: the open tasks as a block in the prompt."""

import logging

from agent_system.hooks.plugin_hook import HookContext, HookResult
from agent_system.utils.params import as_bool

from .reads import TodoReads

logger = logging.getLogger(__name__)


class TodoPrompt(TodoReads):
    """The pre_llm_call hook: the open tasks as a block in the prompt."""

    async def on_pre_llm_call(self, context: HookContext) -> HookResult:
        """
        Inject TODO tasks into system prompt before LLM call.

        This hook (defined in schema.yaml as inject_todo_tasks) automatically
        adds active tasks from the current session to the agent's context,
        providing task awareness without explicit tool calls.

        Configuration: the schema.yaml ``config`` defaults, the server
        entry's ``hook_config:`` on top, and the calling agent's own
        ``hooks.overrides`` on top of that.

        Args:
            context: Hook context with messages, session_id, agent

        Returns:
            HookResult with modified=True if tasks were injected
        """
        if not context.messages:
            logger.debug("TodoHook: No messages in context, skipping")
            return HookResult(success=True, modified=False, context=context)

        if not context.session_id:
            logger.debug("TodoHook: No session_id in context, skipping")
            return HookResult(success=True, modified=False, context=context)

        try:
            # `self.config` is schema.yaml plus the server entry's
            # `hook_config:`; `context.hook_config` is what THIS agent put in
            # its own `hooks.overrides`, and the README has been offering that
            # since before the hook existed -- without it, every key an agent
            # sets there was read by nobody.
            settings = {**self.config, **(context.hook_config or {})}
            max_tasks = settings.get("max_tasks", 20)
            filter_status = settings.get("filter_status", [
                "not-started", "in-progress", "blocked"
            ])
            include_completed = as_bool(settings.get("include_completed", False))
            format_type = settings.get("format", "markdown")

            # Query tasks from current session
            result = await self.list_todos(
                filter_status=filter_status if not include_completed else None,
                context={"session_id": context.session_id}
            )
            if result and len(result.get("tasks", [])) > max_tasks:
                # The oldest first, as before -- but a task the user added is shown whatever its age: it is the
                # newest, and the limit would cut exactly the work they asked for.
                listed = result["tasks"]
                users = [t for t in listed if t.get("added_by") == "user"][:max_tasks]
                room = max_tasks - len(users)
                agents = [t for t in listed if t.get("added_by") != "user"][:room]
                keep = {t["task_id"] for t in users + agents}
                result = {**result, "tasks": [t for t in listed if t["task_id"] in keep]}

            from agent_system.llm.message_roles import DEVELOPER
            from agent_system.llm.models import ChatMessage

            tasks_list = result.get("tasks", []) if result else []
            previous = next(
                (msg for msg in reversed(context.messages)
                 if getattr(msg, 'injected_by', None) == "todo"), None)

            # Only what is open, and nothing at all while nothing is: no
            # advert for the tool in every session. The one exception is a
            # list that emptied -- an older block in the history would keep
            # claiming open tasks, so one short note says they are done.
            if tasks_list:
                task_prompt = self._format_tasks_for_prompt(tasks_list, format_type)
            elif previous is not None:
                task_prompt = self.NOTHING_OPEN
            else:
                return HookResult(success=True, modified=False, context=context)

            # Append-only: the list is a turn in the history, not a block at
            # the head rebuilt on every call. Rebuilt at the head it changed
            # the prompt prefix every step and the whole history was paid for
            # again; appended at the end, everything before it stays
            # byte-identical. The previous block stays where it is and is
            # superseded by this one, which is the last of them; and a block
            # compaction has taken away simply comes back, which is the same
            # branch as a first one.
            if previous is not None and previous.content == task_prompt:
                return HookResult(success=True, modified=False, context=context)

            context.messages.append(ChatMessage(
                role=DEVELOPER,
                content=task_prompt,
                injected_by="todo",
            ))

            return HookResult(success=True, modified=True, context=context)

        except Exception as e:
            logger.error(f"TodoHook failed: {e}", exc_info=True)
            # Don't fail the entire LLM call if hook fails
            return HookResult(success=True, modified=False, context=context)

    def _format_tasks_for_prompt(self, tasks: list, format_type: str = "markdown") -> str:
        """Format task list for injection into prompt."""
        if format_type == "markdown":
            lines = ["## Todo list\n"]

            for task in tasks:
                status_icon = self._get_status_icon(task["status"])
                priority_label = self._get_priority_label(task["priority"])

                lines.append(
                    f"- {status_icon} **{task['task_id']}**: {task['title']} "
                    f"[{priority_label}, {task['progress']}%]{self._by_user(task)}"
                )
                if task.get("added_by") == "user" and task.get("description"):
                    # every line indented: a line of its own would read as a task of the list
                    lines.append("  - " + task["description"].replace("\n", "\n    "))

                if task.get("depends_on"):
                    lines.append(f"  - Depends on: {', '.join(task['depends_on'])}")

                if task.get("blocks"):
                    lines.append(f"  - Blocks: {', '.join(task['blocks'])}")

            return "\n".join(lines)

        else:  # text format
            lines = ["=== Todo list ===\n"]

            for task in tasks:
                lines.append(
                    f"{task['task_id']}: {task['title']} "
                    f"[{task['status']}, {task['priority']}, {task['progress']}%]{self._by_user(task)}"
                )

            return "\n".join(lines)

    @staticmethod
    def _by_user(task: dict) -> str:
        """The mark of a task a person put on the list: work they asked for, not a step the agent planned."""
        return " (added by the user)" if task.get("added_by") == "user" else ""

    def _get_status_icon(self, status: str) -> str:
        """Map status to emoji/icon."""
        icons = {
            "not-started": "☐",
            "in-progress": "⏳",
            "completed": "✅",
            "blocked": "🚫",
            "cancelled": "❌"
        }
        return icons.get(status, "•")

    def _get_priority_label(self, priority: str) -> str:
        """Map priority to short label."""
        labels = {
            "critical": "🔴 CRIT",
            "high": "🟠 HIGH",
            "medium": "🟡 MED",
            "low": "🟢 LOW"
        }
        return labels.get(priority, priority.upper())
