"""What the run tells the model besides the conversation: the system prompt and the run's notes.

The system prompt (rendered by prompt_strategies.py, or by a subclass's get_custom_system_prompt);
the notes a run writes into the conversation as the developer (the step budget, an answer cut off at
the output cap, the structured output's format and what is wrong with an answer) with the check of a
structured answer; and the pick between the messages before and after the pre-LLM hooks.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ....llm.message_roles import DEVELOPER
from ....llm.models import ChatMessage
from ....llm.structured_output import STRUCTURED_OUTPUT_UNAVAILABLE, ResponseFormat, check_answer
from ..prompt_strategies import PromptRenderer, PromptContext

if TYPE_CHECKING:
    from ..server import Agent

logger = logging.getLogger(__name__)


class PromptsMixin:
    """The system prompt and the run's notes (see the module docstring).

    Relies on Agent.__init__ for ``name``, ``agent_config``, ``system_config``, ``registry``,
    ``_session_tracker`` and ``_tool_integration_manager``.
    """

    def get_custom_system_prompt(self: Agent, context: Dict[str, Any]) -> Optional[str]:  # pragma: no cover - default noop
        """Subclass hook: the whole rendered system prompt, or None (or "") for the one the config gives.

        *context* carries 'tools', 'max_steps' and, if enabled, the auto datetime context.
        """
        return None

    #: Agents with fewer allowed steps get no step-budget note: a judge or extractor that answers in one call would
    #: read "finish now" as part of its task.
    _STEP_BUDGET_NOTE_MIN_STEPS = 5
    #: The note rides on this many of the last steps.
    _STEP_BUDGET_NOTE_LAST_STEPS = 2

    @staticmethod
    def _structured_output_note(text: str, marker: str) -> ChatMessage:
        """What the run tells a model about its structured answer: the format (to a model that does not get it as a
        field), or what is wrong with the answer it gave. injected_by keeps it from counting as a turn."""
        return ChatMessage(role=DEVELOPER, content=text, timestamp=datetime.now(timezone.utc),
                           injected_by=marker)

    @staticmethod
    async def _check_structured_answer(content: str, response_format: ResponseFormat, request_id: str) -> Any:
        """The answer's check, in the schema worker's process under its deadline: the schema is the caller's, and this
        process never runs jsonschema or a regex on it."""
        from ....core.request_context import get_request_user

        return await check_answer(content, response_format, owner=get_request_user(request_id))

    @staticmethod
    def _structured_output_unavailable(checked: Any) -> dict:
        """The error event of a run whose answer the checker could not look at (busy, broken): no verdict."""
        return {"type": "error", "error_type": STRUCTURED_OUTPUT_UNAVAILABLE,
                "message": "Structured output: the answer could not be checked, the checker is not available: "
                           + "; ".join(checked.errors)}

    @staticmethod
    def _structured_output_failure(errors: List[str], *, corrected: bool) -> str:
        when = " after one correction" if corrected else ""
        return (f"Structured output: the final answer does not match the requested format{when}: "
                + "; ".join(errors))

    @staticmethod
    def _output_cap_note(completion_tokens: Optional[int]) -> ChatMessage:
        """What the run tells a model whose answer the output cap cut off. injected_by keeps it from counting as a
        turn."""
        at = f" ({completion_tokens} tokens)" if completion_tokens else ""
        return ChatMessage(
            role=DEVELOPER,
            content=(f"Your last answer was cut off at the output limit{at}. Everything after the cut is "
                     "lost, including any tool call you were writing -- nothing of it was executed. Do not "
                     "send it again in one piece: write a large file in parts (create it, then add section "
                     "by section), or keep the answer shorter."),
            timestamp=datetime.now(timezone.utc),
            injected_by="agent.output_cap",
        )

    @classmethod
    def _step_budget_note(cls, step: int, max_steps: int) -> Optional[ChatMessage]:
        """A note on the steps left, for the last steps of a run; else None.

        In the history, not in the system prompt: that is the start of the prefix the provider caches, and a
        count in it would re-bill the whole conversation on every step.

        step == max_steps is the final call after the budget; it gets the max-steps request whatever the budget.
        """
        if step >= max_steps:
            return ChatMessage(
                role=DEVELOPER,
                content=(
                    f"This request has reached its maximum number of steps ({max_steps}). "
                    "Please provide your final answer to it NOW based on the information you have gathered. "
                    "Do NOT use any tools in this response - just give me your best answer or summary of what you've accomplished."
                ),
                timestamp=datetime.now(timezone.utc),
                injected_by="agent.max_steps",
            )
        steps_left = max_steps - (step + 1)
        if max_steps < cls._STEP_BUDGET_NOTE_MIN_STEPS or steps_left >= cls._STEP_BUDGET_NOTE_LAST_STEPS:
            return None
        if steps_left == 0:
            note = (f"This is step {max_steps} of {max_steps} of this request, the last one. Finish now with what "
                    f"your task requires, the final answer or the closing tool call, using what "
                    f"you have, and say what is still missing.")
        else:
            note = (f"Step {step + 1} of {max_steps} of this request: {steps_left} step left after this one. "
                    f"Start wrapping up and do not begin new lines of work.")
        # Marked: hooks that look for the last message a person wrote must not take this one.
        return ChatMessage(role=DEVELOPER, content=note, timestamp=datetime.now(timezone.utc),
                           injected_by="agent.step_budget")

    @staticmethod
    def _select_llm_messages(
        pre_hook_messages: List[ChatMessage],
        modified_messages: Optional[List[ChatMessage]],
    ) -> List[ChatMessage]:
        """The message list to send to the LLM: the hooks' one, if they returned a new list.

        List identity is the whole signal; a hook that changes the list in place is not seen. A returned list
        is taken as it is: it carries the system blocks hooks inject beside the agent's own, which a list put
        together from the messages before the hooks would lose.
        """
        if modified_messages is not None and modified_messages is not pre_hook_messages:
            return modified_messages
        return pre_hook_messages

    def _render_prompts(
        self: Agent, 
        usable_tools: List[str], 
        max_steps: int, 
        current_step: int,
        session_id: Optional[str] = None
    ) -> tuple[str, Optional[str]]:
        """Render (system_prompt, tools_prompt or None) for these tools; prompt_strategies.py has the order of the
        sources."""
        session_template_vars = None
        if session_id and hasattr(self, '_session_tracker') and self._session_tracker:
            session_template_vars = self._session_tracker.get_session_template_vars(session_id)
        
        renderer = PromptRenderer()
        context = PromptContext(
            agent_name=self.name,
            agent_config=self.agent_config,
            system_config=self.system_config,
            available_tools=usable_tools,
            max_steps=max_steps,
            current_step=current_step,
            agent_instance=self,  # Pass self for hook access
            session_template_vars=session_template_vars,
            plugins=self._enabled_plugin_types(),
            mcp_servers=self._enabled_mcp_servers(),
        )
        return renderer.render(context)

    def _enabled_plugin_types(self: Agent) -> list[str]:
        """Plugin types installed and switched on (see ToolServerRegistry)."""
        plugin_types = getattr(getattr(self, "registry", None), "plugin_types", None)
        return plugin_types() if callable(plugin_types) else []

    def _enabled_mcp_servers(self: Agent) -> list[str]:
        """External MCP servers switched on, sorted -- not which are connected: a connection comes and goes, and the
        prompt must not change with it."""
        manager = getattr(self, "_tool_integration_manager", None)
        integration = getattr(manager, "tool_integration", None)
        if integration is None:
            return []
        return sorted(integration.configured_external_servers)

    async def get_current_system_prompt(self: Agent) -> str:
        """Async: render current system prompt (diagnostics endpoint)."""
        try:
            # Expanded as the run does it: `tools` in the prompt would read server names here and tool names there.
            _schemas, _mapping, usable_tools = await self._all_schemas()
        except Exception as e:
            logger.warning(f"Failed to list usable tools for system prompt: {e}", exc_info=True)
            usable_tools = []
        system_msg, _ = self._render_prompts(usable_tools, self._max_steps(), current_step=0)
        return system_msg
