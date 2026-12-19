"""The pre_llm_call hook: open sessions into the prompt."""

from __future__ import annotations

import logging
from typing import Any

from agent_system.hooks.plugin_hook import HookContext, HookResult

from .base import ThinkingBase
from .models import SessionState

logger = logging.getLogger(__name__)


class ThinkingPrompt(ThinkingBase):
    """The pre_llm_call hook: open sessions into the prompt."""

    async def on_pre_llm_call(self, context: HookContext) -> HookResult:
        """
        Inject active sequential thinking sessions into system prompt before LLM call.

        This hook (defined in schema.yaml as inject_active_sessions) automatically
        adds recent thoughts from active sessions to the agent's context,
        providing reasoning continuity without explicit tool calls.

        Configuration is loaded from schema.yaml config section.

        Args:
            context: Hook context with messages, session_id, agent

        Returns:
            HookResult with modified=True if session info was injected
        """
        if not context.messages:
            logger.debug("SequentialThinkingHook: No messages in context, skipping")
            return HookResult(success=True, modified=False, context=context)

        if not context.session_id:
            logger.debug("SequentialThinkingHook: No session_id in context, skipping")
            return HookResult(success=True, modified=False, context=context)

        try:
            # The same sweep as a thinking call: never show a session the next call finds gone
            self._cleanup_old_sessions()
            # The server entry's keys, with the calling agent's own
            # hooks.overrides entry on top -- the registry hands that over as
            # context.hook_config, and without this it was read by nobody.
            agent_settings = context.hook_config or {}

            def setting(key: str, default: Any) -> Any:
                return agent_settings.get(key, getattr(self.server_config, key, default))

            max_thoughts = setting("max_thoughts_in_prompt", 5)
            show_branch_info = setting("show_branch_info", True)
            format_type = setting("format", "markdown")
            max_sessions_in_prompt = setting("max_sessions_in_prompt", 1)
            show_quick_actions = setting("show_quick_actions", True)

            # Find active sequential thinking sessions for this agent session
            agent_session_id = context.session_id
            thinking_session_ids = self._agent_session_mapping.get(agent_session_id, [])

            # Get valid sessions sorted by last accessed (most recent first)
            active_sessions = []
            if thinking_session_ids:
                valid_sessions = [
                    self._sessions[sid] for sid in thinking_session_ids
                    if sid in self._sessions
                ]
                if valid_sessions:
                    # Sort by last_accessed descending
                    active_sessions = sorted(valid_sessions, key=lambda s: s.last_accessed, reverse=True)
                    # Limit to max_sessions_in_prompt
                    active_sessions = active_sessions[:max_sessions_in_prompt]
                    logger.debug(
                        f"Found {len(valid_sessions)} thinking session(s) for agent session {agent_session_id}, "
                        f"showing {len(active_sessions)} most recent"
                    )

            from agent_system.llm.message_roles import DEVELOPER
            from agent_system.llm.models import ChatMessage

            if active_sessions:
                # Format active sessions (one or multiple)
                if len(active_sessions) == 1:
                    session_prompt = self._format_session_for_prompt(
                        active_sessions[0], max_thoughts, show_branch_info, format_type,
                        show_quick_actions
                    )
                else:
                    # Multiple sessions - format with dividers
                    session_prompt = self._format_multiple_sessions_for_prompt(
                        active_sessions, max_thoughts, show_branch_info, format_type,
                        show_quick_actions
                    )

                total_thoughts = sum(len(s.thoughts) for s in active_sessions)
                logger.info(
                    f"[SequentialThinkingHook] Injecting {len(active_sessions)} session(s) "
                    f"with {total_thoughts} total thoughts"
                )
            else:
                session_prompt = None

            # Append-only: the block is a turn in the history, not a text
            # at the head rebuilt on every call. At the head it changed the
            # prompt prefix every step, so the whole history was paid for
            # again; appended at the end, everything before it stays
            # byte-identical. The previous block stays where it is, and one
            # that compaction took away simply comes back.
            previous = next(
                (msg for msg in reversed(context.messages)
                 if getattr(msg, 'injected_by', None) == self.name), None)
            if session_prompt is None:
                # Nothing to show: no block at all, no advert for the tool.
                # Only when an earlier block stands in the history does one
                # short note say it is over -- that block would keep claiming
                # otherwise.
                if previous is None:
                    return HookResult(success=True, modified=False, context=context)
                session_prompt = self.NOTHING_OPEN
            if previous is not None and previous.content == session_prompt:
                return HookResult(success=True, modified=False, context=context)

            context.messages.append(ChatMessage(
                role=DEVELOPER,
                content=session_prompt,
                injected_by=self.name,
            ))

            return HookResult(success=True, modified=True, context=context)

        except Exception as e:
            logger.error(f"SequentialThinkingHook failed: {e}", exc_info=True)
            # Don't fail the entire LLM call if hook fails
            return HookResult(success=True, modified=False, context=context)

    def _format_session_for_prompt(
        self,
        session: SessionState,
        max_thoughts: int,
        show_branch_info: bool,
        format_type: str = "markdown",
        show_quick_actions: bool = True
    ) -> str:
        """Format active session for injection into prompt.

        Nothing here may change unless the session does. The message sits right
        behind the system prompt and is rebuilt before every step; it used to
        carry "Started: 19s ago" and "(8s ago)" per thought, so every call of a
        run changed the front of the prompt and re-billed the whole
        conversation behind it, on steps that never touched this tool.
        """
        if format_type == "markdown":
            lines = []
            lines.append("## Active Sequential Thinking Session\n")
            lines.append(f"**Session ID**: `{session.session_id}`")
            lines.append(f"**Progress**: {session.last_number}/{session.total_thoughts_estimate} thoughts\n")

            # Show recent thoughts
            recent_thoughts = session.thoughts[-max_thoughts:] if max_thoughts > 0 else session.thoughts

            if recent_thoughts:
                lines.append("**Recent thoughts:**")
                for thought in recent_thoughts:
                    branch_tag = f" [{thought.branch_id}]" if show_branch_info and thought.branch_id != "main" else ""
                    revision_tag = f" (revises #{thought.revises_thought})" if thought.is_revision else ""

                    # Truncate long thoughts
                    content = thought.content[:150] + "..." if len(thought.content) > 150 else thought.content

                    lines.append(
                        f"- **Thought #{thought.number}**{branch_tag}{revision_tag}: {content}"
                    )

            # Show branch info if enabled
            if show_branch_info and len(session.branches) > 1:
                lines.append(f"\n**Current branch**: `{session.current_branch}`")
                lines.append(f"**Available branches**: {', '.join(f'`{b}`' for b in session.branches.keys())}")

            # Add quick actions if enabled
            if show_quick_actions:
                lines.append("\n**Parameter Groups:**")
                lines.append("- **Core**: `thought`, `thought_number`, `total_thoughts`, `next_thought_needed`")
                lines.append(f"- **Session**: `session_id='{session.session_id}'` (required for continuation)")
                lines.append("- **Revise**: `is_revision=true`, `revises_thought=<N>` (creates new entry, keeps number)")
                lines.append("- **Branch**: Create: `branch_from_thought=<N>`, `branch_id='name'` | Switch: `branch_id='name'` only")
                lines.append("\n**Examples:**")
                lines.append(f"- Continue: `{self.name}(session_id='{session.session_id}', thought='...', thought_number={session.last_number + 1}, ...)`")
                lines.append(f"- Revise #3: `{self.name}(session_id='{session.session_id}', thought='...', thought_number=3, is_revision=true, revises_thought=3, ...)`")
                lines.append(f"- Branch: `{self.name}(session_id='{session.session_id}', thought='...', branch_from_thought=2, branch_id='alt', ...)`")
            else:
                lines.append(f"\nContinue reasoning with `{self.name}()` or summarize findings if complete.")

            return "\n".join(lines)
        else:
            # Plain text format
            lines = [
                "Sequential Thinking Session Active",
                f"Session ID: {session.session_id}",
                f"Progress: {session.last_number}/{session.total_thoughts_estimate} thoughts",
                ""
            ]

            recent_thoughts = session.thoughts[-max_thoughts:] if max_thoughts > 0 else session.thoughts
            for thought in recent_thoughts:
                lines.append(f"Thought #{thought.number}: {thought.content[:100]}")

            return "\n".join(lines)

    def _format_multiple_sessions_for_prompt(
        self,
        sessions: list[SessionState],
        max_thoughts: int,
        show_branch_info: bool,
        format_type: str = "markdown",
        show_quick_actions: bool = True
    ) -> str:
        """Format multiple active sessions for injection into prompt."""
        if format_type == "markdown":
            lines = []
            lines.append(f"## Active Sequential Thinking Sessions ({len(sessions)})\n")

            for i, session in enumerate(sessions, 1):
                # Session header
                lines.append(f"### Session {i}: `{session.session_id}`")
                lines.append(f"**Progress**: {session.last_number}/{session.total_thoughts_estimate} thoughts")

                # Show recent thoughts (reduced for multi-session view)
                thoughts_to_show = min(max_thoughts, 3) if max_thoughts > 0 else 3  # [-0:] would be all
                recent_thoughts = session.thoughts[-thoughts_to_show:]

                if recent_thoughts:
                    lines.append("**Recent thoughts:**")
                    for thought in recent_thoughts:
                        branch_tag = f" [{thought.branch_id}]" if show_branch_info and thought.branch_id != "main" else ""

                        # Truncate for compactness
                        content = thought.content[:100] + "..." if len(thought.content) > 100 else thought.content
                        lines.append(f"- **#{thought.number}**{branch_tag}: {content}")

                # Add divider between sessions (except after last)
                if i < len(sessions):
                    lines.append("")

            # Add quick actions for all sessions
            if show_quick_actions:
                lines.append("\n**Quick actions:**")
                lines.append(f"- Continue session: `{self.name}(thought='...', session_id='<session_id>', ...)`")
                lines.append(f"- Get summary: `{self.name}_get_summary(session_id='<session_id>')`")

            return "\n".join(lines)
        else:
            # Plain text format for multiple sessions
            lines = [
                f"Sequential Thinking: {len(sessions)} Active Sessions",
                ""
            ]

            for i, session in enumerate(sessions, 1):
                lines.append(f"Session {i}: {session.session_id}")
                lines.append(f"Progress: {session.last_number}/{session.total_thoughts_estimate} thoughts")

                # Show fewer thoughts in plain text
                thoughts_to_show = min(max_thoughts, 2) if max_thoughts > 0 else 2
                recent_thoughts = session.thoughts[-thoughts_to_show:]
                for thought in recent_thoughts:
                    content = thought.content[:80] + "..." if len(thought.content) > 80 else thought.content
                    lines.append(f"  #{thought.number}: {content}")

                if i < len(sessions):
                    lines.append("")

            return "\n".join(lines)
