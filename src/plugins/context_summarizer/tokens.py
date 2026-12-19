"""How full the context is: the window, the counted or estimated tokens."""

from __future__ import annotations

import logging
from typing import Dict, List

from agent_system.hooks import HookContext
from agent_system.llm.models import ChatMessage
from agent_system.llm.token_utils import estimate_token_count

from .base import SummarizerBase
from .usage import _client_model, _provider_count, _usage_tracker

logger = logging.getLogger(__name__)


class TokenCounting(SummarizerBase):
    """How full the context is: the window, the counted or estimated tokens."""

    def _get_context_window(self, context: HookContext) -> int | None:
        """Extract context window size from agent's LLM config.

        Respects WebUI llm_profile overrides by checking context.llm first.

        Args:
            context: Hook context containing agent with config

        Returns:
            Context window size in tokens, or None if not available
        """
        # Check if context has LLM instance with context_window (respects override)
        if context.llm and hasattr(context.llm, 'context_window') and context.llm.context_window:
            return context.llm.context_window

        # Fallback: resolve from agent's default config
        if context.agent and hasattr(context.agent, 'agent_config') and hasattr(context.agent, 'system_config'):
            try:
                from agent_system.llm.factory import resolve_llm_config_for_agent

                resolved = resolve_llm_config_for_agent(
                    context.agent.system_config,
                    context.agent.agent_config
                )

                if resolved.spec.context_window:
                    return resolved.spec.context_window
            except Exception as e:
                logger.warning(f"[ContextSummarizer] Error resolving LLM config: {e}")

        logger.warning("[ContextSummarizer] Could not determine context window size")
        return None

    def _get_actual_or_estimated_tokens(self, context: HookContext, messages: List[Dict]) -> int:
        """Get actual token count from last LLM response or estimate from messages.

        Uses the MAXIMUM of:
        1. Actual prompt_tokens from last LLM response (via context_usage_tracker)
        2. Estimated tokens from current messages

        This ensures we trigger summarization if either metric exceeds threshold,
        preventing context overflow.

        Args:
            context: Hook context with session_id
            messages: Current message list

        Returns:
            Maximum of actual or estimated token count
        """
        estimated_tokens = self._estimate_tokens(messages)

        # Include tool definition tokens in estimation (they consume context window).
        # Prefer the per-request context.tools_schema (session-correct); fall back
        # to the agent's deprecated shared attr only if the context lacks it.
        tools_schema = getattr(context, 'tools_schema', None)
        if tools_schema is None and context.agent:
            tools_schema = getattr(context.agent, '_current_tools_schema', None)
        if tools_schema and isinstance(tools_schema, list):
            from agent_system.llm.token_utils import estimate_tools_token_count
            tool_tokens = estimate_tools_token_count(tools_schema)
            estimated_tokens += tool_tokens
            logger.debug(
                f"[ContextSummarizer] Added {tool_tokens} tool definition tokens "
                f"({len(tools_schema)} tools)"
            )

        actual_tokens = 0

        # Try to get actual tokens from context_usage_tracker's latest snapshot FOR THIS SESSION
        # This uses the previous LLM call's token count as baseline - if it was already high,
        # the next call will be at least as large (probably larger with new messages)
        try:
            tracker = _usage_tracker()
            if tracker is not None:
                # Get latest snapshot FOR THIS SESSION (not global _latest_snapshot!)
                # This filters by session_id to avoid interference from sub-agents
                latest = tracker.get_latest(session_id=context.session_id, message_count=len(messages))
                # Stale or counted by another model: not this list on this model's scale (_provider_count).
                actual_tokens = _provider_count(latest, _client_model(context.llm))
                logger.debug(
                    f"[ContextSummarizer] Got actual tokens from usage_tracker: {actual_tokens} "
                    f"(estimated: {estimated_tokens})"
                )
        except Exception as e:
            logger.debug(f"[ContextSummarizer] Could not get actual tokens from usage_tracker: {e}")

        # Return the MAXIMUM to ensure we trigger on either metric
        max_tokens = max(actual_tokens, estimated_tokens)

        if actual_tokens > 0 and estimated_tokens > 0:
            logger.info(
                f"[ContextSummarizer] Session {context.session_id}: Using max tokens - "
                f"actual={actual_tokens}, estimated={estimated_tokens}, using={max_tokens}"
            )

        return max_tokens

    def _invalidate_usage_tracker_session(
        self, 
        context: HookContext, 
        session_id: str, 
        reason: str
    ) -> None:
        """Mark usage tracker data as stale after context optimization.
        
        This prevents subsequent hooks from using outdated token counts
        that don't reflect the optimized message list.
        
        Args:
            context: Hook context with agent reference
            session_id: Session to invalidate
            reason: Reason for invalidation (for logging)
        """
        try:
            tracker = _usage_tracker()
            if tracker is not None:
                tracker.invalidate_session(session_id, reason)
        except Exception as e:
            logger.debug(f"[ContextSummarizer] Could not invalidate usage_tracker session: {e}")

    def _estimate_tokens(self, messages: List[Dict]) -> int:
        """Estimate token count for messages using agent system's token estimation.

        Args:
            messages: List of message dictionaries

        Returns:
            Estimated token count
        """
        # Convert dict messages to ChatMessage for proper token estimation
        chat_messages = []
        for msg in messages:
            try:
                chat_messages.append(ChatMessage(**msg) if isinstance(msg, dict) else msg)
            except Exception as e:
                logger.warning(f"[ContextSummarizer] Could not convert message to ChatMessage: {e}")
                # Fallback: skip this message in estimation
                continue

        return estimate_token_count(chat_messages)
