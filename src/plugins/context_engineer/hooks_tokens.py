"""Token readings, the model's window and prompt cache, and the usage tracker.

Split out of hooks.py as the ``TokenReading`` mixin of ``ContextEngineerPlugin``.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

from agent_system.hooks import HookContext

from .compaction import CompactionConfig, LayeredCompactionStrategy

if TYPE_CHECKING:
    from .hooks import ContextEngineerPlugin

logger = logging.getLogger(__name__)


def _context_window(context: HookContext) -> int | None:
    """The window of the model this call goes to — the client's first, so an
    llm_profile override counts; the agent's configured model otherwise."""
    window = getattr(context.llm, "context_window", None)
    if isinstance(window, int) and window > 0:
        return window
    agent = context.agent
    if getattr(agent, "agent_config", None) is None or getattr(agent, "system_config", None) is None:
        return None
    try:
        from agent_system.llm.factory import resolve_llm_config_for_agent
        window = resolve_llm_config_for_agent(agent.system_config, agent.agent_config).spec.context_window
    except Exception as e:
        logger.debug("[ContextEngineer] no context window for %s: %s", context.agent_name, e)
        return None
    return window if isinstance(window, int) and window > 0 else None


def _cache_ttl_minutes(context: HookContext) -> float | None:
    """How long the provider keeps the prompt cache of the model this call goes to (prompt_cache_ttl_minutes).

    The client's own first -- build_client sets it, None included, so an llm_profile override counts; the agent's
    configured model for a client built elsewhere."""
    if hasattr(context.llm, "prompt_cache_ttl_minutes"):
        ttl = context.llm.prompt_cache_ttl_minutes
    else:
        agent = context.agent
        if getattr(agent, "agent_config", None) is None or getattr(agent, "system_config", None) is None:
            return None
        try:
            from agent_system.llm.factory import resolve_llm_config_for_agent
            ttl = resolve_llm_config_for_agent(agent.system_config, agent.agent_config).spec.prompt_cache_ttl_minutes
        except Exception as e:
            logger.debug("[ContextEngineer] no prompt cache ttl for %s: %s", context.agent_name, e)
            return None
    return float(ttl) if isinstance(ttl, (int, float)) and ttl > 0 else None


def _usage_tracker() -> Any:
    """The context_usage_tracker's tracker, None without one.

    Through the plugin registry, by instance name: ``agent.system_config.tool_registry``, asked here before,
    is an attribute no config carries -- every reading came back None, the gates ran on estimates alone and
    the cold-cache trigger never fired."""
    from agent_system.plugins.tool_adapter import plugin_tool_registry
    return getattr(plugin_tool_registry.get_plugin("context_usage_tracker"), "tracker", None)


class TokenReading:
    """Mixin of ContextEngineerPlugin: what the next call weighs, and whether its prompt cache is cold."""

    def _get_actual_or_estimated_tokens(
        self: ContextEngineerPlugin,
        context: HookContext,
        messages: list[dict[str, Any]],
        strategy: LayeredCompactionStrategy
    ) -> int:
        """The token count alone; see _read_tokens."""
        return self._read_tokens(context, messages, strategy)[0]

    def _read_tokens(
        self: ContextEngineerPlugin,
        context: HookContext,
        messages: list[dict[str, Any]],
        strategy: LayeredCompactionStrategy
    ) -> tuple[int, bool]:
        """Get actual token count from last LLM response or estimate from messages.

        The second value says whether the reading may move the hysteresis base:
        not when the session HAS provider counts but they are stale. Such a
        reading is the estimate alone, and the next fresh one is on the
        provider's scale again — measured against a base taken from the stale
        one, the growth jumped by the gap between the two scales.

        Uses the MAXIMUM of:
        1. Actual prompt_tokens from last LLM response (via context_usage_tracker)
        2. Estimated tokens from current messages (via strategy)

        This ensures we trigger compaction if either metric exceeds threshold,
        preventing context overflow.

        Args:
            context: Hook context with session_id
            messages: Current message list
            strategy: Compaction strategy for token estimation

        Returns:
            Maximum of actual or estimated token count, and whether it may move
            the hysteresis base
        """
        stale = False
        estimated_tokens = strategy._estimate_messages_tokens(messages)

        # Include tool definition tokens in estimation (they consume context window)
        # The per-request schema first; the agent attribute is shared by all of
        # its sessions and only a fallback for callers that build a bare context.
        tools_schema = context.tools_schema
        if tools_schema is None and context.agent and hasattr(context.agent, '_current_tools_schema'):
            tools_schema = context.agent._current_tools_schema
        if tools_schema and isinstance(tools_schema, list):
            from agent_system.llm.token_utils import estimate_tools_token_count
            tool_tokens = estimate_tools_token_count(tools_schema)
            estimated_tokens += tool_tokens
            logger.debug(
                f"[ContextEngineer] Added {tool_tokens} tool definition tokens "
                f"({len(tools_schema)} tools)"
            )

        actual_tokens = 0

        # Try to get actual tokens from context_usage_tracker's latest snapshot FOR THIS SESSION
        # This uses the previous LLM call's token count as baseline - if it was already high,
        # the next call will be at least as large (probably larger with new messages)
        try:
            tracker = _usage_tracker()
            # The latest snapshot FOR THIS SESSION: sub-agents' calls stay out
            latest = (tracker.get_latest(session_id=context.session_id, message_count=len(messages))
                      if tracker is not None else None)
            if latest:
                # Stale: the context was optimized or cut since that call, its count is not the current list's
                if latest.get('is_stale'):
                    stale = True
                    logger.debug(
                        f"[ContextEngineer] Ignoring stale usage_tracker data for session "
                        f"{context.session_id} (context was already optimized)"
                    )
                else:
                    actual_tokens = latest.get('prompt_tokens', 0)
                    logger.debug(
                        f"[ContextEngineer] Got actual tokens from usage_tracker: {actual_tokens} "
                        f"(estimated: {estimated_tokens})"
                    )
        except Exception as e:
            logger.debug(f"[ContextEngineer] Could not get actual tokens from usage_tracker: {e}")

        # Return the MAXIMUM to ensure we trigger on either metric
        max_tokens = max(actual_tokens, estimated_tokens)

        if actual_tokens > 0 and estimated_tokens > 0:
            logger.debug(
                f"[ContextEngineer] Session {context.session_id}: Using max tokens - "
                f"actual={actual_tokens}, estimated={estimated_tokens}, using={max_tokens}"
            )

        return max_tokens, not stale
    
    def _cache_is_cold(self: ContextEngineerPlugin, context: HookContext, cfg: CompactionConfig) -> bool:
        """Whether this session's last LLM call is longer ago than the provider keeps its prompt cache.

        The last call is the usage tracker's latest snapshot of the session -- in its database, so a wake in a new
        process reads it too. None there (no tracker, the session's first call): not cold -- nothing is cached,
        and nothing says how long ago."""
        try:
            tracker = _usage_tracker()
            latest = tracker.get_latest(session_id=context.session_id) if tracker is not None else None
        except Exception as e:
            logger.debug(f"[ContextEngineer] Could not read the last call from usage_tracker: {e}")
            return False
        last = (latest or {}).get("timestamp")
        if not isinstance(last, (int, float)) or last <= 0:
            return False
        ttl = _cache_ttl_minutes(context) or cfg.cache_cold_after_minutes
        pause = time.time() - last
        if not ttl or ttl <= 0 or pause <= ttl * 60:
            return False
        logger.info(f"[ContextEngineer] Session {context.session_id}: prompt cache cold "
                    f"({pause / 60:.0f} min since the last call, cache {ttl:g} min) - compacting before the call")
        return True

    def _invalidate_usage_tracker_session(
        self: ContextEngineerPlugin,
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
            logger.debug(f"[ContextEngineer] Could not invalidate usage_tracker session: {e}")
