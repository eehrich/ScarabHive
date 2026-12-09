"""Token readings, the model's window and prompt cache, and the usage tracker.

Split out of hooks.py as the ``TokenReading`` mixin of ``ContextEngineerPlugin``.
"""

from __future__ import annotations

import logging
import threading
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


def _call_model(context: HookContext) -> str:
    """The model string of the client this call goes to, "" where unknown.

    The same expression the usage tracker records a call's model with (context_usage_tracker/plugin.py), so the
    two compare: keep them alike. A string per client, not per provider: the same model over another route has a
    cache of its own and counts as another model here, which it is for the cache."""
    llm = context.llm
    model = (getattr(llm, "model", None) or getattr(llm, "model_name", "") or "") if llm is not None else ""
    return model if isinstance(model, str) else ""


#: Sessions whose last unchanged list (and learned scales) are kept for _learn_scale; the oldest go first.
_MAX_PASSED = 1000
#: The readings run in threads (asyncio.to_thread), several sessions at once: guards _token_passed/_token_scales.
_TOKEN_LOCK = threading.Lock()
#: A learned scale (provider count / estimate) outside this range is a pairing gone wrong, not a tokenizer.
_SANE_SCALE = (0.5, 3.0)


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
        strategy: LayeredCompactionStrategy,
        remember: bool = False,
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

        A count of ANOTHER model than this call's (a fallback, an escalation, a
        switched profile) is on that model's tokenizer: measured, a list read
        162k on one model and 250k on the next. It is not taken as the reading;
        the estimate is scaled by what this call's model was seen to count
        against the estimate (_token_scales, learned on the calls the hook let
        through unchanged), else the foreign count stands. Either is not on
        this model's scale, so it does not move the hysteresis base either.

        ``remember``: the list goes out as it is unless the hook changes it --
        kept to learn this model's scale from the count the call comes back with.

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
        target = _call_model(context)
        sid = context.session_id
        scales: dict[tuple[str, str], float] = self.__dict__.setdefault("_token_scales", {})
        passed: dict[str, tuple[str, int, int, float]] = self.__dict__.setdefault("_token_passed", {})
        with _TOKEN_LOCK:
            # Only the main reading replaces it: a second one of the same call (the gate's, without what
            # Pre-Layer T stores) must not take away the list this call sends.
            sent = (passed.pop if remember else passed.get)(sid, None)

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
                    with _TOKEN_LOCK:
                        _learn_scale(scales, sid, sent, latest)
                    foreign = latest.get('model') or ''
                    if target and foreign and foreign != target:
                        stale = True   # another tokenizer's count: not this model's scale
                        scale = scales.get((sid, target))
                        if scale:
                            actual_tokens = round(estimated_tokens * scale)
                        logger.info(
                            f"[ContextEngineer] Session {context.session_id}: last call on {foreign}, this one on "
                            f"{target} - reading "
                            + (f"the estimate x {scale:.2f} = {actual_tokens}" if scale
                               else f"{actual_tokens} as counted there (no scale learned for {target})"))
        except Exception as e:
            logger.debug(f"[ContextEngineer] Could not get actual tokens from usage_tracker: {e}")

        if remember and target:
            with _TOKEN_LOCK:
                passed[sid] = (target, estimated_tokens, len(messages), time.time())
                while len(passed) > _MAX_PASSED:   # sessions that ended never come to pop theirs
                    passed.pop(next(iter(passed)))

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
        switched = ""
        try:
            tracker = _usage_tracker()
            latest = tracker.get_latest(session_id=context.session_id) if tracker is not None else None
            # The cache that matters is THIS model's: its last call in the session, not the session's last call.
            # A run back from a fallback finds its model's prefix still warm; a model it never called, cold.
            target, last_model = _call_model(context), (latest or {}).get("model") or ""
            # The switch is told by the conversation calls (get_latest); the target's last call is any of its
            # calls -- a coding CLI's run records no context size and is not among them, and read from those
            # alone a CLI step after an API step found no call of its own and was cold one second after it.
            if latest and target and last_model and last_model != target:
                switched = f"switched from {last_model}, "
                # The id the tracker books the agent's calls under (context_usage_tracker/plugin.py).
                agent = context.agent
                at = tracker.last_call_time(context.session_id, target,
                                            getattr(agent, "agent_id", context.agent_name if agent else "unknown"))
                if at is None:
                    logger.info(f"[ContextEngineer] Session {context.session_id}: prompt cache cold "
                                f"({switched}no call on {target} yet) - compacting before the call")
                    return True
                latest = {"timestamp": at}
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
                    f"({switched}{pause / 60:.0f} min since the last call, cache {ttl:g} min) - compacting before the call")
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
        # The list the hook let through is not the one that goes out now: no scale to learn from it.
        with _TOKEN_LOCK:
            self.__dict__.get("_token_passed", {}).pop(session_id, None)
        try:
            tracker = _usage_tracker()
            if tracker is not None:
                tracker.invalidate_session(session_id, reason)
        except Exception as e:
            logger.debug(f"[ContextEngineer] Could not invalidate usage_tracker session: {e}")


def _learn_scale(scales: dict[tuple[str, str], float], session_id: str,
                 sent: tuple[str, int, int, float] | None, latest: dict[str, Any]) -> None:
    """This model's provider count against the estimate in this session, from the call the hook let through unchanged.

    ``sent`` is (model, estimate, messages, time) of that list; ``latest`` the count the call came back with.
    Paired only when it is that call's: same model, recorded after, and one or two messages longer (the answer;
    the second place takes what is appended after this hook -- the step budget note, a restoration block) -- a
    summary or a cut in between changes the count. Per session: the count carries what is added after the hook
    (instructions another hook injects, those blocks), a constant that a scale learned in a small session of
    another agent would multiply into a large one."""
    if not sent or not sent[1]:
        return
    model, estimate, count, at = sent
    grown = (latest.get("message_count") or 0) - count
    if latest.get("model") != model or (latest.get("timestamp") or 0) < at or not 0 < grown <= 2:
        return
    scale = (latest.get("prompt_tokens") or 0) / estimate
    if _SANE_SCALE[0] <= scale <= _SANE_SCALE[1]:
        scales.pop((session_id, model), None)
        scales[(session_id, model)] = scale
        while len(scales) > _MAX_PASSED:
            scales.pop(next(iter(scales)))
