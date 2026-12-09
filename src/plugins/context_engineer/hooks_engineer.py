"""The engineer_context hook: decide whether this LLM call compacts, run it, hand on the result.

Split out of hooks.py as the ``EngineerContextPipeline`` mixin of
``ContextEngineerPlugin``. The orchestrator keeps every gate and early return
in sight; what it hands off are the hysteresis decisions (hooks_hysteresis),
the restoration block (hooks_restoration) and the side effects after a run
(status line, panel history, persistence for the compact tool).
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from typing import TYPE_CHECKING, Any

from agent_system.hooks import HookContext, HookResult
from agent_system.llm.message_roles import is_injected_note
from agent_system.llm.models import ChatMessage
from agent_system.tools.status import StatusScope, status_bus

from .compaction import TOOL_RESULTS_SECTION, CompactionConfig, LayeredCompactionStrategy
from .hooks_hysteresis import _due_level, _hold_decision, _HysteresisMark, _update_base
from .hooks_restoration import _conversation_probe, _inject_restoration_block, _ShownBlock
from .hooks_tokens import _context_window

if TYPE_CHECKING:
    from .compaction import CompactionResult
    from .hooks import ContextEngineerPlugin

logger = logging.getLogger(__name__)


#: Marks and shown blocks kept per plugin instance, oldest dropped first. Not
#: tied to the session components: those are evicted after two idle hours or
#: beyond max_tracked_sessions, and a coordinator waiting on a large fan-out
#: lost its mark that way and compacted again on its next call.
_MAX_HYSTERESIS_MARKS = 10_000

# Compaction events kept for the panel, in memory and in the history file.
HISTORY_LIMIT = 1000


def _person_turn_behind_injections(messages: list[dict[str, Any]]) -> int:
    """Index of the last message behind what plugins appended after it, else -1.

    Skips injected notes (user/developer with ``injected_by``) and an injected
    tool exchange -- tool_preload appends ``[assistant(injected_by), tool...]``
    after the person's message, and a walk that stopped at its ``tool`` message
    never saw the new turn, so ``compact_media_after_user_message`` did not fire
    on any turn a preload ran.
    """
    last = len(messages) - 1
    while last >= 0:
        msg = messages[last]
        if is_injected_note(msg):
            last -= 1
            continue
        if msg.get("role") == "tool":
            start = last
            while start >= 0 and messages[start].get("role") == "tool":
                start -= 1
            caller = messages[start] if start >= 0 else None
            if caller is not None and caller.get("role") == "assistant" and caller.get("injected_by"):
                last = start - 1
                continue
        break
    return last


def _status_end_line(result: CompactionResult) -> str:
    """The end line of a run that changed something.

    The end line is what survives in the WebUI (it replaces the start line), so
    it must carry the result -- a bare 'completed' says nothing. The
    something_compacted gate guarantees at least one part below is non-zero.
    """
    parts = []
    if result.tokens_saved > 0:
        parts.append(f"saved {result.tokens_saved} tokens "
                     f"({result.reduction_percent:.1f}%)")
    if result.tool_results_stored:
        parts.append(f"{result.tool_results_stored} tool result(s) stored")
    if result.messages_archived:
        parts.append(f"{result.messages_archived} message(s) archived")
    if result.messages_dropped:
        parts.append(f"{result.messages_dropped} message(s) dropped")
    if result.messages_pruned:
        parts.append(f"{result.messages_pruned} message(s) pruned")
    media_total = (result.media_deduplicated
                   + result.media_compacted_after_event
                   + result.media_always_compacted)
    if media_total:
        parts.append(f"{media_total} media item(s) compacted")
    return "Context engineered: " + ", ".join(parts)


async def _emit_status(context: HookContext, session_id: str, result: CompactionResult,
                       current_tokens: int, cfg: CompactionConfig, *,
                       is_manual: bool, cache_cold: bool) -> None:
    """START/END status of a run that actually changed the context."""
    # A child of the request id, as context_summarizer does. With
    # the session id the per-request forwarder dropped the line:
    # it passes only the request's own id and its "_…" children,
    # so API and WebUI clients never saw it.
    status_id = context.request_id or session_id
    if context.request_id and context.agent is not None and hasattr(
            context.agent, "next_internal_tool_request_id"):
        status_id = await context.agent.next_internal_tool_request_id(
            context.request_id)
    async with StatusScope(
        status_bus,
        "context_engineer",
        status_id,
        start_msg=f"Engineering context: {current_tokens} tokens (target: {cfg.target_tokens}){' [MANUAL]' if is_manual else ''}{' [CACHE COLD]' if cache_cold else ''}",
    ) as scope:
        await asyncio.sleep(0.01)  # Allow START message to be delivered
        await scope.end(_status_end_line(result))


def _modified_context(context: HookContext, new_messages: list[ChatMessage]) -> HookContext:
    """The hook's context with the engineered messages, every other field carried on."""
    return HookContext(
        hook_type=context.hook_type,
        request_id=context.request_id,
        session_id=context.session_id,
        agent=context.agent,
        agent_name=context.agent_name,
        messages=new_messages,
        # Carried on: the next pre-LLM hook (context_summarizer) reads
        # the per-request schema from here, and without it fell back
        # to the agent's shared, racy _current_tools_schema.
        tools_schema=context.tools_schema,
        llm_response=context.llm_response,
        tool_call=context.tool_call,
        tool_result=context.tool_result,
        metadata=context.metadata,
        step=context.step,
        llm=context.llm,
        cancellation_token=context.cancellation_token
    )


def _persist_compacted(agent: Any, session_id: str, new_messages: list[ChatMessage]) -> None:
    """Stage the compacted conversation on the agent's session tracker (for the compact tool)."""
    # Filter out the ORIGINAL system message (agent's system prompt)
    # for persistence — it is rebuilt each turn from config. The
    # system messages that ARE compacted conversation must stay.
    #
    # This used to be a hand-written copy of that rule which knew
    # only about archived_ref, so it dropped the prune breadcrumb.
    from agent_system.servers.agent.components.hook_integration import (
        is_compaction_system_message,
    )
    conversation_msgs = [
        msg for msg in new_messages
        if msg.role != 'system' or is_compaction_system_message(msg)
    ]

    agent._session_tracker.set_compacted_messages(
        session_id, conversation_msgs
    )
    logger.debug(
        f"[ContextEngineer] Persisted {len(conversation_msgs)} compacted messages "
        f"for session {session_id}"
    )


def _result_metadata(result: CompactionResult, something_compacted: bool) -> dict[str, Any]:
    """The metadata of a run that got past the gates."""
    return {
        # modified is True on every run that got this far; this says
        # whether the messages actually changed.
        "compacted": something_compacted,
        # A run of the layers tried and thrown away (min_reduction):
        # the caller of the compact tool reads why nothing happened.
        **({"reason": "not_worth_it", "discarded_saving": result.discarded_saving}
           if result.discarded_saving is not None and not something_compacted else {}),
        "original_tokens": result.original_tokens,
        "final_tokens": result.final_tokens,
        "tokens_saved": result.tokens_saved,
        "reduction_percent": result.reduction_percent,
        "layers_applied": result.layers_applied,
        "tool_results_stored": result.tool_results_stored,
        "messages_archived": result.messages_archived,
        "messages_dropped": result.messages_dropped,
        "messages_pruned": result.messages_pruned,
        "media_deduplicated": result.media_deduplicated,
        "media_compacted_after_event": result.media_compacted_after_event
    }


class EngineerContextPipeline:
    """Mixin of ContextEngineerPlugin: the engineer_context hook and what it records."""

    async def engineer_context(self: ContextEngineerPlugin, context: HookContext) -> HookResult:
        """Apply context engineering to messages.
        
        Handler for 'engineer_context' hook defined in schema.yaml.
        
        Args:
            context: Hook context with messages and metadata
            
        Returns:
            HookResult with engineered messages
        """
        try:
            messages = context.messages or []
            
            if not messages:
                return HookResult(
                    success=True,
                    modified=False,
                    context=context,
                    metadata={"reason": "no_messages"}
                )
            
            session_id = context.session_id or "default"
            
            # Convert ChatMessage objects to dicts
            messages_as_dicts = []
            for msg in messages:
                if isinstance(msg, ChatMessage):
                    messages_as_dicts.append(msg.model_dump(exclude_none=True))
                else:
                    messages_as_dicts.append(msg)
            
            # Per-agent overrides via hooks.overrides[context_engineer.engineer_context]
            # in agent YAML — relax compaction thresholds for media-heavy agents
            # without changing the plugin-wide default.
            hook_overrides = context.hook_config if context.hook_config else None

            # Get session components (needed for token/byte estimation and compaction)
            components = self._get_session_components(session_id, overrides=hook_overrides)
            strategy: LayeredCompactionStrategy = components["strategy"]
            # Every decision below reads the SESSION's config. Reading the
            # plugin-level attributes here ignored an agent's own thresholds at
            # the gate, before the strategy that honours them was ever asked.
            # Bound to the window of the model THIS call goes to: the token
            # thresholds assume a large one (CompactionConfig.for_window).
            context_window = _context_window(context)
            cfg = strategy.bind_window(context_window)
            # Before the gate asks what arrives: whether a long result is worth
            # a summary is part of that question, and the LLM layer is reached
            # through the agent of THIS call, while the strategy outlives it.
            strategy.summarize = self._summarizer(context, cfg)
            strategy.checkpoint = self._checkpointer(context, cfg)

            # Get actual or estimated token usage (prefer actual from usage_tracker)
            # In a thread: the usage tracker's reading is SQLite with a 10 s busy timeout,
            # which stalled every session on the event loop.
            current_tokens, reading_is_whole = await asyncio.to_thread(
                self._read_tokens, context, messages_as_dicts, strategy, True)

            # A new tool result too big for the window (Pre-Layer T) is stored
            # whatever the thresholds and the hysteresis below say. Those decide
            # on the call as it will go out — without the results T stores. Read
            # again rather than subtracted: a provider count from the previous
            # call never contained them, and max(count, estimate) minus their
            # estimate undercut it.
            arrivals = strategy.oversized_arrivals(messages_as_dicts, context_window)
            gate_tokens = current_tokens
            gate_messages = messages_as_dicts
            if arrivals:
                gate_messages = list(messages_as_dicts)
                for i in arrivals:
                    gate_messages[i] = {**gate_messages[i], "content": ""}
                gate_tokens = min(current_tokens, (await asyncio.to_thread(
                    self._read_tokens, context, gate_messages, strategy))[0])

            # The hysteresis base follows every measurement, including the calls
            # the threshold gate below turns away: taken only on a call that
            # passed the gate, the first reading after a compaction would be the
            # one that crosses the threshold again, and it would hold exactly
            # the compaction that is due. Except readings of part of the picture:
            # stale provider counts (see _read_tokens), and the compact tool's,
            # which leaves the system prompt out — lowered to that, the next
            # call's reading was released by the prompt's size alone.
            # Read ONCE, here: the hold below decides on this same mark, not on
            # whatever another call of the session may have put in its place
            # during the awaits in between.
            mark = self._hysteresis_marks.get(session_id)
            if mark is not None and not (context.metadata or {}).get("partial_view"):
                _update_base(mark, gate_tokens, reading_is_whole)

            # The provider's prompt cache expired since this session's last call: compacting now
            # breaks nothing (compact_when_cache_cold).
            cache_cold = cfg.compact_when_cache_cold and await asyncio.to_thread(self._cache_is_cold, context, cfg)

            # Estimate request bytes using strategy's method (for Gemini 100MB limit check)
            # — of the call as it will go out, like the token gates above.
            request_bytes = strategy._estimate_request_bytes(gate_messages)
            bytes_exceeded = request_bytes > cfg.max_request_bytes

            if bytes_exceeded:
                logger.warning(
                    f"[ContextEngineer] Session {session_id}: Request size "
                    f"{request_bytes / (1024*1024):.1f}MB exceeds "
                    f"{cfg.max_request_bytes / (1024*1024):.0f}MB limit - forcing compaction"
                )
            
            # Check if compaction needed
            is_manual = context.metadata.get("manual_trigger", False) if context.metadata else False
            
            # Determine trigger event for media compaction BEFORE early return check
            # This is a pre_llm_call hook, so the last message is what the user just sent
            trigger_event = None
            # A person's message, behind any the agent loop added after it (the
            # step budget note follows drained input): a note alone is no new
            # turn, and evicting media on it rewrote old messages at the end of
            # every long run.
            last = _person_turn_behind_injections(messages_as_dicts)
            if last >= 0 and messages_as_dicts[last].get("role") == "user":
                trigger_event = "user_message"
                # Note: final_response is detected in post-hooks, not here
            
            # Check if event-based media compaction should run even below threshold
            event_media_compaction_needed = False
            if trigger_event == "user_message" and cfg.compact_media_after_user_message:
                event_media_compaction_needed = True
                logger.debug(
                    f"[ContextEngineer] Session {session_id}: Event-based media compaction "
                    f"triggered by user_message (compact_media_after_user_message=true)"
                )
            
            # Check if always-compact-media is enabled (must run even below threshold)
            always_compact_media_enabled = cfg.always_compact_media_keep_last > 0

            # Over the message limit Pre-Layer P is due whatever the tokens. Not
            # asked here, the limit held only on calls another reason let in --
            # every call with always_compact_media on, none without it.
            over_message_limit = 0 < cfg.max_messages < len(messages_as_dicts)

            # Skip only if: not manual, below token threshold, below byte limit,
            # AND no event-based media compaction, AND always_compact_media disabled,
            # AND within the message limit
            below_gate = (not is_manual and not cache_cold and gate_tokens < cfg.layer1_threshold
                          and not bytes_exceeded
                          and not event_media_compaction_needed and not always_compact_media_enabled
                          and not over_message_limit)
            if below_gate and not arrivals:
                logger.debug(
                    f"[ContextEngineer] Session {session_id}: "
                    f"{current_tokens} tokens < {cfg.layer1_threshold} threshold, "
                    f"{request_bytes / (1024*1024):.1f}MB < {cfg.max_request_bytes / (1024*1024):.0f}MB limit, "
                    f"no event-based media compaction needed, skipping"
                )
                
                # Below threshold - no compaction needed, return unchanged
                return HookResult(
                    success=True,
                    modified=False,
                    context=context,
                    metadata={
                        "reason": "below_threshold",
                        "current_tokens": current_tokens,
                        "threshold": cfg.layer1_threshold,
                        "request_bytes": request_bytes,
                        "max_request_bytes": cfg.max_request_bytes
                    }
                )

            window_tight = strategy.window_is_tight(gate_tokens, context_window)

            # Hysteresis (min_tokens_between_compactions): see _hold_decision.
            held, growth, hold = _hold_decision(
                mark, gate_tokens, cfg,
                window_tight=window_tight, context_window=context_window,
                is_manual=is_manual, bytes_exceeded=bytes_exceeded, cache_cold=cache_cold,
                over_message_limit=over_message_limit,
            )
            held_back = held and not event_media_compaction_needed and not always_compact_media_enabled
            if held_back and not arrivals:
                logger.debug(
                    f"[ContextEngineer] Session {session_id}: held by hysteresis - "
                    f"{growth} tokens since the last compaction "
                    f"(min: {hold})"
                )
                return HookResult(
                    success=True,
                    modified=False,
                    context=context,
                    metadata={
                        "reason": "hysteresis",
                        "current_tokens": current_tokens,
                        "tokens_since_last": growth,
                        "min_tokens_between_compactions": hold,
                    }
                )

            # Force compaction if manually triggered, byte limit exceeded, event-based media compaction needed,
            # OR always_compact_media enabled
            # Byte limit MUST be enforced to avoid API errors (Gemini 100MB limit)
            force = (is_manual or bytes_exceeded or event_media_compaction_needed or always_compact_media_enabled
                     or cache_cold)
            
            # Apply compaction. Run it before emitting any status so we can
            # decide afterwards whether anything actually changed - this hook
            # fires on every LLM call (always_compact_media), and emitting
            # START/END for no-op runs would flood the CLI with noise.
            #
            # Mark the session active for the duration so a concurrent
            # _get_session_components (for another session) can't evict and
            # close this session's stores while the compaction is mid-flight
            # on a worker thread (use-after-close).
            self._active_compactions.add(session_id)
            try:
                result = await strategy.compact(
                    messages_as_dicts,
                    current_tokens,
                    force=force,
                    trigger_event=trigger_event,
                    session_id=session_id,
                    manual=is_manual,
                    rewrite_layers=not held,
                    context_window=context_window,
                    # In only for Pre-Layer T: no other pass may run that the
                    # gates above would have kept out (media dedup, Pre-Layer P).
                    arrivals_only=below_gate or held_back,
                    tokens_after_arrivals=gate_tokens,
                    min_reduction=cfg.min_reduction,
                    cache_cold=cache_cold,
                )
            finally:
                self._active_compactions.discard(session_id)

            # Only a run of a rewriting layer sets the mark — also one that
            # found nothing to take: that is exactly the run which would
            # otherwise repeat on every call. A media-only pass that was kept
            # does not (it would hold the token layers back); one thrown away
            # does, through discarded_saving, at the level then due -- a layer
            # that becomes due later is not held by it.
            # The level is what was due once Pre-Layer T had taken its share.
            # A run thrown away as too shallow (min_reduction) sets it as well:
            # it would be tried again on every call, and thrown away again.
            if (any(layer in (1, 2, 3, "P") for layer in result.layers_applied)
                    or result.discarded_saving is not None):
                self._hysteresis_marks[session_id] = _HysteresisMark(
                    level=_due_level(gate_tokens, cfg), forced=window_tight,
                    over_limit=0 < cfg.max_messages < len(result.modified_messages))
                self._hysteresis_marks.move_to_end(session_id)
                while len(self._hysteresis_marks) > _MAX_HYSTERESIS_MARKS:
                    self._hysteresis_marks.popitem(last=False)

            # Determine whether anything was actually compacted. Gates both the
            # START/END status messages and the web UI history entry.
            something_compacted = (
                result.tokens_saved > 0 or
                result.tool_results_stored > 0 or
                result.messages_archived > 0 or
                result.messages_dropped > 0 or
                result.messages_pruned > 0 or  # Pre-Layer P (message count limit)
                result.media_deduplicated > 0 or
                result.media_compacted_after_event > 0 or
                result.media_always_compacted > 0  # Always-compact media (Pre-Layer M)
            )

            # Emit START/END status only when the run actually changed the
            # context - suppress the noise for no-op runs.
            if something_compacted:
                await _emit_status(context, session_id, result, current_tokens, cfg,
                                   is_manual=is_manual, cache_cold=cache_cold)
            
            # Invalidate usage tracker data for this session if something was compacted
            # This prevents subsequent hooks (e.g., context_summarizer) from using stale
            # token counts that don't reflect the optimized message list
            if something_compacted:
                await asyncio.to_thread(  # a SQLite write: off the event loop
                    self._invalidate_usage_tracker_session, context, session_id, "context_engineer_compaction")
            
            if self.stats_history is not None and something_compacted:
                await self._record_stats(context, session_id, result)
            
            # Convert modified messages to ChatMessage objects
            modified_messages = result.modified_messages
            new_messages = [
                ChatMessage(**msg) if isinstance(msg, dict) else msg
                for msg in modified_messages
            ]
            
            # Inject restoration context (info about how to retrieve stored data).
            # The block sits right behind the system prompt and lists the
            # core-memory facts; changed on every call it differs, each
            # store_fact rewrote the front of the conversation and re-billed all
            # of it. So the session keeps the block it was shown until the
            # content it describes is gone from the conversation or the front is
            # rewritten anyway: messages left or were archived (a stored fact may
            # have left with its store_fact call), someone else rewrote the
            # conversation since the last call, or the first tool results were
            # stored — their placeholder names no way back, the section does.
            # Until then a new fact is still in the context, in its store_fact call.
            # A rewrite by a hook that runs after this one (context_summarizer) is
            # seen one call late, so the new block costs a break of its own — on
            # the summarized, short conversation. Accepted rather than have the
            # summarizer reach into this plugin to swap the block in its own call.
            fresh_block = await strategy.get_restoration_context()
            shown = self._shown_blocks.get(session_id)
            incoming_length, incoming_head = _conversation_probe(messages_as_dicts)
            if shown is None or (fresh_block != shown.text and (
                    result.messages_dropped or result.messages_pruned or result.messages_archived
                    or incoming_length < shown.conversation_length
                    or incoming_head != shown.head
                    or (result.tool_results_stored
                        and TOOL_RESULTS_SECTION in fresh_block
                        and TOOL_RESULTS_SECTION not in shown.text))):
                restoration_context = fresh_block
            else:
                restoration_context = shown.text
            self._shown_blocks[session_id] = _ShownBlock(
                restoration_context, *_conversation_probe(result.modified_messages))
            self._shown_blocks.move_to_end(session_id)
            while len(self._shown_blocks) > _MAX_HYSTERESIS_MARKS:
                self._shown_blocks.popitem(last=False)

            _inject_restoration_block(new_messages, restoration_context)
            
            # Build modified context with all fields
            modified_context = _modified_context(context, new_messages)
            
            logger.info(
                f"[ContextEngineer] Session {session_id}: "
                f"{result.original_tokens} -> {result.final_tokens} tokens "
                f"({result.reduction_percent:.1f}% reduction), "
                f"layers: {result.layers_applied}"
                + (f", media_dedup: {result.media_deduplicated}" if result.media_deduplicated > 0 else "")
                + (f", media_event: {result.media_compacted_after_event}" if result.media_compacted_after_event > 0 else "")
            )
            
            # NOTE: as a pre_llm_call hook, what persists this compaction is
            # the list we return with modified=True: it becomes the run's
            # messages, and the run saves those. The set_compacted_messages()
            # call below is not read on that path (the loop clears the marker
            # right after the hook chain). It is for the compact TOOL, which
            # reaches this code with the agent attached and whose path DOES
            # read the marker (server.py) -- keep it for that.
            # Only when something changed. The compact tool reaches this with the
            # agent attached, and a staged history makes the agent rebuild its
            # list after the tool as [system prompt] + staged + tool messages —
            # dropping every other leading system message, a prompt rewrite for a
            # run that compacted nothing.
            if something_compacted and context.agent and hasattr(context.agent, '_session_tracker'):
                _persist_compacted(context.agent, session_id, new_messages)
            
            # CRITICAL: modified=True signals hook registry to use our modified context
            return HookResult(
                success=True,
                modified=True,  # Always True when we made changes
                context=modified_context,
                metadata=_result_metadata(result, something_compacted)
            )
            
        except Exception as e:
            logger.exception(f"[ContextEngineer] Error during context engineering: {e}")
            return HookResult(
                success=False,
                modified=False,
                context=context,
                error=str(e)
            )

    async def _record_stats(self: ContextEngineerPlugin, context: HookContext, session_id: str,
                            result: CompactionResult) -> None:
        """One compaction event for the panel, kept to HISTORY_LIMIT and handed to the history callback."""
        if self.stats_history is None:  # the caller checks; this keeps the type narrow
            return
        self.stats_history.append({
            "timestamp": time.time(),
            "session_id": session_id,
            "agent_name": context.agent_name or "unknown",
            "original_tokens": result.original_tokens,
            "final_tokens": result.final_tokens,
            "tokens_saved": result.tokens_saved,
            "reduction_percent": result.reduction_percent,
            "layers_applied": result.layers_applied,
            "tool_results_stored": result.tool_results_stored,
            "messages_archived": result.messages_archived,
            "messages_dropped": result.messages_dropped,
            "messages_pruned": result.messages_pruned,  # Pre-Layer P
            "media_deduplicated": result.media_deduplicated,
            "media_compacted_after_event": result.media_compacted_after_event,
            # The panel reads it, and with always_compact_media on it is
            # the main media path — missing here, the panel showed 0.
            "media_always_compacted": result.media_always_compacted,
            "media_bytes_saved": result.media_bytes_saved
        })
        del self.stats_history[:-HISTORY_LIMIT]

        # Save history to disk (support both sync and async callbacks)
        if self.history_callback is not None:
            if inspect.iscoroutinefunction(self.history_callback):
                await self.history_callback()
            else:
                # Run sync callback in thread pool to avoid blocking
                await asyncio.to_thread(self.history_callback)
