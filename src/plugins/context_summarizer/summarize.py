"""The hook: decide whether to summarize, keep the running turn, replace the old messages."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import time

from agent_system.hooks import HookContext, HookResult
from agent_system.llm.message_roles import opens_a_turn
from agent_system.tools.status import StatusScope, status_bus
from agent_system.utils.reasoning_artifacts import invalidate_reasoning_artifacts

from .summarizing import Summarizing
from .tokens import TokenCounting

logger = logging.getLogger(__name__)


class SummarizeHook(TokenCounting, Summarizing):
    """The hook: decide whether to summarize, keep the running turn, replace the old messages."""

    async def summarize_context(self, context: HookContext) -> HookResult:
        """Summarize older messages when context exceeds token limit.

        Handler for 'summarize_context' hook defined in schema.yaml.
        Uses percentage-based threshold relative to LLM context window.

        Args:
            context: Hook context with messages and metadata

        Returns:
            HookResult with summarized messages or original context
        """
        try:
            messages = context.messages or []

            if not messages:
                return _unchanged(context, {'reason': 'no_messages'})

            # Convert ChatMessage objects to dicts for internal processing
            from agent_system.llm.models import ChatMessage
            messages_as_dicts = []
            for msg in messages:
                if isinstance(msg, ChatMessage):
                    messages_as_dicts.append(msg.model_dump(exclude_none=True))
                else:
                    messages_as_dicts.append(msg)

            trigger = await self._trigger(context, messages_as_dicts)
            if isinstance(trigger, HookResult):
                return trigger
            session_id, current_time, total_tokens = trigger

            # Clean up orphaned tool_calls BEFORE categorization
            # This prevents tool_calls without responses from causing issues during summarization
            messages_as_dicts = self._remove_orphaned_tool_calls(messages_as_dicts)

            # A manual run's overrides live in its own context, never on self: another session's hook running
            # meanwhile would otherwise summarize with them. Only a manual run's: an automatic run's metadata carries
            # what earlier hooks of the chain merged into it.
            is_manual_trigger = context.metadata.get('manual_trigger', False) if context.metadata else False
            metadata = context.metadata if is_manual_trigger else {}
            preserve_recent = int(metadata.get('preserve_recent', self.preserve_recent))
            chunk_size = int(metadata.get('chunk_size', self.chunk_size))

            # Generate unique request_id for summarizer status messages (like tool calls)
            # This must be done BEFORE creating StatusScope so all messages use the same unique ID
            summarizer_request_id = context.request_id
            if context.agent:
                summarizer_request_id = await context.agent.next_internal_tool_request_id(context.request_id)

            # Separate messages into categories first (needed for start message)
            system_msgs, recent_msgs, old_msgs = self._categorize_messages(messages_as_dicts, preserve_recent)
            old_msgs, heads = _without_running_heads(messages_as_dicts, old_msgs)

            if len(old_msgs) < 2:
                # Not enough old messages to summarize
                logger.info(
                    f"[ContextSummarizer] Session {context.session_id}: Insufficient old messages - "
                    f"old_msgs={len(old_msgs)}, recent_msgs={len(recent_msgs)}, system_msgs={len(system_msgs)}"
                )
                self._record_unapplied(context, len(messages), 'skipped', 'insufficient_old_messages')
                return _unchanged(context, {
                    'reason': 'insufficient_old_messages',
                    'old_message_count': len(old_msgs)
                })

            # Pre-check: estimate if summarization can even achieve min_reduction
            # Best case = old messages shrink to zero → max_possible_reduction = old_tokens / total_tokens
            # If that's already below min_reduction, no LLM call can help → skip early
            old_tokens = self._estimate_tokens(old_msgs)
            max_possible_reduction = old_tokens / max(total_tokens, 1)
            if max_possible_reduction < self.min_reduction:
                logger.info(
                    f"[ContextSummarizer] Session {context.session_id}: Skipping - even removing all "
                    f"{len(old_msgs)} old messages ({old_tokens} tokens) would only reduce by "
                    f"{max_possible_reduction:.1%}, below minimum {self.min_reduction:.0%}. "
                    f"Total: {total_tokens} tokens, recent: {len(recent_msgs)} msgs, system: {len(system_msgs)} msgs"
                )
                self._record_unapplied(
                    context, len(messages), 'skipped', 'insufficient_potential_reduction', tokens=total_tokens,
                    summary_stats={'summary_count': 0, 'old_tokens': old_tokens,
                                   'max_possible_reduction': max_possible_reduction})
                return _unchanged(context, {
                    'reason': 'insufficient_potential_reduction',
                    'old_tokens': old_tokens,
                    'total_tokens': total_tokens,
                    'max_possible_reduction': max_possible_reduction,
                    'min_reduction': self.min_reduction,
                    'old_message_count': len(old_msgs),
                })

            previous_stamp = self._stamp(session_id, current_time)

            # Use StatusScope to ensure START/END pairing even on errors
            result = None
            async with StatusScope(
                status_bus,
                "context_summarizer",
                summarizer_request_id,
                start_msg=f"Summarizing {len(old_msgs)} older messages using LLM (preserving {len(recent_msgs)} recent messages)",
            ) as scope:
                # Small sleep to allow START message to be delivered
                await asyncio.sleep(0.01)

                # Summarize old messages in chunks
                summarized_msgs, summary_stats = await self._summarize_messages(
                    old_msgs,
                    context,
                    scope,
                    chunk_size,
                    heads
                )
                if summary_stats['llm_calls'] == 0:
                    self._give_back_stamp(session_id, current_time, previous_stamp)

                result = await self._apply_summary(
                    context, scope, messages_as_dicts, system_msgs + summarized_msgs + recent_msgs,
                    old_msgs, summarized_msgs, heads, summary_stats, session_id)

            # Return after StatusScope is properly closed
            return result

        except Exception as e:
            logger.error(f"[ContextSummarizer] Error during summarization: {e}", exc_info=True)
            return HookResult(
                success=False,
                modified=False,
                context=context,
                error=str(e)
            )

    async def _trigger(self, context: HookContext,
                       messages_as_dicts: list[dict]) -> HookResult | tuple[str, float, int]:
        """Whether this call summarizes: the unchanged result if not, else the session,
        the clock reading and the token count."""
        # Get LLM context window size
        context_window = self._get_context_window(context)
        if not context_window:
            logger.warning(
                f"[ContextSummarizer] No LLM context window available for session {context.session_id}. "
                f"Skipping summarization. context.llm={context.llm}, "
                f"has_context_window={hasattr(context.llm, 'context_window') if context.llm else False}"
            )
            return _unchanged(context, {'reason': 'no_context_window'})

        # Calculate trigger threshold from percentage
        trigger_tokens = int(context_window * self.trigger_percentage)

        # Try to get actual prompt tokens from context_usage_tracker (more accurate)
        # If not available, fall back to estimation
        # In a thread: the usage tracker's reading is SQLite on the event loop otherwise
        total_tokens = await asyncio.to_thread(
            self._get_actual_or_estimated_tokens, context, messages_as_dicts)

        # Skip threshold check if this is a manual trigger
        is_manual_trigger = context.metadata.get('manual_trigger', False) if context.metadata else False

        # Check rate limiting: prevent endless loop by enforcing minimum time between summarizations
        session_id = context.session_id or "unknown"
        current_time = time.monotonic()  # Use monotonic clock, not event loop time

        if not is_manual_trigger:
            last_summarization = self._last_summarization_time.get(session_id)
            if last_summarization:
                time_since_last = current_time - last_summarization
                if time_since_last < self.min_time_between:
                    logger.info(
                        f"[ContextSummarizer] Session {session_id}: Rate limited - "
                        f"only {time_since_last:.1f}s since last summarization "
                        f"(minimum: {self.min_time_between}s)"
                    )
                    return _unchanged(context, {
                        'reason': 'rate_limited',
                        'time_since_last': time_since_last,
                        'min_time_between': self.min_time_between
                    })

        # Check per-agent max_messages override from hook_config
        agent_max_messages = self.max_messages
        if context.hook_config and 'max_messages' in context.hook_config:
            agent_max_messages = int(context.hook_config['max_messages'])

        # Determine if message count trigger fires
        message_count = len(messages_as_dicts)
        message_count_exceeded = (
            agent_max_messages > 0 and message_count > agent_max_messages
        )

        if not is_manual_trigger and total_tokens < trigger_tokens and not message_count_exceeded:
            logger.info(
                f"[ContextSummarizer] Session {context.session_id}: Below threshold - "
                f"total_tokens={total_tokens}, trigger_tokens={trigger_tokens} "
                f"({self.trigger_percentage:.0%} of context_window={context_window})"
                f"{f', messages={message_count}/{agent_max_messages}' if agent_max_messages > 0 else ''}"
            )
            return _unchanged(context, {
                'reason': 'below_threshold',
                'total_tokens': total_tokens,
                'threshold': trigger_tokens,
                'threshold_percentage': self.trigger_percentage,
                'context_window': context_window,
                'message_count': message_count,
                'max_messages': agent_max_messages,
            })

        trigger_reason = 'manual' if is_manual_trigger else (
            'message_count' if message_count_exceeded and total_tokens < trigger_tokens else 'token_limit'
        )
        logger.info(
            f"[ContextSummarizer] Context exceeds threshold (reason={trigger_reason}): "
            f"{total_tokens} {'forced' if is_manual_trigger else '> ' + str(trigger_tokens)} tokens "
            f"({self.trigger_percentage:.0%} of {context_window})"
            f"{f', messages={message_count} > {agent_max_messages}' if message_count_exceeded else ''}"
            f". Starting summarization for session {context.session_id}"
        )
        return session_id, current_time, total_tokens

    def _stamp(self, session_id: str, current_time: float) -> float | None:
        """Start the pause; the stamp it replaced.

        The pause starts as soon as LLM calls are about to be spent: a
        rejected or failed run would otherwise redo them on every call.
        Stamped with no await since the check, so two calls of one
        session cannot both pass; given back if no call went out."""
        previous_stamp = self._last_summarization_time.get(session_id)
        self._last_summarization_time[session_id] = current_time
        if len(self._last_summarization_time) > self._max_tracked_sessions:
            oldest = min(self._last_summarization_time, key=self._last_summarization_time.get)
            del self._last_summarization_time[oldest]
        return previous_stamp

    def _give_back_stamp(self, session_id: str, current_time: float, previous_stamp: float | None) -> None:
        """Take back a pause no LLM call was spent on -- only its own stamp: a manual
        run may have stamped this session meanwhile."""
        if self._last_summarization_time.get(session_id) == current_time:
            if previous_stamp is None:
                self._last_summarization_time.pop(session_id, None)
            else:
                self._last_summarization_time[session_id] = previous_stamp

    def _record_unapplied(self, context: HookContext, message_count: int, status: str, reason: str, *,
                          messages_summarized: int = 0, tokens: int = 0, reduction_ratio: float = 0,
                          summary_stats: dict | None = None) -> None:
        """A run that left the messages as they were, in the history all the same."""
        if self.summarization_history is None:
            return
        self._record({
            'session_id': context.session_id,
            'request_id': context.request_id,
            'strategy': 'summarize',
            'original_message_count': message_count,
            'summarized_message_count': message_count,  # No change
            'messages_summarized': messages_summarized,
            'summary_count': 0,
            'original_tokens': tokens,
            'new_tokens': tokens,  # No change
            'tokens_saved': 0,
            'reduction_ratio': reduction_ratio,
            'status': status,
            'reason': reason,
            'before_messages': [],
            'after_messages': [],
            'summary_stats': summary_stats or {'summary_count': 0}
        })

    async def _apply_summary(self, context: HookContext, scope: StatusScope, messages_as_dicts: list[dict],
                             new_messages_dicts: list[dict], old_msgs: list[dict], summarized_msgs: list[dict],
                             heads: list[tuple[int, dict]], summary_stats: dict, session_id: str) -> HookResult:
        """Take the summary if it saves enough, end the status line either way."""
        from agent_system.llm.models import ChatMessage
        message_count = len(context.messages or [])

        # Calculate reduction
        original_tokens = self._estimate_tokens(messages_as_dicts)
        new_tokens = self._estimate_tokens(new_messages_dicts)
        reduction_ratio = 1 - (new_tokens / max(original_tokens, 1))

        # Check if reduction meets minimum threshold
        if reduction_ratio < self.min_reduction:
            logger.debug(
                f"[ContextSummarizer] Summarization reduction ({reduction_ratio:.2%}) "
                f"below minimum ({self.min_reduction:.2%}). Keeping original messages."
            )
            self._record_unapplied(context, message_count, 'rejected', 'insufficient_reduction',
                                   messages_summarized=len(old_msgs), tokens=original_tokens,
                                   reduction_ratio=reduction_ratio)
            # A run that changed nothing must not end as 'completed'.
            await scope.end(
                f"Not applied: {reduction_ratio:.1%} reduction is "
                f"below the {self.min_reduction:.1%} minimum"
            )
            return _unchanged(context, {
                'reason': 'insufficient_reduction',
                'reduction_ratio': reduction_ratio,
                'min_reduction': self.min_reduction
            })

        # Convert dicts back to ChatMessage objects
        new_messages = []
        for msg_dict in new_messages_dicts:
            if isinstance(msg_dict, dict):
                new_messages.append(ChatMessage(**msg_dict))
            else:
                new_messages.append(msg_dict)

        # THE INVARIANT (utils/reasoning_artifacts.py): summarization
        # replaced a span of real messages with summaries — provider
        # reasoning artifacts (OpenAI encrypted reasoning chains,
        # Gemini thought signatures) over the removed span are now
        # unverifiable and would 400 on a later turn. Invalidate them
        # here so the chain resets deterministically.
        invalidated = invalidate_reasoning_artifacts(new_messages)
        if invalidated:
            logger.info(
                f"[ContextSummarizer] History mutated -> invalidated "
                f"reasoning artifacts on {invalidated} message(s)"
            )

        # Every field of the context but the messages carries on:
        # rebuilding it field by field dropped tools_schema and the
        # cancellation token, which the registry does not restore,
        # and project_instructions then snapshotted no tool roots
        # for the rest of the session.
        modified_context = dataclasses.replace(context, messages=new_messages)

        logger.info(
            f"[ContextSummarizer] Summarization complete: "
            f"{message_count} → {len(new_messages)} messages, "
            f"{original_tokens} → {new_tokens} tokens ({reduction_ratio:.1%} reduction)"
        )

        # Record summarization event in history
        if self.summarization_history is not None:
            event = {
                'session_id': context.session_id,
                'request_id': context.request_id,
                'strategy': 'summarize',  # context_summarizer uses LLM summarization
                'original_message_count': message_count,
                'summarized_message_count': len(new_messages),
                'messages_summarized': len(old_msgs),
                'summary_count': summary_stats['summary_count'],
                'original_tokens': original_tokens,
                'new_tokens': new_tokens,
                'tokens_saved': original_tokens - new_tokens,
                'reduction_ratio': reduction_ratio,
                'status': 'success',  # Mark successful summarizations
                'before_messages': [self._serialize_message(m) for m in old_msgs],  # ALL messages that were removed (summarized)
                'after_messages': [self._serialize_message(m) for m in summarized_msgs
                                   if all(m is not head for _, head in heads)],  # Summary messages created from old_msgs
                'summary_stats': summary_stats
            }
            self._record(event)

        # Session persistence: on the hook path the list returned with
        # HookResult(modified=True) below becomes the run's messages,
        # which the run persists; the summarize tool wrapper stages its
        # own via set_compacted_messages() (direct-tool path). No
        # explicit persist here: it double-persisted the session (once
        # explicitly, once automatically) — the tool path even wrote a
        # different message set (non-system here vs full context there).
        result = HookResult(
            success=True,
            modified=True,
            context=modified_context,
            metadata={
                'summarization': {
                    'original_message_count': message_count,
                    'summarized_message_count': len(new_messages),
                    'messages_summarized': len(old_msgs),
                    'summary_count': summary_stats['summary_count'],
                    'original_tokens': original_tokens,
                    'new_tokens': new_tokens,
                    'tokens_saved': original_tokens - new_tokens,
                    'reduction_ratio': reduction_ratio,
                    **summary_stats
                }
            }
        )

        # Invalidate usage tracker data for this session after successful summarization
        # This prevents subsequent hooks from using stale token counts
        await asyncio.to_thread(  # a SQLite write: off the event loop
            self._invalidate_usage_tracker_session, context, session_id, "context_summarizer")

        # End line survives alone in the WebUI -- carry the numbers.
        await scope.end(
            f"Summarized {len(old_msgs)} messages: {original_tokens} -> "
            f"{new_tokens} tokens ({reduction_ratio:.1%} reduction)"
        )
        return result


def _unchanged(context: HookContext, metadata: dict) -> HookResult:
    """The hook's answer when it leaves the messages as they are."""
    return HookResult(success=True, modified=False, context=context, metadata=metadata)


def _without_running_heads(messages: list[dict], old_msgs: list[dict]) -> tuple[list[dict], list[tuple[int, dict]]]:
    """The old messages without the heads of the running turn, and those heads with
    their position among the messages summarized.

    The heads of the running turn -- every message that opened a turn after the last final answer: the
    task, and what a person typed into the run since -- stay in place when a long tool chain has pushed
    them out of the recent messages. Summarized, the model lost its task, and with the summaries marked
    as injected no message opened the turn any more: /undo, /retry and file_checkpoints found none.
    Summaries come before, between and after them. An answer ends the turn only when no injected message
    follows it: a hook's follow-up (agent_continuation's "Continue") keeps the turn going, and counted
    from that answer the task in front of it was summarized -- also when a person wrote into the run
    after the follow-up."""
    answered = max((i for i, msg in enumerate(messages)
                    if msg.get('role') == 'assistant' and not msg.get('tool_calls')
                    and not (i + 1 < len(messages)
                             and messages[i + 1].get('injected_by'))), default=-1)
    running = {id(msg) for msg in messages[answered + 1:] if opens_a_turn(msg)}
    heads: list[tuple[int, dict]] = []
    rest: list[dict] = []
    for msg in old_msgs:
        if id(msg) in running:
            heads.append((len(rest), msg))
        else:
            rest.append(msg)
    return rest, heads
