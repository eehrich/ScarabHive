"""Layered Compaction Strategy - Progressive context compression.

This module implements a multi-stage compaction strategy that applies
increasingly aggressive compression techniques based on token budget.

Layers (in order of application):
1. **Reversible Compaction** - Operations that can be fully undone:
   - Store tool outputs with references
   - Replace large audio/image inline data with references
   - Deduplicate media by hash (keep newest, compact older duplicates)

2. **Semi-Reversible Compaction** - Operations partially recoverable:
   - Archive old messages with summaries
   - Truncate very old tool results
   
3. **Irreversible Compaction** - Last resort operations:
   - Drop old messages entirely
   - Compress remaining summaries

The strategy is token-budget aware and tries to reach target token count
with minimum information loss.
"""

from __future__ import annotations

import asyncio
import copy
import logging
from typing import Any, Awaitable, Callable

from agent_system.utils.reasoning_artifacts import invalidate_reasoning_artifacts

from . import checkpoint as checkpoint_text
from . import compaction_config
from .archival_memory import ArchivalMemory
from .compaction_archive import (
    ArchiveRemoval,
    _current_checkpoint,  # noqa: F401
    _index_slot,  # noqa: F401
    _index_slots,  # noqa: F401
)
from .compaction_config import (
    PLUGIN_LEVEL_KEYS,  # noqa: F401
    PRUNE_NOTICE_TYPE,  # noqa: F401
    RETRIEVAL_MARKER,  # noqa: F401
    SUMMARY_CHARS,  # noqa: F401
    SUMMARY_INPUT_CHARS,  # noqa: F401
    TOOL_RESULT_REF_TYPE,  # noqa: F401
    TOOL_RESULTS_SECTION,
    WINDOW_SHARES,  # noqa: F401
    CompactionConfig,
    CompactionResult,
    _TRIAL,
    _SHARED_SESSION_ID,
    _coerce,  # noqa: F401
    compaction_config_from,  # noqa: F401
    unknown_config_keys,  # noqa: F401
)
from .compaction_layers import HistoryLayers
from .compaction_media import MediaCompaction
from .compaction_messages import (
    _arrival_indices,
    _first_changed_index,
    _is_archive_pointer,  # noqa: F401
    _is_prune_notice,  # noqa: F401
    _is_retrieval_result,  # noqa: F401
    _message_shape,
    _ref_type,  # noqa: F401
    _request_user_indices,  # noqa: F401
    estimate_messages_tokens,
)
from .compaction_tool_results import ToolResultCompaction, _prose_of  # noqa: F401
from .core_memory import CoreMemory
from .media_store import MediaStore
from .tool_result_store import ToolResultStore

logger = logging.getLogger(__name__)


class LayeredCompactionStrategy(
    MediaCompaction,
    ToolResultCompaction,
    HistoryLayers,
    ArchiveRemoval,
):
    """Implements progressive context compaction.
    
    This strategy applies compression techniques in layers, starting with
    fully reversible operations and progressively moving to more aggressive
    techniques only if needed to reach the target token budget.
    
    Usage:
        strategy = LayeredCompactionStrategy(
            tool_store, core_memory, archival_memory, config
        )

        result = strategy.compact(messages, current_tokens)

        # Use result.modified_messages as the new conversation history
    """

    def __init__(
        self,
        tool_store: ToolResultStore,
        core_memory: CoreMemory,
        archival_memory: ArchivalMemory,
        config: CompactionConfig | None = None,
        media_store: MediaStore | None = None,
        summarize: Callable[[str, str], Awaitable[str | None]] | None = None
    ):
        """Initialize the compaction strategy.

        Args:
            tool_store: Store for tool results
            core_memory: Core memory for important facts
            archival_memory: Archive for old messages
            config: Compaction configuration
            media_store: Optional store for inline media before compaction
            summarize: (content, tool_name) -> summary for a stored result, or
                None for none. The hook builds it; the engine stays free of the
                LLM layer and of system_config.
        """
        self.tool_store = tool_store
        self.core_memory = core_memory
        self.archival_memory = archival_memory
        self._window_config: CompactionConfig | None = None
        self.config = config or CompactionConfig()
        self.media_store = media_store
        self.summarize = summarize
        #: prompt -> checkpoint text, or None for none; the hook sets it per call like ``summarize``.
        self.checkpoint: Callable[[str], Awaitable[str | None]] | None = None
        #: Seconds left for checkpoint calls in this compact() -- P and Layer 3 may both remove messages.
        self._checkpoint_budget: float = checkpoint_text.CHECKPOINT_BUDGET_S
        #: Moved messages a failed checkpoint call did not cover; the next call is given them too.
        self._checkpoint_pending: list[dict[str, Any]] = []
        #: Seconds left for the summaries of the current round. Pre-Layer T
        #: resets it per round; a direct call gets the full one.
        self._summary_budget: float = compaction_config.SUMMARY_ROUND_S
        #: Set per run by ``compact``; pre-set so a directly called layer
        #: cannot fail on a missing attribute instead of storing the media.
        #: It is a SHARED pot, not a private one — ``_store_inline_media`` says
        #: so out loud the first time anything lands in it.
        self._current_session_id: str = _SHARED_SESSION_ID
        self._warned_shared_session: bool = False
        #: Background embeddings of oversized archived batches. Held because an
        #: unreferenced task can be garbage collected while it runs.
        self._index_tasks: set[asyncio.Task[None]] = set()
    
    @property
    def config(self) -> CompactionConfig:
        """The config every pass reads: bound to the window of the current call
        (bind_window) where that changes a threshold, as configured otherwise."""
        return self._window_config or self._config

    @config.setter
    def config(self, value: CompactionConfig) -> None:
        self._config = value
        self._window_config = None

    def bind_window(self, window: int | None) -> CompactionConfig:
        """Bind the thresholds to the model this call goes to; the config in force.

        Per call, not per session: a fallback model has another window.
        """
        bound = self._config.for_window(window)
        self._window_config = None if bound is self._config else bound
        return self.config

    async def compact(
        self,
        messages: list[dict[str, Any]],
        current_tokens: int | None = None,
        force: bool = False,
        trigger_event: str | None = None,
        session_id: str = "default",
        manual: bool = False,
        rewrite_layers: bool = True,
        context_window: int | None = None,
        arrivals_only: bool = False,
        tokens_after_arrivals: int | None = None,
        min_reduction: float = 0.0,
        cache_cold: bool = False,
    ) -> CompactionResult:
        """Apply layered compaction to messages.

        Args:
            messages: Conversation messages
            current_tokens: Current token count (calculated if not provided)
            force: Force compaction even if below target threshold
            manual: A person asked for it (/compact). Layer 1 (reversible)
                runs whatever the token count; what it takes is still decided
                by its own rules (keep_last, min_size). Layers 2 and 3 keep
                their thresholds.
            rewrite_layers: False holds back the layers that rewrite messages
                (P, 1, 2, 3) — the hook's hysteresis. Under min_reduction the
                media passes are held as well, except past
                always_compact_media_max or the byte limit; Pre-Layer T runs.
            context_window: The model's window, for Pre-Layer T. None skips it.
            arrivals_only: The hook came in for Pre-Layer T alone (below its
                gate or held): no other pass runs.
            tokens_after_arrivals: The caller's reading with T's results left
                out. Without it the estimate of what T stored is subtracted —
                wrong where a provider count from before the arrival dominates.
            min_reduction: The hook's yield gate (config.min_reduction): a run
                of layers 1-3 that takes less than this share of the context is
                thrown away -- see _apply_layers_if_worth_it. 0 keeps every run.
            cache_cold: The provider's prompt cache has expired since the
                session's last call (compact_when_cache_cold): a rewrite costs
                no cache, so Layer 1 runs as on /compact and min_reduction does
                not weigh it.
            trigger_event: Optional event that triggered compaction:
                - 'user_message': New user message arrived
                - 'final_response': Agent sent final response
                Used for config-based media compaction.
            session_id: Session ID for media storage
            
        Returns:
            CompactionResult with modified messages
        """
        # Store session_id for use in _compact_multimodal_content
        self._current_session_id = session_id
        self._checkpoint_budget = checkpoint_text.CHECKPOINT_BUDGET_S
        force = force or manual or cache_cold
        if current_tokens is None:
            current_tokens = self._estimate_messages_tokens(messages)
        
        result = CompactionResult(
            original_tokens=current_tokens,
            final_tokens=current_tokens,
            tokens_saved=0,
            modified_messages=messages.copy()
        )
        result.shapes_before = [_message_shape(m) for m in result.modified_messages]

        # Pre-Layer T: a new tool result too big for the window is stored before
        # any request carries it (see ToolResultCompaction._apply_arrivals).
        arrivals_ran, current_tokens = await self._apply_arrivals(
            result, current_tokens, context_window, tokens_after_arrivals
        )
        if arrivals_ran:
            messages = result.modified_messages
            if arrivals_only:
                return self._finalize(result)

        # Check byte size - Gemini has 100MB limit, force compaction if exceeded
        request_bytes = self._estimate_request_bytes(messages)
        bytes_exceeded = request_bytes > self.config.max_request_bytes
        
        if bytes_exceeded:
            logger.warning(
                f"Request size {request_bytes / (1024*1024):.1f}MB exceeds "
                f"{self.config.max_request_bytes / (1024*1024):.0f}MB limit - forcing compaction"
            )
            force = True  # Force compaction to reduce byte size
        
        # Also force compaction if always_compact_media is enabled
        # (need to run compact() to apply the media compaction even if under token threshold)
        always_compact_media = self.config.always_compact_media_keep_last > 0
        
        # Also force compaction if max_messages exceeded
        # (need to run compact() to apply Pre-Layer P even if under token threshold)
        max_messages_exceeded = (
            self.config.max_messages > 0 and 
            len(messages) > self.config.max_messages
        )
        
        # Check if compaction needed (unless forced or special conditions)
        if not force and not always_compact_media and not max_messages_exceeded and current_tokens <= self.config.target_tokens:
            logger.debug(
                f"No compaction needed: {current_tokens} tokens "
                f"<= {self.config.target_tokens} target"
            )
            return self._finalize(result) if arrivals_ran else result

        # The event that sets off the event-triggered media pass (below), None
        # for none. Only while always_compact_media_keep_last is 0: the
        # always-compact pass handles media more precisely.
        media_event = trigger_event if self.config.always_compact_media_keep_last == 0 and (
            (trigger_event == "user_message" and self.config.compact_media_after_user_message)
            or (trigger_event == "final_response" and self.config.compact_media_after_final_response)
        ) else None

        # Why this run, for the log: what set it off, not that it was entered.
        # A bare FORCED and the tokens against target_tokens -- where a
        # compaction ENDS -- read as a demand for a reduction:
        # "[FORCED, MEDIA_ALWAYS, TOKENS(88565>70000)]" ending in "0.0%
        # reduction, layers applied: []" was chased as a failure, and was the
        # media pass the hook forces on every call, with no layer due below
        # layer1_threshold. "held": the hook's hysteresis holds the layers that
        # rewrite messages (P, 1, 2, 3), so none of them runs on it.
        held = "" if rewrite_layers else ", held"
        triggers = []
        if manual:
            triggers.append("MANUAL")
        if cache_cold:
            triggers.append("CACHE_COLD")
        if bytes_exceeded:
            triggers.append(f"BYTES({request_bytes / (1024*1024):.1f}MB>"
                            f"{self.config.max_request_bytes / (1024*1024):.0f}MB)")
        if max_messages_exceeded:
            triggers.append(f"MSG_LIMIT({len(messages)}>{self.config.max_messages}{held})")
        if always_compact_media:
            triggers.append("MEDIA_ALWAYS")
        if media_event:
            triggers.append(f"MEDIA_EVENT({media_event})")
        if current_tokens >= self.config.layer1_threshold:
            triggers.append(f"TOKENS({current_tokens}>={self.config.layer1_threshold}{held})")
        if not triggers:
            # A caller forcing it without a reason, or the context past
            # target_tokens alone: then only the media dedup runs.
            triggers.append("FORCED" if force else
                            f"ABOVE_TARGET({current_tokens}>{self.config.target_tokens})")
        
        logger.info(
            f"Starting compaction [{', '.join(triggers)}]: {current_tokens} tokens, "
            f"{request_bytes / (1024*1024):.1f}MB, {len(messages)} messages, "
            f"max_messages={self.config.max_messages}"
        )
        
        # Pre-Layer P: Prune by message count - runs FIRST if message limit exceeded
        # This is independent of token thresholds - too many messages waste API overhead
        if (rewrite_layers and self.config.max_messages > 0
                and len(result.modified_messages) > self.config.max_messages):
            await self._prune_by_message_count(result)
            if result.messages_pruned > 0:
                result.layers_applied.append("P")
                # Recalculate tokens after pruning — on the caller's scale, as
                # the Layer 2/3 gates below read it (see _scale_offset).
                result.final_tokens = self._estimate_messages_tokens(result.modified_messages)
                current_tokens = result.final_tokens + self._scale_offset(result)

        # The media passes rewrite messages a request has carried, like the
        # layers, and under min_reduction they are weighed with them: a run of
        # Pre-Layer M breaks the cache early in the context to save a few
        # thousand tokens of images.
        # Held by the hook's hysteresis, none of them runs; past always_compact_media_max
        # or the byte limit they run whatever they take -- they alone.
        forced_media = bytes_exceeded or self._media_past_cap(result.modified_messages)
        if not rewrite_layers and min_reduction > 0 and not forced_media:
            return self._finalize(result)
        if manual or cache_cold or min_reduction <= 0 or self.window_is_tight(current_tokens, context_window):
            await self._apply_rewrites(result, current_tokens, manual or cache_cold, bytes_exceeded,
                                       media_event, rewrite_layers, cache_cold=cache_cold)
            return self._finalize(result)
        if forced_media:
            # The layers are weighed after them, from the first message they
            # rewrote (_free_from): forced along, a Layer 1 that took 4 % broke
            # the cache before the first picture. Forced only while the request
            # is still over the byte limit. The trial does not run them again:
            # a second Pre-Layer M finds nothing and set its count to 0.
            await self._apply_media_passes(result, bytes_exceeded, media_event)
            if not rewrite_layers:
                return self._finalize(result)
            if self._estimate_request_bytes(result.modified_messages) > self.config.max_request_bytes:
                await self._apply_layers(result, current_tokens, False, True)
                return self._finalize(result)
        return self._finalize(await self._apply_layers_if_worth_it(
            result, current_tokens, min_reduction, media_event, rewrite_layers, media=not forced_media))

    async def _apply_rewrites(self, result: CompactionResult, current_tokens: int, manual: bool,
                              bytes_exceeded: bool, media_event: str | None, layers: bool,
                              media: bool = True, cache_cold: bool = False) -> None:
        """The passes that rewrite sent messages: (``media``) the media passes, then (``layers``) 1-3."""
        if media:
            await self._apply_media_passes(result, bytes_exceeded, media_event)
        if not layers:
            return
        # Apply layers progressively based on TOKEN thresholds
        # Layer 1/2/3 should ONLY run based on token thresholds
        # The 'force' flag is used to enter compact() even when below threshold,
        # but it should NOT force Layer 1 to run if we're just doing media compaction
        
        # Layer 1: Apply only if above threshold (or bytes exceeded which sets force)
        # Note: always_compact_media triggers compact() but should NOT trigger Layer 1
        # A manual compaction runs Layer 1 whatever the token count: a person
        # typing /compact wants it now, and was told "saved 0 tokens" whenever
        # the session sat below the automatic trigger. ONLY Layer 1 — it is
        # the reversible one. Layers 2 and 3 take messages out of the view,
        # and below their thresholds that is not what /compact is for.
        # The bytes as they are after the media passes: when those, Pre-Layer B
        # included, already took the request under the limit, Layer 1's byte
        # mode evicted the newest media for nothing. The tokens as they were
        # before them, on purpose: a media pass that evicted has broken the
        # cache on this call already, and Layer 1 rides along. Read after it,
        # a growing loop crossed the threshold again one quiet call later and
        # paid Layer 1 as a break of its own. (Under min_reduction the media
        # passes and the layers are weighed together, see compact.)
        bytes_exceeded = bytes_exceeded and (
            self._estimate_request_bytes(result.modified_messages)
            > self.config.max_request_bytes)
        await self._apply_layers(result, current_tokens, manual, bytes_exceeded, cache_cold=cache_cold)

    def window_is_tight(self, current_tokens: int, context_window: int | None) -> bool:
        """Whether the context is past force_above_window_share of the model's window."""
        share = self.config.force_above_window_share
        return bool(context_window and share > 0 and current_tokens >= context_window * share)

    async def _apply_layers_if_worth_it(self, result: CompactionResult, current_tokens: int,
                                        min_reduction: float, media_event: str | None = None,
                                        layers: bool = True, media: bool = True) -> CompactionResult:
        """The media passes and layers 1-3 on a copy; for real when together they
        took min_reduction of the context.

        Otherwise ``result`` as it came in -- what T and P did included, the
        rest not -- with ``discarded_saving`` set, which the hook reads to hold
        the next attempt back (min_tokens_between_compactions).

        A run that costs no cache is kept whatever it takes: one that changes
        nothing before ``_free_from`` -- the round no request carried yet, or
        the first message an earlier pass of this call rewrote already. And of
        a run thrown away, Layer 1 still takes that part: a new result over
        tool_result_max_inline_size sent once inline is in the cached prefix,
        and taking it out later is a break of its own.

        The run on the copy stores nothing (_TRIAL): a result or a message in
        the stores that the conversation still carries would show up in the
        agent's catalogue and in its searches, beside the original. A run that
        is worth it is done a second time, for real.
        """
        trial = copy.deepcopy(result)
        token = _TRIAL.set(True)
        try:
            await self._apply_rewrites(trial, current_tokens, False, False, media_event, layers, media)
        finally:
            _TRIAL.reset(token)
        before, after = result.modified_messages, trial.modified_messages
        first_change = next((i for i, (old, new) in enumerate(zip(before, after)) if old != new),
                            None if len(before) == len(after) else min(len(before), len(after)))
        # A layer that ran and found nothing is weighed too (and thrown away,
        # which holds the next try): it would run again on every call.
        if first_change is None and not any(layer in (1, 2, 3) for layer in trial.layers_applied):
            return result  # nothing was due
        saved = self._estimate_messages_tokens(before) - self._estimate_messages_tokens(after)
        free_from = self._free_from(result)
        if saved >= min_reduction * current_tokens or (
                first_change is not None and first_change >= free_from):
            await self._apply_rewrites(result, current_tokens, False, False, media_event, layers, media)
            return result
        logger.info(
            f"Compaction not worth the cache break: layers {trial.layers_applied} would take "
            f"{saved} of {current_tokens} tokens ({saved / max(1, current_tokens):.1%} "
            f"< {min_reduction:.0%}) -- context left as it is")
        result.discarded_saving = max(0, saved)
        if layers and 1 in trial.layers_applied and free_from < len(before):
            # Shapes, not the list: Layer 1 writes into it in place.
            shapes = [_message_shape(m) for m in before]
            await self._apply_layer1(result, only_from=free_from)
            if _first_changed_index(shapes, before) is not None:
                result.layers_applied.append(1)
        return result

    @staticmethod
    def _free_from(result: CompactionResult) -> int:
        """The position from which a rewrite costs no cache in this call.

        The round no request carried yet (_arrival_indices), or earlier: the
        first message a pass before the layers (T, P, the media passes) has
        rewritten in this call -- the cache behind it is lost either way.
        """
        messages = result.modified_messages
        free = _arrival_indices(messages).start
        if result.shapes_before is not None:
            changed = _first_changed_index(result.shapes_before, messages)
            if changed is not None:
                free = min(free, changed)
        return free

    async def _apply_layers(self, result: CompactionResult, current_tokens: int,
                            manual: bool, bytes_exceeded: bool, cache_cold: bool = False) -> None:
        """Layers 1, 2 and 3, each from its threshold on (see compact).

        On a cold cache Layers 2 and 3 are due from cold_cache_deep_share of
        their thresholds: the call pays the whole context anyway.
        """
        # With layers_due_at_start, Layers 2 and 3 are due by the level the layers
        # start at, on the hook's scale: what the passes before them (T, P, the
        # media passes) left. Taken here, before Layer 1 -- the baseline may be
        # P's, taken before the media passes.
        start = 0
        if self.config.layers_due_at_start:
            start = (self._estimate_messages_tokens(result.modified_messages) + self._scale_offset(result)
                     if result.estimated_before is not None
                     else result.original_tokens - result.tokens_saved)

        layer1_needed = manual or current_tokens >= self.config.layer1_threshold or bytes_exceeded
        if layer1_needed:
            await self._apply_layer1(result, bytes_exceeded=bytes_exceeded)
            result.layers_applied.append(1)

            # Check both token AND byte targets
            final_bytes = self._estimate_request_bytes(result.modified_messages)
            if (result.final_tokens <= self.config.target_tokens and
                final_bytes <= self.config.target_request_bytes):
                return

        # Layers 2 and 3 read their thresholds on the hook's scale. After Layer 1
        # final_tokens is an estimate of the messages alone, while the hook
        # decided on max(provider count, estimate + tool definitions) and the
        # hysteresis records the deepest layer due on that scale: a reading of
        # 200,085 over an estimate below 200,000 marked Layer 3 as done without
        # running it, and held it back for another min_tokens_between_compactions.
        # With layers_due_at_start: the level taken above instead.
        offset = self._scale_offset(result)

        def level() -> int:
            return start if self.config.layers_due_at_start else result.final_tokens + offset

        deep = self.config.cold_cache_deep_share if cache_cold else 1.0

        # Layer 2: Only apply if above threshold (turn-based archival)
        if level() >= self.config.layer2_threshold * deep:
            await self._apply_layer2(result)
            result.layers_applied.append(2)

            if result.final_tokens <= self.config.target_tokens:
                return

        # Layer 3: Only apply if above threshold (turn-based dropping)
        if level() >= self.config.layer3_threshold * deep:
            await self._apply_layer3(result)
            result.layers_applied.append(3)

    def _estimate_messages_tokens(self, messages: list[dict[str, Any]]) -> int:
        """Estimate total tokens in messages, aligned with LLM token estimation."""
        return estimate_messages_tokens(messages)
    
    @staticmethod
    def _scale_offset(result: CompactionResult) -> int:
        """How far the caller's token count lies above the message estimate.

        Tool definitions and whatever the provider counts beyond the heuristic.
        Taken against the estimate before the first rewriting layer, with the
        media savings booked until then added back, so the offset is not the
        media the passes just removed. 0 while no layer has taken its baseline.
        """
        if result.estimated_before is None:
            return 0
        return max(0, result.original_tokens - result.saved_before_baseline
                   - result.estimated_before)

    def _take_baseline(self, result: CompactionResult) -> None:
        """Estimate the messages once, before the first layer rewrites them.

        tokens_saved used to be original_tokens - final_tokens: the first is
        what the hook measured (real prompt tokens, tool definitions included),
        the second a messages-only estimate. A layer that changed nothing still
        "saved" the tool definitions — and that positive number made every such
        call count as a compaction: status line, history write, usage-tracker
        invalidation. Both sides of the difference now come from the estimate.
        Taken lazily because an estimate of a large session costs ~50 ms and the
        media-only passes, which run on every call, book their own savings.
        """
        if result.estimated_before is None:
            result.estimated_before = self._estimate_messages_tokens(result.modified_messages)
            result.saved_before_baseline = result.tokens_saved

    def _finalize(self, result: CompactionResult) -> CompactionResult:
        """Finalize compaction result."""
        if result.estimated_before is not None:
            result.tokens_saved = result.saved_before_baseline + max(
                0, result.estimated_before - self._estimate_messages_tokens(result.modified_messages))
        # else: only media passes ran, and they booked their savings themselves.
        # Reported on the scale of original_tokens, so the two stay comparable.
        result.final_tokens = max(0, result.original_tokens - result.tokens_saved)

        # THE INVARIANT (utils/reasoning_artifacts.py): provider reasoning
        # artifacts (OpenAI encrypted reasoning items, Gemini thought
        # signatures) are integrity-protected over the EXACT history that
        # produced them. If this compaction pass mutated the history in ANY
        # way — tool results swapped for refs, attached files stored away,
        # media evicted, messages archived/dropped/pruned — those artifacts
        # are stale and will fail provider verification on a later turn
        # (HTTP 400 "encrypted content … could not be verified", deep into a
        # run). Invalidate them HERE, at the mutation site, so the chain
        # resets deterministically instead of failing reactively.
        mutated = (
            result.tool_results_stored
            + result.messages_archived
            + result.messages_dropped
            + result.media_deduplicated
            + result.media_compacted_after_event
            + result.media_always_compacted
            + result.messages_pruned
        ) > 0 or result.media_bytes_saved > 0
        if mutated:
            # Only from the first changed message on. An assistant turn before
            # it was produced by a history that is still byte-identical, so its
            # artifacts still verify. Stripping all of them turned the eviction
            # of one image near the end into a rewrite of every replayed turn
            # (the Responses client sends them verbatim): measured, the break
            # moved from message 101 to message 2 and re-billed 10x as much.
            start = 0
            if result.shapes_before is not None:
                first = _first_changed_index(result.shapes_before, result.modified_messages)
                start = 0 if first is None else first
            invalidated = invalidate_reasoning_artifacts(result.modified_messages, start=start)
            if invalidated:
                logger.info(
                    f"Compaction mutated history -> invalidated reasoning "
                    f"artifacts on {invalidated} message(s)"
                )

        logger.info(
            f"Compaction complete: {result.original_tokens} -> {result.final_tokens} tokens "
            f"({result.reduction_percent:.1f}% reduction), "
            f"layers applied: {result.layers_applied}"
        )

        return result
    
    async def get_restoration_context(self) -> str:
        """Generate context section explaining how to restore information.

        The hook appends it to the conversation so the LLM knows how to
        access stored/archived information.

        KEEP THIS BYTE-STABLE. A block that differs from the one shown is
        appended as a new copy (hooks_restoration._inject_restoration_block):
        anything that moves per turn adds one on every call. Before, it stood
        directly after the system prompt, where any change invalidated the
        provider prompt cache for EVERYTHING behind it.
        Counters like "There are 47 stored tool results" change
        with every offloaded tool result -- measured on a multi-turn run:
        prefix break at message 50 of 197, cache rate 8-13 % instead of
        50-65 %. The numbers do not guide the model's actions either: it
        reacts to the reference IN the text, not to a total. So only constant
        descriptions here, nothing that moves per turn.

        The variables section was exactly such a violation: it listed EVERY
        variable created, with name and summary, so it changed with each new
        one -- and invalidated the cache for the whole conversation behind
        it. It is gone with the $VAR substitution.

        Returns:
            System prompt section
        """
        sections = []

        # Tool result references - wrap sync SQLite operation
        tool_stats = await asyncio.to_thread(self.tool_store.get_stats)
        if tool_stats["total_entries"] > 0:
            sections.append(
                f"{TOOL_RESULTS_SECTION}\n"
                "Some tool results have been stored externally. When you see a JSON "
                "reference with `type: tool_result_ref`, use list(section='tool_results') "
                "to see what it contains, then read(ref=ref_id, find=\"...\") for just "
                "the matching part, or read(ref=ref_id) to page through it."
            )
        
        # Archival memory - wrap sync SQLite operation
        archive_stats = await asyncio.to_thread(self.archival_memory.get_stats)
        if archive_stats["total_messages"] > 0:
            sections.append(
                "## Conversation Archive\n"
                "Older messages have been archived. When you see a JSON reference "
                "with `type: archived_ref`, read(ref=ref_id) returns that message; "
                "list(section='history') shows what else is back there."
            )
        
        # Core memory
        core_section = self.core_memory.to_system_prompt_section()
        if core_section:
            sections.append(core_section)
        
        if not sections:
            return ""
        
        return (
            "\n# Context Engineer - Stored Information\n\n"
            "Some information has been stored externally to save context space. "
            "Use the provided tools to retrieve full content when needed.\n\n"
            + "\n\n".join(sections)
        )
