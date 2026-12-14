"""Protection rules, turn-based Layer 2/3 compaction, and Pre-Layer P message-count pruning."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from agent_system.llm.message_roles import is_input
from agent_system.llm.tool_pairs import tool_call_units
from agent_system.servers.agent.components.data_notice import OUTSIDE_MARK, outside_content_in

from .compaction_config import TOOL_RESULT_REF_TYPE, CompactionResult
from .compaction_messages import (
    _arrival_indices,
    _is_prune_notice,
    _is_retrieval_result,
    _opens_turn,
    _ref_type,
    _request_user_indices,
    estimate_messages_tokens,
)

if TYPE_CHECKING:
    from .compaction import LayeredCompactionStrategy

logger = logging.getLogger(__name__)


class HistoryLayers:
    """Message protection, Layer 2 turn archival, Layer 3 turn/target dropping, and Pre-Layer P pruning."""

    def _is_protected(self: LayeredCompactionStrategy, msg: dict[str, Any]) -> bool:
        """Messages no layer may remove or archive. One rule, every layer.

        Each layer used to spell out its own version of this and they drifted:
        Layer 3 checked only the role, so with keep_system_messages off it
        dropped the prune breadcrumb — which is protected on its TYPE for a
        reason. That breadcrumb is the only thing telling the agent something
        left the view at all, and it carries the running total; dropping it
        resets the total to zero on the next prune, so the count silently
        restarts and the agent is told 12 messages went when it was 40.
        """
        if msg.get("role") == "system" and self.config.keep_system_messages:
            return True
        return _is_prune_notice(msg)

    def _protected_positions(
        self: LayeredCompactionStrategy,
        messages: list[dict[str, Any]],
    ) -> set[int]:
        """Positions no removing layer may take -- Pre-Layer P and both passes
        of Layer 3.

        `_is_protected` answers by what a message IS; this adds where it STANDS:
        the first input (the task everything refers to -- in a continued
        session it sits at the front and was the first thing to go), what the
        current request stands on (`_request_user_indices`), and the round the
        model has not seen yet. A cut deep enough reaches that round -- Pre-Layer
        P ranks the pointer Pre-Layer T just left there cheapest of all, Layer
        3's cut walks up to it from the front -- and then the call went out and
        the model never saw what came back. The pairs tool_preload adds to a
        new user message belong to it, and alone they could fill Layer 3's
        working tail.

        Pre-Layer P and Layer 3 used to build their own copies, and Layer 3
        built one only for its cut to a target: its age pass, which runs first,
        dropped the task and a woken run's last human message that the cut
        would have kept. So a first input too big for the target now stays
        there for good, as it always did in a run, and before turn
        drop_after_turns of a chat.

        `is_input`, not the bare role: a run woken at a fresh prompt has no
        `user` message at all, and a gate on one left the wake, that run's only
        instruction, an ordinary candidate.
        """
        inputs = [i for i, msg in enumerate(messages) if is_input(msg)]
        return ({i for i, msg in enumerate(messages) if self._is_protected(msg)}
                | set(inputs[:1])
                | _request_user_indices(messages)
                | set(_arrival_indices(messages)))

    def _build_archived_message(
        self: LayeredCompactionStrategy,
        msg: dict[str, Any],
        archive_id: str,
    ) -> dict[str, Any]:
        """Build the role-, tool-pair-, and metadata-preserving Layer 2 ``archived_ref`` message."""
        original_role = msg.get("role", "system")

        # Create compact reference as JSON (preserves structure, valid for tool messages)
        summary = self.archival_memory._generate_summary(msg)
        if len(summary) > self.config.max_summary_tokens * 4:  # ~4 chars per token
            summary = summary[:self.config.max_summary_tokens * 4] + "..."

        # Preserve original role to maintain message structure (important for Gemini)
        # An outside result keeps its mark in front (data_notice.OUTSIDE_MARK): in the summary below it is
        # escaped, and the page's words would stand there unmarked. So does a summary that retold some: the
        # summary keeps only its first line, and the mark is its second.
        outside = bool(outside_content_in([msg]))
        archived_msg: dict[str, Any] = {
            "role": original_role,
            "content": json.dumps({
                **(OUTSIDE_MARK if outside else {}),
                "type": "archived_ref",
                "ref_id": archive_id,
                "summary": summary,
            }),
        }

        # CRITICAL: Preserve tool_calls for assistant messages!
        # Gemini requires tool_calls (with thought_signatures) for proper function call handling.
        # Without tool_calls, the message structure becomes invalid for the LLM.
        if original_role == "assistant" and msg.get("tool_calls"):
            archived_msg["tool_calls"] = msg["tool_calls"]

        # Preserve tool_call_id and name for tool messages (required for pairing and conversion)
        if original_role == "tool":
            if msg.get("tool_call_id"):
                archived_msg["tool_call_id"] = msg["tool_call_id"]
            if msg.get("name"):
                archived_msg["name"] = msg["name"]

        # Who added it: an archived follow-up or loop note must not come
        # back as a message a person wrote.
        if msg.get("injected_by"):
            archived_msg["injected_by"] = msg["injected_by"]
        # Which run it opened, which ids its calls' tools ran under: a session
        # read back finds its sub-agents' runs by them, archived or not. And
        # whose signatures its kept tool calls carry: untagged, every model
        # took them as its own.
        for stamp in ("request_id", "tool_request_ids", "step", "reasoning_model", "status_lines"):
            if msg.get(stamp):
                archived_msg[stamp] = msg[stamp]

        return archived_msg

    async def _apply_layer2(self: LayeredCompactionStrategy, result: CompactionResult) -> None:
        """Layer 2: Semi-reversible compaction.

        - Archive old messages with summaries
        - Ensures tool_calls and tool_results are archived together
        """
        logger.debug("Applying Layer 2: Semi-reversible compaction")
        self._take_baseline(result)

        messages = result.modified_messages

        # Tool calls and their results are archived together
        groups = tool_call_units(messages)

        # Find turn boundaries (user messages nobody injected)
        turn_starts = [i for i, msg in enumerate(messages) if _opens_turn(msg)]

        # Calculate turn number for each message
        current_turn = len(turn_starts)

        # Collect indices to archive (including tool_call pairs)
        indices_to_archive: set[int] = set()

        for i, msg in enumerate(messages):
            role = msg.get("role")

            # Never archive system messages if configured
            if role == "system" and self.config.keep_system_messages:
                continue

            # Already a pointer — archiving it again stores a pointer to a
            # pointer and gains nothing, because the content is long gone from
            # this message. Measured before this guard: chains 20 levels deep,
            # 637 of 1286 entries in one session being nothing but pointers, and
            # the summaries degrading to `User: {"type": "archived_ref"...}`. An
            # agent following such a ref never reaches the text, which is what
            # made retrieval look broken.
            #
            # The guard covers EVERY placeholder type, not just archive refs.
            # Layer 1 runs immediately before this and turns old tool results
            # into `tool_result_ref` — those were then archived here, producing
            # `archived_ref -> tool_result_ref`, and the chain resolver only
            # follows archive refs, so the walk ended on the pointer and handed
            # the agent JSON instead of the text. Same defect, other entrance.
            if _ref_type(msg) is not None:
                continue

            # Calculate message age in turns
            message_turn = sum(1 for ui in turn_starts if ui <= i)
            turns_old = current_turn - message_turn

            if turns_old >= self.config.archive_after_turns:
                indices_to_archive.update(groups.get(i, (i,)))

        # Drop placeholders that entered through the tool-pair expansion above:
        # that branch adds indices directly, so the per-message guard never sees
        # them. Measured after guarding only the loop, 13 of 57 entries in a live
        # session were still pointers — all of them halves of a tool pair.
        # Retrieval answers stay too, as in Layer 1 and the archive path: their
        # body was just pulled OUT of storage, and putting it back is the loop
        # _archive_pruned describes.
        indices_to_archive = {i for i in indices_to_archive
                              if _ref_type(messages[i]) is None
                              and not _is_retrieval_result(messages[i])}

        # Archive collected messages — in conversation order: the archive
        # timestamps each row as it is written, and the history listing follows
        # them. A set iterates in hash order once the indices outgrow its table.
        # One batch, not one store() per message: see _store_batch for why a
        # row-by-row write left duplicates behind on failure.
        ordered = sorted(indices_to_archive)
        archive_ids = await self._store_batch([messages[i] for i in ordered], "Layer 2")
        for i, archive_id in zip(ordered, archive_ids, strict=True):
            messages[i] = self._build_archived_message(messages[i], archive_id)
            result.messages_archived += 1

        result.final_tokens = estimate_messages_tokens(messages)
        logger.debug(
            f"Layer 2 complete: archived {result.messages_archived} messages "
            f"(including tool_call pairs)"
        )

    async def _apply_layer3(self: LayeredCompactionStrategy, result: CompactionResult) -> None:
        """Layer 3: last-resort compaction — messages leave the conversation.

        "Irreversible" used to be literal: this layer deleted outright, while
        Pre-Layer P right next to it wrote everything to the archive first. Same
        operation, two different answers to "is the content gone afterwards".
        It goes through the same archive-then-delete path now, so what leaves
        the view here is still reachable through the retrieval tools.
        """
        logger.debug("Applying Layer 3: dropping old messages")
        self._take_baseline(result)

        messages = result.modified_messages

        # Tool calls and their results leave together -- and stay together: a
        # unit with one protected message in it stays whole.
        groups = tool_call_units(messages)
        protected = self._protected_positions(messages)

        # Find turn boundaries (user messages nobody injected)
        turn_starts = [i for i, msg in enumerate(messages) if _opens_turn(msg)]
        current_turn = len(turn_starts)

        indices_to_remove: set[int] = set()
        for i in range(len(messages)):
            unit = groups.get(i, (i,))
            if not protected.isdisjoint(unit):
                continue

            # Calculate message age
            message_turn = sum(1 for ui in turn_starts if ui <= i)
            turns_old = current_turn - message_turn

            if turns_old >= self.config.drop_after_turns:
                indices_to_remove.update(unit)

        indices_to_remove |= self._select_down_to_target(
            messages, groups, protected, indices_to_remove)

        result.messages_dropped = await self._archive_then_remove(
            result, indices_to_remove, "Layer 3"
        )

        # The summaries on the remaining archive references STAY. This pass used
        # to strip them down to a bare ref_id, which was consistent while there
        # was no way to follow a reference: a pointer you cannot dereference is
        # just ballast, so the label was worth nothing. With the retrieval tools
        # in place the trade inverts — the summary IS the catalogue entry the
        # agent reads to decide whether a ref is worth fetching, and an
        # unlabelled address is the one form it can never act on. If the space
        # is genuinely needed, dropping the whole placeholder is the better
        # move: the content stays findable through list(section='history').

        result.final_tokens = estimate_messages_tokens(messages)
        logger.debug(
            f"Layer 3 complete: dropped {result.messages_dropped} messages "
            f"(including tool_call pairs)"
        )

        # Note: max_messages limit is now handled by Pre-Layer P at the start of compact()
        # This ensures message count is limited even when token thresholds aren't reached

    def _select_down_to_target(
        self: LayeredCompactionStrategy,
        messages: list[dict[str, Any]],
        groups: dict[int, frozenset[int]],
        protected: set[int],
        selected: set[int],
    ) -> set[int]:
        """More of the oldest messages, until what stays is at target_tokens.

        Age alone cut shallow, and shallow cuts are what the prompt cache cannot
        afford (rarely and deep). An agent
        run is ONE user turn, so nothing was ever old enough: Layer 3 removed
        nothing and the context grew without bound above every threshold. A chat
        above the threshold lost the one or two turns that had just aged out —
        and every such run rewrote the front of the conversation and re-billed
        the whole prompt, a few calls apart (measured: 225k tokens every 9 calls).

        What stays: everything `protected` holds (_protected_positions), and
        the working tail — the newest tool_result_keep_last tool-call units or
        messages outside it, about the window Layer 1 leaves inline. Units
        leave whole.

        The estimate counts inline media by what it costs (estimate_media_tokens): at
        0.25 tokens per base64 character an uploaded image in the protected
        last user message "weighed" 256k tokens, and the cut emptied a 40-turn
        chat of 38k real tokens down to five messages on the upload call.
        """
        excess = estimate_messages_tokens(messages) - self.config.target_tokens
        if selected:
            excess -= estimate_messages_tokens([messages[i] for i in sorted(selected)])
        if excess <= 0:
            return set()

        tail_start = len(messages)
        units = 0
        i = len(messages) - 1
        while i >= 0 and units < max(1, self.config.tool_result_keep_last):
            if i not in protected:
                tail_start = min(groups.get(i, (i,)))
                units += 1
            i = min(tail_start, i) - 1

        chosen: set[int] = set()
        for i in range(tail_start):
            if excess <= 0:
                break
            if i in protected or i in selected or i in chosen:
                continue
            unit = groups.get(i, (i,))
            if any(j in protected or j >= tail_start for j in unit):
                continue
            chosen.update(unit)
            excess -= estimate_messages_tokens([messages[j] for j in sorted(unit)])
        return chosen

    async def _prune_by_message_count(
        self: LayeredCompactionStrategy,
        result: CompactionResult,
    ) -> None:
        """Pre-Layer P: Prune oldest messages to enforce max_messages limit.

        Runs BEFORE the token-based layers to prevent excessive message counts
        that waste API overhead even when the token count is low. Measured over
        the last 1000 production compactions, this is the layer that actually
        does the work: it fired 476 times against Layer 2's 115 and Layer 3's
        zero — the turn-based layers barely apply because a "turn" is a USER
        message, and an agent run is one user message with hundreds of steps.

        It therefore also owns the recoverability of what it removes. Everything
        that leaves the view is written to the archive FIRST, so the agent can
        find it again through the retrieval tools; before that, this was the one
        place in the system that destroyed content outright.

        What stays is `_protected_positions`: system messages if
        keep_system_messages is True, the first input, what the current request
        stands on, the unsent round. Tool call/result pairs move together.
        """
        messages = result.modified_messages
        max_msgs = self.config.max_messages

        if len(messages) <= max_msgs:
            return

        # Prune down to the low-water mark, not back to the limit. Trimming to
        # exactly max_messages means the next step is over it again and prunes
        # again, and every prune rewrites the front of the conversation — so
        # the provider prompt cache was being thrown away on EVERY step once a
        # session reached the limit. A deep cut buys max_messages - target
        # quiet messages for the same single cache break.
        #
        # An absolute mark, not a distance below the limit: a distance
        # inherited by an agent with a smaller max_messages cut to the
        # protected minimum (max(1, 40 - 50)). A mark that does not fit the
        # limit only makes the cut shallower — half the limit.
        target = self.config.max_messages_prune_to
        if not 0 < target <= max_msgs:
            if target:
                logger.warning(
                    f"Pre-Layer P: max_messages_prune_to={target} does not fit "
                    f"max_messages={max_msgs}; pruning to half the limit")
            target = max(1, max_msgs // 2)
        excess = len(messages) - target

        # The breadcrumb below is itself a message. Removing exactly `excess`
        # and then adding it would land one over the target — with the target
        # at the limit, over the limit, re-triggering on every following call —
        # so pay for it here, but only when there is not already one in the
        # list to replace.
        if not any(_is_prune_notice(m) for m in messages):
            excess += 1

        logger.info(
            f"Pre-Layer P: {len(messages)} messages exceeds limit of {max_msgs}, "
            f"pruning ~{excess} oldest down to {target}"
        )
        self._take_baseline(result)

        protected = self._protected_positions(messages)
        indices_to_remove = self._select_prune_candidates(
            messages, protected, excess
        )

        pruned_count = await self._archive_then_remove(
            result, indices_to_remove, "Pre-Layer P"
        )

        result.messages_pruned = pruned_count
        result.final_tokens = estimate_messages_tokens(messages)

        if len(messages) > max_msgs:
            # Everything left is protected (a long leading system block, the
            # only user message, the round the model has not seen). Saying so
            # once per call beats an INFO line that reads like work was done
            # while the list never shrinks.
            logger.warning(
                f"Pre-Layer P: still {len(messages)} messages over the limit of "
                f"{max_msgs} after pruning {pruned_count} — the remainder is "
                f"protected (system messages, first/last user message, the unsent round)"
            )

        logger.info(
            f"Pre-Layer P: pruned {pruned_count} messages, "
            f"now {len(messages)} messages, {result.final_tokens:,} tokens"
        )

    def _select_prune_candidates(
        self: LayeredCompactionStrategy,
        messages: list[dict[str, Any]],
        protected: set[int],
        excess: int,
    ) -> set[int]:
        """Pick which indices to remove: oldest first, cheapest-to-lose first.

        Age stays the primary criterion — the tail is the agent's working set
        and must not be touched. But among the oldest candidates, a placeholder
        is strictly cheaper to drop than real content: its body already sits in
        a store, so losing it costs an address, while real content costs an
        archive write and a retrieval turn to get back.

        The candidate window is deliberately narrow: twice what we need (at
        least 20), but it ends before the newer half of what stays. A global
        sort by cheapness would reach into the recent tail and strip the
        pointers the agent is actively working with — and a deep prune needs
        more than half the list, so twice the need alone spans all of it. A
        tool-call unit at the window's edge still leaves whole.
        """
        candidates = [i for i in range(len(messages)) if i not in protected]
        stays = max(0, len(candidates) - excess)
        window = candidates[:min(max(2 * excess, 20), len(candidates) - (stays + 1) // 2)]

        def cost(i: int) -> tuple[int, int]:
            # 0/1: placeholder (body is stored elsewhere), 2: real content.
            ref = _ref_type(messages[i])
            rank = 0 if ref == TOOL_RESULT_REF_TYPE else 1 if ref else 2
            return (rank, i)

        groups = tool_call_units(messages)

        indices_to_remove: set[int] = set()
        for i in sorted(window, key=cost):
            if len(indices_to_remove) >= excess:
                break
            if i in indices_to_remove:
                continue
            # Whole group at once. Selecting one member and cascading from it is
            # NOT enough: reaching a tool result first pulls in its assistant,
            # and the assistant's OTHER results are then never expanded, because
            # the loop skips an index it already holds. The old code got away
            # with a per-index cascade only because it walked strictly ascending
            # and so always met the assistant before its results — the cost sort
            # inverts exactly that order, and preferentially so.
            group = groups.get(i, (i,))
            # `protected` holds tool results too — the unsent round — so a group
            # can be partly protected: its assistant call sits before the round,
            # its results inside it. Evicting the closure would take the call and
            # orphan the results. Skipping the whole group keeps BOTH invariants
            # — nothing protected leaves, and no pair is split.
            if any(j in protected for j in group):
                continue
            indices_to_remove.update(group)

        return indices_to_remove
