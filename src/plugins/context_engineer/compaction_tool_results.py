"""Tool-result arrival cap (Pre-Layer T), written summaries, and Layer 1 reversible compaction."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any

from agent_system.llm.token_utils import estimate_content_tokens
from agent_system.servers.agent.components.data_notice import is_outside_content

from . import compaction_config
from .compaction_config import (
    _TRIAL,
    REREAD_KEY,
    SUMMARY_CHARS,
    SUMMARY_INPUT_CHARS,
    SUMMARY_MAX_SHARE,
    CompactionResult,
)
from .compaction_messages import (
    _arrival_indices,
    _is_retrieval_result,
    _ref_type,
    _request_user_indices,
    estimate_messages_tokens,
)
from .tool_result_store import ToolResultStore

if TYPE_CHECKING:
    from .compaction import LayeredCompactionStrategy

logger = logging.getLogger(__name__)

#: Where a wrapped answer keeps its prose: a sub-agent result
#: ({"instance_id","status","result"}), an untrusted wrapper ({"untrusted":
#: true, "content": …}, which the tools put INSIDE "result" or "data"), a file
#: read, a plain answer.
_PROSE_FIELDS = ("result", "content", "text", "output", "answer", "data")
#: How deep a wrapper may be nested before its prose stops counting as prose.
_PROSE_DEPTH = 3
#: How much of the wrapper the prose must be (below that the other fields carry
#: their own facts -- a build result's status and exit code next to its log --
#: and a summary of the prose alone would drop them).
SUMMARY_WRAPPER_SHARE = 0.8


def _prose_of(content: str) -> str | None:
    """The text worth summarizing in a tool result, or None when there is none.

    A structured result is read back whole; a summary of it would be a second,
    lossy shape of the same data. A wrapper around prose -- what a sub-agent
    hands its caller -- is worth exactly its prose.
    """
    stripped = content.strip()
    if not stripped.startswith(("{", "[")):
        return content
    try:
        data = json.loads(stripped)
    except ValueError:
        return content            # looked like JSON, is not: prose after all
    prose = _wrapped_prose(data, _PROSE_DEPTH)
    if prose is None or len(prose) < len(content) * SUMMARY_WRAPPER_SHARE:
        # Not a wrapper around prose but a result that HAS prose in it: a build
        # result's log sits next to its status, error and exit code, and a
        # summary written from the log alone would drop them.
        return None
    return prose


def _wrapped_prose(data: Any, depth: int) -> str | None:
    """The prose a wrapper holds. The tools nest them: a sub-agent's answer
    arrives as {"result": {"untrusted": true, "content": "…"}}."""
    if not isinstance(data, dict) or depth <= 0:
        return None
    for key in _PROSE_FIELDS:
        value = data.get(key)
        if isinstance(value, str) and value.strip():
            return value
        inner = _wrapped_prose(value, depth - 1)
        if inner is not None:
            return inner
    return None


#: A way back is one call. Longer is content that happens to carry the key (a JSON body some API answered), which
#: the placeholder would otherwise resend on every turn.
_REREAD_MAX_CHARS = 300


def _reread_of(content: str) -> str | None:
    """The answer's own way back to itself (REREAD_KEY), when it names one short enough to be a call."""
    if REREAD_KEY not in content:
        return None
    try:
        data = json.loads(content)
    except (ValueError, TypeError):
        return None
    reread = data.get(REREAD_KEY) if isinstance(data, dict) else None
    return reread if isinstance(reread, str) and 0 < len(reread) <= _REREAD_MAX_CHARS else None


class ToolResultCompaction:
    """Pre-Layer T arrival offloading, written summaries, and Layer 1 reversible compaction."""

    def oversized_arrivals(
        self: LayeredCompactionStrategy,
        messages: list[dict[str, Any]],
        context_window: int | None,
    ) -> list[int]:
        """Pre-Layer T's work: new tool results over the window share.

        Cheap enough for every call — it looks at the current round only. A
        retrieval answer is exempt for the reason Layer 1 gives.
        """
        share = self.config.tool_result_max_window_share
        window_limit = context_window * share if context_window and share > 0 else None
        summarizing = self.summarize is not None and self.config.tool_result_summary_from > 0
        if window_limit is None and not summarizing:
            return []
        picked = []
        for i in _arrival_indices(messages):
            message = messages[i]
            content = message.get("content")
            if (message.get("role") != "tool" or not isinstance(content, str)
                    or _is_retrieval_result(message)):
                continue
            # Over the share: out of the window's way, as before. Over the
            # summary floor: only what a summary can actually replace -- taking
            # a structured result out for a pointer nobody summarizes would
            # cost the next agent a read call instead of saving it one.
            if window_limit is not None and estimate_content_tokens(content) > window_limit:
                picked.append(i)
            elif summarizing and self._summary_prose(content, message.get("name")) is not None:
                picked.append(i)
        return picked

    async def _apply_arrivals(
        self: LayeredCompactionStrategy,
        result: CompactionResult,
        current_tokens: int,
        context_window: int | None,
        tokens_after_arrivals: int | None,
    ) -> tuple[bool, int]:
        """Pre-Layer T: offload new oversized/summarizable tool results before any request carries them.

        Layer 1 takes large results too, but only from layer1_threshold on — until then a result
        that took a 128k window's third went out with every call, or sank it. The bound is the
        window, not a token count: a 1M model may carry a whole chapter, and the read tool pages
        5000 characters at a time. Only the current round is touched, so the messages a request
        already carried stay as they were sent; neither the thresholds nor the hysteresis hold it back.
        """
        arrivals = self.oversized_arrivals(result.modified_messages, context_window)
        if not arrivals:
            return False, current_tokens
        # One budget for the whole round, spent by the summaries in it.
        self._summary_budget = compaction_config.SUMMARY_ROUND_S
        estimated = 0
        for i in arrivals:
            msg = result.modified_messages[i]
            reference = await self._store_tool_result(msg, msg["content"], on_arrival=True)
            result.modified_messages[i] = {**msg, "content": reference}
            result.tool_results_stored += 1
            estimated += (estimate_content_tokens(msg["content"])
                          - estimate_content_tokens(reference))
        result.layers_applied.append("T")
        after = (max(0, current_tokens - estimated) if tokens_after_arrivals is None
                 else min(current_tokens, tokens_after_arrivals))
        # Booked on the caller's scale, so _scale_offset stays the reading
        # minus the estimate once the layers take their baseline.
        result.tokens_saved += current_tokens - after
        # Both readings the layer gates use: Layer 2 reads final_tokens, and
        # left at the reading from before it ran after T had already taken
        # the context back under Layer 1's threshold.
        result.final_tokens = after
        return True, after

    def _summary_prose(
        self: LayeredCompactionStrategy,
        content: str,
        tool_name: str | None,
    ) -> str | None:
        """The text a summary would be written from, if one is due for this
        result at all: the right tool, prose, and enough of it to be worth a
        model."""
        floor = self.config.tool_result_summary_from
        patterns = self.config.tool_result_summary_tools
        if floor <= 0:
            return None
        # No patterns = every tool. With patterns, a result has to be NAMED to
        # pass: a nameless one (a session restored mid tool-turn carries no
        # name) can be matched by no pattern the operator could write, and
        # summarizing what they did not name is what this key exists to stop.
        # fnmatchcase, not fnmatch: fnmatch lowercases both sides on Windows
        # and nowhere else, so a camelCase tool name would be filtered one way
        # on a developer's machine and the other way on the server.
        if patterns and not (tool_name
                             and any(fnmatchcase(tool_name, p) for p in patterns)):
            return None
        text = _prose_of(content)
        if text is None or estimate_content_tokens(text) < floor:
            return None
        return text

    async def _store_tool_result(
        self: LayeredCompactionStrategy,
        msg: dict[str, Any],
        content: str,
        on_arrival: bool = False,
    ) -> str:
        """Store one tool result and return the placeholder that replaces it.

        ``on_arrival`` is Pre-Layer T's call, the one result of the round the
        model has not seen yet. Layer 1 comes through here too, with the whole
        history at once: a summary per result there would be dozens of model
        calls in one hook, and the hook's budget ends the compaction for all
        of them (hooks/registry.py). What Layer 1 stores keeps its preview.
        """
        # A bare ref+token_count gives the model nothing to decide what to
        # find= for — it can only page blindly. A cheap preview (no LLM call)
        # is enough to point it at find=.
        preview = " ".join(content.split())[:200]
        written = await self._written_summary(msg, content) if on_arrival else None
        return await self._store_and_reference(
            tool_call_id=msg.get("tool_call_id", ""),
            tool_name=msg.get("name", "unknown"),
            content=content,
            summary=written or preview,
            inline_summary=written,
            reread=_reread_of(content),
        )

    async def _store_and_reference(self: LayeredCompactionStrategy, **stored: Any) -> str:
        """Store a result and return its placeholder -- in a trial run (_TRIAL)
        the placeholder alone, with a stand-in id of the real length."""
        if _TRIAL.get():
            return ToolResultStore.reference(
                "TR_0000000000", stored["tool_name"], "0" * 8,
                estimate_content_tokens(stored["content"]), stored.get("inline_summary"), stored.get("reread"),
                outside=is_outside_content(stored["content"]))
        return await asyncio.to_thread(self.tool_store.store_and_reference, **stored)

    async def _written_summary(
        self: LayeredCompactionStrategy,
        msg: dict[str, Any],
        content: str,
    ) -> str | None:
        """What a cheap model says this result contains, or None for the preview.

        Only prose is worth it: a structured result is read back whole, and a
        summary of JSON would be a second, lossy shape of the same thing.
        """
        # The profile decides whether there IS a summarizer (the hook builds
        # none without one); _summary_prose decides what is worth one, and it
        # is the same question the selection asked.
        text = (self._summary_prose(content, msg.get("name"))
                if self.summarize is not None else None)
        if text is None or self._summary_budget < compaction_config.SUMMARY_MIN_CALL_S:
            # The budget is the ROUND's, not the call's: several results arrive
            # together (a fan-out to sub-agents is this feature's own case), and
            # the hook that runs all of this is dropped whole when its own
            # budget ends -- with the storing every other result was due.
            return None
        started = time.monotonic()
        try:
            # Only the head of it: the result Pre-Layer T exists for can be a
            # whole book, and the cheap call would be the run's dearest.
            head = text[:SUMMARY_INPUT_CHARS]
            if len(text) > SUMMARY_INPUT_CHARS:
                head += "\n[… the rest is only in the stored result]"
            assert self.summarize is not None
            answer = await asyncio.wait_for(
                self.summarize(head, str(msg.get("name") or "unknown")), timeout=self._summary_budget)
        except Exception as exc:  # noqa: BLE001 - CancelledError is not an Exception and stays
            logger.warning("Summary of a %s result failed, keeping the preview: %s", msg.get("name"), exc)
            return None
        finally:
            self._summary_budget -= time.monotonic() - started
        summary = " ".join(str(answer or "").split())
        if not summary or len(summary) > len(text) * SUMMARY_MAX_SHARE:
            # Measured BEFORE the cap: a model that echoes instead of
            # summarizing would otherwise pass as a summary of everything it
            # did not write -- a prefix of the result, cut mid-word, resent for
            # the rest of the session.
            return None
        return summary[:SUMMARY_CHARS] + ("…" if len(summary) > SUMMARY_CHARS else "")

    async def _compact_tool_message_layer1(
        self: LayeredCompactionStrategy,
        msg: dict[str, Any],
        tool_results_seen: int,
        result: CompactionResult,
    ) -> dict[str, Any] | None:
        """Compact a single tool message during Layer 1, returning the replacement dict or None."""
        # Already a pointer — re-archiving it stores a pointer to a
        # pointer and gains nothing, the content is long gone from
        # this message. Layer 2 has this exact guard (see the comment
        # there: chains 20 levels deep, 637 of 1286 entries nothing
        # but pointers); Layer 1 runs BEFORE Layer 2 and never had it,
        # so a small-enough placeholder could loop back through here
        # on a later turn and get "archived" again.
        if _ref_type(msg) is not None:
            return None

        content = msg.get("content", "")
        # Handle multimodal content - compact text_file items
        if isinstance(content, list):
            compacted_content = await self._compact_multimodal_content(
                content, result, session_id=self._current_session_id
            )
            return {**msg, "content": compacted_content} if compacted_content != content else None
        token_count = estimate_content_tokens(content)

        # Always archive if exceeds max size (even if in last N)
        # CRITICAL: Archive very large results (>2x max_inline_size) even if it's the very last one
        # This prevents huge tool results from breaking LLM calls
        is_extremely_large = token_count >= (self.config.tool_result_max_inline_size * 2)
        is_too_large = token_count >= self.config.tool_result_max_inline_size
        is_old_enough = tool_results_seen > self.config.tool_result_keep_last
        should_archive = token_count >= self.config.tool_result_min_size and (
            is_extremely_large or is_too_large or is_old_enough
        )

        # A retrieval tool's OWN answer must stay in the conversation.
        # Storing it away replaces the content the agent just fetched
        # with a reference to it — the agent asks again, that answer is
        # stored too, and retrieval can never complete. Observed live:
        # 25 read results externalised in one turn, the first of which
        # already contained the answer the agent then reported missing.
        if should_archive and _is_retrieval_result(msg):
            logger.debug(
                "Keeping retrieval result %s inline (externalising it "
                "would undo the retrieval)", msg.get("name"))
            should_archive = False

        if not should_archive:
            return None

        reference = await self._store_tool_result(msg, content)
        result.tool_results_stored += 1
        result.tokens_saved += token_count - estimate_content_tokens(reference)
        if is_too_large:
            logger.debug(
                f"Auto-archived large tool result '{msg.get('name', 'unknown')}' "
                f"({token_count} tokens, exceeds max_inline_size)"
            )
        return {**msg, "content": reference}

    async def _apply_layer1(
        self: LayeredCompactionStrategy,
        result: CompactionResult,
        bytes_exceeded: bool = False,
        only_from: int = 0,
    ) -> None:
        """Layer 1: Reversible compaction.

        - Store tool outputs with references (auto-archives large results > max_size)
        - Move attached text files to the tool-result store
        - Evict inline media, storing it to disk first

        ``only_from``: rewrite nothing before this position (the part of a run
        that costs no cache, see _apply_layers_if_worth_it). The rules still
        count from the end of the whole conversation.
        """
        logger.debug("Applying Layer 1: Reversible compaction")
        self._take_baseline(result)

        messages = result.modified_messages

        # Process messages in reverse (newer first, but skip last N tool results UNLESS too large)
        tool_results_seen = 0

        # Once, outside the loop: it reads roles and markers only, the loop
        # writes back `content` and `multimodal_content`, and the index range is
        # fixed -- so the answer cannot change under it. Asked per multimodal
        # user message it was three full passes over the history each time, for
        # a set that is the same every time. The cost of reading it here is that
        # a Layer 1 with no media at all now pays for it; three O(n) passes next
        # to the two token estimates this method already makes either way.
        request_user_indices = _request_user_indices(messages)

        for i in range(len(messages) - 1, -1, -1):
            msg = messages[i]
            is_tool = msg.get("role") == "tool"
            if is_tool:
                tool_results_seen += 1
            if i < only_from:
                continue

            # Process multimodal_content (file paths that will be base64-encoded
            # at call time) — but not on the newest tool results, and not on a
            # retrieval answer. Those were evicted too: a media file the agent
            # had just loaded, or had just restored with read(), was gone before
            # the model ever saw it, so it loaded it again — every call while
            # the layer fired. Still over the byte limit after the media passes,
            # nothing is kept: Pre-Layer B never touches the last messages, so a
            # large file in the newest result stayed in every request and each
            # one went out over the provider's cap. Only this layer can take it.
            mm_content = msg.get("multimodal_content")
            keep_media = not bytes_exceeded and is_tool and (
                tool_results_seen <= self.config.tool_result_keep_last
                or _is_retrieval_result(msg))
            if mm_content and isinstance(mm_content, list) and not keep_media:
                compacted_mm, mm_tokens_saved = await self._compact_multimodal_content_items(mm_content, result, msg)
                if mm_tokens_saved > 0:
                    messages[i] = {**msg, "multimodal_content": compacted_mm}
                    result.tokens_saved += mm_tokens_saved
                    # Everything below builds on messages[i]. Spreading the old
                    # msg there put the ORIGINAL multimodal_content back: the
                    # media stayed in the request while the counters and the
                    # hint said it was gone.
                    msg = messages[i]

            # Process tool results
            if is_tool:
                updated = await self._compact_tool_message_layer1(msg, tool_results_seen, result)
                if updated is not None:
                    messages[i] = updated

            # Long assistant messages used to be replaced by a $VAR reference
            # here. Measured over 1000 production compactions that fired 9
            # times against 3730 tool results, while rewriting an old message
            # broke the provider prompt cache from that point on every time.
            # Layer 2 archives them by age instead, which is what actually ran.

            # Process user messages with multimodal content
            # Only skip the current request's user message for audio/image/video
            # media preservation; text_file items should always be processed
            # (they are code/text)
            elif msg.get("role") == "user":
                content = msg.get("content")
                if content and isinstance(content, list):
                    # For the current request, only compact text_file items
                    # (preserve audio/image/video inline data)
                    compacted_content = await self._compact_multimodal_content(
                        content, result, session_id=self._current_session_id,
                        preserve_media=i in request_user_indices
                    )
                    if compacted_content != content:
                        messages[i] = {**msg, "content": compacted_content}

        result.final_tokens = estimate_messages_tokens(messages)
        logger.debug(
            f"Layer 1 complete: stored {result.tool_results_stored} tool results, "
            f"saved {result.tokens_saved} tokens"
        )
