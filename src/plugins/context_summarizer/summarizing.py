"""Summarizing chunks with the summarizer LLM, in parallel."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Dict, List

from agent_system.hooks import HookContext
from agent_system.servers.agent.components.data_notice import outside_content_in, retold_mark
from agent_system.tools.status import StatusScope

from .messages import MessagePrep

logger = logging.getLogger(__name__)


class Summarizing(MessagePrep):
    """Summarizing chunks with the summarizer LLM, in parallel."""

    async def _summarize_messages(
        self,
        messages: List[dict],
        context: HookContext,
        scope: StatusScope,
        chunk_size: int | None = None,
        heads: list[tuple[int, dict]] | None = None
    ) -> tuple[List[dict], Dict[str, Any]]:
        """Summarize messages in chunks using LLM.
        
        Uses parallel processing to submit all chunks to the LLM simultaneously,
        which enables efficient batch API usage when configured.
        
        If chunk count exceeds max_chunks, automatically increases chunk_size
        to reduce the number of parallel LLM calls.

        Args:
            messages: Messages to summarize
            context: Hook context with LLM access
            scope: StatusScope for progress updates
            chunk_size: Messages per chunk (default: the configured size)
            heads: (position in messages, message) of each head of the running turn, in order: kept as it is
                between the chunks before and after it -- never inside a chunk

        Returns:
            Tuple of (summarized_messages, statistics)
        """
        heads = heads or []
        # the parts between the heads, each chunked on its own
        cuts = [0, *(at for at, _ in heads), len(messages)]
        parts = [messages[start:end] for start, end in zip(cuts, cuts[1:])]
        unchanged = list(parts[0])
        for (_, head), part in zip(heads, parts[1:]):
            unchanged += [head, *part]

        # Get LLM with configured profile (not agent's LLM!)
        summarizer_llm = self._get_summarizer_llm(context)
        
        if not summarizer_llm:
            logger.warning("[ContextSummarizer] No LLM available, skipping summarization")
            return unchanged, {'summary_count': 0, 'reason': 'no_llm', 'llm_calls': 0}

        # Calculate effective chunk_size to respect max_chunks limit
        effective_chunk_size = self.chunk_size if chunk_size is None else chunk_size
        if self.max_chunks > 0 and len(messages) > 0:
            # The smallest chunk size whose chunks, counted over every part, stay within max_chunks -- the parts
            # are chunked apart, so a size taken from the total alone gave one chunk more per head. Counted as
            # _create_smart_chunks cuts them: it keeps a call with its results whole, so more chunks than
            # len / size. At the longest part every part is one chunk. Searched by halving: the greedy packing
            # never needs more chunks at a larger size, and counting up one by one re-chunked the whole history
            # hundreds of times inside the hook (seconds for a few thousand messages).
            configured = effective_chunk_size
            low, high = configured, max(configured, max(len(part) for part in parts))
            while low < high:
                size = (low + high) // 2
                if sum(len(self._create_smart_chunks(part, size)) for part in parts) > self.max_chunks:
                    low = size + 1
                else:
                    high = size
            effective_chunk_size = low
            if effective_chunk_size > configured:
                logger.info(
                    f"[ContextSummarizer] Increasing chunk_size from {configured} to "
                    f"{effective_chunk_size} to respect max_chunks={self.max_chunks} "
                    f"(messages={len(messages)}, parts={len(parts)})"
                )

        # CRITICAL: Create chunks that keep tool_calls/tool response pairs together
        chunks = []
        placed = []  # (index of the first chunk after it, head)
        for index, part in enumerate(parts):
            if index:
                placed.append((len(chunks), heads[index - 1][1]))
            chunks += self._create_smart_chunks(part, effective_chunk_size)

        total_chunks = len(chunks)
        
        # Log if we had to limit chunks
        if total_chunks > self.max_chunks and self.max_chunks > 0:
            logger.warning(
                f"[ContextSummarizer] Chunk count ({total_chunks}) still exceeds max_chunks "
                f"({self.max_chunks}) due to tool_call grouping. Proceeding anyway."
            )

        # Get cancellation token from context (if available)
        cancellation_token = getattr(context, 'cancellation_token', None)

        # Check for cancellation before starting
        if cancellation_token and cancellation_token.is_cancelled:
            logger.info("[ContextSummarizer] Cancellation requested before starting")
            return unchanged, {'summary_count': 0, 'cancelled': True, 'cancelled_at_chunk': 0, 'llm_calls': 0}

        # Send progress update
        await scope.progress(
            f"Summarizing {total_chunks} chunks in parallel ({len(messages)} messages total)..."
        )
        await asyncio.sleep(0.01)

        # Process ALL chunks in parallel for batch API efficiency
        summarized, stats = await self._summarize_chunks_parallel(
            chunks, summarizer_llm, cancellation_token, scope, total_chunks, placed
        )

        return summarized, stats

    async def _summarize_single_chunk(
        self,
        chunk: List[dict],
        chunk_idx: int,
        total_chunks: int,
        summarizer_llm,
        cancellation_token
    ) -> dict:
        """Summarize a single chunk of messages.
        
        Args:
            chunk: Messages to summarize
            chunk_idx: Index of this chunk (0-based)
            total_chunks: Total number of chunks
            summarizer_llm: LLM instance to use
            cancellation_token: Optional cancellation token
            
        Returns:
            Dict with 'success', 'result' (summary message or original chunk), and 'error' if failed
        """
        chunk_num = chunk_idx + 1
        
        if len(chunk) < 2:
            # Too small to summarize, keep as-is
            return {
                'success': True,
                'result': chunk,
                'is_summary': False,
                'chunk_idx': chunk_idx,
                'llm_called': False
            }

        llm_called = False
        try:
            # Format messages for prompt
            formatted_msgs = self._format_messages_for_summary(chunk)

            # Create summarization prompt
            prompt = self.prompt_template.replace('{messages}', formatted_msgs)

            # Call LLM for summarization using chat() method with cancellation support
            from agent_system.llm.models import ChatMessage
            llm_called = True
            summary_response = await summarizer_llm.chat(
                messages=[ChatMessage(role='user', content=prompt, timestamp=datetime.now())],
                cancellation_token=cancellation_token
            )

            summary_content = summary_response if isinstance(summary_response, str) else str(summary_response)
            if not summary_content.strip():
                raise ValueError("the model's summary is empty")  # put in their place, it would lose the messages

            # Create summary marker with message count -- and, when the chunk held outside content (a page, a
            # file, command output: data_notice), that the summary retells it: the summarizer writes the page's
            # words as its own, and a later turn would no longer count it.
            marker = f"[Summary of {len(chunk)} older messages (chunk {chunk_num}/{total_chunks})]"
            retold = retold_mark(outside_content_in(chunk))
            if retold:
                marker += f"\n{retold}"

            # Create summary message as 'user' role so it gets persisted in sessions. injected_by: nobody typed it --
            # unmarked, every summary counted as a turn a person took (/undo, /retry, turn ages, "the last thing the
            # user wrote").
            summary_msg = {
                'role': 'user',
                'name': '__context_summary__',  # Special marker for UI styling
                'injected_by': self.summary_mark,
                'content': f"{marker}\n\n{summary_content}",
                'metadata': {
                    'is_summary': True,
                    'summarized_count': len(chunk),
                    'chunk_index': chunk_idx,
                    'total_chunks': total_chunks
                }
            }

            logger.debug(
                f"[ContextSummarizer] Summarized chunk {chunk_num}/{total_chunks}: "
                f"{len(chunk)} messages → 1 summary"
            )

            return {
                'success': True,
                'result': [summary_msg],
                'is_summary': True,
                'chunk_idx': chunk_idx,
                'llm_called': True
            }

        except asyncio.CancelledError:
            logger.info(f"[ContextSummarizer] Chunk {chunk_num}/{total_chunks} cancelled")
            return {
                'success': False,
                'result': chunk,
                'is_summary': False,
                'chunk_idx': chunk_idx,
                'error': 'cancelled',
                'llm_called': llm_called
            }
        except Exception as e:
            logger.error(f"[ContextSummarizer] Error summarizing chunk {chunk_num}: {e}", exc_info=True)
            # Fallback: keep original messages
            return {
                'success': False,
                'result': chunk,
                'is_summary': False,
                'chunk_idx': chunk_idx,
                'error': str(e),
                'llm_called': llm_called
            }

    async def _summarize_chunks_parallel(
        self,
        chunks: List[List[dict]],
        summarizer_llm,
        cancellation_token,
        scope: StatusScope,
        total_chunks: int,
        heads: list[tuple[int, dict]] | None = None
    ) -> tuple[List[dict], Dict[str, Any]]:
        """Process all chunks in parallel for batch API efficiency.
        
        Args:
            chunks: List of message chunks to summarize
            summarizer_llm: LLM instance to use
            cancellation_token: Optional cancellation token
            scope: StatusScope for progress updates
            total_chunks: Total number of chunks
            heads: (index of the first chunk after it, message) of each head of the running turn, in order: put
                back in front of that chunk

        Returns:
            Tuple of (summarized_messages, statistics)
        """
        # Create tasks for all chunks
        tasks = [
            self._summarize_single_chunk(
                chunk, idx, total_chunks, summarizer_llm, cancellation_token
            )
            for idx, chunk in enumerate(chunks)
        ]

        logger.info(f"[ContextSummarizer] Starting parallel summarization of {len(tasks)} chunks")

        # Execute all tasks in parallel
        # Using return_exceptions=True to handle individual failures gracefully
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results maintaining chunk order
        summarized = []
        summary_count = 0
        failed_chunks = 0
        llm_calls = 0
        cancelled = False

        for idx, result in enumerate(results):
            # the turn's heads, between the chunks before and after them
            summarized += [head for at, head in heads or [] if at == idx]
            if isinstance(result, Exception):
                # Task raised an exception
                logger.error(f"[ContextSummarizer] Chunk {idx + 1} raised exception: {result}")
                summarized.extend(chunks[idx])  # Keep original
                failed_chunks += 1
                llm_calls += 1  # unknown whether the call went out; count it so the pause holds
            elif isinstance(result, dict):
                llm_calls += result['llm_called']
                if result.get('error') == 'cancelled':
                    cancelled = True
                
                # Append result messages (either summary or original)
                summarized.extend(result['result'])
                
                if result.get('is_summary'):
                    summary_count += 1
                elif not result.get('success'):
                    failed_chunks += 1
            else:
                # Unexpected result type
                logger.warning(f"[ContextSummarizer] Unexpected result type for chunk {idx + 1}: {type(result)}")
                summarized.extend(chunks[idx])
                failed_chunks += 1

        summarized += [head for at, head in heads or [] if at >= len(results)]

        # Send completion progress
        await scope.progress(
            f"Completed {summary_count}/{total_chunks} chunks successfully"
        )

        stats = {
            'summary_count': summary_count,
            'total_chunks': total_chunks,
            'successful_chunks': summary_count,
            'failed_chunks': failed_chunks,
            'llm_calls': llm_calls,
            'parallel': True,
            'cancelled': cancelled
        }

        logger.info(
            f"[ContextSummarizer] Parallel summarization complete: "
            f"{summary_count}/{total_chunks} successful, {failed_chunks} failed"
        )

        return summarized, stats
