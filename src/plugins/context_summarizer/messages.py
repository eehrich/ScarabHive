"""Preparing messages: categories, orphaned tool calls, chunks, the text a summarizer reads."""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from agent_system.llm.models import ChatMessage
from agent_system.llm.tool_pairs import tool_call_owners

from .base import SummarizerBase

logger = logging.getLogger(__name__)


class MessagePrep(SummarizerBase):
    """Preparing messages: categories, orphaned tool calls, chunks, the text a summarizer reads."""

    def _categorize_messages(
        self,
        messages: List[Dict],
        preserve_recent: int | None = None
    ) -> tuple[List[Dict], List[Dict], List[Dict]]:
        """Categorize messages into system, recent, and old.

        Ensures tool_calls/tool response pairs stay together to prevent
        orphaned tool responses after summarization.

        Args:
            messages: List of all messages
            preserve_recent: How many of the last messages stay (default: the configured count)

        Returns:
            Tuple of (system_messages, recent_messages, old_messages)
        """
        if preserve_recent is None:
            preserve_recent = self.preserve_recent
        system_msgs = []
        recent_msgs = []
        old_msgs = []

        # Phase 1: Initial categorization
        for i, msg in enumerate(messages):
            is_system = msg.get('role') == 'system'
            is_recent = i >= len(messages) - preserve_recent

            if is_system and self.preserve_system:
                system_msgs.append((i, msg))
            elif is_recent:
                recent_msgs.append((i, msg))
            else:
                old_msgs.append((i, msg))

        # Phase 2: Keep tool_calls/tool response pairs together. By position
        # (agent_system.llm.tool_pairs): a tool_call_id -> assistant map is
        # last-writer-wins, and a repeated id (the Gemini batch client's
        # call_{name}_{index}) handed an old result to a later assistant --
        # moved into the recent half, it was a tool result without its call.
        owners = tool_call_owners(messages)

        # Find tool responses and ensure they're in the same category as their tool_calls
        indices_to_move_to_old: set[int] = set()
        indices_to_move_to_recent: set[int] = set()

        for i, msg in enumerate(messages):
            if msg.get('role') == 'tool':
                assistant_idx = owners.get(i)
                if assistant_idx is not None:

                    # Check where assistant and tool are categorized
                    assistant_in_old = any(idx == assistant_idx for idx, _ in old_msgs)
                    assistant_in_recent = any(idx == assistant_idx for idx, _ in recent_msgs)
                    tool_in_old = any(idx == i for idx, _ in old_msgs)
                    tool_in_recent = any(idx == i for idx, _ in recent_msgs)

                    # If assistant is old but tool is recent, move tool to old
                    if assistant_in_old and tool_in_recent:
                        indices_to_move_to_old.add(i)
                    # If assistant is recent but tool is old, move both to recent
                    elif assistant_in_recent and tool_in_old:
                        indices_to_move_to_recent.add(i)
                        indices_to_move_to_recent.add(assistant_idx)

        # Apply moves
        if indices_to_move_to_old or indices_to_move_to_recent:
            # Rebuild categories with moves applied
            recent_msgs_filtered = [(i, m) for i, m in recent_msgs if i not in indices_to_move_to_old]
            old_msgs_filtered = [(i, m) for i, m in old_msgs if i not in indices_to_move_to_recent]

            # Add moved messages
            for i in indices_to_move_to_old:
                msg = messages[i]
                old_msgs_filtered.append((i, msg))

            for i in indices_to_move_to_recent:
                msg = messages[i]
                if not any(idx == i for idx, _ in recent_msgs_filtered):
                    recent_msgs_filtered.append((i, msg))

            # Sort by original index to maintain order
            recent_msgs = sorted(recent_msgs_filtered, key=lambda x: x[0])
            old_msgs = sorted(old_msgs_filtered, key=lambda x: x[0])

        # Remove indices, return just messages
        return (
            [msg for _, msg in system_msgs],
            [msg for _, msg in recent_msgs],
            [msg for _, msg in old_msgs]
        )

    def _remove_orphaned_tool_calls(self, messages: List[Dict]) -> List[Dict]:
        """Remove tool_calls that have no corresponding tool responses.
        
        This prevents orphaned tool_calls from causing validation issues
        after summarization (e.g., after cancellation or context_summarizer runs).
        
        Args:
            messages: List of messages
            
        Returns:
            Cleaned list with orphaned tool_calls removed
        """
        # Build set of tool_call_ids that have responses
        responded_tool_call_ids: set[str] = set()
        for msg in messages:
            if msg.get('role') == 'tool' and msg.get('tool_call_id'):
                responded_tool_call_ids.add(msg['tool_call_id'])
        
        # Clean assistant messages: remove tool_calls without responses. Not those of the LAST message: they are
        # still running -- a manual run is one of them -- and their results are appended after it; stripped, the
        # results would answer calls that are no longer in the history.
        cleaned_messages = []
        last = len(messages) - 1
        for index, msg in enumerate(messages):
            if index != last and msg.get('role') == 'assistant' and msg.get('tool_calls'):
                # Filter tool_calls to only those with responses
                original_tool_calls = msg.get('tool_calls', [])
                kept_tool_calls = []
                removed_count = 0
                
                for tc in original_tool_calls:
                    if isinstance(tc, dict) and tc.get('id'):
                        if tc['id'] in responded_tool_call_ids:
                            kept_tool_calls.append(tc)
                        else:
                            removed_count += 1
                            logger.debug(
                                f"[ContextSummarizer] Removing orphaned tool_call: {tc.get('id')} "
                                f"(function: {tc.get('function', {}).get('name', 'unknown')})"
                            )
                
                # Create cleaned message
                if removed_count > 0:
                    cleaned_msg = msg.copy()
                    if kept_tool_calls:
                        cleaned_msg['tool_calls'] = kept_tool_calls
                    else:
                        # No tool_calls left, remove the field entirely
                        cleaned_msg.pop('tool_calls', None)
                    cleaned_messages.append(cleaned_msg)
                    
                    if removed_count > 0:
                        logger.info(
                            f"[ContextSummarizer] Cleaned assistant message: "
                            f"removed {removed_count} orphaned tool_call(s), "
                            f"kept {len(kept_tool_calls)} with responses"
                        )
                else:
                    # No changes needed
                    cleaned_messages.append(msg)
            else:
                # Non-assistant or no tool_calls, keep as-is
                cleaned_messages.append(msg)
        
        return cleaned_messages

    def _create_smart_chunks(self, messages: List[dict], chunk_size: int) -> List[List[dict]]:
        """Create chunks that keep tool_calls and tool responses together.

        This ensures that if an assistant message with tool_calls is in a chunk,
        all its corresponding tool responses are also in the same chunk.

        Args:
            messages: Messages to chunk
            chunk_size: Target chunk size (may be exceeded to keep pairs together)

        Returns:
            List of message chunks
        """
        if not messages:
            return []

        # tool message index -> the assistant it answers, by position
        owners = tool_call_owners(messages)

        # Build groups: each group is a list of message indices that must stay together
        # Start with each message in its own group
        groups: List[set[int]] = [{i} for i in range(len(messages))]

        # Merge groups: if a tool response belongs to an assistant, merge their groups
        for i, msg in enumerate(messages):
            if msg.get('role') == 'tool':
                assistant_idx = owners.get(i)
                if assistant_idx is not None:
                    # Merge groups: add tool response index to assistant's group
                    groups[assistant_idx].add(i)
                    groups[i] = groups[assistant_idx]  # Point to same group object

        # Deduplicate groups (multiple indices may point to same set object)
        unique_groups = []
        seen = set()
        for group in groups:
            group_id = id(group)
            if group_id not in seen:
                seen.add(group_id)
                unique_groups.append(sorted(list(group)))

        # Now create chunks by greedily packing groups
        chunks: List[List[dict]] = []
        current_chunk: List[dict] = []
        current_size = 0

        for group_indices in unique_groups:
            group_msgs = [messages[i] for i in group_indices]
            group_size = len(group_msgs)

            # If adding this group exceeds chunk_size and current_chunk is not empty, start new chunk
            if current_size > 0 and current_size + group_size > chunk_size:
                chunks.append(current_chunk)
                current_chunk = []
                current_size = 0

            # Add group to current chunk
            current_chunk.extend(group_msgs)
            current_size += group_size

        # Add final chunk if not empty
        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def _format_messages_for_summary(self, messages: List[Dict]) -> str:
        """Format messages for inclusion in summarization prompt.

        Args:
            messages: Messages to format

        Returns:
            Formatted string representation of messages
        """
        formatted = []
        for i, msg in enumerate(messages, 1):
            role = msg.get('role', 'unknown')
            content = msg.get('content', '')

            # Handle multimodal content
            if isinstance(content, list):
                text_parts = []
                for item in content:
                    if isinstance(item, dict) and item.get('type') == 'text':
                        text_parts.append(item.get('text', ''))
                content = ' '.join(text_parts)

            # A call's name and arguments are only in tool_calls: without them an assistant turn that only calls a
            # tool reached the summarizer as an empty line, and the results below it answered nothing it could see.
            for call in msg.get('tool_calls') or []:
                function = (call.get('function') if isinstance(call, dict) else None) or {}
                content = f"{content or ''}\n[calls {function.get('name', 'a tool')}({function.get('arguments', '')})]".strip()

            timestamp = msg.get('timestamp', '')
            ts_str = f" ({timestamp})" if timestamp else ""

            formatted.append(f"{i}. {role.upper()}{ts_str}: {content}")

        return '\n\n'.join(formatted)

    def _serialize_message(self, msg: dict[str, Any] | ChatMessage) -> dict[str, Any]:
        """Serialize a message for JSON storage in history.

        Args:
            msg: Message as dict or ChatMessage

        Returns:
            Serialized message dict
        """
        if isinstance(msg, ChatMessage):
            return {
                'role': msg.role,
                'content': msg.content[:self.max_preview_length] if msg.content else '',
                'name': msg.name
            }
        else:
            content = msg.get('content', '')
            # Handle multimodal content
            if isinstance(content, list):
                text_parts = []
                for item in content:
                    if isinstance(item, dict) and item.get('type') == 'text':
                        text_parts.append(item.get('text', ''))
                content = ' '.join(text_parts)

            return {
                'role': msg.get('role', 'unknown'),
                'content': str(content)[:self.max_preview_length],
                'name': msg.get('name')
            }
