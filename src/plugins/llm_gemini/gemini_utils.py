"""Shared utilities for Gemini API conversion.

Provides common conversion logic used by both GeminiClient (HTTP-based),
GeminiSDKClient (SDK-based), and GeminiBatchClient to convert OpenAI format 
to Gemini format.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import httpx

from plugins.llm_common.request_end import ending_error  # noqa: F401  (re-exported)
from agent_system.llm.message_roles import DEVELOPER, USER, developer_turn, resolve_rung
from agent_system.llm.token_utils import extract_text_from_content
from agent_system.utils.json_utils import repair_json
from plugins.llm_gemini.gemini_signatures import current_turn_start, replay_signatures, text_signature
from agent_system.utils.reasoning_artifacts import produced_by_another_model

from plugins.llm_common.network_errors import NETWORK_ERRORS, is_permanent_network_error
from plugins.llm_common.refusal import refusal_reason
from plugins.llm_common.schema_sanitize import sanitize_schema_for_gemini

logger = logging.getLogger(__name__)


def function_response_body(content: Any) -> Dict[str, Any]:
    """A tool result as Gemini's ``functionResponse.response``: always an object.

    Gemini takes a Struct there. A tool answering ``[...]``, ``42`` or ``"ok"``
    as JSON -- or with a list of content parts -- used to go in as is, and every
    later turn of the session was refused with a 400. Text that is no JSON
    (a compacted reference like "[Tool:xxx ref:yyy]") and any non-object are
    wrapped as ``{"result": ...}``.
    """
    if content is None:
        return {}
    if isinstance(content, str):
        try:
            data: Any = json.loads(content)
        except json.JSONDecodeError:
            return {"result": content}
    elif isinstance(content, list):
        data = extract_text_from_content(content)
    else:
        data = content
    return data if isinstance(data, dict) else {"result": data}

# Gemini API has a 100MB request size limit
GEMINI_MAX_REQUEST_BYTES = 100 * 1024 * 1024  # 100 MB
GEMINI_TARGET_REQUEST_BYTES = 80 * 1024 * 1024  # 80 MB target after compaction


def extract_available_tool_names(tools: List[Dict[str, Any]]) -> Set[str]:
    """Extract tool names from OpenAI-format tools list.
    
    This is used to determine which tools are currently available,
    so we can filter out tool calls from history that reference
    tools that are no longer available (e.g., after agent switch).
    
    Args:
        tools: List of OpenAI-format tool dicts with type="function"
    
    Returns:
        Set of tool function names
    """
    available = set()
    for tool in tools:
        if tool.get("type") == "function":
            func = tool.get("function", {})
            if func.get("name"):
                available.add(func["name"])
    return available


def estimate_contents_bytes(contents: List[Dict[str, Any]]) -> int:
    """Estimate the total size of Gemini contents in bytes.
    
    This is used to check against Gemini's 100MB request size limit.
    
    Args:
        contents: List of Gemini content dicts with role and parts
        
    Returns:
        Estimated size in bytes
    """
    total_bytes = 0
    
    for content in contents:
        # Role overhead
        role = content.get("role", "")
        total_bytes += len(role) + 20  # JSON structure overhead
        
        parts = content.get("parts", [])
        for part in parts:
            if not isinstance(part, dict):
                continue
                
            # Text parts
            if "text" in part:
                text = part["text"]
                total_bytes += len(text.encode('utf-8')) if isinstance(text, str) else 0
            
            # Inline data (images, audio)
            if "inlineData" in part:
                inline_data = part["inlineData"]
                if isinstance(inline_data, dict):
                    data = inline_data.get("data", "")
                    total_bytes += len(data) if isinstance(data, str) else 0
            
            # Function calls/responses
            if "functionCall" in part:
                total_bytes += len(json.dumps(part["functionCall"]))
            if "functionResponse" in part:
                total_bytes += len(json.dumps(part["functionResponse"]))
    
    return total_bytes


def compact_contents_for_byte_limit(
    contents: List[Dict[str, Any]],
    max_bytes: int = GEMINI_MAX_REQUEST_BYTES,
    target_bytes: int = GEMINI_TARGET_REQUEST_BYTES
) -> Tuple[List[Dict[str, Any]], int]:
    """Compact Gemini contents by replacing old inline data with text placeholders.
    
    This is a fallback mechanism when Context Engineer's compaction wasn't enough
    or isn't enabled. It removes inline data from oldest messages first until
    the request size is under the target.
    
    Args:
        contents: List of Gemini content dicts
        max_bytes: Maximum bytes before compaction triggers
        target_bytes: Target bytes after compaction
        
    Returns:
        (compacted_contents, bytes_removed) tuple
    """
    current_bytes = estimate_contents_bytes(contents)
    
    if current_bytes <= max_bytes:
        return contents, 0
    
    logger.warning(
        f"[Gemini] Request size {current_bytes / (1024*1024):.1f}MB exceeds "
        f"{max_bytes / (1024*1024):.1f}MB limit. Compacting inline data..."
    )
    
    # Deep copy to avoid mutating original
    import copy
    compacted = copy.deepcopy(contents)
    
    bytes_removed = 0
    
    # Collect all inline data with their locations and sizes
    # Format: (content_idx, part_idx, size, mime_type)
    inline_data_items: List[Tuple[int, int, int, str]] = []
    
    for content_idx, content in enumerate(compacted):
        parts = content.get("parts", [])
        for part_idx, part in enumerate(parts):
            if isinstance(part, dict) and "inlineData" in part:
                inline_data = part["inlineData"]
                if isinstance(inline_data, dict):
                    data = inline_data.get("data", "")
                    size = len(data) if isinstance(data, str) else 0
                    mime_type = inline_data.get("mimeType", "unknown")
                    if size > 0:
                        inline_data_items.append((content_idx, part_idx, size, mime_type))
    
    if not inline_data_items:
        logger.warning("[Gemini] No inline data found to compact")
        return compacted, 0
    
    # Sort by content index (oldest first) - we want to remove oldest data first
    # Keep last 2 content blocks protected
    protected_indices = set(range(max(0, len(compacted) - 2), len(compacted)))
    
    # Filter to only include items from non-protected content blocks
    compactable_items = [
        item for item in inline_data_items 
        if item[0] not in protected_indices
    ]
    
    # Sort by content index (oldest first)
    compactable_items.sort(key=lambda x: x[0])
    
    # Remove inline data until we're under target
    for content_idx, part_idx, size, mime_type in compactable_items:
        if current_bytes <= target_bytes:
            break
        
        # Replace inline data with text placeholder
        part = compacted[content_idx]["parts"][part_idx]
        media_type = mime_type.split("/")[0] if "/" in mime_type else "media"
        
        placeholder = {
            "text": f"[{media_type.title()} removed: {mime_type}, {size / 1024:.0f}KB - "
                    f"compacted to reduce request size]"
        }
        compacted[content_idx]["parts"][part_idx] = placeholder
        
        bytes_removed += size
        current_bytes -= size
        
        logger.debug(
            f"[Gemini] Compacted {mime_type} ({size / 1024:.0f}KB) at content[{content_idx}]"
        )
    
    if bytes_removed > 0:
        logger.info(
            f"[Gemini] Compacted {bytes_removed / (1024*1024):.1f}MB of inline data. "
            f"New size: {current_bytes / (1024*1024):.1f}MB"
        )
    
    return compacted, bytes_removed


def prepare_messages_for_gemini(
    messages: List[Any],
    tools: List[Dict[str, Any]],
    include_critical_instruction: bool = True,
    enforce_byte_limit: bool = True,
    developer_role: Optional[str] = None,
    model: Optional[str] = None,
) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Prepare messages for Gemini API: filter unavailable tool calls and convert.
    
    This is the main entry point for both streaming and non-streaming requests.
    It combines filter_unavailable_tool_calls and convert_openai_messages_to_gemini.
    
    Also enforces Gemini's 100MB request size limit by compacting old inline data
    if necessary (fallback when Context Engineer isn't enabled or wasn't enough).
    
    Args:
        messages: List of ChatMessage objects
        tools: List of OpenAI-format tool dicts
        include_critical_instruction: Whether to prepend critical function calling instruction
        enforce_byte_limit: Whether to compact inline data if request exceeds 100MB
    
    Returns:
        (system_instruction, contents) tuple for Gemini API
    """
    # Extract available tool names
    available_tool_names = extract_available_tool_names(tools)
    
    # Filter messages to remove/convert tool calls for unavailable tools
    filtered_messages = filter_unavailable_tool_calls(messages, available_tool_names)
    
    # Convert to Gemini format
    system_instruction, contents = convert_openai_messages_to_gemini(
        filtered_messages, include_critical_instruction, developer_role, model
    )
    
    # Enforce byte limit if enabled (fallback compaction)
    if enforce_byte_limit and contents:
        contents, bytes_removed = compact_contents_for_byte_limit(contents)
        if bytes_removed > 0:
            logger.warning(
                f"[Gemini] Fallback compaction removed {bytes_removed / (1024*1024):.1f}MB. "
                "Consider enabling Context Engineer plugin for smarter compaction."
            )
    
    return system_instruction, contents


def filter_unavailable_tool_calls(
    messages: List[Any],
    available_tool_names: Set[str]
) -> List[Any]:
    """Filter out tool calls and responses for tools not in available_tool_names.
    
    When switching agents, the conversation history may contain tool calls from
    tools that are no longer available. Gemini will return UNEXPECTED_TOOL_CALL
    if it sees these in the history. This function converts them to text summaries.
    
    Args:
        messages: List of ChatMessage objects
        available_tool_names: Set of tool names currently available (can be empty)
    
    Returns:
        Filtered list of ChatMessage objects with unavailable tools converted to text
    """
    # Check if any messages have tool calls - if not, no filtering needed
    has_tool_calls = any(
        getattr(msg, 'tool_calls', None) or getattr(msg, 'role', None) == 'tool'
        for msg in messages
    )
    if not has_tool_calls:
        return messages
    
    filtered = []
    # Track tool_call_ids from unavailable tools to also filter their responses
    unavailable_call_ids: Set[str] = set()
    
    for msg in messages:
        if msg.role == "assistant" and msg.tool_calls:
            # Check if any tool calls are for unavailable tools
            available_calls = []
            unavailable_calls = []
            
            for tc in msg.tool_calls:
                func_name = tc.get("function", {}).get("name", "") if isinstance(tc, dict) else getattr(tc.function, "name", "")
                tc_id = tc.get("id", "") if isinstance(tc, dict) else getattr(tc, "id", "")
                
                if func_name in available_tool_names:
                    available_calls.append(tc)
                else:
                    unavailable_calls.append(tc)
                    unavailable_call_ids.add(tc_id)
            
            if unavailable_calls:
                # Convert unavailable tool calls to text summary
                summaries = []
                for tc in unavailable_calls:
                    func_name = tc.get("function", {}).get("name", "") if isinstance(tc, dict) else getattr(tc.function, "name", "")
                    func_args = tc.get("function", {}).get("arguments", "{}") if isinstance(tc, dict) else getattr(tc.function, "arguments", "{}")
                    summaries.append(f"[Previously called {func_name} with args: {func_args}]")
                
                logger.debug(
                    f"[Gemini] Converted {len(unavailable_calls)} unavailable tool calls to text: "
                    f"{[tc.get('function', {}).get('name') if isinstance(tc, dict) else getattr(tc.function, 'name', '') for tc in unavailable_calls]}"
                )
                
                # Create modified message
                new_content = msg.content or ""
                if summaries:
                    summary_text = "\n".join(summaries)
                    new_content = f"{new_content}\n{summary_text}" if new_content else summary_text
                
                # Create new message with only available tool calls using Pydantic's model_copy
                new_msg = msg.model_copy(update={
                    "content": new_content if new_content else None,
                    "tool_calls": available_calls if available_calls else None
                })
                filtered.append(new_msg)
            else:
                filtered.append(msg)
        
        elif msg.role == "tool":
            # Check if this is a response to an unavailable tool call
            tc_id = msg.tool_call_id
            if tc_id in unavailable_call_ids:
                # Skip this response - it's orphaned now
                logger.debug(f"[Gemini] Skipping tool response for unavailable tool (call_id: {tc_id})")
                continue
            filtered.append(msg)
        
        else:
            filtered.append(msg)
    
    return filtered


def filter_unavailable_tool_calls_dict(
    messages: List[Dict[str, Any]],
    available_tool_names: Set[str]
) -> List[Dict[str, Any]]:
    """Filter out tool calls and responses for tools not in available_tool_names.
    
    Dict-based version for batch processing where messages are dicts, not ChatMessage objects.
    
    When switching agents, the conversation history may contain tool calls from
    tools that are no longer available. Gemini will return UNEXPECTED_TOOL_CALL
    if it sees these in the history. This function converts them to text summaries.
    
    Args:
        messages: List of message dicts (OpenAI format)
        available_tool_names: Set of tool names currently available (can be empty)
    
    Returns:
        Filtered list of message dicts with unavailable tools converted to text
    """
    # Check if any messages have tool calls - if not, no filtering needed
    has_tool_calls = any(
        msg.get("tool_calls") or msg.get("role") == "tool"
        for msg in messages
    )
    if not has_tool_calls:
        return messages
    
    filtered: List[Dict[str, Any]] = []
    # Track tool_call_ids from unavailable tools to also filter their responses
    unavailable_call_ids: Set[str] = set()
    
    for msg in messages:
        role = msg.get("role")
        tool_calls = msg.get("tool_calls")
        
        if role == "assistant" and tool_calls:
            # Check if any tool calls are for unavailable tools
            available_calls = []
            unavailable_calls = []
            
            for tc in tool_calls:
                func_name = tc.get("function", {}).get("name", "")
                tc_id = tc.get("id", "")
                
                if func_name in available_tool_names:
                    available_calls.append(tc)
                else:
                    unavailable_calls.append(tc)
                    unavailable_call_ids.add(tc_id)
            
            if unavailable_calls:
                # Convert unavailable tool calls to text summary
                summaries = []
                for tc in unavailable_calls:
                    func_name = tc.get("function", {}).get("name", "")
                    func_args = tc.get("function", {}).get("arguments", "{}")
                    summaries.append(f"[Previously called {func_name} with args: {func_args}]")
                
                logger.debug(
                    f"[Gemini] Batch: Converted {len(unavailable_calls)} unavailable tool calls to text: "
                    f"{[tc.get('function', {}).get('name') for tc in unavailable_calls]}"
                )
                
                # Create modified message dict
                new_content = msg.get("content", "") or ""
                if summaries:
                    summary_text = "\n".join(summaries)
                    new_content = f"{new_content}\n{summary_text}" if new_content else summary_text
                
                # Create new message with only available tool calls
                new_msg = dict(msg)  # Shallow copy
                new_msg["content"] = new_content if new_content else None
                new_msg["tool_calls"] = available_calls if available_calls else None
                filtered.append(new_msg)
            else:
                filtered.append(msg)
        
        elif role == "tool":
            # Check if this is a response to an unavailable tool call
            tc_id = msg.get("tool_call_id", "")
            if tc_id in unavailable_call_ids:
                # Skip this response - it's orphaned now
                logger.debug(f"[Gemini] Batch: Skipping tool response for unavailable tool (call_id: {tc_id})")
                continue
            filtered.append(msg)
        
        else:
            filtered.append(msg)
    
    return filtered


def convert_openai_messages_to_gemini(
    messages: List[Any],
    include_critical_instruction: bool = True,
    developer_role: Optional[str] = None,
    model: Optional[str] = None,
) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Convert ChatMessage list to Gemini format.

    Args:
        messages: List of ChatMessage objects
        include_critical_instruction: Whether to prepend critical function calling instruction
        developer_role: the model entry's ``capabilities.developer_role``, only
            so that a value this format cannot honour is said out loud rather
            than dropped in silence (see llm/message_roles.py)
        model: the model the request goes to; another model's signatures stay home

    Returns:
        (system_instruction, contents) tuple where:
        - system_instruction: Merged system messages as single string
        - contents: List of Gemini content dicts with role and parts
    """
    system_instructions: List[str] = []
    contents: List[Dict[str, Any]] = []
    
    # Add critical instruction to prevent MALFORMED_FUNCTION_CALL
    # (Gemini sometimes generates Python code instead of JSON for function calls)
    if include_critical_instruction:
        system_instructions.append(
            "CRITICAL: When calling functions, output the function name exactly as defined. "
            "Do NOT prepend 'default_api.' or any other namespace. "
            "Always generate valid JSON for function arguments. "
            "Properly escape all special characters in JSON strings (quotes, backslashes, newlines)."
        )

    turn_start = current_turn_start(messages)
    for position, msg in enumerate(messages):
        if msg.role == "system":
            # Gemini uses systemInstruction separately - collect ALL system messages
            content = msg.content if isinstance(msg.content, str) else ""
            if content:
                system_instructions.append(content)
                logger.debug(f"Collected system instruction: {len(content)} chars")
            continue

        # A developer note: what the run tells the model at the turn it began
        # to hold. generateContent has no role for it -- it answers 400 "Role
        # 'developer' is not supported. Please use a valid role: MODEL, USER"
        # and the same for 'system' -- so it rides the lowest rung, a user turn
        # in <developer_note> tags. Hoisting it into systemInstruction instead
        # would be the one thing worse than tags: the note would read as if it
        # had held since the first turn.
        if msg.role == DEVELOPER:
            # resolve_rung for the warning as much as for the answer: this
            # format's ceiling is `user`, so a model entry claiming `developer`
            # here is a mistake, and ignoring it in silence is how a mistake
            # survives. It always answers `user`; the point is that it says so.
            rung = resolve_rung(developer_role, ceiling=USER, default=USER,
                                route="Gemini generateContent")
            text = msg.content if isinstance(msg.content, str) else msg.get_text_content()
            _note_role, note_text = developer_turn(text, rung)
            contents.append({"role": rung, "parts": [{"text": note_text}]})
            continue

        # Map roles. Only the model's own turns may become "model": a role this
        # function does not know becomes a user turn, because the one thing it
        # must never do is hand the model words as if it had said them itself.
        role = "model" if msg.role == "assistant" else "user"

        # Handle tool responses
        if msg.role == "tool":
            # Tool responses use role="tool" (per Gemini SDK docs)
            tool_name = msg.name or "unknown"
            
            result_data = function_response_body(msg.content)
            
            # Convert our error format to Gemini's expected format
            # Our format: {"error": True, "message": "..."}
            # Gemini format: {"error": "..."}
            if isinstance(result_data, dict) and result_data.get("error") is True:
                error_message = result_data.get("message", "Unknown error")
                result_data = {"error": error_message}
                logger.warning(f"[Gemini] DEPRECATED: Tool returned old error format. Converted for {tool_name}: {error_message[:100]}")
            
            # Build parts for the tool response
            # Gemini supports native multimodal in functionResponse
            parts: list[dict[str, Any]] = [{
                "functionResponse": {
                    "name": tool_name,
                    "response": result_data
                }
            }]
            
            # Add multimodal content as inlineData parts (Gemini native support!)
            if msg.multimodal_content:
                from agent_system.utils.multimodal_tool_content import encode_multimodal_item
                for item in msg.multimodal_content:
                    encoded = encode_multimodal_item(item)
                    if encoded:
                        parts.append({
                            "inlineData": {
                                "mimeType": encoded.mime_type,
                                "data": encoded.data
                            }
                        })
                        logger.debug(
                            "[Gemini] Added native multimodal content: %s (%s)",
                            encoded.type, encoded.mime_type
                        )
            
            tool_content: dict[str, Any] = {
                "role": "tool",
                "parts": parts
            }
            contents.append(tool_content)  # type: ignore[arg-type]
            continue

        # Handle assistant with tool_calls
        if msg.role == "assistant" and msg.tool_calls:
            parts = []
            # Add text if present, with the signature it came with
            text = extract_text_from_content(msg.content) if isinstance(msg.content, list) else msg.content
            if text:
                parts.append(_text_part(text, text_signature(msg, model)))
            signatures = replay_signatures(msg.tool_calls, position >= turn_start,
                                           produced_by_another_model(msg, model))

            # Add function calls with thought_signature preservation
            for idx, tc in enumerate(msg.tool_calls):
                func = tc.get("function", {})
                func_name = func.get("name", "")
                func_args = func.get("arguments", "{}")
                
                # Parse args if string
                if isinstance(func_args, str):
                    try:
                        func_args = json.loads(func_args)
                    except json.JSONDecodeError:
                        repaired = repair_json(func_args)
                        func_args = repaired if repaired is not None and isinstance(repaired, dict) else {}
                
                part = {
                    "functionCall": {
                        "name": func_name,
                        "args": func_args
                    }
                }
                
                # The signature where it came (the step's first call), the
                # dummy on the first call of a current-turn step that has none
                # (gemini_signatures.replay_signatures). The sync path behind a
                # failed batch used to send such a step unsigned: a sure 400.
                if signatures[idx]:
                    part["thoughtSignature"] = signatures[idx]
                
                parts.append(part)
            
            contents.append({"role": role, "parts": parts})
            continue

        # Regular message - handle both string and multimodal content
        if isinstance(msg.content, str):
            # Simple text message
            if msg.content:
                contents.append({
                    "role": role,
                    "parts": [_text_part(msg.content, text_signature(msg, model) if msg.role == "assistant" else None)]
                })
        elif isinstance(msg.content, list):
            # Multimodal content (text + images/etc.)
            parts = _convert_multimodal_content(msg.content)
            
            if parts:
                contents.append({
                    "role": role,
                    "parts": parts
                })

    # Merge all system instructions (first one is the main prompt, others are context additions)
    system_instruction = None
    if system_instructions:
        system_instruction = "\n\n".join(system_instructions)
        logger.debug(f"Final merged system instruction: {len(system_instruction)} chars from {len(system_instructions)} parts")

    # Merge consecutive tool responses into single content blocks.
    # Gemini requires that when a model makes multiple parallel function calls,
    # all corresponding function_responses must be in a single role="tool" content block.
    # If they're separate, Gemini returns 400 INVALID_ARGUMENT with
    # "Mismatched function_call/function_response pairs".
    contents = _merge_consecutive_tool_responses(contents)

    # Merge consecutive user messages into single content blocks.
    # Gemini does NOT allow multiple consecutive user messages (unlike OpenAI).
    # See: https://github.com/google/generative-ai-docs/issues/209
    # This can happen when auto-injected "Continue" messages accumulate in session history.
    contents = _merge_consecutive_same_role_messages(contents, "user")

    # FALLBACK: Ensure contents is never empty
    # Gemini API returns 400 "contents are required" if we send empty contents.
    # This can happen when:
    # - All messages were system messages (handled separately in systemInstruction)
    # - All user/assistant messages had empty content
    # - Context Engineer removed all user messages during compaction
    # - Message conversion filtered out all content
    if not contents:
        logger.warning(
            "[Gemini] Empty contents after conversion! "
            f"Original messages: {len(messages)}, System instruction: {system_instruction is not None}. "
            "Adding fallback user message to prevent API error."
        )
        contents.append({
            "role": "user",
            "parts": [{"text": "Continue with the task."}]
        })

    # Strip cache breakpoint sentinels (safety net, ONE central point for
    # all paths): Gemini has no inline marker field -- if a sentinel task
    # lands here (fallback routing), the marker string must never reach the
    # model. Stripping yields exactly the text without the marker.
    from agent_system.llm.cache_key import CACHE_BP_SENTINEL, strip_cache_breakpoints
    if system_instruction and CACHE_BP_SENTINEL in system_instruction:
        system_instruction = strip_cache_breakpoints(system_instruction)
    for c in contents:
        for part in c.get("parts", []):
            t = part.get("text")
            if isinstance(t, str) and CACHE_BP_SENTINEL in t:
                part["text"] = strip_cache_breakpoints(t)

    return system_instruction, contents


def _text_part(text: str, signature: Optional[str]) -> Dict[str, Any]:
    """A text part, with the thought signature the model's text came with."""
    return {"text": text, "thoughtSignature": signature} if signature else {"text": text}


def _merge_consecutive_tool_responses(
    contents: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Merge consecutive tool response content blocks into single blocks.
    
    Gemini's API requires that when a model makes multiple parallel function calls,
    all the corresponding function_responses must be in a single Content block
    with role="tool" and multiple functionResponse parts.
    
    Args:
        contents: List of Gemini content dicts
    
    Returns:
        List with consecutive tool responses merged
    """
    if not contents:
        return contents
    
    merged: List[Dict[str, Any]] = []
    i = 0
    
    while i < len(contents):
        current = contents[i]
        
        # Check if this is a tool response
        if current.get("role") == "tool":
            # Collect all consecutive tool responses
            tool_parts: List[Dict[str, Any]] = list(current.get("parts", []))
            j = i + 1
            
            while j < len(contents) and contents[j].get("role") == "tool":
                # Merge parts from consecutive tool responses
                tool_parts.extend(contents[j].get("parts", []))
                j += 1
            
            # If we merged multiple tool responses, log it
            if j > i + 1:
                logger.debug(
                    "[Gemini] Merged %d consecutive tool responses into single content block "
                    "with %d parts",
                    j - i, len(tool_parts)
                )
            
            # Add merged tool response
            merged.append({
                "role": "tool",
                "parts": tool_parts
            })
            i = j
        else:
            # Not a tool response, keep as-is
            merged.append(current)
            i += 1
    
    return merged


def _merge_consecutive_same_role_messages(
    contents: List[Dict[str, Any]],
    role: str
) -> List[Dict[str, Any]]:
    """Merge consecutive messages with the same role into single content blocks.
    
    Gemini does NOT allow multiple consecutive user messages (unlike OpenAI).
    This merges them by combining all parts from consecutive messages.
    
    Note: Parts are kept in their original order (text interleaved with images/audio).
    When merging multiple messages, their parts are concatenated in sequence.
    
    Args:
        contents: List of Gemini content dicts
        role: Role to merge (e.g., "user")
    
    Returns:
        List with consecutive same-role messages merged
    """
    if not contents:
        return contents
    
    merged: List[Dict[str, Any]] = []
    i = 0
    
    while i < len(contents):
        current = contents[i]
        
        # Check if this matches the target role
        if current.get("role") == role:
            # Collect all consecutive messages with same role
            j = i + 1
            while j < len(contents) and contents[j].get("role") == role:
                j += 1
            
            # If only one message, keep as-is (preserves interleaved text/images)
            if j == i + 1:
                merged.append(current)
                i = j
                continue
            
            # Multiple consecutive messages - merge their parts
            # Each message's parts stay in order, messages concatenated with separator
            combined_parts: List[Dict[str, Any]] = []
            
            for msg_idx in range(i, j):
                msg_parts = contents[msg_idx].get("parts", [])
                
                # Add separator between messages (as text part) if not the first
                if msg_idx > i and combined_parts:
                    # Check if last part and first new part are both text - merge them
                    last_is_text = combined_parts and "text" in combined_parts[-1]
                    first_is_text = msg_parts and "text" in msg_parts[0]
                    
                    if last_is_text and first_is_text:
                        # Merge text with separator
                        combined_parts[-1]["text"] += "\n\n" + msg_parts[0]["text"]
                        msg_parts = msg_parts[1:]  # Skip first part, already merged
                    elif last_is_text:
                        # Add separator to last text part
                        combined_parts[-1]["text"] += "\n\n"
                
                combined_parts.extend(msg_parts)
            
            logger.debug(
                "[Gemini] Merged %d consecutive '%s' messages into single content block with %d parts",
                j - i, role, len(combined_parts)
            )
            
            if combined_parts:
                merged.append({
                    "role": role,
                    "parts": combined_parts
                })
            i = j
        else:
            # Different role, keep as-is
            merged.append(current)
            i += 1
    
    return merged


def _convert_multimodal_content(content_list: List[Any]) -> List[Dict[str, Any]]:
    """Convert multimodal content (text + images) to Gemini parts format.
    
    Args:
        content_list: List of content items (dicts or Pydantic models)
    
    Returns:
        List of Gemini part dicts
    """
    parts: List[Dict[str, Any]] = []
    
    for item in content_list:
        # Handle dict format (direct JSON)
        if isinstance(item, dict):
            content_type = item.get("type")
            
            if content_type == "text":
                text_val = item.get("text", "")
                if text_val:
                    parts.append({"text": text_val})
            
            elif content_type in ("image", "image_url"):
                # Extract image data
                image_url = item.get("image_url")
                image_source = item.get("source")
                
                # Handle OpenAI format: image_url can be string or dict with "url" key
                data_url = None
                if isinstance(image_url, str):
                    data_url = image_url
                elif isinstance(image_url, dict):
                    data_url = image_url.get("url")
                
                # Handle Anthropic format: source with base64 data
                if not data_url and image_source:
                    if isinstance(image_source, dict):
                        source_type = image_source.get("type")
                        if source_type == "base64":
                            media_type = image_source.get("media_type", "image/jpeg")
                            data = image_source.get("data", "")
                            if data:
                                data_url = f"data:{media_type};base64,{data}"
                        elif source_type == "url":
                            data_url = image_source.get("url")
                
                # Convert data URL to Gemini inlineData format
                if data_url:
                    if data_url.startswith("data:"):
                        # Parse data URL: data:image/png;base64,iVBORw0KG...
                        try:
                            header, base64_data = data_url.split(",", 1)
                            mime_type = header.split(":")[1].split(";")[0]
                            parts.append({
                                "inlineData": {
                                    "mimeType": mime_type,
                                    "data": base64_data
                                }
                            })
                        except (ValueError, IndexError) as e:
                            logger.warning(f"[Gemini] Failed to parse data URL: {e}")
                    else:
                        # External URL - Gemini doesn't support external URLs directly
                        # Would need to download and convert to base64
                        logger.warning(f"[Gemini] External image URLs not yet supported: {data_url[:100]}")
            
            elif content_type == "audio":
                # Extract audio data - same format as image but with audio_url
                audio_url = item.get("audio_url")
                media_type = item.get("media_type", "audio/wav")
                
                if audio_url and audio_url.startswith("data:"):
                    try:
                        header, base64_data = audio_url.split(",", 1)
                        # Use media_type from header or fallback to provided
                        parsed_mime = header.split(":")[1].split(";")[0]
                        parts.append({
                            "inlineData": {
                                "mimeType": parsed_mime or media_type,
                                "data": base64_data
                            }
                        })
                    except (ValueError, IndexError) as e:
                        logger.warning(f"[Gemini] Failed to parse audio data URL: {e}")
                elif audio_url:
                    logger.warning(f"[Gemini] External audio URLs not supported: {audio_url[:100]}")
        
        # Handle Pydantic model objects (TextContent, ImageContent, etc.)
        elif hasattr(item, "type"):
            if item.type == "text" and hasattr(item, "text"):
                if item.text:
                    parts.append({"text": item.text})
            
            elif item.type in ("image", "image_url"):
                # Extract from Pydantic ImageContent model
                image_url = getattr(item, "image_url", None)
                image_source = getattr(item, "source", None)
                
                data_url = None
                if isinstance(image_url, str):
                    data_url = image_url
                elif isinstance(image_url, dict):
                    data_url = image_url.get("url")
                
                if not data_url and image_source:
                    if hasattr(image_source, "type"):
                        if image_source.type == "base64":
                            media_type = getattr(image_source, "media_type", "image/jpeg")
                            data = getattr(image_source, "data", "")
                            if data:
                                data_url = f"data:{media_type};base64,{data}"
                        elif image_source.type == "url":
                            data_url = getattr(image_source, "url", None)
                
                # Convert to Gemini format
                if data_url:
                    if data_url.startswith("data:"):
                        try:
                            header, base64_data = data_url.split(",", 1)
                            mime_type = header.split(":")[1].split(";")[0]
                            parts.append({
                                "inlineData": {
                                    "mimeType": mime_type,
                                    "data": base64_data
                                }
                            })
                        except (ValueError, IndexError) as e:
                            logger.warning(f"[Gemini] Failed to parse data URL from Pydantic model: {e}")
                    else:
                        logger.warning(f"[Gemini] External image URLs not yet supported: {data_url[:100]}")
            
            elif item.type == "audio":
                # Extract from Pydantic AudioContent model
                audio_url = getattr(item, "audio_url", None)
                media_type = getattr(item, "media_type", "audio/wav")
                
                if audio_url and audio_url.startswith("data:"):
                    try:
                        header, base64_data = audio_url.split(",", 1)
                        parsed_mime = header.split(":")[1].split(";")[0]
                        parts.append({
                            "inlineData": {
                                "mimeType": parsed_mime or media_type,
                                "data": base64_data
                            }
                        })
                    except (ValueError, IndexError) as e:
                        logger.warning(f"[Gemini] Failed to parse audio data URL from Pydantic model: {e}")
                elif audio_url:
                    logger.warning(f"[Gemini] External audio URLs not supported: {audio_url[:100]}")
            
            elif item.type == "text_file":
                # Extract from Pydantic TextFileContent model - convert to text
                content = getattr(item, "content", "")
                name = getattr(item, "name", None) or "file"
                if content:
                    parts.append({"text": f"[File: {name}]\n{content}"})
    
    return parts


def convert_openai_tools_to_gemini(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert OpenAI tool schema to Gemini function declarations.
    
    Uses sanitize_schema_for_gemini() to clean schemas for Gemini API compatibility.
    
    Args:
        tools: List of OpenAI tool definitions with type=function
    
    Returns:
        List of Gemini function declaration dicts
    """
    function_declarations: List[Dict[str, Any]] = []

    for tool in tools:
        if tool.get("type") != "function":
            continue

        func = tool.get("function", {})
        declaration = {
            "name": func.get("name", ""),
            "description": func.get("description", ""),
        }

        # Add parameters if present, sanitize for Gemini compatibility
        params = func.get("parameters", {})
        if params:
            declaration["parameters"] = sanitize_schema_for_gemini(params)

        function_declarations.append(declaration)

    return function_declarations


# sanitize_schema_for_gemini lives in plugins.llm_common.schema_sanitize
# (imported above): llm_openai_compat sanitizes tool schemas for Gemini
# models routed through OpenRouter with the same function.


# Backwards compatibility alias
def clean_schema_for_gemini(
    schema: Dict[str, Any],
    flatten_complex_schemas: bool = True  # Changed default to True
) -> Dict[str, Any]:
    """Remove fields that Gemini doesn't support from JSON schema.
    
    DEPRECATED: Use sanitize_schema_for_gemini() instead.
    This function is kept for backwards compatibility.
    
    Args:
        schema: JSON schema dict to clean
        flatten_complex_schemas: Ignored, always flattens (for backwards compat)
    
    Returns:
        Cleaned schema dict
    """
    return sanitize_schema_for_gemini(schema)


# =============================================================================
# Streaming Utilities: Loop Detection, Defensive Retry, Usage Extraction
# =============================================================================

# Constants for loop detection
DEFAULT_MAX_RECENT_CHUNKS = 20  # Keep last N chunks for pattern detection
DEFAULT_MIN_REPETITIONS_FOR_LOOP = 5  # Need N identical chunks to confirm loop
DEFAULT_MAX_CONSECUTIVE_THOUGHT_CHUNKS = 100  # ~200-300s of pure thinking = likely stuck


class StreamingLoopDetector:
    """Detect repetitive patterns in streaming text that indicate infinite loops.
    
    Used by Gemini clients to detect when the model gets stuck repeating the
    same text in thinking mode, which often leads to MAX_TOKENS exhaustion.
    
    Usage:
        detector = StreamingLoopDetector()
        for chunk in stream:
            if detector.check_for_loop(chunk.text):
                raise RuntimeError("Loop detected")
    """
    
    def __init__(
        self,
        max_recent_chunks: int = DEFAULT_MAX_RECENT_CHUNKS,
        min_repetitions: int = DEFAULT_MIN_REPETITIONS_FOR_LOOP,
        min_chunk_length: int = 20
    ):
        """Initialize loop detector.
        
        Args:
            max_recent_chunks: Number of recent chunks to track
            min_repetitions: Minimum repetitions to confirm loop
            min_chunk_length: Minimum chunk length to consider (avoids false positives)
        """
        self.max_recent_chunks = max_recent_chunks
        self.min_repetitions = min_repetitions
        self.min_chunk_length = min_chunk_length
        self.recent_chunks: List[str] = []
    
    def check_for_loop(self, text: str) -> Optional[Tuple[str, int]]:
        """Check if text indicates a repetitive loop pattern.
        
        Args:
            text: Text chunk to check
            
        Returns:
            Tuple of (repeated_text, count) if loop detected, None otherwise
        """
        if len(text) < self.min_chunk_length:
            return None
        
        # Normalize text for comparison
        normalized = text.strip().lower()
        self.recent_chunks.append(normalized)
        
        # Keep only last N chunks
        if len(self.recent_chunks) > self.max_recent_chunks:
            self.recent_chunks.pop(0)
        
        # Check for repetitive pattern
        if len(self.recent_chunks) >= self.min_repetitions:
            count = self.recent_chunks.count(normalized)
            if count >= self.min_repetitions:
                return (text[:80] + "..." if len(text) > 80 else text, count)
        
        return None
    
    def reset(self) -> None:
        """Reset the detector state."""
        self.recent_chunks = []


class ThinkingProgressTracker:
    """Track progress during streaming to detect infinite thinking loops.
    
    Tracks whether chunks contain "progress" (non-thought content or tool calls)
    and detects when the model is stuck producing only thought content.
    
    Usage:
        tracker = ThinkingProgressTracker()
        for chunk in stream:
            has_progress = chunk.has_tool_call or chunk.has_text_content
            if tracker.check_stuck(has_progress):
                raise RuntimeError("Stuck in thinking loop")
    """
    
    def __init__(
        self,
        max_consecutive_no_progress: int = DEFAULT_MAX_CONSECUTIVE_THOUGHT_CHUNKS
    ):
        """Initialize progress tracker.
        
        Args:
            max_consecutive_no_progress: Max chunks without progress before stuck
        """
        self.max_consecutive = max_consecutive_no_progress
        self.consecutive_no_progress = 0
    
    def check_stuck(self, has_progress: bool, has_finish_reason: bool = False) -> bool:
        """Check if stream is stuck without progress.
        
        Args:
            has_progress: Whether this chunk had meaningful progress
            has_finish_reason: Whether this chunk had a finish_reason
            
        Returns:
            True if stuck (exceeded max consecutive no-progress chunks)
        """
        if has_progress or has_finish_reason:
            self.consecutive_no_progress = 0
            return False
        
        self.consecutive_no_progress += 1
        return self.consecutive_no_progress >= self.max_consecutive
    
    def reset(self) -> None:
        """Reset the tracker state."""
        self.consecutive_no_progress = 0


# Gemini's finish reasons for an answer its safety filters stopped -- what OpenRouter
# reports as finish_reason "content_filter" for the same model.
_FILTER_FINISH_REASONS = frozenset({
    "SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "IMAGE_SAFETY"})


def content_filter_reason(response: Any) -> Optional[str]:
    """Why Gemini's filters stopped this response (a chunk or a whole answer), or None.

    The finish reason with the categories it blocked, or the prompt's block reason
    (``promptFeedback``: the prompt was refused before any candidate). The agent loop
    puts it into the content-filter error (plugins/llm_common/refusal.py). The REST shape, or the
    SDK's response object, which dumps to it.
    """
    if hasattr(response, "model_dump"):
        response = response.model_dump(mode="json", by_alias=True, exclude_none=True)
    if not isinstance(response, dict):
        return None
    candidates = response.get("candidates") or []
    candidate = candidates[0] if candidates and isinstance(candidates[0], dict) else {}
    finish = candidate.get("finishReason")
    if finish in _FILTER_FINISH_REASONS:
        blocked = ", ".join(str(rating.get("category")) for rating in candidate.get("safetyRatings") or []
                            if isinstance(rating, dict) and rating.get("blocked"))
        return refusal_reason(finish, candidate.get("finishMessage"), blocked)
    feedback = response.get("promptFeedback") or {}
    if isinstance(feedback, dict) and feedback.get("blockReason"):
        return refusal_reason(f"prompt {feedback['blockReason']}", feedback.get("blockReasonMessage"))
    return None


def extract_usage_from_metadata(usage_metadata: Any) -> Dict[str, Any]:
    """Gemini's usage metadata (SDK object, or a REST dict in either key style) in the
    OpenAI shape the core prices and reports.

    Gemini counts the thinking apart from the answer (``thoughtsTokenCount``) and bills it
    as output; ``completion_tokens`` is both, as on every other route, and the thinking is
    also given as ``completion_tokens_details.reasoning_tokens``. Leaving it out priced a
    thinking model's calls at the answer alone.
    """
    if not usage_metadata:
        return {}
    is_dict = isinstance(usage_metadata, dict)
    if not is_dict and not hasattr(usage_metadata, "prompt_token_count"):
        return {}

    def count(snake: str, camel: str) -> int:
        if is_dict:
            value = usage_metadata.get(snake, usage_metadata.get(camel))
        else:
            value = getattr(usage_metadata, snake, None)
        return value if isinstance(value, int) else 0  # None when unreported

    thoughts = count("thoughts_token_count", "thoughtsTokenCount")
    usage: Dict[str, Any] = {
        "prompt_tokens": count("prompt_token_count", "promptTokenCount"),
        "completion_tokens": count("candidates_token_count", "candidatesTokenCount") + thoughts,
        "total_tokens": count("total_token_count", "totalTokenCount"),
    }
    cached_tokens = count("cached_content_token_count", "cachedContentTokenCount")
    if cached_tokens > 0:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    if thoughts > 0:
        usage["completion_tokens_details"] = {"reasoning_tokens": thoughts}
    return usage


def adjust_thinking_for_retry(
    attempt: int,
    thinking_budget: Optional[int],
    thinking_level: Optional[str],
) -> tuple[Optional[int], Optional[str]]:
    """Adjust thinking parameters for retry attempts to avoid token exhaustion.
    
    Strategy:
    - thinking_level: Reduce to "low" on retry, or keep "minimal" if already set
    - thinking_budget: Halve on each retry attempt
    
    Args:
        attempt: Current retry attempt (0 = first try)
        thinking_budget: Original thinking budget (Gemini 2.5)
        thinking_level: Original thinking level (Gemini 3)
        
    Returns:
        Tuple of (adjusted_thinking_budget, adjusted_thinking_level)
    """
    if attempt == 0:
        # First attempt - use original values
        return thinking_budget, thinking_level
    
    # Adjust thinking_level for Gemini 3
    adjusted_level = thinking_level
    if thinking_level is not None:
        # Reduce to "low" unless already at (or below) the floor: "minimal",
        # or "none" (clamped to minimal by build_thinking_config) — raising
        # a none-model to "low" on retry would INCREASE thinking.
        if thinking_level.lower() not in ("minimal", "none"):
            adjusted_level = "low"
    
    # Adjust thinking_budget for Gemini 2.5
    adjusted_budget = thinking_budget
    if thinking_budget is not None and thinking_budget > 0:
        # Halve on each retry attempt
        adjusted_budget = thinking_budget // (2 ** attempt)
        # If budget falls below 512, disable thinking entirely (set to 0)
        # Below 512 tokens, thinking is not meaningful enough
        if adjusted_budget < 512:
            adjusted_budget = 0
    
    return adjusted_budget, adjusted_level


def response_format_fields(response_format: Any) -> Dict[str, Any]:
    """The generationConfig fields of a structured answer, as the REST API names them.

    ``responseMimeType`` alone is JSON mode; with ``responseJsonSchema`` the answer is held to
    the schema. That field takes JSON Schema as it is -- NOT the OpenAPI subset of the older
    ``responseSchema`` and the function declarations, so the caller's schema goes unsanitised
    (sanitize_schema_for_gemini would drop what the caller's validation still checks).
    The SDK client maps the same two to its snake_case config attributes.
    """
    from agent_system.llm.structured_output import JSON_SCHEMA

    fields: Dict[str, Any] = {"responseMimeType": "application/json"}
    if response_format.type == JSON_SCHEMA:
        fields["responseJsonSchema"] = response_format.schema
    return fields


def build_thinking_config(
    include_thoughts: Optional[bool],
    thinking_budget: Optional[int],
    thinking_level: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Build thinking config for Gemini API requests.
    
    Centralizes thinking configuration logic for all Gemini clients.
    
    IMPORTANT: Gemini 3 models ALWAYS think - thinking cannot be disabled!
    - include_thoughts: Controls whether thoughts are RETURNED in response
    - thinking_budget: Token budget for thinking (Gemini 2.5 only: 1-24576).
      0 is sent EXPLICITLY (disables thinking on 2.5 models) — the retry
      reducer relies on this; silently dropping 0 re-enabled the Google
      default budget instead.
    - thinking_level: Thinking level (Gemini 3 only: minimal, low, medium, high).
      The config Literal also allows OpenRouter-effort values (xhigh, max);
      those are clamped to "high" here instead of reaching the API as an
      unknown enum value.

    Only sends parameters that are explicitly configured - if not set, uses Google defaults.

    Returns:
        Dict with thinkingConfig for HTTP API, or None if no config needed
    """
    # Only set thinking_config if we have explicit settings
    if include_thoughts is None and thinking_budget is None and thinking_level is None:
        return None

    thinking_config: Dict[str, Any] = {}

    # include_thoughts: whether to return thoughts in response (model still thinks!)
    if include_thoughts is not None:
        thinking_config["includeThoughts"] = include_thoughts

    # thinking_budget: token budget for Gemini 2.5 models (don't set = use
    # default 8192; 0 = disable thinking; negative values are invalid → drop)
    if thinking_budget is not None and thinking_budget >= 0:
        thinking_config["thinkingBudget"] = thinking_budget

    # thinking_level: for Gemini 3 models (minimal, low, medium, high)
    # Keep lowercase - the HTTP client upper-cases it for the REST enum
    if thinking_level is not None:
        level = thinking_level.lower()
        if level not in ("minimal", "low", "medium", "high"):
            # Clamp foreign effort values to the nearest Gemini level:
            # "none" (disable) → minimal (Gemini 3 always thinks),
            # xhigh/max/anything above → high.
            clamped = "minimal" if level == "none" else "high"
            logger.debug(
                "thinking_level=%s not supported by Gemini — clamped to '%s'",
                thinking_level, clamped,
            )
            level = clamped
        thinking_config["thinkingLevel"] = level

    return thinking_config if thinking_config else None


def apply_retry_thinking_config(
    payload: Dict[str, Any],
    thinking_config: Optional[Dict[str, Any]],
) -> None:
    """Write a retry-reduced thinkingConfig into an HTTP-API payload.

    ALWAYS replaces the first attempt's thinkingConfig — keeping it when the
    reduction resolves to None silently undid the whole retry reduction.
    Upper-cases thinkingLevel for the REST enum (LOW, HIGH, ...).
    Shared by the streaming and non-streaming retry loops in GeminiClient;
    the two hand-rolled copies of this block had already diverged once.
    """
    gen_cfg = payload.get("generationConfig")
    if not isinstance(gen_cfg, dict):
        gen_cfg = {}
        payload["generationConfig"] = gen_cfg
    if thinking_config:
        if "thinkingLevel" in thinking_config:
            level = thinking_config["thinkingLevel"]
            thinking_config["thinkingLevel"] = level.upper()
        gen_cfg["thinkingConfig"] = thinking_config
    else:
        gen_cfg.pop("thinkingConfig", None)



class RequestEnd:
    """One post_llm_response per request, whatever ends it.

    The message debugger, the otel chat span and the cost readers see only what
    reaches post_llm_response. ``start`` sends pre_llm_request; ``report`` sends
    the end (an answer, or a refusal after the retries); ``fail`` is the outer
    guard's: it reports an end nothing has reported yet -- a cancel mid-request
    or during a retry wait, a stream the caller abandoned, an unexpected
    exception -- with the usage seen so far. A request never sent reports nothing.
    """

    def __init__(self, client: Any, provider: str, is_streaming: bool) -> None:
        self.client = client
        self.provider = provider
        self.is_streaming = is_streaming
        self.url = ""
        self.usage: Optional[Dict[str, Any]] = None
        self.ended = False
        self._started_at: Optional[float] = None

    def _info(self) -> Dict[str, Any]:
        return {"provider": self.provider, "model": self.client.model, "url": self.url,
                "is_streaming": self.is_streaming, "timestamp_ms": time.time() * 1000}

    async def start(self, url: str, payload: Any) -> None:
        self.url = url
        self._started_at = time.time()
        await self.client._notify_pre_request({**self._info(), "payload": payload})

    async def report(self, **info: Any) -> None:
        self.ended = True  # before the await: a cancel landing in the hook must not report twice
        duration_ms = (time.time() - self._started_at) * 1000 if self._started_at else None
        await self.client._notify_post_response({**self._info(), "duration_ms": duration_ms, **info})

    async def fail(self, error: BaseException) -> None:
        if self._started_at is not None and not self.ended:
            await self.report(error=ending_error(error), usage=self.usage)


def _status_of(error: BaseException) -> Optional[int]:
    """The HTTP status an error carries: httpx's response, or the SDK's ``code``."""
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code
    sdk_errors = sys.modules.get("google.genai.errors")
    if sdk_errors is not None and isinstance(error, sdk_errors.APIError):
        return error.code if isinstance(error.code, int) else None
    return None


def is_refusal(error: BaseException) -> bool:
    """A 4xx that another try of the same request will not change (not 408 or 429),
    or a network failure no other attempt changes (a certificate that failed verification).

    Retried, a dead key or a missing model cost three more requests and 7 s
    before the fallback and the block of the model could happen.
    """
    if is_permanent_network_error(error):
        return True
    status = _status_of(error)
    if "too many states" in str(error).lower():
        return False  # Gemini's sporadic schema 400: a retry does help
    return status is not None and 400 <= status < 500 and status not in (408, 429)


def raise_after_retries(error: Exception, provider: str, model: str, message: str) -> None:
    """Raise what a request that failed after its retries raises.

    The agent server falls back to the next profile only on these: a 5xx as
    LLMServerError, any other refusal as httpx.HTTPStatusError (its status
    decides whether the model is blocked), no answer at all -- timeout, stall,
    dropped connection -- as LLMConnectionError. The SDK's own errors carry the
    status as ``code``. Anything else becomes ``Exception(message)``.
    """
    from agent_system.llm.models import LLMConnectionError, LLMServerError

    status = _status_of(error)
    if status is not None:
        if status >= 500:
            raise LLMServerError(str(error), provider=provider, model=model,
                                 status_code=status) from error
        if isinstance(error, httpx.HTTPStatusError):
            raise error
        request = httpx.Request("POST", f"https://{provider}.invalid/{model}")
        raise httpx.HTTPStatusError(str(error), request=request,
                                    response=httpx.Response(status, request=request)) from error
    aiohttp = sys.modules.get("aiohttp")
    if isinstance(error, (*NETWORK_ERRORS, TimeoutError)) or (
            aiohttp is not None and isinstance(error, aiohttp.ClientError)):
        raise LLMConnectionError(f"{type(error).__name__}: {error}",
                                 provider=provider, model=model) from error
    raise Exception(message) from error
