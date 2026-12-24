"""Shared utilities for Gemini API conversion.

Provides common conversion logic used by both GeminiClient (HTTP-based),
GeminiSDKClient (SDK-based), and GeminiBatchClient to convert OpenAI format 
to Gemini format.

Layout: this module converts messages and tools (``prepare_messages_for_gemini`` is the
whole way: filter, convert, compact); ``gemini_tool_filter`` drops tool calls the request
does not offer, ``gemini_request_size`` keeps a request under Gemini's size limit,
``gemini_stream``, ``gemini_thinking`` and ``gemini_request_end`` serve the clients.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from agent_system.llm.message_roles import DEVELOPER, USER, developer_turn, resolve_rung
from agent_system.llm.models import content_as_text, leave_out, read_part
from agent_system.llm.token_utils import extract_text_from_content
from agent_system.utils.json_utils import json_problem, repair_json
from agent_system.utils.multimodal_media import MediaLimits, MultimodalError, encode_media, fit_part
from agent_system.utils.reasoning_artifacts import produced_by_another_model
from plugins.llm_common.schema_sanitize import sanitize_schema_for_gemini
from plugins.llm_gemini.gemini_signatures import (
    current_turn_start,
    replay_signatures,
    text_signature,
)

from .gemini_request_size import compact_contents_for_byte_limit
from .gemini_tool_filter import extract_available_tool_names, filter_unavailable_tool_calls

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
        except (ValueError, RecursionError):
            return {"result": content}
        if json_problem(data):  # Python reads it (NaN), the request cannot carry it
            return {"result": content}
    elif isinstance(content, list):
        data = content_as_text(content)
    else:
        data = content
    return data if isinstance(data, dict) else {"result": data}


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
            content = msg.get_text_content()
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
            not_shown = []
            for item in msg.multimodal_content or []:
                encoded = encode_media(item, GEMINI_MEDIA)
                if isinstance(encoded, MultimodalError):
                    not_shown.append(encoded.as_text())
                    continue
                parts.append({"inlineData": {"mimeType": encoded.mime_type, "data": encoded.data}})
            if not_shown:
                # In the response itself: a free-form object, so no model can refuse the note.
                parts[0]["functionResponse"]["response"] = {**result_data, "media_not_shown": not_shown}
            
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


#: The type of data that came without one.
_DEFAULT_MIME = {"image": "image/jpeg", "audio": "audio/wav", "video": "video/mp4"}
#: What Gemini documents beyond the common formats: these go as they are, others are converted.
GEMINI_MEDIA = MediaLimits(audio_formats=frozenset({"wav", "mp3", "aiff", "aac", "ogg", "flac"}),
                           image_types=frozenset({"image/heic", "image/heif"}))


def _convert_multimodal_content(content_list: List[Any]) -> List[Dict[str, Any]]:
    """The parts of a message -- models, dicts or strings -- as Gemini parts; a note for what cannot be sent."""
    parts: List[Dict[str, Any]] = []
    for item in content_list:
        given = read_part(item)
        part, problem = fit_part(given, GEMINI_MEDIA) if given.data else (given, None)
        if part is None:
            parts.append({"text": leave_out(given, problem or "")})
            continue
        mime = part.mime or _DEFAULT_MIME.get(part.kind)
        if part.kind in ("text", "text_file"):
            if part.as_text():  # Gemini refuses a part without text
                parts.append({"text": part.as_text()})
        elif part.data and mime:
            parts.append({"inlineData": {"mimeType": mime, "data": part.data}})
        else:
            parts.append({"text": leave_out(part, "Gemini takes the data, not an address" if part.url
                                            else "it holds no data of a known type")})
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
