"""The SDK client's conversions: messages and tools into the SDK's types, the generation config,
the usage of a response, and the contents as the debugger shows them."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from agent_system.llm.models import (
    ChatMessage,
)
from agent_system.llm.structured_output import ResponseFormat

from .gemini_request_size import compact_contents_for_byte_limit
from .gemini_sdk_common import _LazyModule
from .gemini_signatures import signature_bytes
from .gemini_stream import (
    extract_usage_from_metadata,
)
from .gemini_thinking import (
    build_thinking_config,
    response_format_fields,
)
from .gemini_utils import convert_openai_messages_to_gemini, convert_openai_tools_to_gemini

if TYPE_CHECKING:
    from .gemini_sdk_client import GeminiSDKClient

# one logger for the SDK client, as before the split
logger = logging.getLogger("plugins.llm_gemini.gemini_sdk_client")


#: google.genai.types, imported on first use (gemini_sdk_common._LazyModule).
types = _LazyModule("google.genai.types")

class GeminiSDKConvertMixin:
    """Messages, tools, config and usage in the SDK's types."""

    def _convert_messages_to_sdk(
        self: "GeminiSDKClient", messages: List[ChatMessage]
    ) -> tuple[Optional[str], List[types.Content]]:
        """Convert ChatMessage list to SDK Content format.
        
        Uses shared conversion logic, then wraps in SDK types.
        Also enforces Gemini's 100MB request size limit as fallback.
        
        Returns:
            (system_instruction, contents_list)
        """
        # Debug: log input messages
        # Use shared conversion utility to get plain dicts
        system_instruction, dict_contents = convert_openai_messages_to_gemini(
            messages, developer_role=getattr(self.capabilities, 'developer_role', None),
            model=getattr(self, "model", None))
        
        # Apply byte-limit compaction as fallback (in case Context Engineer wasn't enough)
        dict_contents, bytes_removed = compact_contents_for_byte_limit(dict_contents)
        if bytes_removed > 0:
            logger.warning(
                f"[GeminiSDK] Fallback compaction removed {bytes_removed / (1024*1024):.1f}MB. "
                "Consider enabling Context Engineer plugin for smarter compaction."
            )
        
        # Convert dicts to SDK Content objects
        sdk_contents: List[types.Content] = []
        for content in dict_contents:
            role = content["role"]
            parts_list = content["parts"]
            
            # Convert each part to SDK Part
            sdk_parts = []
            for part_dict in parts_list:
                if "text" in part_dict:
                    text_val = part_dict["text"]
                    # Skip empty or None text parts - they cause 400 INVALID_ARGUMENT
                    if text_val is None or text_val == "":
                        logger.debug("[GeminiSDK] Skipping empty text part")
                        continue
                    text_sig = part_dict.get("thoughtSignature")
                    sdk_parts.append(types.Part(text=text_val, thought_signature=signature_bytes(text_sig))
                                     if text_sig else types.Part(text=text_val))
                
                elif "functionCall" in part_dict:
                    fc = part_dict["functionCall"]
                    # The dict converter decided which part carries what
                    # (gemini_signatures.replay_signatures): the step's own
                    # signature on its first call, the dummy only on the first
                    # call of a current-turn step without one. A dummy on every
                    # unsigned call, history included, is not the documented shape.
                    thought_sig = part_dict.get("thoughtSignature")
                    function_call = types.FunctionCall(name=fc["name"], args=fc["args"])
                    sdk_parts.append(types.Part(function_call=function_call,
                                                thought_signature=signature_bytes(thought_sig))
                                     if thought_sig else types.Part(function_call=function_call))
                
                elif "functionResponse" in part_dict:
                    fr = part_dict["functionResponse"]
                    sdk_parts.append(types.Part.from_function_response(
                        name=fr["name"],
                        response=fr["response"]
                    ))
                
                elif "inlineData" in part_dict:
                    inline = part_dict["inlineData"]
                    # Decode base64 string to bytes for SDK
                    import base64
                    data_bytes = base64.b64decode(inline["data"])
                    sdk_parts.append(types.Part(
                        inline_data=types.Blob(
                            mime_type=inline["mimeType"],
                            data=data_bytes
                        )
                    ))
            
            if sdk_parts:
                sdk_contents.append(types.Content(role=role, parts=sdk_parts))
        
        return system_instruction, sdk_contents

    def _convert_tools_to_sdk(self: "GeminiSDKClient", tools: List[Dict]) -> Optional[types.Tool]:
        """Convert OpenAI tool schema to SDK Tool format.
        
        Uses shared conversion logic (which includes schema sanitization),
        then wraps in SDK types.
        """
        # Use shared conversion utility (already sanitizes schemas)
        function_declarations_dicts = convert_openai_tools_to_gemini(tools)
        
        if not function_declarations_dicts:
            return None
        
        # Wrap in SDK types.Tool
        return types.Tool(function_declarations=function_declarations_dicts)

    def _build_generation_config(
        self: "GeminiSDKClient", 
        system_instruction: Optional[str],
        sdk_tools: Optional[types.Tool],
        force_any_mode: bool = False,
        retry_thinking_budget: Optional[int] = None,
        retry_thinking_level: Optional[str] = None,
        response_format: Optional[ResponseFormat] = None,
    ) -> types.GenerateContentConfig:
        """Build generation config with all parameters.
        
        Args:
            system_instruction: Optional system instruction
            sdk_tools: Optional SDK tool definitions
            force_any_mode: Force function calling mode=ANY (for retries)
            retry_thinking_budget: Override thinking budget for retry (Gemini 2.5)
            retry_thinking_level: Override thinking level for retry (Gemini 3)
        """
        # Sampling only when the entry sets it (None is not sent): Google ignores it since
        # Gemini 3.6 Flash, and upcoming models answer it with a 400.
        config = types.GenerateContentConfig(temperature=self.extra_params.get("temperature"))
        
        # Set max output tokens if specified
        max_tokens = self.extra_params.get("max_tokens")
        if max_tokens is not None:
            config.max_output_tokens = max_tokens
            logger.debug(f"[GeminiSDK] max_output_tokens set to {max_tokens}")
        
        # Add tools if present
        if sdk_tools:
            config.tools = [sdk_tools]
            # Configure function calling behavior
            if force_any_mode:
                # Force function calling (for retry after MALFORMED_FUNCTION_CALL)
                config.tool_config = types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(mode="ANY")
                )
            else:
                # Normal mode: disable automatic function calling - we handle it ourselves
                config.automatic_function_calling = types.AutomaticFunctionCallingConfig(
                    disable=True
                )
        
        # Add system instruction if present
        if system_instruction:
            config.system_instruction = system_instruction
            logger.debug(f"[GeminiSDK] System instruction set: {len(system_instruction)} chars")
        
        # Configure thinking parameters
        # Use retry overrides if provided, otherwise use original values
        thinking_budget = retry_thinking_budget if retry_thinking_budget is not None else self.extra_params.get("thinking_budget")
        thinking_level = retry_thinking_level if retry_thinking_level is not None else self.extra_params.get("thinking_level")
        
        thinking_config = build_thinking_config(
            include_thoughts=self.extra_params.get("include_thoughts"),
            thinking_budget=thinking_budget,
            thinking_level=thinking_level,
        )
        if thinking_config:
            # Convert HTTP API format to SDK format
            sdk_thinking_kwargs = {}
            if "includeThoughts" in thinking_config:
                sdk_thinking_kwargs["include_thoughts"] = thinking_config["includeThoughts"]
            if "thinkingBudget" in thinking_config:
                sdk_thinking_kwargs["thinking_budget"] = thinking_config["thinkingBudget"]
            if "thinkingLevel" in thinking_config:
                # SDK expects lowercase values ("low", "medium", "high", "minimal")
                sdk_thinking_kwargs["thinking_level"] = thinking_config["thinkingLevel"]
            config.thinking_config = types.ThinkingConfig(**sdk_thinking_kwargs)
        
        # Add safety settings if configured
        if self.safety_settings:
            config.safety_settings = [
                types.SafetySetting(
                    category=category,
                    threshold=threshold,
                )
                for category, threshold in self.safety_settings.items()
            ]
            logger.debug(f"[GeminiSDK] Safety settings: {len(self.safety_settings)} categories configured")

        if response_format is not None:
            fields = response_format_fields(response_format)
            config.response_mime_type = fields["responseMimeType"]
            if "responseJsonSchema" in fields:
                config.response_json_schema = fields["responseJsonSchema"]

        return config

    def _extract_usage(self: "GeminiSDKClient", usage_metadata) -> Dict[str, Any]:
        """Extract usage info in OpenAI-compatible format.
        
        Delegates to shared utility function.
        """
        return extract_usage_from_metadata(usage_metadata)

    def _dump_contents_for_debug(self: "GeminiSDKClient",
                                 contents: List[types.Content], max_text_len: int = 200) -> str:
        """Dump SDK contents to a JSON-like string for debugging 400 errors.
        
        Args:
            contents: List of SDK Content objects
            max_text_len: Max length for text fields (truncate longer)
            
        Returns:
            JSON string representation of contents
        """
        import json
        
        def part_to_dict(part: types.Part) -> dict:
            """Convert a Part to a debug dict."""
            result = {}
            
            if hasattr(part, 'text') and part.text is not None:
                text = part.text
                if len(text) > max_text_len:
                    result["text"] = f"{text[:max_text_len]}... ({len(text)} chars)"
                else:
                    result["text"] = text
            
            if hasattr(part, 'function_call') and part.function_call:
                fc = part.function_call
                result["function_call"] = {
                    "name": fc.name,
                    "args": dict(fc.args) if fc.args else {}
                }
            
            if hasattr(part, 'function_response') and part.function_response:
                fr = part.function_response
                resp = fr.response if hasattr(fr, 'response') else None
                result["function_response"] = {
                    "name": fr.name if hasattr(fr, 'name') else None,
                    "response_type": type(resp).__name__ if resp else None,
                    "response_len": len(str(resp)) if resp else 0
                }
            
            if hasattr(part, 'inline_data') and part.inline_data:
                inline = part.inline_data
                result["inline_data"] = {
                    "mime_type": inline.mime_type,
                    "data_len": len(inline.data) if inline.data else 0
                }
            
            if hasattr(part, 'thought_signature') and part.thought_signature:
                ts = part.thought_signature
                result["thought_signature"] = f"bytes({len(ts)})" if isinstance(ts, bytes) else str(ts)[:50]
            
            # Check for empty part (no fields set)
            if not result:
                result["_empty_part"] = True
            
            return result
        
        contents_list = []
        for content in contents:
            parts_list = []
            if content.parts:
                for p in content.parts:
                    parts_list.append(part_to_dict(p))
            
            contents_list.append({
                "role": content.role,
                "parts": parts_list,
                "parts_count": len(parts_list)
            })
        
        return json.dumps(contents_list, indent=2, default=str)
