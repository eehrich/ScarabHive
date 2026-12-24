"""The SDK client's conversions: messages, tools and the generation config in the SDK's types."""

from __future__ import annotations

import base64
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from agent_system.llm.models import ChatMessage
from agent_system.llm.structured_output import ResponseFormat

from .gemini_request_size import compact_contents_for_byte_limit
from .gemini_sdk_common import types
from .gemini_signatures import signature_bytes
from .gemini_thinking import build_thinking_config, response_format_fields
from .gemini_tool_filter import extract_available_tool_names, filter_unavailable_tool_calls
from .gemini_utils import convert_openai_messages_to_gemini, convert_openai_tools_to_gemini

if TYPE_CHECKING:
    from .gemini_sdk_client import GeminiSDKClient

logger = logging.getLogger(__name__)


def sdk_part(part: Dict[str, Any]) -> "types.Part":
    """A part of the REST shape in the SDK's type."""
    signed = {"thought_signature": signature_bytes(part["thoughtSignature"])} if part.get("thoughtSignature") else {}
    if "functionCall" in part:
        return types.Part(function_call=types.FunctionCall(**part["functionCall"]), **signed)
    if "functionResponse" in part:
        return types.Part.from_function_response(**part["functionResponse"])
    if "inlineData" in part:
        media = part["inlineData"]
        return types.Part(inline_data=types.Blob(mime_type=media["mimeType"], data=base64.b64decode(media["data"])))
    return types.Part(text=part["text"], **signed)


def sdk_contents(contents: List[Dict[str, Any]]) -> "List[types.Content]":
    """Contents of the REST shape in the SDK's types, without empty text parts, which Gemini refuses."""
    converted = []
    for content in contents:
        if parts := [sdk_part(part) for part in content["parts"] if part.get("text", True)]:
            converted.append(types.Content(role=content["role"], parts=parts))
    return converted


class GeminiSDKConvertMixin:
    """Messages, tools and config in the SDK's types."""

    def batch_request(self: "GeminiSDKClient", messages: List[ChatMessage],
                      tools: List[Dict]) -> "tuple[List[types.Content], types.GenerateContentConfig]":
        """``(contents, config)`` of the request, for a batch job."""
        system_instruction, contents, sdk_tools = self._convert_to_sdk(messages, tools)
        thinking = self.extra_params.get("thinking_budget"), self.extra_params.get("thinking_level")
        return contents, self._build_generation_config(system_instruction, sdk_tools, thinking)

    def _convert_to_sdk(self: "GeminiSDKClient", messages: List[ChatMessage], tools: List[Dict]
                        ) -> "tuple[Optional[str], List[types.Content], Optional[types.Tool]]":
        """``(system instruction, contents, tools)``."""
        # A call in the history whose tool the request does not offer ends in UNEXPECTED_TOOL_CALL.
        messages = filter_unavailable_tool_calls(messages, extract_available_tool_names(tools))
        system_instruction, contents = self._convert_messages_to_sdk(messages)
        return system_instruction, contents, self._convert_tools_to_sdk(tools)

    def _convert_messages_to_sdk(
        self: "GeminiSDKClient", messages: List[ChatMessage]
    ) -> "tuple[Optional[str], List[types.Content]]":
        """``(system instruction, contents)``, cut to Gemini's request limit where it has to be."""
        system_instruction, contents = convert_openai_messages_to_gemini(
            messages, developer_role=getattr(self.capabilities, "developer_role", None), model=self.model)
        contents, removed = compact_contents_for_byte_limit(contents)
        if removed > 0:
            logger.warning("[GeminiSDK] The request was over Gemini's size limit: %.1f MB of media left out",
                           removed / (1024 * 1024))
        return system_instruction, sdk_contents(contents)

    def _convert_tools_to_sdk(self: "GeminiSDKClient", tools: List[Dict]) -> "Optional[types.Tool]":
        declarations = convert_openai_tools_to_gemini(tools)
        return types.Tool(function_declarations=declarations) if declarations else None

    def _build_generation_config(
        self: "GeminiSDKClient",
        system_instruction: Optional[str],
        sdk_tools: "Optional[types.Tool]",
        thinking: tuple[Optional[int], Optional[str]],
        force_call: bool = False,
        response_format: Optional[ResponseFormat] = None,
    ) -> "types.GenerateContentConfig":
        """*thinking* is ``(budget, level)``; *force_call* makes the model call a function (mode ANY)."""
        # Sampling only when the entry sets it (None is not sent): Google ignores it since
        # Gemini 3.6 Flash, and upcoming models answer it with a 400.
        config = types.GenerateContentConfig(
            temperature=self.extra_params.get("temperature"),
            max_output_tokens=self.extra_params.get("max_tokens"),
            system_instruction=system_instruction or None,
            # The loop runs the tools. Left on, the SDK also copies the history with every chunk.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        if sdk_tools:
            config.tools = [sdk_tools]
            if force_call:
                config.tool_config = types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(mode="ANY"))
        budget, level = thinking
        if thinking_config := build_thinking_config(self.extra_params.get("include_thoughts"), budget, level):
            config.thinking_config = types.ThinkingConfig(**thinking_config)
        if self.safety_settings:
            config.safety_settings = [types.SafetySetting(category=category, threshold=threshold)
                                      for category, threshold in self.safety_settings.items()]
        if response_format is not None:
            fields = response_format_fields(response_format)
            config.response_mime_type = fields["responseMimeType"]
            config.response_json_schema = fields.get("responseJsonSchema")
        return config
