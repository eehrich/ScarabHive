"""A request of the REST shape in the types of Google's SDK."""
from __future__ import annotations

import base64
from typing import Any

from .gemini_sdk_common import types
from .gemini_signatures import signature_bytes


def sdk_request(body: dict[str, Any]) -> "tuple[list[types.Content], types.GenerateContentConfig]":
    """``(contents, config)`` of the request *body*."""
    config = types.GenerateContentConfig(
        **body["generationConfig"],
        # The agent loop runs the tools. Left on, the SDK also copies the history with every chunk.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
    if "systemInstruction" in body:
        config.system_instruction = body["systemInstruction"]["parts"][0]["text"]
    if "tools" in body:
        config.tools = [types.Tool(**tool) for tool in body["tools"]]
    if "toolConfig" in body:
        config.tool_config = types.ToolConfig(**body["toolConfig"])
    if "safetySettings" in body:
        config.safety_settings = [types.SafetySetting(**setting) for setting in body["safetySettings"]]
    return [types.Content(role=content["role"], parts=[_part(part) for part in content["parts"]])
            for content in body["contents"]], config


def _part(part: dict[str, Any]) -> "types.Part":
    signed = {"thought_signature": signature_bytes(part["thoughtSignature"])} if part.get("thoughtSignature") else {}
    if "functionCall" in part:
        return types.Part(function_call=types.FunctionCall(**part["functionCall"]), **signed)
    if "functionResponse" in part:
        return types.Part.from_function_response(**part["functionResponse"])
    if "inlineData" in part:
        media = part["inlineData"]
        return types.Part(inline_data=types.Blob(mime_type=media["mimeType"], data=base64.b64decode(media["data"])))
    return types.Part(text=part["text"], **signed)
