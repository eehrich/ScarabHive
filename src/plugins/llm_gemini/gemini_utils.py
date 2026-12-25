"""The history and the tools of a request as ``generateContent`` takes them.

:func:`prepare_messages_for_gemini` is the whole way of a history: calls of tools that are not offered told as text
(``gemini_tool_filter``), converted, kept under the size limit (``gemini_request_size``).
"""
from __future__ import annotations

import json
import logging
from typing import Any, Optional

from agent_system.llm.cache_key import strip_cache_breakpoints
from agent_system.llm.message_roles import DEVELOPER, USER, developer_turn, resolve_rung
from agent_system.llm.models import content_as_text, leave_out, read_part
from agent_system.llm.token_utils import extract_text_from_content
from agent_system.utils.json_utils import json_problem, parse_tool_arguments
from agent_system.utils.multimodal_media import MediaLimits, MultimodalError, encode_media, fit_part
from agent_system.utils.reasoning_artifacts import produced_by_another_model
from plugins.llm_common.schema_sanitize import sanitize_schema_for_gemini

from .gemini_request_size import within_the_limit
from .gemini_signatures import current_turn_start, replay_signatures, text_signature
from .gemini_tool_filter import extract_available_tool_names, filter_unavailable_tool_calls

logger = logging.getLogger(__name__)

#: Gemini at times writes a call as Python code, which it cannot read back itself (MALFORMED_FUNCTION_CALL).
_CALL_RULES = ("CRITICAL: When calling functions, output the function name exactly as defined. "
               "Do NOT prepend 'default_api.' or any other namespace. "
               "Always generate valid JSON for function arguments. "
               "Properly escape all special characters in JSON strings (quotes, backslashes, newlines).")

#: The type of data that came without one.
_DEFAULT_MIME = {"image": "image/jpeg", "audio": "audio/wav", "video": "video/mp4"}
#: What Gemini documents beyond the common formats: these go as they are, others are converted.
GEMINI_MEDIA = MediaLimits(audio_formats=frozenset({"wav", "mp3", "aiff", "aac", "ogg", "flac"}),
                           image_types=frozenset({"image/heic", "image/heif"}))


def prepare_messages_for_gemini(messages: list[Any], tools: list[dict[str, Any]], include_critical_instruction: bool = True,
                                developer_role: Optional[str] = None, model: Optional[str] = None,
                                ) -> tuple[Optional[str], list[dict[str, Any]]]:
    """The system instruction and the ``contents`` of a request with *tools* to *model*."""
    offered = filter_unavailable_tool_calls(messages, extract_available_tool_names(tools))
    system, contents = convert_openai_messages_to_gemini(offered, include_critical_instruction, developer_role, model)
    return system, within_the_limit(contents)


def convert_openai_messages_to_gemini(messages: list[Any], include_critical_instruction: bool = True,
                                      developer_role: Optional[str] = None, model: Optional[str] = None,
                                      ) -> tuple[Optional[str], list[dict[str, Any]]]:
    """The system messages as one instruction, and the others as ``contents``.

    *developer_role* is the entry's ``capabilities.developer_role``: generateContent has no such role, and
    ``resolve_rung`` says so of one that is declared. Signatures of another model than *model* stay home.
    """
    # The lowest rung, not the instruction: there a note would read as if it had held since the first turn.
    rung = resolve_rung(developer_role, ceiling=USER, default=USER, route="Gemini generateContent")
    system = [_CALL_RULES] if include_critical_instruction else []
    contents: list[dict[str, Any]] = []
    turn_start = current_turn_start(messages)
    for position, msg in enumerate(messages):
        if msg.role == "system":
            if text := msg.get_text_content():
                system.append(text)
            continue
        if msg.role == DEVELOPER:
            role, parts = rung, [{"text": developer_turn(msg.get_text_content(), rung)[1]}]
        elif msg.role == "tool":
            role, parts = "tool", _tool_parts(msg)
        elif msg.role == "assistant" and msg.tool_calls:
            role, parts = "model", _call_parts(msg, position >= turn_start, model)
        elif isinstance(msg.content, list):
            role, parts = _role(msg), _convert_multimodal_content(msg.content)
        else:
            role = _role(msg)
            parts = [_text_part(msg.content, text_signature(msg, model) if role == "model" else None)] if msg.content else []
        if parts:
            contents.append({"role": role, "parts": parts})

    # Refused otherwise: the answers to one step in several contents, two user turns in a row, no contents at all.
    contents = _merged(_merged(contents, "tool"), "user")
    if not contents:
        logger.warning("Nothing in %d messages is a turn for Gemini: it is asked to continue", len(messages))
        contents = [{"role": "user", "parts": [{"text": "Continue with the task."}]}]

    for content in contents:  # Gemini has no cache markers in a request
        for part in content["parts"]:
            if "text" in part:
                part["text"] = strip_cache_breakpoints(part["text"])
    return strip_cache_breakpoints("\n\n".join(system)) or None, contents


def _role(msg: Any) -> str:
    """Only the model's own turns are its own: words of an unknown role must not read as if it had said them."""
    return "model" if msg.role == "assistant" else "user"


def _text_part(text: str, signature: Optional[str]) -> dict[str, Any]:
    """A text part, with the thought signature the model's text came with."""
    return {"text": text, "thoughtSignature": signature} if signature else {"text": text}


def _call_parts(msg: Any, current_turn: bool, model: Optional[str]) -> list[dict[str, Any]]:
    """The text and the calls of a step, each with the signature it needs (``gemini_signatures``)."""
    text = extract_text_from_content(msg.content)
    parts = [_text_part(text, text_signature(msg, model))] if text else []
    signatures = replay_signatures(msg.tool_calls, current_turn, produced_by_another_model(msg, model))
    for call, signature in zip(msg.tool_calls, signatures, strict=True):
        function = call.get("function") or {}
        arguments, _ = parse_tool_arguments(function.get("arguments") or "{}")
        parts.append({"functionCall": {"name": function.get("name") or "", "args": arguments or {}},
                      **({"thoughtSignature": signature} if signature else {})})
    return parts


def _tool_parts(msg: Any) -> list[dict[str, Any]]:
    """What a tool answered: its response, and behind it the media it returned."""
    response, media, not_shown = function_response_body(msg.content), [], []
    for item in msg.multimodal_content or ():
        encoded = encode_media(item, GEMINI_MEDIA)
        if isinstance(encoded, MultimodalError):
            not_shown.append(encoded.as_text())
        else:
            media.append({"inlineData": {"mimeType": encoded.mime_type, "data": encoded.data}})
    if not_shown:
        # In the response itself: a free-form object, so no model can refuse the note.
        response = {**response, "media_not_shown": not_shown}
    return [{"functionResponse": {"name": msg.name or "unknown", "response": response}}, *media]


def function_response_body(content: Any) -> dict[str, Any]:
    """A tool's result as ``functionResponse.response``, which is always an object: any other goes as ``result``.

    A bare number stays the text it came as: 3.10 is a version, 6021e97 a commit. So does what Python reads as JSON and
    no request can carry (NaN).
    """
    if content is None:
        return {}
    if isinstance(content, list):
        return {"result": content_as_text(content)}
    if isinstance(content, str):
        try:
            data = json.loads(content)
        except (ValueError, RecursionError):
            return {"result": content}
        if isinstance(data, (int, float)) and not isinstance(data, bool) or json_problem(data):
            return {"result": content}
        content = data
    return content if isinstance(content, dict) else {"result": content}


def _merged(contents: list[dict[str, Any]], role: str) -> list[dict[str, Any]]:
    """*contents* with each run of turns of *role* as one. Two texts that meet become one, a blank line between them."""
    merged: list[dict[str, Any]] = []
    for content in contents:
        if not merged or content["role"] != role or merged[-1]["role"] != role:
            merged.append(content)
            continue
        parts, more = merged[-1]["parts"], content["parts"]
        if "text" in parts[-1]:
            parts[-1]["text"] += "\n\n"
            if "text" in more[0]:
                parts[-1]["text"] += more[0]["text"]
                more = more[1:]
        parts += more
    return merged


def _convert_multimodal_content(content: list[Any]) -> list[dict[str, Any]]:
    """The parts of a message -- models, dicts or strings -- as Gemini parts; a note for what cannot be sent."""
    parts = []
    for item in content:
        given = read_part(item)
        part, problem = fit_part(given, GEMINI_MEDIA) if given.data else (given, None)
        if part is None:
            parts.append({"text": leave_out(given, problem or "")})
            continue
        mime = part.mime or _DEFAULT_MIME.get(part.kind)
        if part.kind in ("text", "text_file"):
            if part.as_text():  # an empty one is refused
                parts.append({"text": part.as_text()})
        elif part.data and mime:
            parts.append({"inlineData": {"mimeType": mime, "data": part.data}})
        else:
            parts.append({"text": leave_out(part, "Gemini takes the data, not an address" if part.url
                                            else "it holds no data of a known type")})
    return parts


def convert_openai_tools_to_gemini(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The functions among *tools* as function declarations."""
    functions = [tool.get("function") or {} for tool in tools or () if tool.get("type") == "function"]
    return [{"name": function.get("name") or "", "description": function.get("description") or "",
             **({"parameters": sanitize_schema_for_gemini(function["parameters"])} if function.get("parameters") else {})}
            for function in functions]
