"""Google's endpoint: which key goes there, and what an answer of ``generateContent`` holds."""
from __future__ import annotations

import os
from typing import Any, Optional
from urllib.parse import urlparse

from plugins.llm_common.api_keys import clean_key, shown_url

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


def targets_google(base_url: Optional[str]) -> bool:
    """Whether *base_url* is Google's own endpoint over HTTPS, as an unset one is."""
    url = urlparse((base_url or "").strip() or DEFAULT_BASE_URL)
    return url.scheme == "https" and url.hostname == "generativelanguage.googleapis.com"


def resolve_gemini_key(api_key: Optional[str], base_url: Optional[str], provider: str,
                       *, allow_vertex_adc: bool = False) -> tuple[str, str]:
    """``(key, endpoint)`` of a model entry; a key from the environment goes to Google only."""
    endpoint = ((base_url or "").strip() or DEFAULT_BASE_URL).rstrip("/")
    if key := clean_key(api_key, f"api_key of the model entry (provider={provider})"):
        return key, endpoint
    if not targets_google(endpoint):
        raise ValueError(
            f"provider={provider} targets {shown_url(endpoint)!r}, which is not the official HTTPS Google Gemini "
            "endpoint — set `api_key:` on the model entry so GEMINI_API_KEY is not sent over plain HTTP or to "
            "another host")
    for variable in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if key := clean_key(os.getenv(variable), variable):
            return key, endpoint
    if allow_vertex_adc and not (base_url or "").strip() and (
            os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in ("1", "true")):
        return "", endpoint
    raise ValueError(f"GEMINI_API_KEY or GOOGLE_API_KEY is required when provider={provider}")


def generate_url(base_url: str, model: str, streaming: bool = False) -> str:
    """The address of ``generateContent``; the API's own listing names a model with its ``models/``."""
    return f"{base_url}/models/{model.removeprefix('models/')}:{'streamGenerateContent' if streaming else 'generateContent'}"


def answer_parts(data: dict[str, Any]) -> tuple[list[dict[str, Any]], Optional[str]]:
    """``(parts, finish reason)`` of the first candidate, without the model's remarks to itself."""
    feedback = data.get("promptFeedback")
    if isinstance(feedback, dict) and feedback.get("blockReason"):
        raise ValueError(f"prompt blocked: {feedback['blockReason']}")
    candidates = data.get("candidates")
    candidate = candidates[0] if isinstance(candidates, list) and candidates else None
    if not isinstance(candidate, dict):
        raise ValueError("the answer has no candidate")
    content = candidate.get("content")
    parts = content.get("parts") if isinstance(content, dict) else None
    return ([part for part in parts if isinstance(part, dict) and not part.get("thought")]
            if isinstance(parts, list) else []), candidate.get("finishReason")


def inline_data(part: dict[str, Any]) -> Optional[str]:
    """The media of a part, as base64."""
    data = part.get("inlineData") or part.get("inline_data")
    return str(data["data"]) if isinstance(data, dict) and data.get("data") else None
