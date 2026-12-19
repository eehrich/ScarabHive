"""Gemini's thinking config and response format fields, and how a retry adjusts the thinking."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional


# one logger for the Gemini utilities, as before the split
logger = logging.getLogger("plugins.llm_gemini.gemini_utils")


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
