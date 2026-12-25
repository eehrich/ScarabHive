"""Gemini's thinking settings, how a repeated request lowers them, and the fields of a structured answer."""
from __future__ import annotations

from typing import Any, Optional

from agent_system.llm.structured_output import JSON_SCHEMA, ResponseFormat

#: ``thinkingLevel`` of Gemini 3, from the least up.
_LEVELS = ("minimal", "low", "medium", "high")
#: The smallest budget a repeated request still thinks with.
_LEAST_BUDGET = 512


def adjust_thinking_for_retry(attempt: int, thinking_budget: Optional[int],
                              thinking_level: Optional[str]) -> tuple[Optional[int], Optional[str]]:
    """Budget and level of attempt number *attempt*, counted from 0: half the budget each time, and a low level."""
    if attempt == 0:
        return thinking_budget, thinking_level
    if thinking_level is not None and thinking_level.lower() not in ("minimal", "none"):  # these are less than low
        thinking_level = "low"
    if thinking_budget is not None and thinking_budget > 0:
        thinking_budget //= 2 ** attempt
        if thinking_budget < _LEAST_BUDGET:
            thinking_budget = 0
    return thinking_budget, thinking_level


def build_thinking_config(include_thoughts: Optional[bool], thinking_budget: Optional[int],
                          thinking_level: Optional[str] = None) -> dict[str, Any]:
    """``thinkingConfig`` with what is set; the rest is left to Google.

    *include_thoughts* only says whether the thoughts come back. A budget of 0 switches the thinking of Gemini 2.5 off,
    while without one Google takes its own; a negative one is none. Gemini 3 always thinks, at one of four levels: a
    model entry's levels for other providers go as the nearest of them.
    """
    config: dict[str, Any] = {}
    if include_thoughts is not None:
        config["includeThoughts"] = include_thoughts
    if thinking_budget is not None and thinking_budget >= 0:
        config["thinkingBudget"] = thinking_budget
    if thinking_level is not None:
        level = thinking_level.lower()
        if level not in _LEVELS:
            level = "minimal" if level == "none" else "high"
        config["thinkingLevel"] = level.upper()  # the REST API knows no other spelling
    return config


def response_format_fields(response_format: ResponseFormat) -> dict[str, Any]:
    """The ``generationConfig`` fields of a structured answer.

    ``responseJsonSchema`` takes a JSON schema as it is, not the subset of the function declarations.
    """
    fields: dict[str, Any] = {"responseMimeType": "application/json"}
    if response_format.type == JSON_SCHEMA:
        fields["responseJsonSchema"] = response_format.schema
    return fields
