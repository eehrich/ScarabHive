"""How a model entry's thinking settings reach Gemini, and which levels an entry may name."""

import pytest

from agent_system.config.models import LLMModelConfig
from plugins.llm_gemini.gemini_thinking import (
    adjust_thinking_for_retry,
    apply_retry_thinking_config,
    build_thinking_config,
)


class TestGeminiThinkingConfig:
    def test_budget_zero_is_sent_explicitly(self):
        # 0 = disable thinking on Gemini 2.5; dropping it re-enabled the
        # Google default budget and made the retry reduction a no-op.
        cfg = build_thinking_config(include_thoughts=None, thinking_budget=0)
        assert cfg == {"thinkingBudget": 0}

    def test_negative_budget_dropped(self):
        assert build_thinking_config(None, -5) is None

    def test_supported_level_passes_through(self):
        assert build_thinking_config(None, None, "medium") == {
            "thinkingLevel": "medium"}

    @pytest.mark.parametrize("level", ["max", "xhigh"])
    def test_foreign_high_levels_clamped_to_high(self, level):
        assert build_thinking_config(None, None, level) == {
            "thinkingLevel": "high"}

    def test_level_none_clamped_to_minimal(self):
        # Gemini 3 always thinks — "none" cannot disable it, so it clamps
        # DOWN to minimal (clamping up to high would raise thinking).
        assert build_thinking_config(None, None, "none") == {
            "thinkingLevel": "minimal"}


class TestApplyRetryThinkingConfig:
    """The replace-or-pop retry logic existed as two hand-rolled copies in
    GeminiClient (streaming + non-streaming) and had diverged: the
    non-streaming copy kept the first attempt's thinkingConfig when the
    reduction resolved to None. Now a shared helper."""

    def test_replaces_existing_config_and_maps_wire_format(self):
        payload = {"generationConfig": {
            "thinkingConfig": {"thinkingLevel": "HIGH"}}}
        apply_retry_thinking_config(payload, {"thinkingLevel": "low"})
        assert payload["generationConfig"]["thinkingConfig"] == {
            "thinkingLevel": "LOW"}

    def test_none_pops_stale_config(self):
        # Keeping the stale config silently undid the whole retry reduction.
        payload = {"generationConfig": {
            "thinkingConfig": {"thinkingBudget": 8192}, "temperature": 1.0}}
        apply_retry_thinking_config(payload, None)
        assert "thinkingConfig" not in payload["generationConfig"]
        assert payload["generationConfig"]["temperature"] == 1.0

    def test_budget_zero_config_is_written(self):
        # The reducer's disable value must reach the payload.
        payload: dict = {}
        apply_retry_thinking_config(payload, {"thinkingBudget": 0})
        assert payload["generationConfig"]["thinkingConfig"] == {
            "thinkingBudget": 0}


class TestRetryReducerNoneFloor:
    def test_none_is_not_raised_to_low_on_retry(self):
        # "none" is clamped to minimal by build_thinking_config; raising it
        # to "low" on retry would INCREASE thinking for a no-think model.
        assert adjust_thinking_for_retry(1, None, "none") == (None, "none")

    def test_medium_still_reduces_to_low(self):
        assert adjust_thinking_for_retry(1, None, "medium") == (None, "low")


class TestThinkingLevelLiteral:
    def test_xhigh_accepted(self):
        cfg = LLMModelConfig(
            provider="openai_responses", model="m", thinking_level="xhigh")
        assert cfg.thinking_level == "xhigh"

    def test_ultra_rejected(self):
        # No provider knows "ultra" (OpenRouter enum ends at xhigh/max).
        with pytest.raises(Exception):
            LLMModelConfig(
                provider="openai_responses", model="m", thinking_level="ultra")
