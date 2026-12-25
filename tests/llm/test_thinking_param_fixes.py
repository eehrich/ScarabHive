"""How a model entry's thinking settings reach Gemini, and which levels an entry may name."""

import pytest

from agent_system.config.models import LLMModelConfig
from plugins.llm_gemini.gemini_thinking import (
    adjust_thinking_for_retry,
    build_thinking_config,
)


class TestGeminiThinkingConfig:
    def test_budget_zero_is_sent_explicitly(self):
        # 0 = disable thinking on Gemini 2.5; dropping it re-enabled the
        # Google default budget and made the retry reduction a no-op.
        cfg = build_thinking_config(include_thoughts=None, thinking_budget=0)
        assert cfg == {"thinkingBudget": 0}

    def test_negative_budget_dropped(self):
        assert build_thinking_config(None, -5) == {}

    def test_supported_level_passes_through(self):
        assert build_thinking_config(None, None, "medium") == {
            "thinkingLevel": "MEDIUM"}

    @pytest.mark.parametrize("level", ["max", "xhigh"])
    def test_foreign_high_levels_clamped_to_high(self, level):
        assert build_thinking_config(None, None, level) == {
            "thinkingLevel": "HIGH"}

    def test_level_none_clamped_to_minimal(self):
        # Gemini 3 always thinks — "none" cannot disable it, so it clamps
        # DOWN to minimal (clamping up to high would raise thinking).
        assert build_thinking_config(None, None, "none") == {
            "thinkingLevel": "MINIMAL"}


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
