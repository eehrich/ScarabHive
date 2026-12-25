"""Gemini's safety stops reach the agent loop as a content filter with their reason.

Told nothing, the loop would take a SAFETY stop for an empty answer.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from google.genai import types

from agent_system.llm.models import ChatMessage
from plugins.llm_gemini.gemini_answer import GeminiAnswer
from plugins.llm_gemini.gemini_sdk_client import GeminiSDKClient
from plugins.llm_gemini.gemini_stream import content_filter_reason


def test_a_safety_stop_names_its_reason_message_and_blocked_categories():
    assert content_filter_reason({"candidates": [{
        "finishReason": "SAFETY", "finishMessage": "blocked",
        "safetyRatings": [{"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "blocked": True},
                          {"category": "HARM_CATEGORY_HARASSMENT", "probability": "LOW"}],
    }]}) == "SAFETY: blocked: HARM_CATEGORY_DANGEROUS_CONTENT"


def test_a_blocked_prompt_counts_too():
    assert content_filter_reason({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}) == (
        "prompt PROHIBITED_CONTENT")


def test_a_blocked_prompt_is_not_forgotten_over_the_next_chunk():
    answer = GeminiAnswer(streamed=True)
    answer.feed({"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}})
    answer.feed({"usageMetadata": {"promptTokenCount": 3}})
    assert answer.result(retried=False)["refusal"] == "prompt PROHIBITED_CONTENT"


def test_an_ordinary_end_is_no_filter():
    assert content_filter_reason({"candidates": [{"finishReason": "STOP"}]}) is None
    assert content_filter_reason({"candidates": [{"finishReason": "MAX_TOKENS"}]}) is None


@pytest.mark.asyncio
async def test_the_sdk_client_reports_a_blocked_prompt_as_a_content_filter():
    client = GeminiSDKClient(model="gemini-2.5-flash", api_key="test-api-key",
                             context_window=200000, request_timeout=180)
    client._client = MagicMock()
    client._client.aio.models.generate_content = AsyncMock(return_value=types.GenerateContentResponse(
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason=types.BlockedReason.SAFETY)))

    result = await client.chat_tools([ChatMessage(role="user", content="Hi")], [])

    assert result["finish_reason"] == "content_filter"
    assert result["refusal"] == "prompt SAFETY"
