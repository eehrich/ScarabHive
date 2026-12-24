"""The SDK client keeps the model's thinking apart from the answer, as reasoning_content."""
from unittest.mock import AsyncMock, MagicMock

import pytest
from google.genai import types

from plugins.llm_gemini.gemini_sdk_client import GeminiSDKClient
from agent_system.llm.models import ChatMessage


@pytest.fixture
def sdk_client():
    client = GeminiSDKClient(
        model="gemini-2.5-flash",
        api_key="test-api-key",
        context_window=200000,
        request_timeout=180,
    )
    client._client = MagicMock()
    return client


def _response(parts):
    return types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=parts), finish_reason="STOP")])


@pytest.mark.asyncio
async def test_thought_parts_are_kept_as_reasoning_content(sdk_client):
    """The thinking lands in reasoning_content, the answer stays clean."""
    sdk_client._client.aio.models.generate_content = AsyncMock(
        return_value=_response([
            types.Part(text="First I check the file.", thought=True),
            types.Part(text="Hello there!", thought=None),
        ]))

    result = await sdk_client.chat_tools([ChatMessage(role="user", content="Hi")], [])

    assert result["assistant"]["content"] == "Hello there!"
    assert result["assistant"]["reasoning_content"] == "First I check the file."


@pytest.mark.asyncio
async def test_answer_without_thinking_sets_no_reasoning_content(sdk_client):
    """No thought parts -> the field stays absent, not empty."""
    sdk_client._client.aio.models.generate_content = AsyncMock(
        return_value=_response([types.Part(text="Hello there!", thought=None)]))

    result = await sdk_client.chat_tools([ChatMessage(role="user", content="Hi")], [])

    assert result["assistant"]["content"] == "Hello there!"
    assert "reasoning_content" not in result["assistant"]
