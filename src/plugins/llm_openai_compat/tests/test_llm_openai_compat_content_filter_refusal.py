"""A content filter's reason reaches the result (key ``refusal``) on both OpenAI-compatible routes.

The agent loop puts it into the filter's error; without it the log said only that a filter
stopped the answer, never why (llm_common/refusal.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parents[3]))

from agent_system.llm.models import ChatMessage
from plugins.llm_openai_compat.httpx_client import HTTPXOpenAIClient
from plugins.llm_openai_compat.openai_responses_client import OpenAIResponsesClient


def _sse(*chunks: dict) -> bytes:
    return ("\n".join(f"data: {json.dumps(c)}" for c in chunks) + "\ndata: [DONE]\n").encode("utf-8")


async def _final_of_stream(payload: bytes) -> dict:
    response = MagicMock()

    async def aiter_bytes():
        yield payload

    response.aiter_bytes = aiter_bytes
    response.status_code = 200
    response.__aenter__ = AsyncMock(return_value=response)
    response.__aexit__ = AsyncMock(return_value=None)
    client = HTTPXOpenAIClient(model="m", api_key="k", max_retries=1, retry_backoff=0.01)
    with patch("httpx.AsyncClient.stream", return_value=response):
        chunks = [c async for c in client.chat_tools_streaming([ChatMessage(role="user", content="hi")], [])]
    return [c for c in chunks if c.get("type") == "final"][-1]


@pytest.mark.asyncio
async def test_the_chat_stream_hands_on_the_native_reason_and_the_refusal():
    final = await _final_of_stream(_sse(
        {"choices": [{"index": 0, "delta": {"refusal": "Not "}}]},
        {"choices": [{"index": 0, "delta": {"refusal": "this."}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "content_filter",
                      "native_finish_reason": "SAFETY"}]},
    ))
    assert final["finish_reason"] == "content_filter"
    assert final["refusal"] == "SAFETY: Not this."


@pytest.mark.asyncio
async def test_an_ordinary_end_carries_no_refusal():
    final = await _final_of_stream(_sse(
        {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop",
                      "native_finish_reason": "STOP"}]},
    ))
    assert "refusal" not in final


def test_the_responses_route_hands_on_the_refusal_part():
    client = OpenAIResponsesClient(model="openai/x", api_key="sk-or-test", base_url="https://openrouter.ai/api/v1")
    result = client._format_response({
        "status": "incomplete", "incomplete_details": {"reason": "content_filter"},
        "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "Declined."}]}],
    })
    assert result["finish_reason"] == "content_filter"
    assert result["refusal"] == "Declined."



def test_the_blocking_chat_route_puts_the_refusal_into_its_error():
    client = HTTPXOpenAIClient(model="m", api_key="k", max_retries=1, retry_backoff=0.01)
    result = client._format_response({"choices": [{
        "message": {"role": "assistant", "content": None, "refusal": "Declined."},
        "finish_reason": "content_filter", "native_finish_reason": "SAFETY"}]})
    error = result["assistant"]["error"]
    assert error["type"] == "content_filter_safety"
    assert error["message"].endswith("(SAFETY, model=m): Declined.")
