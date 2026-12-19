"""The SDK client's non-streaming request retries a MALFORMED_FUNCTION_CALL
with mode=ANY, as its streaming path and the REST client do; a 400 against
mode=ANY sends the next attempt without it.

Parts are SimpleNamespace, never MagicMock (see test_gemini_sdk_reasoning_content).
"""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from google.genai import errors

from plugins.llm_gemini.gemini_sdk_client import GeminiSDKClient
from agent_system.llm.models import ChatMessage

TOOLS = [{"type": "function", "function": {
    "name": "lookup", "description": "Look up", "parameters": {"type": "object", "properties": {}}}}]


def _client():
    client = GeminiSDKClient(model="gemini-2.5-flash", api_key="k", context_window=200000,
                             request_timeout=180, max_retries=3)
    client._client = MagicMock()
    client._cancellable_sleep = AsyncMock()
    return client


def _response(parts, finish_reason="STOP"):
    return SimpleNamespace(
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=parts), finish_reason=finish_reason)],
        usage_metadata=SimpleNamespace(prompt_token_count=5, candidates_token_count=3,
                                       total_token_count=8, cached_content_token_count=0))


def _modes(mock):
    """The function-calling mode each attempt was sent with (None = not forced)."""
    modes = []
    for call in mock.await_args_list:
        tool_config = call.kwargs["config"].tool_config
        modes.append(tool_config.function_calling_config.mode if tool_config else None)
    return [str(m) if m is not None else None for m in modes]


async def test_malformed_answer_is_asked_again_with_mode_any():
    client = _client()
    client._client.aio.models.generate_content = AsyncMock(side_effect=[
        _response([SimpleNamespace(text="print(lookup())", thought=None, function_call=None)],
                  finish_reason="MALFORMED_FUNCTION_CALL"),
        _response([SimpleNamespace(text="done", thought=None, function_call=None)]),
    ])

    result = await client.chat_tools([ChatMessage(role="user", content="Hi")], TOOLS)

    assert result["assistant"]["content"] == "done"
    modes = _modes(client._client.aio.models.generate_content)
    assert modes[0] is None and "ANY" in modes[1], modes


async def test_a_400_against_mode_any_sends_the_next_attempt_without_it():
    client = _client()
    client._client.aio.models.generate_content = AsyncMock(side_effect=[
        _response([SimpleNamespace(text="x", thought=None, function_call=None)],
                  finish_reason="MALFORMED_FUNCTION_CALL"),
        # The SDK's own error: a 400 counts as a refusal unless it is the mode=ANY one.
        errors.ClientError(400, {"error": {"code": 400, "message": "Request contains an invalid argument.",
                                           "status": "INVALID_ARGUMENT"}}),
        _response([SimpleNamespace(text="done", thought=None, function_call=None)]),
    ])

    result = await client.chat_tools([ChatMessage(role="user", content="Hi")], TOOLS)

    assert result["assistant"]["content"] == "done"
    modes = _modes(client._client.aio.models.generate_content)
    assert "ANY" in modes[1] and modes[2] is None, modes
