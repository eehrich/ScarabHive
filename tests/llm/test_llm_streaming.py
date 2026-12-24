"""What the base class does for a provider's client that streams, and for one that does not."""

import pytest
from agent_system.config.models import ModelCapabilitiesConfig
from agent_system.llm.models import ChatMessage, LLMClient


class TestBaseLLMClientFallback:
    """Test BaseLLMClient streaming fallback."""
    
    @pytest.mark.asyncio
    async def test_default_streaming_fallback(self):
        """Test that base class provides non-streaming fallback."""
        from agent_system.llm.models import LLMClient
        
        class MockLLMClient(LLMClient):
            async def chat(self, messages, cancellation_token=None):
                return "Test response"
            
            async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
                return {"assistant": {"role": "assistant", "content": "Test response"}}
        
        client = MockLLMClient()
        
        # Should not support streaming by default
        assert client.supports_streaming() is False
        
        # Should fall back to non-streaming
        messages = [ChatMessage(role="user", content="Hello")]
        tools = []
        
        chunks = []
        async for chunk in client.chat_tools_streaming(messages, tools):
            chunks.append(chunk)
        
        # Should only yield final result
        assert len(chunks) == 1
        assert chunks[0]["type"] == "final"
        assert chunks[0]["assistant"]["content"] == "Test response"


class _Blocking(LLMClient):
    """A provider's client that writes only ``chat_tools``."""

    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
        return {"assistant": {"role": "assistant", "content": "partial"}, "usage": {"total_tokens": 9},
                "finish_reason": "content_filter", "refusal": "a reason"}


class _Streaming(_Blocking):
    """One that streams itself, with whatever capabilities its model entry has."""

    def __init__(self, capabilities=None):
        self.capabilities = capabilities

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        yield {"type": "final", **await self.chat_tools(messages, tools)}


class TestWhatTheBaseDoesForAProvider:
    async def test_the_default_stream_ends_with_the_whole_result(self):
        """Without its usage a call costs nothing, without its finish_reason a cut or filtered answer counts as whole."""
        chunks = [chunk async for chunk in _Blocking().chat_tools_streaming([], [])]
        assert chunks == [{"type": "final", **await _Blocking().chat_tools([], [])}]

    @pytest.mark.parametrize("capabilities, streams", [
        (None, True), ({}, True), ({"streaming": True}, True), ({"streaming": False}, False),
        (ModelCapabilitiesConfig(), True), (ModelCapabilitiesConfig(streaming=False), False),
    ], ids=str)
    def test_a_client_with_a_stream_of_its_own_streams_unless_its_model_entry_says_no(self, capabilities, streams):
        assert _Streaming(capabilities).supports_streaming() is streams

    def test_a_client_without_one_does_not_stream(self):
        client = _Blocking()
        client.capabilities = ModelCapabilitiesConfig(streaming=True)
        assert client.supports_streaming() is False

    async def test_closing_a_client_that_holds_nothing_is_no_error(self):
        assert await _Blocking().close() is None
