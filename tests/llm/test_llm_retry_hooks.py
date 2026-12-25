"""What the hooks learn of a request that is asked again (``LLMClient._notify_retry``)."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agent_system.llm import hook_notify
from agent_system.llm.models import LLMClient


@pytest.mark.parametrize("chat", [True, False], ids=["chat client", "speech or decision client"])
async def test_a_broken_hook_consumer_is_reported_once_per_provider_phase_and_error(chat, caplog, monkeypatch):
    """Loud once: at DEBUG alone nobody notices that the message debugger is blind. And only once each: a run
    makes many calls. Another provider or another error is another cause."""
    monkeypatch.setattr(hook_notify, "_reported_failures", set())
    broken = [ValueError("locked"), ValueError("locked"), OSError("disk full"), ValueError("locked")]
    providers = ["one", "one", "one", "two"]

    async def fail(*args):
        raise broken[calls]
    monkeypatch.setattr("agent_system.hooks.get_hook_registry", lambda: MagicMock(execute_hooks=fail))
    for calls, provider in enumerate(providers):
        if chat:
            client = LLMClient()
            client.set_llm_hooks(on_post_response=fail)
            await client._notify_post_response({"provider": provider, "model": "m"})
        else:
            await hook_notify.notify_response(provider=provider, model="m", url="")
    loud = [(r.args[1], r.args[2]) for r in caplog.records if "hooks are NOT being dispatched" in r.msg]
    assert loud == [("one", "ValueError"), ("one", "OSError"), ("two", "ValueError")]


# ─── Base class _notify_retry tests ─────────────────────────────────────────


class TestNotifyRetryBase:
    """Test the _notify_retry helper on LLMClient base class."""

    @pytest.mark.asyncio
    async def test_notify_retry_calls_post_response(self):
        """_notify_retry should call _notify_post_response with correct payload."""
        client = LLMClient.__new__(LLMClient)
        client._on_pre_llm_request = None
        client._on_post_llm_response = AsyncMock()

        await client._notify_retry(
            provider="test",
            model="test-model",
            url="http://example.com/v1",
            is_streaming=True,
            error_msg="Rate limited",
            attempt=0,
            max_attempts=3,
        )

        client._on_post_llm_response.assert_called_once()
        info = client._on_post_llm_response.call_args[0][0]
        assert info["provider"] == "test"
        assert info["model"] == "test-model"
        assert info["url"] == "http://example.com/v1"
        assert info["is_streaming"] is True
        assert info["error"] == "[RETRY 1/3] Rate limited"
        assert info["finish_reason"] == "retry"
        assert "timestamp_ms" in info

    @pytest.mark.asyncio
    async def test_notify_retry_attempt_numbering(self):
        """Attempt numbers should be 1-indexed in the retry label."""
        client = LLMClient.__new__(LLMClient)
        client._on_pre_llm_request = None
        client._on_post_llm_response = AsyncMock()

        # Attempt 2 of 5
        await client._notify_retry("p", "m", "", False, "err", 2, 5)

        info = client._on_post_llm_response.call_args[0][0]
        assert info["error"] == "[RETRY 3/5] err"

    @pytest.mark.asyncio
    async def test_notify_retry_with_duration(self):
        """Optional duration_ms should be included when provided."""
        client = LLMClient.__new__(LLMClient)
        client._on_pre_llm_request = None
        client._on_post_llm_response = AsyncMock()

        await client._notify_retry("p", "m", "", False, "err", 0, 3, duration_ms=123.4)

        info = client._on_post_llm_response.call_args[0][0]
        assert info["duration_ms"] == 123.4

    @pytest.mark.asyncio
    async def test_notify_retry_with_response_data(self):
        """Optional response_data should be included when provided."""
        client = LLMClient.__new__(LLMClient)
        client._on_pre_llm_request = None
        client._on_post_llm_response = AsyncMock()

        resp_data = {"candidates": [], "error": "bad request"}
        await client._notify_retry("p", "m", "", True, "err", 0, 3, response_data=resp_data)

        info = client._on_post_llm_response.call_args[0][0]
        assert info["response_data"] == resp_data

    @pytest.mark.asyncio
    async def test_notify_retry_no_hook_set(self):
        """Should not raise when no hook is set."""
        client = LLMClient.__new__(LLMClient)
        client._on_pre_llm_request = None
        client._on_post_llm_response = None

        # Should not raise
        await client._notify_retry("p", "m", "", False, "err", 0, 3)

    @pytest.mark.asyncio
    async def test_notify_retry_hook_error_swallowed(self):
        """Errors in the hook callback should be swallowed."""
        client = LLMClient.__new__(LLMClient)
        client._on_pre_llm_request = None
        client._on_post_llm_response = AsyncMock(side_effect=RuntimeError("hook crashed"))

        # Should not raise
        await client._notify_retry("p", "m", "", False, "err", 0, 3)


# ─── HTTPX Client retry hooks ──────────────────────────────────────────────


class TestHTTPXRetryHooks:
    """Test that HTTPXOpenAIClient fires _notify_retry during retries."""

    def _make_client(self):
        from plugins.llm_openai_compat.httpx_client import HTTPXOpenAIClient, HTTPXTimeoutConfig
        timeout_config = HTTPXTimeoutConfig(connect=1.0, read=2.0, write=1.0, pool=0.5)
        client = HTTPXOpenAIClient(
            model="gpt-4",
            api_key="test-key",
            timeout_config=timeout_config,
            max_retries=2,
            retry_backoff=0.01,  # Fast for tests
            rate_limit_backoff=0.01,  # Fast for tests
            rate_limit_max_retries=2,
        )
        return client

    @pytest.mark.asyncio
    async def test_429_retry_fires_hook(self):
        """429 rate limit should fire _notify_retry before retry."""
        import httpx

        client = self._make_client()
        hook_calls = []

        async def capture_hook(info):
            hook_calls.append(info)

        client.set_llm_hooks(on_post_response=capture_hook)

        # Create 2 x 429 responses then 1 success
        fail_resp = httpx.Response(429, request=httpx.Request("POST", "http://test"), json={"error": "rate limited"})
        ok_resp = httpx.Response(200, request=httpx.Request("POST", "http://test"), json={
            "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        })

        call_count = 0

        async def mock_send(request, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                return fail_resp
            return ok_resp

        with patch("httpx.AsyncClient.send", side_effect=mock_send):
            msgs = [{"role": "user", "content": "hello"}]
            tools = [{"type": "function", "function": {"name": "test", "description": "test", "parameters": {"type": "object", "properties": {}}}}]
            await client.chat_tools(msgs, tools)

        # Should have retry hooks for the 2 failed attempts + 1 success post_response
        retry_calls = [c for c in hook_calls if c.get("finish_reason") == "retry"]
        assert len(retry_calls) == 2
        assert "[RETRY 1/" in retry_calls[0]["error"]
        assert "[RETRY 2/" in retry_calls[1]["error"]
        assert "429" in retry_calls[0]["error"] or "Rate limit" in retry_calls[0]["error"]
