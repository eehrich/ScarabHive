"""A raw ssl.SSLError mid-stream -- the SDK reads the body unwrapped -- is a lost connection and retried; a
certificate that failed verification, which the SDK wraps in its APIConnectionError, is not."""
import ssl

import anthropic
import httpx
import pytest

from plugins.llm_anthropic.anthropic_client import _error_kind, _worth_retrying


def _sdk_wrapped_certificate_failure() -> anthropic.APIConnectionError:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    cert = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    try:
        try:
            raise httpx.ConnectError(str(cert)) from cert
        except httpx.ConnectError as connect:
            raise anthropic.APIConnectionError(request=request) from connect
    except anthropic.APIConnectionError as wrapped:
        return wrapped


def test_a_bad_record_mac_mid_stream_is_a_lost_connection_and_retried():
    error = ssl.SSLError(1, "[SSL: SSLV3_ALERT_BAD_RECORD_MAC] sslv3 alert bad record mac")
    assert _error_kind(error) == "connection"
    assert _worth_retrying(_error_kind(error), error)


def test_a_failed_certificate_is_a_connection_failure_that_is_not_retried():
    error = _sdk_wrapped_certificate_failure()
    assert _error_kind(error) == "connection"     # typed for the fallback chain all the same
    assert not _worth_retrying(_error_kind(error), error)


async def test_the_stream_sends_a_failed_certificate_once_and_typed(monkeypatch):
    """Through the client's own retry loop: the handshake's failure, as httpcore raises it, under the real SDK."""
    from agent_system.llm.models import ChatMessage, LLMConnectionError
    from plugins.llm_anthropic.anthropic_client import AnthropicAsyncClient

    sent = []

    async def handshake_fails(self, request):
        sent.append(request.url)
        cert = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
        raise httpx.ConnectError(str(cert)) from cert

    async def no_wait(self, seconds, token):
        return None

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handshake_fails)
    monkeypatch.setattr(AnthropicAsyncClient, "_cancellable_sleep", no_wait)
    client = AnthropicAsyncClient(model="m", api_key="k", base_url="https://127.0.0.1:9", max_retries=3)
    with pytest.raises(LLMConnectionError):
        [chunk async for chunk in client.chat_tools_streaming([ChatMessage(role="user", content="hi")], [])]
    assert len(sent) == 1
