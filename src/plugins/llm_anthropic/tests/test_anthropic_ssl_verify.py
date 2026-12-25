"""``network.ssl_verify`` reaches the chat connection, and a certificate that fails is not asked again."""
import ssl

import httpx
import pytest

from agent_system.config.models import LLMModelConfig
from agent_system.llm.models import ChatMessage, LLMConnectionError
from plugins.llm_anthropic.provider import build_anthropic


@pytest.mark.parametrize("ssl_verify,checked", [(False, ssl.CERT_NONE), (True, ssl.CERT_REQUIRED), (None, ssl.CERT_REQUIRED)])
async def test_a_refused_certificate_ends_the_request_at_once(monkeypatch, ssl_verify, checked):
    """The handshake's failure as httpcore raises it, under the client's own attempts."""
    contexts = []

    async def handshake_fails(self, request):
        contexts.append(self._pool._ssl_context.verify_mode)
        failed = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
        raise httpx.ConnectError(str(failed)) from failed

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handshake_fails)
    client = build_anthropic(LLMModelConfig(provider="anthropic", model="m", api_key="k"), ssl_verify=ssl_verify)
    with pytest.raises(LLMConnectionError):
        await client.chat([ChatMessage(role="user", content="hi")])
    assert contexts == [checked]
