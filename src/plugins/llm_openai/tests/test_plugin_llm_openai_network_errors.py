"""A connection that breaks is asked again also when the SDK does not wrap the error; a refused certificate is not."""
import ssl

import httpx
import openai
import pytest

from agent_system.llm.models import ChatMessage, LLMConnectionError
from plugins.llm_common.tests.llm_upstream import ask
from plugins.llm_openai.openai_client import OpenAIAsyncClient

RECORD = ssl.SSLError(1, "[SSL: SSLV3_ALERT_BAD_RECORD_MAC] sslv3 alert bad record mac")
CERTIFICATE = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")


class BrokenBody(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b": connected\n\n"
        raise RECORD


def _refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError(str(CERTIFICATE)) from CERTIFICATE


@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "whole"])
@pytest.mark.parametrize("answer, hits, said", [
    (lambda request: httpx.Response(200, stream=BrokenBody()), 3, "bad record mac"),
    (_refuse, 1, "certificate verify failed"),
], ids=["tls record", "certificate"])
async def test_a_broken_connection(answer, hits, said, streaming):
    seen = []

    def handler(request):
        seen.append(request)
        return answer(request)

    client = OpenAIAsyncClient(model="m", api_key="k", max_attempts=3, base_backoff=0, min_backoff=0)
    client._client = openai.AsyncOpenAI(api_key="k", max_retries=0,
                                        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with pytest.raises(LLMConnectionError, match=said):
        await ask(client, streaming, [ChatMessage(role="user", content="hi")])

    assert len(seen) == hits
