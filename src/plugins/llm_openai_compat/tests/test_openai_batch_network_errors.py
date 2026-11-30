"""The batch API's retry: a raw ssl.SSLError is tried again, a certificate that failed verification is not."""
import ssl

import httpx
import pytest

from plugins.llm_openai_compat import openai_batch


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch):
    async def instant(_delay):
        return None
    monkeypatch.setattr(openai_batch.asyncio, "sleep", instant)


def _failing(*errors):
    calls = []

    async def operation():
        calls.append(1)
        if len(calls) <= len(errors):
            raise errors[len(calls) - 1]
        return "done"
    return operation, calls


async def test_a_bad_record_mac_is_tried_again():
    operation, calls = _failing(ssl.SSLError(1, "bad record mac"))
    assert await openai_batch._retry_with_backoff(operation, "upload", max_retries=2) == "done"
    assert len(calls) == 2


async def test_a_failed_certificate_is_not():
    cert = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    try:
        raise httpx.ConnectError(str(cert)) from cert
    except httpx.ConnectError as wrapped:
        operation, calls = _failing(wrapped)
    with pytest.raises(httpx.ConnectError):
        await openai_batch._retry_with_backoff(operation, "upload", max_retries=2)
    assert len(calls) == 1
