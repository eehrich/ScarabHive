"""A raw ssl.SSLError mid-stream -- the SDK reads the body unwrapped -- is retried like a lost connection; a
certificate that failed verification, which the SDK wraps in its APIConnectionError, is not, and still reaches the
fallback chain typed."""
import ssl

import httpx
import openai

from agent_system.llm.models import LLMConnectionError
from plugins.llm_openai.openai_client import OpenAIAsyncClient


def _client() -> OpenAIAsyncClient:
    return OpenAIAsyncClient(model="gpt-4", api_key="test-key", base_url="https://api.openai.com/v1")


def _sdk_wrapped_certificate_failure() -> openai.APIConnectionError:
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    cert = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    try:
        try:
            raise httpx.ConnectError(str(cert)) from cert
        except httpx.ConnectError as connect:
            raise openai.APIConnectionError(request=request) from connect
    except openai.APIConnectionError as wrapped:
        return wrapped


def test_a_bad_record_mac_mid_stream_is_retried():
    error = ssl.SSLError(1, "[SSL: SSLV3_ALERT_BAD_RECORD_MAC] sslv3 alert bad record mac")
    assert _client()._retry_wait(error, 1) is not None
    assert isinstance(_client()._final_error(error, 3), LLMConnectionError)


def test_a_failed_certificate_is_not_retried_but_typed():
    error = _sdk_wrapped_certificate_failure()
    assert _client()._retry_wait(error, 1) is None
    assert isinstance(_client()._final_error(error, 1), LLMConnectionError)
