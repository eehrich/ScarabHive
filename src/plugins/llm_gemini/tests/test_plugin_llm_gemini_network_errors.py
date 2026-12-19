"""Gemini's REST client retries every failure that is no refusal: a raw ssl.SSLError among them, and it reaches the
fallback chain typed once the attempts are spent. A certificate that failed verification counts as a refusal: no
second attempt, at once to the chain."""
import ssl

import httpx
import pytest

from agent_system.llm.models import LLMConnectionError
from plugins.llm_gemini.gemini_request_end import is_refusal, raise_after_retries


def _certificate_failure() -> httpx.ConnectError:
    cert = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    try:
        raise httpx.ConnectError(str(cert)) from cert
    except httpx.ConnectError as wrapped:
        return wrapped


def test_a_bad_record_mac_is_retried_and_typed_when_the_attempts_are_spent():
    error = ssl.SSLError(1, "[SSL: SSLV3_ALERT_BAD_RECORD_MAC] sslv3 alert bad record mac")
    assert not is_refusal(error)
    with pytest.raises(LLMConnectionError):
        raise_after_retries(error, "gemini", "m", "failed")


def test_a_failed_certificate_is_refused_at_once_and_typed():
    error = _certificate_failure()
    assert is_refusal(error)
    with pytest.raises(LLMConnectionError):
        raise_after_retries(error, "gemini", "m", "failed")
