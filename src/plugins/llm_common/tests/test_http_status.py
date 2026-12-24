"""Which statuses are worth another attempt."""
from plugins.llm_common.http_status import RETRYABLE_STATUS


def test_the_transient_cloudflare_codes_are_in_it():
    """520-524 are Cloudflare's, not the origin's: always worth another try."""
    assert {520, 521, 522, 523, 524} <= RETRYABLE_STATUS
    assert 400 not in RETRYABLE_STATUS and 401 not in RETRYABLE_STATUS, (
        "a refusal repeated is only time burned")
