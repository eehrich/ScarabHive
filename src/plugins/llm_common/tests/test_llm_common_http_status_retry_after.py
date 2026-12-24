"""How long a Retry-After header asks to wait: seconds, durations, an HTTP date (RFC 9110)."""
from datetime import datetime, timezone

import pytest

from plugins.llm_common.http_status import retry_after_seconds


@pytest.mark.parametrize("value,expected", [
    ("20", 20.0), ("1.5", 1.5), ("1.5s", 1.5), ("200ms", 0.2), ("6m0s", 360.0)])
def test_numbers_and_durations(value, expected):
    assert retry_after_seconds(value) == pytest.approx(expected)


@pytest.mark.parametrize("value", [None, "", "soon", "inf", "nan", "-5", 12])
def test_unusable_is_no_hint(value):
    assert retry_after_seconds(value) is None


def test_http_date_is_read_against_now():
    now = datetime(2026, 10, 21, 7, 27, 30, tzinfo=timezone.utc)
    assert retry_after_seconds("Wed, 21 Oct 2026 07:28:00 GMT", now=now) == 30.0
    assert retry_after_seconds("Wed, 21 Oct 2026 07:00:00 GMT", now=now) == 0.0


def test_cap():
    assert retry_after_seconds("3600", cap=60) == 60
