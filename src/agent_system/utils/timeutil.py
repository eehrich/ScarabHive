"""Reading the timestamps the system writes: ISO 8601 strings, in UTC."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional


def parse_iso_utc(value: Any) -> Optional[datetime]:
    """*value* as an aware datetime in UTC, or None when it is not a timestamp.

    *value* is an ISO 8601 string or a datetime already. One without a zone is taken to be UTC -- what every
    writer here means by it; one with another offset is converted. None, an empty string, anything else, a string
    that is no timestamp, and one whose UTC time no datetime can hold all give None.
    """
    try:
        parsed = datetime.fromisoformat(value) if isinstance(value, str) else value
        if not isinstance(parsed, datetime):
            return None
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None
