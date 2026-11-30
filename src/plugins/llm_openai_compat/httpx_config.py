"""Configuration constants and timeout dataclass for the HTTPX OpenAI-compatible client."""

from __future__ import annotations

from dataclasses import dataclass

#: The longest Retry-After one retry sleeps. A longer ask raises at once, for the fallback chain.
MAX_RETRY_AFTER_SECONDS = 60.0

#: Self-heals one request may take on top of its attempts: one provider pin
#: released, one price wish dropped, two encrypted-reasoning strips, one
#: signature bypass.
_MAX_HEALS = 5


@dataclass
class HTTPXTimeoutConfig:
    """Fine-grained timeout configuration for HTTPX client."""

    connect: float = 30.0      # Connection establishment timeout (incl. TLS handshake)
    read: float = 180.0        # Read timeout (waiting for response data)
    write: float = 10.0        # Write timeout (sending request data)
    pool: float = 5.0          # Pool timeout (getting connection from pool)
