from __future__ import annotations

import uuid


def short_id(length: int = 10) -> str:
    """A random id of ``length`` characters: base36 up to 12, hex above that (32 at most)."""
    if length <= 12:
        return short_id_base36(length)
    return uuid.uuid4().hex[:length]


def short_id_base36(length: int = 10) -> str:
    """A random id of ``length`` characters out of 0-9 and a-z."""
    n = uuid.uuid4().int
    alphabet = "0123456789abcdefghijklmnopqrstuvwxyz"
    out: list[str] = []
    while n and len(out) < length:
        n, r = divmod(n, 36)
        out.append(alphabet[r])
    return ''.join(reversed(out)) or '0'


def short_hash(text: str, length: int, errors: str = "strict") -> str:
    """The first *length* hex digits of the SHA-256 of *text*, encoded as UTF-8 with *errors*.

    A fingerprint, not a secret: what a cache key or a log may carry in place of a value.
    """
    import hashlib
    return hashlib.sha256(text.encode("utf-8", errors)).hexdigest()[:length]
