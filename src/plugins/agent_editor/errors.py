"""The one failure the store raises: a message and the HTTP status to answer with."""
from __future__ import annotations

from pydantic import ValidationError


class StoreError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def error_text(error: Exception) -> str:
    """A validation error as `loc: msg` lines, anything else as its message."""
    if isinstance(error, ValidationError):
        return "\n".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())
    return str(error)
