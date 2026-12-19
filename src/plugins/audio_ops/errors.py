"""The error every audio operation reports, and the seconds check of its parameters."""

from __future__ import annotations

import math
from typing import Any


class AudioOpsError(Exception):
    """Base exception for audio operations."""
    
    def __init__(self, message: str, error_type: str = "AudioOpsError", details: dict | None = None):
        super().__init__(message)
        self.error_type = error_type
        self.details = details or {}


def _seconds(value: Any, key: str) -> float:
    """A time in seconds from the model, or a ValidationError naming the parameter.

    float() on its own answered "could not convert string to float" as a ValueError, and let
    "nan" through every range check below it."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        seconds = math.nan
    if not math.isfinite(seconds):
        raise AudioOpsError(f"{key} must be a number of seconds, got {value!r}", "ValidationError", {key: value})
    return seconds
