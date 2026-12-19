"""What the parts of the SDK client share: the lazily imported SDK modules, and how much of a
429's text is kept."""

from __future__ import annotations

import importlib
from typing import Any

#: How much of a 429's text the log and the debugger keep: it says which limit was hit (a per-minute throttle, a
#: day's quota, the account's credits) -- the only place that does.
_REASON_CHARS = 600


def _reason(error_str: str) -> str:
    return " ".join(error_str.split())[:_REASON_CHARS]


class _LazyModule:
    """A module imported on first attribute access.

    ``import google.genai`` costs about 1.1 s and 88 MB (measured 2026-09-04)
    and used to run at module import -- i.e. while an agent with a gemini_sdk
    profile was being BUILT, long before (and whether or not) it made a call.
    Every ``genai.X`` (gemini_sdk_client) and ``types.X`` (gemini_sdk_convert) goes through
    here; the annotations are strings (``from __future__ import annotations``) and never trigger it.
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._module = None

    def __getattr__(self, attr: str) -> Any:
        if self._module is None:
            self._module = importlib.import_module(self._name)
        return getattr(self._module, attr)
