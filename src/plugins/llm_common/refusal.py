"""Why a provider's content filter stopped an answer, in one line.

A client that reports ``finish_reason="content_filter"`` hands this next to it as the result key
``refusal``; the agent loop puts it into the error it raises for the filter
(agent_system/servers/agent/mixins/llm_loop/llm_call.py: _content_filter_as_error), so the log says
what tripped the filter, not only that one did.
"""
from __future__ import annotations

from typing import Any, Optional

# A refusal text is the model's own prose; the log line needs its gist, not an essay.
_MAX_CHARS = 500


def refusal_reason(*parts: Any) -> Optional[str]:
    """The non-empty parts (a native reason, a category, an explanation) joined, or None."""
    text = ": ".join(str(part).strip() for part in parts if part and str(part).strip())
    if not text:
        return None
    return text if len(text) <= _MAX_CHARS else text[:_MAX_CHARS - 1] + "…"
