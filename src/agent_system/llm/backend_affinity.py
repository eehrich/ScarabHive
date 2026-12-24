"""The backend a gateway last chose for an agent type, per model.

A gateway such as OpenRouter serves one model from several backends, and a prompt cache lives on one of them. Within a
run the history names it (``served_by`` on the assistant turns). A run's first call has no history, yet its
instructions and tools are those of every other run of its agent type: the backend that lately served that type holds
them.

Only the gateway's own choices are remembered (LLMClient._notify_post_response). An answer from a backend we pinned is
no news: remembered, one failover to a dearer backend would hold every later run of the type there. So the window
counts from the last free choice, and a busy type starts one run without a pin when it is over.

Process-wide and keyed by the agent type, because parallel sub-agents of one type use clients of their own. Nothing is
persisted: after a restart the first call of each type follows the configured order. docs/caching_systems.md, "Which
backend holds the prefix".
"""
from __future__ import annotations

import time
from typing import Optional

#: Window in minutes when a model entry sets none: after about half an hour the cache is cold on every backend.
DEFAULT_WINDOW_MINUTES = 30.0

_last: dict[tuple[str, str], tuple[str, float]] = {}


def remember(agent: str, model: str, backend: str) -> None:
    """Note that the gateway chose *backend* for *agent*'s call to *model* just now."""
    _last[(agent, model)] = (backend, time.monotonic())


def recent(agent: Optional[str], model: Optional[str],
           window_minutes: Optional[float]) -> Optional[str]:
    """The backend chosen for *agent* on *model* within the window, else None.

    ``window_minutes`` None means the default; 0 or less turns it off.
    """
    if not agent or not model:
        return None
    window = DEFAULT_WINDOW_MINUTES if window_minutes is None else window_minutes
    entry = _last.get((agent, model))
    if entry is None or window <= 0 or time.monotonic() - entry[1] > window * 60:
        return None
    return entry[0]


def forget(agent: Optional[str], model: Optional[str]) -> None:
    """Drop what is remembered: that backend just refused this agent's call."""
    if agent and model:
        _last.pop((agent, model), None)


def clear() -> None:
    """Forget every backend (test isolation)."""
    _last.clear()
