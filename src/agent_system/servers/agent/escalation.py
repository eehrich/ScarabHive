"""Moves an agent that is stuck to its advanced LLM profile for a few steps.

A model that is stuck does not say so. The run loop goes by what it can see -- the tool-call loop detector fires, or
every tool call of several steps in a row returned an error -- and reports it here. Each trigger opens a window of
``rounds`` steps, then the agent goes back to its standard model; ``max_calls`` caps the advanced calls of the whole
run. This class only keeps the window and the budget.
"""

from __future__ import annotations

from typing import Optional


class StuckEscalator:
    """Window + budget bookkeeping for stuck-triggered model escalation."""

    def __init__(self, *, enabled: bool, rounds: int, max_calls: int) -> None:
        self.rounds = max(0, int(rounds))
        self.max_calls = max(0, int(max_calls))
        self.enabled = bool(enabled) and self.rounds > 0 and self.max_calls > 0
        self._remaining = 0   # advanced steps left in the current window
        self._used = 0        # advanced calls consumed this run

    @property
    def active(self) -> bool:
        """Whether an escalation window is currently open."""
        return self._remaining > 0

    def disable(self) -> None:
        """No escalation for the rest of the run. For an advanced client that cannot be built: only a call made on it
        shortens the window, so an open one would stay open and the build be tried again in every step."""
        self.enabled = False
        self._remaining = 0

    @property
    def calls_used(self) -> int:
        return self._used

    def consume(self) -> None:
        """Spend one advanced call of the open window; nothing without one. For a step whose call goes to the advanced
        client, also when a rate limit then moves it to a fallback."""
        if self._remaining > 0:
            self._remaining -= 1
            self._used += 1

    def trigger(self, reason: str) -> Optional[str]:
        """Report a sign of being stuck. *reason* when it opened a window of ``rounds`` steps (at most the budget that
        is left), None when escalation is off, a window is open already or the budget is spent."""
        if not self.enabled or self._remaining > 0 or self._used >= self.max_calls:
            return None
        self._remaining = min(self.rounds, self.max_calls - self._used)
        return reason if self._remaining > 0 else None
