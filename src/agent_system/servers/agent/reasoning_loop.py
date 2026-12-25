"""Detects a model whose thinking goes round in circles, so that the call can be aborted and asked again.

Judged by repetition in a sliding window, not by time or tokens: the longest calls are often healthy. A window, not the
whole text, because the healthy beginning hides a loop that starts late. How the numbers were found, and what the
detector cannot see: docs/_arch_agent_architecture.md, "Repeated Thinking".
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class ReasoningLoopError(Exception):
    """A call's thinking repeats itself. Not an LLM error: nothing is wrong with the model or the request, so the run
    loop asks the same model once more instead of switching profiles."""

    def __init__(self, reason: str, *, characters: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.characters = characters


class ReasoningLoopDetector:
    """Watches the thinking of one LLM call: ``record`` every delta, and abort the call when it gives a reason.

    Off (``record`` gives None) when disabled, and with settings that could never fire: a threshold outside (0, 1],
    a window for fewer than four pieces.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        repetition_threshold: float = 0.5,
        window_chars: int = 20_000,
        check_every_chars: int = 10_000,
        shingle_chars: int = 60,
        stride_chars: int = 10,
    ) -> None:
        """*repetition_threshold* is the share of repeated pieces that counts as a loop, in the last *window_chars*
        characters, looked at every *check_every_chars* new ones. A piece is *shingle_chars* long and begins every
        *stride_chars*. The five belong together: another piece length or stride changes what the threshold means.
        """
        self.repetition_threshold = float(repetition_threshold)
        self.window_chars = int(window_chars)
        self.check_every_chars = int(check_every_chars)
        self.shingle_chars = int(shingle_chars)
        self.stride_chars = max(1, int(stride_chars))
        self.enabled = (
            bool(enabled)
            and 0.0 < self.repetition_threshold <= 1.0
            and self.window_chars >= self.shingle_chars * 4
            and self.check_every_chars > 0
        )
        self._chunks: list[str] = []
        self._buffered = 0      # characters in _chunks
        self._since_check = 0   # characters since the last measurement
        self._fired = False
        self._total = 0

    @property
    def characters_seen(self) -> int:
        """All the thinking of the call, in characters."""
        return self._total

    def record(self, delta: str) -> Optional[str]:
        """Take one delta of the thinking. The reason to abort, once; None before and after."""
        if not self.enabled or self._fired or not delta:
            return None
        self._chunks.append(delta)
        self._buffered += len(delta)
        self._since_check += len(delta)
        self._total += len(delta)
        if self._since_check < self.check_every_chars:
            return None
        if self._buffered < self.window_chars:
            # Only a full window is judged: the beginning of a healthy run (headers, lists) repeats itself most.
            self._since_check = 0
            return None

        window = "".join(self._chunks)[-self.window_chars:]
        # What lies before the window is never read again
        self._chunks = [window]
        self._buffered = len(window)
        self._since_check = 0

        score = self._repetition(window)
        if score < self.repetition_threshold:
            return None
        self._fired = True
        return (f"thinking repeats itself ({score:.2f} of the last "
                f"{self.window_chars} characters, threshold "
                f"{self.repetition_threshold:.2f})")

    def _repetition(self, text: str) -> float:
        """The share of pieces that repeat an earlier one: 0.0 all different, towards 1.0 a loop.

        Two pieces match only where their distance is a multiple of the loop's period, so the stride decides which
        periods can be seen: a coarse one is blind to long periods that share no factor with it, and with a stride of
        1 healthy thinking scores too high for any threshold.
        """
        width = self.shingle_chars
        if len(text) < width * 4:
            return 0.0
        pieces = [text[i:i + width]
                  for i in range(0, len(text) - width, self.stride_chars)]
        if not pieces:
            return 0.0
        return 1.0 - len(set(pieces)) / len(pieces)


# For loops whose period the short window cannot span. Checked less often, because a check reads ten times as much.
LONG_WINDOW_CHARS = 200_000
LONG_CHECK_EVERY_CHARS = 50_000


def build_detectors(
    *, enabled: bool = True, repetition_threshold: float = 0.5,
) -> list[ReasoningLoopDetector]:
    """The detectors one call is watched with; every delta goes to each.

    Two windows, not one large one: a window judges only once it is full, and the short one finds most loops long
    before that. Of the settings only the threshold is configurable: it was measured for this geometry.
    """
    return [
        ReasoningLoopDetector(
            enabled=enabled, repetition_threshold=repetition_threshold),
        ReasoningLoopDetector(
            enabled=enabled, repetition_threshold=repetition_threshold,
            window_chars=LONG_WINDOW_CHARS,
            check_every_chars=LONG_CHECK_EVERY_CHARS),
    ]
