"""The hysteresis mark: where the last run of a rewriting layer left a session.

Split out of hooks.py, with the two decisions engineer_context takes on it:
moving its base (_update_base) and holding a run back (_hold_decision).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, cast

from .compaction import CompactionConfig


@dataclass
class _HysteresisMark:
    """Where the last run of a rewriting layer left a session.

    ``tokens`` is the base growth is measured from. It stays None until the
    next call measures the compacted context, and a smaller reading lowers it.
    Taking it from the run itself mixed two scales: the hook measures the
    provider's prompt tokens where it can, the run reports original minus
    ESTIMATED savings — off by 30 % of the context on a provider that counts
    30 % more, enough to release the hold on the very next call. And a base
    that never came down (the context shrank through context_summarizer, or an
    inline image the estimate counts at 250k tokens was evicted) held every
    layer until the context was back above the old base.

    ``level`` is the deepest layer that was due when that run started
    (_due_level). A deeper one becoming due is new work, not a repeat, and
    passes the hold.

    ``stale_readings`` counts readings that could not set the base because the
    provider count was stale. A stale reading happens at most once per LLM call
    — each call records fresh usage — so a second one in a row means nothing is
    recorded any more, and the estimate becomes the base: without one, growth
    counts as zero and a level-3 mark would hold every layer for good. Such a
    base is ``provisional``: it is on the estimate's scale, so the next whole
    reading replaces it instead of being measured against it — a provider that
    counts 30 % more would otherwise release the hold with no growth at all.
    """

    level: int
    tokens: int | None = None
    stale_readings: int = 0
    provisional: bool = False
    #: The run left the session over max_messages (Pre-Layer P could not take
    #: enough: the rest is protected). Over the limit only a mark without it
    #: is passed, or every call ran P and a trial again.
    over_limit: bool = False
    #: The run that set the mark was one the window forced (window_is_tight).
    #: A mark without it does not hold such a run back: a run thrown away as
    #: too shallow at 78 % of the window held the forced one until the reading
    #: stood at 99 % (measured on a 128k model: the gap from
    #: force_above_window_share to the window's end is smaller than
    #: min_tokens_between_compactions).
    forced: bool = False


def _due_level(tokens: int, cfg: CompactionConfig) -> int:
    """The deepest layer whose threshold ``tokens`` has reached, 0 for none."""
    return max((level for level, threshold in ((1, cfg.layer1_threshold),
                                               (2, cfg.layer2_threshold),
                                               (3, cfg.layer3_threshold))
                if tokens >= threshold), default=0)


def _update_base(mark: _HysteresisMark, gate_tokens: int, reading_is_whole: bool) -> None:
    """Move the base of ``mark`` to this reading, in place (see _HysteresisMark).

    The caller skips readings of part of the picture (the compact tool's); a
    stale provider count arrives here as ``reading_is_whole=False``.
    """
    if reading_is_whole:
        if mark.tokens is None or mark.provisional or gate_tokens < mark.tokens:
            mark.tokens = gate_tokens
            mark.provisional = False
    elif mark.tokens is None:
        mark.stale_readings += 1
        if mark.stale_readings >= 2:
            mark.tokens = gate_tokens
            mark.provisional = True


class _HoldDecision(NamedTuple):
    """Whether the hysteresis holds the rewriting layers back, and why (growth against hold)."""

    held: bool
    growth: int | None
    hold: int | None


def _hold_decision(
    mark: _HysteresisMark | None,
    gate_tokens: int,
    cfg: CompactionConfig,
    *,
    window_tight: bool,
    context_window: int | None,
    is_manual: bool,
    bytes_exceeded: bool,
    cache_cold: bool,
    over_message_limit: bool,
) -> _HoldDecision:
    """Hysteresis (min_tokens_between_compactions), decided on the mark engineer_context read once, before the gate's awaits.

    ``growth`` and ``hold`` are None without a mark; nothing is held then.
    """
    # Hysteresis (min_tokens_between_compactions): after a run of the
    # layers that rewrite messages, the next waits until the context has
    # grown by that many tokens — unless a deeper layer has become due
    # since. Never for a manual run or the byte limit. The media passes
    # used to bypass the old time limit ENTIRELY -- and took the token
    # layers along, so with always_compact_media on (production) the
    # limit never held at all. Under min_reduction the strategy holds
    # them with the layers (compact: rewrite_layers=False).
    growth = None
    hold = None
    held = False
    if mark is not None:
        # No base yet (only partial readings since the run): no growth.
        growth = 0 if mark.tokens is None else gate_tokens - mark.tokens
        hold = cfg.min_tokens_between_compactions
        # A run the window forced that did not get the context out of
        # the tight part is tried again once half of what is left of
        # the window is used up: above force_above_window_share there
        # is less room than the hold (128k: 19200 against 20000), and
        # the next forced run came past the window's end.
        if window_tight and mark.forced and mark.tokens is not None:
            # (window_is_tight is False without a window, so there is one here.)
            hold = min(hold, max(0, cast(int, context_window) - mark.tokens) // 2)
        # Never over max_messages either: a media-only run thrown away
        # sets the mark too, and Pre-Layer P must run before the
        # summarizer's message limit -- unless the run that set it was
        # over the limit as well, and P could not get under it.
        held = (not is_manual and not bytes_exceeded and not cache_cold
                and not (over_message_limit and not mark.over_limit)
                and growth < hold
                and _due_level(gate_tokens, cfg) <= mark.level
                and (mark.forced or not window_tight))
    return _HoldDecision(held, growth, hold)
