"""What the chat's turns use: tokens and what they cost.

Per call as the turn sees them (TurnUsage), added up over the chat
(_merge_totals) and shown as the footer under every answer and at the end
(_format_usage); /costs asks the usage tracker instead, which also sees what
sub-agents spent.
"""
from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Optional

from agent_system.chat_actions import live_context_window
from ...llm.pricing import normalize_usage, resolve_call_cost
from . import display
from .interruptible import _run_interruptible

if TYPE_CHECKING:
    from .context import _ChatContext
    from .display import ChatRenderer
    from .repl import _Repl

logger = logging.getLogger(__name__)


def _short(n: float) -> str:
    """A token count the way the footer and /costs print it: 1.2k from a thousand on."""
    return f"{n / 1000:.1f}k" if n >= 1000 else f"{int(n)}"


def _call_pricing_key(agent: Any, override: Any = None,
                      event: Any = None) -> tuple[Optional[str], bool]:
    """(model, is_batch) of the client that just ran -- read per call.

    The event names the model that answered (a fallback runs on neither the
    override nor the agent's own client). Without that the override comes
    first: ``agent.llm`` stays the agent's own under --llm and /model.
    """
    model = event.get("model") if isinstance(event, dict) else None
    if isinstance(model, str) and model:
        return model, event.get("batch") is True
    client = override or getattr(agent, "llm", None)
    model = getattr(client, "model", None)
    # Who answered, not which client ran: a batch client's sync fallback is
    # priced in full.
    return (str(model) if model else None,
            getattr(client, "last_was_batch", None) is True)


def _merge_totals(total: dict, turn: dict) -> None:
    """Fold a finished turn's already-resolved totals into the session sum."""
    for key in ("prompt_tokens", "completion_tokens", "cached_tokens",
                "cache_write_tokens", "cost", "cost_unpriced_calls"):
        value = turn.get(key)
        if isinstance(value, (int, float)):
            total[key] = total.get(key, 0) + value
    if turn.get("cost_is_estimate"):
        total["cost_is_estimate"] = True


def _accumulate_usage(total: dict, usage: Any, model: Optional[str] = None,
                      is_batch: bool = False) -> None:
    """Add one LLM call's usage and its cost into the running total.

    The cost is resolved per call, not once over the summed tokens: a session
    can span several models, one billed and another estimated.
    """
    if not isinstance(usage, dict):
        return
    call = normalize_usage(usage)
    total["prompt_tokens"] = total.get("prompt_tokens", 0) + call.prompt_tokens
    total["completion_tokens"] = (
        total.get("completion_tokens", 0) + call.completion_tokens)
    total["cached_tokens"] = total.get("cached_tokens", 0) + call.cached_tokens
    total["cache_write_tokens"] = (
        total.get("cache_write_tokens", 0) + call.cache_write_tokens)

    cost, estimated = resolve_call_cost(usage, model, is_batch=is_batch)
    if cost is not None:
        total["cost"] = total.get("cost", 0.0) + cost
        # One estimated call makes the sum an estimate.
        total["cost_is_estimate"] = total.get("cost_is_estimate", False) or estimated
    else:
        # Price unknown: the total is incomplete and has to say so.
        total["cost_unpriced_calls"] = total.get("cost_unpriced_calls", 0) + 1


class TurnUsage:
    """What the LLM calls of one turn used, counted from the events of its run."""

    def __init__(self, agent: Any, llm_override: Any = None) -> None:
        self._agent = agent
        self._override = llm_override
        #: The running total. One dict for the whole turn: a turn cancelled from outside never returns, and what
        #: its calls cost is read here.
        self.totals: dict = {}
        self._last: Any = None  # the usage of the last call that reported one
        self._ran_on: Optional[tuple[Optional[str], bool]] = None  # who answered that call

    def call(self, event: dict) -> None:
        """Count the call a ``thinking_complete`` reports. One without usage changes nothing: taken for the last
        call, it would re-price the one before it and hide that the final event repeats it."""
        usage = event.get("usage")
        if usage is None:
            return
        self._last = usage
        self._ran_on = _call_pricing_key(self._agent, self._override, event)
        _accumulate_usage(self.totals, usage, *self._ran_on)

    def final(self, event: dict) -> None:
        """The ``final`` event repeats the last call's usage; anything else on it is a call of its own. It names no
        model, the last call's does."""
        usage = event.get("usage")
        if usage is None or usage == self._last:
            return
        self._last = usage
        _accumulate_usage(self.totals, usage,
                          *(self._ran_on or _call_pricing_key(self._agent, self._override, event)))

    def context(self) -> dict:
        """How full the window is: ``context_tokens`` and ``context_window``, each only where it is known.

        The last call's prompt and what it answered, not the sum of the calls: each one sends the history again. A
        client that ran a conversation of its own (a coding CLI) says that its counts are none of this one's size.
        """
        fill = {}
        if self._last is not None and self._last.get("reflects_context") is not False:
            call = normalize_usage(self._last)
            fill["context_tokens"] = call.prompt_tokens + call.completion_tokens
        # A fallback answered on a client whose window nobody here knows: against this one's the fill would be false.
        window = live_context_window(self._agent, self._override)
        model = getattr(self._override or getattr(self._agent, "llm", None), "model", None)
        if window and (self._ran_on is None or self._ran_on[0] in (None, model)):
            fill["context_window"] = window
        return fill


def _format_usage(totals: dict, elapsed: float, sym: dict,
                  context: Optional[tuple[int, Optional[int]]] = None) -> str:
    """One dim footer line: context fill, tokens, cache hit rate, cost, time.

    An estimated total carries a leading ~, and calls whose price could not be
    determined are named. `context` is (tokens_in_window, window_size) for a
    single turn, None for the session total.
    """
    prompt = totals.get("prompt_tokens", 0) or 0
    completion = totals.get("completion_tokens", 0) or 0
    cached = totals.get("cached_tokens", 0) or 0
    written = totals.get("cache_write_tokens", 0) or 0

    parts = []
    if context:
        used, window = context
        if window:
            parts.append(f"ctx {_short(used)}/{window // 1000}k "
                         f"({used * 100 // window}%)")
        else:
            parts.append(f"ctx {_short(used)}")

    if prompt or completion:
        head = f"{sym['up']}{_short(prompt)}"
        # Shown at 0% too: then the prefix cache is not being hit. Writes are
        # named because the first turn of a working cache reads 0% as well.
        if prompt:
            rate = f"{cached * 100 // prompt}% cached"
            if written:
                rate += f", +{_short(written)} written"
            head += f" ({rate})"
        parts.append(f"{head} {sym['down']}{_short(completion)}")

    cost = totals.get("cost")
    if cost is not None:
        marker = "~$" if totals.get("cost_is_estimate") else "$"
        text = f"{marker}{cost:.4f}"
        unpriced = totals.get("cost_unpriced_calls", 0)
        if unpriced:
            text += f" +{unpriced} unpriced"
        parts.append(text)

    mins, secs = divmod(int(elapsed), 60)
    parts.append(f"{mins}m{secs:02d}s" if mins else f"{secs}s")
    # Output speed, per turn only (`context` marks one): a session's elapsed
    # time includes the person thinking and typing.
    if context and completion and elapsed > 0:
        parts.append(f"{completion / elapsed:.0f} tok/s")
    return sym["sep"].join(parts)


def _usage_tracker(ctx: "_ChatContext") -> Any:
    """The registered context_usage_tracker's UsageTracker, or None.

    The only source that also sees sub-agent calls: they run in sub-sessions of
    their own and never appear in this agent's run_events stream.
    """
    registry = getattr(ctx.agent, "registry", None)
    if registry is None:
        return None
    try:
        server = registry.get("context_usage_tracker")
    except Exception:
        logger.debug("Usage tracker not registered", exc_info=True)
        return None
    tracker = getattr(server, "tracker", None)
    return tracker if hasattr(tracker, "get_statistics") else None


def _show_costs(ctx: "_ChatContext", renderer: ChatRenderer, loop: asyncio.AbstractEventLoop) -> None:
    """Session cost including sub-agents, from the usage tracker.

    Which sessions count is the tracker's word (UsageTracker.session_tree), the
    same the browser's /costs gets: everything below this one in the session store.
    """
    tracker = _usage_tracker(ctx)
    if tracker is None:
        print("The context_usage_tracker plugin is not active -- no per-call "
              "records to add up.")
        print(f"This chat's own turns: {_format_usage(ctx.total_usage, 0, renderer.sym)}")
        return
    finished, tree = _run_interruptible(
        loop, tracker.session_tree(ctx.session_manager, ctx.session_user, ctx.session_id),
        "reading the sub-agent sessions")
    if not finished:
        return
    try:
        stats = tracker.get_statistics(session_id=ctx.session_id, tree=tree)
    except Exception as e:
        logger.error("Failed to read usage statistics: %s", e, exc_info=True)
        display._say(f"Could not read usage statistics: {e}")
        return
    totals = (stats or {}).get("totals")
    if not totals:
        print("No LLM calls recorded for this session yet.")
        return

    known = totals.get("cost_known_calls", 0)
    estimated = totals.get("cost_estimated_calls", 0)
    samples = (stats.get("timespan") or {}).get("sample_count", 0)
    # Calls without a price, named: the total is not complete.
    unpriced = max(0, samples - known)

    print(renderer._colored(f"Session {ctx.session_id} (incl. sub-agents):", "1;36"))
    renderer.println(
        f"  calls        {samples}"
        + (f"  ({estimated} estimated)" if estimated else ""), color="90")
    renderer.println(
        f"  tokens       {renderer.sym['up']}{_short(totals.get('prompt_tokens', 0))}"
        f"  {renderer.sym['down']}{_short(totals.get('completion_tokens', 0))}"
        f"  cache {totals.get('cache_hit_rate', 0.0):.0f}%", color="90")
    marker = "~$" if estimated else "$"
    cost_color = "1;33" if (estimated or unpriced) else "1;32"
    renderer.println(f"  cost         {marker}{totals.get('cost', 0.0):.4f}"
                     + (f"  ({unpriced} unpriced)" if unpriced else ""), color=cost_color)
    renderer.commit()
    if estimated:
        print(renderer._colored("  ~ = estimated from config/llm_pricing.yaml, not provider billing", "90"))


def _on_costs(repl: _Repl, payload: str) -> None:
    _show_costs(repl.ctx, repl.renderer, repl.loop)
