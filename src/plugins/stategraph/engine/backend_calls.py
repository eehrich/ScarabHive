"""What one outside call carries besides its answer: the meter of its LLM spend, the protection
of a finally activity's request, and the redaction of injected values from what it returns."""

from __future__ import annotations

import collections
import contextvars
import fnmatch
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from .activity import ActivityRun

#: The shortest injected value _redact hides wherever it appears.
REDACT_MIN = 8


def _redact(result: Any, tool: str, inject_params: dict[str, dict[str, Any]]) -> Any:
    """Injected values never reach the journal, even when a tool echoes its arguments."""
    # a value worth hiding: text or a number of some length -- an empty one (an unset ${VAR}) would put
    # "[redacted]" between every character, a short one (5, "true") would garble every text that holds it (API-11)
    secrets = {str(v) for pattern, extra in inject_params.items() if fnmatch.fnmatchcase(tool, pattern)
               for v in (extra or {}).values()
               if isinstance(v, (str, int, float)) and not isinstance(v, bool) and len(str(v)) >= REDACT_MIN}
    if not secrets:
        return result

    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: scrub(v) for k, v in value.items()}
        if isinstance(value, list):
            return [scrub(v) for v in value]
        if isinstance(value, str):
            for secret in secrets:
                value = value.replace(secret, "[redacted]")
        return value

    return scrub(result)


#: The meter of the call activity whose function runs now (CallKind): every LLM call made under it -- by the function,
#: by the code it calls (a caller's pipeline), by a tool it runs -- adds to it (hooks.StateGraphHooks on
#: post_llm_response). The context var goes along into tasks the function starts and into its worker thread.
CALL_SPEND: contextvars.ContextVar[Optional["_Spend"]] = contextvars.ContextVar("stategraph_call_spend",
                                                                                default=None)


class _Spend:
    """What an agent run cost: its LLM calls and its sub-agents' (their events come as ``sub_run``), each priced by
    the core's rule -- the provider's billed cost wins, else the price table's estimate. A final event repeats its
    run's last call: it counts only when it differs (the CLI counts so). LLM calls a tool makes itself are not in
    the run's events and not in here."""

    def __init__(self, model: Optional[str]) -> None:
        self.models: dict[str, Optional[str]] = {"": model}  # by run: "" the agent's own, else a sub-agent's run id
        self.batch: dict[str, bool] = {}
        self.last: dict[str, Any] = {}
        self.tokens = {"prompt": 0, "completion": 0, "cached": 0}
        self.cost = 0.0
        self.estimated = False
        self.unpriced = 0
        #: the calls counted last (hooks.py): each stategraph instance registers the hook and gets its own copy
        #: of the call's context -- one call must count once, also while parallel calls interleave their hooks
        self.counted: collections.deque = collections.deque(maxlen=64)

    def add(self, event: dict[str, Any]) -> None:
        run = ""
        if event.get("type") == "sub_run" and isinstance(event.get("event"), dict):
            run, event = str(event.get("run_id") or "?"), event["event"]
        kind, usage = event.get("type"), event.get("usage")
        if kind not in ("thinking_complete", "final") or not isinstance(usage, dict):
            return
        if kind == "final" and usage == self.last.get(run):
            return
        if kind == "thinking_complete" and isinstance(event.get("model"), str) and event["model"]:
            self.models[run] = event["model"]  # a final names no model, nor a batch: its run's last call does
            self.batch[run] = event.get("batch") is True
        self.last[run] = usage
        self.add_call(usage, self.models.get(run), is_batch=self.batch.get(run, False))

    def add_call(self, usage: dict[str, Any], model: Optional[str], *, is_batch: bool = False) -> None:
        """One LLM call, priced by the core's rule (what the tracker books for it)."""
        from agent_system.llm.pricing import normalize_usage, resolve_call_cost

        call = normalize_usage(usage)
        self.tokens["prompt"] += call.prompt_tokens
        self.tokens["completion"] += call.completion_tokens
        self.tokens["cached"] += call.cached_tokens
        cost, estimated = resolve_call_cost(usage, model, is_batch=is_batch)
        if cost is None:
            self.unpriced += 1
            return
        self.cost += cost
        self.estimated = self.estimated or estimated

    def into(self, meta: dict[str, Any]) -> None:
        """Add to the activity's meta: a feedback round's run adds to the rounds before it."""
        tokens = meta.setdefault("tokens", {"prompt": 0, "completion": 0, "cached": 0})
        for key, value in self.tokens.items():
            tokens[key] = tokens.get(key, 0) + value
        meta["cost"] = round((meta.get("cost") or 0.0) + self.cost, 6)
        if self.models.get(""):
            meta["model"] = self.models[""]
        if self.estimated:
            meta["cost_is_estimate"] = True
        if self.unpriced:  # the cost leaves these out: no billed figure, no price for their model
            meta["cost_unpriced_calls"] = meta.get("cost_unpriced_calls", 0) + self.unpriced


def _protect(act: "ActivityRun", request_id: str) -> None:
    """A finally or close activity's request runs to its end (§3.10): no cancel of the requests around it cuts it --
    a terminate of its run, nor a cancel of the caller's request tree above the run; only the platform's forced
    cancel after the cleanup timeout does."""
    if act.finalizer:
        from agent_system.core.cancellation import get_cancellation_manager

        get_cancellation_manager().protect(request_id)


def _unprotect(act: "ActivityRun", request_id: str) -> None:
    if act.finalizer:
        from agent_system.core.cancellation import get_cancellation_manager

        get_cancellation_manager().unprotect(request_id)
