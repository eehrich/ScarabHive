"""Hook dispatch for the clients the agent loop does not wire.

A chat client gets its hooks from the agent that owns it (``wire_llm_hooks``). A speech, image or decisions client is
called directly, from a plugin, a job or a script, so it tells the global registry itself: without that the message
debugger and every other hook consumer do not see these calls.

One function per phase. The clients differ in what they fill in (audio seconds, tokens, a cost), not in how it is
dispatched; what only one kind knows travels in ``metadata``.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

#: ``provider:phase:error type`` of the failures already reported at WARNING. Nothing clears this, so a consumer that
#: fails now and then the same way (a locked database) looks quieter than it is: the price of not flooding the log.
_reported_failures: set = set()


def current_request_id() -> str:
    """The run this call belongs to, "" outside one: a None would reach a consumer's table as NULL."""
    try:
        from agent_system.tools.status import current_request_id as _var
        return _var.get() or ""
    except Exception:
        return ""


def report_failure(provider: str, phase: str, error: Exception) -> None:
    """A hook consumer or the dispatch raised, and the call goes on without it: say so once at WARNING. At DEBUG alone
    nobody notices that the message debugger and the cost and latency consumers see nothing any more."""
    marker = f"{provider}:{phase}:{type(error).__name__}"
    if marker in _reported_failures:
        logger.debug("%s hook error (%s): %s", phase, provider, error)
        return
    _reported_failures.add(marker)
    logger.warning(
        "%s hooks are NOT being dispatched for provider=%s (%s: %s) — "
        "message_debugger and every other hook consumer are blind to these "
        "calls. Reported once per provider, phase and error type.",
        phase, provider, type(error).__name__, error)


async def notify_request(
    *,
    provider: str,
    model: str,
    url: str,
    payload: Optional[dict] = None,
    session_id: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Fire PRE_LLM_REQUEST for a call no agent is wiring."""
    await _dispatch(
        "PRE_LLM_REQUEST", provider=provider, model=model, url=url,
        session_id=session_id, metadata=metadata,
        llm_request_payload=payload,
    )


async def notify_response(
    *,
    provider: str,
    model: str,
    url: str,
    duration_ms: float = 0.0,
    response_data: Optional[dict] = None,
    usage: Optional[dict] = None,
    session_id: str = "",
    error: Optional[str] = None,
    finish_reason: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Fire POST_LLM_RESPONSE with a result or an error.

    Call it for every way a call can end, the failed ones included: a request
    without an answer looks to a consumer like a call that still runs.

    A ``usage`` sent together with an ``error`` is booked as spend by
    context_usage_tracker: pass one only when the call was billed (an answer
    the client refused afterwards), never on a retry -- the retry that
    succeeds reports its own, and the same call would count twice.
    """
    await _dispatch(
        "POST_LLM_RESPONSE", provider=provider, model=model, url=url,
        session_id=session_id, metadata=metadata,
        llm_response_data=response_data,
        llm_usage=usage,
        llm_duration_ms=duration_ms,
        llm_error=error,
        llm_finish_reason=finish_reason or ("stop" if not error else None),
    )


async def _dispatch(
    hook_name: str, *, provider: str, model: str, url: str, session_id: str,
    metadata: Optional[Dict[str, Any]], **fields: Any,
) -> None:
    """Tell the global registry; a hook consumer that raises must not fail the call (``report_failure``)."""
    try:
        from agent_system.core.request_context import current_run_user, get_request_user
        from agent_system.hooks import HookContext, HookType, get_hook_registry

        hook_type = getattr(HookType, hook_name)
        request_id = current_request_id()
        context = HookContext(
            hook_type=hook_type,
            request_id=request_id,
            session_id=session_id,
            # The user of the run it is made in, else the one its id was registered
            # under; outside a run, nobody's.
            user_id=current_run_user.get() or (get_request_user(request_id, default=None) if request_id else None),
            # No agent: that is exactly what marks these calls for the
            # consumers that must not count them twice (a hook on
            # POST_LLM_RESPONSE sees chat calls as well).
            agent=None,
            agent_name=provider,
            llm_provider=provider,
            llm_model=model,
            llm_request_url=url,
            llm_is_streaming=False,
            metadata={"timestamp_ms": time.time() * 1000, **(metadata or {})},
            **fields,
        )
        await get_hook_registry().execute_hooks(hook_type, context)
    except Exception as e:
        report_failure(provider, hook_name.lower(), e)
