"""``Agent.run_events()`` read to its end, for a caller that waits for the run instead of showing it."""
from __future__ import annotations

import inspect
import logging
import uuid
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Union

import anyio

from ...core.session_ids import EPHEMERAL_SESSION_PREFIX
from ...llm.models import ChatMessage, task_text
from .refusals import refused_before_the_run

if TYPE_CHECKING:
    from .server import Agent

logger = logging.getLogger(__name__)


@dataclass
class RunOutcome:
    """What a run did and how it ended, told by its events (``take`` each of them)."""

    #: The tool calls: ``server``, ``action``, ``params``, and ``result`` for one that was answered.
    calls: list[dict[str, Any]] = field(default_factory=list)
    #: The messages of its errors, one that raised out of it included.
    errors: list[Any] = field(default_factory=list)
    #: The events it ended with, None for one that never came.
    final: Optional[dict[str, Any]] = None
    error: Optional[dict[str, Any]] = None
    cancelled: Optional[dict[str, Any]] = None
    #: cancellation.SHUTDOWN: the caller resumes the run, it did not end -- whichever event says so.
    cancel_reason: Optional[str] = None

    def take(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if event.get("cancel_reason"):
            self.cancel_reason = event["cancel_reason"]
        if kind == "tool_call":
            self.calls.append({"server": event.get("server"), "action": event.get("action"),
                               "params": event.get("params", {})})
        elif kind == "tool_result":
            called = (event.get("server"), event.get("action"))
            for call in reversed(self.calls):
                if (call["server"], call["action"]) == called and "result" not in call:
                    call["result"] = event.get("result")
                    break
        elif kind == "final":
            self.final = event
        elif kind == "cancelled":
            self.cancelled = event
        elif kind == "error":
            self.error = event
            self.errors.append(event.get("message"))

    @property
    def answer(self) -> str:
        """The text the run ended with, "" for one that gave none."""
        return (self.final or {}).get("summary") or ""

    def failure(self) -> Optional[dict[str, Any]]:
        """The answer of a tool whose run gave none -- ``status`` error or cancelled, ``error``, and the
        ``error_type`` the run named; None for a run that answered."""
        if self.cancelled is not None:
            return {"status": "cancelled", "cancelled": True,
                    "error": f"Task cancelled at step {self.cancelled.get('step', '?')}"}
        if self.final is not None:
            return None
        failed: dict[str, Any] = {"status": "error", "error": "the run ended without an answer"}
        if self.errors:
            failed["error"] = self.errors[-1] or "Unknown error"
        if self.error and self.error.get("error_type"):
            failed["error_type"] = self.error["error_type"]
        return failed

    def as_result(self, task: Union[str, ChatMessage]) -> dict[str, Any]:
        """The result of ``collect_final_result``."""
        result: dict[str, Any] = {"task": task_text(task), "calls": self.calls}
        if self.cancel_reason:
            result["cancel_reason"] = self.cancel_reason
        if self.final is not None:
            result["summary"] = self.final.get("summary")
        if self.cancelled is not None:
            result["cancelled"] = True
        if self.errors:
            result["errors"] = self.errors
        if self.error and refused_before_the_run(self.error):  # it ran nothing: its caller saves nothing after it
            result["refused"] = self.error["error_type"]
        return result


async def close_run(events: AsyncGenerator[Any, None]) -> None:
    """Close a run's events, read to the end or not. Left to the garbage collector, an unfinished run keeps its
    session's lock, and its last save and session-end hooks run in another task. Shielded: a cancel scope cancels
    again at every await and would cut the close short."""
    with anyio.CancelScope(shield=True):
        await events.aclose()


async def collect_outcome(
    agent: Agent,
    task: Union[str, ChatMessage],
    *,
    session_id: Optional[str] = None,
    on_event: Optional[Callable[[dict[str, Any]], Any]] = None,
    **run_args: Any,
) -> RunOutcome:
    """Run *task* on *agent* to the end of the run. Whatever ends it is in the outcome; only a cancel of the
    collecting task raises.

    ``session_id`` None is a stateless call: a throwaway session of its own, an empty history, and nothing stays
    (sub-agents it starts excepted, see EPHEMERAL_SESSION_PREFIX). ``on_event`` is called with every event before it
    is collected, and awaited when it returns an awaitable. ``run_args`` go to ``Agent.run_events``.
    """
    from ...tools.status import current_request_id

    throwaway = session_id is None
    if session_id is None:
        session_id = f"{EPHEMERAL_SESSION_PREFIX}{uuid.uuid4()}"
    # Asked before the run sets the variable itself: inside another run a Ctrl-C belongs to that run's handler.
    inside_a_run = bool(current_request_id.get())
    outcome = RunOutcome()
    try:
        events = agent.run_events(task, session_id=session_id, **run_args)
        try:
            async for event in events:
                if on_event is not None:
                    shown = on_event(event)
                    if inspect.isawaitable(shown):
                        await shown
                outcome.take(event)
        finally:
            await close_run(events)
    except KeyboardInterrupt:
        if inside_a_run:
            raise
        outcome.cancelled = {}
    except Exception as error:
        outcome.errors.append(str(error))
    finally:
        if throwaway:
            _discard_session(agent, session_id)
    return outcome


def _discard_session(agent: Agent, session_id: str) -> None:
    discard = getattr(getattr(agent, "_session_tracker", None), "discard_session", None)
    if discard is None:
        return
    try:
        discard(session_id)
    except Exception:  # must not replace what the run ended with
        logger.debug("Session %s was not discarded", session_id, exc_info=True)


async def collect_final_result(
    agent: Agent,
    task: Union[str, ChatMessage],
    request_id: Optional[str] = None,
    session_id: Optional[str] = None,
    llm_override: Optional[object] = None,
    llm_profile_info_override: Optional[str] = None,
    on_event: Optional[Callable[[dict[str, Any]], Any]] = None,
    tool_bindings: Optional[dict] = None,
    llm_tiers: Optional[dict] = None,
) -> dict[str, Any]:
    """``collect_outcome`` as a dict: ``task`` and ``calls``; ``summary`` when the run answered; ``errors``,
    ``cancelled``, ``cancel_reason`` and ``refused`` (the ``error_type`` of a run refused before it started) where they
    apply.

    ``llm_tiers`` is what the session chose for its sub-agents' models; None, for a call inside a run, keeps that
    run's.
    """
    # Only when there are any: an agent whose run_events lacks the parameter is called without it.
    more: dict[str, Any] = {"tool_bindings": tool_bindings} if tool_bindings else {}
    if llm_tiers is not None:
        more["llm_tiers"] = llm_tiers
    outcome = await collect_outcome(
        agent, task, session_id=session_id, on_event=on_event, request_id=request_id, llm_override=llm_override,
        llm_profile_info_override=llm_profile_info_override, **more)
    return outcome.as_result(task)
