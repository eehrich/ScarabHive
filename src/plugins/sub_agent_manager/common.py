"""Shared pure helper functions for the sub_agent_manager server mixins."""

from __future__ import annotations

import asyncio
import contextvars
import logging
from collections.abc import Coroutine, Iterable
from datetime import datetime
from typing import Any, Optional

from agent_system.core.request_context import OutsideContent, current_outside_content
from agent_system.servers.agent.components.data_notice import note_outside_content
from plugins.sub_agent_manager.manager import CallerMistake

from . import constants

logger = logging.getLogger(__name__)


def _outcome_status(result_text: str) -> str:
    """Verdict for a finished run: 'completed' unless the text says otherwise."""
    for prefix, status in constants._ABORT_STATUS:
        if result_text.startswith(prefix):
            return status
    return "completed"


def _blocking_ending(result_text: str) -> str:
    """The status a blocking run leaves on its instance -- the background run's rule
    (`_execute_async_job`): failed or cancelled for an answer that aborted; otherwise open again,
    which leaves one archived while it ran archived (the manager's rule, `_write_sub_agent`).
    Left "active" after an abort, the instance read as idle: done, the answer ready."""
    return constants._ABORTED_AS.get(_outcome_status(result_text)) or "active"


def _ran_on(run: dict[str, Any]) -> dict[str, Any]:
    """``ran_on`` for the caller's answer: the models that answered in *run* (_consume_run), a fallback's too."""
    return {"ran_on": run["ran_on"]} if run.get("ran_on") else {}


def _stamp(value: Any) -> Optional[datetime]:
    """A stored time. Every one written carries its zone (measured: 4326 of 4326)."""
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


#: The stored activity of a run that waits for a place (max_concurrent_runs).
WAITS_FOR_ITS_TURN = "⏳ Waiting for its turn"
#: The error of one whose process died meanwhile; stored when `list` marks it interrupted and clears the activity.
NEVER_BEGAN = ("Its run never began: the process ended while it waited for its turn. It has not read its last task; "
               "give it again with 'continue'.")


def _left_mid_run(metadata: dict[str, Any]) -> bool:
    """Whether a stored activity nobody holds was left by a run that died, not after one ended.

    Every ending of a run that leaves the instance open records `last_used` after the run is over
    (one that closes it stores failed or cancelled, which is shown as such). An activity written
    later than that came from a run whose end was never recorded: its process died, or its
    caller's did before the ending reached anyone -- either way nobody has the result. One written
    earlier is the last status line of a run from before `_consume_run` cleared the activity at its
    ending. Measured 21.09.2026: 1118 of those ("✅ completed (N steps)") against 10 unrecorded
    ends (9 "⚙️ Calling LLM ...", 1 whose caller died). The words cannot tell them apart: mid-run
    a tool's status line ends with "completed" too.
    """
    written, ended = _stamp(metadata.get("activity_updated_at")), _stamp(metadata.get("last_used"))
    return bool(metadata.get("current_activity")) and written is not None \
        and (ended is None or written > ended)


def _log_failure(log: logging.Logger, operation: str, error: Exception) -> None:
    """How a handler logs the error it answers with: a CallerMistake at INFO, anything else with
    its traceback."""
    if isinstance(error, CallerMistake):
        log.info(f"{operation} refused: {error}")
    else:
        log.exception(f"Error in {operation}: {error}")


def _without_status(params: dict) -> dict:
    """Params for an INTERNAL sub-step, so it cannot close our status scope.

    All handlers share one StatusScope per tool call. A handler that calls a
    sibling with the original params hands it ``_status``; the sibling ends
    the scope, and everything the outer handler says afterwards is dropped
    (``StatusScope.ended``). The outer handler owns the line.
    """
    return {k: v for k, v in params.items() if k != "_status"}


def _background_job(job: Coroutine[Any, Any, None]) -> tuple[asyncio.Task[None], OutsideContent]:
    """The task of a background job, and the outside content its sub-agent reads (data_notice): counted below
    the caller's run, which still counts each read as it happens. The caller fetches the answer in a later call,
    begun after those reads -- unmarked by them (data_notice.model_copy), though it may retell a hostile page.
    What the job's own count holds is counted again when its answer is handed over (_count_reads); a continued
    sub-agent's run counts its history first, so what an earlier run of it read counts too."""
    reads = OutsideContent(current_outside_content.get())
    context = contextvars.copy_context()
    context.run(current_outside_content.set, reads)
    return asyncio.create_task(job, context=context), reads


def _count_reads(sources: Iterable[str]) -> None:
    """Count *sources* as read now by the run that is handed an answer written from them: the call that hands it
    over answers marked (data_notice.model_copy), and the run counts it from then on. Counted again on purpose --
    a source the run had read before marks this call too."""
    for source in sorted(sources):
        note_outside_content(source)


def _register_request_user(request_id: str, user_id: str) -> None:
    """Register sub-agent request_id -> user_id mapping.

    This ensures sub-agent requests are properly associated with their user
    in the admin dashboard and other user-aware features.
    """
    from agent_system.core.request_context import register_request_user
    register_request_user(request_id, user_id)
    logger.debug(f"Registered sub-request {request_id} for user {user_id}")
