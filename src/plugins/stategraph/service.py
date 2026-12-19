"""The operations behind stategraph's tools and panel: one implementation, two front ends.

Every method returns JSON-able data or raises ``ServiceError(status, message)``;
the tools turn that into ``{"status": "error", "error": ...}``, the web
endpoints into an HTTP error. Nothing here knows about FastAPI or tool params.

Layout: ``StateGraphService`` joins mixins over ``service_base.ServiceBase`` (the stores, the config check,
validation, a run's notes and its resume): ``service_machines`` (the machines), ``service_starts`` (starting a
run) and ``service_control`` (a run once it exists); ``run_to_end``, which takes both, stays here.
``service_common`` holds the errors, the waits and the argument checks, ``machine_head`` the machine list's
quick look at a file.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Callable, Optional

from . import service_common
from .model.loader import load_snapshot
from .service_common import (
    EventOutcomeUnknown,
    RunFailed,
    ServiceError,
    _keeps,
)
from .service_control import RunControl
from .service_machines import MachineOps
from .service_starts import RunStarts

logger = logging.getLogger(__name__)


class StateGraphService(MachineOps, RunStarts, RunControl):
    """The service: the machines, starting a run and the run once it exists (the parts, each a mixin over
    ServiceBase), and running a machine to its end, which takes both."""

    async def run_to_end(self, machine_id: str, params: Optional[dict[str, Any]] = None, *,
                         user_id: Optional[str] = None, keep_on_cancel: Optional[Callable[[], bool]] = None,
                         raise_error: bool = False, **start: Any) -> dict[str, Any]:
        """Start a run (``start_run``: run_key, run_id, live, ...) and wait in this process until its task here
        is over; its row (``status``, ``output``, ``error``, ``final_state``). For Python code that runs a machine
        as a step of its own work. The status is a terminal one -- or ``interrupted`` when this process stopped
        meanwhile, or the row of another owner that took the run over: the caller reads anything but
        ``succeeded`` as not done.

        Its caller cancelled: the run this call started or resumed is terminated, then the cancel goes on --
        unless ``keep_on_cancel()`` says the cancel came from outside the caller's work (its process stopping, a
        graceful shutdown cutting the request): then the run is interrupted (``RunManager.interrupt``) and a later
        ``run_to_end`` under its key resumes it. Called from a ``call`` activity of another run here, that run's
        ending decides first: terminated, its child is too; stopping (shutdown, interrupt, taken over), its child
        is interrupted. A key
        whose run another process holds is a 409 -- waiting here would wait on nobody's task -- and so is
        ``live`` for a key whose run already runs in this process: that run has its own caller's objects, and
        this caller's cancel must not end it.

        ``raise_error``: a run that failed raises instead of answering its row (FEAT-12) -- the exception its
        failing activity's own code raised in this process (``RunContext.exception``: the caller can except its own
        error type), else ``RunFailed`` with the run's error."""
        started = await self.start_run(machine_id, params=params, user_id=user_id, **start)
        run_id = started["run_id"]
        if started.get("attached") is False:
            raise ServiceError(409, f"run {run_id} runs in another process ({started.get('owner')})")
        if started.get("attached") and start.get("live"):
            raise ServiceError(409, f"run {run_id} already runs in this process with its own caller's live "
                                    "objects; use a new run_key for a new run")
        owned = not started.get("attached")
        live = self.runs.live.get(run_id)
        if live is not None:
            try:
                await asyncio.shield(live.task)
            except asyncio.CancelledError:
                # a run whose token says the process stops (SHUTDOWN) is not over, whoever called -- also once its
                # token watch interrupted it already: a terminate now would end it for good
                if owned and (live.ctx.token_stopping() or self._cut_from_outside(run_id, keep_on_cancel)):
                    self.runs.interrupt(run_id, ending=live.ctx.token_stopping())
                    if live.task is not None:  # its row says interrupted when the cancel goes on
                        await asyncio.wait({live.task}, timeout=service_common.TERMINATE_WAIT)
                elif owned:
                    try:
                        await self.control_run(run_id, "terminate", user_id=user_id)
                    except Exception:
                        logger.warning("stategraph: terminate of %s after its caller's cancel failed", run_id,
                                       exc_info=True)
                raise
        row = self.run_store.get_run(run_id) or {"id": run_id, "status": "unknown"}
        if raise_error and row.get("status") == "failed":
            original = getattr(live.ctx, "exception", None) if live is not None else None
            if isinstance(original, BaseException):
                raise original
            raise RunFailed(run_id, row.get("error") or {})
        return row

    def _cut_from_outside(self, run_id: str, keep_on_cancel: Optional[Callable[[], bool]]) -> bool:
        """After the caller's cancel: interrupt the run (True) or terminate it. A caller that is itself a run's
        ``call`` activity here (its task carries that run's id) goes with that run's ending -- a terminate from
        the panel reaches no token of the caller's -- and only otherwise ``keep_on_cancel`` decides."""
        try:
            from agent_system.tools.status import current_request_id

            enclosing = self.runs.run_of_request(current_request_id.get())
        except Exception:
            enclosing = None
        if enclosing is not None and enclosing.ctx.id != run_id:
            if enclosing.ctx.stopping or enclosing.ctx.lost:
                return True
            if enclosing.ctx.cancelled:
                return False
        return keep_on_cancel is not None and _keeps(keep_on_cancel, run_id)


__all__ = ["EventOutcomeUnknown", "RunFailed", "ServiceError", "StateGraphService", "load_snapshot", "Path"]
