"""The CLI runs of one model call: started once the machine has room, waited for, stopped with the call."""
from __future__ import annotations

import asyncio
import logging
import random
from typing import Any, Optional

from agent_system.llm import room_waits
from agent_system.llm.retry_utils import execute_with_cancellation

from .run_answer import is_error, short_of_memory

logger = logging.getLogger(__name__)

#: How long one get_run waits for the run's end.
WAIT_S = 600
#: How long until an instance short of memory is asked again (spread, so that waiting calls do not start together),
#: and how often the wait is logged.
BUSY_RETRY_S = 60
BUSY_LOG_EVERY_S = 600
#: How long a call that was stopped twice still waits to hear what its run spent.
LAST_WORDS_S = 5


class Runs:
    """The runs a model call starts on *server*, a coding_cli instance, one after the other."""

    def __init__(self, server: Any, context: dict[str, Any], cancellation_token: Any) -> None:
        self._server = server
        self._context = context
        self._token = cancellation_token
        #: The runs' calls of the agent's tools, as their model saw them.
        self.steps: list[dict[str, Any]] = []
        self._refusal: Optional[dict[str, Any]] = None
        self._stopping: Optional[asyncio.Task[Any]] = None

    async def run(self, args: dict[str, Any]) -> Any:
        """What coding_cli says of the finished run, or why it started none. A cancel stops the run."""
        answer = await execute_with_cancellation(self._to_its_end(args), self._token)
        self._refusal = self._stopping = None  # of this run, which has said its own
        return answer

    async def last_words(self) -> Any:
        """What became of a run whose call ended before its answer: the end of the run that was stopped, or the
        refusal it was waiting out. None when there is neither."""
        if self._stopping is None:
            return self._refusal
        await asyncio.wait({self._stopping}, timeout=LAST_WORDS_S)
        return _result(self._stopping)

    async def _to_its_end(self, args: dict[str, Any]) -> Any:
        begun: list[str] = []  # run_task waits for minutes before it answers with the run's id
        try:
            answer = await self._start({**args, "_on_started": begun.append, "_steps": self.steps})
            while isinstance(answer, dict) and answer.get("state") == "running":
                answer = await self._server.call_with_status(f"{self._server.name}_get_run", {
                    "run_id": answer["run_id"], "wait_s": WAIT_S, "stop_if_cancelled": True, **self._context})
        except asyncio.CancelledError:
            # get_run stops the run only for a cancel that lands in its handler.
            if begun:
                await self._stop(begun[-1])
            raise
        except Exception as error:
            if not begun:
                raise
            answer = {"status": "error", "error": f"{type(error).__name__}: {error}"}
        if begun and is_error(answer):
            # Not the run's end: its record could not be read, say. Left alone, it would work on with the agent's tools
            # for an answer nobody reads.
            ended = await self._stop(begun[-1])
            if isinstance(ended, dict) and not is_error(ended):
                return {"error": answer.get("error"), **ended}
        return answer

    async def _stop(self, run_id: str) -> Any:
        """Stop a run; the answer to that is its end, with what it spent. A second cancel only ends the wait."""
        self._stopping = asyncio.ensure_future(self._server.call_with_status(
            f"{self._server.name}_cancel_run", {"run_id": run_id, **self._context}))
        await asyncio.wait({self._stopping})
        return _result(self._stopping)

    async def _start(self, args: dict[str, Any]) -> Any:
        """run_task's answer. While the machine is short of memory it is asked again: the next link of the chain would
        buy what the subscription does as soon as runs have ended. A full instance moves the chain on instead: an
        agent's run holds its place while its sub-agent would wait for one."""
        call, waited, said = f"{self._server.name}_run_task", 0.0, -float(BUSY_LOG_EVERY_S)
        args = {**args, "wake": False, **self._context}
        answer = await self._server.call_with_status(call, args)
        if not short_of_memory(answer):
            return answer
        while short_of_memory(answer):
            self._refusal = answer
            if waited - said >= BUSY_LOG_EVERY_S:
                said = waited
                logger.warning("%s: short of memory for a run (%s), %.0f s waited -- asking again, not the next link",
                               self._server.name, answer.get("error"), waited)
            pause = BUSY_RETRY_S * random.uniform(0.5, 1.5)  # noqa: S311
            with room_waits.waiting(self._context["request_id"]):  # a wait for this call does not count this time
                await asyncio.sleep(pause)
            waited += pause
            # Without a status scope: the first refusal stands in the status, one a minute would say nothing more.
            answer = await self._server.call(call, {**args, "_request_id": self._context["request_id"]})
        logger.info("%s: room for the run after %.0f s", self._server.name, waited)
        await self._say_wait_ended(answer, waited)
        return answer

    async def _say_wait_ended(self, answer: Any, waited: float) -> None:
        """The status line of the ask that ended the wait."""
        from agent_system.tools.status import get_status_bus, status_scope

        async with status_scope(get_status_bus(), f"{self._server.name}.run_task()",
                                request_id=self._context["request_id"]) as status:
            if is_error(answer) and answer.get("error"):
                await status.error(str(answer["error"])[:140])
            else:
                run_id = answer.get("run_id") if isinstance(answer, dict) else None
                await status.end(f"run {run_id or '-'} started after {waited:.0f} s waiting for memory")


def _result(task: asyncio.Task[Any]) -> Any:
    return None if not task.done() or task.cancelled() or task.exception() else task.result()
