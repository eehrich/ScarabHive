"""Background commands: start them, record what they printed, wake the session when they end, read and kill them."""

from __future__ import annotations

import logging
from typing import Any

from agent_system.core.session_presence import wake_blocked, wake_session

from .base import _RECORDED_STREAM_CAP, SSHControlBase, _flags, _short

logger = logging.getLogger(__name__)


class BackgroundTools(SSHControlBase):
    """Background commands: start them, record what they printed, wake the session when they end, read and kill them."""

    def _wake_callback(self, params: dict[str, Any]):
        """What runs when a background command ends -- or why nothing will.

        Returns (callback, note); exactly one of them is set. The note is what
        the caller is told INSTEAD of a wake, and it is asked before the
        command starts: a caller that asked to be woken and silently was not
        would end its turn and wait for a message that never comes.
        """
        session_id = params.get("_session_id") or ""
        user_id = params.get("_user_id") or ""
        blocked = wake_blocked(self.system_config, session_id, user_id)
        if blocked:
            return None, blocked

        async def on_finish(process_id: str, info: dict) -> None:
            if info["read_after_finish"]:
                # Read, killed or its id handed to a later command while the
                # capture task was still draining the channel: nothing left to
                # hand over and nobody to ring. Recording it anyway would
                # leave the copy in the cache for its full hour.
                return
            # The ring holds the ENTRY, not the id: an id is free again once
            # its command is over, and a lookup by id would then let a fresh
            # command answer for this ring.
            await self._record(process_id, info)
            await wake_session(
                self.system_config, session_id, user_id,
                what=f"background command {process_id} on "
                     f"{info.get('machine')} (exit {info.get('exit_code')})",
                still_needed=lambda: not info["read_after_finish"])

        return on_finish, ""

    async def _execute_background(self, params: dict[str, Any]) -> dict[str, Any]:
        """Start a long command and return once it RUNS.

        One machine only. A background command holds a connection out of that
        machine's pool for its whole life, so fanning one out over a list would
        take every pool at once -- and the answer carries one process id, which
        a list has no room for.
        """
        machine = params.get("machine")
        command = params.get("command")
        status = params.get("_status")

        if not machine:
            raise ValueError("Missing required parameter: machine")
        if not command:
            raise ValueError("Missing required parameter: command")
        if not isinstance(machine, str):
            message = ("background=true runs on one machine, not a list; "
                       "start one command per machine")
            if status:
                await status.error(message)
            return {"status": "error", "error": message,
                    "error_type": "InvalidParameter"}

        on_finish, wake_note = (self._wake_callback(params) if params.get("wake")
                                else (None, ""))

        if status:
            await status.progress(f"Starting on {machine}: {_short(command)}")

        reused = params.get("process_id")
        taken = self.processes.processes.get(reused) if reused else None
        # Another session's id stays theirs, finished or not: taking it over
        # would disarm THEIR wake and delete THEIR recorded result.
        refusal = reused and await self._held_by_another_session(
            taken, reused, params.get("_session_id"))
        if refusal:
            message = refusal
            if status:
                await status.error(message[:140])
            return {"status": "error", "error": message,
                    "error_type": "ProcessIdInUse"}
        if reused:
            # Same reason as the terminal plugin: a record left under a reused
            # id would answer a woken run with the PREVIOUS command's output.
            try:
                await self._recorded.delete(reused)
            except Exception as e:  # noqa: BLE001 - reusing the id must not fail over it
                logger.warning(f"Could not drop the record of {reused}: {e}")

        try:
            result = await self.processes.start(
                machine, command,
                process_id=params.get("process_id"),
                owner_session=params.get("_session_id"),
                on_finish=on_finish)
        except Exception as e:
            message = f"Could not start on {machine}: {e}"
            if status:
                await status.error(message[:140])
            return {"status": "error", "error": message, "machine": machine,
                    "error_type": type(e).__name__}

        if result["status"] != "success":
            if status:
                await status.error(f"{machine}: {result['error']}"[:140])
            return result

        # Outcome first -- the WebUI cuts the row at the right edge, and the
        # command is the part that may be cut.
        wake_tag = " (wakes this session)" if on_finish is not None else ""
        if status:
            # Every part that the CALLER sizes gets its own budget: a blind
            # cut of the whole row would, with a long machine name, leave the
            # machine name and nothing else -- no process id, no outcome. The
            # command is last and is the part that may lose characters.
            head = (f"{_short(str(machine), 40)}: "
                    f"{_short(str(result['process_id']), 30)} started{wake_tag}")
            await status.end(f"{head} -- {_short(command, 136 - len(head))}")

        if params.get("wake"):
            result["wake"] = on_finish is not None
            if wake_note:
                result["wake_note"] = wake_note
        return result

    async def _held_by_another_session(self, taken: Any, process_id: str,
                                       session_id: Any) -> str | None:
        """Why *process_id* may not be taken over, or None when it may.

        Another session's id stays theirs, live or recorded. The record counts
        as much as the entry: it outlives it (another process, a restart, an
        entry reclaimed after enough later runs) and it is what that session's
        woken run reads.
        """
        theirs = (f"process_id {process_id} belongs to another session; "
                  f"choose another one or leave it out")
        if taken is not None and self.processes._owner_mismatch(taken, session_id):
            return theirs
        try:
            recorded = await self._recorded.get(process_id)
        except Exception as e:  # noqa: BLE001 - unreadable is not "nobody's"
            # Taking it over would delete a record we could not look at. Every
            # id hits the same read, so "choose another one" would not help.
            logger.warning(f"Could not read the record of {process_id}, "
                           f"so it is not taken over: {e}")
            return (f"could not check who holds process_id {process_id} "
                    f"(its record is unreadable); leave process_id out")
        if isinstance(recorded, dict) and self.processes._owner_mismatch(recorded, session_id):
            return theirs
        return None

    async def _record(self, process_id: str, info: dict[str, Any]) -> None:
        """Put the outcome where another process can read it. Only for a
        wake: without one the caller polls from here and never needs it. A
        failure costs the recording, not the command, which is over."""
        if not info:
            return
        try:
            await self._recorded.set(process_id, {
                "process_id": process_id,
                "machine": info.get("machine"),
                "command": info.get("command"),
                "exit_code": info.get("exit_code"),
                "error": info.get("error"),
                "started_at": info.get("started_at"),
                "finished_at": info.get("finished_at"),
                "owner_session": info.get("owner_session"),
                "stdout": "".join(info.get("stdout_buffer", []))[-_RECORDED_STREAM_CAP:],
                "stderr": "".join(info.get("stderr_buffer", []))[-_RECORDED_STREAM_CAP:],
            })
        except Exception as e:  # noqa: BLE001 - reporting must not break the command
            logger.warning(f"Could not record the result of {process_id}: {e}")

    async def _recall(self, process_id: str, requester_session,
                      stream: str = "both") -> dict | None:
        """A result recorded by the process that ran it, for the run woken
        for it. Read once: it is handed over, not kept.

        ``stream`` is honoured here for the same reason the live reader
        honours it: a woken run that asks for stderr alone is avoiding the
        30 000 characters of stdout, and answering with both anyway spends
        exactly the context it was trying to save."""
        try:
            record = await self._recorded.get(process_id)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Could not read the recorded result of {process_id}: {e}")
            return None
        if not record:
            return None
        # Same rule as the live registry: a foreign-owned command is not this
        # session's business, an ownerless one stays readable.
        owner = record.get("owner_session")
        if owner and requester_session and owner != requester_session:
            return None
        await self._recorded.delete(process_id)
        return {
            "status": "success",
            "process_id": process_id,
            "machine": record.get("machine"),
            "command": record.get("command"),
            "stdout": record.get("stdout", "") if stream in ("stdout", "both") else "",
            "stderr": record.get("stderr", "") if stream in ("stderr", "both") else "",
            "is_running": False,
            "exit_code": record.get("exit_code"),
            "started_at": record.get("started_at"),
            "finished_at": record.get("finished_at"),
            "error": record.get("error"),
            "source": "recorded",
        }

    async def get_output(self, params: dict[str, Any]) -> dict[str, Any]:
        """Read what a background command has written so far."""
        refused = await _flags(params, {"clear_buffer": False})
        if refused:
            return refused
        status = params.get("_status")
        process_id = params["process_id"]
        result = await self.processes.get_output(
            process_id=process_id,
            stream=params.get("stream", "both"),
            clear_buffer=params.get("clear_buffer", False),
            requester_session=params.get("_session_id"))
        if result["status"] == "success" and not result.get("is_running", True):
            # The live registry answered for a command that is over, so the
            # caller has the outcome and the copy written for a wake is spent.
            # Dropping it was _recall's job alone -- and _recall runs only when
            # the live registry MISSES, which is never the case in the process
            # that ran the command. One orphan per armed wake, an hour each.
            try:
                await self._recorded.delete(process_id)
            except Exception as e:  # noqa: BLE001 - the answer is already built
                logger.debug(f"Could not drop the record of {process_id}: {e}")

        if result["status"] != "success":
            # Not in THIS process's memory. A run woken for this command is
            # a new one and never has it, so what the old process recorded is
            # the answer here.
            recorded = await self._recall(process_id, params.get("_session_id"),
                                          params.get("stream", "both"))
            if recorded is not None:
                result = recorded
        if status:
            if result["status"] != "success":
                await status.error(f"No process {process_id} for this session")
            else:
                state = ("running" if result["is_running"]
                         else f"exit {result['exit_code']}")
                size = len(result["stdout"]) + len(result["stderr"])
                await status.end(f"{process_id} on {result['machine']}: "
                                 f"{state}, {size} chars")
        return result

    async def kill_process(self, params: dict[str, Any]) -> dict[str, Any]:
        """Stop a background command."""
        refused = await _flags(params, {"force": False})
        if refused:
            return refused
        status = params.get("_status")
        process_id = params["process_id"]
        result = await self.processes.kill_process(
            process_id=process_id,
            force=params.get("force", False),
            requester_session=params.get("_session_id"))
        if status:
            if result["status"] != "success":
                await status.error(f"Could not stop {process_id}: {result['error']}"[:140])
            else:
                await status.end(f"{process_id} signalled with {result['signal']}")
        return result
