"""The run's own session: the run's start and end, each agent call and answer, told there as
messages."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from .activity import ActivityRun

# one logger for the backend, as before the split
logger = logging.getLogger("plugins.stategraph.engine.backend")


#: What a run's session shows of an agent call's task and answer; the instance's session holds them whole.
SHOWN_CHARS = 2000


def _shown(text: str) -> str:
    return text if len(text) <= SHOWN_CHARS else text[:SHOWN_CHARS] + " [... the agent's session holds it whole]"


def _run_message(role: str, content: str) -> dict[str, Any]:
    """A message of a run's session: written by the plugin, not by a person or a model (``injected_by``)."""
    from datetime import datetime, timezone

    return {"role": role, "content": content, "injected_by": "stategraph",
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")}


class RunTranscript:
    """What a run tells its own session: a base of ScarabHiveBackend, which sets these
    attributes."""

    runner: Any
    session_id: str
    user_id: Optional[str]
    nesting: Optional[dict[str, Any]]
    ended: Optional[Callable[[str], Any]]

    def _run_sessions(self) -> Any:
        """The session service of the runner -- the host of runs -- or None: then the run keeps no session."""
        service = getattr(self.runner, "_session_service", None)
        return service if getattr(service, "session_manager", None) is not None else None

    async def run_began(self, *, machine: str, title: str, params: dict[str, Any],
                        category: Optional[str] = None) -> None:
        """The run's own session, ``sg_<run id>``: its agents' instance sessions are its sub-sessions, so the
        session list shows the run with them -- under the caller's session when an agent started it (a machine
        facade, a tool call), at the top of its user's list otherwise. A resume finds it there already. The view
        of a run: a run never fails over it. ``category`` is the machine's agent group (its ``agent:`` block): the
        session's agent is the runner, which names none, so the list's folders file the run by this."""
        service = self._run_sessions()
        if service is None:
            return
        manager, user = service.session_manager, self.user_id or "anonymous"
        try:
            await manager.load_session(user, self.session_id)
            return  # a resume: begun before
        except Exception:
            pass
        try:
            created = await manager.create_session(
                user_id=user, title=f"{title or machine} · {self.session_id.removeprefix('sg_')}",
                agent_name=getattr(self.runner, "name", "stategraph_runner"),
                llm_profile=getattr(getattr(self.runner, "agent_config", None), "default_llm_profile", None) or "normal",
                session_id=self.session_id, parent_session_id=(self.nesting or {}).get("session"))
            # a level below its caller, or the top: the chat opens a session with a depth whose agent it cannot
            # pick -- the runner is private -- read-only (static/js/shell/sessions.js), so nobody types a message
            # that would run the runner on the session the run's tool activities use
            created["depth"] = int((self.nesting or {}).get("depth") or 0) + 1
            if category:
                created.setdefault("metadata", {})["category"] = category
            shown = json.dumps(params, ensure_ascii=False, indent=2) if params else "(none)"
            created["messages"].append(_run_message("user", f"Run of the state machine `{machine}`, params:\n\n"
                                                            f"```json\n{shown}\n```"))
            await manager.save_session(created)
        except Exception:
            logger.warning("stategraph: the session of run %s could not be created", self.session_id, exc_info=True)

    async def note(self, text: str) -> None:
        """What the run tells about itself (an emit activity), as a message in its session."""
        await self._append(text, "emit")

    async def run_ended(self, *, status: str, final_state: Optional[str], output: Any, error: Any) -> None:
        """How the run ended, as the answer in its session: status, final state, output or error."""
        lines = [f"The run ended **{status}**" + (f" in `{final_state}`" if final_state else "") + "."]
        if error:
            lines.append(f"\n**{error.get('type', 'error')}**: {error.get('message', '')}" if isinstance(error, dict)
                         else f"\n{error}")
        if output is not None:
            shown = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False, indent=2)
            lines.append(f"\nOutput:\n\n```json\n{shown}\n```" if not isinstance(output, str) else f"\n{shown}")
        await self._append("\n".join(lines), "end")
        if self.ended is not None:
            try:
                result = self.ended(status)
                if asyncio.iscoroutine(result):
                    await result
            except Exception:  # the run has ended and is recorded: telling its caller must not change that
                logger.warning("stategraph: the end of run %s was not handed on", self.session_id, exc_info=True)

    async def _show_call(self, act: "ActivityRun", agent: str, instance_id: str, task: str, request_id: str,
                         new: bool) -> None:
        """An agent activity as a call of the run in its session, keyed by the agent run's request id
        (``tool_request_ids``) -- the chat hangs the run read from the instance's session under it, as it hangs
        a sub-agent's under the call that spawned it. A new instance is listed among the session's sub-agents
        (``metadata.sub_agents``, the SAM's shape), which is what makes the chat look for them. Task and answer
        are cut here (SHOWN_CHARS): the instance's session holds them whole, and the run's session is written
        anew with every message."""
        call_id = f"sg_{request_id}"
        message = _run_message("assistant", "")
        message.update(tool_calls=[{"id": call_id, "type": "function", "function": {
            "name": agent, "arguments": json.dumps({"state": act.path, "task": _shown(task)}, ensure_ascii=False)}}],
            tool_request_ids={call_id: request_id})
        await self._append_message(message, "call")
        service = self._run_sessions()
        if new and service is not None:
            try:  # merged into what is there (save_session keeps the file's metadata, by design)
                await service.session_manager.update_session_metadata(
                    self.user_id or "anonymous", self.session_id, {"sub_agents": {instance_id: {
                        # not one of the SAM's open statuses: its limits count those, and these are not its
                        "instance_id": instance_id, "agent_type": agent, "status": "stategraph",
                        "created_at": message["timestamp"], "task_summary": task[:100]}}})
            except Exception:
                logger.warning("stategraph: instance %s was not listed in the session of run %s", instance_id,
                               self.session_id, exc_info=True)

    async def _show_answer(self, request_id: str, text: str) -> None:
        """What the call of ``_show_call`` answered, or why it failed -- right behind that call: parallel
        branches and emits write between a call and its answer, and the chat reads a call's answer from the
        messages up to the next call."""
        message = _run_message("tool", _shown(text))
        message["tool_call_id"] = f"sg_{request_id}"
        await self._append_message(message, "answer", behind=message["tool_call_id"])

    async def _append(self, content: str, what: str) -> None:
        """An assistant message in the run's session."""
        await self._append_message(_run_message("assistant", content), what)

    async def _append_message(self, message: dict[str, Any], what: str, behind: Optional[str] = None) -> None:
        """A message in the run's session -- at its end, or right behind the call ``behind`` names -- a view of
        the run: it never fails it."""
        service = self._run_sessions()
        if service is None:
            return
        manager, user = service.session_manager, self.user_id or "anonymous"
        try:
            lock = service.save_lock(self.session_id) if hasattr(service, "save_lock") else None
            async with lock if lock is not None else contextlib.nullcontext():
                data = await manager.load_session(user, self.session_id)
                messages = data["messages"]
                at = next((i + 1 for i in range(len(messages) - 1, -1, -1)
                           if any(call.get("id") == behind for call in messages[i].get("tool_calls") or ())),
                          len(messages)) if behind else len(messages)
                messages.insert(at, message)
                await manager.save_session(data)
        except Exception:
            logger.warning("stategraph: the %s of run %s was not written to its session", what, self.session_id,
                           exc_info=True)
