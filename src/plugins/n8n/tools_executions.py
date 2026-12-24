"""Tools on executions: trigger a workflow, read and list its executions."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any
from urllib.parse import urlencode

from agent_system.core.session_presence import (
    presence_for,
    wake_blocked,
    woken_process,
)

from agent_system.utils.params import as_int

from .base import (
    CAP_EXECUTION,
    CAP_WEBHOOK_ANSWER,
    MAX_PAYLOAD_CHARS,
    MAX_QUERY_CHARS,
    _bounded,
    _cap,
    _flag,
    _items,
    _NoStatus,
    _not_run,
    _short,
    _trigger_target,
    _untrusted,
)
from .checks import WorkflowChecks
from .client import N8nError, N8nNoAnswer
from .watch import END_STATES
from .watching import ExecutionWatch

logger = logging.getLogger(__name__)

# Pause between looks for the execution a webhook call started.
LOOKUP_PAUSE_S = 1.0


class ExecutionTools(WorkflowChecks, ExecutionWatch):
    """Tools on executions: trigger a workflow, read and list its executions."""

    async def get_execution(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        workflow_id, execution_id = params.get("workflow_id"), params.get("execution_id")
        if not workflow_id or not execution_id:
            return await self._fail(status, "workflow_id and execution_id are required")
        arguments: dict = {"workflowId": str(workflow_id), "executionId": str(execution_id),
                           "includeData": _flag(params, "include_data"), "truncateData": 2000}
        if params.get("nodes"):
            arguments["nodeNames"] = [str(n) for n in params["nodes"]][:10]
        execution_id = str(execution_id)
        key = self._watch_key(workflow_id, execution_id, params.get("_session_id") or "")
        record = await self._watch_record(key)
        if record is not None:
            # This session's watch rang for it: this turn took the news, even if the read below fails.
            self._mark_read(key)
        try:
            result = await self._mcp("get_workflow_execution", arguments)
        except N8nError as exc:
            answer = await self._fail(status, str(exc))
            if record is not None:
                answer["watch"] = record    # a run that is gone can only be told through this
            return answer
        execution = result.payload.get("execution") if isinstance(result.payload, dict) else None
        if isinstance(execution, dict) and execution.get("status") in END_STATES and self._watched_somewhere(key):
            self._mark_read(key)            # the end is read: a wake for it would bring nothing new
        text, truncated = _cap(result.text, CAP_EXECUTION)
        await status.end(f"execution {_short(execution_id)}: {len(result.text)} chars"
                         + (" with data" if arguments["includeData"] else ""))
        answer = {"status": "success", "execution_id": execution_id, "data": _untrusted(text),
                  "truncated": truncated}
        if record is not None:
            answer["watch"] = record
        return answer

    async def list_executions(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        limit = _bounded(params.get("limit"), 10, 1, 20)
        if limit is None:
            return await self._fail(status, "limit: a number from 1 to 20")
        try:
            found = await self._executions(params.get("workflow_id"), limit, params.get("status"))
        except N8nError as exc:
            return await self._fail(status, str(exc))
        executions = [{"id": e.get("id"), "workflow_id": e.get("workflowId"), "status": e.get("status"),
                       "mode": e.get("mode"), "started_at": e.get("startedAt"), "stopped_at": e.get("stoppedAt")}
                      for e in found]
        await status.end(f"{len(executions)} execution(s)"
                         + (f" of {_short(params['workflow_id'])}" if params.get("workflow_id") else ""))
        return {"status": "success", "count": len(executions), "executions": executions}

    # ── §3.4 publish, archive, trigger ────────────────────────────────────

    async def trigger_workflow(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        workflow_id = params.get("workflow_id")
        payload = params.get("payload") if params.get("payload") is not None else {}
        wait = params.get("wait") or "wake"
        timeout_s = _bounded(params.get("timeout_s"), 60, 5, 300)
        if timeout_s is None:
            return await self._fail(status, "timeout_s: seconds, a number from 5 to 300")
        if wait not in ("wake", "none"):
            return await self._fail(status, "wait: wake (be woken when the run ends) or none")
        if not isinstance(payload, dict):
            return await self._fail(status, "payload: a JSON object")
        try:
            size = len(json.dumps(payload, allow_nan=False))
        except (TypeError, ValueError):
            return await self._fail(status, "payload: plain JSON values only")
        if size > MAX_PAYLOAD_CHARS:
            return await self._fail(status, f"payload: at most {MAX_PAYLOAD_CHARS} characters as JSON")
        try:
            workflow = await self._require_managed(workflow_id)
            hook, method = _trigger_target(workflow, params.get("webhook_node"), params.get("method"))
            # A sub-workflow may have changed since the publish checked it.
            callees = await self._callee_findings(workflow_id, workflow["activeVersion"].get("nodes"),
                                                  workflow.get("settings"))
            if callees:
                await status.error(f"{workflow_id}: not triggered, {len(callees)} blocking finding(s)")
                return {"status": "error", "error": "the published workflow or one it starts has blocking findings",
                        "findings": callees}
            if method in ("GET", "HEAD"):
                if not all(isinstance(v, (str, int, float, bool)) for v in payload.values()):
                    return await self._fail(status, f"a {method} webhook takes the payload as query parameters: "
                                                    f"flat values only")
                if len(urlencode(payload)) > MAX_QUERY_CHARS:
                    return await self._fail(status, f"a {method} webhook takes at most {MAX_QUERY_CHARS} characters "
                                                    f"of query parameters; more needs a POST webhook")
            before = max((as_int(e.get("id"), -1) for e in await self._executions_now(workflow_id)), default=0)
            response, note = None, ""
            try:
                response = await self._n8n().webhook(method, hook["path"], payload, timeout=timeout_s)
            except N8nNoAnswer as exc:
                note = f"{exc}; the run may still be going"
            refused = _not_run(response) if response is not None else ""
        except N8nError as exc:
            return await self._fail(status, str(exc))
        # From here on the webhook was called: no answer may read as "nothing
        # happened", or the model calls it a second time. Even n8n's refusal is
        # believed only when no run of this call turns up: a workflow can answer
        # the same codes and text.
        result: dict[str, Any] = {
            "status": "success", "workflow_id": workflow_id, "method": method,
            "http_status": response.status_code if response is not None else None,
            "response": _untrusted(_cap(response.text, CAP_WEBHOOK_ANSWER)[0]) if response is not None else None,
            "execution_id": None, "editor_url": self._editor_url(workflow_id)}
        looked = False
        try:
            execution_id, correlation, candidates = await self._find_execution(workflow_id, before, response)
            state = ""
            if execution_id:
                execution = await self._n8n().api_get(f"/executions/{execution_id}")
                state = str(execution.get("status") or "") if isinstance(execution, dict) else ""
            looked = True
        except N8nError as exc:
            execution_id, correlation, candidates, state = None, None, [], ""
            note = f"{note}; " if note else ""
            note += f"its execution could not be looked up ({exc})"
        if refused and looked and not execution_id and not candidates:
            return await self._fail(status, f"{method} /webhook/{hook['path']}: {refused}")
        result.update(execution_id=execution_id, correlation=correlation, execution_status=state or None)
        if candidates:
            result["candidates"] = candidates
            note = (f"{note}; " if note else "") + "several runs started at the same time -- pick yours by its data"
        if not execution_id and not candidates and not note:
            note = "no run of it was found yet"
        settings = workflow.get("settings") or {}
        if "none" in (settings.get("saveDataSuccessExecution"), settings.get("saveDataErrorExecution")):
            note = (f"{note}; " if note else "") + "the workflow does not store some runs (saveData... none)"
        if note:
            result["note"] = note + ("" if execution_id else
                                     " -- do not call the webhook again, look with n8n_list_executions")
        armed = False
        if wait == "wake" and state not in END_STATES:
            session_id, user_id = params.get("_session_id") or "", params.get("_user_id") or ""
            if not execution_id:
                blocked = "no execution was found to watch"
            elif woken_process():
                # A woken run is a one-shot process: its end takes the watch with it.
                blocked = "this run was itself woken and ends with its turn"
            else:
                blocked = wake_blocked(self.system_config, session_id, user_id)
            if not blocked and self._watch_key(workflow_id, execution_id, session_id) is None:
                blocked = "this session cannot be watched"
            if not blocked and await self._is_sub_agent(session_id, user_id):
                blocked = "a sub-agent's session is never woken"
            if blocked:
                if execution_id:
                    # Every refusal says what to do: most read as settings, not as a next step.
                    blocked += (f"; you are not woken -- give execution id {execution_id} to whoever asked and "
                                f"read it later with n8n_get_execution, do not poll it")
                result.update(wake=False, wake_note=blocked)
            else:
                self._watch(workflow_id, execution_id, session_id, user_id)
                armed = True
                result.update(wake=True, wake_note=f"you are woken when the run ends: give the user execution id "
                                                   f"{execution_id} and end your turn, then read it with "
                                                   f"n8n_get_execution. A one-shot agent-cli run is never woken.")
        await status.end(f"{workflow_id}: {method} webhook {result['http_status'] or 'no answer'}, execution "
                         f"{execution_id or '?'} {state or 'not found'}" + (", wake armed" if armed else ""))
        return result

    async def _executions(self, workflow_id: Any, limit: int, state: Any = None) -> list[dict]:
        """Executions newest first. Without a state the plain list leaves out
        what still runs (M-MCP-67), so running and waiting ones are asked for too."""
        seen: dict[str, dict] = {}
        for query in ([{"status": state}] if state else [{"status": "running"}, {"status": "waiting"}, {}]):
            page = await self._n8n().api_get("/executions", {"workflowId": workflow_id, "limit": limit, **query})
            for item in _items(page):
                seen[str(item.get("id"))] = item
        return sorted(seen.values(), key=lambda e: as_int(e.get("id"), -1), reverse=True)[:limit]

    async def _executions_now(self, workflow_id: str) -> list[dict]:
        return await self._executions(workflow_id, 20)

    async def _find_execution(self, workflow_id: str, before: int, response) -> tuple:
        """(id, correlation, candidates) of the run a webhook call started:
        exact when the workflow answered with its executionId (design §5.5),
        else the one new non-manual run since the call."""
        try:
            body = response.json() if response is not None else None
        except (ValueError, RecursionError):
            body = None
        # The answer is the workflow's own output, which may carry anything:
        # only a plain id of a run this call can have started is believed.
        claimed = str(body.get("executionId") or "") if isinstance(body, dict) else ""
        if claimed.isascii() and claimed.isdigit() and len(claimed) <= 18 and int(claimed) > before:
            try:
                execution = await self._n8n().api_get(f"/executions/{claimed}")
            except N8nError:
                execution = None            # a bogus claim never stops the lookup below
            if isinstance(execution, dict) and str(execution.get("workflowId")) == str(workflow_id) \
                    and execution.get("mode") == "webhook":
                return claimed, "exact", []
        for attempt in range(3):
            # A production webhook call starts a run in mode webhook (M-MCP-67);
            # schedule, sub-workflow and test runs are someone else's.
            fresh = sorted(str(e.get("id")) for e in await self._executions_now(workflow_id)
                           if as_int(e.get("id"), -1) > before and e.get("mode") == "webhook")
            if len(fresh) == 1:
                return fresh[0], "heuristic", []
            if fresh:
                return None, None, fresh
            if attempt < 2:
                await asyncio.sleep(LOOKUP_PAUSE_S)
        return None, None, []

    async def _is_sub_agent(self, session_id: str, user_id: str) -> bool:
        """wake_blocked leaves this out (core/session_presence/wake.py): a sub-agent's
        session is never woken, the run that spawned it hands its result over.
        Asked off the loop, as it parses the session file."""
        presence = presence_for(self.system_config)
        if presence is None:
            return False
        try:
            state = await asyncio.to_thread(presence.get, session_id, user_id)
        except Exception as exc:  # noqa: BLE001 - after the webhook call nothing may raise
            logger.warning("n8n: could not tell whether session %s is a sub-agent's: %s", session_id, exc)
            return False
        return bool(state and state.get("sub_agent"))
