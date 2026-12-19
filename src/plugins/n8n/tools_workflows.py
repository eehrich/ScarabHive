"""Tools on workflows: create, update, read, list, test, publish, unpublish, archive."""

from __future__ import annotations

import logging
from typing import Any, Optional

from .base import (
    CAP_WORKFLOW,
    TESTED_SCAN,
    _bounded,
    _cap,
    _NoStatus,
    _short,
    _summarize_execution,
    _untrusted,
)
from .checks import WorkflowChecks
from .client import N8nError, N8nNotFound
from .validate import (
    blocking_save_settings,
    pin_plan,
)

logger = logging.getLogger(__name__)


class WorkflowTools(WorkflowChecks):
    """Tools on workflows: create, update, read, list, test, publish, unpublish, archive."""

    async def create_workflow(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        code, name = params.get("code"), params.get("name")
        if not isinstance(code, str) or not code.strip():
            return await self._fail(status, "code: the workflow as n8n Workflow SDK code")
        if not isinstance(name, str) or not name.strip():
            return await self._fail(status, "name: the workflow's name")
        try:
            errors, warnings = await self._validate_code(code)
            if errors:
                await status.error(f"not created: {len(errors)} validation error(s) in {_short(name)}")
                return {"status": "error", "error": "validation failed; nothing was created",
                        "errors": errors, "warnings": warnings}
            arguments = {"code": code, "name": name}
            if params.get("description"):
                arguments["description"] = str(params["description"])
            created = (await self._mcp("create_workflow_from_code", arguments)).payload
            workflow_id = str(created.get("workflowId", "")) if isinstance(created, dict) else ""
            if not workflow_id:
                return await self._fail(status, "n8n created no workflow id")
            await self._tag(workflow_id)
        except N8nError as exc:
            return await self._fail(status, str(exc))
        try:
            stored = await self._n8n().api_get(f"/workflows/{workflow_id}")
            findings = await self._check_stored(stored)
        except N8nError as exc:
            return await self._written_but_unchecked(status, workflow_id, "created and tagged", exc)
        blocking = [f for f in findings if f["level"] == "error"]
        await status.end(f"created {workflow_id} {_short(name)}: {len(blocking)} blocking finding(s)")
        return {"status": "success", "workflow_id": workflow_id, "editor_url": self._editor_url(workflow_id),
                "ok": not blocking, "findings": findings, "warnings": warnings,
                "auto_assigned_credentials": _untrusted(created.get("autoAssignedCredentials") or [])}

    async def _tag(self, workflow_id: str) -> None:
        """Mark a new workflow as ours. Without the tag it stays a harmless,
        unpublished draft the plugin refuses to touch (design §3.2 step 4)."""
        operation = [{"type": "addTags", "names": [self.managed_tag]}]
        last: Optional[Exception] = None
        for _ in range(2):
            try:
                await self._mcp("update_workflow", {"workflowId": workflow_id, "operations": operation})
                return
            except N8nError as exc:
                last = exc
        raise N8nError(f"workflow {workflow_id} was created but not tagged {self.managed_tag!r} "
                       f"({last}); the plugin will not touch it") from None

    async def update_workflow(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        workflow_id = params.get("workflow_id")
        operations = params.get("operations")
        if not isinstance(operations, list) or not operations or len(operations) > 100:
            return await self._fail(status, "operations: 1 to 100 update operations")
        try:
            workflow = await self._require_managed(workflow_id)
            expected = params.get("expected_version_id")
            if expected and expected != workflow.get("versionId"):
                return await self._fail(status, f"workflow {workflow_id} changed since you read it "
                                                f"(version {workflow.get('versionId')}); read it again")
            refusal = await self._refuse_operations(operations)
            if refusal:
                return await self._fail(status, refusal)
            result = (await self._mcp("update_workflow",
                                      {"workflowId": workflow_id, "operations": operations})).payload
        except N8nError as exc:
            return await self._fail(status, str(exc))
        try:
            stored = await self._n8n().api_get(f"/workflows/{workflow_id}")
            findings = await self._check_stored(stored)
        except N8nError as exc:
            return await self._written_but_unchecked(status, workflow_id, "updated (operations applied)", exc)
        n8n_warnings = result.get("validationWarnings") or [] if isinstance(result, dict) else []
        blocking = [f for f in findings if f["level"] == "error"]
        await status.end(f"{workflow_id}: {len(operations)} op(s) applied, {len(blocking)} blocking finding(s)")
        return {"status": "success", "workflow_id": workflow_id, "version_id": stored.get("versionId"),
                "ok": not blocking, "findings": findings, "n8n_warnings": _untrusted(n8n_warnings)}

    async def get_workflow(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        workflow_id = params.get("workflow_id")
        detail = params.get("detail") or "full"
        if not isinstance(workflow_id, str) or not workflow_id:
            return await self._fail(status, "workflow_id is required")
        if detail not in ("execution", "full"):
            return await self._fail(status, "detail: full (nodes, connections) or execution (metadata only)")
        try:
            result = await self._mcp("get_workflow_details", {"workflowId": workflow_id, "detailLevel": detail})
        except N8nError as exc:
            return await self._fail(status, str(exc))
        text, truncated = _cap(result.text, CAP_WORKFLOW)
        if truncated:
            return await self._fail(status, f"workflow {workflow_id} is over {CAP_WORKFLOW} chars in full; "
                                            f"detail execution gives its metadata, the editor "
                                            f"({self._editor_url(workflow_id)}) the rest")
        await status.end(f"{workflow_id} ({detail}): {len(result.text)} chars")
        return {"status": "success", "workflow_id": workflow_id, "editor_url": self._editor_url(workflow_id),
                "data": _untrusted(text)}

    async def list_workflows(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        limit = _bounded(params.get("limit"), 20, 1, 50)
        if limit is None:
            return await self._fail(status, "limit: a number from 1 to 50")
        try:
            page = await self._n8n().api_get("/workflows", {
                "tags": self.managed_tag, "name": params.get("name"), "limit": limit,
                "cursor": params.get("cursor"), "excludePinnedData": "true"})
        except N8nError as exc:
            return await self._fail(status, str(exc))
        workflows = [{"id": w.get("id"), "name": w.get("name"), "active": w.get("active"),
                      "is_archived": w.get("isArchived"), "updated_at": w.get("updatedAt"),
                      "editor_url": self._editor_url(str(w.get("id")))} for w in page.get("data") or []]
        await status.end(f"{len(workflows)} managed workflow(s)" + (" (more)" if page.get("nextCursor") else ""))
        return {"status": "success", "count": len(workflows), "next_cursor": page.get("nextCursor"),
                "data": _untrusted(workflows)}

    # ── §3.3 test and executions ──────────────────────────────────────────

    async def test_workflow(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        workflow_id = params.get("workflow_id")
        timeout_s = _bounded(params.get("timeout_s"), 60, 5, 300)
        mocks = params.get("mocks") or {}
        live_nodes = params.get("live_nodes") or []
        if timeout_s is None:
            return await self._fail(status, "timeout_s: seconds, a number from 5 to 300")
        if not isinstance(mocks, dict) or not isinstance(live_nodes, list) \
                or not all(isinstance(n, str) for n in live_nodes):
            return await self._fail(status, "mocks is {node: [items]}, live_nodes is a list of node names")
        try:
            workflow = await self._require_managed(workflow_id)
            findings = await self._check_stored(workflow)
            blocking = [f for f in findings if f["level"] == "error"]
            if blocking:
                await status.error(f"{workflow_id}: not tested, {len(blocking)} blocking finding(s)")
                return {"status": "error", "error": "the stored workflow has blocking findings; fix them first",
                        "findings": findings}
            settings = blocking_save_settings(workflow)
            if settings:
                return await self._fail(status, f"{workflow_id}: not tested, a setting prevents a stored "
                                                f"execution: {', '.join(settings)} (set it to true with setWorkflowSettings)")
            plan = pin_plan(workflow, trigger_node=params.get("trigger_node"),
                            trigger_input=params.get("trigger_input"), mocks=mocks, live_nodes=live_nodes,
                            allowed_hosts=self.allowed_hosts, live_node_types=self.live_node_types)
            if plan.errors:
                return await self._fail(status, "; ".join(plan.errors))
            arguments = {"workflowId": workflow_id, "pinData": plan.pin_data, "timeout": timeout_s}
            if plan.trigger:
                # The trigger the plan fed trigger_input to, named: n8n must not pick another.
                arguments["triggerNodeName"] = plan.trigger
            answer = (await self._mcp("test_workflow", arguments, timeout=timeout_s + 30)).payload
            execution_id = str(answer.get("executionId", ""))
            try:
                execution = await self._n8n().api_get(f"/executions/{execution_id}", {"includeData": "true"})
            except N8nNotFound:
                execution = None
        except N8nError as exc:
            return await self._fail(status, str(exc))
        run_status = str(answer.get("status", "unknown"))
        if execution is None:
            await status.error(f"{workflow_id}: execution {execution_id} was not stored -- not proven")
            return {"status": "error", "error": f"execution {execution_id} was not stored, so the test "
                                                f"proves nothing", "execution_id": execution_id}
        nodes, samples_cut = _summarize_execution(execution, plan.runs)
        tested = run_status == "success"
        await status.end(f"{workflow_id}: execution {execution_id} {run_status}, "
                         f"{sum(n['run'] == 'live' for n in nodes)} live / "
                         f"{sum(n['run'] == 'pinned' for n in nodes)} pinned")
        return {"status": "success", "tested": tested, "execution_id": execution_id,
                "execution_status": run_status,
                "error": _untrusted(answer.get("error")) if answer.get("error") else None,
                "nodes": _untrusted(nodes), "warnings": plan.warnings,
                "editor_url": self._editor_url(str(workflow_id)),
                **({"samples_truncated": True} if samples_cut else {})}

    async def publish_workflow(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        workflow_id = params.get("workflow_id")
        if not self.allow_publish:
            return await self._fail(status, "publishing is switched off by the operator (allow_publish)")
        try:
            workflow = await self._require_managed(workflow_id)
            findings = await self._check_stored(workflow)
            findings += [f for f in await self._callee_findings(workflow_id, workflow.get("nodes"),
                                                                workflow.get("settings")) if f not in findings]
            blocking = [f for f in findings if f["level"] == "error"]
            if blocking:
                await status.error(f"{workflow_id}: not published, {len(blocking)} blocking finding(s)")
                return {"status": "error", "error": "the workflow has blocking findings; fix and test it first",
                        "findings": findings}
            version = str(workflow.get("versionId") or "")
            proof = await self._tested_in(workflow_id, version)
            if proof is None:
                return await self._fail(status, f"{workflow_id}: its current version has no successful test "
                                                f"run among the newest {TESTED_SCAN} successful runs -- run "
                                                f"n8n_test_workflow on it first")
            # By version id: an edit after these checks must not go live untested.
            answer = (await self._mcp("publish_workflow", {"workflowId": workflow_id, "versionId": version})).payload
        except N8nError as exc:
            return await self._fail(status, str(exc))
        await status.end(f"published {workflow_id} {_short(workflow.get('name'))}, proven by execution {proof}")
        return {"status": "success", "workflow_id": workflow_id, "active_version_id": answer.get("activeVersionId"),
                "proven_by_execution": proof, "webhooks": _untrusted(self._production_urls(workflow)),
                "editor_url": self._editor_url(workflow_id)}

    async def unpublish_workflow(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        workflow_id = params.get("workflow_id")
        if not self.allow_publish:
            return await self._fail(status, "taking workflows offline is switched off with publishing (allow_publish)")
        try:
            workflow = await self._require_managed(workflow_id)
            await self._mcp("unpublish_workflow", {"workflowId": workflow_id})
        except N8nError as exc:
            return await self._fail(status, str(exc))
        was_published = bool(workflow.get("activeVersionId"))
        await status.end(f"unpublished {workflow_id} {_short(workflow.get('name'))}"
                         + ("" if was_published else " (was not published)"))
        return {"status": "success", "workflow_id": workflow_id, "was_published": was_published}

    async def archive_workflow(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        workflow_id = params.get("workflow_id")
        if not self.allow_publish:
            return await self._fail(status, "archiving is switched off with publishing (allow_publish)")
        try:
            workflow = await self._require_managed(workflow_id)
            await self._mcp("archive_workflow", {"workflowId": workflow_id})
        except N8nError as exc:
            return await self._fail(status, str(exc))
        await status.end(f"archived {workflow_id} {_short(workflow.get('name'))}")
        return {"status": "success", "workflow_id": workflow_id, "archived": True,
                "note": "an archived workflow is restored in the n8n editor"}
