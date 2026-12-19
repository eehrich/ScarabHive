"""Checks on a workflow before and after it is stored: blocked nodes, credentials, node types, callees, tests, production URLs."""

from __future__ import annotations

import logging
from typing import Any, Optional

from .base import (
    _WORKFLOW_ID,
    MAX_CALLEES,
    TESTED_LOOKBACK,
    TESTED_SCAN,
    N8nBase,
    _credential_list,
    _items,
    _short,
    _webhooks,
)
from .client import N8nError, N8nNotFound
from .validate import (
    callee_ids,
    check_workflow,
    classify_workflow_validation,
    code_precheck,
    finding,
    format_version,
    node_type_errors,
    normalize_type,
)

logger = logging.getLogger(__name__)


class WorkflowChecks(N8nBase):
    """Checks on a workflow before and after it is stored: blocked nodes, credentials, node types, callees, tests, production URLs."""

    async def _callee_findings(self, workflow_id: str, nodes: Any, settings: Any) -> list[dict]:
        """Block-list findings in the workflows a run can start, transitively.
        A test pins the call and never runs the callee (M-MCP-53), so without
        this a blocked node in a sub-workflow went live with its caller. The
        caller's own nodes are checked by the same policy: a version a person
        published in the editor never passed publish."""
        policy = ("BLOCKED_NODE", "EXECUTE_WORKFLOW_SOURCE")
        found = [f for f in check_workflow({"nodes": nodes if isinstance(nodes, list) else []},
                                           blocked=self.blocked, review=frozenset())
                 if f["code"] in policy]
        todo, seen = callee_ids(nodes, settings), {str(workflow_id)}
        while todo:
            callee_id = todo.pop()
            if callee_id in seen:
                continue
            seen.add(callee_id)
            if len(seen) > MAX_CALLEES:
                raise N8nError(f"workflow {workflow_id} starts more than {MAX_CALLEES - 1} other workflows; "
                               f"too many to check")
            if not _WORKFLOW_ID.fullmatch(callee_id):
                found.append(finding("SUB_WORKFLOW_UNCHECKED", "error",
                                     f"sub-workflow id {_short(callee_id)!r} is no n8n workflow id",
                                     fix_hint="reference a stored workflow by its id"))
                continue
            try:
                callee = await self._n8n().api_get(f"/workflows/{callee_id}")
            except N8nNotFound:
                found.append(finding("SUB_WORKFLOW_UNCHECKED", "error", f"sub-workflow {callee_id} does not exist",
                                     fix_hint="reference a stored workflow by its id"))
                continue
            active = callee.get("activeVersion") if isinstance(callee.get("activeVersion"), dict) else {}
            callee_nodes = [n for n in (callee.get("nodes") or []) + (active.get("nodes") or [])
                            if isinstance(n, dict)]
            for item in check_workflow({"nodes": callee_nodes}, blocked=self.blocked, review=frozenset()):
                if item["code"] in policy:
                    found.append({**item, "message": f"in sub-workflow {callee_id}: {item['message']}"})
            todo.extend(callee_ids(callee_nodes, callee.get("settings")))
        return found

    async def _credential_types(self) -> dict[str, str]:
        result = await self._mcp("list_credentials", {"limit": 200})
        return {str(c["id"]): str(c.get("type", "")) for c in _credential_list(result.payload)}

    async def _type_errors(self, workflow: dict) -> dict:
        """(type, version) pairs n8n does not know, via ONE get_node_types call.

        typeVersion 99 passes both n8n validators and the publish (M-MCP-H8,
        M-MCP-H9, F-VAL3); get_node_types names it (M-MCP-32, M-MCP-44)."""
        pairs = sorted({(n.get("type", ""), format_version(n.get("typeVersion", 1)))
                        for n in workflow.get("nodes") or [] if n.get("type")})
        if not pairs:
            return {}
        result = await self._mcp("get_node_types",
                                 {"nodeIds": [{"nodeId": t, "version": v} for t, v in pairs]})
        return node_type_errors(result.text, pairs)

    async def _check_stored(self, workflow: dict) -> list[dict]:
        """Policy and gap checks on what n8n really stored -- the binding check;
        the code pre-check before creating is only an early hint."""
        return check_workflow(workflow, blocked=self.blocked, review=self.review,
                              credentials=await self._credential_types(),
                              type_errors=await self._type_errors(workflow))

    # ── §3.1 node knowledge ───────────────────────────────────────────────

    async def _validate_code(self, code: str) -> tuple[list, list]:
        """Code pre-check plus n8n's validator, read correctly: valid:true with
        warnings that describe real errors is NOT ok (M-MCP-8)."""
        errors = code_precheck(code, self.blocked)
        result = await self._mcp("validate_workflow", {"code": code})
        n8n_errors, warnings = classify_workflow_validation(
            result.payload if isinstance(result.payload, dict) else {"errors": [result.text]})
        return errors + n8n_errors, warnings

    async def _refuse_operations(self, operations: list) -> Optional[str]:
        """The operations the builder may not send (design §3.2): removing our
        tag, adding a blocked type, a credential n8n does not know (it stores
        ghost ids unchecked, M-MCP-11), the setting that leaves a test without a
        stored execution (M-MCP-41)."""
        credentials: Optional[dict] = None
        for index, op in enumerate(operations):
            if not isinstance(op, dict) or not op.get("type"):
                return f"operation {index}: needs a type"
            kind = op["type"]
            if kind == "removeTags" and self.managed_tag in (op.get("names") or []):
                return f"operation {index}: the tag {self.managed_tag!r} marks the workflow as ours; it stays"
            if kind == "addNode":
                node_type = str((op.get("node") or {}).get("type", ""))
                if normalize_type(node_type) in self.blocked:
                    return f"operation {index}: node type {node_type} is blocked by policy"
            if kind == "setWorkflowSettings" and (op.get("settings") or {}).get("saveManualExecutions") is False:
                return (f"operation {index}: saveManualExecutions false would leave test runs without a "
                        f"stored execution, and nothing could prove the workflow works")
            if kind == "setNodeCredential":
                if credentials is None:
                    credentials = await self._credential_types()
                cred_id, key = str(op.get("credentialId", "")), str(op.get("credentialKey", ""))
                if cred_id not in credentials:
                    return f"operation {index}: credential {cred_id!r} does not exist (list_credentials)"
                if credentials[cred_id] != key:
                    return f"operation {index}: credential {cred_id!r} is a {credentials[cred_id]}, not a {key}"
        return None

    async def _tested_in(self, workflow_id: str, version: str) -> Optional[str]:
        """The id of a successful TEST run of exactly this version, or None.

        Only a test proves the draft: a production run ran the published
        version, and n8n stores a test as mode manual (M-MCP-70). The list
        leaves workflowVersionId empty; an execution read on its own carries it
        (M-MCP-65), so the newest test runs are read one by one."""
        if not version:
            return None
        # ponytail: one page; a workflow with more production runs since its test
        # than TESTED_SCAN is refused -- page on with nextCursor if that happens.
        page = await self._n8n().api_get("/executions", {"workflowId": workflow_id, "status": "success",
                                                         "limit": TESTED_SCAN})
        for item in [i for i in _items(page) if i.get("mode") == "manual"][:TESTED_LOOKBACK]:
            try:
                execution = await self._n8n().api_get(f"/executions/{item.get('id')}")
            except N8nNotFound:
                continue
            if isinstance(execution, dict) and execution.get("workflowVersionId") == version:
                return str(item.get("id"))
        return None

    def _production_urls(self, workflow: dict) -> list[dict]:
        urls = []
        for hook in _webhooks(workflow.get("nodes")):
            entry: dict = {"node": hook["node"], "methods": hook["methods"]}
            if ":" in hook["path"]:
                # n8n serves route parameters under another URL form (unmeasured): no guess.
                entry["note"] = "the path has route parameters; take the URL from the n8n editor"
            else:
                entry["url"] = f"{self.public_url}/webhook/{hook['path']}"
            urls.append(entry)
        return urls
