"""Tools that read n8n's node catalogue and validate code: search, types, resources, best practices, SDK reference, credentials."""

from __future__ import annotations

import logging
import math
from typing import Any

from .base import (
    BEST_PRACTICE_TECHNIQUES,
    CAP_NODE_TYPES,
    CAP_SDK_SECTION,
    CAP_SEARCH,
    CAP_SMALL,
    SDK_SECTIONS,
    _cap,
    _credential_list,
    _NoStatus,
    _short,
    _untrusted,
)
from .checks import WorkflowChecks
from .client import N8nError
from .validate import (
    check_workflow,
    classify_node_validation,
    format_version,
    node_type_errors,
)

logger = logging.getLogger(__name__)


class NodeTools(WorkflowChecks):
    """Tools that read n8n's node catalogue and validate code: search, types, resources, best practices, SDK reference, credentials."""

    async def search_nodes(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        queries = params.get("queries")
        if isinstance(queries, str):
            queries = [queries]
        if not isinstance(queries, list) or not queries or not all(isinstance(q, str) and q.strip() for q in queries):
            return await self._fail(status, "queries: give one or two search terms")
        if len(queries) > 2:
            return await self._fail(status, "queries: at most 2 per call -- the answer grows with each")
        arguments = {"queries": queries}
        if params.get("usage") in ("workflow", "agentTool"):
            arguments["usage"] = params["usage"]
        try:
            result = await self._mcp("search_nodes", arguments)
        except N8nError as exc:
            return await self._fail(status, str(exc))
        text, truncated = _cap(result.text, CAP_SEARCH)
        await status.end(f"{len(queries)} term(s) {_short(', '.join(queries))}: {len(result.text)} chars")
        # Node descriptions: a community node's author wrote them, not n8n.
        return {"status": "success", "data": _untrusted(text), "truncated": truncated}

    async def get_node_types(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        nodes = params.get("nodes")
        if not isinstance(nodes, list) or not nodes or len(nodes) > 3:
            return await self._fail(status, "nodes: one to three {node_id, version?, resource?, operation?}")
        node_ids, pairs = [], []
        for node in nodes:
            if not isinstance(node, dict) or not node.get("node_id"):
                return await self._fail(status, "every entry in nodes needs node_id")
            entry = {"nodeId": str(node["node_id"])}
            for key in ("version", "resource", "operation", "mode"):
                if node.get(key) not in (None, ""):
                    entry[key] = format_version(node[key]) if key == "version" else str(node[key])
            node_ids.append(entry)
            if "version" in entry:
                pairs.append((entry["nodeId"], entry["version"]))
        try:
            result = await self._mcp("get_node_types", {"nodeIds": node_ids})
        except N8nError as exc:
            return await self._fail(status, str(exc))
        errors = sorted(set(node_type_errors(result.text, pairs).values()))
        if "# Errors" in result.text and not errors:
            section = result.text[result.text.find("# Errors"):]
            errors = [line.strip(" -*") for line in section.splitlines()[1:6] if line.strip(" -*")]
        text, truncated = _cap(result.text, CAP_NODE_TYPES)
        await status.end(f"{len(node_ids)} type(s), {len(result.text)} chars, {len(errors)} error(s)")
        return {"status": "success", "data": _untrusted(text), "errors": errors, "truncated": truncated}

    async def explore_node_resources(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        required = ("node_type", "version", "method_name", "method_type", "credential_type", "credential_id")
        missing = [k for k in required if params.get(k) in (None, "")]
        if missing:
            return await self._fail(status, f"missing: {', '.join(missing)}")
        if params["method_type"] not in ("listSearch", "loadOptions"):
            return await self._fail(status, "method_type: listSearch or loadOptions")
        try:
            version = float(params["version"])
        except (TypeError, ValueError, OverflowError):
            version = math.nan
        if not math.isfinite(version):
            return await self._fail(status, "version: the node's typeVersion, a number such as 2.1")
        arguments = {"nodeType": params["node_type"], "version": version,
                     "methodName": params["method_name"], "methodType": params["method_type"],
                     "credentialType": params["credential_type"], "credentialId": str(params["credential_id"])}
        for key, mcp_key in (("filter", "filter"), ("pagination_token", "paginationToken"),
                             ("current_node_parameters", "currentNodeParameters")):
            if params.get(key) not in (None, ""):
                arguments[mcp_key] = params[key]
        try:
            result = await self._mcp("explore_node_resources", arguments)
        except N8nError as exc:
            return await self._fail(status, str(exc))
        text, truncated = _cap(result.text, CAP_SMALL)
        await status.end(f"{_short(params['method_name'])} on {_short(params['node_type'])}: {len(result.text)} chars")
        return {"status": "success", "data": _untrusted(text), "truncated": truncated}

    async def get_best_practices(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        technique = params.get("technique")
        if technique not in BEST_PRACTICE_TECHNIQUES:
            return await self._fail(status, f"technique: one of {', '.join(BEST_PRACTICE_TECHNIQUES)}")
        try:
            result = await self._mcp("get_workflow_best_practices", {"technique": technique})
        except N8nError as exc:
            return await self._fail(status, str(exc))
        text, truncated = _cap(result.text, CAP_SMALL)
        await status.end(f"{technique}: {len(result.text)} chars of guidance")
        return {"status": "success", "result": text, "truncated": truncated}

    async def get_sdk_reference(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        section = params.get("section")
        if section not in SDK_SECTIONS:
            return await self._fail(status, f"section: one of {', '.join(SDK_SECTIONS)} "
                                            f"(the whole reference is ~50k chars, so one at a time)")
        try:
            result = await self._mcp("get_workflow_sdk_reference", {"section": section})
        except N8nError as exc:
            return await self._fail(status, str(exc))
        text, truncated = _cap(result.text, CAP_SDK_SECTION)
        await status.end(f"section {section}: {len(result.text)} chars")
        return {"status": "success", "result": text, "truncated": truncated}

    async def list_credentials(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        arguments: dict = {"limit": 200}
        if params.get("type"):
            arguments["type"] = str(params["type"])
        try:
            result = await self._mcp("list_credentials", arguments)
        except N8nError as exc:
            return await self._fail(status, str(exc))
        creds = [{"id": str(c["id"]), "name": str(c.get("name", "")), "type": str(c.get("type", ""))}
                 for c in _credential_list(result.payload)][:100]
        await status.end(f"{len(creds)} credential(s)" + (f" of type {_short(params['type'])}" if params.get("type") else ""))
        return {"status": "success", "count": len(creds), "data": _untrusted(creds)}

    # ── §3.2 workflows ────────────────────────────────────────────────────

    async def validate_node_config(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        nodes = params.get("nodes")
        if not isinstance(nodes, list) or not nodes or len(nodes) > 50:
            return await self._fail(status, "nodes: 1 to 50 node configs {type, typeVersion, parameters}")
        policy = [f for n in nodes if isinstance(n, dict)
                  for f in check_workflow({"nodes": [n]}, blocked=self.blocked, review=self.review)
                  if f["code"] in ("BLOCKED_NODE", "REVIEW_NODE")]
        try:
            result = await self._mcp("validate_node_config", {"nodes": nodes})
        except N8nError as exc:
            return await self._fail(status, str(exc))
        payload = result.payload if isinstance(result.payload, dict) else {}
        errors = classify_node_validation(payload) + [f for f in policy if f["level"] == "error"]
        warnings = [f for f in policy if f["level"] == "warning"]
        await status.end(f"{len(nodes)} node(s): {len(errors)} error(s), {len(warnings)} warning(s)")
        return {"status": "success", "ok": not errors, "errors": errors, "warnings": warnings}

    async def validate_workflow(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        code = params.get("code")
        if not isinstance(code, str) or not code.strip():
            return await self._fail(status, "code: the workflow as n8n Workflow SDK code")
        try:
            errors, warnings = await self._validate_code(code)
        except N8nError as exc:
            return await self._fail(status, str(exc))
        await status.end(f"{len(errors)} error(s), {len(warnings)} warning(s)")
        return {"status": "success", "ok": not errors, "errors": errors, "warnings": warnings}
