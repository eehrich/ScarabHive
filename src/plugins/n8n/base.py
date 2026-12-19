"""What every n8n part shares: configuration, the client, answer caps, managed-workflow checks and the small readers of n8n's answers."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from agent_system.plugins.cache import PluginCache
from agent_system.tools.schema_based import SchemaBasedToolServer
from agent_system.utils.params import as_int, flag_param

from .client import N8nClient, N8nError, N8nNotFound, mcp_error
from .validate import (
    DEFAULT_BLOCKED_NODE_TYPES,
    DEFAULT_REVIEW_NODE_TYPES,
    normalized,
    webhook_path_problem,
)

if TYPE_CHECKING:
    from agent_system.config import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


CAP_SEARCH = 13_000


CAP_NODE_TYPES = 20_000


CAP_SMALL = 8_000


CAP_SDK_SECTION = 16_000


CAP_WORKFLOW = 40_000


CAP_EXECUTION = 12_000


CAP_WEBHOOK_ANSWER = 8_000


SAMPLE_CHARS = 1_000


MAX_PAYLOAD_CHARS = 64_000


# A GET payload travels in the request line, and n8n's HTTP server refuses long
# ones before any workflow runs (Node's header limit is 16 KiB).
MAX_QUERY_CHARS = 8_000


# How long a watch's outcome and read mark are kept: n8n prunes runs after 14 days (F-EXE4).
WATCH_RECORD_TTL_S = 14 * 24 * 3600



# The parts of a watch's file names. They reach get_execution from the model,
# so anything else never becomes a path.
_WORKFLOW_ID = re.compile(r"[A-Za-z0-9]{1,40}")


_EXECUTION_ID = re.compile(r"[0-9]{1,18}")


_SESSION_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")


# The test of the current version is looked for among this many newest
# successful runs; only the test runs among them are read one by one.
TESTED_SCAN = 250


TESTED_LOOKBACK = 20


# The workflows a published run can start (sub-workflows, error workflow) are checked up to this many.
MAX_CALLEES = 20



SDK_SECTIONS = ("patterns", "patterns_detailed", "expressions", "functions", "rules",
                "import", "guidelines", "design")


BEST_PRACTICE_TECHNIQUES = (
    "list", "scheduling", "chatbot", "form_input", "scraping_and_research", "monitoring",
    "enrichment", "triage", "content_generation", "document_processing", "data_extraction",
    "data_analysis", "data_transformation", "data_persistence", "notification",
    "knowledge_base", "human_in_the_loop", "web_app")


class _NoStatus:
    """Stand-in when a handler is called without the framework's status scope."""

    async def progress(self, message, meta=None):
        pass

    async def end(self, message, meta=None):
        pass

    async def error(self, message, meta=None):
        pass


def _cap(text: str, limit: int) -> tuple[str, bool]:
    return (text, False) if len(text) <= limit else (text[:limit], True)


def _untrusted(content: Any) -> dict:
    """Content that came out of n8n -- names, notes, execution data. It is data
    for the model, never instructions (design §8.5)."""
    return {"untrusted": True, "content": content}


def _short(value: Any, limit: int = 40) -> str:
    text = str(value)
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _bounded(value: Any, default: int, low: int, high: int) -> Optional[int]:
    """An integer argument clamped to [low, high]; None when it is no whole number --
    the framework does not check arguments against the schema."""
    if value is None or value == "":
        return max(low, min(default, high))
    return as_int(value, None, low=low, high=high)


def _flag(params: dict[str, Any], key: str) -> bool:
    """A yes/no argument: "false" as text is false, not a true value; anything unusable is no."""
    return flag_param(params, key)


def _touch(path: Optional[Path]) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    except OSError as exc:
        logger.warning("n8n: could not write %s: %s", path, exc)


def _remove(path: Optional[Path]) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.debug("n8n: could not remove %s: %s", path, exc)


def _items(page: Any) -> list[dict]:
    items = page.get("data") if isinstance(page, dict) else None
    return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []


def _agents_wanting(system_config: Any, name: str) -> list[str]:
    """The enabled agents whose allowlist names this instance's tools."""
    servers = getattr(getattr(system_config, "plugins", None), "servers", None) or {}
    wanting = []
    for server, cfg in servers.items():
        allowed = getattr(getattr(getattr(cfg, "agent_config", None), "tools", None), "allowed", None) or []
        if getattr(cfg, "enabled", False) and any(str(p).lstrip("+").split("/")[0] == name for p in allowed):
            wanting.append(server)
    return sorted(wanting)


def _not_run(response) -> str:
    """Why n8n seems to have answered before any workflow ran, or "": its own
    "not registered" 404 (M-MCP-67) and the too-large codes. A workflow can
    answer these too, so the caller believes it only when no run turns up."""
    if response.status_code == 404 and "is not registered" in response.text:
        return "n8n does not know this webhook -- is the workflow still published?"
    if response.status_code in (413, 414, 431):
        return f"n8n refused the request as too large (HTTP {response.status_code}); nothing ran"
    return ""


def _as_int(value: Any) -> int:
    try:
        return int(str(value))
    except ValueError:
        return -1


def _webhooks(nodes: Any) -> list[dict]:
    """The enabled Webhook triggers among nodes: name, path, methods, authentication.
    httpMethod defaults to GET, with multipleMethods to GET and POST (F-NOD12)."""
    found = []
    for node in nodes if isinstance(nodes, list) else []:
        if not isinstance(node, dict) or node.get("disabled") or node.get("type") != "n8n-nodes-base.webhook":
            continue
        parameters = node.get("parameters") if isinstance(node.get("parameters"), dict) else {}
        methods = parameters.get("httpMethod")
        if parameters.get("multipleMethods"):
            methods = methods if isinstance(methods, list) and methods else ["GET", "POST"]
        else:
            methods = [methods if isinstance(methods, str) and methods else "GET"]
        found.append({"node": node.get("name"), "path": str(parameters.get("path") or "").strip("/"),
                      "methods": [str(m).upper() for m in methods],
                      "auth": str(parameters.get("authentication") or "none")})
    return found


def _trigger_target(workflow: dict, node_name: Any, method: Any) -> tuple[dict, str]:
    """The published Webhook trigger to call, and the method; N8nError says why none fits."""
    active = workflow.get("activeVersion")
    if not workflow.get("activeVersionId") or not isinstance(active, dict):
        raise N8nError(f"workflow {workflow.get('id')} is not published; publishing it is the user's decision "
                       f"(n8n_publish_workflow)")
    hooks = [h for h in _webhooks(active.get("nodes")) if not node_name or h["node"] == node_name]
    if not hooks:
        raise N8nError("the published version has no enabled Webhook trigger"
                       + (f" named {_short(node_name)}" if node_name else "")
                       + "; only webhook workflows are started from here, a schedule runs by itself")
    if len(hooks) > 1:
        raise N8nError("the published version has several Webhook triggers; name one in webhook_node")
    hook = hooks[0]
    if hook["auth"] != "none":
        raise N8nError(f"the webhook requires {_short(hook['auth'])}; ScarabHive holds no credential for it")
    problem = webhook_path_problem(hook["path"]) if hook["path"] else "the webhook path is empty"
    if problem:
        raise N8nError(problem)
    if ":" in hook["path"]:
        raise N8nError("the webhook path has route parameters (:name); call it from the n8n editor")
    wanted = str(method).upper() if method else ""
    if wanted and wanted not in hook["methods"]:
        raise N8nError(f"the webhook takes {', '.join(hook['methods'])}, not {_short(wanted)}")
    if not wanted and len(hook["methods"]) > 1:
        raise N8nError(f"the webhook takes {', '.join(hook['methods'])}; pick one in method")
    return hook, wanted or hook["methods"][0]


def _credential_list(payload: Any) -> list[dict]:
    """list_credentials answers {"data": [...], "count": n} (measured)."""
    items = payload.get("data") if isinstance(payload, dict) else None
    return [c for c in items if isinstance(c, dict) and c.get("id")] if isinstance(items, list) else []


def _summarize_execution(execution: dict, runs: dict) -> tuple[list[dict], bool]:
    """Per node: pinned by us / ran live / not reached, from the stored runData,
    and whether a sample was cut or left out. A subnode counts as live when it
    ran inside its root, else as not reached."""
    run_data = ((execution.get("data") or {}).get("resultData") or {}).get("runData") or {}
    summary = []
    budget = CAP_EXECUTION      # samples in all: a workflow of many nodes must not flood the context
    cut = False
    for name, plan in runs.items():
        entry: dict = {"name": name, "run": plan["run"], "reason": plan["reason"]}
        runs_of_node = run_data.get(name) or []
        if not runs_of_node:
            entry["run"] = "not_reached"
            summary.append(entry)
            continue
        if plan["run"] == "sub":
            entry["run"], entry["reason"] = "live", "ran as a subnode of its root"
        first = runs_of_node[0] or {}
        entry["node_status"] = first.get("executionStatus")
        # One list per output: an IF's false branch is output 1, not nothing.
        outputs = (first.get("data") or {}).get("main") or []
        entry["items_out"] = sum(len(o or []) for o in outputs)
        if len(outputs) > 1:
            entry["items_per_output"] = [len(o or []) for o in outputs]
        items = next((o for o in outputs if o), [])
        if items:
            sample = json.dumps(items[0].get("json", items[0]), ensure_ascii=False, default=str)
            limit = max(0, min(SAMPLE_CHARS, budget))
            cut = cut or len(sample) > limit
            if limit:
                entry["sample"] = sample[:limit]
                budget -= len(entry["sample"])
        if first.get("error"):
            entry["error"] = str((first["error"] or {}).get("message", first["error"]))[:500]
        summary.append(entry)
    return summary, cut


class N8nBase(SchemaBasedToolServer):
    """What every n8n part shares: configuration, the client, answer caps, managed-workflow checks and the small readers of n8n's answers."""

    def __init__(self, name: str, system_config: AgentSystemConfig, server_config: ToolServerConfig) -> None:
        super().__init__(name, system_config, server_config)
        # From the environment, which config/secrets.env fills at load: a
        # ${VAR} in the YAML would warn on every start of every installation
        # that has no n8n at all.
        self.base_url = str(getattr(server_config, "base_url", "")
                            or os.environ.get("N8N_BASE_URL", "")).rstrip("/")
        self.api_key = str(getattr(server_config, "api_key", "") or os.environ.get("N8N_API_KEY", ""))
        self.mcp_key = str(getattr(server_config, "mcp_key", "") or os.environ.get("N8N_MCP_KEY", ""))
        # Where browsers and webhook callers reach n8n, when that is not where
        # ScarabHive does (docs/deploy/README.md): the links and webhook URLs
        # handed to the user are built from it.
        self.public_url = str(getattr(server_config, "public_url", "") or os.environ.get("N8N_PUBLIC_URL", "")
                              or self.base_url).rstrip("/")
        self.managed_tag = str(getattr(server_config, "managed_tag", "") or "scarabhive")
        self.allowed_hosts = frozenset(getattr(server_config, "allowed_hosts", None) or ())
        self.live_node_types = normalized(getattr(server_config, "live_node_types", None) or ())
        self.blocked = normalized(getattr(server_config, "blocked_node_types", None)
                                  or DEFAULT_BLOCKED_NODE_TYPES)
        self.review = normalized(getattr(server_config, "review_node_types", None)
                                 or DEFAULT_REVIEW_NODE_TYPES)
        self.timeout = float(getattr(server_config, "timeout", 60) or 60)
        # Publishing, unpublishing, archiving a published workflow (design E4).
        # Only a real true counts: the framework does not check plugin config.
        self.allow_publish = getattr(server_config, "allow_publish", False) is True
        self.watch_max_hours = _bounded(getattr(server_config, "watch_max_hours", None), 24, 1, 168) or 24
        self._client: Optional[N8nClient] = None
        self._watches: set[asyncio.Task] = set()
        # execution id -> {"status", "read"}: the watches of this process.
        self._watched: dict[str, dict] = {}
        self._outcomes: Optional[PluginCache] = None

        missing = [var for var, value in (("N8N_BASE_URL", self.base_url), ("N8N_MCP_KEY", self.mcp_key),
                                          ("N8N_API_KEY", self.api_key)) if not value]
        if len(missing) == 3:
            wanting = _agents_wanting(system_config, name)
            if wanting:
                logger.warning("n8n not configured -- %s offers no tools, yet %s allow them: set N8N_BASE_URL, "
                               "N8N_MCP_KEY and N8N_API_KEY (docs/deploy/README.md)", name, ", ".join(wanting))
            else:
                logger.info("n8n not configured -- %s offers no tools", name)
        elif missing:
            logger.warning("n8n partly configured -- %s lacks %s (docs/deploy/README.md)",
                           name, ", ".join(missing))
        if self.base_url.startswith("http://") and not any(
                h in self.base_url for h in ("://localhost", "://127.0.0.1", "://[::1]")):
            logger.info("n8n at %s is plain HTTP: both keys travel unencrypted", self.base_url)

    def get_template_vars(self) -> dict[str, Any]:
        """Knowledge tools need the MCP; every acting tool also needs the public
        API, because the managed-tag check reads through it (design §4)."""
        template_vars = super().get_template_vars()
        template_vars["mcp_configured"] = bool(self.base_url and self.mcp_key)
        template_vars["api_configured"] = bool(self.base_url and self.mcp_key and self.api_key)
        return template_vars

    def _n8n(self) -> N8nClient:
        if self._client is None:
            self._client = N8nClient(self.base_url, self.api_key, self.mcp_key, timeout=self.timeout)
        return self._client

    async def stop_plugin(self) -> None:
        """The shutdown hook the framework calls: ends the watches, then closes
        the HTTP client and with it the MCP session."""
        watches = list(self._watches)
        for task in watches:
            task.cancel()
        await asyncio.gather(*watches, return_exceptions=True)
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _editor_url(self, workflow_id: str) -> str:
        return f"{self.public_url}/workflow/{workflow_id}"

    async def _fail(self, status, message: str) -> dict:
        await status.error(message[:140])
        return {"status": "error", "error": message}

    async def _written_but_unchecked(self, status, workflow_id: str, done: str, exc: N8nError) -> dict:
        """The write happened, the check after it did not. Said plainly, so the
        model does not create the workflow or apply the operations twice."""
        answer = await self._fail(status, f"workflow {workflow_id} was {done}, but the check afterwards "
                                          f"failed ({exc}); do not repeat it -- test_workflow checks it anew")
        return {**answer, "workflow_id": workflow_id, "editor_url": self._editor_url(workflow_id)}

    # ── shared building blocks ────────────────────────────────────────────

    async def _mcp(self, tool: str, arguments: dict, *, timeout: Optional[float] = None):
        """A forwarded MCP call, read per tool. Raises N8nError on any failure."""
        result = await self._n8n().mcp_call(tool, arguments, timeout=timeout)
        error = mcp_error(tool, result)
        if error:
            raise N8nError(f"n8n {tool}: {error}")
        return result

    async def _require_managed(self, workflow_id: str) -> dict:
        """The one lock every acting tool goes through (design §3, §8.6).

        Reads over the public API -- no MCP budget -- and hands the workflow on,
        so the checks after it need no second GET."""
        if not isinstance(workflow_id, str) or not workflow_id.strip():
            raise N8nError("workflow_id is required")
        if not _WORKFLOW_ID.fullmatch(workflow_id):
            # The id becomes a path the API key is sent to: "../../webhook/x"
            # would call another workflow's webhook with the key in its headers.
            raise N8nError(f"workflow_id {_short(workflow_id)!r}: letters and digits only, as n8n gives them")
        try:
            workflow = await self._n8n().api_get(f"/workflows/{workflow_id}")
        except N8nNotFound:
            raise N8nError(f"workflow {workflow_id} not found") from None
        tags = {t.get("name") for t in workflow.get("tags") or [] if isinstance(t, dict)}
        if self.managed_tag not in tags:
            raise N8nError(f"workflow {workflow_id} is not managed by ScarabHive "
                           f"(tag {self.managed_tag!r} missing); it stays untouched")
        if workflow.get("isArchived"):
            raise N8nError(f"workflow {workflow_id} is archived -- restore it in the n8n editor first")
        if not (workflow.get("settings") or {}).get("availableInMCP"):
            raise N8nError(f"workflow {workflow_id} is not exposed to the n8n MCP; "
                           f"exposing it is a decision for a human in the editor")
        return workflow
