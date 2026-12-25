"""The MCP gateway a run's CLI reaches the caller's tools through: a workdir's gateway entry checked, the grant
of a run revoked at its end, the tools the caller's session sees.
"""
from __future__ import annotations

import json
import logging
import re
import subprocess
import urllib.parse
from typing import Any, Optional, Sequence

from agent_system.core.cancellation import CancellationToken, get_cancellation_manager
from agent_system.servers.agent.components.tool_call_contract import FRAMEWORK_REQUEST_ID_KEYS
# The transport names the MCP client dials by ("streaming" is HTTP, "http+sse" SSE); stdio and a typo are not
# among them.
from plugins.mcp_client.connection import _SSE_ALIASES, _STREAMABLE_HTTP_ALIASES

from . import cli_stream
from . import task_parts
from .constants import MAX_SCHEMA_CHARS

logger = logging.getLogger(__name__)


# run id -> the token of its gateway grant, for the revoke at its end. In memory, as the grants are (the gateway
# serves in this process only): a run another process finalizes has its grant end by its time limit.
_GRANTS: dict[str, str] = {}


def _pick_task_tool_name(existing: Sequence[str]) -> str:
    """Pick a bare MCP tool name for reading outsourced task parts that does not collide with the run's other tools."""
    taken = set(existing)
    return task_parts.TASK_TOOL_FALLBACK_NAME if task_parts.TASK_TOOL_NAME in taken else task_parts.TASK_TOOL_NAME


def _revoke(run_id: str) -> None:
    token = _GRANTS.pop(run_id, None)
    if token:
        from plugins.mcp_gateway import grants
        grants.revoke(token)


def parse_gateway_config(entry: Any) -> tuple[Optional[dict], str]:
    """Validate and normalize a workdir's ``gateway:`` config block.

    Public API for plugins configuring coding_cli workdir gateways. Returns
    ``(normalized_gateway_dict, "")`` on success (or ``(None, "")`` when *entry*
    is ``None``), or ``(None, error_message)`` when invalid.
    """
    if entry is None:
        return None, ""
    if not isinstance(entry, dict):
        return None, "gateway: {tools: [...], ...}"
    unknown = set(entry) - {"tools", "pin", "allowed", "read_only", "confined", "instance", "caller", "with_web"}
    if unknown:
        # A misspelt `allowed` or `pin` would leave the grant wider than meant.
        return None, (f"gateway: unknown key(s) {sorted(unknown)} -- tools, pin, allowed, read_only, confined, "
                      "instance, caller, with_web")
    caller, with_web = entry.get("caller"), entry.get("with_web")
    if not all(value is None or isinstance(value, bool) for value in (caller, with_web)):
        # `caller: 1` equals True and is none: read as no caller, it left a fixed gateway of every tool.
        return None, "gateway.caller, gateway.with_web: true or false"
    if with_web and not caller:
        return None, "gateway.with_web: only with caller: true -- another gateway says read_only or confined"
    if caller and (entry.get("read_only") is True or entry.get("confined") is True):
        # They vouch for the tools the workdir names; a caller's are whatever agent calls. Beside web: with_web.
        return None, ("gateway.read_only, gateway.confined: not with caller: true -- the tools are the caller's "
                      "own, whichever agent that is; beside web say with_web")
    # caller: the run reaches its caller's own tools; `tools` then only narrows them, every one without it.
    tools = entry.get("tools") if entry.get("tools") is not None or not caller else ["*"]
    pin, allowed = entry.get("pin") or {}, entry.get("allowed") or {}
    instance = entry.get("instance") or "mcp_gateway"
    if not isinstance(tools, list) or not tools or not all(isinstance(t, str) and t for t in tools):
        return None, "gateway.tools: a list of tool name patterns"
    if not isinstance(pin, dict) or not all(
            isinstance(pattern, str) and pattern and isinstance(keys, list) and keys
            and all(isinstance(k, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", k)
                    and k not in FRAMEWORK_REQUEST_ID_KEYS for k in keys)
            for pattern, keys in pin.items()):
        return None, "gateway.pin: {tool pattern: [the parameters a run must fix]} (run_task pin)"
    confined = entry.get("confined") is True
    if confined and not pin:
        return None, "gateway.confined: needs a pin -- the bindings are what holds the writes to the run"
    if not isinstance(allowed, dict) or not all(
            isinstance(pattern, str) and pattern and isinstance(rules, dict) and rules
            and all(isinstance(path, str) and path and isinstance(values, list) and values
                    for path, values in rules.items())
            for pattern, rules in allowed.items()):
        return None, "gateway.allowed: {tool pattern: {path: [values]}}"
    from plugins.mcp_gateway.grants import _check_path
    try:
        for rules in allowed.values():
            for path in rules:
                _check_path(path)       # the gateway's own check, which would refuse every run
    except ValueError as exc:
        return None, f"gateway.{exc}"
    if not isinstance(instance, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", instance):
        return None, "gateway.instance: a plugin instance name"
    return {"instance": instance, "tools": tools, "pin": {p: sorted(set(k)) for p, k in pin.items()},
            "allowed": allowed, "read_only": entry.get("read_only") is True, "confined": confined,
            "caller": caller is True, "with_web": with_web is True}, ""


# Deprecated private alias kept until external plugins migrate to parse_gateway_config.
_gateway = parse_gateway_config


def _pin_problem(pin: Any, required: dict[str, list[str]]) -> str:
    """Why ``pin`` (a run's tool bindings, {tool pattern: {parameter: value}}) does not do for a gateway that
    requires ``required`` ({tool pattern: [parameters]}), or "". More than required only narrows the run further;
    the gateway checks the rest of the form when it issues the grant."""
    if not isinstance(pin, dict) or not all(
            isinstance(pattern, str) and pattern and isinstance(values, dict) and values
            and all(isinstance(k, str) and isinstance(v, (str, int, float)) for k, v in values.items())
            for pattern, values in pin.items()):
        return "pin: {tool pattern: {parameter: value}} -- values text, number or true/false"
    missing = [f"{pattern}: {key}" for pattern, keys in required.items() for key in keys
               if key not in (pin.get(pattern) or {})]
    return f"pin: this workdir's runs must fix {', '.join(missing)}" if missing else ""


def _transport(cfg: Any) -> str:
    return str(getattr(cfg, "transport", None) or "streaming").lower()


def _usable_mcp(name: str, cfg: Any) -> bool:
    """An operator's MCP server a run may load: one Claude Code dials, over a
    transport the MCP client knows. A stdio server would be started instead,
    its command and env written to disk; a misspelt transport the client
    refuses. The name goes into --allowedTools, a comma or space there would
    allow more. The url goes into the run's MCP file as it is: one carrying a
    user, a password or a query (a key) would put it on disk -- Claude Code's
    docs expand ${VAR} in a url too, unmeasured, so such a server is refused."""
    url = str(getattr(cfg, "url", "") or "")
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    return (bool(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name)) and cfg is not None
            and bool(getattr(cfg, "enabled", False) and url) and not (parts.username or parts.password or parts.query)
            and _transport(cfg) in _STREAMABLE_HTTP_ALIASES | _SSE_ALIASES)


def _schema_ok(schema: Any) -> bool:
    try:
        return (isinstance(schema, dict) and cli_stream.nesting(schema) <= cli_stream.MAX_NESTING
                and len(subprocess.list2cmdline([json.dumps(schema, allow_nan=False)])) <= MAX_SCHEMA_CHARS)
    except (TypeError, ValueError):
        return False


def _session_vars(agent: Any, session_id: str) -> Optional[dict]:
    """The template vars of the calling agent's session (a book's id, say): its tools see them through the gateway as
    they do in the agent's own calls -- the gateway's runner, which runs them, knows nothing of that session. The
    agent is the tool call's own, or, for a run that is the agent's model call (llm_coding_cli), the run's."""
    if agent is None:
        from agent_system.core.request_context import current_run_agent
        agent = current_run_agent.get()
    tracker = getattr(agent, "_session_tracker", None)
    if tracker is None or not session_id:
        return None
    return dict(tracker.get_session_template_vars(session_id) or {}) or None


def _turn_token(request_id: Any) -> Optional[CancellationToken]:
    """The cancellation token of the turn that made a call. A call's request id is its turn's with a suffix (``abc_007``,
    a sub-agent's ``abc_007_async_x1_003``), so the nearest id up the chain that holds a token is that turn's; a stop
    of a turn above it reaches it too, the manager cancels by prefix. None for a caller without one (a state machine)."""
    manager = get_cancellation_manager()
    rid = str(request_id or "")
    while rid:
        token = manager.get_token(rid)
        if token is not None:
            return token
        rid = rid.rpartition("_")[0]
    return None
