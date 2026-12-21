"""What one run of an outside CLI may call through the gateway, behind a token only that run holds.

A caller in the process that starts the CLI issues a grant for the run and revokes it when the run ends; the CLI
sends the token as ``Authorization: Bearer <token>`` to the gateway of that same process -- the API's route, or,
where no app serves one (agent-run), a listener of the process's own (``address``). Only the token's sha256 is
kept, in memory -- a grant does not outlive the process, and another process cannot issue one the gateway would
know.
"""
from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import logging
import math
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Iterator, Mapping, Optional

from agent_system.core.cancellation import CancellationToken
from agent_system.core.request_context import run_values
from agent_system.servers.agent.components.tool_bindings import form_problem

#: Gateway instances serving now (an enabled plugin adds its name): a grant for one that does not serve is refused.
_serving: set[str] = set()
#: Where a CLI reaches each serving instance, set with serve(): under the API's port, or a listener of its own.
_addresses: dict[str, str] = {}
#: Enabled instances that no app serves: the awaitable each starts its own listener with, on the first ask.
_listeners: dict[str, Callable[[], Awaitable[None]]] = {}
#: Serving instances whose address is not confirmed yet: what address() awaits before it names one (serve(check=)).
_checks: dict[str, Callable[[], Awaitable[None]]] = {}
_namers: dict[str, Callable[..., Awaitable[list[str]]]] = {}
_schemers: dict[str, Callable[..., Awaitable[dict[str, tuple[str, dict[str, Any]]]]]] = {}
_grants: dict[str, "Grant"] = {}
_lock = threading.Lock()
_MISSING = object()
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LocalTool:
    """A tool served directly by the gateway for one grant, without going through a runner agent."""

    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]


@dataclass
class Grant:
    gateway: str
    user_id: str
    tools: tuple[str, ...]          # fnmatch patterns on the flat tool name
    request_id: str                 # prefix of every call's request id
    pinned: dict[str, dict[str, Any]]  # the run's tool bindings: tool pattern -> {parameter: its only value}
    allowed: dict[str, dict[str, list[Any]]]  # tool pattern -> {path: allowed values}
    session_id: Optional[str]
    expires_at: float
    key: str                        # names the grant in logs, never the token
    cancel: CancellationToken = field(repr=False)
    #: The template vars of the issuing run's session (a project's id): the gateway sets them for session_id in its
    #: runner, whose tools read them there, until the grant ends.
    session_vars: dict[str, Any] = field(default_factory=dict, repr=False)
    calls: int = 0
    ended: bool = False
    seeded: bool = False            # its session_vars set in the gateway's runner (gateway.py)
    #: The agent whose dispatch_tool_call runs the grant's calls instead of the gateway's runner: the agent that
    #: started the run, for a CLI that answers as its model (llm_coding_cli). Its own allowlist is the ceiling then,
    #: its hooks see the calls, and the session is its own -- nothing is seeded. In memory, as the grant is.
    runner: Any = field(default=None, repr=False)
    #: Run-scoped tools answered by the gateway itself (e.g. reading outsourced parts of the run's task).
    local_tools: dict[str, LocalTool] = field(default_factory=dict, repr=False)
    #: What the issuing run holds (request_context.run_values: its wake depth, the LLM profile it hands its tools,
    #: ...): the run's calls through the gateway are made with it, as its own calls are.
    run_values: tuple = field(default=(), repr=False)
    _on_end: list[Callable[[], None]] = field(default_factory=list, repr=False)
    #: The loop its calls wait in (set by the first call): a revoke from another thread wakes it there.
    loop: Optional[asyncio.AbstractEventLoop] = field(default=None, repr=False)
    #: Where a run that answers as its runner's model has each of its calls kept, as the model saw it ({name,
    #: arguments, text, media, request_id: the id its status line ran under, None for a refused call}): its caller
    #: writes them into the agent's history (llm_coding_cli). None: nothing kept.
    steps: Optional[list[dict[str, Any]]] = field(default=None, repr=False)

    def next_request_id(self) -> str:
        self.calls += 1
        return f"{self.request_id}_mcp{self.calls:03d}"


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _check_path(path: Any) -> None:
    parts = path.split(".") if isinstance(path, str) else []
    if not parts or any(not part or part == "[]" or "[" in part.removesuffix("[]") for part in parts):
        raise ValueError(f"allowed: {path!r} is no path (keys joined by '.', '[]' after a list, e.g. 'operations[].op')")


def issue(user_id: str, tools: list[str], *, request_id: str, pinned: Optional[dict[str, Any]] = None,
          allowed: Optional[dict[str, dict[str, list[Any]]]] = None, session_id: Optional[str] = None,
          session_vars: Optional[dict[str, Any]] = None, ttl_s: float = 3600.0, gateway: str = "mcp_gateway",
          runner: Any = None, local_tools: Optional[Mapping[str, LocalTool]] = None,
          steps: Optional[list[dict[str, Any]]] = None) -> str:
    """A token for one run. ValueError for an argument that cannot hold, LookupError when ``gateway`` does not serve
    (not enabled, or not started in this process).

    ``runner``: the agent that runs the grant's calls -- the caller itself, whose tools the run then has
    (Grant.runner); None: the gateway's runner agent.
    ``local_tools``: run-scoped tools answered by the gateway itself (without a runner); when given, ``tools`` may
    be empty.
    ``steps``: a list the runner's calls are kept in, as the model saw them (Grant.steps); only with a runner.

    Issued in the context of the run it is for: the grant takes along what the run holds (Grant.run_values) -- a
    caller in a thread of its own runs there in a copy of that context (contextvars.copy_context().run)."""
    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id: the account the run's calls are made for")
    checked_local: dict[str, LocalTool] = {}
    if local_tools is not None:
        if not isinstance(local_tools, Mapping):
            raise ValueError("local_tools: {name: LocalTool}")
        for name, tool in local_tools.items():
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
                raise ValueError(f"local_tools: {name!r} is no plain tool name")
            if not isinstance(tool, LocalTool) or not callable(tool.handler) or not isinstance(tool.parameters, dict):
                raise ValueError(f"local_tools: {name!r} needs a LocalTool with parameters and a callable handler")
            checked_local[name] = tool
    if not isinstance(tools, (list, tuple)) or (not tools and not checked_local) or not all(
            isinstance(t, str) and t for t in tools):
        raise ValueError("tools: a non-empty list of tool name patterns")
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("request_id: the prefix of the run's calls (cost attribution)")
    if not isinstance(ttl_s, (int, float)) or not math.isfinite(ttl_s) or ttl_s <= 0:
        raise ValueError("ttl_s: seconds the token holds, more than 0")
    problem = form_problem(pinned) if pinned else None
    if problem:
        raise ValueError(f"pinned: {problem}")
    pinned = {pattern: dict(values) for pattern, values in (pinned or {}).items()}
    allowed = dict(allowed or {})
    for pattern, rules in allowed.items():
        if not isinstance(pattern, str) or not pattern or not isinstance(rules, dict) or not rules:
            raise ValueError(f"allowed: {pattern!r} needs {{path: [values]}}")
        for path, values in rules.items():
            _check_path(path)
            if not isinstance(values, (list, tuple)) or not values:
                raise ValueError(f"allowed: {pattern} {path}: a non-empty list of values")
    if session_id is not None and (not isinstance(session_id, str) or not session_id):
        raise ValueError("session_id: a session id, or None")
    if session_vars is not None and not isinstance(session_vars, dict):
        raise ValueError("session_vars: the session's template vars, or None")
    if session_vars and session_id is None:
        raise ValueError("session_vars: they are a session's -- give its session_id")
    if runner is not None and not callable(getattr(runner, "dispatch_tool_call", None)):
        raise ValueError("runner: an agent (its dispatch_tool_call runs the calls), or None")
    if steps is not None and (runner is None or not isinstance(steps, list)):
        raise ValueError("steps: a list, and only for a grant its caller runs (runner)")
    if runner is not None and session_vars:
        raise ValueError("session_vars: a grant its caller runs works in the caller's own session -- leave them out")
    token = secrets.token_urlsafe(32)
    digest = _digest(token)
    grant = Grant(gateway=gateway, user_id=user_id, tools=tuple(tools), request_id=request_id, pinned=pinned,
                  allowed={p: {path: list(v) for path, v in rules.items()} for p, rules in allowed.items()},
                  session_id=session_id, expires_at=time.monotonic() + ttl_s, key=digest[:12],
                  cancel=CancellationToken(request_id), session_vars=dict(session_vars or {}), runner=runner,
                  local_tools=checked_local, run_values=run_values(), steps=steps)
    with _lock:  # under the lock that a stop takes: a grant cannot slip in beside a stopping gateway
        if gateway not in _serving:
            raise LookupError(f"mcp gateway {gateway!r} does not serve in this process (plugin not enabled?)")
        _sweep()
        _grants[digest] = grant
    return token


def revoke(token: str) -> bool:
    """End a grant: its token answers 401 from now on, a call of it still running is cancelled. False when there
    was none (unknown, revoked or expired before)."""
    with _lock:
        grant = _ended(_grants.pop(_digest(token), None)) if isinstance(token, str) else None
    if grant is None:
        return False
    _cancel(grant)
    return True


def on_end(grant: Grant, callback: Callable[[], None]) -> bool:
    """``callback`` runs once when ``grant`` ends (revoked, expired, its gateway stopped), in the thread that ends
    it. False, and not kept, when the grant has ended already."""
    with _lock:
        if grant.ended:
            return False
        grant._on_end.append(callback)
        return True


def _ended(grant: Optional[Grant]) -> Optional[Grant]:
    """Marks a grant just taken out of _grants as ended (under _lock): no on_end comes after its callbacks ran."""
    if grant is not None:
        grant.ended = True
    return grant


def lookup(gateway: str, token: Optional[str]) -> Optional[Grant]:
    """The live grant of ``token`` on ``gateway``, or None."""
    if not token:
        return None
    with _lock:
        _sweep()
        grant = _grants.get(_digest(token))
    return grant if grant is not None and grant.gateway == gateway else None


def _sweep() -> None:
    now = time.monotonic()
    for digest in [d for d, g in _grants.items() if g.expires_at <= now]:
        _cancel(_ended(_grants.pop(digest)))


def _cancel(grant: Grant) -> None:
    """Cancel the grant's token in the loop its calls wait in: an asyncio event set from another thread does not
    wake that loop. Then what was to happen at its end."""
    for callback in grant._on_end:
        try:
            callback()
        except Exception:  # noqa: BLE001 -- one failing clean-up must not keep the token alive
            logger.exception("mcp_gateway: clean-up at the end of grant %s failed", grant.key)
    grant._on_end.clear()
    loop = grant.loop
    try:
        running: Optional[asyncio.AbstractEventLoop] = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if loop is not None and loop is not running and not loop.is_closed():
        loop.call_soon_threadsafe(grant.cancel.cancel)
    else:
        grant.cancel.cancel()


def serve(gateway: str, serving: bool, address: Optional[str] = None,
          check: Optional[Callable[[], Awaitable[None]]] = None) -> None:
    """Start serving ``gateway`` at ``address`` (the URL a CLI dials, required then), or stop; stopping ends its
    grants (a later start serves new ones only). ``check``: awaited by the next address() before it names one --
    it confirms the address reaches this process, or serves another (the plugin's own listener)."""
    if serving and not address:
        raise ValueError(f"mcp gateway {gateway!r}: serving needs the address a CLI dials")
    with _lock:
        _checks.pop(gateway, None)
        if serving:
            _serving.add(gateway)
            _addresses[gateway] = address
            if check is not None:
                _checks[gateway] = check
            return
        _serving.discard(gateway)
        _addresses.pop(gateway, None)
        ended = [_ended(_grants.pop(d)) for d, g in list(_grants.items()) if g.gateway == gateway]
    for grant in ended:
        _cancel(grant)


def offer(gateway: str, listen: Optional[Callable[[], Awaitable[None]]],
          withdrawn: Optional[Callable[[], Awaitable[None]]] = None) -> None:
    """``listen`` starts a listener of ``gateway``'s own, which then serves: the way to it in a process that no app
    serves it in -- agent-run, a suite's run. None withdraws the offer ``withdrawn``, and only that one: a plugin
    built since offers its own."""
    with _lock:
        if listen is not None:
            _listeners[gateway] = listen
        elif _listeners.get(gateway) == withdrawn:
            _listeners.pop(gateway, None)


def names_by(gateway: str, lister: Optional[Callable[..., Awaitable[list[str]]]],
             withdrawn: Optional[Callable[..., Awaitable[list[str]]]] = None) -> None:
    """``lister`` tells the tool names a grant of ``gateway`` will list (Gateway.tool_names); None withdraws
    ``withdrawn``, and only that one -- as ``offer``."""
    with _lock:
        if lister is not None:
            _namers[gateway] = lister
        elif _namers.get(gateway) == withdrawn:
            _namers.pop(gateway, None)


def schemas_by(gateway: str, lister: Optional[Callable[..., Awaitable[dict[str, tuple[str, dict[str, Any]]]]]],
               withdrawn: Optional[Callable[..., Awaitable[dict[str, tuple[str, dict[str, Any]]]]]] = None) -> None:
    """``lister`` tells the tool schemas a grant of ``gateway`` will list (Gateway.tool_schemas); None withdraws
    ``withdrawn``, and only that one -- as ``names_by``."""
    with _lock:
        if lister is not None:
            _schemers[gateway] = lister
        elif _schemers.get(gateway) == withdrawn:
            _schemers.pop(gateway, None)


async def tool_names(gateway: str, tools: list[str], pinned: Optional[dict[str, Any]] = None,
                     runner: Any = None) -> list[str]:
    """The tool names a grant of ``tools`` (patterns) under ``pinned`` will list on ``gateway`` -- run by ``runner``
    (issue), else by the gateway's own; LookupError when no gateway of that name is built in this process."""
    with _lock:
        lister = _namers.get(gateway)
    if lister is None:
        raise LookupError(f"mcp gateway {gateway!r} is not built in this process (plugin not enabled?)")
    # A lister registered before grants named their runner takes two arguments: it is asked as before.
    args = (tuple(tools), dict(pinned or {}))
    return await (lister(*args, runner) if runner is not None else lister(*args))


async def tool_schemas(gateway: str, tools: list[str], pinned: Optional[dict[str, Any]] = None,
                       runner: Any = None) -> dict[str, tuple[str, dict[str, Any]]]:
    """``name -> (description, shown_parameters)`` of the tools a grant of ``tools`` under ``pinned`` will list on
    ``gateway`` -- run by ``runner``, else by the gateway's own; LookupError when not registered."""
    with _lock:
        lister = _schemers.get(gateway)
    if lister is None:
        raise LookupError(f"mcp gateway {gateway!r} schemas are not registered in this process")
    args = (tuple(tools), dict(pinned or {}))
    return await (lister(*args, runner) if runner is not None else lister(*args))


def available() -> Optional[str]:
    """A gateway instance serving or able to start a listener in this process, or None.

    Used when a run needs only a local tool of its own (no runner tools) and its workdir names no gateway:
    serving instances come first, then offered listeners, preferring the LLM and default gateways."""
    with _lock:
        serving = set(_serving)
        offered = set(_listeners)
    pool = serving or offered
    if not pool:
        return None
    for preferred in ("mcp_gateway_llm", "mcp_gateway"):
        if preferred in pool:
            return preferred
    return min(pool)


async def address(gateway: str = "mcp_gateway") -> str:
    """The URL a CLI reaches ``gateway`` at: under the API's port, or a listener of this process's own, started
    now where no app serves it. LookupError when it does not serve in this process (not enabled)."""
    with _lock:
        check = _checks.get(gateway) if gateway in _serving else None
    if check is not None:
        await check()
    with _lock:
        found, listen = _addresses.get(gateway) if gateway in _serving else None, _listeners.get(gateway)
    if found is None and listen is not None:
        await listen()
        with _lock:
            found = _addresses.get(gateway) if gateway in _serving else None
    if found is None:
        raise LookupError(f"mcp gateway {gateway!r} does not serve in this process (plugin not enabled?)")
    return found


def _walk(node: Any, parts: list[str], where: str) -> Iterator[tuple[str, Any]]:
    """(location, value) of every place ``parts`` names in ``node``; _MISSING where there is none."""
    if not parts:
        yield where, node
        return
    head, rest = parts[0], parts[1:]
    many = head.endswith("[]")
    key = head[:-2] if many else head
    here = f"{where}.{key}" if where else key
    child = node.get(key, _MISSING) if isinstance(node, dict) else _MISSING
    if child is _MISSING or (many and not isinstance(child, list)):
        yield here, _MISSING
    elif many:
        for index, item in enumerate(child):
            yield from _walk(item, rest, f"{here}[{index}]")
    else:
        yield from _walk(child, rest, here)


def refusal(grant: Grant, tool: str, arguments: dict[str, Any]) -> Optional[str]:
    """Why ``arguments`` break one of the grant's allowed values for ``tool``, or None. A place the rule names but
    the call leaves out is refused too: the tool's default could be a value the rule keeps out."""
    for pattern, rules in grant.allowed.items():
        if not fnmatch.fnmatchcase(tool, pattern):
            continue
        for path, values in rules.items():
            for where, value in _walk(arguments, path.split("."), ""):
                if value is _MISSING:
                    return f"{where} is required for this run, one of {values}"
                if value not in values:
                    return f"{where} must be one of {values} for this run, not {value!r}"
    return None
