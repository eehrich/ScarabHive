"""Tool Script Plugin - scripted tool chains without LLM round-trips.

Agents that chain tools pay a token tax on every hop: each result enters the
context and is re-typed as the next call's arguments (slow, expensive, lossy).
This plugin lets the agent submit ONE small Python script that orchestrates
tool calls server-side: intermediate results stay out of the LLM context;
only the script and the final ``result`` cost tokens.

Design: docs/tool_script_plugin_design.md (concept v2, panel-reviewed).

Building blocks:
- Sandbox: ``script_interpreter``'s SafeExecutor, embedded as a library
  (fresh executor per call — chains are self-contained).
- Dispatch: ``Agent.dispatch_tool_call`` (core helper) — same server
  resolution, same allowed/blocked semantics as schema build, same runtime
  param injection as the LLM tool path. What the LLM cannot see, the script
  cannot call.
- ``call_tool(name, **params)`` is seeded into the sandbox: validates params
  against the target tool's JSON schema, dispatches via the agent, sanitizes
  the result through a JSON round-trip, converts ``{"status": "error"}``
  results into raised ``ToolCallError``s (catchable in-script).

Failure contract: the error report lists every executed call (side effects are
never rolled back silently), the failing line, and a size-capped variables
snapshot — so the agent can send a continuation script instead of redoing the
chain.
"""

from __future__ import annotations

import asyncio
import ast
import concurrent.futures
import contextvars
import json
import logging
import fnmatch
import math
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING

from agent_system.tools.schema_based import SchemaBasedToolServer
from plugins.script_interpreter.config import ScriptInterpreterConfig
from plugins.script_interpreter.executor import ScriptExecutor
from plugins.script_interpreter.safe_executor import OutputLimitExceeded, estimate_text_size, parse_script

if TYPE_CHECKING:
    from agent_system.config import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)

# Callables seeded into the sandbox — excluded from variable snapshots/results.
_SEEDED_NAMES = ("call_tool", "log", "ToolCallError", "parse_json")

# The prefix an MCP client puts before a gateway tool's name (_flat_name).
_MCP_CLIENT_PREFIX = re.compile(r"^(?:mcp__.+?__|mcp_gateway_)")

# A script holds its thread while it runs, minutes for a long one, waiting on
# its tool calls. In the process's default executor those threads starved the
# rest of the API, and a tool the script calls that needs a thread of that pool
# itself waited behind the scripts that waited on it. A pool of their own only
# moves that wait (a script whose tool runs a sub-agent's script), and a queued
# script's deadline ran while it waited. So each script gets a thread of its own.
def _run_in_own_thread(fn: Callable[..., Any], *args: Any) -> "asyncio.Future[Any]":
    done: concurrent.futures.Future = concurrent.futures.Future()
    # As asyncio.to_thread does: the script's thread sees the caller's
    # context variables.
    context = contextvars.copy_context()

    def run() -> None:
        if not done.set_running_or_notify_cancel():
            return
        try:
            done.set_result(context.run(fn, *args))
        except BaseException as exc:
            done.set_exception(exc)

    threading.Thread(target=run, name="tool_script", daemon=True).start()
    return asyncio.wrap_future(done)


def _parse_json(text: Any) -> Any:
    """Sandbox-seeded ``parse_json(text)`` — parse a JSON string to data
    (tools often return JSON as text; the sandbox has no json module)."""
    if not isinstance(text, str):
        raise ToolCallError(
            f"parse_json expects a string, got {type(text).__name__}.")
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ToolCallError(
            f"parse_json: invalid JSON at line {e.lineno} column {e.colno}: "
            f"{e.msg}") from e

# Small scalar values are reported verbatim in the failure snapshot; anything
# larger only as type + size (the snapshot must not dump the payloads the
# design keeps out of the LLM context).
_SNAPSHOT_VALUE_LIMIT = 200

# A failed call's error text in the `calls` trace. The failing call's full
# text is the report's `error` (capped at max_result_chars); the trace only
# needs enough to tell the calls apart.
_CALL_ERROR_LIMIT = 500

#: Calls an answer lists: the first and the last ones. A script may make a thousand; listed in full, with their
#: errors, they were 570,000 characters.
_TRACE_HEAD = 10
_TRACE_TAIL = 40


def _call_trace(calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The calls for the model, in order; in a long run one entry stands for those in the middle."""
    middle = calls[_TRACE_HEAD:-_TRACE_TAIL]
    if len(middle) < 2:
        return calls
    ok = sum(1 for c in middle if c.get("ok"))
    return [*calls[:_TRACE_HEAD],
            {"omitted": len(middle), "committed": ok, "failed": len(middle) - ok},
            *calls[-_TRACE_TAIL:]]


def _clip(text: str, limit: int) -> str:
    """``text`` cut to ``limit`` characters, saying how long it was."""
    if len(text) <= limit:
        return text
    return f"{text[:limit]} ... [cut, {len(text)} chars]"


#: dispatch() answers this when the script was stopped before the call went out.
_NOT_DISPATCHED = object()
_CANCELLED_DURING_CALL = "Request cancelled — script aborted while a tool call ran."


class ToolCallError(Exception):
    """A tool call inside a script failed (dispatch error, tool status=error,
    timeout, cap exceeded). Seeded into the sandbox so scripts can
    ``except ToolCallError:``."""


class _ScriptAbort(BaseException):
    """Internal: abort the script for reasons a script must not catch
    (cancellation, script deadline, max_tool_calls). Deliberately NOT seeded
    into the sandbox namespace, and a BaseException: the sandbox runs a
    script's ``except Exception:`` and bare ``except:`` as a Python
    ``except Exception``, so an Exception subclass was swallowed by them and a
    cancelled script finished as "ok"."""


class _ScriptContext:
    """Per-run state shared between the worker thread and result shaping."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.log_lines: List[str] = []
        self.log_chars = 0
        self.n_calls = 0
        # Why the script was aborted, kept apart from the exception: a
        # script's `finally:` that raises replaces the in-flight abort, and
        # the run then ended "ok" (or with the finally's error).
        self.abort_reason: Optional[str] = None
        # Set when the awaiting task is cancelled: the worker thread cannot be
        # killed, so it has to notice and stop by itself.
        self.stopped = threading.Event()
        # The task of the tool call the worker waits on. A cancel of the
        # awaiting task cancels it too, as the model's loop cancels a tool task
        # that outlives its cleanup timeout -- otherwise it ran on, registered
        # nowhere. Read and written on the loop thread only.
        self.in_flight: Optional[asyncio.Task] = None

    def abort(self, reason: str) -> "_ScriptAbort":
        if self.abort_reason is None:
            self.abort_reason = reason
        return _ScriptAbort(reason)


class ToolScriptServer(SchemaBasedToolServer):
    """Executes agent-authored Python scripts that chain tool calls in-process."""

    def __init__(self, name: str, system_config: "AgentSystemConfig",
                 server_config: "ToolServerConfig") -> None:
        super().__init__(name, system_config, server_config)

        config_dict = getattr(server_config, "config", None) or {}
        self._timeout: float = float(config_dict.get("timeout", 120))
        self._per_call_timeout: float = float(config_dict.get("per_call_timeout", 60))
        self._max_tool_calls: int = int(config_dict.get("max_tool_calls", 20))
        self._max_call_result_bytes: int = int(
            config_dict.get("max_call_result_bytes", 512 * 1024))
        self._max_result_chars: int = int(config_dict.get("max_result_chars", 20000))
        self._max_output_length: int = int(config_dict.get("max_output_length", 4000))
        # Optional plugin-level narrowing (fnmatch on the flat tool name).
        # NEVER widens: the agent's allowed/blocked check runs in
        # dispatch_tool_call regardless.
        self._allowed_tools: List[str] = list(config_dict.get("allowed_tools") or [])
        self._blocked_tools: List[str] = list(config_dict.get("blocked_tools") or [])
        # Server-side param injection: {tool-pattern: {param: value}}.
        # For secrets (write_key, ...) that must NEVER pass through the LLM --
        # values a model types get mistyped (transposed characters).
        # Config ALWAYS wins over script values (a mistyped key is replaced,
        # not just completed); injection runs BEFORE schema validation, so
        # scripts may leave the param out entirely. Values come from the
        # server config, so they are trusted; patterns as for allowed_tools (fnmatch).
        raw_inject = config_dict.get("inject_params") or {}
        if not isinstance(raw_inject, dict):
            logger.warning(
                "tool_script '%s': inject_params ignored — expected a "
                "mapping {tool-pattern: {param: value}}, got %s",
                name, type(raw_inject).__name__,
            )
            raw_inject = {}
        self._inject_params: Dict[str, Dict[str, Any]] = {
            str(pattern): dict(extra)
            for pattern, extra in raw_inject.items()
            if isinstance(extra, dict)
        }
        # Silently dropped entries would make the injection ineffective
        # without notice -- scripts deliberately leave the param out and
        # then fail only at runtime in the target tool's validation.
        _dropped = sorted(
            str(p) for p, e in raw_inject.items() if not isinstance(e, dict)
        )
        if _dropped:
            logger.warning(
                "tool_script '%s': inject_params entries dropped (value "
                "must be a mapping {param: value}): %s", name, _dropped,
            )
        if self._inject_params:
            logger.info(
                "tool_script '%s': param injection configured for %d tool "
                "pattern(s): %s", name, len(self._inject_params),
                sorted(self._inject_params),
            )

    # ------------------------------------------------------------------
    # Tool entrypoint
    # ------------------------------------------------------------------

    async def run_script(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a Python script that chains tool calls via call_tool()."""
        script = params.get("script")
        if not isinstance(script, str) or not script.strip():
            return {"status": "error", "error": "'script' (Python source) is required"}

        if params.get("dry_run"):
            return self._dry_run(script)

        agent = params.get("_agent")
        if agent is None or not hasattr(agent, "dispatch_tool_call"):
            return {"status": "error",
                    "error": "tool_script requires the agent runtime context "
                             "(_agent) — it cannot run standalone."}

        session_id = params.get("_session_id")
        user_id = params.get("_user_id")
        request_id = params.get("_request_id") or params.get("request_id")
        cancellation_token = params.get("_cancellation_token")
        status = params.get("_status")

        try:
            requested = float(params.get("timeout") or self._timeout)
        except (TypeError, ValueError):
            requested = 0.0
        # NaN passed `<= 0`, and min(nan, 120) is nan: no time limit at all.
        if not math.isfinite(requested) or requested <= 0:
            return {"status": "error",
                    "error": "'timeout' must be a positive number of seconds "
                             f"(at most {self._timeout:g})."}
        timeout = min(requested, self._timeout)

        # No limit on scripts running at once: the agent decides, as it does
        # for its parallel tool calls and sub-agents.
        loop = asyncio.get_running_loop()
        ctx = _ScriptContext()
        deadline = time.monotonic() + timeout

        call_tool = self._make_call_tool(
            ctx=ctx, agent=agent, loop=loop, deadline=deadline,
            timeout=timeout, session_id=session_id, user_id=user_id, request_id=request_id,
            cancellation_token=cancellation_token, status=status)

        def log(msg: Any) -> None:
            # str() of a big container is one long C call: estimated first.
            room = self._max_output_length - ctx.log_chars
            if not isinstance(msg, str) and estimate_text_size(msg, room) > 2 * room + 64:
                raise OutputLimitExceeded(
                    f"log() output exceeds max_output_length "
                    f"({self._max_output_length} chars)")
            line = str(msg)
            # Same cap as print(): the log lines go back to the model in
            # full, so an uncapped log() in a loop filled its context.
            ctx.log_chars += len(line) + 1
            if ctx.log_chars > self._max_output_length:
                raise OutputLimitExceeded(
                    f"log() output exceeds max_output_length "
                    f"({self._max_output_length} chars)")
            ctx.log_lines.append(line)
            if status is not None:
                # Fire-and-forget progress from the worker thread.
                try:
                    asyncio.run_coroutine_threadsafe(
                        status.progress(f"script: {line}"), loop)
                except Exception:  # pragma: no cover - progress is best-effort
                    pass

        executor = ScriptExecutor(ScriptInterpreterConfig(
            max_execution_time=timeout,
            # The sandbox's own per-loop limit is 2 s -- written for pure
            # computation, it killed any loop over tool calls that took
            # longer in total. The script's timeout bounds a loop here.
            loop_timeout_seconds=timeout,
            max_output_length=self._max_output_length,
        ))
        executor.safe_executor.variables["call_tool"] = call_tool
        executor.safe_executor.variables["log"] = log
        executor.safe_executor.variables["ToolCallError"] = ToolCallError
        # No `import json` in the sandbox — but tools return JSON text all
        # the time (json_store read -> {"json": "..."}). Observed in the
        # first live run: the model immediately reached for json.loads.
        executor.safe_executor.variables["parse_json"] = _parse_json

        # The sandbox checks its clock at every statement and expression;
        # checking the cancel there too stops a script that only computes.
        sandbox_check = executor.safe_executor.check_timeout

        def check_timeout() -> None:
            if ctx.stopped.is_set() or (cancellation_token is not None and getattr(
                    cancellation_token, "is_cancelled", False)):
                raise ctx.abort("Request cancelled — script aborted.")
            sandbox_check()

        executor.safe_executor.check_timeout = check_timeout

        try:
            exec_result = await _run_in_own_thread(executor.execute, script)
        except _ScriptAbort as e:
            ctx.abort(str(e))
        except asyncio.CancelledError:
            ctx.stopped.set()
            if ctx.in_flight is not None:
                ctx.in_flight.cancel()
            raise
        if ctx.abort_reason is not None:
            return self._failure(
                ctx, executor, ctx.abort_reason, line=None,
                output="\n".join(executor.safe_executor.output_buffer))

        shaped = self._shape_result(ctx, executor, exec_result, status)
        # _shape_result took `status` and never used it, so the informative
        # progress lines were wiped by the scope default "completed". The
        # failure exits below it return {"status": "error"} and are published
        # by the net in call_with_status -- only the success end is ours.
        if status and shaped.get("status") == "ok":
            ok = sum(1 for c in ctx.calls if c.get("ok"))  # same field as _failure
            # Deliberately no result size: measuring it means serialising the
            # whole result a second time, and a script's result is whatever
            # the tools it called returned -- that can be megabytes.
            await status.end(f"Script ran: {ok}/{len(ctx.calls)} tool call(s)")
        return shaped

    # ------------------------------------------------------------------
    # call_tool bridge (runs in the worker thread)
    # ------------------------------------------------------------------

    def _make_call_tool(self, *, ctx: _ScriptContext, agent: Any,
                        loop: asyncio.AbstractEventLoop, deadline: float,
                        timeout: float, session_id: Optional[str], user_id: Optional[str],
                        request_id: Optional[str], cancellation_token: Any,
                        status: Any):
        # Positional-only: a tool with a parameter called "name" got it
        # twice ("got multiple values for argument 'name'").
        def call_tool(name: Any, /, **tool_params: Any) -> Any:
            # --- pre-flight guards (between hops) ---------------------------
            if ctx.stopped.is_set() or (cancellation_token is not None and getattr(
                    cancellation_token, "is_cancelled", False)):
                raise ctx.abort("Request cancelled — script aborted between "
                                "tool calls.")
            if time.monotonic() > deadline:
                raise ctx.abort(
                    f"Script timeout ({timeout:g}s) exceeded between "
                    f"tool calls.")
            ctx.n_calls += 1
            if ctx.n_calls > self._max_tool_calls:
                raise ctx.abort(
                    f"max_tool_calls ({self._max_tool_calls}) exceeded — split "
                    f"the work into multiple scripts.")

            if not isinstance(name, str) or not name.strip():
                raise ToolCallError("call_tool: first argument must be the tool "
                                    "name (string) from your tool list.")
            name_s = self._flat_name(agent, name.strip(), session_id)

            # tool_script instances are never callable from scripts (their only
            # tool is <instance>_run_script — the suffix identifies them all).
            if name_s.endswith("_run_script"):
                raise ToolCallError("call_tool: scripts cannot start other "
                                    "scripts (no recursion).")
            if self._allowed_tools and not any(
                    fnmatch.fnmatch(name_s, p) for p in self._allowed_tools):
                raise ToolCallError(
                    f"call_tool: '{name_s}' is outside this script tool's "
                    f"allowed_tools config.")
            if any(fnmatch.fnmatch(name_s, p) for p in self._blocked_tools):
                raise ToolCallError(
                    f"call_tool: '{name_s}' is blocked by this script tool's "
                    f"config.")
            # The agent's own allowlist BEFORE the schema lookup: the lookup
            # falls back to every registered server, so a tool the agent may
            # not call answered with its parameter list instead of "not allowed".
            denial = self._agent_denial(agent, name_s, session_id)
            if denial is not None:
                ctx.calls.append({"tool": name_s, "ok": False,
                                  "error": _clip(denial, _CALL_ERROR_LIMIT)})
                raise ToolCallError(f"{name_s} -> {denial}")

            self._ensure_plain_data(tool_params)
            # Param injection (secrets): after the plain-data check of the
            # script's params, before schema validation (a script may leave out
            # an injected required param). Config wins over script values. They
            # travel apart from the script's params: dispatch merges them after
            # the tool hooks, so no hook logs them or shows them to a person.
            injected: Dict[str, Any] = {}
            for _pattern, _extra in self._inject_params.items():
                if fnmatch.fnmatch(name_s, _pattern):
                    injected.update(_extra)
            self._validate_against_tool_schema(agent, name_s, {**tool_params, **injected}, session_id)

            child_rid = (f"{request_id}_ts{ctx.n_calls:02d}"
                         if request_id else None)
            entry: Dict[str, Any] = {"tool": name_s, "ok": False}
            ctx.calls.append(entry)
            if status is not None:
                try:
                    asyncio.run_coroutine_threadsafe(
                        status.progress(
                            f"script: call {ctx.n_calls} — {name_s}"), loop)
                except Exception:  # pragma: no cover
                    pass

            logger.info("Invoking tool %s via tool_script (call %d, rid=%s)",
                        name_s, ctx.n_calls, child_rid)
            t0 = time.monotonic()
            async def dispatch() -> Any:
                # Checked ON the loop thread, where the task's cancel sets the
                # flag: between the worker's checks above and this point the
                # task could be cancelled, and the call still went out.
                if ctx.stopped.is_set():
                    return _NOT_DISPATCHED
                # Registered here, on the loop thread like the cancel that
                # reads it: from the worker, a cancel arriving before the
                # worker got to it found nothing and the call ran on.
                ctx.in_flight = asyncio.current_task()
                try:
                    return await agent.dispatch_tool_call(
                        name_s, dict(tool_params), session_id=session_id,
                        user_id=user_id, request_id=child_rid,
                        # The model wrote the script: its calls pass the same
                        # pre_tool_call / post_tool_call hooks as the model's own.
                        hook_source="tool_script",
                        cancellation_token=cancellation_token,
                        injected_params=injected or None)
                finally:
                    # A call that timed out may finish its cancel cleanup
                    # (killing a process tree) after the next call registered:
                    # it must not clear that one.
                    if ctx.in_flight is asyncio.current_task():
                        ctx.in_flight = None

            def cancelled() -> bool:
                return ctx.stopped.is_set() or (cancellation_token is not None and getattr(
                    cancellation_token, "is_cancelled", False))

            future = asyncio.run_coroutine_threadsafe(dispatch(), loop)
            try:
                raw = future.result(timeout=self._per_call_timeout)
            except concurrent.futures.TimeoutError:
                future.cancel()
                entry["ms"] = int((time.monotonic() - t0) * 1000)
                entry["error"] = f"timed out after {self._per_call_timeout:.0f}s"
                raise ToolCallError(
                    f"{name_s} timed out after {self._per_call_timeout:.0f}s.")
            except Exception as e:
                # concurrent.futures.CancelledError is an Exception: the call's
                # task was cancelled (by run_script's cancel, or a tool let one
                # out on its own -- then it is just a failed call).
                entry["ms"] = int((time.monotonic() - t0) * 1000)
                if cancelled():
                    # A cancel while the call ran or waited (a tool hook asking
                    # a person): as uncatchable as a cancel between hops.
                    entry["error"] = "cancelled"
                    raise ctx.abort(_CANCELLED_DURING_CALL) from e
                # ToolDispatchError and transport errors arrive here — the
                # message is already agent-actionable.
                entry["error"] = _clip(str(e) or type(e).__name__, _CALL_ERROR_LIMIT)
                raise ToolCallError(f"{name_s} -> {entry['error']}") from e
            entry["ms"] = int((time.monotonic() - t0) * 1000)
            if raw is _NOT_DISPATCHED:
                entry["error"] = "not run: the script was cancelled"
                raise ctx.abort("Request cancelled — script aborted before the call ran.")

            # Sanitize to plain data (drops live objects a tool might return)
            # and measure for the per-result cap in one pass.
            try:
                text = json.dumps(raw, ensure_ascii=False, default=str)
            except (TypeError, ValueError) as e:  # pragma: no cover - default=str covers most
                entry["error"] = f"unserializable result: {e}"
                raise ToolCallError(f"{name_s} returned an unserializable "
                                    f"result: {e}")
            if len(text) > self._max_call_result_bytes:
                entry["error"] = f"result too large ({len(text)} chars)"
                raise ToolCallError(
                    f"{name_s} result is too large ({len(text)} chars > "
                    f"{self._max_call_result_bytes}). Have the tool store the "
                    f"payload (e.g. a json_store doc) and work with the "
                    f"reference instead.")
            clean = json.loads(text)

            # Tools signal failure by RETURN VALUE, in two shapes:
            #   {"status": "error", "error": ...}   (json_store, SAM, ...)
            #   {"error": ...}                      (debate_forum, ...)
            # Both become a raised, catchable ToolCallError — a failed call must
            # never look like success to a script.
            if isinstance(clean, dict):
                status_val = clean.get("status")
                error_val = clean.get("error")
                if status_val == "error" or (error_val and status_val is None):
                    if cancelled():
                        # A tool that watched the token returns on the cancel
                        # (a build answers {"error": ..., "cancelled": true}):
                        # the script's cancel, not a failed call to catch. A
                        # call that succeeded stays ok -- its effect happened,
                        # and the next statement ends the script.
                        entry["error"] = "cancelled"
                        raise ctx.abort(_CANCELLED_DURING_CALL)
                    entry["error"] = _clip(str(error_val), _CALL_ERROR_LIMIT)
                    raise ToolCallError(f"{name_s} -> {error_val}")

            entry["ok"] = True
            logger.info("Tool %s returned via tool_script (%d chars)",
                        name_s, len(text))
            return clean

        return call_tool

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------

    @classmethod
    def _ensure_plain_data(cls, value: Any, path: str = "params") -> None:
        """Reject anything that is not plain JSON-compatible data — scripts
        must not smuggle objects into tool params."""
        if value is None or isinstance(value, (str, int, float, bool)):
            return
        if isinstance(value, list):
            for i, v in enumerate(value):
                cls._ensure_plain_data(v, f"{path}[{i}]")
            return
        if isinstance(value, dict):
            for k, v in value.items():
                if not isinstance(k, str):
                    raise ToolCallError(
                        f"call_tool: non-string key in {path}: {k!r}")
                cls._ensure_plain_data(v, f"{path}.{k}")
            return
        raise ToolCallError(
            f"call_tool: {path} contains a non-JSON value "
            f"({type(value).__name__}) — pass only str/int/float/bool/None/"
            f"list/dict.")

    def _validate_against_tool_schema(self, agent: Any, tool_name: str,
                                      tool_params: Dict[str, Any],
                                      session_id: Optional[str] = None) -> None:
        """Validate params against the target tool's JSON schema (unknown and
        missing-required params fail HERE with the schema echoed — not three
        hops later with a confusing tool error). Best effort: tools without a
        resolvable schema skip validation (dispatch still authorizes)."""
        schema = self._find_tool_schema(agent, tool_name, session_id)
        if not schema:
            return
        properties = schema.get("properties") or {}
        if properties:
            unknown = [k for k in tool_params if k not in properties]
            if unknown:
                raise ToolCallError(
                    f"{tool_name}: unknown parameter(s) {unknown}. Valid "
                    f"parameters: {sorted(properties.keys())}")
        missing = [k for k in (schema.get("required") or [])
                   if k not in tool_params]
        if missing:
            raise ToolCallError(
                f"{tool_name}: missing required parameter(s) {missing}. Valid "
                f"parameters: {sorted(properties.keys())}")
        try:
            import jsonschema
            jsonschema.validate(instance=tool_params, schema=schema)
        except ImportError:  # pragma: no cover - jsonschema is a core dependency
            pass
        except jsonschema.ValidationError as e:
            raise ToolCallError(
                f"{tool_name}: invalid parameters — {e.message} "
                f"(at {'/'.join(str(p) for p in e.absolute_path) or 'root'})")

    @staticmethod
    def _run_schemas(agent: Any, session_id: Optional[str]) -> List[Any]:
        """The schemas the calling run may call: its live list plus what
        tools.deferred holds back from it (Agent.get_run_tool_schemas). A script
        may call a deferred tool the model never loaded -- its parameters are
        still needed, and it is still in the model's list by name."""
        run_schemas = getattr(agent, "get_run_tool_schemas", None)
        if callable(run_schemas):
            return run_schemas(session_id) or []
        return getattr(agent, "_current_tools_schema", None) or []

    @staticmethod
    def _flat_name(agent: Any, name: str, session_id: Optional[str] = None) -> str:
        """The agent's own name of a tool a script names with an MCP client's
        prefix. A coding CLI that answers as the agent's model (llm_coding_cli)
        gets the agent's tools through mcp_gateway, and its tool list spells
        them with its client's prefix -- Claude Code mcp__<server>__<tool>, agy
        mcp_gateway_<tool> -- so a script written from that list names them
        so. Taken off only when the name as written is not in the run's tool
        list and the rest is. Asked of the list, not of the agent's resolver:
        that one matches any registered server's name as a prefix, and the
        gateway instances are called mcp_gateway_<purpose>."""
        flat = _MCP_CLIENT_PREFIX.sub("", name, count=1)
        if flat == name:
            return name
        listed = {(t.get("function") or {}).get("name")
                  for t in ToolScriptServer._run_schemas(agent, session_id) if isinstance(t, dict)}
        return flat if name not in listed and flat in listed else name

    @staticmethod
    def _agent_denial(agent: Any, tool_name: str, session_id: Optional[str] = None) -> Optional[str]:
        """Why the agent may not dispatch *tool_name*, or None. Dispatch asks
        the same question again; asked here first, it comes before the schema
        lookup and its parameter list."""
        resolver = getattr(agent, "_resolve_flat_tool_name", None)
        if resolver is None:
            return None
        server, server_name = resolver(tool_name)
        if server is None:
            # In the model's tool list but no plugin server behind it: an
            # external MCP tool, listed with its dot turned into "_".
            live_schema = ToolScriptServer._run_schemas(agent, session_id)
            if any(isinstance(t, dict) and (t.get("function") or {}).get("name") == tool_name
                   for t in live_schema):
                return (f"Tool '{tool_name}' is an external MCP tool — a script "
                        f"cannot call it. Call it directly instead.")
            return None  # dispatch answers "Unknown tool"
        deny = getattr(agent, "tool_dispatch_denial", None)
        return deny(tool_name, server_name) if deny is not None else None

    @staticmethod
    def _find_tool_schema(agent: Any, tool_name: str,
                          session_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """The target tool's parameters schema, via the agent's resolution.

        Primary source is the agent's LIVE tool schema -- the exact list the
        LLM runs with, request-scoped, sync to read, and covering every tool
        interface. The old get_tools()-only lookup returned None for hybrid
        plugins (all sub_agent_manager instances), which silently skipped the
        jsonschema validation for exactly those calls.
        """
        try:
            live_schema = ToolScriptServer._run_schemas(agent, session_id)
            for tool in live_schema:
                fn = (tool.get("function") or {}) if isinstance(tool, dict) else {}
                if fn.get("name") == tool_name:
                    return fn.get("parameters") or None

            # Fallback for tools outside the live schema (e.g. internal-only
            # dispatch targets): the legacy per-server lookup.
            resolver = getattr(agent, "_resolve_flat_tool_name", None)
            if resolver is None:
                return None
            server, _ = resolver(tool_name)
            get_tools = getattr(server, "get_tools", None)
            if server is None or get_tools is None:
                return None
            for tool in get_tools():
                fn = tool.get("function") or {}
                if fn.get("name") == tool_name:
                    return fn.get("parameters") or None
        except Exception as e:  # pragma: no cover - validation is best effort
            logger.debug("tool_script: schema lookup failed for %s: %s",
                         tool_name, e)
        return None

    # ------------------------------------------------------------------
    # Result shaping
    # ------------------------------------------------------------------

    def _dry_run(self, script: str) -> Dict[str, Any]:
        """Syntax check + the call_tool targets found in the script."""
        try:
            tree = parse_script(script)
        except SyntaxError as e:
            return {"status": "error",
                    "error": f"Syntax error at line {e.lineno}: {e.msg}"}
        targets = []
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id == "call_tool" and node.args
                    and isinstance(node.args[0], ast.Constant)):
                targets.append(str(node.args[0].value))
        return {"status": "ok", "dry_run": True,
                "call_tool_targets": targets,
                "note": "Syntax OK. Sandbox restrictions (no imports, no "
                        "attribute tricks) are enforced at run time."}

    def _snapshot_variables(self, executor: ScriptExecutor) -> Dict[str, Any]:
        """Size-capped variables snapshot for the failure report."""
        snapshot: Dict[str, Any] = {}
        for key, value in executor.safe_executor.variables.items():
            if key in _SEEDED_NAMES or callable(value):
                continue
            # This runs on the event loop: a big value is estimated, never
            # dumped whole (a dump of it stood the loop still for 0.45 s).
            # Only what is far too long is ruled out here; the dump's own
            # length decides the rest (eight floats were hidden before).
            if estimate_text_size(value, 4 * _SNAPSHOT_VALUE_LIMIT) > 4 * _SNAPSHOT_VALUE_LIMIT:
                snapshot[key] = (f"<{type(value).__name__}, over "
                                 f"{_SNAPSHOT_VALUE_LIMIT} chars — omitted>")
                continue
            try:
                text = json.dumps(value, ensure_ascii=False, default=str)
            except (TypeError, ValueError, RecursionError):
                # RecursionError: a deeply nested value must not take the whole
                # failure report -- and the model's own error -- with it.
                snapshot[key] = f"<{type(value).__name__} — not serializable>"
                continue
            if len(text) <= _SNAPSHOT_VALUE_LIMIT:
                try:
                    json.dumps(value, ensure_ascii=False)
                    snapshot[key] = value
                except (TypeError, ValueError):
                    # Only a value that needed default=str (a set, a date) is
                    # round-tripped: stored raw it broke the json.dumps of the
                    # whole tool result downstream, and the model got "not JSON
                    # serializable" instead of its own error. Plain JSON stays as
                    # it is -- a round-trip would merge an int and a str key.
                    snapshot[key] = json.loads(text)
            else:
                snapshot[key] = (f"<{type(value).__name__}, {len(text)} chars "
                                 f"— omitted>")
        return snapshot

    def _committed_summary(self, ctx: _ScriptContext) -> str:
        ok = sum(1 for c in ctx.calls if c.get("ok"))
        failed = len(ctx.calls) - ok
        return (f"{ok} tool call(s) committed, {failed} failed; nothing after "
                f"the failure was executed. Committed side effects are NOT "
                f"rolled back — do not repeat calls marked ok:true.")

    def _failure(self, ctx: _ScriptContext, executor: ScriptExecutor,
                 error: str, line: Optional[int],
                 output: Optional[str] = None) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "status": "error",
            # Capped like `result`: a tool's error text or a script's
            # raise ValueError("x" * n) went back to the model whole. The floor
            # keeps this plugin's own messages whole under a tiny cap.
            "error": _clip(error, max(self._max_result_chars, 1000)),
            "calls": _call_trace(ctx.calls),
            "committed_side_effects": self._committed_summary(ctx),
            "variables": self._snapshot_variables(executor),
        }
        if line is not None:
            result["line"] = line
        # What the script printed before it failed -- dropped before, although
        # a failed run is when the model needs its diagnostics most.
        if output:
            result["output"] = output[:self._max_output_length]
        if ctx.log_lines:
            result["log"] = ctx.log_lines
        return result

    def _shape_result(self, ctx: _ScriptContext, executor: ScriptExecutor,
                      exec_result: Dict[str, Any], status: Any) -> Dict[str, Any]:
        if not exec_result.get("success"):
            err = exec_result.get("error") or {}
            if isinstance(err, dict):
                message = err.get("message") or str(err)
                # A bare KeyError message is just "'teile'" — the type prefix
                # is what makes it diagnosable for the model.
                err_type = err.get("type")
                if err_type and err_type not in message:
                    message = f"{err_type}: {message}"
                line = err.get("line_number")
            else:  # pragma: no cover - executor always returns a dict here
                message, line = str(err), None
            return self._failure(ctx, executor, message, line,
                                 output=exec_result.get("output"))

        result_value = executor.safe_executor.variables.get("result")
        if callable(result_value):
            result_value = None
        # On the event loop, like the snapshot: estimated before the dump
        # (dumping a big result first stood the loop still for 0.85 s).
        # Far over only: the exact length below decides the rest -- 900
        # rounded prices (6,138 chars) were refused as "over 20000".
        if estimate_text_size(result_value, 4 * self._max_result_chars) > 4 * self._max_result_chars:
            return self._failure(
                ctx, executor,
                f"`result` is too large (over {self._max_result_chars} chars). "
                f"Store big payloads (e.g. a json_store doc) and return the "
                f"reference instead.", None,
                output=exec_result.get("output"))
        try:
            result_text = json.dumps(result_value, ensure_ascii=False, default=str)
        except (TypeError, ValueError, RecursionError):
            return self._failure(
                ctx, executor,
                "The script's `result` value is not JSON-serializable.", None,
                output=exec_result.get("output"))
        if len(result_text) > self._max_result_chars:
            return self._failure(
                ctx, executor,
                f"`result` is too large ({len(result_text)} chars > "
                f"{self._max_result_chars}). Store big payloads (e.g. a "
                f"json_store doc) and return the reference instead.", None,
                output=exec_result.get("output"))
        # Round-trip so seeded/sandbox values can never leak upstream.
        result_value = json.loads(result_text)

        shaped: Dict[str, Any] = {
            "status": "ok",
            "result": result_value,
            "calls": _call_trace(ctx.calls),
        }
        output = exec_result.get("output")
        if output:
            shaped["output"] = output[:self._max_output_length]
        if ctx.log_lines:
            shaped["log"] = ctx.log_lines
        return shaped
