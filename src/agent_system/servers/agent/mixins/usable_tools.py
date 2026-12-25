"""The tools this agent can use: which ones, their schemas, and calling one by name.

Discovery filtered by the agent's allowed and blocked patterns (list_usable_tools), the schemas a run
sends (_schemas_for_a_run, the deferred ones held back), and the programmatic dispatch
(dispatch_tool_call) for in-process callers such as tool_script and slash commands. In one module,
because both halves must give one answer: what the LLM cannot see cannot be dispatched, and the other
way round.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Any, Dict, Optional

from ....tools.base import ToolServer
from ....utils.params import typed_params
from ....utils.redact import redact_secrets
from ..components.server_resolution import resolve_registry_server, resolve_longest_prefix
from ..components.tool_invocation import call_server
from ..components.tool_call_contract import declared_parameters
from ..tool_discovery import ToolDiscoveryService
from ..tool_schema_builder import ToolSchemaBuilder
from ..deferred_tools import DeferredTools

if TYPE_CHECKING:
    from ..server import Agent

logger = logging.getLogger(__name__)


def _offered_name(server: Any, tool_name: str, server_name: Optional[str]) -> str:
    """The name the patterns for *tool_name* are written for. An agent called by its bare name runs what its tool
    list offers as ``<agent>_execute_task``; one that declares no such tool is offered by its name."""
    offered = f"{tool_name}_execute_task"
    names = getattr(server, "_get_available_tool_names", None) if tool_name == server_name else None
    return offered if names is not None and offered in names() else tool_name


async def _declared_by(server: Any, tool_name: str) -> Optional[Dict[str, Any]]:
    """The parameters schema *server* declares for *tool_name*, None for none. Asked of the server, not of the
    schema build: that lists every tool of the agent, and an external server that does not answer would hold up a
    call of another."""
    try:
        tools = await server.list_tools()
    except Exception:  # a server that cannot list its tools declares nothing: the arguments stay as they came
        return None
    return next((tool.input_schema for tool in tools if tool.name == tool_name), None)


class UsableToolsMixin:
    """What this agent CAN USE, and calling it (see the module docstring).

    Relies on Agent.__init__ for ``name``, ``agent_config``, ``registry``,
    ``_tool_integration_manager``, ``_hook_manager`` and ``_session_tracker``.
    """

    async def list_usable_tools(self: Agent) -> tuple[list[str], list[str] | None, list[str] | None]:
        """What this agent can use: (its tool servers, the allowed patterns, the blocked patterns).

        The patterns are for the filtering of single tools once the servers are expanded. What the agent offers to
        others is list_tools().
        """
        await self._tool_integration_manager.setup_tool_integration()

        discovery_service = ToolDiscoveryService(
            agent_name=self.name,
            agent_config=self.agent_config,
            tool_integration_manager=self._tool_integration_manager,
            registry=self.registry if hasattr(self, 'registry') else None
        )

        return await discovery_service.discover_allowed_tools()

    async def describe_context_inputs(
        self: Agent, session_id: Optional[str] = None, messages: Optional[list] = None
    ) -> tuple[str, list[Dict[str, Any]]]:
        """(system prompt, tool schemas) as they go into a call of *session_id*: what fills the context window before
        the conversation, as `/context` counts it.

        The prompt is rendered with the session's template vars, which can be most of it.

        *messages* is the session's history as stored: the deferred tools it loaded are sent again, so they
        count. Without it this process's tracker is asked, which knows only the sessions that ran here.
        """
        if messages is None:
            messages = (self._session_tracker.get_session_messages(session_id) or []
                        if session_id and self._session_tracker else [])
        tools_schema, _mapping, usable_tools, deferred = await self._schemas_for_a_run()
        if deferred is not None:
            deferred.restore(messages, tools_schema)
        system_msg = self._render_prompts(
            usable_tools, self._max_steps(), current_step=0, session_id=session_id)
        return system_msg, tools_schema

    def _max_steps(self: Agent) -> int:
        """The steps a run of this agent has."""
        return max(1, int(getattr(self.agent_config, "max_steps", 6)))

    async def _all_schemas(self: Agent) -> tuple[list[Dict[str, Any]], Dict[str, str], list[str]]:
        """(the LLM schemas, {tool name: its server}, the tool names a prompt renders as ``tools``) of every tool
        this agent can use: discovery, then the expansion of servers into tools with the allowed and blocked
        patterns applied to each."""
        schema_builder = ToolSchemaBuilder(
            agent_name=self.name,
            tool_integration_manager=self._tool_integration_manager,
            server_getter_func=self._get_server_from_any_registry,
        )
        usable_tools, allowed_patterns, blocked_patterns = await self.list_usable_tools()
        tools_schema, mapping, usable = await schema_builder.build_schemas(
            usable_tools, allowed_patterns=allowed_patterns, blocked_patterns=blocked_patterns)
        return list(tools_schema), mapping, usable

    async def _schemas_for_a_run(self: Agent) -> tuple[
            list[Dict[str, Any]], Dict[str, str], list[str], Optional[DeferredTools]]:
        """_all_schemas as a run sends them: the deferred ones (tools.deferred) are held back in the last value, None
        for an agent that defers nothing. Its ``restore`` puts back those a history already loaded."""
        tools_schema, mapping, usable = await self._all_schemas()
        deferred = DeferredTools.split(tools_schema, mapping, self._deferred_patterns(), self.name)
        return tools_schema, mapping, usable, deferred

    async def build_llm_tool_schemas(self: Agent) -> list[Dict[str, Any]]:
        """The tool schemas of every tool this agent may call, by the pipeline that builds a run's; a caller that
        filters on its own would give another answer than the run. A run sends the deferred ones (tools.deferred)
        only once loaded: what it sends is describe_context_inputs'."""
        schemas, _mapping, _usable = await self._all_schemas()
        return schemas

    async def _list_usable_tools_with_details(self: Agent, params: Dict[str, Any]) -> list[Dict[str, Any]]:
        """The tools this agent can use, as dicts with 'name' and 'description'; for user-facing listings (BasicAgent's
        list_available_tools). *params* may carry a '_status' scope.

        Raises what the listing raises: an empty list would read as "this agent has no tools".
        """
        status = params.get("_status")
        tools_schema = await self.build_llm_tool_schemas()

        all_tools: list[Dict[str, Any]] = []
        for entry in tools_schema:
            function = entry.get("function", {}) if isinstance(entry, dict) else {}
            if not isinstance(function, dict):
                continue
            all_tools.append({
                "name": function.get("name", "unknown"),
                "description": function.get("description", "") or "",
            })

        if status:
            await status.end(f"Listed available tools ({len(all_tools)} tools)")

        return all_tools

    def _deferred_patterns(self: Agent) -> list[str]:
        tools_config = getattr(self.agent_config, "tools", None)
        return list(getattr(tools_config, "deferred", None) or [])

    def _get_server_from_any_registry(self: Agent, server_name: str) -> Optional[ToolServer]:
        """The server of that name, or None: the one place servers are looked up, first in self.registry (plugins and
        config agents), then in the plugin registry (plugin adapters)."""
        registry = self.registry if hasattr(self, 'registry') else None
        return resolve_registry_server(registry, self._tool_integration_manager, server_name)


    async def tool_parameter_names(self: Agent, tool_name: str,
                                   session_id: Optional[str] = None) -> Optional[set[str]]:
        """The parameters *tool_name* declares, as the run of *session_id* was offered it, else as this agent's schema
        build shows it. None for a tool neither knows."""
        found = declared_parameters(self.get_run_tool_schemas(session_id), tool_name)
        if found is None:
            found = declared_parameters(await self.build_llm_tool_schemas(), tool_name)
        return None if found is None else set(found.get("properties") or {})

    def tool_bound_only(self: Agent, tool_name: str) -> frozenset[str]:
        """The parameters *tool_name* takes only from a run's tool bindings: its server's ``bound_only_parameters``
        (schema_mixin), none for a tool whose server declares none."""
        from ....tools.schema_mixin import server_declaration
        server, _ = self._resolve_flat_tool_name(tool_name)
        hidden = server_declaration(server, "bound_only_parameters")
        return hidden if isinstance(hidden, frozenset) else frozenset()

    def tool_untrusted_output(self: Agent, tool_name: str) -> bool:
        """Whether *tool_name*'s result is content from outside: its server's ``untrusted_output_tools``
        (schema_mixin). A server that cannot say declares nothing."""
        from ....tools.schema_mixin import server_declaration
        server, _ = self._resolve_flat_tool_name(tool_name)
        declared = server_declaration(server, "untrusted_output_tools")
        return isinstance(declared, frozenset) and tool_name in declared

    async def held_to_run_bindings(self: Agent, tool_name: str, server_name: Optional[str],
                                   params: Dict[str, Any], session_id: Optional[str] = None) -> Dict[str, Any]:
        """*params* held to the running agent's tool bindings (tool_bindings.hold), or ToolDispatchError with the
        refusal. Every call of a tool of this process comes here: the model's tool step, dispatch_tool_call and
        call_tool (a precondition, AgentCaller)."""
        from ....core.request_context import current_tool_bindings
        bindings = current_tool_bindings.get()
        if not bindings:
            return params
        from ..components.tool_bindings import hold, values_for
        from ..components.tool_execution import ToolDispatchError
        tool_name = _offered_name(self._get_server_from_any_registry(tool_name), tool_name, server_name)
        values, conflict = values_for(bindings, tool_name, server_name)
        if not (values or conflict):
            return params
        held, refusal = hold(bindings, tool_name, server_name, params,
                             await self.tool_parameter_names(tool_name, session_id), self.tool_bound_only(tool_name))
        if refusal:
            raise ToolDispatchError(refusal)
        return held

    def _resolve_flat_tool_name(self: Agent, tool_name: str):
        """(server, server_name) of a flat tool name (e.g. 'notes_json_manage_json'), or (None, None).

        In the order of ToolExecutionManager: a server of exactly that name (config agents, single-name servers), the
        longest prefix of '_'-joined segments (plugin tools), the agent's own-tool prefix.
        """
        server = self._get_server_from_any_registry(tool_name)
        if server:
            return server, tool_name
        server, candidate = resolve_longest_prefix(
            self._get_server_from_any_registry, tool_name)
        if server:
            return server, candidate
        if tool_name.startswith(f"{self.name}_"):
            return self, self.name
        return None, None

    def tool_dispatch_denial(self: Agent, tool_name: str, server_name: str) -> Optional[str]:
        """Why this agent may not dispatch *tool_name*, or None if it may.

        Asked by ``dispatch_tool_call`` and by the chat's plugin commands before they list one, so /help offers
        nothing that is refused. The rules and the matcher of the schema build: allowed first, then blocked; no
        allowlist denies everything. An agent's bare name is judged as the tool it runs (_offered_name).
        """
        from ..tool_discovery import is_server_tool_visible
        from ..tool_schema_builder import tool_matches_patterns

        if server_name != self.name and not is_server_tool_visible(
                getattr(self, "registry", None),
                getattr(self, "_tool_integration_manager", None),
                server_name,
                server_getter=self._get_server_from_any_registry):
            return f"Tool '{tool_name}' is not offered to agents (visibility restricted)."
        tools_config = getattr(self.agent_config, "tools", None) if getattr(
            self, "agent_config", None) else None
        allowed_patterns = list(getattr(tools_config, "allowed", None) or [])
        blocked_patterns = list(getattr(tools_config, "blocked", None) or [])
        judged = _offered_name(self._get_server_from_any_registry(server_name), tool_name, server_name)
        if not allowed_patterns or not tool_matches_patterns(
                judged, server_name, allowed_patterns):
            return f"Tool '{tool_name}' is not in this agent's allowed tools."
        if blocked_patterns and tool_matches_patterns(
                judged, server_name, blocked_patterns):
            return f"Tool '{tool_name}' is blocked for this agent."
        return None

    async def dispatch_tool_call(self: Agent, tool_name: str, params: Dict[str, Any], *,
                                 session_id: Optional[str] = None,
                                 user_id: Optional[str] = None,
                                 request_id: Optional[str] = None,
                                 hook_source: Optional[str] = None,
                                 cancellation_token: Optional[Any] = None,
                                 injected_params: Optional[Dict[str, Any]] = None) -> Any:
        """Execute one tool call programmatically with this agent's authorization.

        The counterpart of the LLM tool path for every in-process caller (tool_script, slash commands, hooks): the
        same server resolution, allow/block answer, argument types (typed_params), runtime-param injection
        and dispatch.

        ``hook_source`` names a caller that acts for the model (tool_script runs a script the model wrote). With
        it the pre_tool_call and post_tool_call hooks fire as for the model's own calls, with
        ``tool_call["source"] = hook_source``: a call the hooks would stop must not get past them in a script. A
        tool that raises then gives an error result (``{"status": "error", ...}``), so that a redacting hook sees
        a failure's text too. None: the caller is the framework or a person, and no hook fires.

        ``cancellation_token`` is the caller's: the hooks get it, and the tool a child of it.

        ``injected_params`` are values the caller's configuration adds (tool_script's ``inject_params``: secrets
        the model never wrote). They are merged after the pre_tool_call hooks, over what those left: a hook that
        logs a call or shows it to a person must not expose them.

        Raises ToolDispatchError with an agent-actionable message for unknown tools, unsupported tool types,
        authorization failures and calls a pre_tool_call hook blocked. Tool-level errors are the tool's normal
        result.
        """
        from ....hooks.plugin_hook import HookType
        from ..components.tool_execution import (
            ToolDispatchError, drop_runtime_params, inject_runtime_params)

        # External tools (dotted names) go through MCP client sessions, which this dispatch does not have.
        if "." in tool_name:
            raise ToolDispatchError(
                f"Tool '{tool_name}' is an external MCP tool — not supported in "
                f"programmatic dispatch (v1). Call it directly instead.")

        server, server_name = self._resolve_flat_tool_name(tool_name)
        if server is None:
            raise ToolDispatchError(
                f"Unknown tool: '{tool_name}'. Use the exact tool name from your "
                f"tool list.")

        denial = self.tool_dispatch_denial(tool_name, server_name)
        if denial is not None:
            raise ToolDispatchError(denial)
        from ....core.request_context import current_tool_scope
        from ..components.tool_scope import refusal as scope_refusal

        offered = _offered_name(server, tool_name, server_name)
        narrowed = scope_refusal(current_tool_scope.get(), offered, server_name)
        if narrowed is not None:
            raise ToolDispatchError(narrowed)

        # Security: a script could pass _session_id to pose as another agent, or a request_id to route status and
        # cancellation elsewhere. Stripped before the real ones are injected, as on the LLM tool path.
        params, forged = drop_runtime_params(params)
        if forged:
            logger.warning(
                "Dropping caller-supplied runtime param(s) %s from programmatic "
                "dispatch of %s", forged, tool_name)
        params = typed_params(params, await _declared_by(server, offered))

        hooks = getattr(self, "_hook_manager", None) if hook_source else None
        # The offered name, as on the model's path: a hook that refuses by name must not be passed by an agent's bare one.
        tool_call = {"id": None, "name": offered, "server": server_name,
                     "arguments": params, "source": hook_source}
        if hooks is not None and hooks.wants_hooks(HookType.PRE_TOOL_CALL):
            try:
                params, block = await hooks.execute_pre_tool_hooks(
                    tool_call, step=0, request_id=request_id or "", session_id=session_id or "",
                    cancellation_token=cancellation_token)
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if (cancellation_token is not None and getattr(cancellation_token, "is_cancelled", False)
                        and (task is None or not task.cancelling())):
                    raise ToolDispatchError("Request cancelled — the call did not run.") from None
                raise
            # As the loop's own calls do right before they start: a hook that waited for a person returns on the
            # cancel, and the call must not run then.
            if cancellation_token is not None and getattr(cancellation_token, "is_cancelled", False):
                raise ToolDispatchError("Request cancelled — the call did not run.")
            if block is not None:
                raise ToolDispatchError(block)
            tool_call = {**tool_call, "arguments": params}
        if injected_params:
            extra, dropped = drop_runtime_params(dict(injected_params))
            if dropped:
                logger.warning("Dropping runtime param(s) %s injected into programmatic "
                               "dispatch of %s", dropped, tool_name)
            params = {**params, **extra}

        # After the hooks and the injected values: neither can ask for another value than the run's bindings.
        from ....core.request_context import current_tool_bindings
        if current_tool_bindings.get():
            params = await self.held_to_run_bindings(tool_name, server_name, params, session_id)

        params = inject_runtime_params(
            params, session_id=session_id, user_id=user_id,
            request_id=request_id, agent=self)
        # Tells a tool that must not run outside the model's own call (ask_user, whose question a caller's timeout
        # would cut off). "model" is a call the model itself made through another loop (the mcp_gateway, for a
        # coding CLI) and gets no mark. After drop_runtime_params: no caller supplies or removes it.
        if hook_source != "model":
            params["_dispatched"] = True
        if cancellation_token is not None:
            # As on the model's path: a tool that watches the token stops its work on a cancel (a build kills its
            # process tree). After drop_runtime_params, and a child: a tool that cancels its token must not cancel
            # the caller's whole run.
            child = getattr(cancellation_token, "child", None)
            params["_cancellation_token"] = (
                child(request_id or tool_name) if callable(child) else cancellation_token)
        if request_id:
            params["request_id"] = params["requestId"] = request_id

        logger.info("Invoking tool %s via programmatic dispatch (agent=%s)",
                    tool_name, self.name)
        started_at = time.time()
        try:
            result = await call_server(server, tool_name, params)
        except Exception as exc:
            if hook_source is None:
                raise
            logger.exception("Tool %s failed via programmatic dispatch", tool_name)
            result = {"status": "error", "error": f"Tool '{tool_name}' execution failed: {exc}",
                      "type": type(exc).__name__}
        finished_at = time.time()
        logger.info("Tool %s returned (programmatic dispatch): %s",
                    tool_name, str(redact_secrets(result))[:500])
        # This call reads outside content for the run as the model's own does: a tool that declares
        # untrusted_output, or an answer its tool marked or that carries role markers (record_dispatched).
        from ..components.data_notice import note_outside_content, record_dispatched
        if self.tool_untrusted_output(tool_name):
            note_outside_content(tool_name)
        else:
            record_dispatched(tool_name, result)
        if hooks is not None and hooks.wants_hooks(HookType.POST_TOOL_CALL):
            try:
                result = await hooks.execute_post_tool_hooks(
                    tool_call, result, step=0, request_id=request_id or "", session_id=session_id or "",
                    cancellation_token=cancellation_token, started_at=started_at, finished_at=finished_at)
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if (cancellation_token is not None and getattr(cancellation_token, "is_cancelled", False)
                        and (task is None or not task.cancelling())):
                    logger.info("post_tool_call hooks cancelled for %s; keeping tool result", tool_name)
                else:
                    raise
            except Exception:
                # The call ran; raising now would report a done job as failed.
                logger.exception("post_tool_call hooks failed for %s; the result stays as "
                                 "the tool returned it", tool_name)
        if request_id and hook_source is not None:
            # A call the model wrote (a script's): its line on the page opens on question and answer, as the hooks left
            # both. Not a caller's own call (hook_source None): that may hand in secrets among the arguments.
            from ..components.status_forwarding import report_dispatched_call
            from ..components.tool_call_contract import make_params_serializable
            try:
                shown = make_params_serializable(result) if isinstance(result, dict) else result
                report_dispatched_call(request_id, tool_name, make_params_serializable(tool_call["arguments"]), shown)
            except Exception:
                # what the page shows must not turn a call that ran into one that failed
                logger.exception("The call %s ran, but what it was asked and answered was not reported", tool_name)

        # A tool may stage a rewritten history via set_compacted_messages
        # (the summarizer's manual path does). During a run the request's own
        # machinery consumes that staging (the rebuild after tool execution /
        # _finalize_request) -- but a direct dispatch with no active request
        # (chat slash commands, web buttons) has no finalize: the staging sat
        # stale, /stats kept showing the old history, and the NEXT turn's
        # selection either discarded it or rebuilt the history around it.
        # Apply it here instead. "A request owns the session" == session lock
        # held; in-run dispatch (tool_script) therefore never takes this
        # branch.
        tracker = getattr(self, "_session_tracker", None)
        if session_id and tracker is not None and not tracker.check_session_locked(session_id)[0]:
            await self.apply_staged_history(session_id)
        return result

    async def apply_staged_history(self: Agent, session_id: str) -> None:
        """Make a history a tool staged (set_compacted_messages) the session's, and save it. For a caller that
        holds the session itself -- dispatch_tool_call applies it only while nobody holds the lock. No run has the
        session then, so no live list stays: the compaction tools read one before the tracker, which alone an /undo
        or a /resume changes."""
        tracker = self._session_tracker
        compacted = tracker.get_compacted_messages(session_id)
        if compacted is None:
            return
        tracker.set_session_messages(session_id, compacted)
        tracker.clear_compacted_messages(session_id)
        self._drop_live_state(session_id)
        try:
            await self._save_session_to_disk(session_id)
        except Exception:
            logger.warning(
                "Compacted history for %s applied in memory but the "
                "disk save failed", session_id, exc_info=True)
