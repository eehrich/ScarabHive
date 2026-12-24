"""Where one tool call goes and how its answer becomes a tool message.

A call of the model runs either on an external MCP server (a dotted name, ``<server>.<tool>``) or on a plugin /
config agent / the agent's own tools. The two paths find their server differently and only the second gets runtime
params, but both report a call the same way: a ``tool_call`` event, then the ``tool_result`` event and the tool
message (``_CallReport``). ``invoke_tool`` is the bare call behind Agent.call_tool: no events, no message, a failure
raises. When a call runs (hooks, cancellation, parallel tasks) is ToolExecutionManager's to decide.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from ....llm.models import ChatMessage
from ....llm.text_sanitizer import sanitize_for_llm
from ....tools.integration import get_tool_integration
from ....utils.redact import redact_secrets
from .data_notice import model_copy, read_so_far
from .server_resolution import resolve_longest_prefix
from .tool_call_contract import (
    call_id_or,
    inject_runtime_params,
    make_params_serializable,
    pop_multimodal_content,
    tool_error_message,
)

if TYPE_CHECKING:
    from ..server import Agent
    from ....tools.base import ToolServerRegistry

logger = logging.getLogger(__name__)

#: What one call hands back: the tool message and its events.
CallOutcome = Tuple[ChatMessage, List[Dict]]


async def call_server(server: Any, tool_name: str, params: Dict[str, Any]) -> Any:
    """Call ``tool_name`` on ``server``: through call_with_status (the status
    scope, which hands the tool its ``_status``) when it has one, else call()."""
    if hasattr(server, 'call_with_status'):
        return await server.call_with_status(tool_name, params)
    return await server.call(tool_name, params)


class _CallReport:
    """What one call of the model reports besides running: the ``tool_call``
    event when it starts, then the ``tool_result`` event and the tool message
    -- of what the tool answered, or of the error that stands in its place.

    Shared by the external and the plugin path; ``action`` is what they name
    the call in events and results (the external server's own tool name, or
    the name the model called).
    """

    def __init__(self, tc: Dict, tool_name: str, action: str, params: Dict[str, Any],
                 step: int, request_id: Optional[str]):
        self.tc = tc
        self.tool_name = tool_name
        self.action = action
        self.step = step
        self.params = make_params_serializable(params)
        # The call's own id: both events carry it, and the reader matches them by it.
        self.request_id = request_id
        call_event = {"type": "tool_call", "step": step + 1, "server": tool_name, "action": action, "params": self.params, "request_id": self.request_id}
        self.events: List[Dict] = [call_event]
        # what the run had read before the call: one that read more meanwhile (a sub-agent) is marked (model_copy)
        self.read_before = read_so_far()

    def answered(self, tool_result: Any, message_name: str, json_default: Any = None,
                 untrusted_source: Optional[str] = None) -> CallOutcome:
        """The call returned ``tool_result``: record it and answer with it.

        ``_multimodal_content`` leaves the result for the message's own parts
        first (pop_multimodal_content). A result that does not encode as JSON
        raises here, before it is recorded -- the caller's error path answers.
        The model's copy carries the data notice (data_notice.py): outside
        content from *untrusted_source*, role markers in any result.
        """
        multimodal_content = pop_multimodal_content(tool_result, self.tool_name)
        call_id = call_id_or(self.tc, f"{self.tool_name}-call")
        tool_msg_content = model_copy(tool_result, message_name, untrusted_source, self.read_before, json_default)
        self._record(tool_result)
        message = ChatMessage(
            role="tool",
            tool_call_id=call_id,
            name=message_name,
            content=tool_msg_content,
            timestamp=datetime.now(timezone.utc),
            multimodal_content=multimodal_content
        )
        return message, self.events

    def _record(self, result: Any) -> None:
        self.events.append({"type": "tool_result", "step": self.step + 1, "server": self.tool_name,
                            "action": self.action, "result": result, "request_id": self.request_id})

    def failed(self, call_id: str, openai_tool_name: str, error: str, untrusted_source: Optional[str]) -> CallOutcome:
        """The call raised: ``{"error": error}`` is its result, recorded and answered as one the tool returned. The
        text can be the page's or the server's (an HTTP body): outside content where the tool's answer is."""
        result = {"error": error}
        self._record(result)
        content = model_copy(result, sanitize_for_llm(openai_tool_name), untrusted_source, self.read_before)
        return tool_error_message(call_id, openai_tool_name, content), self.events

    def closed(self, openai_tool_name: str) -> CallOutcome:
        """The tool was closed with GeneratorExit (an async generator tool):
        treated as a cancellation."""
        logger.warning("Tool %s closed with GeneratorExit (request_id: %s)", self.tool_name, self.request_id)
        return self.failed(call_id_or(self.tc, f"{self.tool_name}-cancelled"), openai_tool_name,
                           "Tool execution was cancelled (GeneratorExit)", None)


class ToolInvoker:
    """Runs a single tool call on the server it belongs to."""

    def __init__(self, registry: ToolServerRegistry, agent: Optional[Agent] = None):
        self.registry = registry  # the last fallback: the agent's own registries come first
        self._agent = agent

    def _initialized_tool_integration(self) -> Any:
        """The agent's tool integration once it is initialized, else None."""
        if self._agent and hasattr(self._agent, '_tool_integration_manager'):
            tool_integration = self._agent._tool_integration_manager.tool_integration
            if tool_integration is not None:
                if tool_integration.initialized:  # type: ignore[unreachable]
                    return tool_integration
        return None

    async def invoke_tool(self, tool_name: str, params: Dict[str, Any]):
        """Call ``tool_name``, a server's own name or ``<server>_<tool>``, and return its result."""

        # The plugin adapter before the registries: a call through it reports its status.
        plugin_adapter = None
        tool_integration = self._initialized_tool_integration()
        if tool_integration is not None:
            plugin_adapter = tool_integration.plugin_registry.get_server(tool_name)

            # else the server name in front of the tool's
            if not plugin_adapter:
                plugin_adapter, adapter_server_name = resolve_longest_prefix(
                    tool_integration.plugin_registry.get_server, tool_name)
                if plugin_adapter:
                    logger.debug(f"Found plugin adapter for {tool_name} via server name {adapter_server_name}")

        if plugin_adapter:
            try:
                result = await plugin_adapter.call_tool(tool_name, params)
                return result
            except Exception as e:
                logger.exception("Plugin tool %s invocation failed: %s", tool_name, e)
                raise

        server = None
        if self._agent and hasattr(self._agent, '_get_server_from_any_registry'):
            server = self._agent._get_server_from_any_registry(tool_name)

        if not server:
            server = self.registry.get(tool_name) if tool_name in self.registry.list() else None

        if not server:
            raise RuntimeError(f"Unknown tool: {tool_name}")

        try:
            return await call_server(server, tool_name, params)
        except Exception as e:
            logger.exception("Tool %s invocation failed: %s", tool_name, e)
            raise

    async def execute_tool(self, tc: Dict, tool_name: str, openai_tool_name: str,
                           params: Dict[str, Any], step: int, request_id: str | None = None,
                           session_id: str | None = None, user_id: str | None = None) -> CallOutcome:
        """Run one call of the model that is cleared to run (ToolExecutionManager): on its external server when
        the name is dotted (``<server>.<tool>``), else as a plugin tool."""
        if "." in tool_name:
            return await self.execute_external_tool(tc, tool_name, openai_tool_name, params, step, request_id, session_id, user_id)
        return await self.execute_plugin_tool(tc, tool_name, openai_tool_name, params, step, request_id, session_id, user_id)

    async def execute_external_tool(self, tc: Dict, tool_name: str, openai_tool_name: str,
                                    params: Dict[str, Any], step: int, request_id: str | None = None,
                                    session_id: str | None = None, user_id: str | None = None) -> CallOutcome:
        """Run a call on its external MCP server."""
        server_name, actual_tool_name = tool_name.split(".", 1)

        # What is sent is the report's params: the model's arguments alone. The framework's own keys ("_...", the
        # cancellation token among them) must not leave the process, and a server that checks strictly refuses them.
        report = _CallReport(tc, tool_name, actual_tool_name, params, step, request_id)

        try:
            logger.info("Invoking external tool %s on server %s with params %s", actual_tool_name, server_name,
                        redact_secrets(params))  # an add_machine password must not reach the log
            manager = getattr(self._agent, "_tool_integration_manager", None) if self._agent else None
            tool_integration = getattr(manager, "tool_integration", None) if manager else None
            if tool_integration is None:
                system_config = getattr(self._agent, "system_config", None) if self._agent else None
                if system_config is None:
                    raise RuntimeError("Cannot access tool integration without system config")
                tool_integration = get_tool_integration(config=system_config)
            from ....core.request_context import ExternalCall, current_external_call
            # What the client's status lines and a server's question to the person (MCP elicitation) need -- in the
            # context, not in the params, which leave the process.
            call = current_external_call.set(ExternalCall(
                call_id=request_id or "",
                request_id=f"{request_id}_{step:03d}" if request_id else "", session_id=session_id or "",
                user_id=user_id or "", agent_name=getattr(self._agent, "name", "") or "",
                token=params.get("_cancellation_token")))
            try:
                tool_result = await tool_integration.call_tool(server_name, actual_tool_name, report.params,
                                                               "external")
            finally:
                current_external_call.reset(call)
            logger.info("External tool %s returned: %s", tool_name, str(redact_secrets(tool_result))[:500])
            # an external server's answer is outside content, whatever the tool
            return report.answered(tool_result, sanitize_for_llm(openai_tool_name), untrusted_source=openai_tool_name)
        except (Exception, GeneratorExit) as e:
            if isinstance(e, GeneratorExit):
                return report.closed(openai_tool_name)
            logger.exception("External tool %s invocation failed: %s", tool_name, e)
            return report.failed(call_id_or(tc, f"{tool_name}-error"), openai_tool_name,
                                 f"Tool invocation failed: {str(e)}", untrusted_source=openai_tool_name)

    def _plugin_server(self, tool_name: str) -> Any:
        """The server a plugin tool (or config agent tool) runs on, or None."""
        server = None

        # The registries before the agent's own prefix: beside an agent "sysadmin_agent", the server
        # "sysadmin_agent_manager" is no tool of that agent.
        if self._agent and hasattr(self._agent, '_get_server_from_any_registry'):
            server = self._agent._get_server_from_any_registry(tool_name)

        if not server and self._agent and tool_name.startswith(f"{self._agent.name}_"):
            server = self._agent
            logger.debug(f"Tool '{tool_name}' is agent's own tool (prefix match), using self as server")

        # For an agent without _get_server_from_any_registry
        if not server:
            tool_integration = self._initialized_tool_integration()
            if tool_integration is not None:
                plugin_adapter = tool_integration.plugin_registry.get_server(tool_name)
                if plugin_adapter and hasattr(plugin_adapter, 'plugin_server'):
                    server = plugin_adapter.plugin_server

            if not server:
                if self._agent and hasattr(self._agent, 'registry'):
                    agent_registry = self._agent.registry
                    if agent_registry and tool_name in agent_registry.list():
                        server = agent_registry.get(tool_name)

                if not server:
                    server = self.registry.get(tool_name) if tool_name in self.registry.list() else None

        return server

    async def execute_plugin_tool(self, tc: Dict, tool_name: str, openai_tool_name: str,
                                  params: Dict[str, Any], step: int, request_id: str | None = None,
                                  session_id: str | None = None, user_id: str | None = None) -> CallOutcome:
        """Run a call on its plugin, its config agent or the agent itself."""
        server = self._plugin_server(tool_name)

        if not server:
            logger.warning("Server not found for tool: %s (hallucinated tool call?)", tool_name)
            call_id = call_id_or(tc, "error-call")
            error_content = json.dumps({
                "error": f"Unknown tool: '{tool_name}'. The tool does not exist. Please check available tools and try again.",
                "type": "ToolNotFoundError"
            })
            message = tool_error_message(call_id, openai_tool_name, error_content)
            return message, [{"type": "tool_error", "tool": tool_name, "error": f"Unknown tool: {tool_name}"}]

        from ....core.request_context import OutsideContent, current_outside_content
        parent_reads = current_outside_content.get()
        reads_token = (current_outside_content.set(OutsideContent(parent_reads))
                       if parent_reads is not None else None)
        try:
            report = _CallReport(tc, tool_name, openai_tool_name, params, step, request_id)

            try:
                logger.info("Invoking tool %s with params %s", openai_tool_name,
                            redact_secrets(params))  # an add_machine password must not reach the log

                params = inject_runtime_params(
                    params, session_id=session_id, user_id=user_id,
                    request_id=request_id, agent=self._agent)

                tool_result = await call_server(server, openai_tool_name, params)

                logger.info("Tool %s returned: %s", tool_name, str(redact_secrets(tool_result))[:500])

                # default=str: a plugin may hand back a set or a date; the model gets
                # it as text instead of "invocation failed: not JSON serializable".
                return report.answered(tool_result, openai_tool_name, json_default=str,
                                       untrusted_source=self._declared_untrusted(openai_tool_name))

            except (Exception, GeneratorExit) as e:
                if isinstance(e, GeneratorExit):
                    return report.closed(openai_tool_name)
                logger.exception("Tool %s invocation failed: %s", tool_name, e)
                return report.failed(call_id_or(tc, "error-call"), openai_tool_name, sanitize_for_llm(str(e)),
                                     untrusted_source=self._declared_untrusted(openai_tool_name))
        finally:
            if reads_token is not None:
                current_outside_content.reset(reads_token)

    def _declared_untrusted(self, openai_tool_name: str) -> Optional[str]:
        """*openai_tool_name* when its tool declares outside content (``untrusted_output``), else None."""
        untrusted = getattr(self._agent, "tool_untrusted_output", None)
        return openai_tool_name if untrusted and untrusted(openai_tool_name) else None
