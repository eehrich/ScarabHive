"""BasicAgent - the simplest agent that can execute tasks and list tools."""
from __future__ import annotations

import itertools
import logging
from typing import Any, Awaitable, Callable, Dict, Optional

from agent_system.utils.params import as_bool
from agent_system.servers.agent.result_utils import collect_outcome
from agent_system.servers.agent.schema_based import SchemaBasedAgent
from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from agent_system.tools.base import ToolServerRegistry
from agent_system.llm.factory import override_for_profile
from agent_system.llm.model_tiers import ADVANCED, OFF, current_llm_tiers

logger = logging.getLogger(__name__)


class BasicAgent(SchemaBasedAgent):
    """Agent for basic requests.

    This agent uses SchemaBasedAgent's automatic method routing.
    Tools defined in schema.yaml are automatically routed to methods:
    - Tool: "basic_agent_execute_task" → Method: execute_task(params)
    - Tool: "basic_agent_list_available_tools" → Method: list_available_tools(params)

    Note: The MCP standard method list_tools() is inherited from Agent base class.
    """

    def __init__(self, name: str, system_config: AgentSystemConfig, server_config: ToolServerConfig, registry: ToolServerRegistry,
                 session_service: object | None = None):
        """Initialize BasicAgent with modern config system."""
        super().__init__(name, system_config, server_config, registry, session_service=session_service)

    async def execute_task(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a task using the basic agent.

        This method is automatically called for the "basic_agent_execute_task" tool.
        Supports optional llm_profile parameter to override the agent's default LLM.
        """
        # Extract parameters
        task = params.get("task")
        if not task:
            return {"status": "error", "error": "Missing required parameter 'task'"}

        request_id = params.get("request_id") or params.get("requestId") or params.get("_request_id")
        # The session: never a plain ``session_id`` from the model's arguments (it could
        # name another user's session of this agent, whose approvals would hold instead of
        # its caller's), and not the caller's own -- one of this agent's below it, from the
        # injected ``_session_id`` (Agent.tool_session, as Agent.call).
        status = params.get("_status")
        llm_profile_name = params.get("llm_profile")
        use_advanced_model = params.get("use_advanced_model", False)

        # Prepare LLM override if profile specified
        llm_override: Optional[object] = None
        llm_profile_info: Optional[str] = None

        # Priority: llm_profile > use_advanced_model > default.
        # use_advanced_model is NOT mapped here but passed on to run_events
        # as a flag -- the advanced mapping happens there centrally (incl.
        # llm_params) and _run_events computes the fallback order that fits
        # the advanced chain.
        if llm_profile_name:
            # Validate profile exists in agent's available profiles
            available_profiles = self.agent_config.available_llm_profiles if self.agent_config else []
            off = ""
            if self.agent_config and (current_llm_tiers.get() or {}).get(ADVANCED) == OFF:
                # the session switched the advanced tier off: naming its model is no way around that
                available_profiles = self.agent_config.fallback_chain(worker=True, advanced_off=True)
                off = " (the advanced models are switched off in this session)"
            if available_profiles and llm_profile_name not in available_profiles:
                return {
                    "status": "error",
                    "error": f"LLM profile '{llm_profile_name}' not available for this agent{off}. Available profiles: {available_profiles}"
                }

            # Validate profile exists in system config
            if llm_profile_name not in self.system_config.llm_system.profiles:
                return {
                    "status": "error",
                    "error": f"LLM profile '{llm_profile_name}' not found in system configuration. Available system profiles: {list(self.system_config.llm_system.profiles.keys())}"
                }

            try:
                # override_for_profile (create_llm_from_profile underneath), not
                # the raw registry: it forwards EVERY resolved field.
                # Hand-listing the arguments dropped
                # thinking_level, max_tokens, safety_settings, service_tier and
                # provider_routing — invisible for the profiles configured
                # today, and silently wrong the moment this agent is pointed at
                # an OpenRouter profile. The profile here comes from a runtime
                # tool argument, so that moment is one config line away.
                #
                # And with the agent's own llm_params: the argument picks another
                # MODEL, not another agent, so what the agent says about every
                # model it runs on ("*") holds here as it does for a fallback.
                llm_override, llm_profile_info = override_for_profile(
                    self.system_config, self.agent_config, llm_profile_name)

                logger.info(f"Using LLM profile override: {llm_profile_info}")

                if status:
                    await status.progress(f"Using LLM profile: {llm_profile_info}")

            except Exception as e:
                logger.error(f"Failed to create LLM override for profile '{llm_profile_name}': {e}")
                return {
                    "status": "error",
                    "error": f"Failed to initialize LLM profile '{llm_profile_name}': {str(e)}"
                }

        # Dispatched with a _user_id but without a request that names a user (a
        # plugin command): an id of its own for the injected _user_id, as
        # Agent.call does -- else the run would be nobody's (see there).
        own_request_id = self._request_for_injected_user(request_id, params.get("_user_id"))
        if own_request_id:
            request_id = own_request_id

        try:
            session_id, refusal = await self.tool_session(params, request_id=request_id)
            # Another user's session, this agent running above the call already, or a session that cannot be
            # stored with its caller's sub-agent budget (Agent.tool_session): nothing ran.
            if refusal:
                if status:
                    await status.error(refusal["error"])
                return {"status": "error", **refusal, "request_id": request_id}

            if status:
                await status.progress(f"Starting basic agent task: {task[:100]}...")

            outcome = await collect_outcome(
                self,
                task,
                request_id=request_id,
                session_id=session_id,
                on_event=self._status_lines(status) if status else None,
                llm_override=llm_override,
                llm_profile_info_override=llm_profile_info,
                # An explicit llm_profile wins: then no advanced mapping.
                use_advanced_model=as_bool(use_advanced_model) and not llm_profile_name
            )
            tool_calls = [
                {"tool": call["server"], "action": call["action"],
                 "params": {key: value for key, value in call["params"].items() if not key.startswith("_")}}
                for call in outcome.calls
            ]
            failure = outcome.failure()
            if failure is not None:
                if status:
                    await status.error(f"Task failed: {failure['error']}" if failure["status"] == "error"
                                       else failure["error"])
                return {**failure, "tool_calls": tool_calls, "request_id": request_id}

            step_count = 1 + len(tool_calls)
            if status:
                # end, not progress: this was the last thing said, so the
                # scope's default overwrote it with a bare "completed" and
                # threw away steps, tool calls and result size.
                task_text = params.get("task") or ""
                subject = task_text if len(task_text) <= 60 else task_text[:57] + "..."
                await status.end(
                    f"{step_count} step(s), {len(tool_calls)} tool call(s), "
                    f"{len(outcome.answer)} chars -- {subject}")

            # Return the actual result from the final event
            return {
                "status": "success",
                "result": outcome.answer or "Task completed successfully",
                "tool_calls": tool_calls,
                "steps": step_count,
                "request_id": request_id
            }

        except Exception as e:
            if status:
                await status.error(f"Task execution failed: {str(e)}")
            logger.error(f"Task execution failed: {e}")
            return {
                "status": "error",
                "error": str(e),
                "request_id": request_id
            }
        finally:
            if llm_override is not None:
                from agent_system.llm.factory import close_client
                await close_client(llm_override)
            if own_request_id:
                from agent_system.core.request_context import release_request_user_tree
                release_request_user_tree(own_request_id)

    @staticmethod
    def _status_lines(status: Any) -> Callable[[Dict[str, Any]], Awaitable[None]]:
        """What the run does, said on the call's own status scope (collect_outcome's ``on_event``)."""
        step = itertools.count(2)

        async def say(event: Dict[str, Any]) -> None:
            kind, server = event.get("type"), event.get("server", "unknown")
            if kind == "start":
                await status.progress("Starting analysis...")
            elif kind == "tool_call":
                await status.progress(f"Step {next(step)} - Using {server} ({event.get('action', 'unknown')})")
            elif kind == "tool_result":
                await status.progress(f"Processing results from {server}...")
            elif kind == "final":
                await status.progress("Finalizing results...")

        return say

    async def list_available_tools(self, params: Dict[str, Any]) -> list[Dict[str, Any]]:
        """List all available tools for this agent.

        This method is automatically called for the "basic_agent_list_available_tools" tool.
        """
        return await self._list_usable_tools_with_details(params)
