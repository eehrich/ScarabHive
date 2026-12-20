"""BasicAgent - the simplest agent that can execute tasks and list tools."""
from __future__ import annotations

import logging

import anyio
from typing import Dict, Any, Optional

from agent_system.utils.params import as_bool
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

            # Execute the task and collect results
            result_text = ""
            step_count = 0
            tool_calls = []
            cancelled_event = None

            events = self.run_events(
                task,
                request_id=request_id,
                session_id=session_id,
                llm_override=llm_override,
                llm_profile_info_override=llm_profile_info,
                # An explicit llm_profile wins: then no advanced mapping.
                use_advanced_model=as_bool(use_advanced_model) and not llm_profile_name
            )
            try:
                async for event in events:
                    event_type = event.get("type")

                    if event_type == "start":
                        step_count += 1
                        if status:
                            await status.progress("Starting analysis...")

                    elif event_type in ("tool_call", "mcp_call"):  # the old name until every deployed side is new (rename 17.09.2026)
                        step_count += 1
                        tool_name = event.get("server", "unknown")
                        action = event.get("action", "unknown")
                        if status:
                            await status.progress(f"Step {step_count} - Using {tool_name} ({action})")

                        # Store tool calls for result summary
                        filtered_params = {k: v for k, v in event.get("params", {}).items() if not k.startswith('_')}
                        tool_calls.append({
                            "tool": tool_name,
                            "action": action,
                            "params": filtered_params
                        })

                    elif event_type in ("tool_result", "mcp_result"):  # the old name until every deployed side is new (rename 17.09.2026)
                        tool_name = event.get("server", "unknown")
                        if status:
                            await status.progress(f"Processing results from {tool_name}...")

                    elif event_type == "final":
                        # This is where the actual result is!
                        result_text = event.get("summary", "") or event.get("message", "")
                        if status:
                            await status.progress("Finalizing results...")

                    elif event_type == "error":
                        error_msg = event.get("message", "Unknown error")
                        if status:
                            await status.error(f"Task failed: {error_msg}")
                        return {
                            "status": "error",
                            "error": error_msg,
                            "request_id": request_id,
                            # the error's own error_type, whatever the run's error was -- a refusal before the run
                            # (Agent.run_events: REFUSED_BEFORE_THE_RUN) says which, as Agent.call's answer does
                            **({"error_type": event["error_type"]} if event.get("error_type") else {}),
                        }

                    elif event_type == "cancelled":
                        # Read to the end: the run closes its own scope after this event.
                        cancelled_event = event
            finally:
                # Closed here, not left to the garbage collector: the error
                # branch returns from inside the loop, and a collector-closed
                # run sits at a yield holding its session's lock, its last save
                # and session-end hooks run out of context. Shielded, as in the
                # sub-agent manager, so a pending cancel cannot skip the close.
                with anyio.CancelScope(shield=True):
                    await events.aclose()

            if cancelled_event is not None:
                # Without this the run answered "success" with the invented
                # result "Task completed successfully" -- nothing was completed.
                message = f"Task cancelled at step {cancelled_event.get('step', '?')}"
                if status:
                    await status.error(message)
                return {
                    "status": "cancelled",
                    "cancelled": True,
                    "error": message,
                    "tool_calls": tool_calls,
                    "request_id": request_id,
                }

            if status:
                # end, not progress: this was the last thing said, so the
                # scope's default overwrote it with a bare "completed" and
                # threw away steps, tool calls and result size.
                task_text = params.get("task") or ""
                subject = task_text if len(task_text) <= 60 else task_text[:57] + "..."
                await status.end(
                    f"{step_count} step(s), {len(tool_calls)} tool call(s), "
                    f"{len(result_text or '')} chars -- {subject}")

            # Return the actual result from the final event
            return {
                "status": "success",
                "result": result_text or "Task completed successfully",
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
            if own_request_id:
                from agent_system.core.request_context import release_request_user_tree
                release_request_user_tree(own_request_id)

    async def list_available_tools(self, params: Dict[str, Any]) -> list[Dict[str, Any]]:
        """List all available tools for this agent.

        This method is automatically called for the "basic_agent_list_available_tools" tool.
        """
        return await self._list_usable_tools_with_details(params)
