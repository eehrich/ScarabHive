"""Sub-Agent Manager Tool Server implementation."""

from __future__ import annotations

import asyncio
import functools
import logging
from typing import TYPE_CHECKING, Any, Optional

from agent_system.auth.agent_access import agent_allowed  # noqa: F401 — re-exported for old import path
from agent_system.hooks.plugin_hook import HookContext, HookResult
from agent_system.tools.hook_tool_server import SchemaBasedHookToolServer
from plugins.sub_agent_manager.manager import SubAgentManager

from .async_jobs import AsyncJobs
from .coordination import JobCoordination
from .execution import RunExecution
from .instances import SubAgentInstances
from .lifecycle import SubAgentLifecycle
from .policy import AgentPolicy
from .run_queue import RunQueue
from .waking import ParentWaking

if TYPE_CHECKING:
    import weakref

    from agent_system.config import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


def _injector_options(server_config: Any) -> dict:
    """The inject_sub_agent_context options: the server entry's
    ``hook_config.inject_sub_agent_context`` block."""
    hook_config = getattr(server_config, 'hook_config', None) or {}
    return dict(hook_config.get("inject_sub_agent_context") or {})


class SubAgentManagerServer(
    AgentPolicy,
    RunExecution,
    SubAgentLifecycle,
    AsyncJobs,
    ParentWaking,
    JobCoordination,
    SubAgentInstances,
    SchemaBasedHookToolServer,
):
    """tool server for sub-agent management with hook support.

    Provides a unified tool `manage_sub_agent`: create, continue, list, info, delete, and for
    background runs poll, wait, wait_all and cancel.

    Also implements a pre_llm_call hook that appends the session's sub-agents as a turn at the end.
    """

    def __init__(self, name: str, system_config: AgentSystemConfig, server_config: ToolServerConfig) -> None:
        """Initialize SubAgentManagerServer.

        Args:
            name: Plugin instance name
            system_config: System-wide configuration
            server_config: Plugin-specific configuration
        """
        # Tool server and hook in one: the base class initialises both
        # halves and builds the hook config (schema defaults, plugins.yaml on top).
        super().__init__(name, system_config, server_config)

        # Configuration
        self.max_sub_agents = int(getattr(server_config, 'max_sub_agents_per_session', 10))
        self.max_nesting_depth = int(getattr(server_config, 'max_nesting_depth', 5))
        self.max_sub_agents_per_type = int(getattr(server_config, 'max_sub_agents_per_type', 3))
        # How many of its runs go on at once in this process, all sessions together; 0: no limit
        self.max_concurrent_runs = int(getattr(server_config, 'max_concurrent_runs', None) or 0)
        self._run_queue = RunQueue(lambda: self.max_concurrent_runs)

        # Auto-archive oldest sub-agent when limit is reached
        self.auto_archive_on_limit = bool(getattr(server_config, 'auto_archive_on_limit', False))

        # Timeout configuration
        self.default_wait_timeout = int(getattr(server_config, 'default_wait_timeout', 3600))  # Default 1 hour

        # 'info' pagination (see _handle_info): the coordinator most often
        # wants the tail, but has to be able to page through the FULL
        # transcript too, the same way a file-reading tool offers offset+limit.
        # info_max_limit is a hard per-call cap, not a policy choice — it stops
        # one call from dumping the entire history back into the coordinator's
        # own context; page with 'offset' instead.
        self.info_default_limit = int(getattr(server_config, 'info_default_limit', 20))
        self.info_max_limit = int(getattr(server_config, 'info_max_limit', 200))
        self.info_default_max_chars = int(getattr(server_config, 'info_default_max_chars', 4000))

        # Agent filtering (multi-instance support - by instance name, not type)
        self.allowed_agents = list(getattr(server_config, 'allowed_agents', ['*']))
        self.blocked_agents = list(getattr(server_config, 'blocked_agents', []))

        # Cost guard: may the CALLER set use_advanced_model=true?
        # LLM callers like to set the flag on their own initiative (seen in
        # production 2026-07-20: a coordinator spawned EVERY panel with
        # use_advanced_model=true although its prompt did not ask for it --
        # the whole run silently ran on the advanced chain).
        # False = flag is ignored (with a log); default True = existing behavior.
        self.allow_advanced_model = bool(getattr(server_config, 'allow_advanced_model', True))

        # Same class of guard, one notch finer: for these agent types the
        # caller's use_advanced_model is honoured on `create` only; a
        # `continue` on them always runs the normal chain. Built for panel
        # writers whose advanced chain is the premium model: the
        # moderator's prompt legitimately asks for advanced continues
        # (synthesis, stuck), and each of those would be a premium call over
        # a 100k+ context. Empty by default = existing behaviour.
        raw_create_only = getattr(server_config, 'advanced_create_only_agents', None)
        self.advanced_create_only_agents = (
            set(raw_create_only) if isinstance(raw_create_only, (list, tuple, set)) else set()
        )
        # The mirror image: for these types use_advanced_model is ignored on
        # `create` and honoured on `continue`. Built for a panel member whose
        # first draft belongs on its normal chain, while synthesis and stuck
        # rescues should still reach the advanced one. Empty by default.
        raw_continue_only = getattr(server_config, 'advanced_continue_only_agents', None)
        self.advanced_continue_only_agents = (
            set(raw_continue_only) if isinstance(raw_continue_only, (list, tuple, set)) else set()
        )

        # Options of the inject_sub_agent_context hook (hook_config block)
        self._injector_config = _injector_options(server_config)

        # Phase-based agent filtering (affects both tool schema and create validation)
        # Config is at top-level (same as allowed_agents), not inside hook_config
        phase_config = getattr(server_config, 'phase_filtering', {}) or {}
        self.phase_filtering_enabled = phase_config.get('enabled', False)
        self.phase_variable = phase_config.get('phase_variable', 'workflow_phase')
        self.phase_agents = phase_config.get('phase_agents', {})

        # Track running sub-agent instances to prevent concurrent execution
        # Format: {sub_session_id: True}
        self._running_agents: set[str] = set()
        self._running_lock = asyncio.Lock()
        # The task that took each running slot (`_take_slot`), weakly: a leaked slot must not keep
        # its ended run's frames alive for the life of the process.
        self._slot_holders: dict[str, weakref.ref[asyncio.Task[Any]]] = {}

        # A blocking create/continue, from the moment it is marked running: instance_id -> {agent, request_id
        # (both None until the run begins), parent_session_id, cancelled, early (a cancel came before that)}.
        # `cancel` stops it through the agent's own cancellation: the run ends with its "cancelled" event and
        # saves its session like any other end. (An async job below is stopped by its task handle.)
        self._blocking_runs: dict[str, dict[str, Any]] = {}

        # Track async jobs by instance_id: {instance_id: {task, status, started_at, result, error}}
        # A finished job stays until a poll has read its ending (or a continue replaces it) -- one its caller called off
        # itself (cancel, delete) only until that ending is stored; the stored state answers after
        self._async_jobs: dict[str, dict[str, Any]] = {}
        self._async_jobs_lock = asyncio.Lock()

    def reload_config(self, server_config: Any) -> dict:
        """Hot-reload the mutable, config-derived fields from a freshly parsed
        ToolServerConfig — WITHOUT tearing down this instance or its running sub-agents.

        Called by the deliberate config-reload flow (POST /admin/reload-config,
        `agent-cli reload`). Only the plain filter/limit knobs are refreshed;
        running jobs, sessions and history are untouched. Adding a brand-new
        agent *definition* still needs a restart (the agent must be registered),
        but changing this manager's ``allowed_agents`` / limits / phase filtering
        now takes effect live.

        Returns a dict of the fields that actually changed ({} if nothing did),
        so the caller can report exactly what the reload updated.
        """
        changes: dict[str, dict] = {}

        # The hook half reads its config lazily off server_config and caches
        # it (SchemaBasedHookToolServer), so both have to point at the new one.
        # Nothing in THIS plugin reads `self.config` today -- the injector gets
        # `_injector_config`, refreshed below -- but the base class hands
        # `self.config` to every hook author as the hook's configuration, and
        # it must not be the one answer in this object that a reload missed.
        # Note that re-pointing `server_config` also refreshes what is read
        # lazily from it elsewhere (custom tool descriptions); the report below
        # lists changed FIELDS, not that.
        self.server_config = server_config
        self._hook_config = None

        def _upd(attr: str, new_value: Any) -> None:
            old_value = getattr(self, attr, None)
            if old_value != new_value:
                changes[attr] = {"old": old_value, "new": new_value}
                setattr(self, attr, new_value)

        _upd("allowed_agents", list(getattr(server_config, 'allowed_agents', ['*'])))
        _upd("blocked_agents", list(getattr(server_config, 'blocked_agents', [])))
        _upd("allow_advanced_model", bool(getattr(server_config, 'allow_advanced_model', True)))
        _upd("max_sub_agents", int(getattr(server_config, 'max_sub_agents_per_session', 10)))
        _upd("max_nesting_depth", int(getattr(server_config, 'max_nesting_depth', 5)))
        _upd("max_sub_agents_per_type", int(getattr(server_config, 'max_sub_agents_per_type', 3)))
        _upd("max_concurrent_runs", int(getattr(server_config, 'max_concurrent_runs', None) or 0))
        _upd("auto_archive_on_limit", bool(getattr(server_config, 'auto_archive_on_limit', False)))
        _upd("default_wait_timeout", int(getattr(server_config, 'default_wait_timeout', 3600)))
        _upd("info_default_limit", int(getattr(server_config, 'info_default_limit', 20)))
        _upd("info_max_limit", int(getattr(server_config, 'info_max_limit', 200)))
        _upd("info_default_max_chars", int(getattr(server_config, 'info_default_max_chars', 4000)))

        raw_create_only = getattr(server_config, 'advanced_create_only_agents', None)
        _upd("advanced_create_only_agents",
             set(raw_create_only) if isinstance(raw_create_only, (list, tuple, set)) else set())
        raw_continue_only = getattr(server_config, 'advanced_continue_only_agents', None)
        _upd("advanced_continue_only_agents",
             set(raw_continue_only) if isinstance(raw_continue_only, (list, tuple, set)) else set())

        _upd("_injector_config", _injector_options(server_config))

        phase_config = getattr(server_config, 'phase_filtering', {}) or {}
        _upd("phase_filtering_enabled", phase_config.get('enabled', False))
        _upd("phase_variable", phase_config.get('phase_variable', 'workflow_phase'))
        _upd("phase_agents", phase_config.get('phase_agents', {}))

        if changes:
            logger.info(
                "SubAgentManager '%s' config reloaded: %s",
                getattr(self, 'name', '?'), ", ".join(sorted(changes.keys())),
            )
        return changes

    def get_template_vars(self) -> dict:
        """Return template variables for schema rendering.

        Uses same filtering logic as GET /agents endpoint:
        - Check if server is an Agent instance
        - Respect _tool_public visibility flag

        This is called dynamically at runtime (not cached) to ensure
        the agent list is always up-to-date.
        """
        from agent_system.plugins.tool_adapter import plugin_tool_registry
        from agent_system.servers.agent.server import Agent

        agent_names = []
        for name in plugin_tool_registry.list_servers():
            if name.startswith('_') or name in self.blocked_agents:
                continue

            try:
                # Access plugin_servers dict directly (PluginToolRegistry has no .get() method)
                adapter = plugin_tool_registry.plugin_servers.get(name)
                if not adapter:
                    continue

                # Get the actual plugin instance from the adapter
                srv = adapter.plugin_server  # PluginToolAdapter.plugin_server is the actual server instance

                # Same logic as GET /agents endpoint
                if isinstance(srv, Agent):
                    # Check visibility flags: need either _tool_public (UI) OR _tool_visible (tool)
                    # Skip only if BOTH are explicitly False (private agents)
                    is_ui_visible = getattr(srv, '_tool_public', False)
                    is_tool_visible = getattr(srv, '_tool_visible', False)

                    if not is_ui_visible and not is_tool_visible:
                        continue  # Skip truly private agents

                    agent_names.append(name)
            except Exception as e:
                # Unexpected error - log and skip
                logger.debug(f"SubAgentManagerServer '{self.name}' skipping server '{name}': {type(e).__name__}: {e}")
                continue

        # The same check as a spawn: a glob in allowed_agents must not let an
        # agent be spawned that the model never sees listed.
        agent_names = [name for name in agent_names if self._is_agent_allowed(name)]

        return {
            'name': self.name,  # CRITICAL: Must include 'name' for {{ name }} template variable in schema.yaml
            'allowed_agents': agent_names,
            'phase_filtering_enabled': self.phase_filtering_enabled,
            'phase_variable': self.phase_variable
        }

    async def list_tools(self) -> list:
        """Override list_tools() to re-render schema dynamically.

        This ensures the agent list in the schema is always up-to-date,
        since agents are registered after this plugin is initialized, and a
        config reload changes allowed_agents / blocked_agents.

        All three caches, not only the rendered schema: the rendered tools
        (_tools_cache) and the ToolDefs built from them (_list_tools_cache)
        kept the first list for the life of the process -- measured
        2026-10-26, a reload let a newly allowed agent be spawned while the
        model was still shown the old "Available:" list.
        """
        self.clear_schema_cache()
        self._list_tools_cache = None

        # Call parent implementation (will re-render with fresh template vars)
        return await super().list_tools()

    def _extract_session_service(self, params: dict[str, Any]):
        """Extract session_service from params (_session_service or _agent._session_service).

        Args:
            params: Tool parameters with either _session_service or _agent

        Returns:
            SessionService instance

        Raises:
            RuntimeError: If session_service cannot be found
        """
        # Try direct injection first (from WebUI endpoints)
        session_service = params.get("_session_service")
        if session_service:
            return session_service

        # Try getting from agent instance (from ToolExecutionManager)
        agent = params.get("_agent")
        if agent and hasattr(agent, '_session_service'):
            return agent._session_service

        raise RuntimeError(
            "No session_service available - neither _session_service nor _agent._session_service found. "
            "This tool must be called from an agent or with explicit session_service injection."
        )

    def _get_manager(self, session_service, registry=None) -> SubAgentManager:
        """Get SubAgentManager with injected dependencies.

        Args:
            session_service: SessionService instance (injected from params["_session_service"])
            registry: ToolServerRegistry instance (injected from params["_registry"], optional for some ops)

        Returns:
            SubAgentManager instance

        Note:
            Uses injected session_service from Agent instead of creating a new one.
            This ensures all tools use the same session storage and avoids duplication.
        """
        # Use injected session_service (passed from Agent via ToolExecutionManager)
        if not session_service:
            raise RuntimeError("session_service is required but was not injected")

        # Create manager with injected dependencies
        return SubAgentManager(
            session_service,
            registry,
            self.max_nesting_depth,
            self.max_sub_agents_per_type,
            self.max_sub_agents,
            auto_archive_on_limit=self.auto_archive_on_limit,
        )

    def _extract_registry(self, params: dict[str, Any]):
        """Extract and validate registry from params.

        Args:
            params: Tool parameters with injected _agent

        Returns:
            ToolServerRegistry instance

        Raises:
            RuntimeError: If registry not found
        """
        # Extract from agent instance (new pattern - same as session_service)
        agent = params.get("_agent")
        if agent and hasattr(agent, 'registry'):
            return agent.registry

        raise RuntimeError(
            "No registry available - neither _registry nor _agent.registry found. "
            "This tool must be called from an agent."
        )

    def _infer_operation(self, params: dict[str, Any]) -> Optional[str]:
        """Best-effort, SAFE inference when the model omits ``operation`` — a
        common, turn-wasting mistake (especially forgetting it on ``continue``).

        Only the two unambiguous argument shapes are inferred; anything else
        returns None so the caller still gets the explicit "Missing operation"
        error rather than a silently wrong action:
        - ``agent_type`` present, no ``instance_id`` -> ``create`` (agent_type
          exists ONLY to spawn a new agent).
        - ``instance_id`` + a prompt (``message``/``task``), no ``agent_type`` ->
          ``continue`` (a follow-up to an existing instance; the read-only ops
          poll/wait/info/cancel/delete never carry a prompt).

        Deliberately NOT inferred (ambiguous -> explicit error): ``instance_id``
        alone (poll vs info vs cancel vs delete is unknowable), or both
        ``agent_type`` and ``instance_id`` together.
        """
        has_type = bool(params.get("agent_type"))
        has_id = bool(params.get("instance_id"))
        has_prompt = bool(params.get("message") or params.get("task"))
        if has_type and not has_id:
            return "create"
        if has_id and has_prompt and not has_type:
            return "continue"
        return None

    async def manage_sub_agent(self, params: dict[str, Any]) -> dict[str, Any]:
        """Unified handler for all sub-agent operations.

        Dispatches to operation-specific handlers based on params["operation"].
        """
        operation = params.get("operation")
        status = params.get("_status")  # Get status early for error reporting

        if not operation:
            # Safety net: the model often forgets `operation` (esp. on continue).
            # Infer it from the argument shape when unambiguous — saves the retry
            # turn — but only for the two safe cases; otherwise error as before.
            operation = self._infer_operation(params)
            if operation:
                logger.info(
                    "SubAgentManager: no 'operation' given — inferred '%s' from the arguments",
                    operation,
                )

        if not operation:
            if status:
                await status.error("Missing 'operation' parameter")
            return {"status": "error", "error": "Missing 'operation' parameter"}

        try:
            if operation == "create":
                return await self._handle_create(params)
            elif operation == "continue":
                return await self._handle_continue(params)
            elif operation == "poll":
                return await self._handle_poll(params)
            elif operation == "wait":
                return await self._handle_wait(params)
            elif operation == "wait_all":
                return await self._handle_wait_all(params)
            elif operation == "cancel":
                return await self._handle_cancel(params)
            elif operation == "list":
                return await self._handle_list(params)
            elif operation == "info":
                return await self._handle_info(params)
            elif operation == "delete":
                return await self._handle_delete(params)
            else:
                if status:
                    await status.error(f"Unknown operation: {operation}")
                return {"status": "error", "error": f"Unknown operation: {operation}"}
        except Exception as e:
            logger.exception(f"Error in manage_sub_agent ({operation}): {e}")
            if status:
                await status.error(f"Sub-agent error ({operation}): {str(e)}")
            return {"status": "error", "error": str(e)}

    # =========================================================================
    # Hook Implementation - Pre-LLM Call
    # =========================================================================

    async def on_pre_llm_call(self, context: HookContext) -> HookResult:
        """Inject sub-agent context into system prompt before LLM call.

        This hook adds information about active sub-agents to the conversation
        context, allowing the coordinator agent to be aware of its sub-agents.

        Args:
            context: Hook context with session_id and messages

        Returns:
            HookResult with modified=True if context was injected
        """
        try:
            from plugins.sub_agent_manager.hooks import SubAgentContextInjector

            # Get session_service from agent in context
            # IMPORTANT: Don't cache the injector! Each agent has its own session_service
            if not context.agent or not hasattr(context.agent, '_session_service') or not context.agent._session_service:
                agent_info = f"name={context.agent.name}" if context.agent and hasattr(context.agent, 'name') else "unknown"
                has_attr = hasattr(context.agent, '_session_service') if context.agent else False
                is_none = context.agent._session_service is None if (context.agent and has_attr) else True
                logger.warning(
                    f"[SubAgentManager] No session_service available from agent ({agent_info}, "
                    f"has_attr={has_attr}, is_none={is_none}), skipping hook"
                )
                return HookResult(success=True, modified=False, context=context)

            session_service = context.agent._session_service
            manager = self._get_manager(session_service, registry=None)  # No registry needed for hooks

            # The server entry's options, the agent's own override on top (hooks.overrides)
            hook_config = {**self._injector_config, **(context.hook_config or {})}

            # Create fresh injector for this call (each agent has different session_service)
            # Pass self.name so injector only shows sub-agents from THIS manager instance
            # Pass allowed_agents for display in the hook message
            # Pass phase_filtering config from server (top-level config, not hook_config)
            phase_filtering_config = {
                'enabled': self.phase_filtering_enabled,
                'phase_variable': self.phase_variable,
                'phase_agents': self.phase_agents
            }
            # found once, and only if a sub-agent's lock is asked about: it scans the session dirs
            user_id = functools.cache(lambda: manager._extract_user_id(context.session_id))

            async def status_of(metadata: dict[str, Any]) -> str:
                return await self._shown_status(metadata, user_id)

            injector = SubAgentContextInjector(
                manager,
                self.name,
                hook_config,
                self.allowed_agents,
                phase_filtering_config,
                status_of=status_of,
                announce_ending=self._announce_ending,
            )

            # Delegate to injector
            return await injector.inject_sub_agent_context(context)

        except Exception as e:
            logger.error(f"[SubAgentManager] Hook execution failed: {e}", exc_info=True)
            return HookResult(
                success=False,
                modified=False,
                context=context,
                metadata={"error": str(e)}
            )
