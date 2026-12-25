"""The agent: an LLM in a loop with its tools, and itself a tool for other agents.

Built from one mixin per responsibility (mixins/; docs/_arch_agent_architecture.md lists them). Here are the
constructor, the config reload, the ToolServer interface (what the agent offers to others) and the names callers import
from this module.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ...services.session_service import SessionService

from ...config.models import AgentSystemConfig, ToolServerConfig
from ...tools.base import ToolServerRegistry, ToolServer, tool_defs_from_openai
from ...utils.id import short_id

from ...llm.models import LLMClient
from .components.tool_integration import ToolIntegrationManager
from .components.tool_execution import ToolExecutionManager
from .components.session_tracking import SessionTracker
from .components.request_manager import AgentRequestManager
from .mixins.access import AccessMixin
from .mixins.live_state import LiveStateMixin
from .mixins.llm_loop import LLMLoopMixin
from .mixins.llm_selection import LLMSelectionMixin
from .mixins.persistence import PersistenceMixin
from .mixins.prompts import PromptsMixin
from .mixins.run import RunMixin
from .mixins.run_phases import RunPhasesMixin
from .mixins.tool_session import ToolSessionMixin, tool_session_id
from .mixins.usable_tools import UsableToolsMixin
from .result_utils import collect_outcome

# The module-level API callers import from here. Each name lives with the code that uses it.
from .refusals import (  # noqa: F401 - re-exported: the error_types of the refusals
    AGENT_ROLE_GATE,
    FOREIGN_SESSION,
    RECURSIVE_CALL,
    REFUSED_BEFORE_THE_RUN,
    SESSION_LOCKED,
    TOOL_SESSION_UNAVAILABLE,
    refused_before_the_run,
)
from .mixins.tool_session import TOOL_SESSION_ID_MAX  # noqa: F401 - re-exported
from .mixins.run_phases import ConversationContext  # noqa: F401 - re-exported
from .mixins.llm_loop.fallback import FORMAT_NOTE  # noqa: F401 - re-exported
from .mixins.llm_loop.llm_call import _name_the_model  # noqa: F401 - re-exported
from .mixins.llm_loop.step import _instruction_head  # noqa: F401 - re-exported
from ...llm.structured_output import (  # noqa: F401 - re-exported: the error_types of a structured run
    STRUCTURED_OUTPUT_INVALID,
    STRUCTURED_OUTPUT_UNSUPPORTED,
)


logger = logging.getLogger(__name__)


def _plain(value: Any) -> bool:
    """Whether a config value goes into a reload report as is: a scalar, a short text, a list of names."""
    if value is None or isinstance(value, (bool, int, float)):
        return True
    if isinstance(value, str):
        return len(value) <= 120
    return isinstance(value, list) and len(value) <= 12 and all(isinstance(v, str) and len(v) <= 80 for v in value)


class Agent(
    RunMixin,
    RunPhasesMixin,
    LLMLoopMixin,
    LLMSelectionMixin,
    PromptsMixin,
    UsableToolsMixin,
    LiveStateMixin,
    PersistenceMixin,
    ToolSessionMixin,
    AccessMixin,
    ToolServer,
):
    """An agent, and a tool server whose one tool is the agent.

    Two listings, easily confused: ``list_tools()`` is what it offers to others, ``list_usable_tools()`` what it may
    call itself (docs/agent_tool_interface_guide.md).
    """

    def __init__(self, name: str, system_config: AgentSystemConfig, server_config: ToolServerConfig,
                 registry: ToolServerRegistry | None = None,
                 llm: LLMClient | None = None, llm_factory: Any = None,
                 session_service: "SessionService | None" = None) -> None:
        """*registry* and ``server_config.agent_config`` are required. *llm* and *llm_factory* take the place of the
        client of the agent's profile (tests). Without *session_service* no session is saved."""
        super().__init__(name, system_config, server_config)

        if not server_config.agent_config:
            raise ValueError(f"Agent '{name}' requires agent_config in ToolServerConfig")
        self.agent_config = server_config.agent_config

        if registry is None:
            raise ValueError(f"Agent '{name}' requires ToolServerRegistry instance")
        self.registry = registry

        self._session_service: "SessionService | None" = session_service

        # Whether GET /agents lists it, and whether other agents are offered it as a tool. For an agent a plugin
        # builds, metadata.visibility decides (runtime.py).
        self._tool_public = False
        self._tool_visible = False

        # Role gate, from this instance's merged config: the direct `type: agent`
        # gets no Runtime post-processing (apply_to), so the agent reads it itself.
        self.min_role = self._declared_min_role(server_config)

        # A client injected here or assigned later (``agent.llm = x``) is pinned and never rebuilt. Otherwise ``llm``
        # is the client of the agent's own profile, and follows a config reload (see the property).
        self._llm_pinned = False
        self._llm_pin: LLMClient | None = None
        self._llm_shown: LLMClient | None = None
        self._llm_error: Exception | None = None
        # Every client this agent builds -- its own, the fallbacks, the advanced
        # profile -- kept by what it is built from (llm/factory.py ProfileClients).
        from ...llm.factory import ProfileClients
        self._clients = ProfileClients(on_build=self._wire_client, on_error=self._llm_build_failed)
        if llm is not None:
            self.llm = llm
        elif llm_factory is not None:
            try:
                self.llm = llm_factory.create()
            except Exception as e:
                logger.warning("LLM factory creation failed: %s", e)
                self.llm = None

        self.llm_profile_info = None

        # The fallback clients a run walked to, by profile; a reload empties it. Which LLMs are blocked is not kept
        # here: a block holds for every agent (llm/model_health.py).
        self._fallback_clients: Dict[str, LLMClient] = {}
        # The client answering each session's running step (fallback, escalation
        # or override included); cleared when the request ends.
        self._step_llms: Dict[str, LLMClient] = {}

        if self._llm_pinned and self.llm is not None and self.agent_config and system_config.llm_system:
            try:
                llm_kwargs = {
                    "profile_name": self.agent_config.llm_profile,
                    "provider": getattr(self.llm, "provider", "external"),
                    "model": getattr(self.llm, "model", "external-model")
                }
                self.llm_profile_info = self._extract_profile_info(system_config, name, llm_kwargs)
            except Exception as e:
                logger.debug(f"Could not extract profile info for external LLM: {e}")

        # The number in the ids of the tool calls' own requests
        self._internal_tool_counter = 0
        self._internal_tool_counter_lock = asyncio.Lock()

        # Session presence: request id -> the session it holds (_presence_step)
        self._presence_holds: dict[str, tuple] = {}

        self._list_tools_cache: list | None = None

        # The live messages and tools, by session: the agent serves many sessions at once, and with one shared
        # attribute a compaction tool of session A would write the conversation of session B into A. Bounded: the
        # session written least recently goes first (_touch_live_state); an entry goes with the session's last run
        # and job (_release_live_state) or with the session (_drop_live_state).
        self._live_state_by_session: dict[str, dict[str, Any]] = {}
        self._live_state_max_sessions: int = 200
        # The schemas of the most recent request, for a session that is not tracked
        # (get_run_tool_schemas) and for readers not yet on get_live_tools_schema.
        # NOT session-correct.
        self._current_tools_schema: List[Dict[str, Any]] = []
        self._current_held_back_schemas: List[Dict[str, Any]] = []

        self._request_manager = AgentRequestManager(self.name)
        # Both work on one map of the active requests
        self._session_tracker = SessionTracker(self._request_manager._active_requests)
        self._session_tracker.on_discard = self._drop_live_state
        self._session_tracker.agent_name = self.name  # the parent_agent of the sessions its tool calls run on
        # session id -> [the lock one opening of that tool session holds, how many hold or wait] (_opening_of)
        self._tool_session_openings: dict[str, list[Any]] = {}
        self._tool_integration_manager = ToolIntegrationManager(self.system_config, self.agent_config)

        from .components.hook_integration import HookIntegrationManager
        self._hook_manager = HookIntegrationManager(self)

        self._tool_execution_manager = ToolExecutionManager(
            self.registry,
            self,
            hook_manager=self._hook_manager,
        )

        # Wire LLM-client-level hooks (pre_llm_request / post_llm_response): an
        # injected client here, a built one in _wire_client. Built now, not on
        # the first run -- a profile that does not build is warned about at start.
        if self._llm_pinned:
            if self.llm is not None:
                self._wire_client(self.llm)
        else:
            self.llm  # builds it

        self._derive_from_config()

    def _derive_from_config(self) -> None:
        """What the agent reads once from its config into objects of its own -- at start and after a reload.

        Of the two loop detections only the settings: a run makes its own tool-call detector, an LLM call its own
        for the thinking, so that nothing passes from one to another.
        """
        self.timeouts = self.agent_config.timeouts if self.agent_config else None
        reasoning_config = self.agent_config.reasoning_loop if self.agent_config else None
        self._reasoning_loop_config = {
            "enabled": reasoning_config.enabled if reasoning_config else True,
            "repetition_threshold": (reasoning_config.repetition_threshold
                                     if reasoning_config else 0.5),
        }

        loop_config = self.agent_config.loop_detection if self.agent_config else None
        if loop_config and loop_config.enabled:
            self._loop_detection_config = {
                "history_size": loop_config.history_size,
                "exact_match_threshold": loop_config.exact_match_threshold,
                "sequence_threshold": loop_config.sequence_threshold,
                "block_after_threshold": loop_config.block_after_threshold,
            }
        else:
            self._loop_detection_config = {"enabled": False}
            if loop_config and not loop_config.enabled:
                logger.debug(f"[{self.name}] Loop detection disabled via config")

        self._hook_manager._hooks_config = getattr(self.agent_config, "hooks", None)

    @property
    def llm(self) -> LLMClient | None:
        """The client of the agent's own profile: pinned if one was injected or assigned, else the one
        ``self._clients`` holds for the profile as the agent's config resolves it now. After a reload that
        changed the model, the first access builds the new client once; a run that started before keeps the
        one it took (``active_llm``, llm_loop/loop.py). None when the profile does not build."""
        if self._llm_pinned:
            return self._llm_pin
        cfg = self.agent_config
        clients = getattr(self, "_clients", None)
        if cfg is None or clients is None:
            return None
        from ...llm.factory import agent_params_for_profile
        profile = cfg.default_llm_profile
        client = clients.get(self.system_config, profile, agent_params_for_profile(cfg, profile))
        if client is not self._llm_shown:
            self._llm_shown = client
            self.llm_profile_info = self._own_profile_info() if client is not None else None
        return client

    @llm.setter
    def llm(self, client: LLMClient | None) -> None:
        self._llm_pinned = True
        self._llm_pin = client

    def _own_profile_info(self) -> str | None:
        """``profile:provider/model`` of the agent's own profile, for the status line."""
        try:
            from ...llm.factory import resolve_llm_config_for_agent
            resolved = resolve_llm_config_for_agent(self.system_config, self.agent_config)
            return self._extract_profile_info(self.system_config, self.name, {
                "profile_name": resolved.profile_name,
                "provider": resolved.spec.provider,
                "model": resolved.spec.model,
            })
        except Exception as e:
            logger.debug("[%s] no profile info: %s", self.name, e)
            return None

    def _wire_client(self, client: Any) -> None:
        """What every client of this agent gets: its OpenRouter app identity (a unique HTTP-Referer per agent)
        and the LLM-level hooks (pre_llm_request / post_llm_response), so debugger and cost tracking see every
        call -- own, fallback and escalation alike."""
        if hasattr(client, "set_app_title"):
            client.set_app_title(self.name)
        if getattr(self, "_hook_manager", None) is not None:
            self._hook_manager.wire_llm_hooks(client)

    def _llm_build_failed(self, profile: str, error: Exception) -> None:
        self._llm_error = error
        # No API key is normal in a test or development setup: no warning.
        msg = str(error)
        if isinstance(error, ValueError) and msg in (
                "OPENAI_API_KEY is required when provider=openai",
                "OPENAI_API_KEY is required when provider=openai_httpx"):
            logger.debug("Agent '%s': LLM %s not initialized (no API key): %s", self.name, profile, msg)
        else:
            logger.warning("Agent '%s': LLM %s initialization failed: %s", self.name, profile, msg)

    #: The keys of an entry besides agent_config (which a reload takes whole) that a reload applies to a running
    #: agent -- read from server_config, applied by its declaration (Runtime.apply_to). ``type`` and a plugin
    #: type's own settings need a restart.
    RELOADED_ENTRY_KEYS = ("description", "metadata", "self_tool_descriptions")

    def reload_config(self, server_config: Any, system_config: Any = None) -> dict:
        """Take over a fresh config: the agent's whole agent_config, the system config and its own entry.

        Called by the config reload (POST /admin/reload-config, ``agent-cli reload``) with the merged entry of this
        server and the freshly loaded system config.

        - The new primary client is built before anything changes: a profile that does not build raises, and the agent
          keeps running as it was -- unless it had no working client to keep, then it takes the rest of its config.
        - The fields of the fresh agent_config are copied onto the agent's own object, because the tool integration
          and discovery hold the same one.
        - A run in flight keeps its primary client, the list of tools its model sees and ``max_steps``. Its prompt and
          fallback chain follow with the next step, and a tool call is judged by the new ``tools`` lists at once.
        - The role gate (``metadata.min_role``) holds from the next run on. Not for the wake check, which reads the
          config of the process.

        Returns the fields that changed ({} if none): scalars as {old, new}, anything bigger as
        {"changed": True}; ``llm`` ({old, new} as ``profile:provider/model``) when the agent's own client is
        another one now -- also when only llm.yaml changed, which no field of the entry shows.
        """
        changes: dict[str, dict] = {}
        new_agent_cfg = getattr(server_config, "agent_config", None)
        fresh_system = system_config if system_config is not None else self.system_config
        # The client before, to report a model changed in llm.yaml: the agent's own entry is the same then.
        running_llm, running_info = self._llm_shown, self.llm_profile_info

        if new_agent_cfg is not None and self.agent_config is not None and not self._llm_pinned:
            from ...llm.factory import agent_params_for_profile
            profile = new_agent_cfg.default_llm_profile
            built = self._clients.get(fresh_system, profile, agent_params_for_profile(new_agent_cfg, profile))
            # Only a working agent is protected: one whose own profile never built (it runs on overrides,
            # or a key is missing) still takes the rest of its config.
            if built is None and running_llm is not None:
                raise ValueError(f"LLM profile {profile!r} does not build ({self._llm_error}); "
                                 f"the agent keeps its running config")

        new_min_role = self._declared_min_role(server_config)
        if new_min_role != self.min_role:
            changes["min_role"] = {"old": self.min_role, "new": new_min_role}
            self.min_role = new_min_role

        if system_config is not None and system_config is not self.system_config:
            self.system_config = system_config
            self._tool_integration_manager.system_config = system_config
        for key in self.RELOADED_ENTRY_KEYS:
            old_value, new_value = getattr(self.server_config, key, None), getattr(server_config, key, None)
            if old_value != new_value:
                changes[key] = ({"old": old_value, "new": new_value} if _plain(old_value) and _plain(new_value)
                                else {"changed": True})
        self.server_config = server_config
        # What this agent offers as a tool (description, llm_profile enum of basic_agent) is cached.
        self._list_tools_cache = None
        clear = getattr(self, "clear_schema_cache", None)
        if callable(clear):
            clear()

        if new_agent_cfg is None or self.agent_config is None:
            if changes:
                logger.info("[%s] config reload applied: %s", self.name, changes)
            return changes

        for field in type(new_agent_cfg).model_fields:
            new_value = getattr(new_agent_cfg, field)
            old_value = getattr(self.agent_config, field, None)
            if old_value == new_value:
                continue
            setattr(self.agent_config, field, new_value)
            changes[field] = ({"old": old_value, "new": new_value} if _plain(old_value) and _plain(new_value)
                              else {"changed": True})

        self._derive_from_config()
        self._fallback_clients.clear()
        self._escalation_llm_cached = None
        if not self._llm_pinned and self.llm is not running_llm:
            changes["llm"] = {"old": running_info, "new": self.llm_profile_info}
        if changes:
            logger.info("[%s] config reload applied: %s", self.name, sorted(changes))
        return changes

    @property
    def description(self) -> str:
        """The entry's description, else a line with the agent's name."""
        if hasattr(self, 'server_config') and self.server_config:
            desc = getattr(self.server_config, 'description', None)
            if desc:
                return desc
        return f"Agent: {self.name}"

    async def call(self, tool: str, params: dict[str, Any]) -> Any:
        """Run the task in *params* (``task``, ``query`` or ``prompt``) on a session of this agent's own below the
        caller's, and answer with its result. An agent is one tool: *tool* is not looked at.
        """
        task = params.get("task") or params.get("query") or params.get("prompt")
        if not task:
            return {
                "status": "error",
                "error": "Missing required parameter: 'task', 'query', or 'prompt'"
            }

        # Only the injected ``_session_id``: a plain ``session_id`` comes from the model, which could name another
        # user's session and go on in it with that user's history and approvals.
        request_id = params.get("request_id") or params.get("_request_id")
        caller_session_id = params.get("_session_id")
        session_id = tool_session_id(caller_session_id, self.name) if caller_session_id else None

        # A call with a ``_user_id`` but no request that names a user (a plugin command) runs under an id registered
        # for that user. Without it the run and its session would be nobody's, and the user's next call on the session
        # would be refused as somebody else's.
        own_request_id = self._request_for_injected_user(request_id, params.get("_user_id"))
        if own_request_id:
            request_id = own_request_id

        try:
            # The role gate and the session's user, asked before the session is opened for the call.
            refusal = self._refusal_event(request_id, session_id)
            if refusal:
                return {"status": "error", "agent": self.name, "task": task, "error": refusal["message"],
                        "error_type": refusal["error_type"]}
            session_id, opening_refusal = await self.tool_session(params, request_id)
            if opening_refusal:
                return {"status": "error", "agent": self.name, "task": task, **opening_refusal}

            logger.info("Agent %s executing task: %s", self.name, task[:100])
            outcome = await collect_outcome(self, str(task), request_id=request_id, session_id=session_id)
            # A run without an answer is no success: the calling model would build on work that was never done.
            ending = outcome.failure() or {
                "status": "success", "result": outcome.as_result(str(task)), "summary": outcome.answer}
            return {**ending, "agent": self.name, "task": task}

        except Exception as e:
            logger.error("Agent %s failed to execute task: %s", self.name, e)
            return {
                "status": "error",
                "agent": self.name,
                "task": task,
                "error": str(e)
            }
        finally:
            if own_request_id:
                from ...core.request_context import release_request_user_tree
                release_request_user_tree(own_request_id)

    @staticmethod
    def _request_for_injected_user(request_id: Optional[str], injected_user: Any) -> Optional[str]:
        """A request id registered for *injected_user*, or None when none is needed.

        None where the call's request id already names a user (the owner wins) or
        no user is injected. Otherwise an id of its own: derived from the caller's
        (so cancel and status stay under its prefix) or new, registered for the
        user -- the framework's injected ``_user_id``, which a model cannot set
        (tool execution strips ``_*`` keys from its arguments).
        """
        from ...core.request_context import get_request_user, register_request_user

        if not isinstance(injected_user, str) or not injected_user.strip():
            return None
        if request_id and get_request_user(str(request_id), default=None) is not None:
            return None
        own = f"{request_id}_{short_id(6)}" if request_id else short_id()
        register_request_user(own, injected_user.strip())
        return own

    def get_schema(self) -> dict[str, Any]:
        """The function schema of the agent as a tool."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task": {
                            "type": "string",
                            "description": "The task/query/prompt to execute"
                        }
                    },
                    "required": ["task"],
                },
            },
        }

    async def list_tools(self) -> List:
        """What this agent offers to others: one tool, itself. What it may call is ``list_usable_tools()``."""
        if self._list_tools_cache is None:
            self._list_tools_cache = tool_defs_from_openai([self.get_schema()])
        return self._list_tools_cache

    async def call_tool(self, tool_name: str, params: Dict[str, Any]) -> Any:
        """Call a tool by its full name, outside the run loop. For code: ``tools.allowed`` is not asked. A call the
        run's tool bindings refuse answers with the refusal and is not run.
        """
        from .components.tool_execution import ToolDispatchError

        try:
            params = await self.held_to_run_bindings(tool_name, self._resolve_flat_tool_name(tool_name)[1], params,
                                                     params.get("_session_id"))
        except ToolDispatchError as refused:
            return {"status": "error", "error": str(refused), "error_type": "tool_bindings"}
        return await self._tool_execution_manager._invoke_tool(tool_name, params)
