"""Access, phase-filtering, role-gate, and advanced-model policy mixin for SubAgentManagerServer."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, List, NamedTuple, Optional

from agent_system.auth.agent_access import agent_allowed, manager_lists
from agent_system.llm.model_tiers import ADVANCED, MODEL_TIERS, NORMAL, own_tier
from agent_system.utils.params import as_bool, name_list
from plugins.sub_agent_manager.manager import CallerMistake

if TYPE_CHECKING:
    from .server import SubAgentManagerServer

logger = logging.getLogger(__name__)


class Guards(NamedTuple):
    """What limits the caller's spawns, as the constructor and a reload read it."""

    allowed_agents: list[str]
    blocked_agents: list[str]
    allow_advanced_model: bool
    advanced_create_only_agents: set[str]
    advanced_continue_only_agents: set[str]
    phase_agents: dict[str, list[str]]

    @classmethod
    def read(cls, server_config: Any) -> Guards:
        """Raises ValueError for a list with an entry that is no name."""
        def names(key: str) -> set[str]:
            return set(name_list(getattr(server_config, key, None), key))

        phases = (getattr(server_config, "phase_filtering", None) or {}).get("phase_agents") or {}

        # Without the key the caller may ask; what is there and no clear yes, an unset ${VAR} too, is a no.
        return cls(*manager_lists(server_config), as_bool(getattr(server_config, "allow_advanced_model", True)),
                   names("advanced_create_only_agents"), names("advanced_continue_only_agents"),
                   {phase: name_list(agents, f"phase_agents.{phase}") for phase, agents in phases.items()})


class AgentPolicy:
    """Agent allow/block globs, workflow phase filtering, role gate, and advanced-model guards."""

    @staticmethod
    def _asked_tier(params: dict[str, Any]) -> Optional[str]:
        """The model tier the caller asks for (llm/model_tiers.py), None for the agent's own: ``model_tier``,
        else ``use_advanced_model`` as the advanced one."""
        tier = str(params.get("model_tier") or "").strip().lower() or (
            ADVANCED if as_bool(params.get("use_advanced_model"), False) else None)
        if tier is not None and tier not in MODEL_TIERS:
            raise CallerMistake(f"model_tier must be one of {', '.join(MODEL_TIERS)}, not '{tier}'.")
        return tier

    def _granted_tier(self: SubAgentManagerServer, tier: Optional[str], agent_type: str, agent: Any, *,
                      create: bool) -> Optional[str]:
        """*tier* -- or normal where the run would be an advanced one, asked for or the agent's own, and a guard
        of this instance refuses it: the normal tier, not the agent's own, which may be the cheap one."""
        if (tier or own_tier(getattr(agent, "agent_config", None))) != ADVANCED:
            return tier
        guard = self._create_use_advanced if create else self._continue_use_advanced
        granted = self._effective_use_advanced({"use_advanced_model": True}) and guard(agent_type, True)
        return tier if granted else NORMAL

    def _effective_use_advanced(self: SubAgentManagerServer, params: dict[str, Any]) -> bool:
        """Check the caller's requested ``use_advanced_model`` against the
        instance guard ``allow_advanced_model``. Suppression is logged (no
        silent override) -- the sub-agent then runs on its normal profile
        chain."""
        requested = as_bool(params.get("use_advanced_model"), False)
        if requested and not self.allow_advanced_model:
            logger.info(
                "[%s] use_advanced_model requested but suppressed by config "
                "(allow_advanced_model=false) -- default profile.",
                self.name,
            )
            return False
        return requested

    def _continue_use_advanced(self: SubAgentManagerServer, agent_type: str, requested: bool) -> bool:
        """Second half of the guard, applied on `continue` once the instance's
        agent type is known: types listed in ``advanced_create_only_agents``
        get the advanced chain on their first call only. Suppression is
        logged, never silent."""
        if requested and agent_type in self.advanced_create_only_agents:
            logger.info(
                "[%s] use_advanced_model on continue of '%s' suppressed "
                "(advanced_create_only_agents) — normal chain.",
                self.name, agent_type,
            )
            return False
        return requested

    def _create_use_advanced(self: SubAgentManagerServer, agent_type: str, requested: bool) -> bool:
        """The guard on `create`: types listed in ``advanced_continue_only_agents``
        spawn on their normal chain. Suppression is logged, never silent."""
        if requested and agent_type in self.advanced_continue_only_agents:
            logger.info(
                "[%s] use_advanced_model on create of '%s' suppressed "
                "(advanced_continue_only_agents) — normal chain.",
                self.name, agent_type,
            )
            return False
        return requested

    @staticmethod
    def _settle_caller(params: dict[str, Any]) -> Optional[str]:
        """The user the calling run belongs to, as the framework names it -- and, when
        known, made the one everything of this call uses.

        The registered owner of the calling run's request id first (Agent._run_denial
        asks it first too), else the injected ``_user_id``; None when neither is
        there. NOT ``_extract_user_id``: without ``_user_id`` it walks every user's
        session folder and takes the first that holds the parent's session file --
        "anonymous" for a parent not saved yet -- and callers without ``_user_id``
        exist (repair pipelines, AgentCaller with no user).

        A known caller is written into ``params["_user_id"]``: ``_extract_user_id``
        answers from there first, so the sub-session's metadata, the request the
        sub-run is registered under (_prepare_agent), and where the sub-session and
        a parent not saved yet are stored all name the user the role gate judged.
        Left alone when nobody is known: an ungated agent runs as it always did.
        """
        from agent_system.core.request_context import get_request_user

        request_id = params.get("_request_id")
        injected = params.get("_user_id")
        who = ((get_request_user(str(request_id), default=None) if request_id else None)
               or (injected.strip() if isinstance(injected, str) and injected.strip() else None))
        if who:
            params["_user_id"] = who
        return who

    def _role_gate_refusal(self: SubAgentManagerServer, registry: Any, agent_name: str,
                           who: Optional[str]) -> Optional[str]:
        """Why *who* -- the calling run's user (_settle_caller) -- may not run
        *agent_name* under its role gate (metadata.min_role), or None.

        Asked here so the model gets the refusal as this tool's error, before a
        sub-session exists for a run that could never happen; the sub-run's own
        backstop (Agent._run_denial) asks again. Not the same fallbacks: this one
        knows only the owner and ``_user_id`` and refuses when neither names
        anybody, where the backstop goes on to the session's stored user and
        then "anonymous".
        """
        from agent_system.auth.agent_access import agent_min_role, agent_run_denial

        min_role = agent_min_role(registry, agent_name)
        if min_role is None:
            return None
        reason = agent_run_denial(min_role, who, getattr(self.system_config, "auth", None))
        if reason is None:
            return None
        caller = f"'{who}'" if who else "an unidentified caller"
        logger.info("Sub-agent '%s' refused to %s: %s", agent_name, caller, reason)
        return f"Agent '{agent_name}' may not be run by {caller}: {reason}"

    def _is_agent_allowed(self: SubAgentManagerServer, agent_name: str) -> bool:
        """Check if agent is allowed by this manager instance (ignoring phase filtering).

        Args:
            agent_name: Agent instance name (e.g., 'coding_agent', 'meta_agent')

        Returns:
            True if agent is allowed, False otherwise
        """
        return agent_allowed(agent_name, self.allowed_agents, self.blocked_agents)

    def _get_current_phase(self: SubAgentManagerServer, params: dict[str, Any]) -> Optional[str]:
        """Get current workflow phase from session template vars or agent config default.

        Args:
            params: Tool parameters with _agent reference

        Returns:
            Current phase value (from session vars or agent config default) or None
        """
        if not self.phase_filtering_enabled:
            return None

        try:
            agent = params.get("_agent")
            session_id = params.get("_session_id")
            if agent and session_id and hasattr(agent, '_session_tracker'):
                # First try session-scoped template vars (set via set_context)
                session_vars = agent._session_tracker.get_session_template_vars(session_id)
                phase = session_vars.get(self.phase_variable)
                if phase:
                    return phase

            # Fallback to agent config default (e.g., workflow_phase: "planning" in yaml)
            if agent and hasattr(agent, 'agent_config') and agent.agent_config:
                if hasattr(agent.agent_config, 'template_vars') and agent.agent_config.template_vars:
                    default_phase = agent.agent_config.template_vars.get(self.phase_variable)
                    if default_phase:
                        logger.debug(f"Using default phase from agent_config: {default_phase}")
                        return default_phase
        except Exception as e:
            logger.debug(f"Could not get phase from session vars: {e}")

        return None

    def _get_phase_allowed_agents(self: SubAgentManagerServer, params: dict[str, Any]) -> Optional[List[str]]:
        """Get list of allowed agents for the current workflow phase.

        Args:
            params: Tool parameters with _agent reference

        Returns:
            List of allowed agents for current phase, or None if no phase filtering
        """
        if not self.phase_filtering_enabled:
            return None

        current_phase = self._get_current_phase(params)
        if not current_phase:
            return None

        phase_agents = self.phase_agents.get(current_phase)
        if phase_agents:
            logger.debug(f"Phase '{current_phase}' allows agents: {phase_agents}")
            return phase_agents

        # Check for default/fallback
        default_agents = self.phase_agents.get("_default")
        if default_agents is not None:
            if not default_agents:  # Empty list = all allowed_agents
                return None  # Return None to use all allowed_agents
            return default_agents

        return None

    def _is_agent_allowed_for_phase(self: SubAgentManagerServer, agent_name: str,
                                    phase_allowed: Optional[List[str]]) -> bool:
        """Check if agent is allowed considering both base allowed_agents and phase filtering.

        Args:
            agent_name: Agent instance name
            phase_allowed: List of agents allowed for current phase, or None

        Returns:
            True if agent is allowed
        """
        # First check base allowed_agents
        if not self._is_agent_allowed(agent_name):
            return False

        # If no phase filtering active, base check is sufficient
        if phase_allowed is None:
            return True

        # Phase filtering active - check if agent in phase list
        return agent_name in phase_allowed
