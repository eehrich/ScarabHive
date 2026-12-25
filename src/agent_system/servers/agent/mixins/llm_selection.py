"""The LLM clients a run switches to, and the per-request guards that decide a switch.

The clients besides the agent's own, built and kept here: the model of the run's tier, the caller's
profile (inherit_parent_llm), the advanced profile of stuck escalation, the fallback profiles. The
client answering a session's running step (llm_for_session). And the guards a run builds per request:
the stuck escalator and the tool-call loop detector. When to switch is the step loop's (llm_loop/).
"""
from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Optional

from ....llm.model_tiers import tier_profiles
from ....llm.models import ChatMessage, LLMClient
from ..components.tool_execution import tool_result_is_error
from ..loop_detection import ToolCallLoopDetector
from ..escalation import StuckEscalator

if TYPE_CHECKING:
    from ..server import Agent

logger = logging.getLogger(__name__)


class LLMSelectionMixin:
    """Escalation, fallback and caller clients, and the per-request guards (see the module docstring).

    Relies on Agent.__init__ for ``name``, ``system_config``, ``agent_config``, ``llm``,
    ``_hook_manager``, ``_loop_detection_config``, ``_fallback_clients`` and ``_step_llms``;
    ``_escalation_llm_cached`` is set here, on first use.
    """

    def _create_loop_detector(self: Agent) -> ToolCallLoopDetector:
        """A loop detector for one request: a shared one would mix the calls of concurrent runs."""
        return ToolCallLoopDetector(**self._loop_detection_config)

    def _switches_model(self: Agent, llm_override: Optional[LLMClient]) -> bool:
        """Whether *llm_override* takes the run off the agent's own models -- then stuck escalation stays off.
        A profile of its own chain is one it runs on anyway: its primary with params only (--llm-params, a
        machine call's llm_params), or a cheaper member a machine call picks (llm_profile). Its advanced
        profile, a foreign one (--llm) or a client that does not say which count as a switch."""
        if llm_override is None:
            return False
        cfg = self.agent_config
        chain = (cfg.llm_profile if isinstance(cfg.llm_profile, list) else [cfg.llm_profile]) if cfg else []
        profile = getattr(llm_override, "profile_name", None)
        return profile is None or profile not in chain or profile == cfg.advanced_llm_profile

    def _create_stuck_escalator(self: Agent, *, already_advanced: bool) -> StuckEscalator:
        """A stuck escalator for one request (window and budget must not leak across runs of the shared agent).
        A no-op when the config flag is off, there is no advanced profile, or the run is on it already."""
        cfg = self.agent_config
        # advanced == default builds no different client (_get_escalation_llm): nothing to escalate to.
        has_advanced = bool(
            cfg and cfg.advanced_llm_profile
            and cfg.advanced_llm_profile != cfg.default_llm_profile)
        enabled = bool(
            cfg and getattr(cfg, "auto_escalate_on_stuck", False)
            and has_advanced and not already_advanced)
        return StuckEscalator(
            enabled=enabled,
            rounds=int(getattr(cfg, "escalate_rounds", 2)) if cfg else 0,
            max_calls=int(getattr(cfg, "escalate_max_calls", 6)) if cfg else 0,
        )

    @staticmethod
    def _tool_message_is_error(message: "ChatMessage") -> bool:
        """Whether a tool-result message reports a failure (``tool_result_is_error``);
        content that is no JSON object reports none."""
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content:
            return False
        try:
            data = json.loads(content)
        except (ValueError, TypeError):
            return False
        return tool_result_is_error(data)

    def llm_for_session(self: Agent, session_id: Optional[str]) -> Optional[LLMClient]:
        """The client answering the session's running step, else the agent's own.

        For tools that size the context themselves: agent.llm is the configured
        model, not the fallback, escalation or override that answers.
        """
        return self._step_llms.get(session_id) if session_id in self._step_llms else self.llm

    def _get_escalation_llm(self: Agent) -> Optional[LLMClient]:
        """The client of the advanced profile (the last, most capable, of llm_profile) for auto-escalation, built
        once; None if it cannot be built.

        A failure is held by self._clients until the config changes or a reload runs: same config, same
        failure."""
        cached = getattr(self, "_escalation_llm_cached", None)
        if cached is not None:
            return cached
        advanced_profile = self.agent_config.advanced_llm_profile if self.agent_config else None
        if not advanced_profile or advanced_profile == self.agent_config.default_llm_profile:
            return None
        # Built like an override of the profile, with the agent's own params for it. A reload empties the cache.
        from ....llm.factory import agent_params_for_profile
        client = self._clients.get(self.system_config, advanced_profile,
                                   agent_params_for_profile(self.agent_config, advanced_profile))
        if client is not None:
            logger.info("[%s] escalation (advanced) LLM: %s", self.name, advanced_profile)
            self._escalation_llm_cached = client
        return client

    def _llm_for_tier(self: Agent, tier: str, tiers: dict) -> Optional[tuple[LLMClient, str]]:
        """(client, profile info) for a run on *tier*, else None: the agent's own client.

        The first of model_tiers.tier_profiles that can be built; one that cannot leaves the run to the next,
        with an error logged. It is an override like any other: the agent's own llm_params for the profile
        apply, its own chain is the fallback.
        """
        if self.agent_config is None:
            return None
        from ....llm.factory import override_for_profile

        for profile, params, note in tier_profiles(self.agent_config, tier, tiers):
            try:
                client, label = override_for_profile(self.system_config, self.agent_config, profile, params or None)
            except Exception as e:
                logger.error("[%s] cannot run the %s tier on LLM profile %r: %s", self.name, tier, profile, e)
                continue
            logger.info("[%s] %s tier runs on %s%s", self.name, tier, label, note)
            return client, label + note
        return None

    def _llm_from_caller(self: Agent) -> Optional[tuple[LLMClient, str]]:
        """(client, profile info) for a run on the caller's LLM, else None.

        Only for an agent that asks for it (agent_config.inherit_parent_llm) and only when the calling run was
        switched to a profile (llm/caller_llm.py). Built like any override. A profile this config does not know
        leaves the agent on its own chain, with a warning: a caller on a model the sub-agent cannot run must not
        cost the call.
        """
        if not (self.agent_config and self.agent_config.inherit_parent_llm):
            return None
        from ....llm.caller_llm import caller_llm_profile
        profile = caller_llm_profile()
        if not profile:
            return None
        try:
            from ....llm.factory import override_for_profile
            client, label = override_for_profile(self.system_config, self.agent_config, profile)
        except Exception as e:
            logger.warning("[%s] cannot run on the caller's LLM profile %r, runs its own: %s",
                           self.name, profile, e)
            return None
        logger.info("[%s] runs on the caller's LLM profile %s", self.name, profile)
        return client, f"{label} (from caller)"

    def _profile_to_hand_down(self: Agent, llm_override: Optional[LLMClient]) -> Optional[str]:
        """The profile this run hands to the sub-agents its tools start: the one it was switched to, else None.

        An override on the agent's own primary profile (--llm-params alone) switched nothing -- unless the run
        followed its caller onto it: that switch came from above and goes on down.
        """
        from ....llm.caller_llm import caller_llm_profile
        profile = getattr(llm_override, "profile_name", None)
        if (profile and self.agent_config and profile == self.agent_config.default_llm_profile
                and profile != caller_llm_profile()):
            return None
        return profile

    def _extract_profile_info(self: Agent, config, agent_name: str, llm_kwargs: dict) -> str:
        """``profile:provider/model`` for status display, without the profile where none is known."""
        model = llm_kwargs.get("model", "unknown")
        provider = llm_kwargs.get("provider", "unknown")

        # The profile this LLM was built from, else the agent's own, else its assignment, else the default.
        profile_name = llm_kwargs.get("profile_name")

        if not profile_name and hasattr(self, 'agent_config') and self.agent_config:
            profile_name = getattr(self.agent_config, 'llm_profile', None)
            # A chain: its first profile is the one the agent runs on.
            if isinstance(profile_name, list):
                profile_name = profile_name[0] if profile_name else None

        if not profile_name and config.llm_system and config.llm_system.profiles:
            if agent_name and hasattr(config, 'agent_llm_profiles') and config.agent_llm_profiles:
                profile_name = config.agent_llm_profiles.get(agent_name)
            if not profile_name:
                profile_name = getattr(config.llm_system, 'default_profile', None)

        if profile_name:
            return f"{profile_name}:{provider}/{model}"
        return f"{provider}/{model}"

    def _create_fallback_llm(self: Agent, fallback_profile: str) -> Optional[LLMClient]:
        """An LLM client for a fallback profile, or None if it cannot be built."""
        from ....llm.factory import agent_params_for_profile

        # The agent's llm_params apply as on the primary model: "*" or flat for the whole chain, an exact entry wins.
        return self._clients.get(self.system_config, fallback_profile,
                                 agent_params_for_profile(self.agent_config, fallback_profile))

    def fallback_client(self: Agent, profile: str) -> Optional[LLMClient]:
        """Return the cached LLM client for a fallback *profile*, building it on first use.

        Public API for plugins and internal step loops. A profile that fails to build returns
        ``None`` until configuration changes or a reload clears ``self._clients``.
        """
        client = self._fallback_clients.get(profile)
        if client is None:
            client = self._create_fallback_llm(profile)
            if client is not None:
                self._fallback_clients[profile] = client
        return client

    def _fallback_client(self: Agent, profile: str) -> Optional[LLMClient]:
        """Deprecated private alias kept until plugins migrate to :meth:`fallback_client`."""
        return self.fallback_client(profile)
