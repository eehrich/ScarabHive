"""The agents' LLM settings checked after a load -- loud, never fatal: profile-keyed llm_params that
name no member of the agent's chains (dropped, and named), and chain members that are no profile at
all. One mistake in one agent must not keep every server down, so these report instead of raising.
"""
from __future__ import annotations

import copy
from typing import Any

from .loader_log import logger
from .models import AgentSystemConfig

#: (agent, keys) already reported: get_tool_server_config validates again at every spawn.
_reported_stale_llm_params: set = set()


def _warn_stale_llm_params(name: str, raw: Any, agent_cfg: Any) -> None:
    """Name the agent whose profile-keyed llm_params the validator dropped: it does not know whose they are."""
    if agent_cfg is None or not isinstance(raw, dict):
        return
    dropped = set(raw) - set(getattr(agent_cfg, "llm_params", None) or {})
    if not dropped:
        return
    marker = (name, frozenset(dropped))
    if marker in _reported_stale_llm_params:
        return
    _reported_stale_llm_params.add(marker)
    # not list(llm_profile): that may be a plain string
    chain = list(getattr(agent_cfg, "available_llm_profiles", None) or [])
    logger.error("Agent '%s': llm_params for %s have NO effect — those profiles are in "
                 "none of its LLM chains %s. Values: %s",
                 name, sorted(dropped), chain, {k: raw[k] for k in sorted(dropped)})


def _report_dropped_llm_params(data: dict, cfg: AgentSystemConfig) -> None:
    """_warn_stale_llm_params for every server of a load (*data* is the config before validation).

    An entry that inherits (its ``type`` names another server) and does not set every chain itself cannot be judged
    yet: it was validated against the model's default chain, not its parent's. Its keys go back, and
    get_tool_server_config drops and names what is stale once the chain is resolved.
    """
    raw_servers = ((data.get("plugins") or {}).get("servers") or {})
    for name, server in (getattr(cfg.plugins, "servers", None) or {}).items():
        raw_server = raw_servers.get(name) or {}
        raw_agent = raw_server.get("agent_config") or {}
        raw = raw_agent.get("llm_params")
        agent_cfg = getattr(server, "agent_config", None)
        inherits = raw_server.get("type") in raw_servers
        if inherits and not {"llm_profile", "llm_profile_advanced", "llm_profile_worker"} <= set(raw_agent):
            _restore_llm_params(raw, agent_cfg)
            continue
        _warn_stale_llm_params(name, raw, agent_cfg)


def _restore_llm_params(raw: Any, agent_cfg: Any) -> None:
    """Put back the keys the load dropped. In place: assigning the field would
    run the validator again, without the context that makes it tolerant."""
    kept = getattr(agent_cfg, "llm_params", None)
    if not isinstance(raw, dict) or not isinstance(kept, dict):
        return
    for key in set(raw) - set(kept):
        kept[key] = copy.deepcopy(raw[key])


def _profile_names(entries: Any) -> list[str]:
    """The profiles a chain names: in a list, ``"+x"`` adds x and a ``"!x"`` entry
    removes one and names none; a string is one name as written (it merges nothing)."""
    if not isinstance(entries, list):
        return [str(entries)]
    return [e[1:] if e.startswith("+") else e for e in map(str, entries) if not e.startswith("!")]


def _report_unknown_llm_profiles(cfg: AgentSystemConfig) -> None:
    """Name chain members that are no profile. Only the primary one is resolved at the start: a typo in a fallback
    would show when the primary model fails, the moment the fallback is for."""
    profiles = set(getattr(cfg.llm_system, "profiles", None) or {})
    if not profiles:
        return  # nothing to compare against (a partial config)
    for name, server in (getattr(cfg.plugins, "servers", None) or {}).items():
        agent_cfg = getattr(server, "agent_config", None)
        if agent_cfg is None:
            continue
        # Only the chains the entry sets itself: an unset llm_profile is the model default "normal", not a choice;
        # the inherited chain is checked on the entry that sets it.
        own = agent_cfg.model_fields_set
        chain: list[str] = []
        if "llm_profile" in own:
            chain += _profile_names(agent_cfg.llm_profile)
        if "llm_profile_advanced" in own:
            chain += _profile_names(agent_cfg.llm_profile_advanced or [])
        if "llm_profile_worker" in own:
            chain += _profile_names(agent_cfg.llm_profile_worker or [])
        chain = list(dict.fromkeys(chain))
        unknown = [p for p in chain if p not in profiles]
        if not unknown:
            continue
        # a merging list's first entry carries its prefix, so an inherited primary is never "unknown" here
        primary = agent_cfg.default_llm_profile if "llm_profile" in own else None
        logger.error("Agent '%s': LLM profiles %s are in its chain but in no "
                     "llm_system.profiles — %s. Chain: %s",
                     name, sorted(unknown),
                     "THE AGENT WILL NOT START" if primary in unknown
                     else "the fallback dies in the incident it exists for",
                     list(chain))
