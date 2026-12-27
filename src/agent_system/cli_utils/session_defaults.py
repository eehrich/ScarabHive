"""Which agent and which LLM a continued session runs on: what was typed, else what its record names, else the default.

One place for both CLI entry points and the chat, because they also write that record: where they decided differently,
each would overwrite what the other had stored.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from ..llm.model_tiers import START_TIERS, StartTiers, llm_profiles, run_tiers, usable_tiers, without_normal

logger = logging.getLogger(__name__)


async def load_session_settings(session_manager: Any, session_user: str,
                                session_id: Optional[str]
                                ) -> tuple[Optional[str], Optional[str]]:
    """The agent and LLM profile stored in a session record, or (None, None).

    A session that cannot be read is no error here: ``--session`` may name a new one, and opening it later says what
    is wrong with the others.
    """
    if not session_id or session_manager is None:
        return None, None
    try:
        data = await session_manager.load_session(session_user, session_id)
    except Exception:
        logger.debug("No stored settings for session %s", session_id, exc_info=True)
        return None, None
    if not isinstance(data, dict):
        return None, None
    # The profile somebody picked. llm_profile names the one that ran, picked or not: continued on it, a session would
    # keep the agent's own profile of that day. A record without llm_profile_override has nothing else.
    stored = data["llm_profile_override"] if "llm_profile_override" in data else data.get("llm_profile")
    return (data.get("agent_name") or None), (stored or None)


async def _stored_object(session_manager: Any, session_user: str, session_id: Optional[str],
                         key: str) -> Optional[dict]:
    """The object a session record holds under *key*, or None when it has none.

    None, not {}: a session without one leaves a chat its own (agent-cli --llm-params) on /resume.
    Read like load_session_settings: a record that cannot be read is no error here.
    """
    if not session_id or session_manager is None:
        return None
    try:
        data = await session_manager.load_session(session_user, session_id)
    except Exception:
        logger.debug("No stored %s for session %s", key, session_id, exc_info=True)
        return None
    stored = data.get(key) if isinstance(data, dict) else None
    return dict(stored) if isinstance(stored, dict) and stored else None


async def load_session_llm_params(session_manager: Any, session_user: str,
                                  session_id: Optional[str]) -> Optional[dict]:
    """The llm_params a session record carries (a chat's thinking level), or None when it has none."""
    return await _stored_object(session_manager, session_user, session_id, "llm_params")


async def load_session_llm_tiers(session_manager: Any, session_user: str, session_id: Optional[str],
                                 config: Any) -> Optional[dict]:
    """The models a session chose for its sub-agents' tiers (llm/model_tiers.py), or None when it chose none.
    One whose profile *config* no longer has is dropped, as usable_session_defaults drops the chat's own."""
    stored = await _stored_object(session_manager, session_user, session_id, "llm_tiers")
    usable = usable_tiers(stored, llm_profiles(config))
    for tier in sorted(set(stored or {}) - set(usable)):
        logger.info("Session %s names %r for its %s tier, which no longer holds -- falling back to each agent's own",
                    session_id, (stored or {})[tier], tier)
    return usable or None


async def load_session_start_tiers(session_manager: Any, session_user: str, session_id: Optional[str],
                                   agent_name: str, config: Any) -> Optional[dict]:
    """The tiers the session's agent was started with (model_tiers.StartTiers), or None: started without, or on
    another agent than *agent_name*. {} where they no longer name a profile *config* has."""
    if not session_id or session_manager is None:
        return None
    try:
        data = await session_manager.load_session(session_user, session_id)
    except Exception:
        logger.debug("No stored start tiers for session %s", session_id, exc_info=True)
        return None
    if not isinstance(data, dict) or data.get("agent_name") != agent_name:
        return None
    return usable_start_tiers(data.get("start_tiers"), session_id, config)


def usable_start_tiers(stored: Any, session_id: str, config: Any) -> Optional[dict]:
    """What of a session record's start_tiers still holds; None when it has none."""
    if not isinstance(stored, dict):
        return None
    usable = usable_tiers(stored, llm_profiles(config), tiers=START_TIERS)
    if gone := sorted(set(stored) - set(usable)):
        logger.info("Session %s was started with models for its %s tier that no longer hold -- each agent's own there",
                    session_id, ", ".join(gone))
    return usable


async def load_top_session_tiers(session_manager: Any, session_user: str, session_id: Optional[str],
                                 config: Any, is_workflow: Optional[Callable[[str, Optional[str]], bool]] = None) -> dict:
    """The tiers (model_tiers.run_tiers) of the person's session *session_id* hangs below -- itself, when it hangs
    below none -- from its record: for a piece of its work that goes on outside any run, where nothing holds them.
    Without its own model where a sub-agent on the way up keeps its own, as in a run (RunMixin.run_events).

    *is_workflow* (session id, agent): whether that session is a workflow's. What a person started the top session
    with stays StartTiers only through those; any other agent hands it on as a plain choice."""
    from ..config.settings import get_tool_server_config

    def config_of(agent: str) -> Any:
        return getattr(get_tool_server_config(agent, config), "agent_config", None)

    seen: set[str] = set()
    on_chats_model = only_workflows = True
    while session_id and session_id not in seen:
        seen.add(session_id)
        above = (await _stored_object(session_manager, session_user, session_id, "parent_session") or {}).get("session_id")
        agent = usable_session_defaults(*await load_session_settings(session_manager, session_user, session_id), config)[0]
        only_workflows = only_workflows and is_workflow is not None and is_workflow(session_id, agent)
        if not above:
            break
        on_chats_model = on_chats_model and bool(agent and config_of(agent).inherit_parent_llm)
        session_id = above
    stored_agent, stored_llm = await load_session_settings(session_manager, session_user, session_id)
    agent, profile = usable_session_defaults(stored_agent, stored_llm, config)
    if agent:  # the agent's own profile is no pick (choose_llm_profile)
        profile = choose_llm_profile(None, profile, agent, agent, getattr(config_of(agent), "default_llm_profile", None))
    tiers = run_tiers({"profile": profile,
                      "params": await load_session_llm_params(session_manager, session_user, session_id),
                      "tiers": await load_session_llm_tiers(session_manager, session_user, session_id, config),
                      "start_tiers": await load_session_start_tiers(
                          session_manager, session_user, session_id, agent or "", config)})
    if isinstance(tiers, StartTiers):
        if only_workflows:
            return tiers
        tiers = dict(tiers)
    return tiers if on_chats_model else without_normal(tiers)


def config_defines_agent(config: Any, name: str) -> bool:
    """Whether *name* is an agent of this config.

    Asks the raw entry, as the agent factory does: the merged config gives every tool server an agent_config.
    """
    plugins = getattr(config, "plugins", None)
    raw = plugins.servers.get(name) if plugins else None
    return bool(raw and getattr(raw, "agent_config", None))


def usable_session_defaults(stored_agent: Optional[str], stored_llm: Optional[str],
                            config: Any) -> tuple[Optional[str], Optional[str]]:
    """Drop stored values the current configuration no longer knows.

    Sessions outlive the config that made them: a renamed agent or a retired profile must not end "continue this
    conversation" over a name nobody typed. A typed --agent or --llm does have to exist.
    """
    agent = stored_agent
    if agent:
        if not config_defines_agent(config, agent):
            logger.info("Session names agent '%s', which this config does not "
                        "define -- falling back to the default", agent)
            agent = None

    profile = stored_llm
    if profile:
        llm_system = getattr(config, "llm_system", None)
        profiles = getattr(llm_system, "profiles", None) or {}
        if profile not in profiles:
            logger.info("Session names LLM profile '%s', which llm.yaml no "
                        "longer defines -- falling back to the agent's own",
                        profile)
            profile = None

    return agent, profile


async def session_defaults(session_manager: Any, session_user: str,
                           session_id: Optional[str], config: Any
                           ) -> tuple[Optional[str], Optional[str]]:
    """Read a session's settings and drop what the config no longer knows."""
    stored_agent, stored_llm = await load_session_settings(
        session_manager, session_user, session_id)
    return usable_session_defaults(stored_agent, stored_llm, config)


def choose_agent_name(override: Optional[str], stored: Optional[str],
                      default: str) -> str:
    """Which agent runs: what was asked for, what the session used, the default."""
    return override or stored or default


def choose_llm_profile(override: Optional[str], stored_llm: Optional[str],
                       stored_agent: Optional[str], entry_name: str,
                       agent_default: Optional[str]) -> Optional[str]:
    """Which LLM profile to force, or None to leave the agent on its own.

    An explicit --llm wins. A stored profile counts only for the agent it was picked for, and not when it is the
    agent's own: that would build a second client for nothing.
    """
    if override:
        return override
    if not stored_llm or entry_name != stored_agent:
        return None
    if stored_llm == agent_default:
        return None
    return stored_llm


def profile_for_record(used_profile: Optional[str],
                       agent_default: Optional[str]) -> Optional[str]:
    """What to write back as the session's LLM profile after a run.

    The profile that ran, not the typed one: the save overwrites the record, and without a flag it would write the
    agent's own over the session's choice.
    """
    return used_profile or agent_default
