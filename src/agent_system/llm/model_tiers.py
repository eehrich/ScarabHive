"""The three model tiers a run can be started on -- worker, normal, advanced -- and what a session chose for them.

An agent's YAML holds a chain per tier (``llm_profile_worker``, ``llm_profile``, ``llm_profile_advanced``). A
session can choose a model for each: ``normal`` is the chat's own model (llm_profile, llm_params), ``worker`` and
``advanced`` are the request's ``llm_tiers``. The choice is for the sub-agents that run on their parent's models
(``agent_config.inherit_parent_llm``); one that does not keeps its own -- it may be tuned to them. Which tier a
sub-agent starts on when its caller names none is another matter: ``agent_config.model_tier``.

A plugin's panel chooses models for the agent it starts itself, not for a chat's sub-agents: ``StartTiers``. That agent
starts on its own ``model_tier`` and takes what was chosen for it; of a workflow, every agent its steps run does.

The choice travels as a value of the run (``current_llm_tiers``, set and reset by Agent.run_events beside the
tool scope), not through the spawner: whatever starts a sub-agent inside a run -- the sub-agent manager, a
workflow, a coding CLI's call through the MCP gateway -- hands it on without knowing it, over any depth. Not
across a process: a run woken later in a new one reads the session's record instead.
"""
from __future__ import annotations

import re
from contextvars import ContextVar
from typing import Any, Collection, Optional

from ..core.request_context import run_value

WORKER, NORMAL, ADVANCED = "worker", "normal", "advanced"
MODEL_TIERS = (WORKER, NORMAL, ADVANCED)
#: What a request may name: "normal" is its llm_profile and llm_params.
CHOSEN_TIERS = (WORKER, ADVANCED)
#: What a request may name in its start_tiers (StartTiers).
START_TIERS = MODEL_TIERS
#: ``advanced: off``: nothing this session starts runs on an advanced model; such a run takes the normal tier.
OFF = "off"

#: What the session of the run this code runs in chose, as run_tiers makes it. None: nothing.
current_llm_tiers: ContextVar[Optional[dict]] = run_value(ContextVar("current_llm_tiers", default=None))


class StartTiers(dict):
    """Tiers chosen for the very agent a run starts (``llm_tiers`` in the form of run_tiers): it runs on its own
    model_tier, on what was chosen for that, whatever its inherit_parent_llm. A workflow holds them on for the agents
    of its steps; what any other agent starts in turn gets them as a plain dict, a session's choice like any other.

    True also when empty: nothing chosen, the agent on its own model_tier all the same."""

    def __bool__(self) -> bool:
        return True


def llm_profiles(config: Any) -> Collection[str]:
    """The names of the LLM profiles *config* has."""
    return getattr(getattr(config, "llm_system", None), "profiles", None) or {}


def llm_tiers_problem(raw: Any, profiles: Optional[Collection[str]] = None, *,
                      tiers: Collection[str] = CHOSEN_TIERS, name: str = "llm_tiers") -> Optional[str]:
    """Why *raw* cannot be a session's llm_tiers, or None. *profiles*: the configured ones, None to leave the
    names unchecked. *tiers*: those it may name, *name*: what the field is called -- START_TIERS for start_tiers."""
    from .factory import THINKING_LEVELS

    if not isinstance(raw, dict):
        return f"{name} must be an object"
    for tier, choice in raw.items():
        if tier not in tiers:
            hint = " (the normal tier is llm_profile)" if tier == NORMAL else ""
            return f"{name}: unknown tier {tier!r}, allowed: {', '.join(tiers)}{hint}"
        if choice == OFF:
            if tier != ADVANCED:
                return f"{name}: only {ADVANCED} can be {OFF!r}"
            continue
        if not isinstance(choice, dict) or not isinstance(choice.get("profile"), str) or not choice["profile"]:
            return f"{name}.{tier}: an object with a profile is required"
        if wrong := sorted(map(str, set(choice) - {"profile", "thinking_level"})):
            return f"{name}.{tier}: {', '.join(wrong)} cannot be set here (allowed: profile, thinking_level)"
        if profiles is not None and choice["profile"] not in profiles:
            return f"{name}.{tier}: LLM profile {choice['profile']!r} is not configured"
        if "thinking_level" in choice and choice["thinking_level"] not in THINKING_LEVELS:
            return (f"{name}.{tier}: thinking_level {choice['thinking_level']!r} is not one of "
                    f"{', '.join(THINKING_LEVELS)}")
    return None


def usable_tiers(stored: Any, profiles: Optional[Collection[str]] = None, *,
                 tiers: Collection[str] = CHOSEN_TIERS) -> dict:
    """What of a session record's llm_tiers still holds: a record is a memory, not an instruction
    (session_defaults.usable_session_defaults), so a retired profile is dropped instead of refused."""
    if not isinstance(stored, dict):
        return {}
    return {tier: choice for tier, choice in stored.items() if llm_tiers_problem({tier: choice}, profiles, tiers=tiers) is None}


def own_tier(agent_config: Any) -> Optional[str]:
    """The tier an agent starts on as a sub-agent when its caller names none (``agent_config.model_tier``), or None.
    Nothing else: whose models it runs on there is ``inherit_parent_llm``."""
    tier = getattr(agent_config, "model_tier", None)
    return tier if tier in MODEL_TIERS else None


def tier_profiles(agent_config: Any, tier: str, tiers: Optional[dict]) -> list[tuple[str, dict, str]]:
    """What an agent's run on *tier* goes out on instead of its own client, best first: ``(profile, params, note)``.

    What the session chose for the tier (*tiers*), for an agent on its parent's models (inherit_parent_llm) or one
    they were chosen for (StartTiers); then
    the agent's own chain for the tier, where it has one that differs from llm_profile. Empty: the agent's own
    client."""
    wanted: list[tuple[str, dict, str]] = []
    follows = agent_config.inherit_parent_llm or isinstance(tiers, StartTiers)
    choice = (tiers or {}).get(tier) if follows else None
    if isinstance(choice, dict) and choice.get("profile"):
        wanted.append((choice["profile"], {key: value for key, value in choice.items() if key != "profile"},
                       f" (session's {tier} model)"))
    own = {WORKER: agent_config.worker_llm_profile, ADVANCED: agent_config.advanced_llm_profile}.get(tier)
    if own and own != agent_config.default_llm_profile:
        wanted.append((own, {}, ""))
    if tier == ADVANCED and not wanted:
        return tier_profiles(agent_config, NORMAL, tiers)  # no better model to go to: not a weaker one either
    return wanted


def run_tiers(llm_choice: dict) -> dict:
    """The tiers a run holds (``Agent.run_events(llm_tiers=...)``) from what was chosen for it: the profile picked
    for the chat as the normal tier, with its thinking level, and the tiers named. Over the ``start_tiers`` the
    session was started with, where it was: StartTiers then."""
    started = llm_choice.get("start_tiers")
    tiers = {} if started is None else StartTiers(started)
    tiers.update(llm_choice.get("tiers") or {})
    if profile := llm_choice.get("profile"):
        level = (llm_choice.get("params") or {}).get("thinking_level")
        tiers[NORMAL] = {"profile": profile, **({"thinking_level": level} if level else {})}
    return tiers


def without_own_profile(tiers: Optional[dict], agent_config: Any) -> dict:
    """*tiers* (run_tiers) of a person's run of an agent, its own profile named for the normal tier left out: that is
    no switch, so nothing for its sub-agents to follow. A chat and a session continued drop it before
    (session_defaults.choose_llm_profile). StartTiers stay whole: there it was chosen for the steps of a workflow or
    what the agent starts, which may have others of their own."""
    if isinstance(tiers, StartTiers):
        return tiers
    tiers = tiers or {}
    own = getattr(agent_config, "default_llm_profile", None)
    if own and (tiers.get(NORMAL) or {}).get("profile") == own:
        return without_normal(tiers)
    return tiers


def without_normal(tiers: Optional[dict]) -> dict:
    """*tiers* without the chat's own model, for what a sub-agent off that model starts in turn: a child follows its
    parent, not the chat above it. The models picked for the other tiers hold for the whole session."""
    return {tier: choice for tier, choice in (tiers or {}).items() if tier != NORMAL}


def settled_tier(asked: Optional[str], own: Optional[str], tiers: Optional[dict]) -> str:
    """The tier a run is on: what its caller *asked* for, else the agent's *own*, else normal -- and normal for
    an advanced one while the session (*tiers*) has those off, for every agent: the switch caps what a session
    costs."""
    tier = asked or own or NORMAL
    return NORMAL if tier == ADVANCED and (tiers or {}).get(ADVANCED) == OFF else tier


def parse_tier_choice(text: str) -> dict | str | None:
    """``profile``, ``profile:level`` or ``profile level`` -- or ``off``, or ``default`` for None, no choice -- as
    typed at the command line."""
    if text.strip().lower() in (OFF, "default"):
        return OFF if text.strip().lower() == OFF else None
    profile, level, *_ = [*re.split(r"[\s:]+", text.strip(), maxsplit=1), ""]
    return {"profile": profile, **({"thinking_level": level.lower()} if level else {})}


def tier_label(choice: Any) -> str:
    """How a tier's choice reads: ``claude-code-sonnet, thinking medium``."""
    if not isinstance(choice, dict):
        return OFF if choice == OFF else "each agent's own"
    level = choice.get("thinking_level")
    return choice["profile"] + (f", thinking {level}" if level else "")
