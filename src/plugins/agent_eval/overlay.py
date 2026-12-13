"""Overlays: an arm's change to an agent, for one run, without touching the agent's YAML.

Two kinds, one merge:

- An **admin overlay** (a suite's arm) may set anything the agent YAML may set -- the admin can write the
  YAML too. ``apply_overlay`` merges it.
- A **machine overlay** (written by a model, e.g. a tuner proposing a variant) is text a model wrote, so it
  may only touch an allowlist, and the result may only NARROW what the agent can do:
  ``machine_overlay_problems`` says why one is refused. Nothing in it widens rights -- a person does that,
  outside of any tuner.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from agent_system.config.merging import _deep_merge_dict, without_nulls
from agent_system.config.fixed_vars import fill_fixed_vars, promote_shadowed
from agent_system.config.models import AgentConfig, AgentSystemConfig, ToolServerConfig

#: agent_config fields a machine overlay may set.
MACHINE_FIELDS = frozenset({"system_prompt", "template_vars", "skills", "tools", "llm_params"})
#: Keys of one llm_params entry a machine overlay may set; the last two only up to the base's value.
MACHINE_LLM_PARAMS = frozenset({"temperature", "thinking_level", "max_tokens"})
#: Ascending, as OpenRouter's reasoning effort (config/models/llm.py).
_THINKING = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def apply_overlay(base: AgentConfig, overlay: Dict[str, Any]) -> AgentConfig:
    """*base* with *overlay* merged over it, as a config entry over the one it inherits from: mappings merge,
    ``+x``/``!x`` extend or prune a list, a plain list replaces it -- and ``key: null`` removes the inherited key
    (its default applies): the only way an arm takes away what the agent has, a profile's ``llm_params`` for a
    model it swaps out. Validated like a config entry."""
    if not overlay:
        return base
    kept, rest = without_nulls(base.model_dump(), overlay)
    return AgentConfig.model_validate(_deep_merge_dict(kept, rest))


def layer_agents(config: AgentSystemConfig, overlays: Dict[str, Dict[str, Any]]) -> AgentSystemConfig:
    """*config* with each named agent's server entry replaced by what it resolves to, its overlay merged over
    that -- before a registry is built from it, so every run of the agent sees it: a sub-agent a machine or a
    panel starts as well as the suite's own. Every agent that inherits from a named one inherits its overlay
    too, as a layer right over the named one's entry (get_tool_server_config's overlays): an heir's own keys
    stand over it, and its fixed_vars fill the text both wrote. Raises ValueError for a name the configuration
    lacks."""
    from agent_system.config.settings import get_tool_server_config

    if not overlays:
        return config
    servers = config.plugins.servers if config.plugins else {}
    missing = sorted(set(overlays) - set(servers))
    if missing:
        raise ValueError(f"'{missing[0]}' is not a server of this configuration")
    layers = {name: [overlay] for name, overlay in overlays.items()}

    def layered(name: str) -> bool:   # named, or inherits from one that is
        seen = set()
        while name in servers and name not in seen:
            if name in overlays:
                return True
            seen.add(name)
            name = servers[name].type
        return False

    # A layered entry holds what it resolved to: its type is the plugin's, it follows no parent any more.
    resolved = {name: get_tool_server_config(name, config, overlays=layers) for name in servers if layered(name)}
    servers = {**servers, **resolved}
    return config.model_copy(update={"plugins": config.plugins.model_copy(update={"servers": servers})})


def resolve_layered(config: AgentSystemConfig, name: str, overlays: Sequence[Optional[Dict[str, Any]]] = (),
                    agents: Optional[Dict[str, Dict[str, Any]]] = None) -> ToolServerConfig:
    """*name* as a run builds it: resolved from *config* with the arm's overlays for agents (*agents*, layered as
    ``layer_agents`` does), then *overlays* merged over it one by one (``apply_overlay``). The fixed_vars they set
    fill the whole chain, as the agent's own do -- the tool lists and hooks its parent wrote, not only the prompt;
    a template variable they set for a name the agent fixes sets the fixed value. Raises ValueError for a name the
    configuration lacks."""
    from agent_system.config.settings import get_tool_server_config

    layers = {agent: [overlay] for agent, overlay in (agents or {}).items()}
    resolved = get_tool_server_config(name, config, overlays=layers)
    if resolved is None:
        raise ValueError(f"'{name}' is not a server of this configuration")
    known = (resolved.agent_config.fixed_vars or {}) if resolved.agent_config else {}
    given: List[Dict[str, Any]] = [promote_shadowed(known, overlay) for overlay in overlays if overlay]
    fixed = {key: value for overlay in given for key, value in (overlay.get("fixed_vars") or {}).items()}
    if fixed:
        layers[name] = [*layers.get(name, []), {"fixed_vars": fixed}]
        resolved = get_tool_server_config(name, config, overlays=layers)
    agent_config = resolved.agent_config
    values = agent_config.fixed_vars or {}
    for overlay in given:  # one by one: each '+x'/'!x' acts on what the one before left -- written as the agent is
        agent_config = apply_overlay(agent_config, fill_fixed_vars(overlay, values))
    return resolved.model_copy(update={"agent_config": agent_config})


def machine_overlay_problems(base: AgentConfig, overlay: Dict[str, Any]) -> List[str]:
    """Why *overlay*, written by a model, may not run over *base* -- empty when it may."""
    problems = [f"field '{key}' is not open to a machine overlay" for key in overlay if key not in MACHINE_FIELDS]
    # .get(key, {}): a null would else pass as nothing said -- and, merged, remove what the agent has
    tools = overlay.get("tools", {})
    if not isinstance(tools, dict) or set(tools) - {"allowed", "blocked"}:
        problems.append("tools: only 'allowed' and 'blocked' may change")
    template_vars = overlay.get("template_vars", {})
    if not isinstance(template_vars, dict) or not all(isinstance(v, str) for v in template_vars.values()):
        problems.append("template_vars: strings only")
    else:
        # one the agent fixes would set the fixed value (resolve_layered): its instances, not a text
        fixed = sorted(set(template_vars) & set(base.fixed_vars or {}))
        if fixed:
            problems.append(f"template_vars: {fixed} are fixed by the agent's configuration")
    problems += _llm_params_problems(base.llm_params or {}, overlay.get("llm_params", {}))
    if problems:
        return problems

    try:
        result = apply_overlay(base, overlay)
    except Exception as e:  # noqa: BLE001 - a broken overlay is a refusal with its reason
        return [f"does not validate: {e}"]
    # Monotonic: the result may only narrow. Compared after the merge, so '+x' and '!x' count as what they do.
    widened = set(result.tools.allowed or []) - set(base.tools.allowed or [])
    if widened:
        problems.append(f"tools.allowed gains {sorted(widened)}")
    unblocked = set(base.tools.blocked or []) - set(result.tools.blocked or [])
    if unblocked:
        problems.append(f"tools.blocked loses {sorted(unblocked)}")
    known = set(base.skills.always + base.skills.on_demand) if base.skills else set()
    new_skills = set(result.skills.always + result.skills.on_demand) - known if result.skills else set()
    if new_skills:
        problems.append(f"skills gains {sorted(new_skills)}")
    return problems


def _llm_params_problems(base: Dict[str, Any], overlay: Any) -> List[str]:
    if not isinstance(overlay, dict):
        return ["llm_params: a mapping of profile to parameters"]
    problems = []
    for profile, params in overlay.items():
        if not isinstance(params, dict):
            problems.append(f"llm_params.{profile}: a mapping")
            continue
        extra = set(params) - MACHINE_LLM_PARAMS
        if extra:
            problems.append(f"llm_params.{profile}: {sorted(extra)} not open to a machine overlay")
        own = base.get(profile) or {}
        if "max_tokens" in params and not (isinstance(own.get("max_tokens"), int)
                                           and isinstance(params["max_tokens"], int)
                                           and params["max_tokens"] <= own["max_tokens"]):
            problems.append(f"llm_params.{profile}.max_tokens: at most the agent's own")
        if "thinking_level" in params and not (own.get("thinking_level") in _THINKING
                                               and params["thinking_level"] in _THINKING
                                               and _THINKING.index(params["thinking_level"])
                                               <= _THINKING.index(own["thinking_level"])):
            problems.append(f"llm_params.{profile}.thinking_level: at most the agent's own")
    return problems
