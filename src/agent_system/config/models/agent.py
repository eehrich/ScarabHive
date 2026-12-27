"""An agent's configuration -- ``agent_config`` with its tools, hooks, timeouts, loop detection,
skills and LLM chains, and the metadata beside it -- and the ``plugins:`` section, whose server
entries (ToolServerConfig) carry both.

The per-agent ``llm_params`` are here as well (LLM_PARAMS_PROTECTED_FIELDS, resolve_llm_params):
they are LLMModelConfig fields, but which of them an agent may set and how a profile-keyed block
resolves is the agent's side of that contract, checked by AgentConfig.
"""
from __future__ import annotations

import logging

from pydantic import BaseModel, ConfigDict, Field, field_validator, ValidationInfo, model_validator
from typing import Literal, Optional, Dict, List, Any

from agent_system.utils.params import as_bool

from .auth import Role
from .llm import LLMModelConfig
from .retired import without_retired_keys

logger = logging.getLogger(__name__)


class ToolConfig(BaseModel):
    """Which tools an agent may use. Patterns like ``file_ops/*``; ``*`` allows all."""
    model_config = ConfigDict(extra="forbid")

    allowed: Optional[List[str]] = Field(default_factory=list)
    blocked: Optional[List[str]] = Field(default_factory=list)  # wins over allowed
    # Allowed tools whose schema is held back until the model loads it with tool_search
    # (servers/agent/deferred_tools.py). For agents only: an external MCP server's entry ignores it.
    deferred: Optional[List[str]] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _an_empty_key_sets_nothing(cls, data: Any) -> Any:
        """``blocked:`` with every line under it commented out counts as absent: set, it would replace the list
        of the agent this one inherits from. ``[]`` clears that list."""
        return {key: value for key, value in data.items() if value is not None} if isinstance(data, dict) else data


class HooksConfig(BaseModel):
    """An agent's own hook switches, over the global ``hooks:`` section (docs/plugin_hooks.md)."""
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True  # false: no hook runs for this agent
    # full hook name -> {enabled: ...}; any other key reaches the hook as context.hook_config
    overrides: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    @field_validator("overrides", mode="before")
    @classmethod
    def _read_the_switches(cls, value: Any) -> Any:
        """``enabled`` decides whether the hook runs, so it is read as a switch: the quoted "false" is a true value in
        Python. Left empty (its value commented out) it sets nothing. The other keys are the hook's own."""
        if not isinstance(value, dict):
            return value
        read = {}
        for hook, override in value.items():
            override = {} if override is None else override
            if isinstance(override, dict) and "enabled" in override:
                override = dict(override)
                enabled = override.pop("enabled")
                if enabled is not None and str(enabled).strip():
                    override["enabled"] = as_bool(enabled, name=f"{hook}: enabled", strict=True)
            read[hook] = override
        return read


class TimeoutConfig(BaseModel):
    """Safety limits of a run against a hang; none of them is a run timeout."""
    model_config = ConfigDict(extra="forbid")

    # Polls of 0.1 s for an LLM call that never ends: 24 hours. The real limits are the model's request_timeout and,
    # in a batch, max_wait_hours (llm.yaml).
    llm_task_max_iterations: int = 864000

    session_lock_timeout: float = 5.0  # seconds to wait for a session's lock

    tool_cleanup_timeout: float = 30.0  # seconds a cancelled tool has to clean up

    @model_validator(mode="before")
    @classmethod
    def _drop_retired_keys(cls, data: Any) -> Any:
        return without_retired_keys(data, "agent_config.timeouts", "status_queue_put_timeout")


class LoopDetectionConfig(BaseModel):
    """An agent that repeats the same tool calls: a note first, then the repeated call is not run any more
    (servers/agent/loop_detection.py). ``enabled: false`` switches it off; a threshold below 2 would stop the first
    call of every tool."""
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    history_size: int = Field(default=20, ge=2)  # recent tool calls it compares; at least what the thresholds need
    exact_match_threshold: int = Field(default=3, ge=2)  # identical calls in a row that bring a note
    sequence_threshold: int = Field(default=2, ge=2)  # repetitions of a series of calls that bring one
    block_after_threshold: int = Field(default=5, ge=2)  # identical calls in a row from which on they do not run

    @model_validator(mode="before")
    @classmethod
    def _drop_retired_keys(cls, data: Any) -> Any:
        return without_retired_keys(data, "agent_config.loop_detection", "auto_unblock_after_steps")


class ReasoningLoopConfig(BaseModel):
    """A model that repeats itself inside its own thinking: the run loop aborts the call and asks the same model once
    more.

    The measurement itself (window, interval, compared length) is no setting: it is calibrated together with the
    threshold (servers/agent/reasoning_loop.py).
    """
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    repetition_threshold: float = 0.5  # healthy runs stay below 0.2, stuck ones score above 0.9


# Not overridable via agent_config.llm_params: they say WHICH model it is, llm_profile's and llm.yaml's job.
LLM_PARAMS_PROTECTED_FIELDS = frozenset({
    "provider", "model", "api_key", "base_url", "batch_provider", "ollama_mode",
})


def resolve_llm_params(
    params: Optional[Dict[str, Any]], profile: str
) -> Optional[Dict[str, Any]]:
    """The flat LLM params *params* sets for one profile, a primary or a fallback alike.

    The flat form ({param: value}) holds for every profile. The profile-keyed one ({profile: {param: value}}) gives
    the ``"*"`` entry with the profile's own over it. Flat keys are LLMModelConfig fields, profile keys are not;
    AgentConfig refuses a mix.
    """
    if not params:
        return None
    if any(k in LLMModelConfig.model_fields for k in params):
        return params
    merged = {**(params.get("*") or {}), **(params.get(profile) or {})}
    return merged or None


class SkillsConfig(BaseModel):
    """Which packaged skills an agent gets.

    ``always``: appended to the system prompt, part of its stable prefix. A bare list means this.
    ``on_demand``: only a one-line index is in the prompt; the agent reads the body, and bundled ``reference/`` files,
    with the ``skills`` plugin's tools. For what is large and seldom needed.
    """
    model_config = ConfigDict(extra="forbid")

    always: List[str] = Field(default_factory=list)
    on_demand: List[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _accept_bare_list(cls, v: Any) -> Any:
        if isinstance(v, (list, tuple)):
            return {"always": list(v)}
        return v


def _merges_into_inherited(entries: Any) -> bool:
    """Whether a list merges into the inherited one (``+``/``!`` entries) instead of replacing it."""
    return isinstance(entries, list) and any(str(e)[:1] in ("+", "!") for e in entries)


class AgentConfig(BaseModel):
    """The ``agent_config:`` of a server entry: how one agent runs."""

    # Ignored, a typo runs the agent on a default nobody chose -- also from code: default_llm_profile below is a
    # property, no field.
    model_config = ConfigDict(extra="forbid")
    # The chain [primary, fallback1, ...]: the fallbacks take over in order on rate limits and upstream errors. A
    # string is a primary without fallbacks.
    llm_profile: str | List[str] = "normal"
    # The advanced chain (use_advanced_model=True). None or empty: such a run stays on the normal chain. A chain that
    # has run out goes on with the other one (fallback_chain()).
    llm_profile_advanced: Optional[List[str]] = None
    # The worker tier's chain, a cheap model for many small jobs. None or empty: the tier runs llm_profile.
    llm_profile_worker: Optional[List[str]] = None
    # The tier this agent runs on as a SUB-AGENT when its caller names none. Unset: normal. Only the
    # default -- whose models it runs on there is inherit_parent_llm. A run started by a person takes
    # the normal tier, unless a panel started it with models per tier (llm/model_tiers.py, StartTiers).
    model_tier: Optional[Literal["worker", "normal", "advanced"]] = None
    # Run on the parent's LLMs (opt-in), with its own llm_params for them. In this order:
    # - what the session picked for the tier the run is on (llm/model_tiers.py): the chat's own model
    #   for the normal one, /model worker and /model advanced, --worker-llm, the web chat's dialog;
    # - the agent's own chain for the tier (llm_profile_worker, llm_profile_advanced);
    # - the profile its caller's run was switched to (API llm_profile, --llm, use_advanced_model, or
    #   followed from above; llm/caller_llm.py);
    # - its llm_profile, which also stays the fallback.
    # Off: it keeps its own models whatever was picked -- right for an agent tuned to one, and what it
    # starts does not see the chat's model either. An override passed for this very run wins. Any plugin
    # that starts sub-agents inside a tool call gets this without doing anything.
    inherit_parent_llm: bool = False
    # Removed; still a field so that a YAML that sets it is told how to migrate (_reject_legacy_fallbacks).
    llm_profile_fallbacks: Optional[List[str]] = None
    # Laid over the model entries of every chain member (primary, fallbacks, escalation): any LLMModelConfig field but
    # LLM_PARAMS_PROTECTED_FIELDS. Flat for the whole chain, or keyed by profile, where a profile's own entry wins over
    # "*" -- not both at once:
    #     llm_params: { max_tokens: 8000 }
    #     llm_params: { "*": { max_tokens: 8000 }, some-profile: { thinking_level: high } }
    # Whether a value fits every provider of the chain is the operator's concern. An explicit --llm-profile runs
    # without them.
    llm_params: Optional[Dict[str, Any]] = None
    # The longest block this agent puts on an LLM, for every agent (llm/model_health.py): a rate limit starts at 60 s
    # and doubles up to this, an exhausted quota or a refused key (401/402/403/404) blocks this long at once.
    fallback_recovery_seconds: int = 3600
    # How long a run waits out a network outage: where no LLM of a step's chain could even be reached, the step waits
    # (10 s, doubling up to 2 min) and asks the run's own model again, until this many seconds have passed since the
    # outage began. 0: the run ends at once.
    network_outage_seconds: float = Field(1800, ge=0)
    max_steps: int = 20
    tools: ToolConfig = Field(default_factory=ToolConfig)
    hooks: Optional[HooksConfig] = None
    system_template: Optional[str] = None  # the prompt as a markdown file (Jinja2); ./ is the YAML file's folder
    system_prompt: Optional[str] = None  # the prompt inline
    skills: Optional[SkillsConfig] = None
    template_vars: Optional[Dict[str, Any]] = None  # variables of the prompt template
    # Variables the configuration itself is written with: every `{{ name }}` of them in this agent_config is filled
    # in when it is resolved (config/fixed_vars.py), so an agent derived with `type:` sets only the names. The prompt
    # renders them too, over the session's variables, and a session never holds them: what wires the agent cannot
    # change while it runs, and the prompt cannot name what it does not have. Strings, numbers and booleans.
    fixed_vars: Optional[Dict[str, Any]] = None
    timeouts: TimeoutConfig = Field(default_factory=TimeoutConfig)
    loop_detection: LoopDetectionConfig = Field(default_factory=LoopDetectionConfig)
    # Streaming calls only: it reads what the client reports as a thinking delta.
    reasoning_loop: ReasoningLoopConfig = Field(default_factory=ReasoningLoopConfig)
    # Switch to the advanced model for a while when the run is stuck (the loop detector, or steps whose tools all
    # failed). Needs an llm_profile_advanced that differs from the default; nothing happens in a run on it already.
    auto_escalate_on_stuck: bool = False
    escalate_rounds: int = 2          # steps on the advanced model per trigger
    escalate_max_calls: int = 6       # advanced calls per run
    escalate_error_streak: int = Field(default=2, ge=1)  # all-error steps in a row that trigger it
    # How often in a row a text answer cut off at the output cap goes back with a note instead of out as the reply.
    # 0 delivers it: right where the text is the product. For an agent that works through tool calls, the cut is mostly
    # a lost call that wrote a large file.
    output_cap_notes: int = 0
    # The agent closes an answer that waits for its user with the reply they will most likely
    # give, which the chat puts into the empty input (Tab takes it). Its system prompt gets the
    # instruction at the end -- unless it carries its own wording of it, naming the tag
    # (servers/agent/reply_suggestion.py). Off: the tag is not looked for at all.
    reply_suggestion: bool = False

    @field_validator("fixed_vars")
    @classmethod
    def _validate_fixed_vars(cls, v: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """A name a template can write, and a value that reads as text: a list or a mapping filled into a string
        would be its repr."""
        from ..fixed_vars import NAME
        for name, value in (v or {}).items():
            if not NAME.fullmatch(str(name)):
                raise ValueError(f"fixed_vars: {name!r} is no variable name (letters, digits, '_')")
            if not isinstance(value, (str, int, float, bool)):
                raise ValueError(f"fixed_vars.{name} must be a string, number or boolean, not {type(value).__name__}")
        return v

    @field_validator("system_template")
    @classmethod
    def _validate_system_template_ext(cls, v: Optional[str]) -> Optional[str]:
        """Prompt templates are markdown only: a wrong path fails the load, not every step of a run."""
        if v and not v.lower().endswith((".md", ".txt", ".markdown")):
            raise ValueError(
                f"system_template '{v}' must be a markdown file (.md/.txt/"
                f".markdown). YAML prompt templates are no longer supported — "
                f"convert it to a single markdown file (Jinja2 variables still "
                f"work).")
        return v

    @field_validator("llm_params")
    @classmethod
    def _validate_llm_params(cls, v: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not v:
            return v or None
        model_fields = set(LLMModelConfig.model_fields.keys())
        allowed = model_fields - LLM_PARAMS_PROTECTED_FIELDS

        def _check_flat(params: Dict[str, Any], where: str) -> None:
            protected = set(params) & LLM_PARAMS_PROTECTED_FIELDS
            if protected:
                raise ValueError(
                    f"llm_params{where}: identity fields {sorted(protected)} are locked "
                    f"(choose the model with llm_profile / llm.yaml)"
                )
            unknown = set(params) - allowed
            if unknown:
                raise ValueError(
                    f"llm_params{where}: keys not allowed {sorted(unknown)} -- "
                    f"allowed: {sorted(allowed)}"
                )
            # types and values against the real model schema: fail at config load,
            # not at the first LLM call
            LLMModelConfig.model_validate({"model": "_llm_params_probe_", **params})

        # the shape: parameter names (LLMModelConfig fields) are a flat entry,
        # anything else ("*", profile names) a profile key; both at once is invalid
        flat_keys = [k for k in v if k in model_fields]
        profile_keys = [k for k in v if k not in model_fields]
        if flat_keys and profile_keys:
            # a scalar under a non-field key cannot be a profile entry: a typo in
            # flat params, not a mixed shape -- say which keys are allowed
            typo_keys = [k for k in profile_keys if not isinstance(v[k], dict)]
            if typo_keys:
                raise ValueError(
                    f"llm_params: keys not allowed {sorted(typo_keys)} -- "
                    f"allowed: {sorted(allowed)}"
                )
            raise ValueError(
                f"llm_params: mixes params {sorted(flat_keys)} with profile keys "
                f"{sorted(profile_keys)} -- either flat ({{param: value}}) OR keyed by "
                f"profile ({{profile: {{param: value}}}}). Type inheritance causes it "
                f"too (parent flat, child keyed): put the parent's flat params under '*'."
            )
        if profile_keys:
            for pk, sub in v.items():
                if not isinstance(sub, dict):
                    raise ValueError(
                        f"llm_params: keys not allowed ['{pk}'] -- neither an LLM param "
                        f"(allowed: {sorted(allowed)}) nor a profile key with a dict of params"
                    )
                _check_flat(sub, f"['{pk}']")
            return v
        _check_flat(v, "")
        return v

    @model_validator(mode="after")
    def _reject_empty_llm_chain(self) -> "AgentConfig":
        # Taken for "use the default", it would fail later on a profile "normal" that no file names.
        if isinstance(self.llm_profile, list) and not self.llm_profile:
            raise ValueError(
                "llm_profile: [] is not a chain — name a profile "
                "([primary, fallback...]) or drop the field so the default "
                "applies.")
        return self

    @model_validator(mode="after")
    def _reject_legacy_fallbacks(self) -> "AgentConfig":
        # A YAML that sets it also means llm_profile[1] as the advanced model; it would run as a fallback.
        if self.llm_profile_fallbacks:
            raise ValueError(
                "llm_profile_fallbacks was removed. Now: "
                "llm_profile = [primary, fallback1, ...] (a chain) and "
                "llm_profile_advanced = [primary_adv, fallback1_adv, ...]. "
                "Migration: python scripts/migrate_llm_profiles.py"
            )
        return self

    @model_validator(mode="after")
    def _validate_llm_params_profile_keys(self, info: ValidationInfo) -> "AgentConfig":
        # A key that is "*" or no member of a chain would do nothing: a typo, or left over from a changed chain. A chain
        # that merges into the inherited one ("+turbo") is judged by get_tool_server_config, which validates the
        # merged entry again.
        p = self.llm_params
        if any(map(_merges_into_inherited, (self.llm_profile, self.llm_profile_advanced, self.llm_profile_worker))):
            return self
        if p and not any(k in LLMModelConfig.model_fields for k in p):
            valid = {"*"}
            chain = self.llm_profile if isinstance(self.llm_profile, list) else [self.llm_profile]
            valid.update(chain)
            valid.update(self.llm_profile_advanced or [])
            valid.update(self.llm_profile_worker or [])
            unknown = set(p) - valid
            if unknown:
                msg = (
                    f"llm_params: profile keys {sorted(unknown)} appear in no "
                    f"LLM chain of this agent — valid: {sorted(valid)}. "
                    f"Also caused by type inheritance when the child overrides "
                    f"the parent's chains: move the keyed llm_params in the "
                    f"parent to '*', or move them into the child together "
                    f"with the chains."
                )
                # The config load drops it and says so (llm_checks.py): one key in one agent must not keep every server
                # down. Everywhere else it is an error.
                if not (info.context or {}).get("drop_stale_llm_params"):
                    raise ValueError(msg)
                for key in unknown:
                    p.pop(key, None)
        return self

    @property
    def default_llm_profile(self) -> str:
        """Primary LLM profile (position 0 of the chain, or the string)."""
        if isinstance(self.llm_profile, list):
            return self.llm_profile[0] if self.llm_profile else "normal"
        return self.llm_profile

    @property
    def available_llm_profiles(self) -> List[str]:
        """Every profile of the agent's chains once, normal first, then advanced, then worker: what a caller may name
        as llm_profile."""
        base = list(self.llm_profile) if isinstance(self.llm_profile, list) else [self.llm_profile]
        seen: list[str] = []
        for p in base + (self.llm_profile_advanced or []) + (self.llm_profile_worker or []):
            if p not in seen:
                seen.append(p)
        return seen

    @property
    def advanced_llm_profile(self) -> Optional[str]:
        """Primary profile of the advanced chain; None without one (advanced = normal then)."""
        adv = self.llm_profile_advanced or []
        return adv[0] if adv else None

    @property
    def worker_llm_profile(self) -> Optional[str]:
        """Primary profile of the worker chain; None without one (worker = normal then)."""
        return self.llm_profile_worker[0] if self.llm_profile_worker else None

    @property
    def fallback_profiles(self) -> List[str]:
        """The fallbacks of the normal chain."""
        if isinstance(self.llm_profile, list):
            return self.llm_profile[1:]
        return []

    def fallback_chain(self, use_advanced_model: bool = False,
                       exclude: Optional[str] = None, *, worker: bool = False,
                       advanced_off: bool = False) -> List[str]:
        """The profiles to try when the active one fails, in order, each once, without the tier's primary:

        - normal:   llm_profile[1:]           + complete advanced chain
        - advanced: llm_profile_advanced[1:]  + complete normal chain
        - worker:   llm_profile_worker        + complete normal chain + complete advanced chain
          (complete: the run is on an override, which exclude names)

        exclude: the profile that is active where it is not the tier's primary (an escalation, an explicit
        llm_profile): it would be tried again as its own fallback.
        advanced_off: the session switched the advanced tier off; its chain is no safety net either.
        """
        base = list(self.llm_profile) if isinstance(self.llm_profile, list) else [self.llm_profile]
        adv = [] if advanced_off else list(self.llm_profile_advanced or [])
        active: Optional[str]
        if worker:
            chain = list(self.llm_profile_worker or []) + base + adv
            active = None
        elif use_advanced_model and self.advanced_llm_profile:
            chain = adv[1:] + base
            active = self.advanced_llm_profile
        else:
            chain = base[1:] + adv
            active = self.default_llm_profile
        seen: list[str] = []
        for p in chain:
            if p not in seen and p != active and p != exclude:
                seen.append(p)
        return seen


class AgentMetadata(BaseModel):
    """What an entry says about an agent, where it appears and who may run it."""
    model_config = ConfigDict(extra="forbid")

    author: Optional[str] = None
    version: Optional[str] = None
    tags: Optional[List[str]] = None
    category: Optional[str] = None

    # ui: listed for people to pick; tool: offered to other agents as a tool; both; private: neither
    visibility: Literal["ui", "tool", "both", "private"] = "private"

    # The lowest account role that may run this agent, by whatever way: the UI, POST /run and /events, as a sub-agent,
    # as another agent's tool, from a stategraph machine. None: no gate. Enforced only while auth is enabled
    # (auth/agent_access.py). In agent-cli and agent-run their default user "cli_user" passes every gate while no
    # account holds that name; the API refuses it like any name without an account.
    min_role: Optional[Role] = None


class ToolServerConfig(BaseModel):
    """One entry of ``plugins.servers``, and ``plugins.default_config``: a tool server or an agent."""
    # A plugin's own settings are extra fields; an error's text quotes none of them, a password may be among them.
    model_config = ConfigDict(extra="allow", hide_input_in_errors=True)

    type: str = "basic_agent"   # a plugin, or another entry this one inherits from
    enabled: bool = False
    enabled_with: Optional[str] = None  # the server this one belongs to: on only while that one is
    description: Optional[str] = None
    self_tool_descriptions: Optional[Dict[str, str]] = Field(default_factory=dict)  # over those of its own tools
    agent_config: Optional[AgentConfig] = None
    metadata: Optional[AgentMetadata] = None


class PluginsConfig(BaseModel):
    """The ``plugins:`` section: where plugins are looked for, and the servers and agents built from them."""
    plugin_dirs: List[str] = Field(default_factory=list)
    default_config: ToolServerConfig = Field(default_factory=ToolServerConfig)
    servers: Dict[str, ToolServerConfig] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _follow_the_servers_they_belong_to(self) -> "PluginsConfig":
        """A server with ``enabled_with`` is on only while the server it names is: a plugin's agents go on and off with
        the plugin, by its one switch. Its own ``enabled: false`` still holds. Decided here, once, so whatever asks
        ``enabled`` sees the result. A name no server has leaves it off, and is said."""
        def on(name: str, seen: tuple[str, ...] = ()) -> bool:
            server = self.servers.get(name)
            if server is None or name in seen or not server.enabled:
                return False
            return not server.enabled_with or on(server.enabled_with, (*seen, name))

        for name, server in self.servers.items():
            if server.enabled_with and server.enabled_with not in self.servers:
                logger.warning("Server '%s' is enabled with '%s', which no server is: it stays off", name, server.enabled_with)
            server.enabled = on(name)
        return self
