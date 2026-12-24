"""From a profile name to a ready LLM client: resolution, overrides, the batch wrapper.

``resolve_llm_config_for_agent`` applies everything a configuration says about a model to one spec, ``_build_client``
hands that spec to the provider registry, and ``ProfileClients`` keeps clients until what they are built from changes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import typing
from dataclasses import dataclass
from typing import Any, Dict, Optional, TYPE_CHECKING
from urllib.parse import urlparse

from ..config.models import (
    AgentSystemConfig, AgentConfig, LLMModelConfig, LLMSystemConfig,
    resolve_llm_params,
)
from .models import LLMClient
from .tls import network_ssl_verify

if TYPE_CHECKING:
    from .batch.queue_manager import BatchQueueManager

logger = logging.getLogger(__name__)


# The batch queue manager is one global, kept in batch.initialization. Imported late: the batch package is loaded only
# when it is used.

def set_batch_queue_manager(manager: Optional["BatchQueueManager"]) -> None:
    """Set the global batch queue manager."""
    from .batch import initialization
    initialization.set_batch_queue_manager(manager)


def set_batch_config(config: AgentSystemConfig) -> None:
    """Store config for lazy batch manager initialization."""
    from .batch import initialization
    initialization.set_batch_config(config)


def get_batch_queue_manager() -> Optional["BatchQueueManager"]:
    """Get or create the global batch queue manager (lazy init)."""
    from .batch import initialization
    return initialization.get_batch_queue_manager()


def agent_params_for_profile(agent_config: Any, llm_profile: str,
                            extra: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """The llm_params a run switched to *llm_profile* takes, the caller's (*extra*) last.

    A switch picks another model, not another agent: what the agent says about every model it runs on ("*" or the
    flat form) has to reach this one as it reaches a fallback (_create_fallback_llm).
    """
    own = resolve_llm_params(getattr(agent_config, "llm_params", None), llm_profile) or {}
    merged = {**own, **(extra or {})}
    return merged or None


def create_llm_from_profile(
    config: AgentSystemConfig,
    llm_profile: str,
    ssl_verify: Optional[bool] = None,
    llm_params: Optional[dict] = None,
) -> LLMClient:
    """Build an LLM client from a profile name, wrapped for the batch queue where its model says so.

    *ssl_verify* None: as ``network.ssl_verify`` says. *llm_params*: an agent's ``agent_config.llm_params``, flat or
    keyed by profile, laid over the model entry (resolve_llm_config_for_agent).
    """
    # Params keyed by profile are resolved here: the temporary config does not know the agent's own chains and would
    # refuse their keys as unknown.
    temp_agent_config = AgentConfig(
        llm_profile=llm_profile,
        llm_params=resolve_llm_params(llm_params, llm_profile),
    )
    return _build_client(config, temp_agent_config, ssl_verify)


#: What a chat may set per session (web chat, the chat's /think): how the model answers, never where
#: the request goes or what it may do. The identity fields (base_url, api_key ...) are refused by
#: AgentConfig's validator anyway; provider_routing (a provider pin, a data policy) or plugins (paid
#: OpenRouter features) are not -- hence a list of what is allowed. stategraph's CALL_LLM_PARAMS is
#: the same idea for a machine call, which may set more.
CHAT_LLM_PARAMS = ("thinking_level",)
#: The values thinking_level takes, from the config model itself.
THINKING_LEVELS = tuple(typing.get_args(typing.get_args(LLMModelConfig.model_fields["thinking_level"].annotation)[0]))


def chat_llm_params_problem(params: Any) -> Optional[str]:
    """Why *params* cannot be a chat's llm_params, or None. See CHAT_LLM_PARAMS."""
    if not isinstance(params, dict):
        return "llm_params must be an object"
    wrong = sorted(set(params) - set(CHAT_LLM_PARAMS))
    if wrong:
        return f"llm_params: {', '.join(wrong)} cannot be set here (allowed: {', '.join(CHAT_LLM_PARAMS)})"
    level = params.get("thinking_level")
    if "thinking_level" in params and level not in THINKING_LEVELS:
        return f"llm_params: thinking_level {level!r} is not one of {', '.join(THINKING_LEVELS)}"
    return None


class UnknownLLMProfile(ValueError):
    """A run was switched to a profile the configuration does not have."""

    def __init__(self, profile: str, available: Any = ()) -> None:
        self.profile = profile
        self.available = sorted(available)
        message = f"LLM profile '{profile}' not found in configuration."
        if self.available:
            message += "\n\nAvailable profiles:\n  " + "\n  ".join(self.available)
        super().__init__(message)


def params_within_window(config: AgentSystemConfig, agent_config: Any, profile: str,
                         params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """agent_params_for_profile, its context_window no larger than *profile*'s model has.

    A context_window the agent set is for the models of its own chains. On another one it may keep the
    window small, never claim more than there is: the compaction sizes the history by it. One typed for
    the run (*params*) stands.
    """
    merged = agent_params_for_profile(agent_config, profile, params)
    claimed, system = (merged or {}).get("context_window"), config.llm_system
    if not merged or not claimed or not system or "context_window" in (params or {}) \
            or profile in getattr(agent_config, "available_llm_profiles", ()):
        return merged
    has = system.models[system.profiles[profile].model_ref].context_window
    return {**merged, "context_window": has} if has and has < claimed else merged


def override_for_profile(
    config: AgentSystemConfig,
    agent_config: Any,
    profile: str,
    params: Optional[Dict[str, Any]] = None,
) -> tuple[LLMClient, str]:
    """(client, label) for a run of an agent switched to LLM *profile*.

    The one way every entry point builds a switch: the API's llm_profile, the CLI's --llm, the chat's /model,
    use_advanced_model, a caller's switch a sub-agent follows. The agent's own llm_params for the profile apply,
    *params* (typed for this run) over them. The label is what status lines and the session show,
    ``profile:provider/model`` plus ``+params(...)`` for what was typed.

    Raises UnknownLLMProfile for a profile the configuration does not have;
    the caller turns that into its own answer (an HTTP status, an exit code).
    """
    profiles = (config.llm_system.profiles if config.llm_system else None) or {}
    if profile not in profiles:
        raise UnknownLLMProfile(profile, profiles)
    client = create_llm_from_profile(
        config=config, llm_profile=profile,
        llm_params=params_within_window(config, agent_config, profile, params))
    spec = resolve_llm_config_for_agent(config, AgentConfig(llm_profile=profile)).spec
    label = f"{profile}:{spec.provider}/{spec.model}"
    if params:
        label += " +params(" + ",".join(f"{k}={v}" for k, v in params.items()) + ")"
    return client, label


async def close_client(client: Any) -> None:
    """Close a client that was built for one call (``create_llm_from_profile``). Never raises: the answer is there."""
    try:
        await client.close()
    except Exception as e:
        logger.debug("Closing %s failed: %s", type(client).__name__, e)


def profile_model(config: Any, kind: str, profile: str) -> Any:
    """The model entry that a *kind* profile ("TTS", "Image", "Decision") names in the ``llm_system`` section.
    ValueError for a profile or a model that is not configured, with the names that are."""
    llm_system = getattr(config, "llm_system", None)
    if not llm_system:
        raise ValueError("No llm_system configuration found in config.")
    profiles = getattr(llm_system, f"{kind.lower()}_profiles")
    if profile not in profiles:
        raise ValueError(f"{kind} profile {profile!r} not found. Available: {sorted(profiles)}")
    models, model_ref = getattr(llm_system, f"{kind.lower()}_models"), profiles[profile].model_ref
    if model_ref not in models:
        raise ValueError(f"{kind} model {model_ref!r} (from profile {profile!r}) not found. Available: {sorted(models)}")
    return models[model_ref]


@dataclass
class ResolvedLLM:
    """What a profile resolves to.

    ``spec`` is the model entry with everything applied: the agent's llm_params, the system's httpx_timeouts default,
    the merged OpenRouter routing and, for a batch model, the provider underneath. Provider factories read it directly.
    """
    spec: LLMModelConfig
    profile_name: str
    model_ref: str
    is_batch: bool = False
    batch_provider: Optional[str] = None


def _stamp_profile(client: Any, profile: str) -> None:
    """Which profile *client* runs: a run switched to it hands that to its
    sub-agents (llm/caller_llm.py). A client that takes no attributes (a
    provider plugin's slotted object) still runs -- it just passes nothing on.
    """
    try:
        client.profile_name = profile
    except AttributeError:
        logger.debug("LLM client %s takes no profile_name; sub-agents will not inherit it",
                     type(client).__name__)


def _build_client(
    config: AgentSystemConfig,
    agent_config: AgentConfig,
    ssl_verify: Optional[bool],
) -> LLMClient:
    """Resolve, build and wrap for the batch queue: the one way a client is constructed."""
    # Imported here: the root conftest replaces registry.build_client, and a name bound at module level would keep the
    # real one.
    from . import registry

    resolved = resolve_llm_config_for_agent(config, agent_config)

    if ssl_verify is None:
        ssl_verify = network_ssl_verify(config)

    underlying_client = registry.build_client(resolved.spec, ssl_verify=ssl_verify)
    _stamp_profile(underlying_client, resolved.profile_name)

    if resolved.is_batch and resolved.batch_provider:
        queue_manager = get_batch_queue_manager()
        if queue_manager:
            batch_system_config = config.llm_system.batch if config.llm_system else None
            if batch_system_config:
                provider_config = batch_system_config.providers.get(
                    resolved.batch_provider)
                if provider_config and provider_config.enabled:
                    from .batch.batch_client import BatchLLMClient
                    logger.info("Wrapping LLM client with batch support: model=%s, provider=%s",
                                resolved.model_ref, resolved.batch_provider)
                    batch_client = BatchLLMClient(
                        underlying_client=underlying_client,
                        queue_manager=queue_manager,
                        batch_provider_config=provider_config,
                        model_name=resolved.spec.model,
                        batch_provider=resolved.batch_provider,
                        model_config=resolved.spec,
                    )
                    _stamp_profile(batch_client, resolved.profile_name)
                    return batch_client
        logger.warning(
            "Batch mode requested for model %s but batch system not available. "
            "Falling back to sync mode.",
            resolved.model_ref
        )

    return underlying_client


def is_openrouter(base_url: Optional[str]) -> bool:
    """Whether *base_url* leads to OpenRouter, by its host: the name may stand in any URL (a proxy's path), and what
    only OpenRouter understands is an unknown field everywhere else."""
    host = urlparse(base_url or "").hostname or ""
    return host == "openrouter.ai" or host.endswith(".openrouter.ai")


def _targets_openrouter(model_config: LLMModelConfig) -> bool:
    """Does this model talk to OpenRouter? The effective base_url decides: a provider whose factory defaults to
    OpenRouter lands there without one in its entry (``default_base_url`` in the plugin's manifest)."""
    from . import registry as _registry

    base_url = model_config.base_url or _registry.default_base_url(
        model_config.provider)
    return is_openrouter(base_url)


def _resolve_provider_routing(
    llm_system: LLMSystemConfig, model_config: LLMModelConfig
) -> Optional[Dict[str, Any]]:
    """The OpenRouter ``provider`` object of a model: ``llm_system.openrouter_routing``, the entry's own keys over it.

    The default applies at OpenRouter endpoints only: anywhere else ``provider`` is an unknown field. The merge is flat,
    a key the entry sets replaces the default's value entirely, nested keys included. An entry cannot switch the default
    off (``provider_routing: {}`` says "nothing of its own"), only set a counter-value, and one with ``order`` still
    sends the default's ``sort`` beside it.
    """
    per_model = model_config.provider_routing
    # getattr: callers hand in partial config objects, and an absent optional field means "no default".
    defaults = getattr(llm_system, "openrouter_routing", None)
    if not defaults or not _targets_openrouter(model_config):
        return per_model
    return {**defaults, **(per_model or {})}


def resolve_llm_config_for_agent(
    config: AgentSystemConfig, agent_config: AgentConfig
) -> ResolvedLLM:
    """The model entry of the agent's default profile, with everything applied (ResolvedLLM). ValueError for a profile
    or a model that is not configured."""
    if not config.llm_system:
        raise ValueError("LLM system configuration is missing from AgentSystemConfig")

    profile_name = agent_config.default_llm_profile

    if profile_name not in config.llm_system.profiles:
        raise ValueError(f"Profile '{profile_name}' not found in LLM system profiles")

    profile = config.llm_system.profiles[profile_name]
    model_ref = profile.model_ref

    if model_ref not in config.llm_system.models:
        raise ValueError(f"Model reference '{model_ref}' not found in LLM system models")

    model_config = config.llm_system.models[model_ref]

    # The agent's llm_params over the model entry, so that not every combination of model, thinking level and limit
    # needs an entry of its own; keyed by profile, those of "*" and of this profile. Validated again as a model config;
    # AgentConfig refuses the identity fields.
    llm_params = resolve_llm_params(
        getattr(agent_config, "llm_params", None), profile_name
    )
    if llm_params:
        # exclude_unset: a full dump would mark every field as set, and
        # providers and the timeout default below read model_fields_set.
        model_config = LLMModelConfig.model_validate(
            {**model_config.model_dump(exclude_unset=True), **llm_params}
        )
        logger.debug("Applied agent llm_params on model_ref=%s: %s", model_ref, llm_params)

    provider = model_config.provider
    batch_provider = model_config.batch_provider
    is_batch_model = provider == "batch"

    if is_batch_model:
        if not batch_provider:
            raise ValueError(f"Model '{model_ref}' has provider='batch' but no batch_provider specified")
        from . import registry as _registry
        provider = _registry.batch_client_provider(batch_provider)
        logger.debug("Batch model detected: %s (batch_provider=%s)", model_ref, batch_provider)

    updates: Dict[str, Any] = {}
    if provider != model_config.provider:
        updates["provider"] = provider
    if is_batch_model:
        # The spec is fully resolved; the batch origin lives on ResolvedLLM.
        updates["batch_provider"] = None
    if not model_config.httpx_timeouts and config.llm_system.httpx_timeouts:
        # A copy: a factory that changes spec.httpx_timeouts must not edit the system config, and model_copy(update=...)
        # takes these values as they are, so the deep copy below does not cover them.
        updates["httpx_timeouts"] = config.llm_system.httpx_timeouts.model_copy()
        if "request_timeout" in model_config.model_fields_set:
            # The entry's own request_timeout is its read timeout; the system default must not override it.
            updates["httpx_timeouts"].read = float(model_config.request_timeout)
    provider_routing = _resolve_provider_routing(config.llm_system, model_config)
    if provider_routing != model_config.provider_routing:
        # Deep for the same reason: the merged dict is new, its nested values are still the system config's.
        updates["provider_routing"] = copy.deepcopy(provider_routing)
    # Deep even without updates: a factory that changes a field in place would edit the entry for the whole process.
    spec = model_config.model_copy(update=updates, deep=True)

    logger.debug("Resolved LLM config: profile=%s, model_ref=%s, provider=%s, model=%s",
                 profile_name, model_ref, provider, spec.model)

    return ResolvedLLM(
        spec=spec,
        profile_name=profile_name,
        model_ref=model_ref,
        is_batch=is_batch_model,
        batch_provider=batch_provider if is_batch_model else None,
    )


#: Bumped by every deliberate config reload (config_reloaded). A build that failed is kept only until then:
#: a key the Setup panel puts into the environment changes no spec (the provider reads the variable at build
#: time), so the fingerprint alone would keep the failure forever.
_reload_generation = 0


def config_reloaded() -> None:
    """A deliberate reload ran: failed builds are tried again on their next use."""
    global _reload_generation
    _reload_generation += 1


def client_fingerprint(config: AgentSystemConfig, entry: Any, *parts: str) -> str:
    """What a client of the model *entry* is built from: the entry, ssl_verify and whatever else in *parts*. A hash,
    never the parts themselves: the entry carries its API key in clear text.
    An entry without api_key leaves the key to its client, which reads a variable of the environment: that value is
    in no entry, so such a client is built anew after every config reload (a key replaced in the Setup panel)."""
    parts = (entry.model_dump_json(), str(network_ssl_verify(config)),
             "" if entry.api_key else str(_reload_generation), *parts)
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()


def chat_fingerprint(config: AgentSystemConfig, profile: str, llm_params: Optional[dict] = None) -> str:
    """The fingerprint of a chat client of *profile*: its resolved spec and its batch wiring."""
    resolved = resolve_llm_config_for_agent(
        config, AgentConfig(llm_profile=profile, llm_params=resolve_llm_params(llm_params, profile)))
    batch = ""
    if resolved.is_batch and config.llm_system and config.llm_system.batch:
        provider = config.llm_system.batch.providers.get(resolved.batch_provider)
        batch = provider.model_dump_json() if provider else ""
    return client_fingerprint(config, resolved.spec, str(resolved.is_batch), str(resolved.batch_provider), batch)


class ProfileClients:
    """Clients by (profile, params), each kept until what it is built from changes.

    A client held from start-up would make a config reload half a reload: the new prompt on the old model. ``get``
    resolves the profile against the config it is handed (cheap) and builds anew only when the fingerprint changed;
    otherwise it is the same object, its connection pool included. A client already handed out stays the caller's: a
    running run keeps its model.

    A failed build is kept as well (None) until the fingerprint changes or a reload runs (config_reloaded), so
    a profile that does not build costs one build and one ``on_error``, not one per call.
    """

    def __init__(self, build: Any = None, fingerprint: Any = None,
                 on_build: Any = None, on_error: Any = None) -> None:
        self._build = build or (lambda config, profile, params: create_llm_from_profile(
            config=config, llm_profile=profile, llm_params=params))
        self._fingerprint = fingerprint or chat_fingerprint
        self._on_build = on_build
        self._on_error = on_error
        self._held: Dict[str, tuple] = {}  # key -> (fingerprint, generation, client or None)

    def get(self, config: Any, profile: str, params: Optional[dict] = None) -> Optional[LLMClient]:
        key = f"{profile}\x00{json.dumps(params, sort_keys=True, default=str) if params else ''}"
        try:
            fingerprint = self._fingerprint(config, profile, params)
        except Exception as e:  # a profile that does not resolve builds nothing either
            fingerprint = f"unresolved: {type(e).__name__}"
        held = self._held.get(key)
        if held is not None and held[0] == fingerprint and (held[2] is not None or held[1] == _reload_generation):
            return held[2]
        try:
            client = self._build(config, profile, params)
            if self._on_build is not None:
                self._on_build(client)
        except Exception as e:
            client = None
            if self._on_error is not None:
                self._on_error(profile, e)
        self._held[key] = (fingerprint, _reload_generation, client)
        return client


class LLMFactory:
    """An LLM client from two configuration objects, for bootstrap code that holds both."""

    def __init__(self, config: Optional[AgentSystemConfig] = None, agent_config: Optional[AgentConfig] = None):
        self.config = config
        self.agent_config = agent_config

    def create(self) -> Optional[LLMClient]:
        """The client, or None while one of the two configurations is missing."""
        if not self.config or not self.agent_config:
            return None

        return _build_client(self.config, self.agent_config, ssl_verify=None)
