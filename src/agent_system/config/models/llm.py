"""The ``llm_system:`` section (config/llm.yaml): chat models and their profiles, the batch
system, TTS and decision models with theirs, and LLMSystemConfig, which checks all of them
against the provider plugins when the config loads.
"""
from __future__ import annotations

import logging
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from typing import Literal, Optional, Dict, List, Any


class HTTPXTimeoutConfig(BaseModel):
    """httpx.Timeout, in seconds."""
    connect: float = 10.0
    read: float = 180.0        # between two pieces of the answer
    write: float = 10.0
    pool: float = 5.0          # until the pool has a free connection


class ModelCapabilitiesConfig(BaseModel):
    """What a model can take and produce; llm.capabilities.ModelCapabilities derives from it."""
    # An unknown key here is a claim about the model that never arrives.
    model_config = ConfigDict(extra="forbid")

    tools: bool = True
    function_calling: bool = True
    image_input: bool = False
    audio_input: bool = False
    video_input: bool = False
    streaming: bool = True
    # Descriptive only: native JSON mode is sent to a model with structured_output.
    json_mode: bool = False
    # The backend holds the answer to a caller's JSON schema, and takes plain JSON mode, also in a request that carries
    # tools (Gemini before 3 refuses that: leave it false there). False: a structured request fails with
    # StructuredOutputUnsupported, or falls back to prompt and validation where the caller allows it.
    structured_output: bool = False

    # OpenAI's API types
    supported_api_types: Optional[List[str]] = None  # e.g. ['chat_completions', 'realtime']
    default_api_type: Optional[str] = None  # e.g. 'realtime'

    # Image input limits
    max_image_size: Optional[int] = None  # bytes
    max_image_resolution: Optional[List[int]] = None  # [width, height]
    min_image_resolution: Optional[List[int]] = None  # [width, height]
    supported_image_formats: List[str] = Field(default_factory=list)
    image_detail_control: bool = False

    # Audio input limits
    max_audio_size: Optional[int] = None  # bytes
    max_audio_duration: Optional[int] = None  # seconds
    supported_audio_formats: List[str] = Field(default_factory=list)

    # Video input limits
    max_video_size: Optional[int] = None  # bytes
    max_video_duration: Optional[int] = None  # seconds
    supported_video_formats: List[str] = Field(default_factory=list)

    # Provider-specific features
    supports_files_api: bool = False
    supports_file_uploads: bool = False

    # The role a developer note gets (llm/message_roles.py). None: the route decides. Set it where the backend knows less
    # than the format it speaks: llama.cpp behind an OpenAI-compatible host renders an unknown role as nothing. A role
    # the format has no place for is refused by the client with a warning.
    developer_role: Optional[Literal["developer", "system", "user"]] = None

    @model_validator(mode="before")
    @classmethod
    def _reject_multimodal_shorthand(cls, data):
        """``multimodal:``, a former shorthand, is refused with the keys to use instead."""
        if isinstance(data, dict) and "multimodal" in data:
            raise ValueError(
                "capabilities.multimodal was removed: set image_input / "
                "audio_input / video_input explicitly. `multimodal: true` "
                "meant all three, `multimodal: false` meant nothing.")
        return data


class BatchProviderConfig(BaseModel):
    """How one provider's batch API is used: requests are collected, sent as one job, and its results polled
    (docs/llm_batch_api.md)."""
    enabled: bool = True
    collection_window_seconds: float = 10.0  # requests are collected this long before a batch goes out
    max_requests_per_batch: int = 100  # OpenAI takes 50k, Gemini 200k
    poll_interval_seconds: float = 10.0
    max_wait_hours: float = 24.0
    max_retries: int = 3  # for a job the provider cancelled
    cancel_on_startup: bool = True  # batches an earlier process left behind
    fallback_to_sync: bool = False  # on a timeout or a failure


class BatchSystemConfig(BaseModel):
    """``llm_system.batch``: for the models with provider ``batch``, which name one of *providers*."""
    storage_path: str = "data/batch_jobs"
    #: batch provider -> its settings. The names are the plugins' (plugin.toml `provides_batch`);
    #: LLMSystemConfig._providers_must_exist_as_plugins refuses an unknown one.
    providers: Dict[str, BatchProviderConfig] = Field(default_factory=dict)


class LLMModelConfig(BaseModel):
    """One entry of ``llm_system.models``. Which client reads which key, and why entries are set as they are:
    docs/llm_catalog.md. None mostly means: the field is left out of the request, the provider's default applies."""
    # Also catches an ``extends`` nobody resolved, which would run the entry on defaults instead of on its base.
    model_config = ConfigDict(extra="forbid")

    # A free string: the provider plugins' manifests own the vocabulary (`provides`), and
    # LLMSystemConfig._providers_must_exist_as_plugins refuses a typo. "batch" is no provider: the resolver goes by
    # batch_provider then.
    provider: str = "ollama"
    # None: a base for others to extend. No profile may point at it (_profiles_must_point_at_usable_models).
    model: Optional[str] = None
    api_key: Optional[str] = None  # None: the provider's environment variable
    base_url: Optional[str] = None
    context_window: int = 32768  # num_ctx, for an Ollama model
    ollama_mode: Literal["openai_compat", "native"] = "openai_compat"
    request_timeout: int = 120  # seconds
    # After a 429 on a model no agent has blocked yet, the step waits this long and asks the same model once more
    # before the model is blocked for every agent (60 s and more) and the next fallback takes over: most rate limits
    # are over within seconds. 0: straight to the fallback. Not waited where the provider asks for longer, or where
    # the client has retried its 429 itself.
    rate_limit_retry_seconds: float = Field(5.0, ge=0)
    # Seconds a stream may deliver only keep-alive comments, which reset the read timeout, before the attempt is
    # retried. None: no limit.
    stream_silence_timeout: Optional[float] = Field(None, gt=0)
    # False for a model that runs tool names and arguments together; None says nothing, for a backend that refuses
    # what it does not know.
    parallel_tool_calls: Optional[bool] = True
    httpx_timeouts: Optional[HTTPXTimeoutConfig] = None
    capabilities: Optional[ModelCapabilitiesConfig] = None
    include_thoughts: Optional[bool] = None  # thinking in the answer (Gemini, DeepSeek)
    enable_prompt_caching: Optional[bool] = None  # Anthropic; None: on
    thinking_budget: Optional[int] = None  # tokens (Gemini 2.5)
    # OpenRouter's reasoning.effort. "none" switches thinking off on a hybrid model; Gemini 3 knows minimal to high,
    # its clients send high for more.
    thinking_level: Optional[Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]] = None
    modalities: Optional[List[str]] = None  # what an audio model answers with: ["text"], ["text", "audio"]
    max_tokens: Optional[int] = None  # of the answer
    # None: the provider's default, about 1.0 with most -- set it low for mechanical tasks (structure, mapping,
    # extraction). Not for reasoning models, which take 1 or refuse the field: thinking_level is theirs.
    temperature: Optional[float] = None
    # Gemini: {HarmCategory: HarmBlockThreshold}. Sent whenever it is set, so not for a backend without the field.
    safety_settings: Optional[Dict[str, str]] = None
    # The tool schema the endpoint takes. None, "json_schema": as it is. "gemini_function_declarations": without what
    # Gemini's own decoder rejects (additionalProperties, default, anyOf ...), which answers MALFORMED_FUNCTION_CALL
    # otherwise; it also arms the detector for a call that decoder leaks into the text. By model, not by family: some
    # gateways translate the schema themselves.
    tool_schema_dialect: Optional[Literal["json_schema", "gemini_function_declarations"]] = None
    # The thinking an assistant message carries back, beside reasoning_details. None, "omit": not sent, OpenAI's schema
    # has no such field. "reasoning_content": on every assistant message, also empty -- DeepSeek's thinking mode
    # answers a tool round trip with 400 without it.
    assistant_reasoning_field: Optional[Literal["omit", "reasoning_content"]] = None
    # Anthropic's native API: None, "adaptive" for the newer models, which refuse budget_tokens; "budget" for the older
    # ones, which do not know adaptive.
    thinking_request_shape: Optional[Literal["budget", "adaptive"]] = None
    service_tier: Optional[str] = None  # e.g. "flex": cheaper and slower
    # OpenAI's cache routing key; GPT-5.6 and later hardly cache without one. "auto" derives it from the system prompt
    # and the first message (llm/cache_key.py), so a conversation keeps its key and parallel jobs do not share one,
    # which its rate limit would throttle. For OpenAI models only: others may refuse the field.
    prompt_cache_key: Optional[str] = None
    # What is marked for the prompt cache (llm/cache_key.py), set per agent in llm_params "*". All but "off" mark the
    # boundaries a prompt declares. None, "auto": also the growing conversation, once it has a history; "multi_turn":
    # that from the first call on; "task_sequence": a ladder of segments instead; "one_shot": neither.
    prompt_cache_mode: Optional[Literal["auto", "multi_turn", "task_sequence", "one_shot", "off"]] = None
    # The marker the model knows: "openai" = prompt_cache_breakpoint (GPT-5.6 and later), "anthropic" = cache_control,
    # "none". None: "openai" where prompt_cache_key is set, else no marker. The client goes by this, not by names.
    prompt_cache_marker_style: Optional[Literal["openai", "anthropic", "none"]] = None
    # OpenRouter's "provider" object ({order: [...], allow_fallbacks: false, ...}) over llm_system.openrouter_routing,
    # key by key. Our own preferred_max_price is a wish: sent as max_price, dropped for a retry when no endpoint is
    # under it. Not read on the route provider=openai.
    provider_routing: Optional[Dict[str, Any]] = None
    # How long after an agent type's last call a new run of it starts on the backend that answered it, whose cache
    # holds the prompt the runs share. None: prompt_cache_ttl_minutes, else 30; 0: off. A run's own history wins, and a
    # refusal releases the pin. OpenRouter routes only, and only with provider_routing.order.
    provider_affinity_minutes: Optional[float] = Field(default=None, ge=0)
    # Set per agent in llm_params "*": "long" where minutes pass between its calls (long tools, waits). Claude then gets
    # a 1 h cache_control, dearer to write but not written again after 5 minutes. Others have no such choice, and the
    # Responses route sends none (OpenRouter drops a cache_control with a ttl there).
    prompt_cache_ttl: Optional[Literal["short", "long"]] = None
    # How long the provider keeps a prompt after its last use; None: unknown. Not sent: the backend pin above goes by
    # it, and whoever judges whether a paused session is still cached.
    prompt_cache_ttl_minutes: Optional[float] = Field(default=None, gt=0)
    # Which of the provider's reasoning blocks go back with the history. "keep_last": the current turn's (Gemini's
    # signature). "keep_all": for encrypted chains, and wherever the cache compares the prefix byte for byte --
    # without the older blocks it is written anew each turn. "strip": none. After a compaction broke a turn's chain,
    # its blocks are dropped on keep_all too (utils/reasoning_artifacts).
    reasoning_details_mode: Optional[Literal["keep_last", "keep_all", "strip"]] = None
    # OpenRouter's request plugins, passed through as they are ([{"id": "file-parser", "pdf": {...}}, ...]). Each
    # changes what the model sees or costs.
    plugins: Optional[List[Dict[str, Any]]] = None
    # {"mode": "explicit"}: only our own breakpoints count, not OpenAI's automatic ones beside them (GPT-5.6 and later).
    prompt_cache_options: Optional[Dict[str, Any]] = None
    # A pseudonym of the end user (Responses route only). Without one a policy block hits the whole account.
    safety_identifier: Optional[str] = None

    # provider "batch" only: the batch plugin, by the name its manifest declares (`provides_batch`).
    batch_provider: Optional[str] = None


class LLMProfile(BaseModel):
    """A name agents use for a model entry."""
    model_ref: str  # key in llm_system.models
    description: Optional[str] = None
    max_steps: Optional[int] = None


class TTSModelConfig(BaseModel):
    """One entry of ``llm_system.tts_models``."""
    provider: str = "gemini_tts"  # a plugin's `provides_tts`
    model: str  # e.g. "gemini-2.5-flash-preview-tts"
    api_key: Optional[str] = None  # None: the provider's environment variable
    base_url: Optional[str] = None  # openai_speech: api.openai.com or openrouter.ai (the default)
    voice: Optional[str] = None  # default voice when the caller passes none (openai_speech requires one)
    request_timeout: int = 300  # seconds; a long text takes a while
    max_retries: int = Field(3, ge=0)  # negative would skip every attempt
    # Sent as given (ElevenLabs: stability, style, similarity_boost, speed). A provider without voice parameters
    # refuses the entry.
    voice_settings: Optional[dict[str, Any]] = None


class TTSProfile(BaseModel):
    """A name for a TTS model entry, which also holds the default voice."""
    model_ref: str  # key in llm_system.tts_models
    description: Optional[str] = None


class DecisionModelConfig(BaseModel):
    """One entry of ``llm_system.decision_models``: a model that answers named questions about a content with a typed
    value and a probability, without messages or tools. Not among ``models``, which are offered to agents as chat
    models. A call whose answer carries no cost is priced from llm_pricing.yaml."""
    # A base_url, the habit from the sections above, must not be dropped: the request would go to the provider's
    # default endpoint, with its key.
    model_config = ConfigDict(extra="forbid")
    provider: str = "openrouter_decisions"  # a plugin's `provides_decisions`
    model: str  # e.g. "~typesafe/jev-latest"
    api_key: Optional[str] = None  # None: the environment variable of the endpoint's host
    url: Optional[str] = None  # the whole endpoint, nothing is appended to it; None: the provider's default
    request_timeout: int = 60  # seconds
    max_retries: int = Field(2, ge=0)  # negative would skip every attempt


class DecisionProfile(BaseModel):
    """A name for a decision model entry."""
    model_config = ConfigDict(extra="forbid")
    model_ref: str  # key in llm_system.decision_models
    description: Optional[str] = None


class ImageModelConfig(BaseModel):
    """One entry of ``llm_system.image_models``: an image generator, with the output it gives when a call names none.
    Not among ``models``, which are offered to agents as chat models."""
    model_config = ConfigDict(extra="forbid")
    provider: str = "gemini_image"  # a plugin's `provides_image`
    model: str
    api_key: Optional[str] = None  # None: the provider's environment variable
    base_url: Optional[str] = None
    aspect_ratio: Optional[str] = None  # "1:1", "16:9"
    image_size: Optional[str] = None  # "1K", "2K", "4K"
    request_timeout: int = Field(180, gt=0)  # seconds
    max_retries: int = Field(3, ge=0)

    @field_validator("model")
    @classmethod
    def _model_must_not_be_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("ImageModelConfig.model must be a non-empty string")
        return v.strip()


class ImageProfile(BaseModel):
    """A name for an image model entry."""
    model_config = ConfigDict(extra="forbid")
    model_ref: str  # key in llm_system.image_models
    description: Optional[str] = None


class LLMSystemConfig(BaseModel):
    """The ``llm_system:`` section."""
    httpx_timeouts: Optional[HTTPXTimeoutConfig] = None  # for every model without its own
    # OpenRouter's "provider" object for every model on openrouter.ai; a model's provider_routing wins key by key. A
    # `sort` here weakens the entries' `order`, which keeps the prompt cache warm (docs/llm_catalog.md).
    openrouter_routing: Optional[Dict[str, Any]] = None
    batch: Optional[BatchSystemConfig] = None
    models: Dict[str, LLMModelConfig] = {}
    profiles: Dict[str, LLMProfile] = {}
    default_profile: Optional[str] = "normal"  # for a caller that names none

    @field_validator("profiles")
    @classmethod
    def _profile_names_must_not_shadow_model_fields(
        cls, v: Dict[str, "LLMProfile"]
    ) -> Dict[str, "LLMProfile"]:
        # In agent_config.llm_params a key that is an LLMModelConfig field is a parameter, any other a profile
        # (resolve_llm_params): a profile named "max_tokens" could not be addressed.
        shadowed = set(v) & set(LLMModelConfig.model_fields)
        if shadowed:
            raise ValueError(
                f"llm_system.profiles: profile names {sorted(shadowed)} collide "
                f"with LLMModelConfig field names (reserved for llm_params) — "
                f"please rename"
            )
        return v

    @model_validator(mode="after")
    def _profiles_must_point_at_usable_models(self) -> "LLMSystemConfig":
        """An entry without `model:` is there to extend: used, it fails at the provider, with a message that says
        nothing about the config."""
        broken = sorted(
            f"{name} -> {profile.model_ref}"
            for name, profile in self.profiles.items()
            if profile.model_ref in self.models
            and not self.models[profile.model_ref].model
        )
        if broken:
            raise ValueError(
                "llm_system.profiles: these profiles point at entries without "
                f"`model:` — those are base classes meant for inheriting: {broken}")
        return self

    @model_validator(mode="after")
    def _providers_must_exist_as_plugins(self) -> "LLMSystemConfig":
        """A `provider:` that no plugin's manifest declares, and a profile of the non-chat sections that names no entry,
        fail the load, not the first use. Where the manifests cannot be read, nothing is checked: the registry raises
        the clearer error when it builds."""
        try:
            from agent_system.llm.registry import (
                batch_client_provider, known_batch_providers,
                known_decisions_providers, known_image_providers,
                known_providers, known_tts_providers)
            known = known_providers()
            known_tts = known_tts_providers()
            known_decisions = known_decisions_providers()
            known_image = known_image_providers()
        except Exception as e:
            logging.getLogger(__name__).warning(
                "LLM, TTS, decision and image provider validation skipped "
                "(manifest scan failed): %s", e)
            return self
        unknown = sorted(
            f"{name} (provider={m.provider})"
            for name, m in self.models.items()
            if m.provider != "batch" and m.provider not in known
        )
        if unknown:
            raise ValueError(
                f"llm_system.models: unknown provider on {unknown} — no plugin "
                f"under src/plugins declares it (known: {sorted(known)})")

        # An entry with provider "batch" is served by the client that its batch_provider maps to: check that one.
        broken_batch = []
        for name, m in self.models.items():
            if m.provider != "batch":
                continue
            if not m.batch_provider:
                broken_batch.append(f"{name} (no batch_provider)")
                continue
            try:
                # raises for an unknown batch_provider, naming the declared ones
                client_provider = batch_client_provider(m.batch_provider)
            except ValueError as e:
                broken_batch.append(f"{name}: {e}")
                continue
            if client_provider not in known:
                broken_batch.append(
                    f"{name} (batch_provider={m.batch_provider} needs provider "
                    f"'{client_provider}', which no plugin declares)")
        if broken_batch:
            raise ValueError(
                f"llm_system.models: unusable batch models {sorted(broken_batch)}")

        # A typo in batch.providers would run that provider on the defaults instead of its settings.
        if self.batch and self.batch.providers:
            unknown_batch_cfg = sorted(
                name for name in self.batch.providers
                if name not in known_batch_providers())
            if unknown_batch_cfg:
                raise ValueError(
                    f"llm_system.batch.providers: unknown batch provider on "
                    f"{unknown_batch_cfg} — no plugin under src/plugins "
                    f"declares it via provides_batch "
                    f"(known: {sorted(known_batch_providers())})")

        # Not the chat `profiles`: an agent whose profile does not resolve is built without an LLM and named in the log,
        # so one typo there does not take every agent down.
        for kind, label, models, profiles, known_names, manifest_key in (
            ("tts", "TTS", self.tts_models, self.tts_profiles,
             known_tts, "provides_tts"),
            ("decision", "decisions", self.decision_models, self.decision_profiles,
             known_decisions, "provides_decisions"),
            ("image", "image", self.image_models, self.image_profiles,
             known_image, "provides_image"),
        ):
            unknown = sorted(
                f"{name} (provider={m.provider})"
                for name, m in (models or {}).items()
                if m.provider not in known_names
            )
            if unknown:
                raise ValueError(
                    f"llm_system.{kind}_models: unknown {label} provider on "
                    f"{unknown} — no plugin under src/plugins declares it "
                    f"via {manifest_key} (known: {sorted(known_names)})")

            dangling = sorted(
                f"{name} -> {profile.model_ref}"
                for name, profile in (profiles or {}).items()
                if profile.model_ref not in (models or {})
            )
            if dangling:
                raise ValueError(
                    f"llm_system.{kind}_profiles: {dangling} name no entry in "
                    f"{kind}_models (have: {sorted(models or {})})")

        default_profile = self.default_decision_profile
        if default_profile and default_profile not in self.decision_profiles:
            raise ValueError(
                f"llm_system.default_decision_profile is {default_profile!r}, "
                f"which is no decision profile "
                f"(have: {sorted(self.decision_profiles)})")
        return self

    # No default TTS profile: every caller names the one it wants.
    tts_models: Dict[str, TTSModelConfig] = {}
    tts_profiles: Dict[str, TTSProfile] = {}

    decision_models: Dict[str, DecisionModelConfig] = {}
    decision_profiles: Dict[str, DecisionProfile] = {}
    #: for a caller that names none (create_decisions_from_profile)
    default_decision_profile: Optional[str] = None

    image_models: Dict[str, ImageModelConfig] = {}
    image_profiles: Dict[str, ImageProfile] = {}
