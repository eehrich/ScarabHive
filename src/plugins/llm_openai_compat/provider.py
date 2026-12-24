"""Provider factories for OpenAI-compatible httpx clients.

Bodies are the former ``make_llm`` branches. One deliberate deviation: the
key-follows-endpoint rule, which used to exist only on the Responses
provider, now applies to every factory here (llm_common.api_keys).
"""
from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

from agent_system.llm.cache_key import MARKER_STYLE_ANTHROPIC
from plugins.llm_common.api_keys import resolve_api_key, targets_openai
from plugins.llm_common.model_dialects import affinity_minutes, warn_unwired

from .httpx_client import HTTPXOpenAIClient, HTTPXTimeoutConfig

if TYPE_CHECKING:
    from agent_system.config.models import LLMModelConfig
    from agent_system.llm.batch.base import BatchProviderClient
    from agent_system.llm.models import LLMClient

logger = logging.getLogger(__name__)

OPENAI_URL = "https://api.openai.com/v1"
OPENROUTER_URL = "https://openrouter.ai/api/v1"


def _timeout_config(cfg: "LLMModelConfig", default_read: float,
                    default_write: float) -> HTTPXTimeoutConfig:
    # exclude_unset: a key the entry does not set falls back below. A full
    # dump carried the pydantic defaults instead, so request_timeout and the
    # route's own read/write defaults never applied once any key was set.
    ht = cfg.httpx_timeouts.model_dump(exclude_unset=True) if cfg.httpx_timeouts else {}
    # Set in the entry, not merely present: the field has a model default
    # (120), and truthiness left the route's own default unreachable.
    read_default = (float(cfg.request_timeout)
                    if "request_timeout" in cfg.model_fields_set and cfg.request_timeout
                    else default_read)
    return HTTPXTimeoutConfig(
        connect=ht.get("connect", 10.0),
        read=ht.get("read", read_default),
        write=ht.get("write", default_write),
        pool=ht.get("pool", 5.0),
    )


def build_openai_httpx(cfg: "LLMModelConfig", ssl_verify: Optional[bool] = None) -> "LLMClient":
    # The key follows the endpoint: this client speaks to OpenRouter just as
    # happily as to api.openai.com, and an env fallback that ignores base_url
    # would hand the OpenAI secret to whatever host the model entry names.
    api_key, base_url = resolve_api_key(
        cfg.api_key, cfg.base_url,
        default_base_url=OPENAI_URL,
        provider="openai_httpx")

    if cfg.include_thoughts:
        # Visible instead of silently dropped: the httpx client only wires
        # thinking_level/thinking_budget into the reasoning param;
        # include_thoughts has no effect here.
        logger.warning(
            "include_thoughts is not wired for provider=openai_httpx "
            "and will be ignored (model=%s).",
            cfg.model,
        )

    warn_unwired(cfg, provider="openai_httpx", logger=logger,
                 wired=("tool_schema_dialect", "assistant_reasoning_field", "reasoning_details_mode",
                        "stream_silence_timeout", "provider_affinity_minutes"))

    temp_kw = {} if cfg.temperature is None else {"temperature": cfg.temperature}
    return HTTPXOpenAIClient(
        model=cfg.model,
        **temp_kw,
        api_key=api_key,
        base_url=base_url,
        timeout_config=_timeout_config(cfg, default_read=180.0, default_write=10.0),
        max_retries=1,  # 2 attempts total — faster fallback on 5xx (e.g. DeepSeek 504)
        retry_backoff=1.0,
        verify=ssl_verify,
        context_window=cfg.context_window,
        capabilities=cfg.capabilities,
        parallel_tool_calls=cfg.parallel_tool_calls,
        max_tokens=cfg.max_tokens,
        thinking_level=cfg.thinking_level,
        thinking_budget=cfg.thinking_budget,
        safety_settings=cfg.safety_settings,
        service_tier=cfg.service_tier,
        provider_routing=cfg.provider_routing,
        provider_affinity_minutes=affinity_minutes(
            cfg, sends_anthropic_markers=cfg.prompt_cache_marker_style == MARKER_STYLE_ANTHROPIC),
        reasoning_details_mode=cfg.reasoning_details_mode,
        tool_schema_dialect=cfg.tool_schema_dialect,
        assistant_reasoning_field=cfg.assistant_reasoning_field,
        stream_silence_timeout=cfg.stream_silence_timeout,
        prompt_cache_key=cfg.prompt_cache_key,
        prompt_cache_mode=cfg.prompt_cache_mode,
        prompt_cache_marker_style=cfg.prompt_cache_marker_style,
        prompt_cache_ttl=cfg.prompt_cache_ttl,
        plugins=cfg.plugins,
        prompt_cache_options=cfg.prompt_cache_options,
    )


def build_openai_responses(cfg: "LLMModelConfig", ssl_verify: Optional[bool] = None) -> "LLMClient":
    # OpenAI Responses API via OpenRouter (/responses beta): native item
    # round-trip, no Chat-Completions bridging — removes the
    # encrypted-reasoning 400s of that translation layer entirely.
    # See openai_responses_client.py for the full rationale.
    # The EFFECTIVE endpoint decides which key may be used — see
    # llm_common.api_keys for why. This provider defaults to OpenRouter.
    api_key, effective_url = resolve_api_key(
        cfg.api_key, cfg.base_url,
        default_base_url=OPENROUTER_URL,
        provider="openai_responses")

    if cfg.thinking_budget:
        # Visible instead of silently dropped: the Responses client only
        # knows thinking_level (reasoning.effort) — a budget has no wire
        # field on this route.
        logger.warning(
            "thinking_budget is not wired for provider=openai_responses "
            "and will be ignored (model=%s) — use thinking_level instead.",
            cfg.model,
        )
    warn_unwired(cfg, provider="openai_responses", logger=logger,
                 wired=("tool_schema_dialect", "reasoning_details_mode", "stream_silence_timeout",
                        "provider_affinity_minutes"))

    from .openai_responses_client import OpenAIResponsesClient
    return OpenAIResponsesClient(
        model=cfg.model,
        api_key=api_key,
        base_url=effective_url,
        context_window=cfg.context_window or 200000,
        request_timeout=cfg.request_timeout or 600,
        ssl_verify=ssl_verify if ssl_verify is not None else True,
        timeout_config=_timeout_config(cfg, default_read=600.0, default_write=30.0),
        capabilities=cfg.capabilities,
        parallel_tool_calls=cfg.parallel_tool_calls,
        thinking_level=cfg.thinking_level,
        include_thoughts=bool(cfg.include_thoughts),  # reasoning.summary
        max_tokens=cfg.max_tokens,
        service_tier=cfg.service_tier,
        provider_routing=cfg.provider_routing,
        provider_affinity_minutes=affinity_minutes(cfg, sends_anthropic_markers=False),  # sends no ttl
        safety_settings=cfg.safety_settings,
        reasoning_details_mode=cfg.reasoning_details_mode,  # the same round trip as on the chat route
        tool_schema_dialect=cfg.tool_schema_dialect,
        stream_silence_timeout=cfg.stream_silence_timeout,
        prompt_cache_key=cfg.prompt_cache_key,
        prompt_cache_mode=cfg.prompt_cache_mode,
        prompt_cache_marker_style=cfg.prompt_cache_marker_style,
        temperature=cfg.temperature,
        plugins=cfg.plugins,
        prompt_cache_options=cfg.prompt_cache_options,
        safety_identifier=cfg.safety_identifier,
    )


def build_openai_speech_tts(cfg, ssl_verify: Optional[bool] = None):
    """TTS factory (manifest key provides_tts); lazy import keeps the
    speech client out of LLM-only processes."""
    from .openai_speech_client import build_openai_speech
    return build_openai_speech(cfg, ssl_verify=ssl_verify)


def build_openrouter_image(cfg, ssl_verify: Optional[bool] = None):
    """Image generation factory (manifest key provides_image)."""
    from .openrouter_image_client import build_openrouter_image as _build
    return _build(cfg, ssl_verify=ssl_verify)


def make_batch_backend(cfg: "LLMModelConfig", ssl_verify: Optional[bool] = None) -> Optional["BatchProviderClient"]:
    """Batches on /v1/chat/completions."""
    from .openai_batch import CHAT_COMPLETIONS
    return _batch_backend(cfg, OPENAI_URL, CHAT_COMPLETIONS, ssl_verify)


def make_responses_batch_backend(cfg: "LLMModelConfig",
                                 ssl_verify: Optional[bool] = None) -> Optional["BatchProviderClient"]:
    """Batches on /v1/responses: only there OpenAI's reasoning models take function calls."""
    from .openai_batch import RESPONSES
    return _batch_backend(cfg, OPENROUTER_URL, RESPONSES, ssl_verify)


def _batch_backend(cfg: "LLMModelConfig", default_url: str, endpoint: str,
                   ssl_verify: Optional[bool]) -> Optional["BatchProviderClient"]:
    """None without a key for OpenAI, the only one with this API.

    *default_url*: where the entry's own ``api_key`` belongs when it names no base_url.
    """
    own_key = cfg.api_key if targets_openai(cfg.base_url or default_url) else None
    try:
        api_key, _ = resolve_api_key(own_key, None, default_base_url=OPENAI_URL, provider="openai_batch")
    except ValueError as error:
        logger.warning("No OpenAI batch for %s: %s", cfg.model, error)
        return None
    from .openai_batch import OpenAIBatchClient
    return OpenAIBatchClient(api_key, endpoint=endpoint, ssl_verify=ssl_verify)


PROVIDERS = {
    "openai_httpx": build_openai_httpx,
    "openai_responses": build_openai_responses,
}
BATCH_BACKENDS = {"openai_httpx": make_batch_backend,
                  "openai_responses": make_responses_batch_backend}
TTS_PROVIDERS = {"openai_speech": build_openai_speech_tts}
IMAGE_PROVIDERS = {"openrouter_image": build_openrouter_image}
