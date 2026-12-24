"""Provider factory for the OpenRouter SDK route.

An entry moves here from ``openai_responses`` by its ``provider`` alone: every other key means the same.
"""
from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

from plugins.llm_common.api_keys import resolve_api_key
from plugins.llm_common.model_dialects import affinity_minutes, warn_unwired
from plugins.llm_openai_compat.provider import timeout_config

if TYPE_CHECKING:
    from agent_system.config.models import LLMModelConfig
    from agent_system.llm.models import LLMClient

logger = logging.getLogger(__name__)


def build_openrouter_sdk(cfg: "LLMModelConfig",
                         ssl_verify: Optional[bool] = None) -> "LLMClient":
    # The key follows the endpoint: OpenRouter's must not go to another host the entry names.
    api_key, effective_url = resolve_api_key(
        cfg.api_key, cfg.base_url,
        default_base_url="https://openrouter.ai/api/v1",
        provider="openrouter_sdk")

    if cfg.thinking_budget:
        logger.warning(
            "thinking_budget is not wired for provider=openrouter_sdk "
            "and will be ignored (model=%s) — use thinking_level instead.",
            cfg.model,
        )

    warn_unwired(cfg, provider="openrouter_sdk", logger=logger,
                 wired=("tool_schema_dialect", "reasoning_details_mode", "provider_affinity_minutes",
                        "provider_routing", "plugins", "service_tier", "prompt_cache_options", "safety_identifier"))

    from .openrouter_sdk_client import build_openrouter_sdk_client
    return build_openrouter_sdk_client(
        model=cfg.model,
        api_key=api_key,
        base_url=effective_url,
        safety_settings=cfg.safety_settings,
        prompt_cache_marker_style=cfg.prompt_cache_marker_style,
        reasoning_details_mode=cfg.reasoning_details_mode,  # the same round trip as on the other routes
        tool_schema_dialect=cfg.tool_schema_dialect,
        context_window=cfg.context_window or 200000,
        request_timeout=cfg.request_timeout or 600,
        ssl_verify=ssl_verify if ssl_verify is not None else True,
        timeout_config=timeout_config(cfg, default_read=600.0, default_write=30.0),
        capabilities=cfg.capabilities,
        parallel_tool_calls=cfg.parallel_tool_calls,
        thinking_level=cfg.thinking_level,
        include_thoughts=bool(cfg.include_thoughts),
        max_tokens=cfg.max_tokens,
        service_tier=cfg.service_tier,
        provider_routing=cfg.provider_routing,
        provider_affinity_minutes=affinity_minutes(cfg, sends_anthropic_markers=False),  # sends no ttl
        prompt_cache_key=cfg.prompt_cache_key,
        prompt_cache_mode=cfg.prompt_cache_mode,
        temperature=cfg.temperature,
        plugins=cfg.plugins,
        prompt_cache_options=cfg.prompt_cache_options,
        safety_identifier=cfg.safety_identifier,
    )


PROVIDERS = {"openrouter_sdk": build_openrouter_sdk}
